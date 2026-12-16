"""A fitted SV-PGS model on disk: every (trait, fold) scoring model, the fit's certificate, its prior hyperparameters and
its provenance. A model loads and scores without the fit that made it.

Layout of a model directory::

    model.json   format, model names and trait types, covariate names, provenance, and the name of every array
    arrays.npz   every array, by name

``save_model`` writes a sibling temporary directory, flushes both files, and renames the directory into place, so
a reader finds either no model or a complete one. An existing model is never overwritten. ``load_model`` refuses
any model whose format, names, shapes or values are not exactly what ``save_model`` writes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, NDArray
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.content_identity import tree_digest
from sv_pgs.config import TraitType
from sv_pgs.data import InputError, read_arrays
from sv_pgs.dosage_store import DosageStore, read_manifest
from sv_pgs.draw_laws import law_from_arrays
from sv_pgs.feature_identity import layout_digest, portable
from sv_pgs.fast_scoring import (
    GeneticScores,
    ReadCheckpoint,
    ScoringModel,
    ScoringPlan,
    posterior_predictive_probability,
    score_genetic,
    score_linear_predictor,
)
from sv_pgs.model_acceptance import acceptance, require_scorable, subset_refusals
from sv_pgs.scale_mixture_ep import MixtureHyperparameters

LOGGER = logging.getLogger(__name__)

MODEL_FORMAT = "svpgs-model v3"
_METADATA = "model.json"
_ARRAYS = "arrays.npz"
_SCORING_FIELDS = ("store_rows", "signed_means", "signed_scales", "coefficients", "alpha", "covariate_draws", "covariate_covariance")
_DRAW_LAW_PREFIX = "draw_law"
"""Each scoring model's draw law is saved as its parameters (``draw_laws.DrawLaw.arrays``) under this name, its kind in
model.json: a product mixture's O(components x rows) parameters, never its rows x K draws."""
CERTIFICATE_STATUS = "outer_criterion_met"
"""The certificate term every fit records (``full_data_fit.FitCertificate``): per model, whether the outer loop's own
stopping criterion was met. It is not certification (M04), and a model whose certificate lacks it says nothing at all
about how its fit ended, so it is not a model this package wrote."""


@dataclass(frozen=True)
class Provenance:
    """What produced a model: the exact code, the exact store, its variant layout, the exact training cohort, the
    exact problem each model was fitted on, and the prior schema its hyperparameters are written on.

    ``code_digest`` is the SHA-256 of the ``sv_pgs`` sources, ``store_digest`` that of the training store's
    complete contents, ``sites_digest`` that of its versioned allele identities and transformations (the layout the
    scoring models' store rows index; any store scored with the model must have the same one),
    ``cohort_digest`` that of the training research IDs, and ``offset_digest`` that of the records' log reliabilities
    the prior was given (``offset_digest(None)`` when it read the store's own ``quality`` column).

    ``cohort_digest`` sorts, because the same people in any order are the same cohort and draw the same seed
    (``fit_model.cohort_seed``); it therefore says nothing about which store column each person was read from, nor
    about any model's own training set. ``problem_digest`` says both: the ordered (research ID, store column) pairs,
    and every model's name, trait type, covariate columns, training mask, training targets and covariate values.
    ``prior_digest`` identifies each model's prior schema, the lattice, variant classes and record offsets its
    hyperparameters are written on, without which the saved coefficients name no density. Digests only, no
    identifiers.
    """

    code_digest: str
    store_digest: str
    sites_digest: str
    cohort_digest: str
    offset_digest: str
    problem_digest: str
    prior_digest: str


def code_digest() -> str:
    """SHA-256 over every ``sv_pgs`` source file, in path order, each prefixed by its path."""
    package = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def store_digest(store_root: str | Path) -> str:
    """SHA-256 binding the complete store, including data and annotation shards."""
    return tree_digest(store_root)


def sites_digest(store_root: str | Path) -> str:
    """Versioned exact feature identities and decoding units, independent of new samples."""
    return layout_digest(store_root, read_manifest(Path(store_root)))


def cohort_digest(research_ids: Sequence[str]) -> str:
    """SHA-256 over the training research IDs, sorted and newline-joined."""
    values = sorted(str(value) for value in research_ids)
    if len(set(values)) != len(values):
        raise ValueError("research_ids repeats a participant.")
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def offset_digest(log_variance_offset: np.ndarray | None) -> str:
    """SHA-256 of the records' little-endian float64 log reliabilities; of no bytes when the store's own were used."""
    values = b"" if log_variance_offset is None else np.asarray(log_variance_offset, dtype="<f8").tobytes()
    return hashlib.sha256(values).hexdigest()


def named_digest(parts: Mapping[str, Any]) -> str:
    """SHA-256 over named parts in name order: each name, then either a string's bytes or an array's dtype, shape and
    contiguous bytes. Naming the dtype and shape keeps two different arrays with the same bytes apart."""
    hasher = hashlib.sha256()
    for name in sorted(parts):
        value = parts[name]
        hasher.update(name.encode())
        if isinstance(value, str):
            hasher.update(value.encode())
            continue
        array = np.ascontiguousarray(value)
        hasher.update(f"{array.dtype.str}{array.shape}".encode())
        hasher.update(array.tobytes())
    return hasher.hexdigest()


def problem_digest(
    *,
    research_ids: Sequence[str],
    store_columns: np.ndarray,
    model_names: Sequence[str],
    trait_types: Sequence[TraitType],
    covariate_names: Sequence[str],
    covariate_columns: np.ndarray,
    covariates: np.ndarray,
    targets: np.ndarray,
    training: np.ndarray,
    draw_count: int,
    seed: int,
) -> str:
    """SHA-256 of the whole fitting problem beyond the code, the store and the store's layout.

    Cohort row i's own (research ID, store column) pair, in row order, so a cohort permuted or bound to other store
    columns is a different problem even though ``cohort_digest`` is the same. Then every model's name, trait type,
    covariate columns, training mask and training targets, and the covariate values. Non-training targets are zeroed
    first, exactly as ``fit_model.fit`` passes them, because no model reads its own.
    """
    mask = np.asarray(training, dtype=bool)
    return named_digest(
        {
            "binding": np.array([f"{research_id}\t{column}" for research_id, column in zip(research_ids, np.asarray(store_columns).tolist())]),
            "model_names": np.array(list(model_names)),
            "trait_types": np.array([trait_type.value for trait_type in trait_types]),
            "covariate_names": np.array(list(covariate_names)),
            "covariate_columns": np.asarray(covariate_columns, dtype=bool),
            "covariates": np.asarray(covariates, dtype="<f8"),
            "training": mask,
            "targets": np.where(mask, np.asarray(targets, dtype="<f8"), 0.0),
            "draw_count": str(int(draw_count)),
            "seed": str(int(seed)),
        }
    )


@dataclass(frozen=True)
class FittedModel:
    """One fitted model per (trait, fold) training set, in ``model_names`` order.

    ``covariate_names`` are the union of every model's covariates, and ``covariate_columns`` [models, covariates] the
    ones each model adjusted for (with the intercept, always); a model's alpha is exactly 0 on the others.
    ``certificate`` holds every per-model term of the fit's certificate as an array with one leading entry per model,
    ``fit_counts`` its whole-fit counts, and ``refusals`` the reasons the fit refused trial steps (and the reason a
    model is the null genetic model), across all models; ``noise_variance`` is each quantitative model's residual
    variance, used in its predictive variance. A model with no genetic column has no store row in its ``scoring``.
    """

    model_names: tuple[str, ...]
    covariate_names: tuple[str, ...]
    covariate_columns: BoolArray
    scoring: tuple[ScoringModel, ...]
    noise_variance: F64Array
    hyperparameters: tuple[MixtureHyperparameters, ...]
    certificate: Mapping[str, F64Array]
    fit_counts: Mapping[str, int]
    refusals: tuple[str, ...]
    provenance: Provenance

    def __post_init__(self) -> None:
        model_count = len(self.model_names)
        if model_count == 0 or len(set(self.model_names)) != model_count:
            raise ValueError("a model needs distinct model names.")
        if len(self.scoring) != model_count or len(self.hyperparameters) != model_count:
            raise ValueError("scoring and hyperparameters need one entry per model.")
        noise = np.asarray(self.noise_variance)
        # 0 is admissible and is an estimate, never a floor: a model whose covariates explain its training targets
        # exactly has no residual variance, and its predictive variance is 0 with it (``stage2_wiring``'s null
        # genetic model). A negative variance is not an estimate of anything.
        if noise.shape != (model_count,) or noise.dtype != np.float64 or not np.all(np.isfinite(noise)) or np.any(noise < 0.0):
            raise ValueError("noise_variance must be a finite non-negative float64 with one entry per model.")
        columns = np.asarray(self.covariate_columns)
        if columns.shape != (model_count, len(self.covariate_names)) or columns.dtype != np.bool_:
            raise ValueError("covariate_columns must be bool [models, covariates].")
        for model, adjusted in zip(self.scoring, columns):
            if model.alpha.shape[0] != len(self.covariate_names) + 1:
                raise ValueError("each model's alpha must hold the intercept and one entry per covariate.")
            if np.any(model.alpha[1:][~adjusted] != 0.0):
                raise ValueError("a model's alpha must be 0 on the covariates it did not adjust for.")
        if CERTIFICATE_STATUS not in self.certificate:
            raise ValueError(f"the certificate must carry {CERTIFICATE_STATUS!r}; a model that says nothing about its fit is not one.")
        for name, values in self.certificate.items():
            term = np.asarray(values)
            if term.shape[:1] != (model_count,):
                raise ValueError(f"certificate term {name!r} needs one entry per model.")
            # A padded term carries NaN past each model's count, so only the kind is checked, never finiteness.
            if term.dtype.kind not in "fiub":
                raise ValueError(f"certificate term {name!r} must be a numeric or boolean array.")

    @property
    def trait_types(self) -> tuple[TraitType, ...]:
        return tuple(model.trait_type for model in self.scoring)

    @property
    def converged(self) -> BoolArray:
        """Per model, whether its fit met its own stopping criterion. Where False, the fit stopped at a limit and the
        model is the best state it reached."""
        return np.asarray(self.certificate[CERTIFICATE_STATUS], dtype=bool)

    def warn_unconverged(self) -> None:
        """One warning for each model that did not converge, with the fit's own reasons."""
        for index in np.flatnonzero(~self.converged):
            own = f"model {index}: "
            LOGGER.warning(
                "%s DID NOT CONVERGE: its effects and scores are the best state the fit reached, not its solution%s",
                self.model_names[index], "".join(f"; {reason.removeprefix(own)}" for reason in self.refusals if reason.startswith(own)),
            )


def model_subset(model: FittedModel, names: Sequence[str]) -> FittedModel:
    """The models ``names`` of ``model``, in that order, as a fitted model of their own, in the layout a fit of those
    models alone has: each one's scoring model, noise variance, hyperparameters, covariate columns and certificate terms,
    a term padded to its longest sequence (``fit_model.certificate_parts``: ``<term>_count`` beside it) cut to the
    subset's longest, and each one's refusals (``fit_model.fit`` writes every one as "model <index>: <reason>"),
    renumbered to the subset. The whole-fit counts and the provenance are the fit's that made them."""
    indices = [model.model_names.index(name) for name in names]
    certificate = {term: np.asarray(values)[indices] for term, values in model.certificate.items()}
    for term in model.certificate:
        if f"{term}_count" in certificate:
            certificate[term] = certificate[term][:, : int(certificate[f"{term}_count"].max(initial=0))]
    return replace(
        model,
        model_names=tuple(names),
        covariate_columns=np.asarray(model.covariate_columns)[indices],
        scoring=tuple(model.scoring[index] for index in indices),
        noise_variance=np.asarray(model.noise_variance)[indices],
        hyperparameters=tuple(model.hyperparameters[index] for index in indices),
        certificate=certificate,
        refusals=subset_refusals(model.refusals, indices),
    )


def model_part(model: FittedModel, name: str, kept_records: BoolArray, part_name: str) -> FittedModel:
    """Model ``name`` of ``model`` restricted to the store records ``kept_records`` marks (one entry per store record),
    as a fitted model of its own named ``part_name``.

    The part keeps the model's posterior means, scales, coefficients and draw law (``DrawLaw.subset``, which draws for
    each kept record the numbers the whole law draws for it) on the kept records, and its covariates, noise variance,
    hyperparameters, certificate terms and refusals (``model_subset``) and the provenance unchanged. A genetic score is a
    sum over its records (``fast_scoring``), so the part's genetic score is exactly the share of ``name``'s that the kept
    records carry, and ``predict_models`` scores both from the same read of the store.
    """
    single = model_subset(model, [name])
    (scoring,) = single.scoring
    kept = np.asarray(kept_records, dtype=bool)[scoring.store_rows]
    part = replace(
        scoring,
        store_rows=scoring.store_rows[kept],
        signed_means=scoring.signed_means[kept],
        signed_scales=scoring.signed_scales[kept],
        coefficients=scoring.coefficients[kept],
        posterior_draws=scoring.posterior_draws.subset(kept),
    )
    return replace(single, model_names=(part_name,), scoring=(part,))


def save_model(path: str | Path, model: FittedModel) -> None:
    """Write ``model`` to the new directory ``path``, atomically."""
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"{target} exists; a model is never overwritten.")
    arrays: dict[str, np.ndarray] = {"noise_variance": model.noise_variance, "covariate_columns": np.asarray(model.covariate_columns)}
    for index, scoring in enumerate(model.scoring):
        for field_name in _SCORING_FIELDS:
            arrays[f"scoring/{index}/{field_name}"] = getattr(scoring, field_name)
        for name, values in scoring.posterior_draws.arrays().items():
            arrays[f"scoring/{index}/{_DRAW_LAW_PREFIX}/{name}"] = values
    for index, hyperparameters in enumerate(model.hyperparameters):
        arrays[f"hyperparameters/{index}/coefficients"] = hyperparameters.coefficients
        arrays[f"hyperparameters/{index}/log_smoothing"] = hyperparameters.log_smoothing
    for name, values in model.certificate.items():
        arrays[f"certificate/{name}"] = np.asarray(values)
    metadata = {
        "acceptance": acceptance(model),
        "likelihoods": ["bernoulli" if t == TraitType.BINARY else "gaussian" for t in model.trait_types],
        "effect_scales": ["log_odds" if t == TraitType.BINARY else "outcome_units" for t in model.trait_types],
        "evidence_guarantee": "directional_approximation_with_local_diagnostics_not_joint_error_bound",
        "format": MODEL_FORMAT,
        "model_names": list(model.model_names),
        "trait_types": [trait_type.value for trait_type in model.trait_types],
        "covariate_names": list(model.covariate_names),
        "predictive_intercept_shifts": [scoring.predictive_intercept_shift for scoring in model.scoring],
        "gaussian_posteriors": [scoring.gaussian_posterior for scoring in model.scoring],
        "draw_laws": [scoring.posterior_draws.kind for scoring in model.scoring],
        "certificate_terms": sorted(model.certificate),
        "fit_counts": {name: int(count) for name, count in model.fit_counts.items()},
        "refusals": list(model.refusals),
        "provenance": {
            "code_digest": model.provenance.code_digest,
            "store_digest": model.provenance.store_digest,
            "sites_digest": model.provenance.sites_digest,
            "cohort_digest": model.provenance.cohort_digest,
            "offset_digest": model.provenance.offset_digest,
            "problem_digest": model.provenance.problem_digest,
            "prior_digest": model.provenance.prior_digest,
        },
        "arrays": sorted(arrays),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    with open(staging / _ARRAYS, "wb") as handle:
        np.savez(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    metadata["arrays_sha256"] = _arrays_sha256(staging / _ARRAYS)
    with open(staging / _METADATA, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=1, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.rename(staging, target)
    directory = os.open(target.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _arrays_sha256(path: Path) -> str:
    """The SHA-256 of every byte of a model's arrays.npz, the checksum ``save_model`` writes and ``load_model`` checks:
    a content checksum, the same wherever the file is read. Not ``content_identity.file_digest``, which is a cache
    identity: under a mounted bucket (``content_identity.GCS_MOUNTS``, /mnt/disks/ops in a job) it is the object's
    generation, size and CRC32C, which no checksum written on the job's own disk equals. A model saved by one run and
    read by the next through the mount (``warm_seeds.read_seeds``, the round's warm starts) failed its own checksum,
    so every such warm start fell back to cold."""
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _required(metadata: Mapping[str, Any], key: str, kind: type) -> Any:
    if key not in metadata or not isinstance(metadata[key], kind):
        raise ValueError(f"model.json has no valid {key!r}.")
    return metadata[key]


def load_model(path: str | Path) -> FittedModel:
    """Read a model written by ``save_model``; anything else raises ``ValueError``."""
    directory = Path(path)
    with open(directory / _METADATA, encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict) or metadata.get("format") != MODEL_FORMAT:
        raise ValueError(f"{directory} is not a {MODEL_FORMAT!r} model.")
    model_names = tuple(_required(metadata, "model_names", list))
    trait_types = tuple(TraitType(value) for value in _required(metadata, "trait_types", list))
    covariate_names = tuple(_required(metadata, "covariate_names", list))
    shifts = _required(metadata, "predictive_intercept_shifts", list)
    gaussian_posteriors = _required(metadata, "gaussian_posteriors", list)
    draw_laws = _required(metadata, "draw_laws", list)
    terms = _required(metadata, "certificate_terms", list)
    fit_counts = {str(name): int(count) for name, count in _required(metadata, "fit_counts", dict).items()}
    refusals = tuple(str(reason) for reason in _required(metadata, "refusals", list))
    provenance = _required(metadata, "provenance", dict)
    names = _required(metadata, "arrays", list)
    if not len(model_names) == len(trait_types) == len(shifts) == len(gaussian_posteriors) == len(draw_laws):
        raise ValueError("model.json lists models, trait types, intercept shifts and draw laws of different lengths.")
    # Legacy v3 artifacts have no checksum; new artifacts bind every saved numerical value. Checked before the archive
    # is opened, so arrays.npz of another save, or damaged, is this ValueError rather than a zipfile error.
    if "arrays_sha256" in metadata:
        if metadata["arrays_sha256"] != _arrays_sha256(directory / _ARRAYS):
            raise ValueError("arrays.npz content checksum does not match model.json")
    with np.load(directory / _ARRAYS, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(names):
            raise ValueError("arrays.npz does not hold exactly the arrays model.json lists.")
        arrays = {name: np.array(archive[name]) for name in archive.files}
    scoring = tuple(
        ScoringModel(
            **{field_name: arrays[f"scoring/{index}/{field_name}"] for field_name in _SCORING_FIELDS},
            posterior_draws=law_from_arrays(str(draw_laws[index]), {
                name[len(f"scoring/{index}/{_DRAW_LAW_PREFIX}/"):]: values for name, values in arrays.items()
                if name.startswith(f"scoring/{index}/{_DRAW_LAW_PREFIX}/")
            }),
            trait_type=trait_type,
            predictive_intercept_shift=float(shift),
            gaussian_posterior=gaussian_posteriors[index],
        )
        for index, (trait_type, shift) in enumerate(zip(trait_types, shifts))
    )
    hyperparameters = tuple(
        MixtureHyperparameters(
            coefficients=arrays[f"hyperparameters/{index}/coefficients"],
            log_smoothing=arrays[f"hyperparameters/{index}/log_smoothing"],
        )
        for index in range(len(model_names))
    )
    return FittedModel(
        model_names=model_names,
        covariate_names=covariate_names,
        covariate_columns=arrays["covariate_columns"],
        scoring=scoring,
        noise_variance=arrays["noise_variance"],
        hyperparameters=hyperparameters,
        certificate={name: arrays[f"certificate/{name}"] for name in terms},
        fit_counts=fit_counts,
        refusals=refusals,
        provenance=Provenance(
            code_digest=str(provenance["code_digest"]),
            store_digest=str(provenance["store_digest"]),
            sites_digest=str(provenance["sites_digest"]),
            cohort_digest=str(provenance["cohort_digest"]),
            offset_digest=str(provenance["offset_digest"]),
            problem_digest=str(provenance["problem_digest"]),
            prior_digest=str(provenance["prior_digest"]),
        ),
    )


class StoreCodeBlocks:
    """A ``DosageStore`` as ``fast_scoring.CodeBlockSource``: its own read-ahead ring (charged to the ledger by the
    store's reader), all samples."""

    owns_buffers = True

    def __init__(self, store: DosageStore, budget: ComputeBudget) -> None:
        self.store = store
        self.budget = budget

    @property
    def sample_count(self) -> int:
        return int(self.store.n_samples)

    def iter_code_blocks(self, variant_ranges, buffers):
        yield from self.store.iter_codes(variant_ranges, None, self.budget)


@dataclass(frozen=True)
class Prediction:
    """Predictions [samples, models] for the scored samples.

    ``genetic`` holds the posterior-mean genetic scores and their K-draw variances under each model's drawing law
    (``fast_scoring``: the posterior's on the full-data route, the fitted product approximation's on the mean-field
    route, so a spread reported here is the posterior's only in the first case);
    ``linear_predictor`` adds the intercept and covariate effects. ``predictive_mean`` is the linear predictor for a
    quantitative trait and P(y = 1) for a binary one; ``predictive_variance`` is the joint linear-predictor variance plus the noise
    variance for a quantitative trait and p(1 - p) for a binary one.
    """

    genetic: GeneticScores
    linear_predictor: F64Array
    predictive_mean: F64Array
    predictive_variance: F64Array


def _checked_people(store: DosageStore, sample_indices: NDArray, covariates: NDArray, names: Sequence[str]) -> tuple[NDArray, F64Array]:
    """The people's store columns and covariates, refused unless each is one person of the store with every covariate."""
    samples, values = np.asarray(sample_indices), np.asarray(covariates, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0 or samples.dtype.kind not in "iu":
        raise InputError("sample_indices must be a vector of integer store columns (a mask's are np.flatnonzero(mask)).")
    if samples.min() < 0 or samples.max() >= store.n_samples:
        raise InputError(f"sample_indices must be columns of the store, 0 to {store.n_samples - 1}.")
    if np.unique(samples).size != samples.size:
        raise InputError("sample_indices names a store column more than once.")
    if values.shape != (samples.size, len(names)):
        raise InputError(f"covariates must be [{samples.size} people, {len(names)} covariates {list(names)}], not {list(values.shape)}.")
    missing = [name for name, column in zip(names, values.T) if not np.all(np.isfinite(column))]
    if missing:
        raise InputError(f"covariates {missing} have values that are not finite; every person scored needs every covariate.")
    return samples.astype(np.int64), values


def predict(model: FittedModel, store: DosageStore, sample_indices: np.ndarray, covariates: F64Array, budget: ComputeBudget) -> Prediction:
    """Score ``model`` on the store samples ``sample_indices``, whose covariates are ``covariates`` in the model's
    ``covariate_names`` order without the intercept, from one read of the store."""
    return predict_models((model,), store, sample_indices, covariates, budget)


def predict_models(
    models: Sequence[FittedModel],
    store: DosageStore,
    sample_indices: np.ndarray,
    covariates: F64Array,
    budget: ComputeBudget,
    checkpoint: ReadCheckpoint | None = None,
) -> Prediction:
    """Score every model of every fitted model in ``models`` from one read of the store: the columns of the returned
    arrays are the models' ``model_names`` in order, ``models[0]``'s first.

    The fitted models were saved separately (each its own fit, certificate and provenance) but must share the
    covariates (the same ``covariate_names``, which ``covariates`` follows without the intercept) and the store's
    variant layout; the store read, the dominant cost of scoring, is then paid once for all of them. ``checkpoint``
    keeps that read part way through, so a restart reads only its rest (``fast_scoring.score_genetic``).
    """
    if not models:
        raise ValueError("scoring needs at least one fitted model.")
    covariate_names = models[0].covariate_names
    layout = sites_digest(store.root)
    complete_store_digest = None
    for model in models:
        require_scorable(model)
        if layout != model.provenance.sites_digest:
            raise InputError(f"{store.root} has a different variant layout than the store the model was fitted on.")
        if not portable(store.root, read_manifest(store.root)):
            if complete_store_digest is None:
                complete_store_digest = store_digest(store.root)
            if complete_store_digest != model.provenance.store_digest:
                raise InputError("Legacy or build-unspecified store cannot score new samples: reconvert with exact allele identities and a genome build")
        if model.covariate_names != covariate_names:
            raise ValueError("models scored in one read must share their covariate names.")
    names = [name for model in models for name in model.model_names]
    scorings = tuple(scoring for model in models for scoring in model.scoring)
    noise_variance = np.concatenate([np.asarray(model.noise_variance, dtype=np.float64) for model in models])
    samples, covariate_matrix = _checked_people(store, sample_indices, covariates, covariate_names)
    for index, scoring in enumerate(scorings):
        if not scoring.draw_count:
            raise ValueError(f"model {names[index]!r} has no posterior draws, so no predictive variance.")
    fixed_design = np.column_stack([np.ones(samples.size), covariate_matrix])
    linear_variances = np.empty((samples.size, len(scorings)))

    def linear_variance(index: int, mean_scores: F64Array, draw_scores: F64Array) -> None:
        # Each draw's move of the linear predictor, its genetic score's and its covariate coefficients' together, formed
        # while the draw scores are in the scorer's accumulator (none is kept).
        scoring = scorings[index]
        deviations = draw_scores - mean_scores[:, None]
        deviations += fixed_design @ (scoring.covariate_draws - scoring.alpha[:, None])
        linear_variances[:, index] = np.mean(deviations * deviations, axis=1) + np.einsum(
            "ij,jk,ik->i", fixed_design, scoring.covariate_covariance, fixed_design
        )

    genetic = score_genetic(
        StoreCodeBlocks(store, budget), ScoringPlan.from_models(scorings), budget, samples, draws="variance", reduce=linear_variance, checkpoint=checkpoint
    )
    linear_predictor = score_linear_predictor(genetic.means, covariate_matrix, scorings)
    predictive_mean = np.empty_like(linear_predictor)
    predictive_variance = np.empty_like(linear_predictor)
    for index, scoring in enumerate(scorings):
        linear_variance_values = linear_variances[:, index]
        if scoring.trait_type == TraitType.BINARY:
            probability = posterior_predictive_probability(
                linear_predictor[:, index], linear_variance_values, scoring.predictive_intercept_shift
            )
            predictive_mean[:, index] = probability
            predictive_variance[:, index] = probability * (1.0 - probability)
        else:
            predictive_mean[:, index] = linear_predictor[:, index]
            predictive_variance[:, index] = linear_variance_values + noise_variance[index]
    if not all(np.all(np.isfinite(values)) for values in (genetic.means, linear_predictor, predictive_mean, predictive_variance)) or np.any(predictive_variance < 0):
        raise ValueError("Non-finite predictions or invalid predictive variances; scoring result quarantined")
    return Prediction(genetic=genetic, linear_predictor=linear_predictor, predictive_mean=predictive_mean, predictive_variance=predictive_variance)


def write_predictions(model_path: str | Path, store_path: str | Path, people_path: str | Path, output_path: str | Path, budget: ComputeBudget) -> None:
    """``sv-pgs score``: score the people of an NPZ file holding ``sample_indices`` [n], their store columns,
    ``covariates`` [n, k] without the intercept and, unless the model has none, the k ``covariate_names``, the model's in
    any order; write an NPZ of ``model_names``, whether each model ``converged``, ``sample_indices`` and the prediction's
    arrays [n, models], the people in the order given. An existing output is never overwritten."""
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(f"{output} exists; predictions are never overwritten.")
    model = load_model(model_path)
    model.warn_unconverged()
    people = read_arrays(people_path, ("sample_indices", "covariates"), ("covariate_names",))
    if model.covariate_names and "covariate_names" not in people:
        raise InputError(
            f"{people_path} does not name its covariates: add covariate_names=np.array({list(model.covariate_names)}) to it. "
            "This is the model's order; if the file's columns are in another order, give the names in the file's order."
        )
    names, values = [str(name) for name in np.atleast_1d(people.get("covariate_names", []))], people["covariates"]
    if sorted(names) != sorted(model.covariate_names):
        raise InputError(f"{people_path} has the covariates {names}; the model's are {list(model.covariate_names)}.")
    if values.ndim == 2 and values.shape[1] == len(names):
        values = values[:, [names.index(name) for name in model.covariate_names]]
    with DosageStore.open(store_path) as store:
        prediction = predict(model, store, people["sample_indices"], values, budget)
    with open(output, "xb") as handle:
        np.savez(
            handle,
            model_names=np.array(model.model_names),
            converged=model.converged,
            sample_indices=people["sample_indices"],
            genetic_mean=prediction.genetic.means,
            genetic_variance=prediction.genetic.variances,
            draw_counts=np.array(prediction.genetic.draw_counts, dtype=np.int64),
            linear_predictor=prediction.linear_predictor,
            predictive_mean=prediction.predictive_mean,
            predictive_variance=prediction.predictive_variance,
        )
        handle.flush()
        os.fsync(handle.fileno())
