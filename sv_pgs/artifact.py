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
import shutil
import struct
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Mapping, Sequence

import numpy as np
from scipy import stats

from sv_pgs._typing import BoolArray, F64Array, NDArray
from sv_pgs.binary_likelihood import posterior_predictive_probability
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import InputError, TraitType
from sv_pgs.dosage_store import DosageStore, read_manifest
from sv_pgs.draw_laws import LEVEL, SampledDraws, range_of
from sv_pgs.effect_law import SavedLaw
from sv_pgs.effects_by_type import REPORT, effect_report
from sv_pgs.fast_scoring import (
    BatchReducer,
    GeneticScores,
    ScoringModel,
    ScoringPlan,
    score_genetic,
    score_linear_predictor,
)
from sv_pgs.finished import layout_digest, named_digest, portable, tree_digest
from sv_pgs.model_acceptance import SIZE_OPEN, acceptance, ending_notes, failures, found_nothing, subset_refusals, what_was_left
from sv_pgs.scale_mixture import MixtureHyperparameters


def read_arrays(path: str | Path, names: Sequence[str], optional: Sequence[str] = ()) -> dict[str, NDArray]:
    """The arrays of an NPZ file that must hold ``names``, may hold ``optional`` and holds nothing else."""
    known = {*names, *optional}
    try:
        with np.load(path, allow_pickle=False) as archive:
            held = set(archive.files)
            if set(names) <= held <= known:
                return {name: archive[name] for name in held}
    except (ValueError, AttributeError, TypeError) as error:
        objects = " Save text as text, as in np.array(names, dtype=str)." if "allow_pickle" in str(error) else ""
        raise InputError(f"{path} is not an NPZ file of plain arrays: {error}.{objects}") from error
    raise _other_names(path, held, names, optional)


def _other_names(path: str | Path, held: set[str], names: Sequence[str], optional: Sequence[str] = ()) -> InputError:
    also = f" and may hold {sorted(optional)}" if optional else ""
    return InputError(
        f"{path} must hold {sorted(names)}{also}, nothing else; missing {sorted(set(names) - held)}, not expected {sorted(held - {*names, *optional})}."
    )


_ENTRY = struct.Struct("<4s5H3I2H")
"""What a ZIP archive has before each entry's name, last the lengths of the name and of the fields after it (APPNOTE 4.3.7)."""
_ALIGNMENT_FIELD = 0xD935
"""The field after a name that only fills up to where the data should begin, as Android's zipalign writes it."""


def write_archive(handle: BinaryIO, arrays: Mapping[str, NDArray]) -> None:
    """``arrays`` as the NPZ file ``numpy.savez`` writes, except that the numbers of each begin at a multiple of 64 bytes, for ``map_archive``."""
    with zipfile.ZipFile(handle, "w") as archive:
        for name, values in arrays.items():
            entry = zipfile.ZipInfo(f"{name}.npy")
            entry.CRC = 0  # as opening it will set it: the header's length is asked before
            field = struct.Struct("<HH")
            filled = -(handle.tell() + len(entry.FileHeader(zip64=True)) + field.size) % np.lib.format.ARRAY_ALIGN
            entry.extra = field.pack(_ALIGNMENT_FIELD, filled) + bytes(filled)
            with archive.open(entry, "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(values), version=(1, 0), allow_pickle=False)


def map_archive(path: str | Path, names: Sequence[str]) -> dict[str, NDArray]:
    """The arrays of an NPZ file that ``write_archive`` wrote and that must hold just ``names``. They are parts of one map of the file, whose pages the system
    takes back when it needs the memory. What is written to them stays in memory."""
    whole, arrays = np.memmap(path, dtype=np.uint8, mode="c"), {}
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            with archive.open(entry) as member:
                np.lib.format.read_magic(member)
                shape, by_columns, dtype = np.lib.format.read_array_header_1_0(member)
                *_fixed, name, fields = _ENTRY.unpack_from(whole, entry.header_offset)
                start = entry.header_offset + _ENTRY.size + name + fields + member.tell()
            arrays[entry.filename.removesuffix(".npy")] = np.ndarray(shape, dtype, whole, start, order="F" if by_columns else "C")
    if arrays.keys() != set(names):
        raise _other_names(path, set(arrays), names)
    return arrays


LOGGER = logging.getLogger(__name__)

MODEL_FORMAT = "svpgs-model v13"
_METADATA = "model.json"
_ARRAYS = "arrays.npz"
_SCORING_FIELDS = ("store_rows", "signed_means", "signed_scales", "coefficients", "alpha", "covariate_draws", "covariate_spread")
_RANGES_AT_ONCE = 4096
"""The people whose draws are copied and sorted together."""
_DRAW_LAW_PREFIX = "draw_law"
"""Each scoring model's draw law is saved as its arrays under this name: a mixture's parameters, or a sampled posterior's draws themselves."""


@dataclass(frozen=True)
class Provenance:
    """SHA-256 digests of what produced a model, no identifiers: the ``sv_pgs`` sources, the store's contents, its allele
    identities and transformations (``sites_digest``: any store scored with the model must have the same), the training cohort in
    any order (``fit_model.cohort_seed``), the whole problem in its own order (``problem_digest``), the records' log
    reliabilities (``offset_digest``), and each model's prior schema, without which its saved coefficients name no density."""

    code_digest: str
    store_digest: str
    sites_digest: str
    cohort_digest: str
    offset_digest: str
    problem_digest: str
    prior_digest: str


def code_digest() -> str:
    """SHA-256 over every ``sv_pgs`` source file, the cards' kernels among them, in path order, each prefixed by its path."""
    package = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(path for path in package.rglob("*") if path.suffix in (".py", ".cu", ".h")):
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
    """SHA-256 of the fitting problem beyond the code and the store: each cohort row's (research ID, store column) in row order,
    the covariate values, and every model's name, trait type, covariate columns, training mask and targets. Outside its training set
    a target only says whether the person is held out or has none, NaN: the genotypes of those without one count in the fit
    (``stage2_wiring.model_groups``)."""
    mask, values = np.asarray(training, dtype=bool), np.asarray(targets, dtype="<f8")
    return named_digest(
        {
            "binding": np.array([f"{research_id}\t{column}" for research_id, column in zip(research_ids, np.asarray(store_columns).tolist())]),
            "model_names": np.array(list(model_names)),
            "trait_types": np.array([trait_type.value for trait_type in trait_types]),
            "covariate_names": np.array(list(covariate_names)),
            "covariate_columns": np.asarray(covariate_columns, dtype=bool),
            "covariates": np.asarray(covariates, dtype="<f8"),
            "training": mask,
            "targets": np.where(mask, values, 0.0),
            "held_out": np.isfinite(values) & ~mask,
            "draw_count": str(int(draw_count)),
            "seed": str(int(seed)),
        }
    )


@dataclass(frozen=True)
class FittedModel:
    """One fitted model per (trait, fold) training set, in ``model_names`` order. ``covariate_columns`` [models, covariates] says
    which of ``covariate_names`` each adjusted for; alpha is exactly 0 on the others. ``certificate`` holds the certificate's terms
    as arrays over the models, ``refusals`` why trial steps were refused or a model is the null genetic one. ``noise_variance``
    enters a quantitative model's predictive variance."""

    model_names: tuple[str, ...]
    covariate_names: tuple[str, ...]
    covariate_columns: BoolArray
    scoring: tuple[ScoringModel, ...]
    noise_variance: F64Array
    hyperparameters: tuple[MixtureHyperparameters | SavedLaw, ...]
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
        # 0 is an estimate, not a floor: covariates can explain a model's training targets exactly.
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
        for name, values in self.certificate.items():
            term = np.asarray(values)
            if term.shape[:1] != (model_count,):
                raise ValueError(f"certificate term {name!r} needs one entry per model.")
            # A padded term carries NaN past each model's count, so only the kind is checked, never finiteness.
            if name == "untried_weights":
                if term.dtype.kind != "U":
                    raise ValueError("certificate term 'untried_weights' must hold each model's names as text.")
            elif term.dtype.kind not in "fiub":
                raise ValueError(f"certificate term {name!r} must be a numeric or boolean array.")

    @property
    def trait_types(self) -> tuple[TraitType, ...]:
        return tuple(model.trait_type for model in self.scoring)

    @property
    def converged(self) -> BoolArray:
        """Per model, whether its fit met its own stopping criterion and left no penalty weight untried, or whether the law it learned from samples has settled. Where False, the
        model is the best state the fit reached."""
        return np.asarray(self.certificate["outer_criterion_met"], dtype=bool)

    @property
    def failed(self) -> dict[str, str]:
        """The models without a fit, each with the reason. Such a model has no effects and is never scored."""
        return {name: reason for name, reason in zip(self.model_names, failures(self.refusals, len(self.model_names))) if reason}

    def warn_endings(self) -> None:
        """One warning for each model whose fit failed or did not converge, with the fit's own reasons, or that converged
        with something left to say (``ending_notes``)."""
        failed = self.failed
        for index, converged in enumerate(self.converged):
            if self.model_names[index] in failed:
                LOGGER.error("%s FAILED: it has no effects and is never scored; %s", self.model_names[index], failed[self.model_names[index]])
                continue
            own, notes, searched = f"model {index}: ", ending_notes(self.certificate, index), bool(self.certificate["penalty_weights"][index])
            reasons = [reason.removeprefix(own) for reason in self.refusals if reason.startswith(own)]
            if not searched and self.certificate["effective_effects"][index] == 0.0:  # ``null_fit``
                LOGGER.warning("%s has no genetic score, only what its covariates say: %s", self.model_names[index], "; ".join(reasons))
                continue
            if not converged and searched:
                notes = [what_was_left(self.certificate, index), *notes]
            # A search that converged also leaves notes of trials that nobody needs.
            notes += [reason for reason in reasons if not converged or not searched or reason.startswith(SIZE_OPEN)]
            if converged and not notes:
                continue
            LOGGER.warning("%s %s", self.model_names[index], "; ".join((
                "converged at the place it reached" if converged
                else "DID NOT CONVERGE: its effects and scores are the best state the fit reached, not its solution, so compare its scores with the trait in "
                "people who weren't in the fit before you use them", *notes,
            )))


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


def with_fit(models: Sequence[FittedModel]) -> tuple[list[FittedModel], dict[str, str]]:
    """``models`` without those whose fit failed, which are never scored, and these by name, each with the reason. Refused where none is left."""
    left, failed = [], {}
    for model in models:
        own = model.failed
        failed |= own
        if len(own) < len(model.model_names):
            left.append(model_subset(model, [name for name in model.model_names if name not in own]) if own else model)
    if not left:
        raise InputError(f"no model has a fit, so there is nothing to score. {'; '.join(f'{name} FAILED: {reason}' for name, reason in failed.items())}")
    return left, failed


def model_part(model: FittedModel, name: str, kept_records: BoolArray, part_name: str) -> FittedModel:
    """Model ``name`` of ``model`` on the store records that ``kept_records`` marks, as a model of its own named ``part_name``:
    the same effects and draws there, and all else unchanged. A genetic score is a sum over its records, so the part's is
    exactly the share of ``name``'s that these records carry."""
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


@contextmanager
def _staging(target: Path) -> Iterator[Path]:
    """A new directory beside ``target`` to write it in before a rename puts it in place; gone at the exit, so a write
    that failed leaves nothing."""
    target.parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def save_model(path: str | Path, model: FittedModel) -> None:
    """Write ``model`` to ``path``, a new directory or an empty one, atomically."""
    target = Path(path)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"{target} exists; a model is never overwritten.")
    if any(scoring.constant is not None for scoring in model.scoring):
        raise ValueError("a model carried over to other people's records is made from the saved one each time.")
    arrays: dict[str, np.ndarray] = {"noise_variance": model.noise_variance, "covariate_columns": np.asarray(model.covariate_columns)}
    for index, scoring in enumerate(model.scoring):
        for field_name in _SCORING_FIELDS:
            arrays[f"scoring/{index}/{field_name}"] = getattr(scoring, field_name)
        for name, values in scoring.posterior_draws.arrays().items():
            arrays[f"scoring/{index}/{_DRAW_LAW_PREFIX}/{name}"] = values
    for index, hyperparameters in enumerate(model.hyperparameters):
        arrays |= {f"hyperparameters/{index}/{field.name}": getattr(hyperparameters, field.name) for field in fields(hyperparameters)}
    for name, values in model.certificate.items():
        arrays[f"certificate/{name}"] = np.asarray(values)
    metadata = {
        "acceptance": acceptance(model.certificate, model.refusals),
        "format": MODEL_FORMAT,
        "model_names": list(model.model_names),
        "trait_types": [trait_type.value for trait_type in model.trait_types],
        "covariate_names": list(model.covariate_names),
        "predictive_intercept_shifts": [scoring.predictive_intercept_shift for scoring in model.scoring],
        "genetic_variances": [scoring.genetic_variance for scoring in model.scoring],
        "draw_spreads": [scoring.draw_spread for scoring in model.scoring],
        "fit_counts": {name: int(count) for name, count in model.fit_counts.items()},
        "refusals": list(model.refusals),
        "provenance": asdict(model.provenance),
        "arrays": sorted(arrays),
    }
    with _staging(target) as staging:
        with open(staging / _ARRAYS, "wb") as handle:
            write_archive(handle, arrays)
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
    """The SHA-256 of arrays.npz, which ``save_model`` writes and ``load_model`` checks. ``finished.file_digest`` cannot
    serve: under a mounted bucket it is the object's generation, size and CRC32C."""
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_model(path: str | Path) -> FittedModel:
    """Read a model written by ``save_model``; anything else raises ``InputError``. Its arrays are a map of their file, so a model of many traits takes
    the memory of those being scored."""
    directory = Path(path)
    source = directory / _METADATA
    try:
        return _read_model(directory, json.loads(source.read_text(encoding="utf-8")))
    except InputError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        # arrays.npz has passed its checksum before any of it is used, so what does not fit together is model.json's.
        raise InputError(f"{source} is damaged: {type(error).__name__}: {error}") from error


def _law(arrays: Mapping[str, np.ndarray], index: int) -> MixtureHyperparameters | SavedLaw:
    kind = SavedLaw if f"hyperparameters/{index}/numbers" in arrays else MixtureHyperparameters
    return kind(**{field.name: arrays[f"hyperparameters/{index}/{field.name}"] for field in fields(kind)})


def _read_model(directory: Path, metadata: Mapping[str, Any]) -> FittedModel:
    if metadata.get("format") != MODEL_FORMAT:
        raise InputError(f"{directory} is not a {MODEL_FORMAT!r} model (its format is {metadata.get('format')!r}); fit it again with this version.")
    # Checked before the archive is opened, so arrays.npz of another save, or damaged, is this error and not a zipfile's.
    if metadata["arrays_sha256"] != _arrays_sha256(directory / _ARRAYS):
        raise InputError(f"{directory / _ARRAYS} is damaged or of another model: its checksum is not the one in model.json.")
    arrays = map_archive(directory / _ARRAYS, metadata["arrays"])
    scoring = tuple(
        ScoringModel(
            **{field_name: arrays[f"scoring/{index}/{field_name}"] for field_name in _SCORING_FIELDS},
            posterior_draws=SampledDraws.from_arrays({
                name[len(f"scoring/{index}/{_DRAW_LAW_PREFIX}/"):]: values for name, values in arrays.items()
                if name.startswith(f"scoring/{index}/{_DRAW_LAW_PREFIX}/")
            }),
            trait_type=TraitType(trait_type),
            predictive_intercept_shift=float(shift),
            genetic_variance=float(genetic),
            draw_spread=None if spread is None else float(spread),
        )
        for index, (trait_type, shift, genetic, spread) in enumerate(zip(
            metadata["trait_types"], metadata["predictive_intercept_shifts"], metadata["genetic_variances"], metadata["draw_spreads"], strict=True,
        ))
    )
    return FittedModel(
        model_names=tuple(metadata["model_names"]),
        covariate_names=tuple(metadata["covariate_names"]),
        covariate_columns=arrays["covariate_columns"],
        scoring=scoring,
        noise_variance=arrays["noise_variance"],
        hyperparameters=tuple(_law(arrays, index) for index in range(len(scoring))),
        certificate={name.removeprefix("certificate/"): values for name, values in arrays.items() if name.startswith("certificate/")},
        fit_counts=metadata["fit_counts"],
        refusals=tuple(metadata["refusals"]),
        provenance=Provenance(**metadata["provenance"]),
    )


@dataclass(frozen=True)
class MeanScores:
    """Posterior-mean genetic scores and linear predictors (with the intercept and covariates), [samples, ``model_names``]. The
    models without a fit have no column: ``failed`` names them, each with the reason."""

    model_names: tuple[str, ...]
    failed: dict[str, str]
    genetic: F64Array
    linear_predictor: F64Array


@dataclass(frozen=True)
class Prediction:
    """Predictions [samples, ``model_names``]. The models without a fit have no column: ``failed`` names them, each with the reason.
    ``genetic`` holds the posterior-mean scores and their variances over K draws of the
    fitted law (``fast_scoring``), and ``genetic_range`` [2, samples, models] the ends of each score's range (``draw_laws.range_of``): for the
    genetic value alone, so the trait's noise isn't in it. ``linear_predictor`` adds the intercept and the covariates. ``predictive_mean`` is that for a
    quantitative trait and P(y = 1) for a binary one, over the covariates' own variance and one genetic variance for everyone
    (``ScoringModel.genetic_variance``); ``predictive_variance`` is the predictor's variance over the draws plus the noise's, or p (1 - p)."""

    model_names: tuple[str, ...]
    failed: dict[str, str]
    genetic: GeneticScores
    genetic_range: F64Array
    linear_predictor: F64Array
    predictive_mean: F64Array
    predictive_variance: F64Array


class NonFinitePredictions(InputError):
    """A model's coefficients and a person's covariates overflowed a float64: the model has no usable score."""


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


def _checked_store(models: Sequence[FittedModel], store: DosageStore) -> None:
    """Refuse a store whose records are not the training store's: the same variants, alleles, order and dosage units
    (``finished.layout_digest``). A store that does not record its alleles must be the training store itself."""
    layout, whole = sites_digest(store.root), None
    for model in models:
        if layout != model.provenance.sites_digest:
            raise InputError(
                f"{store.root} has a different variant layout than the store the model was fitted on: a model scores only a store "
                "with the same variants, alleles, order and dosage units."
            )
        if not portable(store.root, read_manifest(store.root)):
            whole = whole or store_digest(store.root)
            if whole != model.provenance.store_digest:
                raise InputError(
                    f"{store.root} does not record its alleles and genome build, so only the store the model was fitted on can be "
                    "scored, and this is another."
                )


def _scores(
    models: Sequence[FittedModel], store: DosageStore, samples: NDArray, covariates: F64Array, budget: ComputeBudget,
    reduce: BatchReducer | None,
) -> tuple[GeneticScores, F64Array]:
    """The genetic scores, with variances if ``reduce`` reads the draws, and the linear predictors of every model."""
    scorings = tuple(scoring for model in models for scoring in model.scoring)
    genetic = score_genetic(store, ScoringPlan.from_models(scorings), budget, samples, variances=reduce is not None, reduce=reduce)
    linear_predictor = score_linear_predictor(genetic.means, covariates, scorings)
    if not np.all(np.isfinite(linear_predictor)):
        raise NonFinitePredictions("a prediction is not finite: a person's covariates or the model's effects are too large.")
    return genetic, linear_predictor


def predict_models(
    models: Sequence[FittedModel],
    store: DosageStore,
    sample_indices: NDArray,
    covariates: F64Array,
    budget: ComputeBudget,
) -> MeanScores:
    """The mean scores of every model with a fit of every fitted model in ``models``, in order, from one read of the store.

    The fitted models were saved separately but must share their covariates (``covariate_names``, which ``covariates``
    follows without the intercept). ``sample_indices`` are ascending."""
    if any(model.covariate_names != models[0].covariate_names for model in models):
        raise ValueError("models scored in one read must share their covariate names.")
    models, failed = with_fit(models)
    _checked_store(models, store)
    samples, values = _checked_people(store, sample_indices, covariates, models[0].covariate_names)
    genetic, linear_predictor = _scores(models, store, samples, values, budget, None)
    return MeanScores(tuple(name for model in models for name in model.model_names), failed, genetic.means, linear_predictor)


def predict(model: FittedModel, store: DosageStore, sample_indices: NDArray, covariates: F64Array, budget: ComputeBudget) -> Prediction:
    """Score the models of ``model`` that have a fit on the store columns ``sample_indices``, distinct and in any order, whose covariates are
    ``covariates`` in the model's ``covariate_names`` order without the intercept, from one read of the store. A model whose
    search did not settle (``prior_settled``) has no variances and no ranges (NaN) unless its posterior was ``sampled``: its draws spread about the state it stopped at, not about
    a solution, where sampled ones spread as the posterior at the prior it returns. One
    that found nothing (``found_nothing``) has none of its genetic scores, near 0 and no measure of what it missed; its
    predictive variance stands, since what a fit does not explain is in its noise."""
    (model,), failed = with_fit([model])
    _checked_store([model], store)
    samples, values = _checked_people(store, sample_indices, covariates, model.covariate_names)
    drawless = [name for name, scoring in zip(model.model_names, model.scoring) if not scoring.draw_count]
    if drawless:
        raise ValueError(f"models {drawless} have no posterior draws, so no predictive variance.")
    order = np.argsort(samples)
    samples, values = samples[order], values[order]
    design = np.column_stack([np.ones(samples.size), values])
    variances = np.empty((samples.size, len(model.scoring)))
    ends = np.empty((2, *variances.shape))

    def linear_variance(index: int, deviations: F64Array) -> None:
        for part in np.array_split(np.arange(samples.size), -(-samples.size // _RANGES_AT_ONCE)):
            ends[:, part, index] = range_of(deviations[:, part[0] : part[-1] + 1].T)
        # A draw moves the linear predictor by its genetic score's and its covariate coefficients' moves together.
        scoring = model.scoring[index]
        deviations += (scoring.covariate_draws - scoring.alpha[:, None]).T @ design.T
        variances[:, index] = np.einsum("ki,ki->i", deviations, deviations) / deviations.shape[0]
        variances[:, index] += np.sum(np.square(design @ scoring.covariate_spread), axis=1) + scoring.missing_variance

    genetic, linear_predictor = _scores([model], store, samples, values, budget, linear_variance)
    if not np.all(np.isfinite(variances)):
        raise NonFinitePredictions("a variance is not finite: a person's covariates or the model's effects are too large.")
    predictive_mean, predictive_variance = linear_predictor.copy(), variances + model.noise_variance
    for index, scoring in enumerate(model.scoring):
        if scoring.trait_type == TraitType.BINARY:
            of_covariates = np.square(design @ scoring.covariate_spread).sum(axis=1)
            probability = posterior_predictive_probability(linear_predictor[:, index], of_covariates + scoring.genetic_variance, scoring.predictive_intercept_shift)
            predictive_mean[:, index], predictive_variance[:, index] = probability, probability * (1.0 - probability)
    if not np.all(np.isfinite(predictive_variance)) or np.any(predictive_variance < 0.0):
        raise ValueError("the predictive variance is not finite and non-negative.")
    known = np.asarray(model.certificate["prior_settled"], dtype=bool) | np.asarray(model.certificate["sampled"], dtype=bool)
    missing = np.array([scoring.missing_variance for scoring in model.scoring])
    genetic.variances[:] += missing
    # What the people's records lack is a sum over many of them, so nearly normal, and independent of the draws: it lengthens each side of a range as variances add up.
    ends += np.array([-1.0, 1.0])[:, None, None] * (np.hypot(ends, stats.norm.ppf(0.5 * (1.0 + LEVEL)) * np.sqrt(missing)) - np.abs(ends))
    ends += genetic.means
    for unknown in (genetic.variances, *ends):
        unknown[:, ~known | found_nothing(model.certificate)] = np.nan
    predictive_variance[:, ~known] = np.nan
    given = np.argsort(order)
    return Prediction(
        model_names=model.model_names, failed=failed,
        genetic=GeneticScores(genetic.means[given], genetic.variances[given]), genetic_range=ends[:, given], linear_predictor=linear_predictor[given],
        predictive_mean=predictive_mean[given], predictive_variance=predictive_variance[given],
    )


def write_effects(model_path: str | Path, store_path: str | Path, people_path: str | Path, output_path: str | Path, budget: ComputeBudget) -> dict[str, str]:
    """``sv-pgs effects``: what the model says about each type of variant (``effects_by_type``), as a table, over the people of an NPZ file
    holding ``sample_indices`` [n], their store columns, and, for effects of yes/no traits on the liability scale, the ``prevalence`` [models] of
    each trait in the population, NaN for the others. Returns the models without a fit, which have no line, each with the reason. An
    existing output is never overwritten."""
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(f"{output} exists; a report is never overwritten.")
    model = load_model(model_path)
    model.warn_endings()
    # The file of the people to score will do: their covariates count for nothing here.
    given = read_arrays(people_path, ("sample_indices",), ("prevalence", "covariates", "covariate_names"))
    people, prevalence = np.unique(np.asarray(given["sample_indices"], dtype=np.int64)), given.get("prevalence")
    if prevalence is not None and np.shape(prevalence) != (len(model.model_names),):
        raise InputError(f"{people_path} needs one prevalence for each of the {len(model.model_names)} models.")
    names = model.model_names
    (model,), failed = with_fit([model])
    if prevalence is not None:
        prevalence = np.asarray(prevalence)[[names.index(name) for name in model.model_names]]
    with DosageStore.open(store_path) as store:
        _checked_store([model], store)
        if people.size < 2 or people[0] < 0 or people[-1] >= store.n_samples:
            raise InputError(f"{people_path}: sample_indices must be two or more columns of the store's {store.n_samples}.")
        lines = effect_report(model.model_names, model.scoring, model.hyperparameters, model.noise_variance, np.asarray(model.certificate["prior_settled"], dtype=bool), found_nothing(model.certificate), store, people, prevalence, budget.host_bytes // 2, budget.cpu_threads)
    with _staging(output) as staging:
        (staging / output.name).write_text("".join("\t".join(f"{cell:.6g}" if isinstance(cell, float) else str(cell) for cell in line) + "\n" for line in [REPORT, *lines]), encoding="utf-8")
        os.rename(staging / output.name, output)
    return failed


def write_predictions(model_path: str | Path, store_path: str | Path, people_path: str | Path, output_path: str | Path, budget: ComputeBudget) -> dict[str, str]:
    """``sv-pgs score``: score the people of an NPZ file holding ``sample_indices`` [n], their store columns,
    ``covariates`` [n, k] without the intercept and, unless the model has none, the k ``covariate_names``, the model's in
    any order; write an NPZ of ``model_names``, those with a fit, whether each model ``converged``, how many of its
    ``penalty_weights`` were ``never_tried``, ``sample_indices`` and the prediction's arrays [n, models], the people in the
    order given. The models without a fit have no column: the file names them (``failed``, ``failed_reasons``), and they are
    returned, each with the reason. An existing output is never overwritten."""
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(f"{output} exists; predictions are never overwritten.")
    model = load_model(model_path)
    model.warn_endings()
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
    model = model_subset(model, prediction.model_names)
    unsampled = ~np.asarray(model.certificate["sampled"], dtype=bool) & np.isfinite(prediction.genetic.variances).all(axis=0)
    if unsampled.any():
        LOGGER.warning(
            "genetic_variance is usually too small for %s. In simulations the score plus or minus 1.64 standard deviations held the true genetic value of 66 to 85%% "
            "of the people, not of 90%% (docs/formats.md)", ", ".join(name for name, own in zip(model.model_names, unsampled) if own),
        )
    with _staging(output) as staging:
        with open(staging / output.name, "wb") as handle:
            np.savez(
                handle,
                model_names=np.array(model.model_names),
                failed=np.array(list(prediction.failed), dtype=str),
                failed_reasons=np.array(list(prediction.failed.values()), dtype=str),
                converged=model.converged,
                penalty_weights=model.certificate["penalty_weights"],
                never_tried=model.certificate["never_tried"],
                sample_indices=people["sample_indices"],
                genetic_mean=prediction.genetic.means,
                genetic_variance=prediction.genetic.variances,
                genetic_low=prediction.genetic_range[0],
                genetic_high=prediction.genetic_range[1],
                linear_predictor=prediction.linear_predictor,
                predictive_mean=prediction.predictive_mean,
                predictive_variance=prediction.predictive_variance,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.rename(staging / output.name, output)
    return prediction.failed
