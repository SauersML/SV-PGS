"""The public entry point: a dosage store and a cohort in, a fitted model out.

Every column of ``targets`` and ``training`` is one model: a trait on one training set (a fold's training rows, or all
of a trait's observed rows); a request may hold the models of several traits. ``stage2_wiring.fit_models`` fits the
models that train on the same rows with the same covariates and likelihood as one group, on one Stage 0 with a target
column per model (``stage2_wiring.model_groups``: they share the store's passes, never a hyperparameter), each by
empirical Bayes at mean-field fixed points (``stage2_wiring``'s default inference) from its own learned prior. This
module checks the cohort, adds the provenance, and splits the certificate into per-model terms, whole-fit counts and
refusals for ``artifact.FittedModel``; ``artifact.model_subset`` takes any of its models out as a model of their own.

``FitRequest`` is the whole input of one fit, checked and normalized by its own constructor. ``fit`` takes nothing
else, so a caller that builds a request (``workspace_pipeline``'s fit step) either builds this exact object or fails
where it builds it: there is no keyword list to drift from the fitter's signature.
"""

from __future__ import annotations

import dataclasses
import hashlib
import shutil
from pathlib import Path
from typing import Sequence

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.artifact import (
    FittedModel,
    Provenance,
    code_digest,
    cohort_digest,
    offset_digest,
    problem_digest,
    save_model,
    sites_digest,
    store_digest,
)
from sv_pgs.binary_likelihood import ascertainment_offset, training_prevalence
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import TraitType
from sv_pgs.data import InputError, read_arrays
from sv_pgs.dosage_store import DosageStore
from sv_pgs.eb_monitor import EvaluationRows
from sv_pgs.full_data_fit import FitCertificate
from sv_pgs.imputation_reliability import checked_log_reliability
from sv_pgs.progress import log
from sv_pgs.restart_store import RestartStore, unit_key
from sv_pgs.stage2_wiring import fit_models
from sv_pgs.step_code import unit_digests
from sv_pgs.warm_seeds import Seed, content_digest, for_problem

# The scorer's K posterior draws, which also set every certificate tolerance (1/(2K) nats).
DRAW_COUNT = 64


@dataclasses.dataclass(frozen=True)
class CertificateParts:
    terms: dict[str, np.ndarray]
    counts: dict[str, int]
    refusals: tuple[str, ...]


def certificate_parts(certificate: FitCertificate, model_count: int) -> CertificateParts:
    """The certificate as per-model arrays, whole-fit counts and refusal reasons.

    A per-model sequence of varying length (one entry per interior weight) is padded with NaN to the longest and
    stored with ``<name>_count``, the number of valid entries of each model, so a pad is never read as a value.

    A term the fit did not record is None, which is refused here by name: an artifact says what the fit established,
    so a missing term is never written as a number (a scalar-like None reached ``int(None)`` before) and never left
    out in silence.
    """
    terms: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    refusals: tuple[str, ...] = ()
    for field in dataclasses.fields(certificate):
        value = getattr(certificate, field.name)
        if value is None:
            raise ValueError(f"certificate term {field.name!r} was not recorded by this fit; an artifact never invents one.")
        if isinstance(value, tuple) and all(isinstance(entry, str) for entry in value):
            refusals = value
        elif isinstance(value, tuple):
            lengths = np.array([np.asarray(entry).shape[0] for entry in value], dtype=np.int64)
            if lengths.shape != (model_count,):
                raise ValueError(f"certificate term {field.name!r} needs one sequence per model.")
            padded = np.full((model_count, int(lengths.max(initial=0))), np.nan)
            for model, entry in enumerate(value):
                padded[model, : lengths[model]] = entry
            terms[field.name] = padded
            terms[f"{field.name}_count"] = lengths
        elif np.ndim(value) == 0:
            counts[field.name] = int(value)
        else:
            terms[field.name] = np.asarray(value)
    return CertificateParts(terms=terms, counts=counts, refusals=refusals)


@dataclasses.dataclass(frozen=True)
class FitRequest:
    """One fit's whole input, checked and normalized here, so ``fit`` never validates a second time.

    Cohort row i is the store sample ``store_columns[i]`` with id ``research_ids[i]``; ``covariates`` [n, k] holds the
    named covariates of every model without the intercept, as ``artifact.predict`` takes them, and
    ``covariate_columns`` [models, k] the ones each model adjusts for besides the intercept; ``targets`` and
    ``training`` are [n, models], and a model's non-training targets are never read by the fit (``evaluation``'s are
    the EB monitor's, which only logs). ``log_variance_offset`` [store records] is each record's log measurement
    reliability, log r^2 <= 0, the prior's variance offset (-inf: the record carries no signal); None takes r^2 from
    the store's ``quality`` column. The fit's scratch is ``work_dir``; its restart units (``restart_store``: Stage 0
    and its LD store, the band, the codes, the EB starts and the completed models' checkpoints) are kept in
    ``restart_dir``, by default ``work_dir`` itself, which a caller places outside any directory an edit can set aside
    (``workspace_pipeline``'s fit step: the run's restart/<arm>). ``seeds`` (one per model, None for a model without one;
    ``warm_seeds``) are earlier fits whose state a model's empirical Bayes starts from, and each seeded model's
    certificate notes its seed; they move only where it starts, so the problem's digest leaves them out, while the fit's
    identity names each seed's saved model (``Seed.digest``), so a completed model is never taken for the fit from
    another start (its empirical Bayes' saved starts are resumed whatever the seed: ``fit_identity``). ``mode_seeds`` and
    ``mode_orders`` make each model's mode search the seeded one (``full_data_fit._mode_mixture``), which the identity
    names as it names the seeds.

    The fit has no measurement-object and no target-variance term: the measurement model enters as the records'
    ``log_variance_offset`` (and as the store's own recalibrated dosages), and every target is taken as measured
    exactly. A caller with a term this request has no field for cannot pass it, so nothing is dropped in silence.
    """

    store: DosageStore
    store_columns: I64Array
    covariates: F64Array
    covariate_names: tuple[str, ...]
    covariate_columns: BoolArray
    targets: F64Array
    training: BoolArray
    model_names: tuple[str, ...]
    trait_types: tuple[TraitType, ...]
    research_ids: tuple[str, ...]
    log_variance_offset: F64Array | None
    budget: ComputeBudget
    work_dir: Path
    seed: int
    # Per model, the prevalence of the population a binary model is deployed in, where its training rows are a
    # case-control sample of it (None: the training rows are the population's sample; ``binary_likelihood``: the logit
    # offset logit(K) - logit(p) moves the predictive's intercept). None for every quantitative model.
    population_prevalence: tuple[float | None, ...] | None = None
    # The prior's form (the study's 2 x 2 comparison of features by prior): True, the annotation-aware prior (the
    # store's annotations as learned smooths, beside the class densities, the frequency function and each record's
    # reliability); False, the simpler prior of the class densities, the frequency function and the reliability alone.
    annotated_prior: bool = True
    # Monitoring only (``eb_monitor``): each model's evaluation rows (its held-out fold), on which the fit logs each
    # empirical-Bayes call's genetic score beside the call's ELBO and hyperparameter move. Nothing the fit computes,
    # saves or checkpoints reads them, and the problem's digest leaves them out: a fit with them is the fit without.
    evaluation: EvaluationRows | None = None
    # The hierarchical length-by-type prior: True gives each variant class its own learned deviation from the shared
    # length smooth (``annotation_design``'s ``by_class``); False, one length curve shared by every class.
    length_by_class: bool = False
    # The LD function: True adds each record's Stage 0 LD score as a learned smooth of its prior variance
    # (``annotation_design.ld_score_annotation``); False, the prior without it.
    ld_score_prior: bool = False
    restart_dir: Path | None = None
    # Per model, the earlier fit its empirical Bayes starts from (``warm_seeds``), None for a model without one.
    seeds: tuple[Seed | None, ...] | None = None
    # The seeded mode search (``full_data_fit._mode_mixture``): per model, the saved fits whose modes start it beside its
    # seed's (``warm_seeds.start_components``; both arms' in the matched comparison), and the random orders it runs after
    # them and the ridge start (``mode_orders``, 0 to DRAW_COUNT; None: the whole-budget search, and no mode seeds).
    mode_seeds: tuple[tuple[Seed, ...], ...] | None = None
    mode_orders: int | None = None

    def __post_init__(self) -> None:
        """Check every field's rank, kind, values and agreement, and only then convert.

        Nothing is converted before it is checked, so an input never changes meaning on the way in: a float array of
        store columns or a seed is refused rather than truncated, a mask of codes is refused rather than read as
        "train on every nonzero row", and a wrong rank is named rather than raising where a shape is indexed.
        """
        set_field = object.__setattr__
        set_field(self, "covariate_names", tuple(str(name) for name in self.covariate_names))
        set_field(self, "model_names", tuple(str(name) for name in self.model_names))
        try:
            trait_types = tuple(TraitType(value) for value in self.trait_types)
        except (TypeError, ValueError) as error:
            raise InputError("trait_types must contain only 'binary' or 'quantitative'.") from error
        set_field(self, "trait_types", trait_types)
        set_field(self, "research_ids", tuple(str(research_id) for research_id in self.research_ids))
        set_field(self, "work_dir", Path(self.work_dir))
        if self.restart_dir is not None:
            set_field(self, "restart_dir", Path(self.restart_dir))
        if not isinstance(self.annotated_prior, bool):
            raise InputError("annotated_prior must be True or False.")
        if not isinstance(self.length_by_class, bool):
            raise InputError("length_by_class must be True or False.")
        if not isinstance(self.ld_score_prior, bool):
            raise InputError("ld_score_prior must be True or False.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise InputError("seed must be an integer.")
        if self.seed < 0:
            raise InputError("seed must be non-negative.")
        set_field(self, "seed", int(self.seed))
        if len(set(self.covariate_names)) != len(self.covariate_names):
            raise InputError("covariate_names must be distinct.")
        model_count = len(self.model_names)
        if model_count == 0 or len(set(self.model_names)) != model_count:
            raise InputError("a fit needs at least one model, with distinct model names.")
        columns = np.asarray(self.store_columns)
        if columns.ndim != 1 or columns.dtype.kind not in "iu":
            raise InputError("store_columns must be a 1-D integer array of distinct store samples.")
        columns = columns.astype(np.int64)
        row_count = columns.shape[0]
        if np.unique(columns).shape[0] != row_count or np.any(columns < 0) or np.any(columns >= self.store.n_samples):
            raise InputError("store_columns must name distinct store samples.")
        if len(self.research_ids) != row_count or len(set(self.research_ids)) != row_count:
            raise InputError("research_ids needs one distinct id per cohort row.")
        covariate_matrix = np.asarray(self.covariates)
        if covariate_matrix.ndim != 2 or covariate_matrix.dtype.kind not in "fiu":
            raise InputError("covariates must be finite [cohort rows, named covariates].")
        covariate_matrix = covariate_matrix.astype(np.float64)
        if covariate_matrix.shape != (row_count, len(self.covariate_names)) or not np.all(np.isfinite(covariate_matrix)):
            raise InputError("covariates must be finite [cohort rows, named covariates].")
        adjusted = np.asarray(self.covariate_columns)
        if adjusted.shape != (model_count, len(self.covariate_names)) or adjusted.dtype != np.bool_:
            raise InputError("covariate_columns must be bool [models, named covariates].")
        training_mask = np.asarray(self.training)
        if training_mask.dtype != np.bool_:
            raise InputError("training must be a bool mask; a count or a code is not a training flag.")
        target_matrix = np.asarray(self.targets)
        if target_matrix.ndim != 2 or target_matrix.dtype.kind not in "fiu":
            raise InputError("targets and training must be [cohort rows, models].")
        target_matrix = target_matrix.astype(np.float64)
        if target_matrix.shape != (row_count, model_count) or training_mask.shape != target_matrix.shape:
            raise InputError("targets and training must be [cohort rows, models].")
        if len(self.trait_types) != model_count:
            raise InputError("trait_types needs one entry per model.")
        # Before Stage 0 reads the store: a model with no training row has nothing to fit and nothing to predict.
        untrained = [name for name, count in zip(self.model_names, training_mask.sum(axis=0)) if count == 0]
        if untrained:
            raise InputError(f"models {untrained} have no training rows.")
        if not np.all(np.isfinite(target_matrix[training_mask])):
            raise InputError("every training target must be finite.")
        if self.log_variance_offset is not None:
            offset = np.asarray(self.log_variance_offset)
            if offset.ndim != 1 or offset.dtype.kind not in "fiu" or offset.shape != (self.store.n_variants,):
                raise InputError("log_variance_offset must be one log reliability per store record.")
            # The values are a reliability, which every source of one meets by the same contract, checked in one place.
            set_field(self, "log_variance_offset", checked_log_reliability(offset, "the request's log_variance_offset"))
        for model, trait_type in enumerate(self.trait_types):
            if trait_type == TraitType.BINARY and not np.all(np.isin(target_matrix[training_mask[:, model], model], (0.0, 1.0))):
                raise InputError(f"binary model {self.model_names[model]!r} has training targets other than 0 and 1.")
        if self.population_prevalence is not None:
            prevalences = tuple(None if value is None else float(value) for value in self.population_prevalence)
            if len(prevalences) != model_count:
                raise InputError("population_prevalence needs one entry per model.")
            for model, (trait_type, prevalence) in enumerate(zip(self.trait_types, prevalences)):
                if prevalence is None:
                    continue
                if trait_type != TraitType.BINARY or not 0.0 < prevalence < 1.0:
                    raise InputError(f"model {self.model_names[model]!r}: a population prevalence belongs to a binary model and lies in (0, 1).")
            set_field(self, "population_prevalence", prevalences)
        if self.evaluation is not None:
            set_field(self, "evaluation", self.evaluation.checked(self.store.n_samples, len(self.covariate_names), model_count))
        if self.seeds is not None:
            seeds = tuple(self.seeds)
            if len(seeds) != model_count or any(seed is not None and not isinstance(seed, Seed) for seed in seeds):
                raise InputError("seeds needs one warm_seeds.Seed or None per model.")
            set_field(self, "seeds", seeds)
        if self.mode_orders is not None and (
            isinstance(self.mode_orders, bool) or not isinstance(self.mode_orders, (int, np.integer)) or not 0 <= self.mode_orders <= DRAW_COUNT
        ):
            raise InputError(f"mode_orders is a count of random orders in [0, {DRAW_COUNT}], or None for the whole-budget search.")
        if self.mode_seeds is not None:
            mode_seeds = tuple(tuple(entry) for entry in self.mode_seeds)
            if self.mode_orders is None or len(mode_seeds) != model_count or any(not isinstance(seed, Seed) for entry in mode_seeds for seed in entry):
                raise InputError("mode_seeds needs mode_orders and a sequence of warm_seeds.Seed per model.")
            set_field(self, "mode_seeds", mode_seeds)
        set_field(self, "store_columns", columns)
        set_field(self, "covariates", covariate_matrix)
        set_field(self, "targets", target_matrix)
        set_field(self, "training", training_mask)
        set_field(self, "covariate_columns", adjusted)

    @property
    def model_count(self) -> int:
        return len(self.model_names)


def fit_identity(request: FitRequest, store_key: str) -> dict[str, str]:
    """What a completed model's checkpoint is the fit of, as named digests (``restart_store``'s facts): the engine's
    source (what ``fit`` reaches: an edit outside it, to the workspace's steps, the mirror or the launcher, keeps every
    completed model), the store's content (``store_key``), the records' offsets, the
    problem (the cohort's binding to the store, the models, likelihoods, covariates, targets and training rows, the
    draws and the seed: the whole request, since its groups and their seeds depend on its other models) and the prior's
    form, and, where any model has a seed, each seed's saved model, or its content where it was read from memory
    (``warm_seeds.content_digest``: a checkpoint holds the fit from its start; a fit without seeds keeps the identity
    it had). The deployment prevalences are applied to the returned models after the checkpoints and are not part of
    it. ``request`` is the identity without the source and the seeds: a mean-field start (``restart_store.WarmStart``)
    is solved again by whatever engine reads it, and is the newer progress on the same problem whatever seed it began
    from, so a preempted fit resumes its own even where the retry chose another seed."""
    identity = {
        "source": unit_digests()["model"],
        "store": store_key,
        "offset": offset_digest(request.log_variance_offset),
        "problem": problem_digest(
            research_ids=request.research_ids, store_columns=request.store_columns,
            model_names=request.model_names, trait_types=request.trait_types,
            covariate_names=request.covariate_names, covariate_columns=request.covariate_columns,
            covariates=request.covariates, targets=request.targets, training=request.training,
            draw_count=DRAW_COUNT, seed=request.seed,
        ),
        "prior_form": (
            f"annotated_prior={request.annotated_prior}" + (" length_by_class=True" if request.length_by_class else "")
            + (" ld_score_prior=True" if request.ld_score_prior else "")
        ),
    }
    if request.seeds is not None and any(seed is not None for seed in request.seeds):
        identity["seeds"] = ",".join("-" if seed is None else seed.digest or content_digest(seed) for seed in request.seeds)
    if request.mode_orders is not None:
        identity["modes"] = f"orders={int(request.mode_orders)};" + ",".join(
            "+".join(f"{seed.digest or content_digest(seed)}:{seed.model_name}" for seed in entry) for entry in (request.mode_seeds or ((),) * request.model_count)
        )
    return identity


def fit(request: FitRequest) -> FittedModel:
    """Fit every model of ``request`` on its training rows and return the artifact."""
    row_count, model_count = request.store_columns.shape[0], request.model_count
    store_key = store_digest(request.store.root)
    identity = fit_identity(request, store_key)
    checkpoint_key = unit_key(identity)
    seeds = request.seeds
    if seeds is not None and any(seed is not None for seed in seeds):
        # A seed's settled mode search stands only for its own problem (``warm_seeds.for_problem``).
        sites = sites_digest(request.store.root)
        seeds = tuple(None if seed is None else for_problem(seed, identity["problem"], identity["offset"], sites) for seed in seeds)
    fitted = fit_models(
        store=request.store,
        store_columns=request.store_columns,
        covariates=np.column_stack([np.ones(row_count), request.covariates]),
        covariate_columns=np.column_stack([np.ones(model_count, dtype=bool), request.covariate_columns]),
        targets=np.where(request.training, request.targets, 0.0),
        training=request.training,
        trait_types=request.trait_types,
        log_variance_offset=request.log_variance_offset,
        budget=request.budget,
        work_dir=request.work_dir,
        seed=request.seed,
        draw_count=DRAW_COUNT,
        checkpoint_key=checkpoint_key,
        annotated_prior=request.annotated_prior,
        evaluation=None if request.evaluation is None else dataclasses.replace(
            request.evaluation, covariates=np.column_stack([np.ones(request.evaluation.store_columns.shape[0]), request.evaluation.covariates]),
        ),
        model_names=request.model_names,
        length_by_class=request.length_by_class,
        ld_score_prior=request.ld_score_prior,
        restart=RestartStore(request.restart_dir if request.restart_dir is not None else request.work_dir),
        identity=identity,
        store_key=store_key,
        request_key=unit_key({name: value for name, value in identity.items() if name not in ("source", "seeds", "modes")}),
        seeds=seeds,
        mode_seeds=request.mode_seeds,
        mode_orders=None if request.mode_orders is None else int(request.mode_orders),
    )
    parts = certificate_parts(fitted.certificate, model_count)
    trained = request.training.any(axis=1)
    scoring = list(fitted.scoring)
    for model, prevalence in enumerate(request.population_prevalence or ()):
        if prevalence is not None:
            # The fit calibrated the predictive to its training rows; the deployment population's prevalence moves the
            # intercept by the ascertainment offset (``binary_likelihood``).
            sample = training_prevalence(request.targets[request.training[:, model], model])
            scoring[model] = dataclasses.replace(
                scoring[model], predictive_intercept_shift=scoring[model].predictive_intercept_shift + ascertainment_offset(sample, prevalence),
            )
    result = FittedModel(
        model_names=request.model_names,
        covariate_names=request.covariate_names,
        covariate_columns=request.covariate_columns,
        scoring=tuple(scoring),
        noise_variance=np.asarray(fitted.noise_variance, dtype=np.float64),
        hyperparameters=tuple(fitted.hyperparameters),
        certificate=parts.terms,
        fit_counts=parts.counts,
        refusals=parts.refusals,
        provenance=Provenance(
            code_digest=code_digest(),
            store_digest=store_key,
            sites_digest=sites_digest(request.store.root),
            cohort_digest=cohort_digest([research_id for research_id, kept in zip(request.research_ids, trained) if kept]),
            offset_digest=identity["offset"],
            problem_digest=identity["problem"],
            # One digest over the models' own prior schemas, in model order.
            prior_digest=hashlib.sha256("\n".join(fitted.prior_digests).encode()).hexdigest(),
        ),
    )
    result.warn_unconverged()
    return result


def cohort_seed(store_root: str | Path, research_ids: Sequence[str]) -> int:
    """The fit's seed from the store and the cohort, so the same inputs always give the same model."""
    return int.from_bytes(hashlib.sha256(f"{store_digest(store_root)}\n{cohort_digest(research_ids)}".encode()).digest(), "big")


def write_model(store_path: str | Path, cohort_path: str | Path, model_path: str | Path, budget: ComputeBudget) -> None:
    """``sv-pgs fit``: fit the cohort file's models on the store and save them to the new directory ``model_path``.

    The cohort NPZ holds research_ids [n], store_columns [n], covariates [n, k] without the intercept,
    covariate_names [k], covariate_columns [m, k], targets [n, m], training [n, m], model_names [m] and
    trait_types [m]; nothing else. Each record's reliability is the store's ``quality`` column.

    The fit works in ``.<model name>.work`` beside the model, removed once the model is saved. A fit that stopped before
    that leaves it, and the same command goes on from its restart units (``restart_store``: each is keyed by its inputs,
    so none made from other ones is read). One command at a time fits a model path.
    """
    target = Path(model_path)
    if target.exists():
        raise FileExistsError(f"{target} exists; a model is never overwritten.")
    names = (
        "research_ids",
        "store_columns",
        "covariates",
        "covariate_names",
        "covariate_columns",
        "targets",
        "training",
        "model_names",
        "trait_types",
    )
    arrays = read_arrays(cohort_path, names)
    research_ids = [str(research_id) for research_id in arrays["research_ids"]]
    store = DosageStore.open(store_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    work_dir = target.with_name(f".{target.name}.work")
    work_dir.mkdir(exist_ok=True)
    log(f"fit: working in {work_dir}; a fit stopped before its model is saved goes on from there")
    try:
        model = fit(
            FitRequest(
                store=store,
                store_columns=arrays["store_columns"],
                covariates=arrays["covariates"],
                covariate_names=tuple(str(name) for name in arrays["covariate_names"]),
                covariate_columns=arrays["covariate_columns"],
                targets=arrays["targets"],
                training=arrays["training"],
                model_names=tuple(str(name) for name in arrays["model_names"]),
                trait_types=tuple(arrays["trait_types"].tolist()),
                research_ids=research_ids,
                log_variance_offset=None,
                budget=budget,
                work_dir=work_dir,
                seed=cohort_seed(store_path, research_ids),
            )
        )
        save_model(target, model)
    except BaseException:
        log(f"fit: stopped before its model was saved; the same command goes on from {work_dir}")
        raise
    shutil.rmtree(work_dir)
