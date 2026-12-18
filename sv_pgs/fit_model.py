"""The public entry point: a dosage store and a cohort in, a fitted model out.

A model is one trait on one training set (a fold's training rows, or all of a trait's observed rows): one column of
``targets`` and ``training``. A request may hold several. Each learns its own prior; those with the same
likelihood are fitted as one group, which reads the genotypes once for all of them (``stage2_wiring.model_groups``).

``FitRequest`` is a fit's whole input and checks itself, ``fit`` takes nothing else, and ``save_fit`` writes its model."""

from __future__ import annotations

import dataclasses
import hashlib
import time
from functools import cached_property
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.annotation_design import checked_log_reliability
from sv_pgs.artifact import (
    FittedModel,
    Provenance,
    code_digest,
    cohort_digest,
    load_model,
    offset_digest,
    problem_digest,
    read_arrays,
    save_model,
    sites_digest,
)
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import InputError, TraitType
from sv_pgs.dosage_store import DosageStore
from sv_pgs.finished import remove_tree
from sv_pgs.first_compile import compile_first
from sv_pgs.first_fit import Ended
from sv_pgs.gene_records import WithGenes
from sv_pgs.known_genes import add_where_known
from sv_pgs.progress import log, tell, timing
from sv_pgs.published_parts import explained, parts_of, with_published
from sv_pgs.related_traits import with_relatives
from sv_pgs.score_files import PublishedScore
from sv_pgs import stage2_wiring
from sv_pgs.full_data_fit import MODE_ORDERS
from sv_pgs.stage2_wiring import Needed, fit_models, held_out, model_groups, request_needs, store_log_reliability
from sv_pgs.trait_fit import FitCertificate

# Chosen by hand: derive it from the Monte Carlo accuracy that the scores need.
DRAW_COUNT = 64
"""The posterior draws of a model's effects, K. Every tolerance of the certificate is 1/(2K) nats."""


@dataclasses.dataclass(frozen=True)
class CertificateParts:
    terms: dict[str, np.ndarray]
    counts: dict[str, int]
    refusals: tuple[str, ...]


def certificate_parts(certificate: FitCertificate, model_count: int) -> CertificateParts:
    """The certificate as arrays with one row per model, counts of the whole fit, and refusals.

    Sequences of different lengths are padded with NaN; ``<name>_count`` holds the length of each."""
    terms: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    refusals: tuple[str, ...] = ()
    for field in dataclasses.fields(certificate):
        value = getattr(certificate, field.name)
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


def _where_any(names: Sequence[str], people: BoolArray) -> str:
    """Which of ``names`` hold for any of ``people`` [people, names], and for how many, in words; empty for none."""
    return ", ".join(f"{name!r} for {count} {'person' if count == 1 else 'people'}" for name, count in zip(names, people.sum(axis=0)) if count)


@dataclasses.dataclass(frozen=True)
class FitRequest:
    """One fit's whole input, checked and normalized here.

    Cohort row i is the store's sample ``store_columns[i]``, whose name is ``research_ids[i]``. Of a target outside a model's
    training rows only whether it is finite is read: finite, the row is held out from the model, NaN, it has no target
    (``stage2_wiring.model_groups``). The others count as measured without error."""

    store: DosageStore
    store_columns: I64Array
    # [rows, k], without the intercept, which every model has.
    covariates: F64Array
    covariate_names: tuple[str, ...]
    # [models, k]: the covariates each model adjusts for.
    covariate_columns: BoolArray
    # [rows, models], like ``training``.
    targets: F64Array
    training: BoolArray
    model_names: tuple[str, ...]
    trait_types: tuple[TraitType, ...]
    research_ids: tuple[str, ...]
    # [store records]: each record's log reliability log r^2 <= 0 (-inf: it carries no signal). None: the store's ``quality``.
    log_variance_offset: F64Array | None
    budget: ComputeBudget
    # The fit's scratch.
    work_dir: Path
    seed: int
    # True: the store's annotations enter the prior, each as a learned smooth or level. False: only the variant classes, the
    # frequency and the reliability do.
    annotated_prior: bool = True
    # Where the finished work is kept that a stopped fit goes on from (``finished``). None: ``work_dir``/restart.
    restart_dir: Path | None = None
    # The random orders that a yes/no model's mode search tries, 0 to DRAW_COUNT. None: ``full_data_fit.MODE_ORDERS``.
    mode_orders: int | None = None
    # The models to fit now; the others are left to a later fit of the same request, which keeps these. None: every model. It
    # changes no model, so no identity names it.
    first_models: tuple[str, ...] | None = None
    # The saved model of an earlier fit of these traits on some of these people, from which the measured ones go on (``first_fit``).
    begun: Path | None = None
    # Published scores, each with a weight that every model learns (``published_parts``).
    published: tuple[PublishedScore, ...] = ()

    @cached_property
    def with_genes(self) -> WithGenes | None:
        """The store as it is fitted, with a record for each gene whose working copies some records change; None where none does or it isn't known (``gene_records``)."""
        if not (self.annotated_prior and self.store.gene_copies):
            return None
        began = time.perf_counter()
        found = WithGenes(self.store, store_log_reliability(self.store, self.log_variance_offset))
        timing("genes' own records", time.perf_counter() - began, genes=len(found.names), of_variants=np.unique(found.member_row).size, beside=self.store.n_variants)
        return found

    @property
    def fitted_store(self) -> DosageStore | WithGenes:
        """The records that the effects are learned of: ``with_genes``, or the store where no gene has one of its own."""
        return self.store if self.with_genes is None else self.with_genes

    def __post_init__(self) -> None:
        """Check every field before any is converted: a float array of store columns is refused, not truncated, and a mask of
        codes is refused, not read as "train on every nonzero row"."""
        set_field = object.__setattr__
        set_field(self, "covariate_names", tuple(str(name) for name in self.covariate_names))
        set_field(self, "model_names", tuple(str(name) for name in self.model_names))
        try:
            trait_types = tuple(TraitType(value) for value in self.trait_types)
        except (TypeError, ValueError) as error:
            given = sorted({str(value) for value in self.trait_types})
            raise InputError(f"trait_types must contain only 'binary' or 'quantitative', not {given}: a yes/no trait is 'binary', a measured one 'quantitative'.") from error
        set_field(self, "trait_types", trait_types)
        set_field(self, "research_ids", tuple(str(research_id) for research_id in self.research_ids))
        set_field(self, "work_dir", Path(self.work_dir))
        if self.restart_dir is not None:
            set_field(self, "restart_dir", Path(self.restart_dir))
        if self.begun is not None:
            set_field(self, "begun", Path(self.begun))
            if self.published:
                raise InputError("a fit with published scores can't go on from an earlier one: the effects saved there have the earlier weights in them.")
        set_field(self, "published", tuple(self.published))
        names = [score.name for score in self.published]
        if twice := next((name for name in names if names.count(name) > 1), None):
            raise InputError(f"two of the published scores are called {twice}. Give each score once.")
        if not isinstance(self.annotated_prior, bool):
            raise InputError("annotated_prior must be True or False.")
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
            raise InputError("covariates must be a table of numbers [people, covariates].")
        covariate_matrix = covariate_matrix.astype(np.float64)
        if covariate_matrix.shape != (row_count, len(self.covariate_names)):
            raise InputError(f"covariates is {list(covariate_matrix.shape)}, but there are {row_count} people and {len(self.covariate_names)} covariate_names.")
        if gaps := _where_any(self.covariate_names, ~np.isfinite(covariate_matrix)):
            raise InputError(f"covariates must be finite; there is no value of {gaps}. Fill the gaps, for example with the others' mean, or leave these people out of the file.")
        adjusted = np.asarray(self.covariate_columns)
        if adjusted.shape != (model_count, len(self.covariate_names)) or adjusted.dtype != np.bool_:
            raise InputError("covariate_columns must be bool [models, named covariates].")
        training_mask = np.asarray(self.training)
        if training_mask.dtype != np.bool_:
            raise InputError("training must be a bool mask; a count or a code is not a training flag.")
        target_matrix = np.asarray(self.targets)
        if target_matrix.ndim != 2 or target_matrix.dtype.kind not in "fiu":
            raise InputError("targets and training must be [people, models], and targets numbers.")
        target_matrix = target_matrix.astype(np.float64)
        if target_matrix.shape != (row_count, model_count) or training_mask.shape != target_matrix.shape:
            raise InputError(
                f"targets and training must be [people, models], here {[row_count, model_count]}; they are {list(target_matrix.shape)} and {list(training_mask.shape)}."
            )
        if len(self.trait_types) != model_count:
            raise InputError("trait_types needs one entry per model.")
        # Before Stage 0 reads the store: a model with no training row has nothing to fit and nothing to predict.
        untrained = [name for name, count in zip(self.model_names, training_mask.sum(axis=0)) if count == 0]
        if untrained:
            raise InputError(f"models {untrained} have no training rows.")
        if gaps := _where_any(self.model_names, training_mask & ~np.isfinite(target_matrix)):
            raise InputError(f"every training target must be finite; there is no value of {gaps}. Set training to False where a trait isn't known.")
        if self.log_variance_offset is not None:
            offset = np.asarray(self.log_variance_offset)
            if offset.ndim != 1 or offset.dtype.kind not in "fiu" or offset.shape != (self.store.n_variants,):
                raise InputError("log_variance_offset must be one log reliability per store record.")
            # The values are a reliability, which every source of one meets by the same contract, checked in one place.
            set_field(self, "log_variance_offset", checked_log_reliability(offset, "the request's log_variance_offset"))
        for model, trait_type in enumerate(self.trait_types):
            if trait_type == TraitType.BINARY and not np.all(np.isin(target_matrix[training_mask[:, model], model], (0.0, 1.0))):
                raise InputError(f"binary model {self.model_names[model]!r} has training targets other than 0 and 1: a case is 1, everybody else 0.")
        if self.mode_orders is not None and (
            isinstance(self.mode_orders, bool) or not isinstance(self.mode_orders, (int, np.integer)) or not 0 <= self.mode_orders <= DRAW_COUNT
        ):
            raise InputError(f"mode_orders is a count of random orders in [0, {DRAW_COUNT}], or None for a fit's own number of them.")
        if self.first_models is not None:
            first_models = tuple(str(name) for name in self.first_models)
            if not first_models or not set(first_models) <= set(self.model_names):
                raise InputError("first_models names some of model_names, or is None for all of them.")
            set_field(self, "first_models", first_models)
        set_field(self, "store_columns", columns)
        set_field(self, "covariates", covariate_matrix)
        set_field(self, "targets", target_matrix)
        set_field(self, "training", training_mask)
        set_field(self, "covariate_columns", adjusted)

    @property
    def model_count(self) -> int:
        return len(self.model_names)


def request_problem(request: FitRequest) -> str:
    """The digest of ``request``'s training problem, which its fitted model carries (``artifact.Provenance``)."""
    return problem_digest(
        research_ids=request.research_ids, store_columns=request.store_columns, model_names=request.model_names, trait_types=request.trait_types,
        covariate_names=request.covariate_names, covariate_columns=request.covariate_columns, covariates=request.covariates, targets=request.targets,
        training=request.training, draw_count=DRAW_COUNT, seed=request.seed, published=[score.digest for score in request.published],
    )


def fit_identity(request: FitRequest, store_key: str) -> dict[str, str]:
    """The facts of a finished model's unit (``finished``), as named digests: the package's source, the store, the records'
    offsets, the whole problem (a model's group and seed depend on the request's other models), the prior's form and, where
    there is one, the problem of the earlier fit that it goes on from."""
    identity = {
        "source": code_digest(),
        "store": store_key,
        "offset": offset_digest(request.log_variance_offset),
        "problem": request_problem(request),
        "prior_form": f"annotated_prior={request.annotated_prior}",
    }
    if request.mode_orders is not None:
        identity["modes"] = f"orders={int(request.mode_orders)}"
    if request.begun is not None:
        identity["begun"] = load_model(request.begun).provenance.problem_digest
    return identity


def _restart(request: FitRequest) -> Path:
    return request.work_dir / "restart" if request.restart_dir is None else request.restart_dir


def _memory(request: FitRequest) -> Iterable[Needed]:
    """What decides the memory of ``request``'s fits. The store's digest, for which all of it is read, is needed only where a fit has begun before."""
    restart = _restart(request)
    store, genes = request.fitted_store, request.with_genes
    store_key = store.digest if restart.is_dir() else None
    groups = model_groups(request.targets, request.training, request.trait_types)
    adjusted = np.column_stack([np.ones((request.model_count, 1 + len(request.published)), dtype=bool), request.covariate_columns])
    reliability = store_log_reliability(request.store, request.log_variance_offset) if genes is None else genes.log_reliability
    return request_needs(
        store, request.store_columns, adjusted, request.training, held_out(request.targets, request.training), groups, np.ones(request.model_count, dtype=bool), request.trait_types,
        reliability, stage2_wiring.kept_orders(MODE_ORDERS if request.mode_orders is None else int(request.mode_orders)), request.budget, restart, store_key,
        filed=stage2_wiring.filed_draws(DRAW_COUNT, request.work_dir, restart),
    ).values()


def require_memory(request: FitRequest) -> None:
    """TooLittleMemory where the budget doesn't hold ``request``'s fits, or their folder the genotypes, as ``fit`` says it before it begins."""
    for needed in _memory(request):
        stage2_wiring.require_memory(needed.size, needed.orders, needed.budget, needed.learning)
        stage2_wiring.require_room(needed.size, _restart(request))


def needed_memory(request: FitRequest) -> int | None:
    """The host's bytes that ``request``'s fits take one after the other, the least that ``fit`` begins with; None where no record can be fitted."""
    return max((stage2_wiring.least_bytes(needed.size, needed.orders, needed.budget, needed.learning) for needed in _memory(request)), default=None)


def memory_report(request: FitRequest) -> str:
    """What ``fit`` says of ``request`` as it begins (``stage2_wiring.forecast``)."""
    return "\n".join(line for needed in _memory(request) for line in stage2_wiring.forecast(*needed)) or "no record of the store can be fitted"


def fit(request: FitRequest) -> FittedModel | None:
    """Fit every model of ``request`` on its training rows and return the artifact; None where ``first_models`` left some for later. Each has a fit of its own; then the yes/no traits of the same
    people learn from each other (``related_traits``)."""
    # Whether a card fits the measured traits is known only with their sizes (``stage2_wiring.measured_on``), so their loops are compiled beside one too.
    on_processors = frozenset(TraitType(kind).value for kind in request.trait_types if kind == TraitType.QUANTITATIVE or not request.budget.device_ids)
    compile_first(on_processors, request.budget.cpu_threads)
    row_count, model_count = request.store_columns.shape[0], request.model_count
    store_key, sites = request.store.digest, sites_digest(request.store.root)
    genes = request.with_genes
    identity = fit_identity(request, request.fitted_store.digest)
    published = parts_of(request.published, request.store, request.store_columns, request.budget) if request.published else []
    covariates = np.column_stack([np.ones(row_count), request.covariates, *(part.values for part in published)])
    adjusted = np.column_stack([request.covariate_columns, np.ones((model_count, len(published)), dtype=bool)])
    earlier = None if request.begun is None else load_model(request.begun)
    fitted = fit_models(
        store=request.fitted_store,
        store_columns=request.store_columns,
        covariates=covariates,
        covariate_columns=np.column_stack([np.ones(model_count, dtype=bool), adjusted]),
        targets=request.targets,
        training=request.training,
        trait_types=request.trait_types,
        log_variance_offset=request.log_variance_offset if genes is None else genes.log_reliability,
        budget=request.budget,
        work_dir=request.work_dir,
        seed=request.seed,
        draw_count=DRAW_COUNT,
        annotated_prior=request.annotated_prior,
        restart=_restart(request),
        identity=identity,
        mode_orders=None if request.mode_orders is None else int(request.mode_orders),
        first=None if request.first_models is None else [request.model_names.index(name) for name in request.first_models],
        begun=None if earlier is None else [Ended.of(earlier, name, None if genes is None else np.flatnonzero(genes.store_row >= 0)) for name in request.model_names],
        known=explained(len(published), covariates, adjusted, request.targets, request.training) if published else None,
        names=request.model_names,
    )
    if fitted is None:
        return None
    parts = certificate_parts(fitted.certificate, model_count)
    trained = request.training.any(axis=1)
    scoring = with_relatives(fitted, covariates, adjusted, request.targets, request.work_dir)
    if genes is not None:
        people = request.store_columns[request.training.argmax(axis=0)]  # one whom each model is fitted on
        scoring = [genes.on_variants(own, int(person), request.work_dir) for own, person in zip(scoring, people)]
    scoring, certificate = with_published(scoring, published, parts.terms, request.work_dir)
    result = FittedModel(
        model_names=request.model_names,
        covariate_names=request.covariate_names,
        covariate_columns=request.covariate_columns,
        scoring=scoring,
        noise_variance=np.asarray(fitted.noise_variance, dtype=np.float64),
        hyperparameters=tuple(fitted.hyperparameters),
        certificate=certificate,
        fit_counts=parts.counts,
        refusals=parts.refusals,
        provenance=Provenance(
            code_digest=code_digest(),
            store_digest=store_key,
            sites_digest=sites,
            cohort_digest=cohort_digest([research_id for research_id, kept in zip(request.research_ids, trained) if kept]),
            offset_digest=identity["offset"],
            problem_digest=identity["problem"],
            # One digest over the models' own prior schemas, in model order.
            prior_digest=hashlib.sha256("\n".join(fitted.prior_digests).encode()).hexdigest(),
        ),
    )
    result.warn_endings()
    return result


def cohort_seed(store: DosageStore, research_ids: Sequence[str]) -> int:
    """The fit's seed from the store and the cohort, so the same inputs always give the same model."""
    return int.from_bytes(hashlib.sha256(f"{store.digest}\n{cohort_digest(research_ids)}".encode()).digest(), "big")


def cohort_request(store_path: str | Path, cohort_path: str | Path, work_dir: Path, budget: ComputeBudget) -> FitRequest:
    """The fit that a cohort file (docs/formats.md) asks for. Each record's reliability is the store's ``quality`` column."""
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
    add_where_known(store)
    return FitRequest(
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
        seed=cohort_seed(store, research_ids),
    )


def _tell(request: FitRequest) -> None:
    """For the person who runs the fit: which trait each model of the log is, whom it learns from, and which of its covariates it can't learn about."""
    for index, (name, kind) in enumerate(zip(request.model_names, request.trait_types)):
        counted, adjusted = request.training[:, index], np.flatnonzero(request.covariate_columns[index])
        cases = f", {int(request.targets[counted, index].sum()):,} of them cases" if kind == TraitType.BINARY else ""
        tell(f"trait {index + 1} of {request.model_count} is {name}, with {int(counted.sum()):,} people to learn from{cases}")
        alike = (np.ptp(request.covariates[np.ix_(counted, adjusted)], axis=0) == 0.0) & (np.ptp(request.covariates[:, adjusted], axis=0) > 0.0)
        for covariate in adjusted[alike]:
            log(
                f"fit: {name} learns nothing about the covariate {request.covariate_names[covariate]}, which is the same for all of them. For somebody with another "
                "value of it take genetic_mean, not linear_predictor or predictive_mean"
            )


def write_model(store_path: str | Path, cohort_path: str | Path, model_path: str | Path, budget: ComputeBudget) -> dict[str, str]:
    """``save_fit`` of the fit that a cohort file asks for (``cohort_request``)."""
    target = Path(model_path)
    if target.exists():
        raise FileExistsError(f"{target} exists; a model is never overwritten.")
    return save_fit(cohort_request(store_path, cohort_path, work_folder(target), budget), target)


def work_folder(target: Path) -> Path:
    """The hidden folder in which ``target`` is made."""
    return target.with_name(f".{target.name}.work")


def save_fit(request: FitRequest, target: Path) -> dict[str, str]:
    """Fit ``request``'s models and save them in the new directory ``target``. Returns the models without a fit, each with the reason
    (``FittedModel.failed``).

    The fit works in ``request.work_dir`` and deletes it at the end. A fit that stopped leaves it, and the same request goes on from its
    finished models and what the others had saved (``fit_journal``). One process at a time fits a model."""
    work_dir = request.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    tell(f"fit: working in {work_dir}. You can stop it at any time; the same command goes on from there")
    _tell(request)
    try:
        fitted = fit(request)
        save_model(target, fitted)
        failed = fitted.failed
    except BaseException:
        tell(f"fit: stopped; the same command goes on from {work_dir}")
        raise
    del fitted  # its arrays are files in there
    remove_tree(work_dir)
    return failed
