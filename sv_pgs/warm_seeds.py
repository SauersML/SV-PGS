"""A fitted model as the start of another fit, in place of the prior's moment start.

A saved model (``artifact.save_model``) holds everything a start needs: each member's store row and standardization
scale, the noise variance, the hyperparameters and, in the mean-field draw law (``draw_laws.SweepDraws``), the
lattice, every class's log density on it, every member's log prior scale and the fixed point's natural parameters,
from which its means are exact (``main_means``). A saved mean-field model of a
quantitative trait can seed (``Seed``) a later fit of that trait on the same store sites (``artifact.sites_digest``),
also with other members.

``warm_start`` maps a seed onto a new fit's prior and members, by store row:

- The members' means are the fixed point's, not the sweeps' average, which is no fixed point of one q. A
  mapped member keeps its raw effect (its standardized mean times the new scale over the seed's); a member the seed did
  not fit starts at zero.
- The noise variance is the seed's. A binary model, whose noise is known, is never seeded.
- The hyperparameters are the seed's own where they are this prior's: the same classes and schema, verified by the class
  densities and shared members' log prior scales they give, and carried to this lattice by
  ``transfer_hyperparameters``. Otherwise only the density of the seed's class with the most shared members is kept, as
  the pooled density, with every class deviation, annotation effect and level at its lambda = infinity edge.

A seed changes where the outer loop starts and skips the nested search from the moment start. The prior, the data, the acceptance criteria and the certificate are
those of a cold fit, and no seed value is ever reported as a fit. The objective has local maxima, so a warm fit can end
at another one than a cold fit; its certificate's ``note`` and its identity (``fit_model.fit_identity``) therefore name the seed.

Not recoverable from a seed: LD (Stage 0, the summary band, the resident codes), a binary model's sites, and an EP fit's.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.artifact import _METADATA, FittedModel, load_model
from sv_pgs.config import TraitType
from sv_pgs.content_identity import named_digest
from sv_pgs.draw_laws import _FLOAT64_BYTES, SweepDraws
from sv_pgs.progress import log
from sv_pgs.scale_mixture_ep import (
    _ROW_INTERMEDIATES,
    MixtureHyperparameters,
    ScaleMixturePrior,
    _components,
    class_log_density,
    log_scale,
    scale_mixture_prior,
    transfer_hyperparameters,
)

_ROUNDING = float(np.sqrt(np.finfo(np.float64).eps))
"""The agreement of two evaluations of one prior's densities and scales from the same coefficients, written and read
back exactly (float64 NPZ): only their own rounding, which sqrt(eps) relative bounds with room."""


@dataclass(frozen=True)
class Seed:
    """One saved model's state, as ``warm_start`` reads it: ``source`` (where it was read, for the note), the model's
    ``model_name``; per member (sorted ``store_rows`` of the store whose sites are ``sites_digest``): the training rows'
    code sd ``signed_scales``, the main fixed point's posterior mean ``means`` of the standardized column (``main_means``), the prior ``class_index`` and
    log prior scale ``log_scale`` (log u_j); per class the lattice's ``log_density`` on ``log_variance_grid``; and the
    model's ``hyperparameters`` and ``noise``. ``problem_digest`` and ``offset_digest`` say which fitting problem and
    which records' reliabilities it was fitted on (``artifact.Provenance``); ``digest`` is the SHA-256 of its saved
    model.json (``read_seeds``), empty for a model read from memory."""

    source: str
    model_name: str
    store_rows: I64Array
    signed_scales: F64Array
    means: F64Array
    class_index: I64Array
    log_scale: F64Array
    log_density: F64Array
    log_variance_grid: F64Array
    hyperparameters: MixtureHyperparameters
    noise: float
    sites_digest: str
    problem_digest: str
    offset_digest: str
    digest: str = ""

    def __post_init__(self) -> None:
        rows = np.asarray(self.store_rows)
        members = rows.shape[0]
        if rows.ndim != 1 or rows.dtype != np.int64 or members == 0 or rows[0] < 0 or np.any(np.diff(rows) <= 0):
            raise ValueError("a seed's store rows must be sorted, distinct and non-negative.")
        for name in ("signed_scales", "means", "log_scale"):
            values = np.asarray(getattr(self, name))
            if values.shape != (members,) or values.dtype != np.float64 or not np.all(np.isfinite(values)):
                raise ValueError(f"a seed's {name} must be finite float64, one per member.")
        if np.any(np.asarray(self.signed_scales) <= 0.0):
            raise ValueError("a seed's scales must be positive.")
        density = np.asarray(self.log_density)
        grid = np.asarray(self.log_variance_grid)
        classes = np.asarray(self.class_index)
        if grid.ndim != 1 or grid.shape[0] < 2 or not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0.0):
            raise ValueError("a seed's lattice must be increasing finite nodes.")
        if density.ndim != 2 or density.shape[1] != grid.shape[0] or np.any(np.isnan(density)):
            raise ValueError("a seed's log densities must be classes x nodes.")
        if classes.shape != (members,) or classes.dtype != np.int64 or np.any(classes < 0) or np.any(classes >= density.shape[0]):
            raise ValueError("a seed's class index must name one of its classes per member.")
        coefficients = np.asarray(self.hyperparameters.coefficients)
        if coefficients.ndim != 1 or not np.all(np.isfinite(coefficients)) or np.any(np.isnan(self.hyperparameters.log_smoothing)):
            raise ValueError("a seed's hyperparameters must be finite coefficients and non-NaN log penalty weights.")
        if not np.isfinite(self.noise) or self.noise <= 0.0:
            raise ValueError("a seed's noise variance must be positive.")


def content_digest(seed: Seed) -> str:
    """SHA-256 of everything a fit takes from ``seed`` (``warm_start``, whose note names its source and model): its
    members, scales, means, classes, log scales, lattice and densities, hyperparameters, noise, and the store sites, problem and offsets it was fitted on. It names a seed
    read from memory, which has no saved model's ``digest``, in a fit's checkpoint key (``fit_model.fit_identity``)."""
    parts: dict[str, object] = {
        "source": seed.source, "model_name": seed.model_name, "store_rows": seed.store_rows, "signed_scales": seed.signed_scales,
        "means": seed.means, "class_index": seed.class_index, "log_scale": seed.log_scale, "log_density": seed.log_density,
        "log_variance_grid": seed.log_variance_grid, "coefficients": seed.hyperparameters.coefficients,
        "log_smoothing": seed.hyperparameters.log_smoothing, "noise": np.array([seed.noise]),
        "sites_digest": seed.sites_digest, "problem_digest": seed.problem_digest, "offset_digest": seed.offset_digest,
    }
    return named_digest(parts)


def main_means(law: SweepDraws, working_bytes: int) -> F64Array:
    """Each member's posterior mean at the fixed point its model's sweeps started from: over the lattice nodes, the node
    responsibilities' average of h c_k, the mean of N(h c_k, c_k) at node k, at the law's natural parameters (h, omega). A
    tile of rows at a time within ``working_bytes``."""
    count = law.shape[0]
    means = np.empty(count)
    grid = np.asarray(law.log_variance_grid, dtype=np.float64)
    step = max(1, int(working_bytes) // (_FLOAT64_BYTES * _ROW_INTERMEDIATES * grid.shape[0]))
    classes = np.asarray(law.class_index)
    for start in range(0, count, step):
        rows = np.arange(start, min(start + step, count))
        for position in np.unique(classes[rows]):
            members = rows[classes[rows] == position]
            shift = np.asarray(law.shift, dtype=np.float64)[members]
            terms = _components(
                np.asarray(law.log_density[position], dtype=np.float64), np.asarray(law.log_scale, dtype=np.float64)[members], grid,
                np.asarray(law.omega, dtype=np.float64)[members], shift,
            )
            means[members] = shift * np.sum(np.asarray(terms.responsibility) * np.asarray(terms.conditional_variance), axis=1)
    return means


def seeds_from_model(model: FittedModel, source: str, working_bytes: int, digest: str = "") -> dict[str, Seed]:
    """Each model of ``model`` that can seed a fit, by its name: a quantitative model fitted by the mean-field route
    (its draw law ``SweepDraws``, which holds its lattice, densities, log scales and its fixed point's natural
    parameters) with at least one member. A binary model (its start is its sites, which no artifact holds), an EP or tied
    fit (a dense law) and the null genetic model (no member) are none."""
    seeds: dict[str, Seed] = {}
    for name, scoring, hyperparameters, noise in zip(model.model_names, model.scoring, model.hyperparameters, np.asarray(model.noise_variance)):
        law = scoring.posterior_draws
        if scoring.trait_type != TraitType.QUANTITATIVE or not isinstance(law, SweepDraws) or scoring.store_rows.shape[0] == 0:
            continue
        seeds[name] = Seed(
            source=source, model_name=name, store_rows=np.asarray(scoring.store_rows, dtype=np.int64),
            signed_scales=np.asarray(scoring.signed_scales, dtype=np.float64), means=main_means(law, working_bytes),
            class_index=np.asarray(law.class_index, dtype=np.int64), log_scale=np.asarray(law.log_scale, dtype=np.float64),
            log_density=np.asarray(law.log_density, dtype=np.float64), log_variance_grid=np.asarray(law.log_variance_grid, dtype=np.float64),
            hyperparameters=hyperparameters, noise=float(noise), sites_digest=model.provenance.sites_digest,
            problem_digest=model.provenance.problem_digest, offset_digest=model.provenance.offset_digest, digest=digest,
        )
    return seeds


def read_seeds(directory: str | Path, working_bytes: int) -> dict[str, Seed]:
    """The seeds of the saved model at ``directory`` (``seeds_from_model``, within ``working_bytes``), or none, with the
    reason logged, where it is not a whole saved model (``artifact.load_model`` checks its arrays' checksum)."""
    try:
        digest = hashlib.sha256((Path(directory) / _METADATA).read_bytes()).hexdigest()
        return seeds_from_model(load_model(directory), str(directory), working_bytes, digest)
    except (OSError, ValueError, KeyError, TypeError) as error:
        log(f"warm seeds: {directory} is no seed ({error})")
        return {}


@dataclass(frozen=True)
class WarmStart:
    """A model's start from a seed (``warm_start``): ``fit_full_data``'s continuation (``hyperparameters`` on the fit's
    prior, the ``noise`` variance and the members' ``mean``) and the ``note`` its certificate carries."""

    hyperparameters: MixtureHyperparameters
    noise: float
    mean: F64Array
    note: str


def _class_labels(rows: I64Array, class_index: I64Array, class_count: int, variant_class: np.ndarray) -> tuple[int, ...]:
    """Each class's store variant class (the ``dosage_store.VARIANT_CLASSES`` index its members carry), in class order."""
    return tuple(int(variant_class[rows[np.flatnonzero(class_index == position)[0]]]) for position in range(class_count))


def seed_lattice(seeds: list[Seed | None], nodes: F64Array) -> F64Array:
    """The lattice a group whose every model has a seed fits on: the seeds' one lattice where they share it and it
    covers ``nodes`` (the derived start lattice) at no wider a spacing, so the quadrature the seeds' fits refined or
    extended to is not made again; else ``nodes``. A lattice the start's covers and refines is checked at the fitted
    state like any other (``scale_mixture_ep.lattice_check``)."""
    start = np.asarray(nodes, dtype=np.float64)
    if not seeds or any(seed is None for seed in seeds):
        return start
    grid = seeds[0].log_variance_grid
    if any(not np.array_equal(seed.log_variance_grid, grid) for seed in seeds):
        return start
    spacing, start_spacing = float(grid[1] - grid[0]), float(start[1] - start[0])
    covered = float(grid[0]) <= float(start[0]) + _ROUNDING * start_spacing and float(grid[-1]) >= float(start[-1]) - _ROUNDING * start_spacing
    if not covered or spacing > start_spacing * (1.0 + _ROUNDING):
        return start
    return np.asarray(grid, dtype=np.float64).copy()


def _schema_prior(prior: ScaleMixturePrior, grid: F64Array) -> ScaleMixturePrior | None:
    """``prior``'s schema on ``grid`` (``relattice``'s construction), or None where ``grid`` is no lattice of it."""
    if np.array_equal(grid, prior.log_variance_grid):
        return prior
    try:
        return scale_mixture_prior(
            class_index=prior.class_index, log_variance_offset=prior.log_variance_offset,
            annotation_design=prior.scale_design[:, : prior.scale_size - prior.level_size], annotation_groups=prior.annotation_groups,
            offset_groups=prior.offset_groups, nodes=grid, floor=prior.kernel_floor, top=prior.kernel_top,
        )
    except ValueError:
        return None


def _agree(first: np.ndarray, second: np.ndarray) -> bool:
    return bool(np.allclose(first, second, rtol=_ROUNDING, atol=_ROUNDING))


def _own_prior(
    seed: Seed, prior: ScaleMixturePrior, labels: tuple[int, ...], seed_labels: tuple[int, ...], at: I64Array, seed_at: I64Array,
) -> tuple[MixtureHyperparameters, str] | None:
    """The seed's hyperparameters on ``prior`` where they are this prior's (the module docstring), else None: the same
    classes in the same order, coefficients of this schema, and on the seed's lattice the same class densities and, at
    every shared member, the same log prior scale as the seed's own (so the annotation effects and the offsets mean what
    they meant to the seed); carried to ``prior``'s lattice where it is another."""
    hyperparameters = seed.hyperparameters
    if labels != seed_labels or at.shape[0] == 0 or hyperparameters.log_smoothing.shape != (len(prior.smoothing_blocks),):
        return None
    on_grid = _schema_prior(prior, np.asarray(seed.log_variance_grid, dtype=np.float64))
    if on_grid is None or hyperparameters.coefficients.shape != (on_grid.coefficient_size,):
        return None
    if not _agree(class_log_density(on_grid, hyperparameters.coefficients), seed.log_density):
        return None
    if not _agree(log_scale(on_grid, hyperparameters.coefficients)[at], seed.log_scale[seed_at]):
        return None
    if on_grid is prior:
        return hyperparameters, "its own hyperparameters"
    return transfer_hyperparameters(on_grid, prior, hyperparameters), f"its own hyperparameters carried from its {seed.log_variance_grid.shape[0]}-node lattice"


def _single_class(nodes: F64Array, floor: float, top: float) -> ScaleMixturePrior:
    """A one-member, one-class prior on ``nodes``: the pooled lattice function's coordinates, which ``transfer_hyperparameters``
    continues from one lattice to another."""
    return scale_mixture_prior(
        class_index=np.zeros(1, dtype=np.int64), log_variance_offset=np.zeros(1), annotation_design=np.zeros((1, 0)),
        annotation_groups=(), nodes=nodes, floor=floor, top=top,
    )


def _density_start(seed: Seed, prior: ScaleMixturePrior, seed_at: I64Array) -> tuple[MixtureHyperparameters, str]:
    """The seed's density alone (the module docstring): its class with the most shared members (its largest class
    where none is shared) as the pooled density, continued onto ``prior``'s lattice with the seed's pooled roughness
    weight (``scale_mixture_prior``'s first block), every other coefficient zero and every other weight at its
    lambda = infinity edge, a start the EB moves from as from the nested start."""
    counts = np.bincount(seed.class_index[seed_at] if seed_at.shape[0] else seed.class_index, minlength=seed.log_density.shape[0])
    chosen = int(np.argmax(counts))
    grid = np.asarray(seed.log_variance_grid, dtype=np.float64)
    source = _single_class(grid, prior.kernel_floor, prior.kernel_top)
    target = _single_class(np.asarray(prior.log_variance_grid, dtype=np.float64), prior.kernel_floor, prior.kernel_top)
    density = np.asarray(seed.log_density[chosen], dtype=np.float64)
    # The pooled coordinates of the centred log density in the orthonormal sum-to-zero basis (``initial_hyperparameters``).
    pooled = source.coefficient_map[: source.grid_size, : source.pooled_size].T @ (density - density.mean())
    weight = np.asarray(seed.hyperparameters.log_smoothing[:1], dtype=np.float64)
    moved = transfer_hyperparameters(source, target, MixtureHyperparameters(coefficients=pooled, log_smoothing=weight))
    coefficients = np.zeros(prior.coefficient_size)
    coefficients[: prior.pooled_size] = moved.coefficients[: target.pooled_size]
    log_smoothing = np.full(len(prior.smoothing_blocks), np.inf)
    log_smoothing[0] = weight[0]
    return MixtureHyperparameters(coefficients=coefficients, log_smoothing=log_smoothing), f"the density of its class {chosen} alone"


def warm_start(seed: Seed, prior: ScaleMixturePrior, member_rows: I64Array, scales: F64Array, variant_class: np.ndarray) -> WarmStart | None:
    """``seed`` as the start of a fit of ``prior`` over the members ``member_rows`` (Stage 0's active rows, sorted store
    rows of the store whose ``variant_class`` is given) with Stage 0's ``scales`` (the module docstring), or None, with
    the reason logged, where the seed names rows outside this store or gives a start that is not finite."""
    rows = np.asarray(member_rows, dtype=np.int64)
    if int(seed.store_rows[-1]) >= int(np.asarray(variant_class).shape[0]):
        log(f"warm seeds: {seed.source} ({seed.model_name}) names store rows this store does not have; not used")
        return None
    _shared, at, seed_at = np.intersect1d(rows, seed.store_rows, assume_unique=True, return_indices=True)
    mean = np.zeros(rows.shape[0])
    ratio = np.asarray(scales, dtype=np.float64)[at] / seed.signed_scales[seed_at]
    mean[at] = seed.means[seed_at] * ratio
    labels = _class_labels(rows, prior.class_index, prior.class_count, variant_class)
    seed_labels = _class_labels(seed.store_rows, seed.class_index, seed.log_density.shape[0], variant_class)
    found = _own_prior(seed, prior, labels, seed_labels, at, seed_at)
    hyperparameters, how = found if found is not None else _density_start(seed, prior, seed_at)
    if not np.all(np.isfinite(hyperparameters.coefficients)) or not np.all(np.isfinite(mean)):
        log(f"warm seeds: {seed.source} ({seed.model_name}) gives no finite start on this prior; not used")
        return None
    note = (
        f"warm start: {seed.model_name} of {seed.source} ({at.shape[0]:,} of this fit's {rows.shape[0]:,} members mapped; "
        f"{how}; its noise variance {seed.noise:.6g})"
    )
    log(f"warm seeds: {note}")
    return WarmStart(hyperparameters=hyperparameters, noise=float(seed.noise), mean=mean, note=note)
