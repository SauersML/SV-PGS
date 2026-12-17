"""Saved fits as the start of another fit's mode search (``full_data_fit._mode_mixture``).

Two fits to be compared, such as a study's two arms, score the same modes only if both have looked for them, so each search starts
from the modes of the same saved fits (``artifact.save_model``). For every fixed point of its mixture, a saved model of a
quantitative trait holds each member's natural parameters, and with them its exact posterior mean (``component_mean``), the
fixed point's noise variance (``component_noises``) and the level of its prior's variances (``component_levels``).

``start_components`` carries them to another fit's members by store row: a member keeps its raw effect, and one that the saved fit
did not have starts at zero. They are starts only. Each is solved again, and the new fit's own evidence weighs where it ends."""

from __future__ import annotations

import contextvars
import hashlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.artifact import _METADATA, FittedModel, load_model
from sv_pgs.config import TraitType
from sv_pgs.draw_laws import _FLOAT64_BYTES, ProductMixtureDraws, tile_rows
from sv_pgs.progress import log
from sv_pgs.tilted_laws import _ROW_INTERMEDIATES, _components


@dataclass(frozen=True)
class Seed:
    """One model of the saved fit at ``source``: the members it was fitted on, by store row, and its mode mixture's fixed points,
    the main one first."""

    source: str
    model_name: str
    # The SHA-256 of the saved model.json.
    digest: str
    # Sorted; with the standard deviation of each member's codes on the training rows.
    store_rows: I64Array
    signed_scales: F64Array
    # [components, members]: the standardized columns' posterior means. Then each component's noise variance, level and weight.
    components: F64Array
    noises: F64Array
    levels: F64Array
    weights: F64Array

    def __post_init__(self) -> None:
        rows, scales, components = np.asarray(self.store_rows), np.asarray(self.signed_scales), np.asarray(self.components)
        if rows.ndim != 1 or rows.dtype != np.int64 or rows.size == 0 or rows[0] < 0 or np.any(np.diff(rows) <= 0):
            raise ValueError("a seed's store rows must be sorted, distinct and non-negative.")
        if scales.shape != rows.shape or not np.all(np.isfinite(scales)) or np.any(scales <= 0.0):
            raise ValueError("a seed's scales must be positive, one per member.")
        if components.ndim != 2 or components.shape[0] == 0 or components.shape[1] != rows.size or not np.all(np.isfinite(components)):
            raise ValueError("a seed's mixture components must be finite, components x members.")
        noises, weights = np.asarray(self.noises), np.asarray(self.weights)
        if noises.shape != components.shape[:1] or not np.all(np.isfinite(noises)) or not np.all(noises > 0.0):
            raise ValueError("a seed's mixture components each need a positive noise variance.")
        if np.shape(self.levels) != components.shape[:1] or not np.all(np.isfinite(self.levels)):
            raise ValueError("a seed's mixture components each need a level.")
        if weights.shape != components.shape[:1] or not np.all(weights >= 0.0):
            raise ValueError("a seed's component weights must be non-negative, one per component.")


def component_mean(law: ProductMixtureDraws, working_bytes: int, component: int) -> F64Array:
    """Each member's posterior mean at one of the law's fixed points: the node responsibilities' average of h c_k, the mean of the
    N(h c_k, c_k) that the law draws from at lattice node k. The first component is the main fixed point. A tile of rows at a
    time within ``working_bytes``."""
    count = law.shape[0]
    means = np.empty(count)
    step = tile_rows(law, working_bytes)
    grid = np.asarray(law.log_variance_grid, dtype=np.float64)
    classes = np.asarray(law.class_index)
    scales, density = law.prior_of(component)
    for start in range(0, count, step):
        rows = np.arange(start, min(start + step, count))
        for position in np.unique(classes[rows]):
            members = rows[classes[rows] == position]
            shift = np.asarray(law.shift[component, members], dtype=np.float64)
            terms = _components(
                density[position], scales[members], grid,
                np.asarray(law.omega[component, members], dtype=np.float64), shift,
            )
            means[members] = shift * np.sum(np.asarray(terms.responsibility) * np.asarray(terms.conditional_variance), axis=1)
    return means


def component_means(law: ProductMixtureDraws, working_bytes: int, host_bytes: int = 0, cpu_threads: int = 1) -> F64Array:
    """``component_mean`` of each of the law's components [components, members], as many at once as ``host_bytes`` holds of one
    call's arrays over the lattice, at most ``cpu_threads`` and at least one. The bits are the same for any number of threads."""
    rows, count = int(law.shape[0]), int(law.weights.shape[0])
    per_call = min(rows, tile_rows(law, working_bytes)) * int(np.shape(law.log_variance_grid)[0]) * _ROW_INTERMEDIATES * _FLOAT64_BYTES
    threads = max(1, min(count, int(cpu_threads), int(host_bytes) // max(per_call, 1)))
    if threads == 1 or count <= 1:
        return np.stack([component_mean(law, working_bytes, component) for component in range(count)])
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = [pool.submit(contextvars.copy_context().run, component_mean, law, working_bytes, component) for component in range(count)]
        return np.stack([future.result() for future in futures])


def component_shares(law: ProductMixtureDraws) -> F64Array:
    """Each component's weight, averaged over the members and, where the law has several, over its priors."""
    members = sum(share * np.bincount(place, minlength=law.weights.shape[1]) for share, place in law.priors())
    return np.asarray(law.weights, dtype=np.float64) @ members / law.shape[0]


def component_noises(law: ProductMixtureDraws, noise: float) -> F64Array:
    """The noise variance sigma_c^2 of each of the law's components, the main fixed point's first, from the mixture's
    (``noise``, taken for sum_c w_c sigma_c^2 with ``component_shares`` as w: exact at a genome of one place, and else but for what
    the places' weights change in the fit to the samples, which a solve that starts there moves away). A component's omega is its members' squared projected columns
    over its own noise (``full_data_fit._mode_mixture``), so r_c = sigma_c^2 / sigma_0^2 is omega_0 / omega_c at every
    member (the median over the members where both are positive; one where none is), and sigma_0^2 = noise / sum_c w_c r_c."""
    main = np.asarray(law.omega[0], dtype=np.float64)
    ratios = np.ones(law.omega.shape[0])
    for component in range(1, ratios.shape[0]):
        omega = np.asarray(law.omega[component], dtype=np.float64)
        usable = (main > 0.0) & (omega > 0.0)
        if usable.any():
            ratios[component] = np.median(main[usable] / omega[usable])
    return ratios * (float(noise) / float(component_shares(law) @ ratios))


def component_levels(law: ProductMixtureDraws) -> F64Array:
    """How far each component's prior has the log of all its variances above the main fixed point's (``full_data_fit.LEVELS``)."""
    main, _density = law.prior_of(0)
    return np.array([float(law.prior_of(component)[0][0] - main[0]) for component in range(law.omega.shape[0])])


def seeds_from_model(model: FittedModel, source: str, digest: str, working_bytes: int, host_bytes: int = 0, cpu_threads: int = 1) -> dict[str, Seed]:
    """Each model of ``model`` that can start another's search, by name: a quantitative one with a member. A binary
    model's fixed point is its sites, which no saved model holds."""
    seeds: dict[str, Seed] = {}
    for name, scoring, noise in zip(model.model_names, model.scoring, np.asarray(model.noise_variance)):
        law = scoring.posterior_draws
        if scoring.trait_type != TraitType.QUANTITATIVE or scoring.store_rows.shape[0] == 0:
            continue
        seeds[name] = Seed(
            source=source, model_name=name, digest=digest, store_rows=np.asarray(scoring.store_rows, dtype=np.int64),
            signed_scales=np.asarray(scoring.signed_scales, dtype=np.float64), components=component_means(law, working_bytes, host_bytes, cpu_threads),
            noises=component_noises(law, float(noise)), levels=component_levels(law), weights=component_shares(law),
        )
    return seeds


def read_seeds(directory: str | Path, working_bytes: int, host_bytes: int = 0, cpu_threads: int = 1) -> dict[str, Seed]:
    """``seeds_from_model`` of the saved model at ``directory``; none, with the reason logged, where it is not a whole one."""
    try:
        digest = hashlib.sha256((Path(directory) / _METADATA).read_bytes()).hexdigest()
        return seeds_from_model(load_model(directory), str(directory), digest, working_bytes, host_bytes, cpu_threads)
    except (OSError, ValueError, KeyError, TypeError) as error:
        log(f"warm seeds: {directory} is no seed ({error})")
        return {}


def start_components(seeds: Sequence[Seed], member_rows: I64Array, scales: F64Array, record_count: int, draw_count: int) -> tuple[F64Array, F64Array, F64Array]:
    """The modes of ``seeds`` on a fit's members, the sorted ``member_rows`` of a store of ``record_count`` records with Stage 0's
    ``scales``: the starts [starts, members], each one's noise variance and its level, none where no seed maps. A seed given twice starts the
    search once. Beside its main fixed point a seed gives every component of weight at least 1 / ``draw_count``: the scorer draws
    from the mixture that often, so a lighter one is expected in less than one draw."""
    rows = np.asarray(member_rows, dtype=np.int64)
    means: list[F64Array] = [np.zeros((0, rows.shape[0]))]
    noises: list[F64Array] = [np.zeros(0)]
    levels: list[F64Array] = [np.zeros(0)]
    distinct: dict[tuple[str, str], Seed] = {}
    for seed in seeds:
        distinct.setdefault((seed.digest, seed.model_name), seed)
    for seed in distinct.values():
        if int(seed.store_rows[-1]) >= int(record_count):
            log(f"warm seeds: {seed.source} ({seed.model_name}) names store rows this store does not have; no mode start")
            continue
        _shared, at, seed_at = np.intersect1d(rows, seed.store_rows, assume_unique=True, return_indices=True)
        chosen = [0, *(np.flatnonzero(seed.weights[1:] >= 1.0 / draw_count) + 1).tolist()]
        mapped = np.zeros((len(chosen), rows.shape[0]))
        mapped[:, at] = seed.components[np.ix_(chosen, seed_at)] * (np.asarray(scales, dtype=np.float64)[at] / seed.signed_scales[seed_at])
        means.append(mapped)
        noises.append(seed.noises[chosen])
        levels.append(seed.levels[chosen])
        log(
            f"warm seeds: mode starts from {seed.model_name} of {seed.source}: components {', '.join(map(str, chosen))} "
            f"({at.shape[0]:,} of this fit's {rows.shape[0]:,} members mapped)"
        )
    return np.concatenate(means), np.concatenate(noises), np.concatenate(levels)
