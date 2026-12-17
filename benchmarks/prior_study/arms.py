"""The learned prior against simpler priors and the true one, in one engine, on the traits of ``traits``.

Arms (all but the ``exact`` ones by ``stage2_wiring.fit_models``: the same genotypes, covariates, inference, mode mixture
and scoring):

- ``full``: the production prior: a density per variant class, smooths of length, frequency and every annotation.
- ``one_density``: one learned density for all records; no class, frequency or annotation enters.
- ``one_gaussian``: one Gaussian for all records, its variance the maximum of the engine's own evidence (the ELBO).
- ``exact_gaussian``: the same prior without the engine: its exact posterior, its variance by restricted maximum
  likelihood (``exact_reml``). Its difference from ``one_gaussian`` is what the engine's inference costs. A yes/no trait
  goes in as zeros and ones, and the effects are divided by the variance the covariates leave of it: log odds, to first order.
- ``oracle``: the prior the effects were drawn from, given; nothing about it is learned. A yes/no trait's is brought from the
  liability it was drawn on into the log odds the engine fits (``truth_of``).
- ``exact_oracle``: that prior without the engine: its exact posterior by Gibbs sampling (``gibbs``), the noise given too.
- ``svs_given``: the SVs' true prior given, everything else learned as in ``one_density``. For the traits whose truth
  tells only SVs from other records (``traits.SV_SCENARIOS``).
- ``one_density_true_start`` and ``one_density_sparse_start``: ``one_density`` begun at the average of the records' true densities,
  and at a density of a few large effects.
- ``full_sparse_start``: ``full`` begun far from the one variance it learns first, at a density of a few large effects. A fit that has
  converged gives the same answer from both.
- ``full_near_start``: ``full`` begun at one narrow bell with the variance that ``exact_gaussian`` learns from the same people.

``--measurement without_svs`` hides the SVs from any arm: every record of at least 50 bp has one value in everybody. The
people, the traits and the truth stay, so the difference from ``truth`` is what the SVs bring. ``altered`` has more names, which
misread the SVs or give each a tag. ``--train-group EUR+AFR_admixed:300`` trains on Europeans, 300 of them replaced by others.

``one_gaussian`` and ``oracle`` replace the empirical Bayes step from here, so that production code carries no option for a benchmark.

    python -m benchmarks.prior_study.arms fit --cohort <cohort> --arm full --train 5000 --scenarios sparse --out <results>
    python -m benchmarks.prior_study.arms table --out <results>
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import mannwhitneyu, norm

from benchmarks import gibbs
from benchmarks.prior_study import altered, genes, traits
from benchmarks.prior_study.exact_reml import fit_exact_gaussian
from sv_pgs import full_data_fit, scale_mixture_ep, stage2_wiring
from sv_pgs.annotation_design import AnnotationDesign
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.copy_number import allele_count_decode
from sv_pgs.dosage_store import (
    CODES_PER_DOSAGE,
    DEFAULT_INNER_CHUNK_ROWS,
    VARIANT_CLASSES,
    DosageStore,
    VariantTable,
    write_dosage_store,
)
from sv_pgs.draw_laws import ProductMixtureDraws
from sv_pgs.fast_scoring import ScoringPlan, score_genetic
from sv_pgs.fit_model import DRAW_COUNT
from sv_pgs.scale_mixture_ep import (
    HyperStep,
    MixtureHyperparameters,
    OuterFit,
    ScaleMixturePrior,
    prior_second_moment,
    scale_mixture_prior,
)
from sv_pgs.store_converter import overlap_group_first

ARMS = ("full", "one_density", "one_gaussian", "exact_gaussian", "oracle", "exact_oracle", "svs_given", "one_density_true_start", "one_density_sparse_start", "full_sparse_start", "full_near_start")
SPARSE_SHARE = 0.01
"""``full_sparse_start``: the share of records that hold all but 1% of the prior variance."""
NEAR_WIDTH = 0.5
"""``full_near_start``: the bell's standard deviation in the log variance."""
SWEEPS, CHAINS = 8_000, 4
"""``exact_oracle``: of the sampler. The chains run at once, each on a processor of its own."""
SAMPLING_ERROR = 0.01
"""``exact_oracle`` has converged where its chains' disagreement adds less than this share to the variance of the score."""
INTERVAL = 0.9
HIDDEN_PART = {"own": genes.GENE, "genes": genes.VARIANT}
"""``--measurement`` in a cohort of ``genes.py``: what the fit doesn't see."""
ALL = "all"
"""``--train-group``: people of every ancestry group train."""
RECORD = "record"
"""The store column that carries each record's row to the oracle's prior."""
GAUSSIAN_SPACING = 0.1
"""``one_gaussian``'s lattice of log variances: a variance between two nodes is their mixture, within 0.3% of one
Gaussian's fourth moment."""
GAUSSIAN_REACH = 2.0
"""How far above the moments' log variance ``one_gaussian`` looks at first, and how far it goes on where the best is there."""
GOLDEN = 0.5 * (np.sqrt(5.0) - 1.0)


@contextlib.contextmanager
def replaced(module, required: bool = True, **values: Callable) -> Iterator[None]:
    """``module`` with these functions in place of its own. A ``required`` one that the block never calls is an error:
    the engine no longer reads that name, so the arm would be the production fit under another label."""
    before, uncalled = {name: getattr(module, name) for name in values}, set(values)

    def watched(name: str, value: Callable) -> Callable:
        def call(*arguments, **options):
            uncalled.discard(name)
            return value(*arguments, **options)
        return call

    for name, value in values.items():
        setattr(module, name, watched(name, value))
    try:
        yield
    finally:
        for name, value in before.items():
            setattr(module, name, value)
    if required and uncalled:
        raise RuntimeError(f"{module.__name__} never called {', '.join(sorted(uncalled))}: this arm's prior was not used")


def density_hyperparameters(prior: ScaleMixturePrior, weights: np.ndarray) -> MixtureHyperparameters:
    """The hyperparameters whose class densities are ``weights`` [classes, nodes] on the prior's lattice."""
    log_weights = np.log(np.maximum(weights, 1e-200))
    basis = prior.coefficient_map[: prior.grid_size, : prior.pooled_size]
    parts = [basis.T @ log_weights[0]]
    if prior.class_count > 1:
        parts += [basis.T @ (row - log_weights[0]) for row in log_weights]
    coefficients = np.zeros(prior.coefficient_size)
    head = np.concatenate(parts)
    coefficients[: head.size] = head
    return MixtureHyperparameters(coefficients=coefficients, log_smoothing=np.zeros(len(prior.smoothing_blocks)))


def settled(hyperparameters: MixtureHyperparameters, tolerance: float) -> OuterFit:
    """The outer loop's record where there is nothing left to learn."""
    step = HyperStep(hyperparameters=hyperparameters, evidence=np.nan, smoothing_gradient=0.0, stationarity_steps=np.zeros(0),
                     stationarity_errors=np.zeros(0), stationarity_gain=0.0)
    return OuterFit(hyperparameters=hyperparameters, step=step, newton_decrement=0.0, remaining_gain=0.0, prediction_move=0.0,
                    prediction_tolerance=2.0 * tolerance, iterations=1, halvings=0, unresolved=0, history=(), certified=True)


def fixed_points(oracle, hyperparameters: list[MixtureHyperparameters]) -> np.ndarray:
    if any(point is None for point in oracle(hyperparameters)):
        raise FloatingPointError(f"no fixed point at given hyperparameters: {oracle.refusals}")
    return np.array(oracle.elbo, dtype=np.float64)


def given_prior(prior, starts, oracle, _working_bytes, tolerance, _courses) -> list[OuterFit]:
    fixed_points(oracle, list(starts))
    return [settled(start, tolerance) for start in starts]


def best_gaussian(moments, prior, starts, oracle, working_bytes, tolerance, _courses) -> list[OuterFit]:
    """Each model's one Gaussian variance at the ELBO's maximum over the lattice, by golden sections, all models at once.
    The search begins below ``moments``, the log variances of the engine's moment estimates, and goes above only where the
    ELBO still rises: at a variance far too large one mean-field solve takes hundreds of sweeps.
    A start that is a density already is kept."""
    if any(np.any(start.coefficients) for start in starts):
        return given_prior(prior, starts, oracle, working_bytes, tolerance, _courses)
    nodes = np.asarray(prior.log_variance_grid)

    def at(level: np.ndarray) -> list[MixtureHyperparameters]:
        result = []
        for value in level:
            lower = int(np.clip(np.searchsorted(nodes, value) - 1, 0, nodes.size - 2))
            upper_share = (np.exp(value) - np.exp(nodes[lower])) / (np.exp(nodes[lower + 1]) - np.exp(nodes[lower]))
            weights = np.zeros((1, nodes.size))
            weights[0, lower], weights[0, lower + 1] = 1.0 - upper_share, upper_share
            result.append(density_hyperparameters(prior, weights))
        return result

    low, high = np.full(len(starts), nodes[0]), np.clip(moments + GAUSSIAN_REACH, nodes[0] + GAUSSIAN_REACH, nodes[-1])
    rising = np.ones(len(starts), dtype=bool)
    while np.any(rising):
        top = high
        inner, outer = high - GOLDEN * (high - low), low + GOLDEN * (high - low)
        inner_value, outer_value = fixed_points(oracle, at(inner)), fixed_points(oracle, at(outer))
        while np.max(high - low) > GAUSSIAN_SPACING:
            left = inner_value > outer_value
            low, high = np.where(left, low, inner), np.where(left, outer, high)
            inner, outer = high - GOLDEN * (high - low), low + GOLDEN * (high - low)
            fresh = fixed_points(oracle, at(np.where(left, inner, outer)))
            inner_value, outer_value = np.where(left, fresh, outer_value), np.where(left, inner_value, fresh)
        best = 0.5 * (low + high)
        rising &= (top - best < GAUSSIAN_SPACING) & (top < nodes[-1])
        low, high = np.where(rising, top - GAUSSIAN_REACH, best), np.where(rising, np.minimum(top + GAUSSIAN_REACH, nodes[-1]), best)
    chosen = at(best)
    fixed_points(oracle, chosen)
    return [settled(entry, tolerance) for entry in chosen]


def sparse_start(prior: ScaleMixturePrior, mean_variance: float) -> MixtureHyperparameters:
    """A density of the given mean variance in two bells: ``SPARSE_SHARE`` of the records at a large variance, the others
    at 1 / 10,000 of it."""
    nodes = np.asarray(prior.log_variance_grid)
    # A bell of width 1 in the log variance has e^(1/2) times its centre's variance as its mean.
    large = np.log(mean_variance / (SPARSE_SHARE + 1e-4 * (1.0 - SPARSE_SHARE))) - 0.5
    bells = [np.exp(-0.5 * np.square(nodes - centre)) for centre in (large - np.log(1e4), large)]
    weights = (1.0 - SPARSE_SHARE) * bells[0] / bells[0].sum() + SPARSE_SHARE * bells[1] / bells[1].sum()
    return density_hyperparameters(prior, np.tile(np.maximum(weights, 1e-15), (prior.class_count, 1)))


def near_start(prior: ScaleMixturePrior, total: float) -> MixtureHyperparameters:
    """One narrow bell for every class, with the summed prior variance ``total`` and, as in the engine's start, every weight
    at infinity."""
    nodes = np.asarray(prior.log_variance_grid)
    width, basis = max(NEAR_WIDTH, float(np.max(np.diff(nodes)))), prior.coefficient_map[: prior.grid_size, : prior.pooled_size]

    def at(centre: float) -> MixtureHyperparameters:
        bell = -0.5 * np.square((nodes - centre) / width)
        coefficients = np.zeros(prior.coefficient_size)
        coefficients[: prior.pooled_size] = basis.T @ (bell - bell.mean())
        return MixtureHyperparameters(coefficients=coefficients, log_smoothing=np.full(len(prior.smoothing_blocks), np.inf))

    low, high = float(nodes[0]), float(nodes[-1])
    while high - low > 1e-9:
        centre = 0.5 * (low + high)
        low, high = (centre, high) if float(np.sum(prior_second_moment(prior, at(centre)))) < total else (low, centre)
    return at(high)


def true_start(prior: ScaleMixturePrior, log_variance: np.ndarray, causal: np.ndarray) -> MixtureHyperparameters:
    """The density nearest to the average of the records' true ones that is made of bells of width 1: one for each record's
    ``log_variance`` with an effect, less its offset, by its probability ``causal`` of having one, and one at the lattice's low end."""
    nodes = np.asarray(prior.log_variance_grid)
    places, share = np.unique(np.round(log_variance - prior.log_variance_offset, 2), return_inverse=True)
    bells = np.exp(-0.5 * np.square(nodes - np.append(places, nodes[0])[:, None]))
    weights = np.append(np.bincount(share, weights=causal), np.sum(1.0 - causal)) / causal.size
    density = weights @ (bells / np.maximum(bells.sum(axis=1, keepdims=True), 1e-300))
    return density_hyperparameters(prior, np.tile(np.maximum(density, 1e-15), (prior.class_count, 1)))


@contextlib.contextmanager
def begun_at(start: Callable[[ScaleMixturePrior, float], MixtureHyperparameters]) -> Iterator[None]:
    """The engine with its class densities learned from ``start(prior, mean variance)``. A yes/no trait starts at its densities. A
    quantitative one would first learn one variance: this start replaces that whole stage. The one variance that a yes/no trait is averaged with
    comes from the same function and stays the engine's."""
    own = full_data_fit.fit_place

    def densities(prior, mean_variances, timed, *engine) -> list[MixtureHyperparameters]:
        if timed is not None and any(sites is not None for sites in timed._oracle.sites):
            return own(prior, mean_variances, timed, *engine)
        return [start(prior, float(mean_variance)) for mean_variance in mean_variances]

    with replaced(full_data_fit, initial_hyperparameters=start), replaced(full_data_fit, required=False, fit_place=densities):
        yield


@contextlib.contextmanager
def svs_given(log_effect: Callable[[], np.ndarray], causal: float) -> Iterator[None]:
    """The engine with the density of its class 1, the SVs, held at the true one: a share ``causal`` has an effect, whose log
    variance on the standardized genotype is ``log_effect`` for each member. Class 0 is learned as if it were the only one.

    The held density stands on two nodes: the lowest, where the kernel is flat and so no effect is seen, and the one nearest
    to the SVs' variances, which their offsets then meet exactly. The coefficients don't reach it: its rows of the
    coefficient map are zero, so no gradient, curvature or penalty of the SVs' class moves anything."""
    built, parts, lines = scale_mixture_prior, scale_mixture_ep._density_and_scale, scale_mixture_ep._lines
    line_start: list[np.ndarray | None] = [None]

    def effect_node(nodes: np.ndarray, offset: np.ndarray, svs: np.ndarray) -> int:
        return int(np.argmin(np.abs(nodes - np.median(log_effect()[svs] - offset[svs]))))

    def prior_with_svs(*, class_index, log_variance_offset, nodes, **design) -> ScaleMixturePrior:
        svs, nodes = class_index == 1, np.asarray(nodes)
        node = nodes[effect_node(nodes, log_variance_offset, svs)]
        prior = built(class_index=class_index, log_variance_offset=np.where(svs, log_effect() - node, log_variance_offset), nodes=nodes, **design)
        reach = prior.coefficient_map.copy()
        reach[prior.grid_size : 2 * prior.grid_size] = 0.0
        return replace(prior, coefficient_map=reach)

    def density_and_scale(prior: ScaleMixturePrior, coefficients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        density, scale = parts(prior, coefficients)
        if line_start[0] is None or coefficients is line_start[0]:  # a line's direction moves nothing of the held density
            density = density.copy()
            density[1] = np.log(1e-200)
            density[1, effect_node(prior.log_variance_grid, prior.log_variance_offset, prior.class_index == 1)] = np.log(causal)
            density[1, 0] = np.log1p(-causal)
        return density, scale

    def lines_from(prior: ScaleMixturePrior, log_smoothing: np.ndarray, origin: np.ndarray, *rest):
        line_start[0] = origin
        try:
            return lines(prior, log_smoothing, origin, *rest)
        finally:
            line_start[0] = None

    with (
        replaced(stage2_wiring, scale_mixture_prior=prior_with_svs), replaced(scale_mixture_ep, _density_and_scale=density_and_scale),
        replaced(scale_mixture_ep, required=False, scale_mixture_prior=prior_with_svs, _lines=lines_from),
    ):
        yield


@contextlib.contextmanager
def arm_prior(arm: str, truth: dict | None, quality: np.ndarray, near: float | None = None) -> Iterator[None]:
    """The engine with ``arm``'s prior in place of the production one. ``near``: the summed prior variance of ``full_near_start``."""
    if arm == "full":
        yield
        return
    if arm in ("full_sparse_start", "full_near_start"):
        with begun_at(sparse_start if arm == "full_sparse_start" else lambda prior, _mean_variance: near_start(prior, near)):
            yield
        return
    if arm in ("one_density", "one_density_sparse_start"):
        begun = contextlib.nullcontext() if arm == "one_density" else begun_at(sparse_start)
        with replaced(stage2_wiring, frequency_annotation=lambda _values: {}), begun:
            yield
        return
    members: dict[str, np.ndarray] = {}
    own = threading.local()  # of the trait whose fit this thread is in; ``members`` is the same for every trait
    production_fit, production_moments = stage2_wiring.fit_empirical_bayes, full_data_fit.moment_starts

    def keep_variance(log_genotype_variance: np.ndarray) -> dict[str, np.ndarray]:
        members["log_variance"] = log_genotype_variance
        return {}

    def no_annotations(annotations, _legends, *, class_index, **_options) -> AnnotationDesign:
        members["rows"] = np.asarray(annotations[RECORD]).astype(np.int64)
        return AnnotationDesign(design=np.zeros((class_index.shape[0], 0)), groups=(), names=())

    def log_effect() -> np.ndarray:
        """The log variance of each record with an effect, on the engine's scale."""
        return members["log_variance"] + np.log(quality[members["rows"]]) + truth["log_scale"][members["rows"]] + truth["nodes"][-1]

    if arm == "one_density_true_start":
        def start(prior: ScaleMixturePrior, _mean_variance: float) -> MixtureHyperparameters:
            return true_start(prior, log_effect(), truth["weights"][truth["class_index"][members["rows"]], -1])

        with replaced(stage2_wiring, frequency_annotation=keep_variance, annotation_design=no_annotations), begun_at(start):
            yield
        return
    if arm == "svs_given":
        with replaced(stage2_wiring, frequency_annotation=keep_variance, annotation_design=no_annotations), svs_given(log_effect, float(truth["weights"][1, -1])):
            yield
        return

    def simple_prior(*, class_index, log_variance_offset, nodes, floor, top, **_design) -> ScaleMixturePrior:
        if arm == "one_gaussian":
            nodes = np.arange(nodes[0], nodes[-1], GAUSSIAN_SPACING)
        else:
            # The engine's offsets are the columns' log variances less their largest, a level its learned densities take
            # up (``imputation_reliability.standardized_terms``); the true densities have their own.
            log_variance_offset = members["log_variance"] + np.log(quality[members["rows"]]) + truth["log_scale"][members["rows"]]
            nodes, floor, top = truth["nodes"], truth["nodes"][0], truth["nodes"][-1]
            present, class_index = np.unique(truth["class_index"][members["rows"]], return_inverse=True)
            members["weights"] = truth["weights"][present]
        return scale_mixture_prior(
            class_index=class_index, log_variance_offset=log_variance_offset, annotation_design=np.zeros((class_index.shape[0], 0)),
            annotation_groups=(), nodes=nodes, floor=floor, top=top,
        )

    def fit_given(**arguments):
        prior = arguments["prior"]
        if arm == "oracle":
            start = density_hyperparameters(prior, members["weights"])
        else:
            start = MixtureHyperparameters(coefficients=np.zeros(prior.coefficient_size), log_smoothing=np.zeros(len(prior.smoothing_blocks)))
        return production_fit(**{"starts": [start] * arguments["gaussian"].model_count, **arguments})

    def keep_moments(*arguments):
        found = production_moments(*arguments)
        own.moments = np.log([moment.mean_variance for moment in found])
        return found

    def learn(*arguments) -> list[OuterFit]:
        return given_prior(*arguments) if arm == "oracle" else best_gaussian(own.moments, *arguments)

    unmoved = SimpleNamespace(refine=False, extend=False, record=lambda: "the prior is given")
    with (
        replaced(stage2_wiring, frequency_annotation=keep_variance, annotation_design=no_annotations, scale_mixture_prior=simple_prior, fit_empirical_bayes=fit_given),
        replaced(stage2_wiring, required=False, lattice_check=lambda *_arguments: unmoved),  # a failed fit is not checked
        replaced(full_data_fit, moment_starts=keep_moments, _timed_hyperparameters=learn),
        # The arm's prior alone: a yes/no trait isn't averaged with another one.
        replaced(full_data_fit, required=False, _average_priors=lambda _main, _statistics, _seed, mixture, *_peaks: mixture),
    ):
        yield


def log_odds_per_liability(known: np.ndarray, residual: float, cases: float) -> float:
    """What one unit of liability is worth in log odds: the best slope of a logistic model, its intercept free, of every
    person's risk on ``known``, the liability that genotypes and covariates give. The rest is normal with standard deviation
    ``residual``, and a share ``cases`` of the people lies above the threshold. The two models aren't the same one, so this is the
    best single factor and not an exact translation."""
    reach = 9.0 * residual
    threshold = brentq(lambda t: norm.sf((t - known) / residual).mean() - cases, known.min() - reach, known.max() + reach)
    risk, level, slope = norm.sf((threshold - known) / residual), logit(cases), 0.0

    def loss(level: float, slope: float) -> float:
        return np.mean(np.logaddexp(0.0, level + slope * known) - risk * (level + slope * known))

    for _step in range(100):
        fitted = expit(level + slope * known)
        weight, missed = fitted * (1.0 - fitted), risk - fitted
        centre = weight @ known / weight.sum()
        change = missed @ (known - centre) / (weight @ np.square(known - centre))
        shift, part, now = missed.sum() / weight.sum() - change * centre, 1.0, loss(level, slope)
        while part > 1e-9 and loss(level + part * shift, slope + part * change) > now + 1e-12:
            part *= 0.5  # with few cases and a few people far out, whole steps can run away
        level, slope = level + part * shift, slope + part * change
        if abs(change) < 1e-9 * abs(slope):
            return float(slope)
    raise FloatingPointError("the logistic model of the risk found no slope")


def cases_of(scenario: str) -> float | None:
    """The share of cases of a yes/no trait, and None for a quantitative one."""
    return genes.SCENARIOS[scenario][2] if scenario in genes.SCENARIOS else traits.PREVALENCE.get(scenario)


def truth_of(folder: Path, measurement: str = "truth") -> dict[str, np.ndarray]:
    """A trait's truth in the units of its fit: for a yes/no trait the effects, the genetic value and the prior's variances are
    those of the log odds, not of the liability they were drawn on, and ``unit`` is what one of the liability is worth in them (1 for
    a quantitative trait). Where ``measurement`` hides a part of a cohort of ``genes``, the prior is that of what is left."""
    truth = {**np.load(folder / "truth.npz"), "unit": 1.0}
    if measurement in HIDDEN_PART:
        truth |= dict(np.load(folder / f"prior_{measurement}.npz"))
    scenario, heritability = folder.name.rsplit("_s", 1)[0].rsplit("_h", 1)
    cases = cases_of(scenario)
    if cases:
        # A trait of ``genes`` is another one with its noise, and more effects on top.
        noise = 1.0 - (genes.BASE_HERITABILITY if scenario in genes.SCENARIOS else float(heritability))
        known = truth["genetic_value"] + traits.covariate_part(dict(np.load(folder.parents[1] / "samples.npz")))
        unit = log_odds_per_liability(known, np.sqrt(noise), cases)
        truth |= {"unit": unit, "per_allele": unit * truth["per_allele"], "genetic_value": unit * truth["genetic_value"], "log_scale": truth["log_scale"] + 2.0 * np.log(unit)}
    return truth


def scenario_folders(cohort: Path, scenarios: list[str], heritabilities: list[float], seeds: list[int]) -> list[Path]:
    return [cohort / "study" / f"{scenario}_h{heritability}_s{seed}" for scenario in scenarios for heritability in heritabilities for seed in seeds]


@dataclass(frozen=True)
class Cohort:
    """What a fit may see, and who trains and who is held out."""

    root: Path
    measurement: str
    codes: np.ndarray
    table: dict
    variants: dict
    quality: np.ndarray
    covariates: np.ndarray
    """[people, covariates], the intercept first."""
    training: np.ndarray
    test: np.ndarray
    annotations: dict[str, np.ndarray]
    """What ``full`` learns the prior variance from."""
    legends: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """The names of the levels of those that are factors."""

    @classmethod
    def open(cls, root: Path, measurement: str, train_count: int, train_group: str = ALL) -> Cohort:
        """``train_count`` of the people not held out train, all of one ancestry group where one is named, or but for the
        number after a second group's name (``EUR+AFR_admixed:300``)."""
        samples, table = dict(np.load(root / "samples.npz")), dict(np.load(root / "study_table.npz"))
        variants, measured = dict(np.load(root / "variants.npz")), measurement == "measured"
        names, (home, _, others) = samples["group_names"][samples["group"]], train_group.partition("+")
        at_home = (home == ALL) | (names == home)
        training = np.random.default_rng(0).choice(np.flatnonzero(~samples["is_test"] & at_home), size=train_count, replace=False)
        if others:
            group, number = others.split(":")
            joining = np.random.default_rng(1).permutation(np.flatnonzero(~samples["is_test"] & (names == group)))[:int(number)]
            training = np.concatenate([training[:train_count - joining.size], joining])
        # Pages that are written to stay in this process: the file is never changed.
        codes = np.load(root / f"observed_{'measured' if measured else 'truth'}.npy", mmap_mode="c")
        if measurement == "without_svs":
            codes[variants["cls"] == 3] = 0
        elif measurement in HIDDEN_PART:
            codes[table["part"] == HIDDEN_PART[measurement]] = 0
        elif measurement not in ("truth", "measured"):
            altered.alter(codes, measurement, table["is_sv"], variants["pos"], samples["group"], at_home)
        age = (samples["age"] - samples["age"].mean()) / samples["age"].std()
        return cls(
            root=root, measurement=measurement, codes=codes, table=table, variants=variants,
            quality=np.load(root / "imputation_measured.npz")["info"] if measured else np.ones(table["class_index"].size),
            covariates=np.column_stack([np.ones(age.size), samples["sex"], age, samples["batch"], np.load(root / "pcs_truth.npz")["pcs"]]),
            training=np.sort(training), test=np.flatnonzero(samples["is_test"]),
            annotations={name: table[name].astype(np.float64) for name in traits.FIT_ANNOTATIONS},
        )

    def dosages(self, rows, people: np.ndarray) -> np.ndarray:
        return np.asarray(self.codes[rows])[:, people].astype(np.float32) / CODES_PER_DOSAGE


@dataclass(frozen=True)
class HeldOutCodes:
    """The held-out people's codes as ``fast_scoring.CodeStore``."""

    cohort: Cohort
    reader_threads = 1

    @property
    def n_samples(self) -> int:
        return self.cohort.test.size

    @property
    def chromosome_starts(self) -> np.ndarray:
        return np.array([0, len(self.cohort.codes)])

    def read_codes(self, start: int, stop: int, _samples: None, out: np.ndarray) -> np.ndarray:
        out[...] = np.asarray(self.cohort.codes[start:stop])[:, self.cohort.test]
        return out


def write_store(root: Path, cohort: Cohort, classes: np.ndarray, annotations: dict[str, np.ndarray]) -> DosageStore:
    """The training people's codes as a dosage store."""
    variants, count = cohort.variants, classes.size
    blocks = [slice(start, start + DEFAULT_INNER_CHUNK_ROWS) for start in range(0, count, DEFAULT_INNER_CHUNK_ROWS)]
    sums = np.concatenate([
        np.stack([values.sum(axis=1), np.square(values).sum(axis=1)]) for values in (np.asarray(cohort.codes[block])[:, cohort.training].astype(np.uint64) for block in blocks)
    ], axis=1)
    names = [f"chr22-{row}".encode() for row in range(count)]
    scale, origin = allele_count_decode(count)
    position, reference = variants["pos"].astype(np.int64), variants["ref_len"].astype(np.int32)
    table = VariantTable(
        codes_per_unit=scale, value_origin=origin, chromosome=np.full(count, 22, dtype=np.int8), position=position, genetic_position_cm=variants["cm"].astype(np.float64),
        ref_length=reference, alt_length=variants["alt_len"].astype(np.int32), variant_class=classes, group_first=overlap_group_first(position, position + reference),
        sum_code=sums[0], sum_code2=sums[1], annotations=annotations, annotation_legends={name: legend for name, legend in cohort.legends.items() if name in annotations},
        id_bytes=np.frombuffer(b"".join(names), dtype=np.uint8), id_offsets=np.cumsum([0, *map(len, names)]),
    )
    write_dosage_store(root, cohort.training.size, table, (np.ascontiguousarray(np.asarray(cohort.codes[block])[:, cohort.training]) for block in blocks), codec="raw")
    return DosageStore.open(root)


@dataclass(frozen=True)
class Stage:
    """One stage of the empirical Bayes (the prior without annotations, then with them, then on a moved lattice), per model.
    Plain values: the engine's own record of a fit keeps its memory-mapped files, and a network disk then refuses to
    remove their folder, which ends a finished fit with an error."""

    seconds: float
    outcomes: list[str]
    """``certified``, or why not."""
    unresolved: list[int]
    untried: list[list[str]]
    """The penalty weights no plan of this stage or an earlier one was free to move."""
    bounds: list[float]
    """The bound on the log evidence (the ELBO) at the stage's prior."""
    evidence: list[float]
    """What the engine compares two ends of a search by (``ended_at``): that bound less the penalty, or V where it is certified and
    lower. A model that went back to its start has its value there, where nothing is penalized: the bound."""


class Watched(threading.local):
    """The stages of the fit that this thread is in: every trait has a fit of its own, and several run side by side."""

    def __init__(self) -> None:
        self.stages: list[Stage] = []
        self.tried: dict[int, set[str]] = {}


@contextlib.contextmanager
def learning_watched() -> Iterator[Watched]:
    """Every stage, as it ends. The outer loop holds the weights at infinity, where every annotation starts, until x is at
    its maximum, and it certifies a fit whose first plan has nothing left to gain: an annotation can stay out unseen.
    Where a fit begins again from the prior, only the last one's stages are kept."""
    seen = Watched()
    learn, search, whole = full_data_fit._timed_hyperparameters, scale_mixture_ep.hyper_step, stage2_wiring.fit_empirical_bayes
    restore_best, take_better = full_data_fit._FullDataMeanField.restore_best, full_data_fit._FullDataMeanField.take_better

    def searched(prior, *arguments, held_edges=frozenset(), **options) -> HyperStep:
        caller = sys._getframe(2).f_locals  # the outer loop's ``plan(model)`` or its search of one model, past the wrapper of ``replaced``
        model = caller["model"] if "model" in caller else caller["self"].model
        step = search(prior, *arguments, held_edges=held_edges, **options)
        seen.tried.setdefault(model, set()).update(block.name for position, block in enumerate(prior.smoothing_blocks) if position not in held_edges)
        return step

    def watched(prior, starts, oracle, working_bytes, tolerance, *arguments) -> list[OuterFit]:
        started = time.time()
        fits = learn(prior, starts, oracle, working_bytes, tolerance, *arguments)
        untried = [[block.name for block in prior.smoothing_blocks if block.name not in seen.tried.get(model, ())] for model in range(len(fits))]
        outcomes = ["certified" if fit.certified else fit.refusal or "uncertified" for fit in fits]
        evidence = [float(oracle.ended_at(model, fit, tolerance)) for model, fit in enumerate(fits)]
        seen.stages.append(Stage(time.time() - started, outcomes, [fit.unresolved for fit in fits], untried, [float(bound) for bound in oracle.elbo], evidence))
        return fits

    def back_at_best(oracle, fits, tolerance) -> list[OuterFit]:
        kept = restore_best(oracle, fits, tolerance)
        for model in np.flatnonzero(oracle.restored) if seen.stages else ():
            seen.stages[-1].evidence[model] = float(oracle.ended_at(model, kept[model], tolerance))
        return kept

    def one_of_two(oracle, other, fits, others, tolerance):
        """Two searches of one stage, from two starts, are one entry: of each model the one that is kept."""
        kept, taken = take_better(oracle, other, fits, others, tolerance)
        if len(seen.stages) > 1:
            second, first = seen.stages.pop(), seen.stages.pop()
            chosen = {name: [getattr(second if one else first, name)[model] for model, one in enumerate(taken)] for name in ("outcomes", "unresolved", "untried", "bounds", "evidence")}
            seen.stages.append(Stage(seconds=first.seconds + second.seconds, **chosen))
        return kept, taken

    def begun(**arguments):
        if arguments.get("starts") is None:
            seen.stages.clear()
            seen.tried.clear()
        return whole(**arguments)

    with (
        replaced(full_data_fit, required=False, _timed_hyperparameters=watched), replaced(scale_mixture_ep, required=False, hyper_step=searched),
        replaced(stage2_wiring, required=False, fit_empirical_bayes=begun), replaced(full_data_fit._FullDataMeanField, required=False, restore_best=back_at_best),
        replaced(full_data_fit._FullDataMeanField, required=False, take_better=one_of_two),
    ):
        yield seen


def fit_arm(cohort: Cohort, folders: list[Path], arm: str) -> list[dict]:
    """``arm`` fitted on the scenarios ``folders`` (together where they share a prior), each with what it learned."""
    phenotypes = np.column_stack([np.load(folder / "truth.npz")["phenotype"][cohort.training] for folder in folders])
    trait_types = [TraitType.BINARY if np.unique(values).size == 2 else TraitType.QUANTITATIVE for values in phenotypes.T]
    truth = truth_of(folders[0], cohort.measurement)
    annotations = {"quality": cohort.quality}
    if arm.startswith("full"):
        annotations |= cohort.annotations
    elif arm not in ("one_density", "one_density_sparse_start"):
        annotations[RECORD] = np.arange(cohort.quality.size, dtype=np.float64)
    codes = {variant_class.value: index for index, variant_class in enumerate(VARIANT_CLASSES)}
    classes = np.array([codes[name] for name in cohort.table["class_names"]], dtype=np.uint8)
    if arm in ("one_gaussian", "svs_given") or arm.startswith("one_density"):
        classes[:] = codes[VariantClass.SNV.value]
    if arm == "svs_given":
        classes[truth["class_index"] == 1] = codes[VariantClass.DELETION.value]  # any other class: they are the only ones in it
    captured: list[tuple] = []
    production_scoring = stage2_wiring.scoring_models

    def capture(fit, prior, statistics, *arguments, **options):
        captured.append((fit.hyperparameters, prior, tuple(seen.stages)))
        return production_scoring(fit, prior, statistics, *arguments, **options)

    covariates, near = cohort.covariates[cohort.training], None
    if arm == "full_near_start":
        genotypes, _means = centred(cohort)
        learned = fit_exact_gaussian(genotypes, covariates, phenotypes, DRAW_COUNT, traits.STUDY_SEED).variance[0] * log_odds_per_case(covariates, phenotypes)[0] ** 2
        near = float(learned * np.square(genotypes).mean(axis=1, dtype=np.float64).sum())
        del genotypes
    with tempfile.TemporaryDirectory(prefix="prior_study_", ignore_cleanup_errors=True) as directory:
        work = Path(directory)
        store = write_store(work / "store", cohort, classes, annotations)
        (work / "fit").mkdir()
        started = time.time()
        with store, arm_prior(arm, truth, cohort.quality, near), learning_watched() as seen, replaced(stage2_wiring, required=False, scoring_models=capture):
            fitted = stage2_wiring.fit_models(
                store=store, store_columns=np.arange(cohort.training.size), covariates=covariates,
                covariate_columns=np.ones((len(folders), covariates.shape[1]), dtype=bool), targets=phenotypes,
                training=np.ones(phenotypes.shape, dtype=bool), trait_types=trait_types, log_variance_offset=None,
                budget=detect_compute_budget(), work_dir=work / "fit", seed=traits.STUDY_SEED, draw_count=DRAW_COUNT,
            )
        seconds = time.time() - started
    certificate = fitted.certificate
    results = []
    for index, folder in enumerate(folders):
        scoring = fitted.scoring[index]
        # The prior each model was finished on, and the stages of its fit; a fit that failed has none and is scored as no genetic effect.
        prior, stages = next(((prior, stages) for learned, prior, stages in reversed(captured) if learned[0] is fitted.hyperparameters[index]), (None, ()))
        law = scoring.posterior_draws
        results.append({
            "folder": folder, "rows": np.asarray(scoring.store_rows), "genotype_variance": np.square(np.asarray(scoring.signed_scales) / CODES_PER_DOSAGE),
            "prior_variance": None if prior is None else law_variance(law),
            "prior": None if prior is None else {
                # With "component_prior", the scale and density hold several priors, one per component of weight "component_weights" each.
                **({} if law.prior is None else {"component_prior": law.prior, "component_weights": law.weights}),
                "class_index": law.class_index, "log_scale": law.log_scale, "log_density": law.log_density, "nodes": law.log_variance_grid,
                "rows": np.asarray(scoring.store_rows), "deviation": np.abs(np.asarray(scoring.signed_scales)) / CODES_PER_DOSAGE, "noise": float(fitted.noise_variance[index]),
            },
            "posterior_squares": posterior_squares(scoring.coefficients, scoring.posterior_draws.tile(0, scoring.coefficients.size)),
            "scores": None if prior is None else engine_scores(scoring, cohort),
            "meta": {
                "arm": arm, "fit_seconds": seconds, "fitted_together": len(folders), "noise_variance": float(fitted.noise_variance[index]),
                # The certificate speaks for the last stage of the empirical Bayes alone.
                "converged": bool(certificate.outer_criterion_met[index]) and all(stage.outcomes[0] == "certified" for stage in stages),
                "certified": bool(certificate.outer_criterion_met[index]), "stages": [stage.outcomes[0] for stage in stages],
                "untried": stages[-1].untried[0] if stages and arm not in ("one_gaussian", "oracle") else None,
                # A release whose trial had no fixed point counts as tried although nothing judged it: it is among these.
                "unresolved": sum(stage.unresolved[0] for stage in stages),
                "weights": None if prior is None else {
                    block.name: float(weight) if np.isfinite(weight) else None for block, weight in zip(prior.smoothing_blocks, fitted.hyperparameters[index].log_smoothing)
                },
                "bounds": [stage.bounds[0] for stage in stages], "evidence": [stage.evidence[0] for stage in stages],
                "learning_seconds": sum(stage.seconds for stage in stages), "remaining_gain": float(certificate.remaining_gain[index]),
                "mixture_components": int(certificate.mixture_components[index]), "passes": int(certificate.passes),
                "refusals": [reason for reason in certificate.refusals if reason.startswith(f"model {index}: ")],
            },
        })
    return results


def posterior_squares(mean: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Each record's E[effect^2 | data]. Over a class they sum to its effects' true sum of squares where the prior is right;
    the learned prior's own variance need not, as the data say little about the density beyond the largest effect."""
    return np.square(mean) + draws.var(axis=1, ddof=1)


def engine_scores(scoring, cohort: Cohort) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The test people's posterior mean and credible interval [people, 1 + classes]: the total, then each class's part."""
    row_class = cohort.table["class_index"][np.asarray(scoring.store_rows)]
    present = np.unique(row_class)
    parts = [
        replace(scoring, posterior_draws=scoring.posterior_draws.subset(members), **{name: getattr(scoring, name)[members] for name in ("store_rows", "signed_means", "signed_scales", "coefficients")})
        for members in (row_class == index for index in present)
    ]
    tails = np.zeros((2, cohort.test.size, 1 + len(parts)))

    def keep_tails(model: int, deviations: np.ndarray) -> None:
        tails[:, :, model] = np.quantile(deviations, [0.5 * (1 - INTERVAL), 0.5 * (1 + INTERVAL)], axis=0)

    means = score_genetic(HeldOutCodes(cohort), ScoringPlan.from_models([scoring, *parts]), detect_compute_budget(), reduce=keep_tails).means
    result = tuple(np.zeros((cohort.test.size, 1 + cohort.table["class_labels"].size)) for _ in range(3))
    for target, values in zip(result, (means, *(means + tails))):
        target[:, np.concatenate([[0], 1 + present])] = values
    return result


def centred(cohort: Cohort) -> tuple[np.ndarray, np.ndarray]:
    """The training people's dosages less each record's mean [records, people], and the means [records, 1]."""
    count = cohort.quality.size
    genotypes, means = np.empty((count, cohort.training.size), dtype=np.float32), np.empty((count, 1), dtype=np.float32)
    for first in range(0, count, traits.BLOCK):
        rows = slice(first, first + traits.BLOCK)
        block = cohort.dosages(rows, cohort.training)
        means[rows] = block.mean(axis=1, keepdims=True)
        genotypes[rows] = block - means[rows]
    return genotypes, means


@dataclass(frozen=True)
class Exact:
    """What an exact posterior gives ``fit_exact``."""

    variance: np.ndarray
    """The prior variance per allele [traits, records]."""
    noise_variance: np.ndarray
    effects: np.ndarray
    """float32 [records, traits, 1 + draws]: the posterior mean, then the draws."""
    meta: dict


def given_exactly(genotypes: np.ndarray, covariates: np.ndarray, phenotype: np.ndarray, noise: float, truth: dict) -> Exact:
    """One trait's posterior under the prior its effects were drawn from and its true noise variance."""
    root = np.linalg.qr(covariates)[0]
    beyond = genotypes - ((genotypes @ root) @ root.T).astype(np.float32)
    gram, score = (beyond @ beyond.T).astype(np.float64), (beyond @ phenotype).astype(np.float64)
    del beyond
    with np.errstate(divide="ignore"):
        log_density = np.log(truth["weights"])
    variances = np.exp(truth["nodes"] + truth["log_scale"][:, None])
    with ThreadPoolExecutor(CHAINS) as pool:
        found = list(pool.map(lambda chain: gibbs.sample(gram, score, noise, log_density, truth["class_index"], variances, SWEEPS, traits.STUDY_SEED + chain, chains=1), range(CHAINS)))
    means, draws = np.array([chain.mean[0] for chain in found]), np.concatenate([chain.draws[0] for chain in found])
    mean = means.mean(axis=0)
    error = float(np.sum(((means - mean) @ gram) * (means - mean)) / (CHAINS * (CHAINS - 1)) / (mean @ gram @ mean))
    return Exact(
        variance=np.sum(truth["weights"][truth["class_index"]] * variances, axis=1)[None], noise_variance=np.array([noise]),
        effects=np.concatenate([mean[None], draws]).T[:, None].astype(np.float32), meta={"passes": SWEEPS, "sampling_error": error, "converged": error < SAMPLING_ERROR},
    )


def log_odds_per_case(covariates: np.ndarray, phenotypes: np.ndarray) -> np.ndarray:
    """What a linear model's effect on each trait is worth in the engine's unit: for zeros and ones 1 over the variance that the
    covariates leave of them, which is log odds to first order, and 1 for a quantitative trait."""
    beyond = phenotypes - covariates @ np.linalg.lstsq(covariates, phenotypes, rcond=None)[0]
    left = np.square(beyond).sum(axis=0) / (len(beyond) - covariates.shape[1])
    return np.array([1.0 / variance if np.unique(values).size == 2 else 1.0 for variance, values in zip(left, phenotypes.T)])


def fit_exact(cohort: Cohort, folders: list[Path], arm: str) -> list[dict]:
    """``exact_gaussian`` on the scenarios ``folders``, or ``exact_oracle`` on one, as ``fit_arm``."""
    count, classes, class_count = cohort.quality.size, cohort.table["class_index"], cohort.table["class_labels"].size
    covariates, phenotypes = cohort.covariates[cohort.training], np.column_stack([np.load(folder / "truth.npz")["phenotype"][cohort.training] for folder in folders])
    genotypes, means = centred(cohort)
    started = time.time()
    if arm == "exact_oracle":
        truth = dict(np.load(folders[0] / "truth.npz"))
        rest = phenotypes[:, 0] - truth["genetic_value"][cohort.training]
        rest -= covariates @ np.linalg.lstsq(covariates, rest, rcond=None)[0]
        fitted = given_exactly(genotypes, covariates, phenotypes[:, 0], float(rest @ rest) / (rest.size - covariates.shape[1]), truth)
    else:
        found = fit_exact_gaussian(genotypes, covariates, phenotypes, DRAW_COUNT, traits.STUDY_SEED)
        unit = log_odds_per_case(covariates, phenotypes)
        fitted = Exact(
            np.repeat((found.variance * unit**2)[:, None], count, axis=1), found.noise_variance * unit**2, found.effects * unit.astype(np.float32)[None, :, None],
            {"passes": found.steps, "residual": found.residual},
        )
    seconds, draws = time.time() - started, fitted.effects.shape[2] - 1
    genotype_variance = np.square(genotypes).mean(axis=1, dtype=np.float64)
    del genotypes
    parts = np.zeros((cohort.test.size, len(folders), 1 + draws, 1 + class_count), dtype=np.float32)
    for index in range(class_count):
        members = np.flatnonzero(classes == index)
        for first in range(0, members.size, traits.BLOCK):
            rows = members[first:first + traits.BLOCK]
            block = cohort.dosages(rows, cohort.test) - means[rows]
            parts[..., 1 + index] += (block.T @ fitted.effects[rows].reshape(rows.size, -1)).reshape(parts.shape[:3])
    parts[..., 0] = parts[..., 1:].sum(axis=-1)
    mean = parts[:, :, 0].astype(np.float64)
    half = norm.ppf(0.5 + 0.5 * INTERVAL) * parts[:, :, 1:].std(axis=2, ddof=1)
    return [
        {
            "folder": folder, "rows": np.arange(count), "genotype_variance": genotype_variance, "prior_variance": fitted.variance[index] * genotype_variance,
            "posterior_squares": posterior_squares(fitted.effects[:, index, 0], fitted.effects[:, index, 1:]) * genotype_variance,
            "scores": (mean[:, index], mean[:, index] - half[:, index], mean[:, index] + half[:, index]),
            "meta": {
                "arm": arm, "fit_seconds": seconds, "fitted_together": len(folders), "noise_variance": float(fitted.noise_variance[index]),
                "converged": True, "refusals": [], **fitted.meta,
            },
        }
        for index, folder in enumerate(folders)
    ]


def class_genetic_values(cohort: Cohort, truth: dict) -> np.ndarray:
    """The test people's true genetic value [people, 1 + classes]: the total, then each class's part."""
    true_codes = np.load(cohort.root / "observed_truth.npy", mmap_mode="r")
    causal, parts = truth["causal"], np.zeros((cohort.test.size, 1 + cohort.table["class_labels"].size))
    classes = cohort.table["class_index"][causal]
    for first in range(0, causal.size, traits.BLOCK):
        rows = slice(first, first + traits.BLOCK)
        centred = np.asarray(true_codes[causal[rows]])[:, cohort.test] / CODES_PER_DOSAGE - truth["genotype_means"][rows, None]
        for index in np.unique(classes[rows]):
            members = classes[rows] == index
            parts[:, 1 + index] += truth["per_allele"][rows][members] @ centred[members]
    parts[:, 0] = parts[:, 1:].sum(axis=1)
    return parts


def law_variance(law: ProductMixtureDraws) -> np.ndarray:
    """The learned prior's variance of each record's effect on its standardized genotype, from the law a fit saves: beta_j ~ sum_k
    pi_ck N(0, u_j e^t_k) has u_j sum_k pi_ck e^t_k. Weight on variances the data hardly limit counts in full, so its sum can be far
    above the genetic variance in a fit that predicts well. Averaged over the priors of the law's components."""
    return law.over_priors(lambda scales, density: np.exp(scales) * (np.exp(density) @ np.exp(law.log_variance_grid))[law.class_index])


def accuracy(outcome: np.ndarray, score: np.ndarray, covariates: np.ndarray) -> tuple[float, float]:
    """The squared correlation of the outcome and the score, both beyond the covariates, and the outcome's slope on it."""
    beyond = [values - covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0] for values in (outcome, score)]
    if not np.any(score) or not np.any(outcome):
        return 0.0, float("nan")
    product = beyond[0] @ beyond[1]
    return float(product**2 / ((beyond[0] @ beyond[0]) * (beyond[1] @ beyond[1]))), float(product / (beyond[1] @ beyond[1]))


def assess(cohort: Cohort, result: dict) -> dict:
    """One fit against the truth in the test people: accuracy, calibration and interval coverage in all, by ancestry and
    by class, and the prior it learned. The outcome is the true genetic value; ``trait_r2`` is against the trait."""
    folder, rows, genotype_variance, learned = (result[name] for name in ("folder", "rows", "genotype_variance", "prior_variance"))
    record = {
        **result["meta"], "scenario": folder.name, "train_count": int(cohort.training.size), "records": int(rows.size),
        "cores": len(os.sched_getaffinity(0)), "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
    }
    if result["scores"] is None:
        return {**record, "r2": 0.0, "failed": True}
    truth, covariates = truth_of(folder), cohort.covariates[cohort.test]
    values, (means, lower, upper) = class_genetic_values(cohort, truth), result["scores"]
    outcome = truth["phenotype"][cohort.test]

    def judged(part: int, people: np.ndarray | slice = slice(None)) -> dict[str, float]:
        value, score = values[people, part], means[people, part]
        r2, slope = accuracy(value, score, covariates[people])
        return {"r2": r2, "slope": slope, "coverage": float(np.mean((value >= lower[people, part]) & (value <= upper[people, part])))}

    record |= {
        **judged(0), "trait_r2": accuracy(outcome, means[:, 0], covariates)[0], "score_sd": float(means[:, 0].std()),
        "error_sd": float((values[:, 0] - means[:, 0]).std()), "interval_width": float(np.mean(upper[:, 0] - lower[:, 0])),
    }
    if np.unique(outcome).size == 2:
        cases = outcome == 1.0
        record["auc"] = float(mannwhitneyu(means[cases, 0], means[~cases, 0]).statistic / (cases.sum() * (~cases).sum()))
    samples = np.load(cohort.root / "samples.npz")
    people = samples["group"][cohort.test]
    record["ancestry"] = {str(name): judged(0, people == index) for index, name in enumerate(samples["group_names"])}
    row_class, effects = cohort.table["class_index"][rows], np.zeros(cohort.quality.size)
    effects[truth["causal"]] = truth["per_allele"]
    variances = {
        "true": genotype_variance * np.exp(truth["log_scale"])[rows] * (truth["weights"] @ np.exp(truth["nodes"]))[truth["class_index"][rows]],
        "learned": learned, "realized": genotype_variance * np.square(effects[rows]), "posterior": result["posterior_squares"],
    }
    record["variance"] = {name: float(values.sum()) for name, values in variances.items()}
    record["class"] = {}
    for index in np.unique(row_class):
        members = (row_class == index) & (genotype_variance > 0.0)
        # The learned curve against the true one: the log prior variance of the class's records.
        log_true, log_learned = np.log(variances["true"][members]), np.log(learned[members])
        record["class"][str(cohort.table["class_labels"][index])] = {
            "records": int(members.sum()), **judged(1 + index), "variance": {name: float(values[members].sum()) for name, values in variances.items()},
            "curve_correlation": float(np.corrcoef(log_true, log_learned)[0, 1]) if min(log_true.std(), log_learned.std()) > 1e-9 else None,
            "curve_error": float(np.std(log_true - log_learned)),
        }
    if "part" in cohort.table:
        # The last class holds the variants that break or double a gene and the genes' own records.
        record["genes"] = genes.carriers(cohort, values[:, -1], means[:, -1])
    return record


def provenance() -> dict[str, str]:
    """What a fit's result depends on beside its arguments: this checkout's commit, the Python version and the processor."""
    commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    information = Path("/proc/cpuinfo")
    models = [line.split(":", 1)[1].strip() for line in information.read_text().splitlines() if line.startswith("model name")] if information.exists() else []
    return {"commit": commit or "not a checkout", "python": platform.python_version(), "processor": (models or [platform.processor()])[0]}


def share_of_gain(full: np.ndarray, base: np.ndarray, oracle: np.ndarray) -> tuple[float, float]:
    """The full prior's gain over ``base`` as a share of the oracle's, over paired seeds, with its jackknife error."""
    def share(kept: np.ndarray) -> float:
        return float((full - base)[kept].mean() / (oracle - base)[kept].mean())

    count = full.size
    left_out = np.array([share(np.arange(count) != seed) for seed in range(count)]) if count > 1 else np.full(1, np.nan)
    return share(np.ones(count, dtype=bool)), float(np.sqrt((count - 1) / count * np.sum(np.square(left_out - left_out.mean())))) if count > 1 else float("nan")


def table(out: Path) -> None:
    """Per scenario, heritability, number of people and arm: the mean over seeds with its Monte Carlo error, and the
    paired difference from ``full``, and how many fits failed (they count as r2 = 0), did not converge, or never tried some
    penalty weight ("-": nothing to try, or not recorded). Then the full prior's share of the oracle's gain over
    ``one_density``, which learns a density but knows no class, frequency or annotation. There is no share where the
    oracle's gain is within two standard errors of zero."""
    cells: dict[tuple, dict[str, dict[int, dict]]] = {}
    for path in sorted(out.glob("*/*/result.json")):
        record = json.loads(path.read_text())
        scenario, seed = record["scenario"].rsplit("_s", 1)
        cells.setdefault((f"{scenario}_{record['measurement']}_{record['train_group']}", record["train_count"]), {}).setdefault(record["arm"], {})[int(seed)] = record

    def summary(sample: np.ndarray) -> str:
        return f"{sample.mean():.4f}\t{sample.std(ddof=1) / np.sqrt(sample.size) if sample.size > 1 else float('nan'):.4f}"

    print("scenario\tpeople\tarm\tseeds\tr2\tse\tfull_minus_arm\tse\tslope\tcoverage\tfailed\tunconverged\tuntried")
    for (scenario, people), arms in sorted(cells.items()):
        for arm, records in arms.items():
            paired = np.array([arms["full"][seed]["r2"] - records[seed]["r2"] for seed in records if seed in arms.get("full", {})])
            fitted = [record for record in records.values() if not record.get("failed")]
            mean = "\t".join(f"{np.mean([record[name] for record in fitted]) if fitted else float('nan'):.3f}" for name in ("slope", "coverage"))
            untried = [record.get("untried") for record in fitted]
            counts = f"{len(records) - len(fitted)}\t{sum(not record['converged'] for record in fitted)}\t{'-' if None in untried else sum(map(bool, untried))}"
            print(f"{scenario}\t{people}\t{arm}\t{len(records)}\t{summary(np.array([record['r2'] for record in records.values()]))}\t"
                  f"{summary(paired) if paired.size else 'nan\tnan'}\t{mean}\t{counts}")
    print("\nscenario\tpeople\tseeds\toracle_gain\tse\tshare\tse")
    for (scenario, people), arms in sorted(cells.items()):
        seeds = sorted(set.intersection(*(set(arms.get(arm, {})) for arm in ("full", "one_density", "oracle"))))
        if seeds:
            full, base, oracle = (np.array([arms[arm][seed]["r2"] for seed in seeds]) for arm in ("full", "one_density", "oracle"))
            gain = oracle - base
            measurable = len(seeds) > 1 and gain.mean() > 2.0 * gain.std(ddof=1) / np.sqrt(gain.size)
            share = "{:.2f}\t{:.2f}".format(*share_of_gain(full, base, oracle)) if measurable else "no measurable gain\t"
            print(f"{scenario}\t{people}\t{len(seeds)}\t{summary(gain)}\t{share}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("--cohort", type=Path, required=True)
    fit.add_argument("--arm", choices=ARMS, required=True)
    fit.add_argument("--measurement", default="truth", help=f"truth, measured, without_svs, {', '.join(HIDDEN_PART)}, or a change of altered such as misread_0.8")
    fit.add_argument("--train", type=int, required=True)
    fit.add_argument("--train-group", default=ALL, help="one ancestry group of the cohort (samples.npz, group_names) to train on")
    fit.add_argument("--scenarios", nargs="+", choices=(*traits.SCENARIOS, *genes.SCENARIOS), required=True)
    fit.add_argument("--heritabilities", nargs="+", type=float, default=list(traits.HERITABILITIES))
    fit.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    fit.add_argument("--out", type=Path, required=True)
    commands.add_parser("table").add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "table":
        table(args.out)
        return
    if args.arm == "exact_oracle" and any(cases_of(name) for name in args.scenarios):
        parser.error("exact_oracle is a linear model's posterior: it takes no yes/no scenario")
    if args.arm == "exact_oracle" and args.measurement in HIDDEN_PART:
        parser.error("exact_oracle takes the trait's own noise, to which a hidden part would add")
    if args.arm == "svs_given" and not set(args.scenarios) <= set(traits.SV_SCENARIOS) - {"sv_0"}:
        parser.error(f"svs_given takes only {', '.join(name for name in traits.SV_SCENARIOS if name != 'sv_0')}: the truth of the others has no class of SVs with effects")
    cohort = Cohort.open(args.cohort, args.measurement, args.train, args.train_group)
    # A given prior is one scenario's at one heritability. The engine fits every binary trait alone.
    binary = [name for name in args.scenarios if cases_of(name)]
    linear = [name for name in args.scenarios if name not in binary]
    together = [([name], [value]) for name in linear for value in args.heritabilities] if args.arm in ("oracle", "svs_given", "one_density_true_start") else [(linear, args.heritabilities)] if linear else []
    each = [scenario_folders(args.cohort, *pair, args.seeds) for pair in together]
    if args.arm in ("exact_oracle", "full_near_start"):  # one trait's prior, one trait's start
        each = [[folder] for folders in each for folder in folders]
    each += [[folder] for folder in scenario_folders(args.cohort, binary, args.heritabilities, args.seeds)]
    for folders in each:
        for result in fit_exact(cohort, folders, args.arm) if args.arm.startswith("exact") else fit_arm(cohort, folders, args.arm):
            record = {**assess(cohort, result), "measurement": args.measurement, "train_group": args.train_group, **provenance()}
            out = args.out / f"{args.arm}_{args.measurement}_{args.train_group}_n{args.train}" / result["folder"].name
            out.mkdir(parents=True, exist_ok=True)
            if result["scores"] is not None:
                np.save(out / "scores.npy", result["scores"][0][:, 0])
                if "prior" in result:
                    np.savez(out / "prior.npz", **result["prior"])
            (out / "result.json").write_text(json.dumps(record, indent=1))
            print(json.dumps({name: record[name] for name in ("arm", "scenario", "train_count", "r2", "slope", "coverage", "converged", "stages", "untried", "unresolved", "weights", "score_sd", "fit_seconds", "learning_seconds", "peak_rss_gb") if name in record}), flush=True)


if __name__ == "__main__":
    main()
