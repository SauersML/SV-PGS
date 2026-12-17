"""What will the fits find on the study's own SVs? Calculated trait by trait from genotypes and true effects, without a fit.

Every causal record is learned with the exact posterior under the prior its effect was drawn from, as if all other causal
records were known. The versions differ in what the score may choose from:

- ``best sum``: the record and the best sum of all others, taken as one known record. This is what
  the first prediction, at the tag ``experiment/theory``, assumed. A real score has to learn from the trait which records carry the effect.
- ``closest record``: the record and the one closest to it.
- ``all neighbours``: every record within 500 kb with a correlation above .1, one of which has the effect.

The last version is for many weak effects, where dozens of causal records lie within reach of each other and none of them is
known. ``background`` takes all records but the SVs as normal effects with the prior's variances, and the SVs one by one with
their own prior on top. Its posterior mean is exact under that prior. It learns from an outcome with noise, as a fit does: the study's own with ``--seeds``.

``other weights counted``: a score also puts small weights on records without an effect. A posterior mean is calibrated
where it was learned: its covariance with the genetic value equals its own variance on average. What the weights around
the causal records lack of that variance lies on the others. The first prediction left it out.

Printed per scored group: r2 without the SVs, the gain with one prior for each class and with one density for all
records, per share of the genetic variance in SVs, and beside them what the fits gave (``sv_gain``'s seeds.tsv).

    python -m benchmarks.sv_study_by_trait --cohort <cohort/chr22> --seeds 0 1 2 --out <folder> [--tagging <tagging.npz>] [--measured seeds.tsv]
    python -m benchmarks.sv_study_by_trait --cohort <cohort/chr22> --draw 24 --out <folder> --trained all

With ``--cases`` the trait is the liability of a yes/no trait. Such an outcome tells as much as fewer people with a measured
liability (``traits.information``); ``background`` learns from the cases themselves.

The traits are drawn again by the study's recipe: those of ``--seeds`` with the study's noise, or with ``--draw`` so many
others, seeds 1000 and up. The best sum needs ``--tagging``. ``predicted.tsv`` in ``--out`` has everything trait by trait, for ``theory_score``.
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.stats import norm

from benchmarks.prior_study import altered
from benchmarks.prior_study.arms import Cohort
from benchmarks.prior_study.sv_gain import held_out_groups, pooled_ratio
from benchmarks.prior_study.tagging import beyond
from benchmarks.prior_study.traits import STUDY_SEED, SV_SCENARIOS, draw_effects, information, stream
from sv_pgs.dosage_store import CODES_PER_DOSAGE

CAUSAL = 0.01
DRAWS, NOISES = 2_000, 40
NEIGHBOUR, WINDOW = 0.1, 500_000
OWN_SEEDS = 1_000
SWEEPS, WARM_UP = 3_000, 500
BLOCK = 2_048
ARMS = ("without", "classes", "one density")
VERSIONS = {("sum", False): "best sum", ("sum", True): "best sum, other weights counted", ("single", False): "closest record",
            ("single", True): "closest record, other weights counted", ("all", True): "all neighbours, other weights counted", ("background", True): "background"}
Slabs = tuple[tuple[float, float], ...]
"""One record's prior: its effect is normal with variance v with probability p for each (p, v), and otherwise zero."""
Placed = dict[str, np.ndarray]
WORK: tuple
"""The study and the traits, for the processes that share them."""


def posterior(estimate: np.ndarray, gram: np.ndarray, priors: Sequence[Slabs]) -> np.ndarray:
    """[draws, records]: the exact posterior means of the effects. The data are ``estimate``, x'y over the noise's
    standard deviation, with x'x = ``gram``."""
    logs, means = [], []
    for case in product(*(((1.0 - sum(chance for chance, _variance in slabs), 0.0), *slabs) for slabs in priors)):
        chances, variances = np.array(case).T
        on = np.flatnonzero(variances)
        weight, mean = np.full(len(estimate), np.log(chances).sum()), np.zeros_like(estimate)
        if on.size:
            covariance = np.linalg.inv(gram[np.ix_(on, on)] + np.diag(1.0 / variances[on]))
            mean[:, on] = estimate[:, on] @ covariance
            weight += 0.5 * (np.linalg.slogdet(covariance)[1] - np.log(variances[on]).sum() + np.einsum("ij,ij->i", estimate[:, on], mean[:, on]))
        logs.append(weight)
        means.append(mean)
    weights = np.exp(np.array(logs) - np.max(logs, axis=0))
    return np.einsum("cd,cdr->dr", weights / weights.sum(axis=0), np.array(means))


def learned(effect: float, link: float, priors: list[Slabs], typed: bool, where: dict[str, tuple[float, float, float]]) -> Placed:
    """Per place the score's covariance with a causal record's part of the trait and the variance of its weights on the
    record and its tag. Units: standard deviations in the training people, with the noise of an estimate as 1. ``link`` is
    the correlation with the tag there. ``where`` gives each place's variance of the record, its covariance with the tag
    and the tag's variance, in the same units."""
    gram = np.array([[1.0, link], [link, 1.0]])
    half = np.random.default_rng(0).standard_normal((DRAWS // 2, 2)) @ np.linalg.cholesky(gram + 1e-9 * np.eye(2)).T
    data = effect * gram[0] + np.concatenate([half, -half])
    own, tag = posterior(data, gram, priors).T if typed else (np.zeros(DRAWS), posterior(data[:, 1:], gram[1:, 1:], priors[1:])[:, 0])
    return {place: np.array([effect * (variance * own + shared * tag).mean(), (variance * own**2 + loose * tag**2 + 2.0 * shared * own * tag).mean()])
            for place, (variance, shared, loose) in where.items()}


def one_of_many(estimates: np.ndarray, chances: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """[records, draws]: the posterior mean effects if at most one record has one. ``estimates`` [records, draws] have
    noise 1; record j's effect is normal with variance ``variances[j, k]`` with probability ``chances[j, k]``."""
    kept, odds = variances / (1.0 + variances), chances / (1.0 - chances.sum(axis=1, keepdims=True))
    logs = np.log(np.maximum(odds, 1e-300))[:, :, None] - 0.5 * np.log1p(variances)[:, :, None] + 0.5 * kept[:, :, None] * np.square(estimates)[:, None]
    top = np.maximum(logs.max(axis=(0, 1)), 0.0)
    weights = np.exp(logs - top)
    return np.einsum("jkd,jk->jd", weights, kept) * estimates / (np.exp(-top) + weights.sum(axis=(0, 1)))


def few_large(gram: np.ndarray, data: np.ndarray, chances: np.ndarray, variances: np.ndarray, sweeps: int = SWEEPS) -> np.ndarray:
    """[records, traits]: the posterior mean effects by Gibbs sampling, if the log-likelihood is u'data - u'gram u / 2 and
    record j's effect is normal with variance ``variances[j, k]`` with probability ``chances[j, k]``, or zero. A third axis gives each trait its own prior."""
    rng = np.random.default_rng(2)
    warm_up = sweeps * WARM_UP // SWEEPS
    if chances.ndim == 2:
        chances, variances = chances[:, :, None], variances[:, :, None]
    effects, total = np.zeros_like(data), np.zeros_like(data)
    odds = np.log(np.maximum(chances / (1.0 - chances.sum(axis=1, keepdims=True)), 1e-300))
    spread = 1.0 / (np.diag(gram)[:, None, None] + 1.0 / variances)
    logs = odds + 0.5 * np.log(spread / variances)
    for sweep in range(sweeps + warm_up):
        for record in range(len(gram)):
            left = data[record] - gram[record] @ effects + gram[record, record] * effects[record]
            weights = logs[record] + 0.5 * spread[record] * np.square(left)
            top = np.maximum(weights.max(axis=0), 0.0)
            weights = np.exp(weights - top)
            weights /= np.exp(-top) + weights.sum(axis=0)
            means = spread[record] * left
            if sweep >= warm_up:
                total[record] += (weights * means).sum(axis=0)
            part = (rng.random(left.size) > np.cumsum(weights, axis=0)).sum(axis=0)
            chosen = np.minimum(part, len(weights) - 1)
            loose = np.sqrt(np.broadcast_to(spread[record], means.shape)[chosen, np.arange(left.size)])
            effects[record] = np.where(part < len(weights), means[chosen, np.arange(left.size)] + loose * rng.standard_normal(left.size), 0.0)
    return total / sweeps


class Study:
    """The genotypes beyond ancestry in the training people and in each group of held-out people."""

    def __init__(self, cohort: Cohort, scenario: str, heritability: float, trained: str, tagging: dict[str, np.ndarray] | None = None, cases: float | None = None):
        self.cases, self.information = cases, information(cases) if cases else 1.0
        self.is_sv, self.home, self.heritability = cohort.table["is_sv"], trained.partition("+")[0], heritability
        self.ratio, self.often = SV_SCENARIOS[scenario]
        self.places = {name: held for name, held in held_out_groups(cohort).items() if name != "all" or self.home == "all"}
        position = cohort.variants["pos"]
        self.windows = np.column_stack([np.searchsorted(position, position - WINDOW), np.searchsorted(position, position + WINDOW, side="right")])
        people = {"": cohort.training, **{name: cohort.test[held] for name, held in self.places.items()}}
        values = {name: np.empty((len(cohort.codes), chosen.size), dtype=np.float32) for name, chosen in people.items()}
        for first in range(0, len(cohort.codes), BLOCK):
            codes = np.asarray(cohort.codes[first:first + BLOCK])
            for name, chosen in people.items():
                values[name][first:first + BLOCK] = beyond(codes[:, chosen].astype(np.float32) / CODES_PER_DOSAGE, cohort.covariates[chosen])
        self.taught = values.pop("")
        self.held = values
        self.variance = square_mean(self.taught)
        self.variance[self.variance < 1e-8] = 0.0
        self.elsewhere = {name: square_mean(there) for name, there in self.held.items()}
        self.predicted, self.place_of = {}, {}
        if tagging is not None:
            sums = tagging["predicted" if self.home == "all" else "predicted_european"].astype(np.float32)
            self.predicted = {name: beyond(sums[:, held], cohort.covariates[cohort.test[held]]) for name, held in self.places.items()}
            self.place_of = {int(row): index for index, row in enumerate(tagging["row"])}
        self.kinds = ("sum", "single", "all") if self.predicted else ("single", "all")
        self.precision = cohort.training.size * self.information / (1.0 - 0.6 * heritability * self.information)
        half = np.random.default_rng(1).standard_normal((cohort.training.size, NOISES // 2)).astype(np.float32)
        self.noise = np.concatenate([half, -half], axis=1) / np.sqrt(np.float32(cohort.training.size))

    def set_prior(self, truth: dict[str, np.ndarray]) -> None:
        """Every arm's prior of every record, from the one the effects were drawn from: chances and variances [records, 2]."""
        self.per_allele = np.exp(truth["nodes"][-1] + truth["log_scale"])
        drawn = self.per_allele * self.variance * self.precision
        self.plain = np.maximum(np.where(self.is_sv, drawn / self.ratio, drawn), 1e-12)
        svs, others = int(self.is_sv.sum()), int((~self.is_sv).sum())
        self.hidden = svs * self.often / others
        both = np.column_stack([self.plain, self.ratio * self.plain])
        own = np.column_stack([np.where(self.is_sv, 0.0, CAUSAL), np.where(self.is_sv, self.often, 0.0)])
        self.priors = {"without": (np.tile([CAUSAL, self.hidden], (self.is_sv.size, 1)), both), "classes": (own, both),
                       "one density": (np.tile([others * CAUSAL / self.is_sv.size, svs * self.often / self.is_sv.size], (self.is_sv.size, 1)), both)}

    def slabs(self, arm: str, row: int) -> Slabs:
        chances, variances = self.priors[arm]
        return tuple((float(chance), float(variance)) for chance, variance in zip(chances[row], variances[row]) if chance > 0.0)

    def links(self, row: int) -> np.ndarray:
        """The record's correlation in the training people with every record of its window, and 0 with the others."""
        links, window = np.zeros(self.variance.size), slice(*self.windows[row])
        links[window] = (self.taught[window] @ self.taught[row]).astype(np.float64) / self.taught.shape[1] / np.maximum(np.sqrt(self.variance[window] * self.variance[row]), 1e-12)
        return links

    def tag(self, row: int, kind: str, links: np.ndarray) -> tuple[float, int, dict[str, tuple[float, float, float]]]:
        """The correlation of a record with its tag at home, the tag's record (-1: the sum) and both of them elsewhere."""
        own = np.sqrt(self.variance[row])
        if kind == "sum" and row in self.place_of:
            sums = {name: values[self.place_of[row]].astype(np.float64) for name, values in self.predicted.items()}
            size = sums[self.home].std()
            if size > 1e-6 and self.elsewhere[self.home][row] > 0:
                link = float((sums[self.home] * self.held[self.home][row]).mean() / size / np.sqrt(self.elsewhere[self.home][row]))
                return min(max(link, 0.0), 0.9999), -1, {name: (self.elsewhere[name][row] / own**2, float((values * self.held[name][row]).mean()) / own / size, float(np.square(values).mean()) / size**2) for name, values in sums.items()}
        others = np.where(self.is_sv | (self.variance == 0.0), 0.0, links)
        others[row] = 0.0
        best = int(np.argmax(np.abs(others)))
        size = np.sqrt(self.variance[best])
        return float(np.clip(others[best], -0.9999, 0.9999)), best, {
            name: (self.elsewhere[name][row] / own**2, float((values[best].astype(np.float64) * values[row]).mean()) / own / size, self.elsewhere[name][best] / size**2) for name, values in self.held.items()}

    def among_all(self, effect: float, row: int, links: np.ndarray) -> dict[str, Placed]:
        """``learned`` for every arm if the score looks for the one causal record among all neighbours."""
        near = np.flatnonzero((np.abs(links) > NEIGHBOUR) & (self.variance > 0.0))
        size = np.sqrt(self.variance[near]).astype(np.float32)[:, None]
        estimates = effect * links[near][:, None] + (self.taught[near] @ self.noise / size).astype(np.float64)
        out = {}
        for arm, (chances, variances) in self.priors.items():
            seen = np.flatnonzero((arm != "without") | ~self.is_sv[near])
            if not seen.size:
                out[arm] = {name: np.zeros(2) for name in self.held}
                continue
            weights = one_of_many(estimates[seen], chances[near[seen]], variances[near[seen]])
            largest = np.abs(weights).max(axis=1)
            heavy = largest > 1e-3 * largest.max()
            rows, scaled = near[seen][heavy], (weights[heavy] / size[seen][heavy]).astype(np.float32)
            out[arm] = {}
            for name, values in self.held.items():
                score = values[rows].T @ scaled
                part = values[row] * np.float32(effect / np.sqrt(self.variance[row]))
                out[arm][name] = np.array([float((part @ score).mean()) / part.size, float(np.square(score, dtype=np.float64).mean())])
        return out

    def trait(self, truth: dict[str, np.ndarray]) -> tuple[dict, Placed]:
        """(arm, kind, place) -> covariance and variance, summed over the causal records; place -> genetic variance and SVs'."""
        sums = {(arm, kind, name): np.zeros(2) for arm in ARMS for kind in self.kinds for name in self.places}
        genetic = {name: np.zeros(2) for name in self.places}
        for row, per_allele in zip(truth["causal"], truth["per_allele"].astype(np.float64)):
            for name in self.places:
                genetic[name] += per_allele**2 * self.elsewhere[name][row] * self.precision * np.array([1.0, self.is_sv[row]])
            if self.variance[row] == 0.0:
                continue
            effect, links = per_allele * np.sqrt(self.variance[row] * self.precision), self.links(row)
            found = {"all": self.among_all(effect, row, links)}
            for kind in self.kinds[:-1]:
                link, best, where = self.tag(row, kind, links)
                summed = ((CAUSAL, self.plain[row]), (self.hidden, max(self.ratio * self.plain[row] * link**2, 1e-12)))
                found[kind] = {arm: learned(effect, link, [self.slabs(arm, row), (summed if arm == "without" else summed[:1]) if best < 0 else self.slabs(arm, best)], arm != "without" or not self.is_sv[row], where) for arm in ARMS}
            for arm, kind, name in sums:
                sums[arm, kind, name] += found[kind][arm][name]
        return sums, genetic

    def background(self, truths: list[dict[str, np.ndarray]]) -> dict[tuple[str, str], np.ndarray]:
        """(arm, place) -> [traits] r2 of the last version."""
        effects = np.zeros((self.variance.size, len(truths)), dtype=np.float32)
        for column, truth in enumerate(truths):
            effects[truth["causal"], column] = truth["per_allele"]
        causal = np.flatnonzero(effects.any(axis=1))
        genetic = {name: values[causal].T @ effects[causal] for name, values in self.held.items()}
        noise = np.column_stack([truth["noise"] for truth in truths]) if "noise" in truths[0] else np.random.default_rng(3).standard_normal((self.taught.shape[1], len(truths)))
        outcome = (self.taught[causal].T @ effects[causal]).astype(np.float64) + np.sqrt(1.0 - self.heritability) * noise
        if self.cases:  # who is a case, in the liability's unit
            outcome = ((outcome > np.quantile(outcome, 1.0 - self.cases, axis=0)) - self.cases) / norm.pdf(norm.ppf(self.cases))
        others, svs = np.flatnonzero(~self.is_sv & (self.variance > 0.0)), np.flatnonzero(self.is_sv & (self.variance > 0.0))
        prior = CAUSAL * self.per_allele
        kinship = np.zeros((outcome.shape[0],) * 2, dtype=np.float32)
        for first in range(0, others.size, BLOCK):
            rows = others[first:first + BLOCK]
            scaled = self.taught[rows] * np.sqrt(prior[rows]).astype(np.float32)[:, None]
            kinship += scaled.T @ scaled
        out, own = {}, self.taught[svs].astype(np.float64)
        for arm, (chances, _variances) in self.priors.items():
            fold = float(chances[others[0]] @ [1.0, self.ratio]) / CAUSAL
            hidden = float((self.often * self.per_allele * self.variance)[svs].sum()) if arm == "without" else 0.0
            total = fold * kinship.astype(np.float64)
            total[np.diag_indices_from(total)] += 1.0 / self.information - self.heritability + hidden
            factor = linalg.cho_factor(total, lower=True, overwrite_a=True, check_finite=False)
            weights, left = np.zeros(effects.shape, dtype=np.float32), outcome
            if arm != "without":
                solved = linalg.cho_solve(factor, own.T, check_finite=False)
                per_allele = self.per_allele[svs] / self.ratio
                found = few_large(own @ solved, solved.T @ outcome, chances[svs], np.column_stack([per_allele, self.ratio * per_allele]))
                weights[svs], left = found, outcome - own.T @ found
            behind = linalg.cho_solve(factor, left, check_finite=False).astype(np.float32)
            weights[others] = (fold * prior[others])[:, None] * (self.taught[others] @ behind)
            for name, values in self.held.items():
                score, truth = (part.astype(np.float64) for part in (values.T @ weights, genetic[name]))
                out[arm, name] = np.square((score * truth).sum(axis=0)) / np.maximum(np.square(score).sum(axis=0) * np.square(truth).sum(axis=0), 1e-300)
        return out

    def spill(self, arm: str) -> dict[str, float]:
        """How much more or less the weights on records without an effect vary in each place than in the training people."""
        grid = np.linspace(0.0, 7.0, 71)
        density = np.exp(-0.5 * grid**2)
        chances, variances = self.priors[arm]
        rows = np.flatnonzero((self.variance > 0.0) & ((arm != "without") | ~self.is_sv))
        weights = np.array([density @ np.square(one_of_many(grid[None], chances[[row]], variances[[row]])[0]) for row in rows])
        return {name: float((weights * self.elsewhere[name][rows] / self.variance[rows]).sum() / weights.sum()) for name in self.places}


def square_mean(values: np.ndarray) -> np.ndarray:
    return np.array([float(row @ row) for row in values], dtype=np.float64) / values.shape[1]


def one_trait(index: int) -> tuple[dict, Placed]:
    study, truths = WORK
    return study.trait(truths[index])


def accuracies(study: Study, truths: list[dict[str, np.ndarray]], workers: int = 1) -> tuple[dict, Placed]:
    """(version, arm, place) -> [traits] r2, and place -> [traits] the SVs' share of the genetic variance."""
    global WORK
    study.set_prior(truths[0])
    WORK = study, truths
    if workers > 1:
        with multiprocessing.get_context("fork").Pool(workers) as pool:  # the genotypes are shared, not copied
            found = pool.map(one_trait, range(len(truths)), chunksize=1)
    else:
        found = [one_trait(index) for index in range(len(truths))]
    spill = {arm: study.spill(arm) for arm in ARMS}
    out = {}
    for kind, rest in VERSIONS:
        for arm in ARMS if kind in study.kinds else ():
            home = np.array([sums[arm, kind, study.home] for sums, _genetic in found])
            missing = max(float((home[:, 0] - home[:, 1]).mean()), 0.0) if rest else 0.0
            for name in study.places:
                shared, spread = np.array([sums[arm, kind, name] for sums, _genetic in found]).T
                total = np.array([genetic[name][0] for _sums, genetic in found])
                out[(kind, rest), arm, name] = np.square(shared) / np.maximum((spread + missing * spill[arm][name]) * total, 1e-12)
    out |= {(("background", True), arm, name): r2 for (arm, name), r2 in study.background(truths).items()}
    return out, {name: np.array([genetic[name][1] / genetic[name][0] for _sums, genetic in found]) for name in study.places}


def by_trait(found: dict, shares: Placed, seeds: list[int]) -> list[dict]:
    """A row per version, trait, scored group and quantity."""
    rows = []
    for version, name in VERSIONS.items():
        for place, share in shares.items() if (version, "without", next(iter(shares))) in found else ():
            without = found[version, "without", place]
            columns = {("", "sv_share"): share, ("", "r2_without_svs"): without, ("full", "gain"): found[version, "classes", place] - without, ("one_density", "gain"): found[version, "one density", place] - without}
            rows += [{"prediction": name, "seed": seed, "scored": place, "method": method, "quantity": quantity, "value": f"{value:.5g}"} for (method, quantity), values in columns.items() for seed, value in zip(seeds, values)]
    return rows


def report(study: Study, found: dict, shares: Placed, seeds: list[int], measured: list[dict] | None) -> str:
    def ratio(difference: np.ndarray, share: np.ndarray) -> str:
        value, error = pooled_ratio(difference, share, np.arange(len(seeds)))
        return f"{value:.2f} ({error:.2f})"

    lines = ["Per share of the genetic variance in SVs, mean over the traits (jackknife error).", "",
             "| version | scored in | r2 without SVs | gain, a prior for each class | gain, one density | by trait |", "|---|---|---|---|---|---|"]
    for version, label in VERSIONS.items():
        for name in study.places if version[0] in (*study.kinds, "background") else ():
            without, classes, single = (found[version, arm, name] for arm in ARMS)
            lines.append(f"| {label} | {name} | {without.mean():.3f} | {ratio(classes - without, shares[name])} | {ratio(single - without, shares[name])} | " + " ".join(f"{value:.2f}" for value in classes - without) + " |")
    if measured:
        for name in study.places:
            rows = [next(row for row in measured if row["scored"] == name and int(row["seed"]) == seed) for seed in seeds]
            share, gain, single, without = (np.array([float(row[column]) for row in rows]) for column in ("sv_share", "C-A", "B-D", "r2_A"))
            lines.append(f"| the fits | {name} | {without.mean():.3f} | {ratio(gain, share)} | {ratio(single, share)} | " + " ".join(f"{value:.2f}" for value in gain) + " |")
    lines += ["", "Share of the SVs' expected variance in SVs that no training person carries; the SVs' share of these traits' genetic variance:"]
    weight = study.per_allele * study.is_sv
    for name in study.places:
        there = weight * study.elsewhere[name]
        lines.append(f"{name}: {there[study.variance == 0.0].sum() / there.sum():.2f}; {shares[name].mean():.3f}")
    return "\n".join(lines)


def draw(cohort: Cohort, scenario: str, heritability: float, seeds: list[int]) -> list[dict[str, np.ndarray]]:
    """Traits by the study's recipe, whose level depends on the genotypes' variances in everyone who isn't held out."""
    everyone = np.setdiff1d(np.arange(cohort.codes.shape[1]), cohort.test)
    variance = np.concatenate([(np.asarray(cohort.codes[first:first + BLOCK])[:, everyone].astype(np.float32) / CODES_PER_DOSAGE).var(axis=1) for first in range(0, len(cohort.codes), BLOCK)])
    truths = [draw_effects(scenario, seed, cohort.table, variance, heritability) for seed in seeds]
    return [{**truth, "causal": np.flatnonzero(truth["effects"]), "per_allele": truth["effects"][np.flatnonzero(truth["effects"])]} for truth in truths]


def study_noise(cohort: Cohort, scenario: str, seed: int) -> np.ndarray:
    """What the study added to this trait's genetic value in the training people, beyond their covariates, at variance 1."""
    drawn = np.random.default_rng([STUDY_SEED, stream(scenario), seed, 1]).standard_normal(cohort.codes.shape[1])
    return beyond(drawn[None, cohort.training], cohort.covariates[cohort.training])[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--tagging", type=Path)
    parser.add_argument("--measured", type=Path, help="seeds.tsv of sv_gain")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenario", choices=[name for name in SV_SCENARIOS if name != "sv_0"], default="sv_10_often")
    parser.add_argument("--heritability", type=float, default=0.05)
    parser.add_argument("--cases", type=float, help="the share of cases, for a yes/no trait")
    parser.add_argument("--trained", default="EUR", help="as the study's --train-group")
    parser.add_argument("--measurement", default="truth", help="as the study's; only a change that leaves the SVs as they are")
    parser.add_argument("--people", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=1, help="traits at the same time")
    traits = parser.add_mutually_exclusive_group(required=True)
    traits.add_argument("--seeds", type=int, nargs="+", help="of the study's traits")
    traits.add_argument("--draw", type=int, help="so many traits of its own")
    args = parser.parse_args()
    if args.measurement != "truth" and altered.parsed(args.measurement)[0] != "tagged":
        parser.error("the genetic values are made from the SVs' true genotypes")
    cohort = Cohort.open(args.cohort, args.measurement, args.people, args.trained)
    seeds = args.seeds or list(range(OWN_SEEDS, OWN_SEEDS + args.draw))
    truths = draw(cohort, args.scenario, args.heritability, seeds)
    if args.seeds:
        truths = [{**truth, "noise": study_noise(cohort, args.scenario, seed)} for truth, seed in zip(truths, seeds)]
    study = Study(cohort, args.scenario, args.heritability, args.trained, dict(np.load(args.tagging)) if args.tagging else None, args.cases)
    found, shares = accuracies(study, truths, args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    relative, often = SV_SCENARIOS[args.scenario]
    with open(args.out / "predicted.tsv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, ("trained", "people", "records", "heritability", "svs_causal", "times", "cases", "prediction", "seed", "scored", "method", "quantity", "value"), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows({"trained": args.trained, "people": args.people, "records": len(cohort.codes), "heritability": args.heritability, "svs_causal": often, "times": relative, "cases": args.cases, **row} for row in by_trait(found, shares, seeds))
    measured = None
    if args.measured:
        with open(args.measured) as handle:
            measured = [row for row in csv.DictReader(handle, delimiter="\t") if row["trained"] == args.trained and row["trait"] == f"{args.scenario}_h{args.heritability:g}" and int(row["people"]) == args.people]
    print(f"{args.people:,} people of {args.trained} teach, {len(cohort.codes):,} records, {args.scenario}, h2 {args.heritability:g}, traits {seeds[0]} to {seeds[-1]}")
    print(report(study, found, shares, seeds, measured))


if __name__ == "__main__":
    main()
