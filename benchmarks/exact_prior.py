"""Is the engine's learned prior right? Its posterior approximations and its empirical Bayes against the exact posterior.

Simulated LD blocks of a few hundred records at a chosen number of people, a quantitative trait whose effects follow a known
density with a separate scale for structural variants, and the engine's own prior on its own lattice:

1. With the true density given: posterior means, variances, the score's accuracy and the evidence of the mean-field
   bound and of EP, against Gibbs sampling (``benchmarks.gibbs``).
2. With the density learned, within one log-normal per class (``LogNormalFamily``): the optimum of the bound, of the bound
   with its linear-response term and of EP's evidence, against the exact evidence's optimum by Newton steps on its Monte
   Carlo gradient, and what each optimum loses in exact evidence and in accuracy. Beside them ridge, one variance per
   class, whose evidence is a closed form, and the engine's own outer loop.

``--part learned`` runs the second on new data sets. The other parts take their data sets and priors from its log: "again"
repeats the exact side, "add" tries further evidences against the exact optimum found there, "mixture" weighs several
mean-field solutions, and "engine" runs the engine's outer loop. "solutions" gives the true density and compares the sum over
every block's solutions with that block's exact evidence.

    uv run --with msprime python -m benchmarks.exact_prior --part learned --people 100000
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import wishart
from threadpoolctl import threadpool_limits

from benchmarks.block_fit import BYTES, BlockPoints, _sweep_block
from benchmarks.ep_dense import solve as ep_dense
from benchmarks.exact_blocks import TEST_PEOPLE, mosaic_blocks, simulated_blocks
from benchmarks.exact_gaussian import fit, negative_evidence, solve
from benchmarks.gibbs import log_evidence, sample
from sv_pgs.scale_mixture_ep import (
    MixtureHyperparameters, _data_objective, class_log_density, derived_lattice, fit_hyperparameters, initial_hyperparameters, log_scale, prior_second_moment, scale_mixture_prior, tilted_cumulants,
)

ENRICHMENT = 10.0
LOGNORMAL_SPREAD = 2.0
LARGE = {"sparse": 0.01, "causal2": 0.02, "causal10": 0.1}  # the share of records with a large effect
DRAWS = 100  # the engine's resolution is 1 / (2 DRAWS) nats
NATS_LEFT = 0.002  # an exact optimum is found when its gradient promises no more than this, or than its noise (the curvature behind the promise is an estimate)
ORDERS = 64  # the engine's random orders in search of further mean-field solutions


COPY_LEVELS = (0.9, 0.95, 0.98, 0.995)


def near_copies(values: dict, level: float, seed: int) -> dict:
    """The block with every second and third record of a triple replaced by a near copy of the first: correlation ``level``
    with it, level^2 with each other, the rest independent noise. The new Gram matrices follow from the old ones exactly in
    distribution: for noise columns E, X'E = L Z with L L' = X'X and Z normal, and E'E = Z'Z + a Wishart matrix."""
    out, rng = dict(values), np.random.default_rng([seed, 77])
    size = values["kind"].shape[0] // 3 * 3
    first = np.repeat(np.arange(0, size, 3), 3)
    copies = np.flatnonzero(np.arange(size) % 3)
    for name in [key[len("gram_"):] for key in values if key.startswith("gram_")]:
        people = TEST_PEOPLE if name == "test" else int(name)
        gram = values[f"gram_{name}"][:size, :size]
        spectrum, vectors = np.linalg.eigh(gram)
        noise = rng.normal(size=(size, copies.size))
        across = vectors @ (np.sqrt(np.maximum(spectrum, 0.0))[:, None] * noise)
        inside = noise.T @ noise + wishart.rvs(people - size, np.eye(copies.size), random_state=rng)
        keep = np.where(np.arange(size) % 3, level, 1.0)
        new = gram[np.ix_(first, first)] * keep[:, None] * keep[None, :]
        share = np.sqrt(1.0 - level**2)
        mixed = np.zeros((size, size))
        mixed[:, copies] = share * keep[:, None] * across[first]
        new += mixed + mixed.T
        new[np.ix_(copies, copies)] += share**2 * inside
        out[f"gram_{name}"] = new
        out[f"varies_{name}"] = values[f"varies_{name}"][:size][first]
    out["kind"] = values["kind"][:size]
    return out


@dataclass(frozen=True)
class NoisyHyperparameters(MixtureHyperparameters):
    """A prior learned together with the noise variance."""

    noise: float | None = None


class Problem:
    """The blocks at one number of people, and one trait drawn on them."""

    square = degrees = 0.0  # y'y and the people less the covariates; needed only where the noise is learned

    def __init__(self, blocks, people: int, heritability: float, truth: str, seed: int, pool: ThreadPoolExecutor) -> None:
        self.pool, rng = pool, np.random.default_rng([seed, people])
        keeps = [values[f"varies_{people}"] & values["varies_test"] for values in blocks]
        self.grams = [np.ascontiguousarray(values[f"gram_{people}"][np.ix_(keep, keep)]) for values, keep in zip(blocks, keeps)]
        self.tests = [values["gram_test"][np.ix_(keep, keep)] / TEST_PEOPLE for values, keep in zip(blocks, keeps)]
        self.classes = [(values["kind"][keep] >= 3).astype(np.int64) for values, keep in zip(blocks, keeps)]
        self.class_index = np.concatenate(self.classes)
        ends = np.cumsum([gram.shape[0] for gram in self.grams])
        self.spans = [slice(int(end - gram.shape[0]), int(end)) for end, gram in zip(ends, self.grams)]
        self.noise, self.people = 1.0 - heritability, people
        count = self.class_index.shape[0]
        # The engine's lattice depends on the trait, so a first trait of equal effects sets it, and the trait's effects are
        # then drawn from the lattice density itself: the prior given to every method is exactly the true one.
        self._draw(np.sqrt(np.full(count, heritability / count)) * rng.normal(size=count), rng)
        self._lattice(np.concatenate(self.scores))
        nodes, floor, top = self.prior.log_variance_grid, self.prior.kernel_floor, self.prior.kernel_top
        density = self._density(truth, heritability, nodes)
        rows = np.log(density + 1e-300) - np.log(density + 1e-300).mean(axis=1, keepdims=True)
        self.true_density = MixtureHyperparameters(
            coefficients=np.linalg.lstsq(self.prior.coefficient_map, rows.ravel(), rcond=None)[0], log_smoothing=np.full(len(self.prior.smoothing_blocks), np.inf),
        )
        drawn = np.array([rng.choice(nodes.size, p=density[kind]) for kind in self.class_index])
        self._draw(np.exp(0.5 * nodes[drawn]) * rng.normal(size=count), rng)
        self.truth, self.centres = truth, self._centres(heritability)
        print(f"lattice of {nodes.size} nodes from {nodes[0]:.1f} to {nodes[-1]:.1f}, kernels from {floor:.1f} to {top:.1f}; {count} records, {int(self.class_index.sum())} structural", flush=True)

    @classmethod
    def given(cls, grams, scores, classes, noise: float, people: int, pool: ThreadPoolExecutor, tests=None, effects=None) -> Problem:
        """A data set of one's own, one entry per block: X'X, X'y and every record's class, in the scale where the trait's
        variance is 1, at a known noise variance. ``accuracy`` needs the test people's X'X / n and the true effects."""
        self = cls.__new__(cls)
        self.pool, self.grams, self.classes, self.tests, self.effects = pool, [np.ascontiguousarray(gram) for gram in grams], [np.asarray(kind, dtype=np.int64) for kind in classes], tests, effects
        self.scores, self.noise, self.people, self.class_index = list(scores), noise, people, np.concatenate(self.classes)
        ends = np.cumsum([gram.shape[0] for gram in grams])
        self.spans = [slice(int(end - gram.shape[0]), int(end)) for end, gram in zip(ends, grams)]
        self._lattice(np.concatenate(self.scores))
        return self

    def _lattice(self, score) -> None:
        """The engine's own lattice and prior for these records and this X'y, without offsets or annotations."""
        count = self.class_index.shape[0]
        squares = np.concatenate([np.diag(gram) for gram in self.grams])
        nodes, floor, top = derived_lattice(squares / self.noise, score / self.noise, np.zeros(count), 0.5 / DRAWS)
        self.prior = scale_mixture_prior(class_index=self.class_index, log_variance_offset=np.zeros(count), annotation_design=np.zeros((count, 0)), annotation_groups=(),
                                         nodes=nodes, floor=floor, top=top)

    def _draw(self, effects, rng) -> None:
        self.effects, self.scores = effects, []
        for gram, span in zip(self.grams, self.spans):
            values, vectors = np.linalg.eigh(gram)
            self.scores.append(gram @ effects[span] + np.sqrt(self.noise) * (vectors @ (np.sqrt(np.maximum(values, 0.0)) * rng.normal(size=values.shape[0]))))

    def _centres(self, heritability: float) -> np.ndarray:
        """The classes' log mean variances."""
        scale = np.array([1.0, ENRICHMENT])
        return np.log(heritability / float(np.bincount(self.class_index) @ scale) * scale)

    def _density(self, truth: str, heritability: float, nodes: np.ndarray) -> np.ndarray:
        """(classes x nodes), with a mean variance ``ENRICHMENT`` times larger for structural variants: "gaussian" has one
        variance, "sparse", "causal2" and "causal10" one for 1%, 2% or 10% of the records and e^-9 times it for the rest, "lognormal" a spread of 2 in its log."""
        def point(log_variance):
            """All mass at one variance: the two nodes around it, weighted to give it as their mean."""
            above = int(np.searchsorted(nodes, log_variance))
            low, high = np.exp(nodes[above - 1]), np.exp(nodes[above])
            share = (np.exp(log_variance) - low) / (high - low)
            return np.where(np.arange(nodes.size) == above, share, np.where(np.arange(nodes.size) == above - 1, 1.0 - share, 0.0))

        rows = []
        for centre in self._centres(heritability):
            if truth == "gaussian":
                rows.append(point(centre))
            elif truth in LARGE:
                share = LARGE[truth]
                large = centre - np.log(share + (1.0 - share) * np.exp(-9.0))
                rows.append(share * point(large) + (1.0 - share) * point(large - 9.0))
            else:
                row = np.exp(-0.5 * ((nodes - centre + 0.5 * LOGNORMAL_SPREAD**2) / LOGNORMAL_SPREAD) ** 2)
                rows.append(row / row.sum())
        return np.array(rows)

    def points(self, inference: str) -> BlockPoints:
        return BlockPoints(self.prior, self.grams, self.scores, self.noise, inference, self.pool, self.square, self.degrees)

    def noise_of(self, hyperparameters) -> float:
        noise = getattr(hyperparameters, "noise", None)
        return self.noise if noise is None else noise

    def exact(self, hyperparameters, sweeps: int, seed: int, chains: int = 4, starts: np.ndarray | None = None):
        """Gibbs on every block and chain: (per block ``Posterior``)."""
        log_density = class_log_density(self.prior, hyperparameters.coefficients)
        variance = np.exp(log_scale(self.prior, hyperparameters.coefficients)[:, None] + self.prior.log_variance_grid[None, :])

        def one(job):
            block, chain = job
            span = self.spans[block]
            return sample(self.grams[block], self.scores[block], self.noise_of(hyperparameters), log_density, self.classes[block], variance[span], sweeps, seed * 100_003 + 1_009 * block + chain, 1,
                          None if starts is None or chain % 2 else starts[None, span])

        jobs = [(block, chain) for block in range(len(self.grams)) for chain in range(chains)]
        found = list(self.pool.map(one, jobs))
        return [[found[block * chains + chain] for chain in range(chains)] for block in range(len(self.grams))]

    def exact_evidence(self, hyperparameters, sweeps: int, seed: int) -> tuple[float, float]:
        noise = self.noise_of(hyperparameters)
        log_density = class_log_density(self.prior, hyperparameters.coefficients)
        variance = np.exp(log_scale(self.prior, hyperparameters.coefficients)[:, None] + self.prior.log_variance_grid[None, :])
        found = list(self.pool.map(lambda b: log_evidence(self.grams[b], self.scores[b], noise, log_density, self.classes[b], variance[self.spans[b]], sweeps, seed + 7919 * b),
                                   range(len(self.grams))))
        without_effects = -0.5 * self.degrees * np.log(2.0 * np.pi * noise) - 0.5 * self.square / noise
        return without_effects + sum(value for value, _error in found), float(np.sqrt(sum(error**2 for _value, error in found)))

    def exact_slopes(self, values: MixtureHyperparameters, sweeps: int, seed: int, chains: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """d log Z / d log density (blocks x chains x classes x nodes), the exact posterior mean of every effect, and the
        blocks' shares of d log p(y) / d log noise = E|y - X beta|^2 / 2 noise - degrees / 2 (blocks x chains), where
        E|X beta|^2 / 2 noise = s'E beta / 2 noise - sum_j d log Z / d log v_j (``gibbs.log_evidence``)."""
        found = self.exact(values, sweeps, seed, chains)
        density = np.exp(class_log_density(self.prior, values.coefficients))
        expected = [np.bincount(kind, minlength=self.prior.class_count)[:, None] * density for kind in self.classes]
        return (np.array([[chain.responsibility[0] - mass for chain in block] for block, mass in zip(found, expected)]),
                np.concatenate([np.mean([chain.mean[0] for chain in block], axis=0) for block in found]),
                np.array([[0.5 * (self.square / len(found) - float(score @ chain.mean[0])) / self.noise_of(values) - float(chain.slope[0].sum()) - 0.5 * self.degrees / len(found)
                           for chain in block] for block, score in zip(found, self.scores)]))

    def evidence_change(self, start, end, sweeps: int, seed: int, family: LogNormalFamily | None = None, points: int = 8) -> tuple[float, float, np.ndarray]:
        """log Z at ``end`` less that at ``start``, its Monte Carlo error, and the change by block: the exact slopes integrated
        along the straight line between two parameter vectors of ``family``, or without one between two priors' log densities.
        (That second line runs evenly in 1 / width^2: from a narrow log-normal to a wide one nearly all happens at its end.)"""
        nodes, weights = np.polynomial.legendre.leggauss(points)
        slopes = []
        for index, share in enumerate(0.5 * (nodes + 1.0)):
            if family is not None:
                at = start + share * (end - start)
                by_density, _mean, by_noise = self.exact_slopes(family.hyperparameters(at), sweeps, seed + index)
                slopes.append([[family.gradient(at, *chain) @ (end - start) for chain in zip(*block)] for block in zip(by_density, by_noise)])
            else:
                along = end.coefficients - start.coefficients
                values = MixtureHyperparameters(coefficients=start.coefficients + share * along, log_smoothing=start.log_smoothing)
                move = (self.prior.coefficient_map @ along).reshape(self.prior.class_count, -1)
                slopes.append(np.sum(self.exact_slopes(values, sweeps, seed + index)[0] * move, axis=(2, 3)))
        slopes = np.array(slopes)  # nodes x blocks x chains
        by_block, total = 0.5 * np.tensordot(weights, slopes.mean(axis=2), axes=1), slopes.sum(axis=1)
        return float(by_block.sum()), 0.5 * float(np.sqrt(weights**2 @ total.var(axis=1, ddof=1) / total.shape[1])), by_block

    def errors(self, mean) -> np.ndarray:
        """By block, the test people's mean squared error of the genetic value over that value's variance in all blocks."""
        moves = [(self.effects[span] - mean[span], test) for test, span in zip(self.tests, self.spans)]
        return np.array([float(move @ (test @ move)) for move, test in moves]) / self.genetic()

    def posterior(self, values: MixtureHyperparameters, sweeps: int, seed: int) -> tuple[np.ndarray, tuple[float, float], float]:
        """The exact posterior mean, and the test people's mean squared error of the genetic value: the real one and the one the
        posterior claims, both over that value's variance. The claim is tr(test Cov) from the draws around the exact means. Last
        the squared effects' expected sum, to set beside their prior variances' sum, h2, which a wide prior's upper tail makes."""
        found, claimed = self.exact(values, sweeps, seed), 0.0
        mean = np.concatenate([np.mean([chain.mean[0] for chain in block], axis=0) for block in found])
        squares = float(mean @ mean)
        for block, test, span in zip(found, self.tests, self.spans):
            apart = np.concatenate([chain.draws[0] for chain in block]) - mean[span]
            claimed += float(np.sum((apart @ test) * apart)) / apart.shape[0]
            squares += float(np.sum(apart**2)) / apart.shape[0]
        return mean, (float(self.errors(mean).sum()), claimed / self.genetic()), squares

    def genetic(self) -> float:
        return sum(float(self.effects[span] @ (test @ self.effects[span])) for test, span in zip(self.tests, self.spans))

    def accuracy(self, mean) -> tuple[float, float]:
        """(squared correlation with the test people's genetic values, slope of those on the score)."""
        cross = own = genetic = 0.0
        for test, span in zip(self.tests, self.spans):
            image = test @ self.effects[span]
            cross += float(mean[span] @ image)
            own += float(mean[span] @ (test @ mean[span]))
            genetic += float(self.effects[span] @ image)
        return cross**2 / max(own * genetic, 1e-300), cross / max(own, 1e-300)

    def summary(self, values: MixtureHyperparameters) -> dict[str, float]:
        """What a density says: h2, a structural record's mean variance over a small variant's, and how even the small variants'
        variances are, E[v]^2 / E[v^2]: 1 for one Gaussian, near the causal share for a sparse prior."""
        by_class = np.bincount(self.class_index, weights=prior_second_moment(self.prior, values)) / np.bincount(self.class_index)
        density = np.exp(class_log_density(self.prior, values.coefficients))[0]
        variance = np.exp(self.prior.log_variance_grid)
        return {"h2": float(np.bincount(self.class_index) @ by_class), "noise": self.noise_of(values), "enrichment": float(by_class[-1] / by_class[0]),
                "evenness": float((density @ variance) ** 2 / (density @ variance**2))}


def fixed_prior(problem: Problem, sweeps: int, with_evidence: bool) -> None:
    values = problem.true_density
    print("== the true density given:", problem.summary(values), flush=True)
    started = time.time()
    fields = {}
    for inference in ("bound", "ep"):
        points = problem.points(inference)
        (point,) = points([values])
        if point is None:
            print(inference, points.log)
            continue
        line = f"{inference:5s} evidence {points.evidence:.3f}"
        if inference == "bound":
            correction, indefinite = linear_response(points)
            line += f", with the linear response {points.evidence + correction:.3f} ({indefinite} blocks indefinite)"
        fields[inference] = points
        print(line, f"after {points.iterations} iterations, {time.time() - started:.0f} s;", "r2 and slope", np.round(problem.accuracy(points.mean), 4), flush=True)
    found = problem.exact(values, sweeps, 1, starts=fields["bound"].mean)
    means = np.concatenate([np.stack([chain.mean[0] for chain in block], axis=1) for block in found])
    second = np.concatenate([np.stack([chain.second[0] for chain in block], axis=1) for block in found])
    mean = means.mean(axis=1)
    variance = second.mean(axis=1) - mean**2
    monte_carlo = means.var(axis=1, ddof=1) / means.shape[1]
    print(f"exact after {time.time() - started:.0f} s: Monte Carlo error of a mean, in posterior SDs, median {np.sqrt(np.median(monte_carlo / variance)):.3g}, largest "
          f"{np.sqrt(np.max(monte_carlo / variance)):.3g}; r2 and slope", np.round(problem.accuracy(mean), 4), flush=True)
    draws = [np.concatenate([chain.draws[0] for chain in block]) for block in found]
    spread = sum(float(np.sum((sampled - sampled.mean(axis=0)) @ test * (sampled - sampled.mean(axis=0)))) / (sampled.shape[0] - 1) for sampled, test in zip(draws, problem.tests))
    for inference, points in fields.items():
        move = points.mean - mean
        distance = sum(float(move[span] @ (gram @ move[span])) for gram, span in zip(problem.grams, problem.spans)) / problem.noise
        covariance = sum(float(np.sum(cov * test)) for cov, test in zip(points.covariances, problem.tests)) if inference == "ep" else float(points.variance @ np.concatenate([np.diag(test) for test in problem.tests]))
        ratio = points.variance / variance
        print(f"{inference:5s} against exact: mean's error {np.sqrt(np.max(move**2 / variance)):.3g} posterior SDs at most, {np.sqrt(np.mean(move**2 / variance)):.3g} rms, "
              f"{distance:.3g} in the data's metric; variance over exact: 1st, 50th, 99th percentile {np.percentile(ratio, [1, 50, 99]).round(3)}; "
              f"score variance over exact {covariance / spread:.3f}", flush=True)
    if with_evidence:
        value, error = problem.exact_evidence(values, max(100, sweeps // 20), 2)
        print(f"exact evidence {value:.3f} +- {error:.3f} over the null model's; {', '.join(f'{name} {points.evidence:.3f}' for name, points in fields.items())}; {time.time() - started:.0f} s", flush=True)


class LogNormalFamily:
    """Per class a normal density in the log variance: the engine's prior where every roughness weight is infinite, without
    pooling. Parameters: (location, log width) of each class. Few enough that every evidence's own optimum can be found
    without the engine's outer loop."""

    def __init__(self, problem: Problem, learns_noise: bool = False) -> None:
        self.prior, self.nodes = problem.prior, problem.prior.log_variance_grid
        self.inverse = np.linalg.pinv(self.prior.coefficient_map, 1e-10)  # with several classes the map's last singular values are zero but for rounding
        self.range = self.nodes[-1] - self.nodes[0]
        self.widths = np.log(0.7 * (self.nodes[1] - self.nodes[0])), np.log(self.range)
        self.bounds, self.learns_noise = self._bounds(), learns_noise
        self.size = len(self.bounds)  # of the shape's own parameters; the log noise follows them
        if learns_noise:
            self.bounds = [*self.bounds, (np.log(0.01), np.log(2.0))]

    def _bounds(self) -> list[tuple[float, float]]:
        return [(self.nodes[0], self.nodes[-1]), self.widths] * self.prior.class_count

    def starts(self, centre: float) -> list[np.ndarray]:
        """A narrow and a wide density of the mean variance e^``centre``: an evidence may have an even and a sparse optimum."""
        return [np.array([centre - 0.5 * width**2, np.log(width)] * self.prior.class_count) for width in (1.0, 3.0)]

    def truth(self, truth: str, centres: np.ndarray) -> np.ndarray | None:
        """The true prior's parameters, where the family holds it: then no prior found as the best may have less evidence."""
        return np.array([[centre - 0.5 * LOGNORMAL_SPREAD**2, np.log(LOGNORMAL_SPREAD)] for centre in centres]).ravel() if truth == "lognormal" else None

    def densities(self, parameters) -> tuple[np.ndarray, np.ndarray]:
        """The classes' log densities (classes x nodes), up to a constant per class, and their derivatives (parameters x classes x nodes)."""
        width = np.exp(parameters[1::2, None])
        distance = (self.nodes[None, :] - parameters[0::2, None]) / width
        slopes = np.zeros((parameters.size, *distance.shape))
        for kind in range(self.prior.class_count):
            slopes[2 * kind, kind], slopes[2 * kind + 1, kind] = distance[kind] / width[kind], distance[kind] ** 2
        return -0.5 * distance**2, slopes

    def hyperparameters(self, parameters) -> MixtureHyperparameters:
        rows = self.densities(parameters[: self.size])[0]
        return NoisyHyperparameters(coefficients=self.inverse @ (rows - rows.mean(axis=1, keepdims=True)).ravel(), log_smoothing=np.full(len(self.prior.smoothing_blocks), np.inf),
                                    noise=float(np.exp(parameters[-1])) if self.learns_noise else None)

    def gradient(self, parameters, by_density: np.ndarray, by_noise: float) -> np.ndarray:
        """The gradient in the parameters from the ones in the classes' log densities (classes x nodes) and in the log noise."""
        by_shape = np.tensordot(self.densities(parameters[: self.size])[1], by_density, axes=2)
        return np.append(by_shape, by_noise) if self.learns_noise else by_shape


class TwoLogNormalFamily(LogNormalFamily):
    """Many small effects and a share of large ones, each log-normal, the structural variants' density the small variants'
    shifted. Parameters: the small effects' location and log width, the large ones' distance above them and log width, the
    logit of the large ones' share, and with two classes the shift. Unlike one log-normal it holds the truths with a share of
    large effects."""

    def _bounds(self) -> list[tuple[float, float]]:
        return [(self.nodes[0], self.nodes[-1]), self.widths, (0.0, self.range), self.widths, (np.log(1e-4), 3.0), (-6.0, 6.0)][: 4 + self.prior.class_count]

    def starts(self, centre: float) -> list[np.ndarray]:
        """1% and 20% large effects that carry half of the variance."""
        return [np.array([centre + np.log(0.5 / (1.0 - share)), 0.0, np.log(1.0 / share - 1.0), 0.0, np.log(share / (1.0 - share)), 0.0][: 4 + self.prior.class_count]) for share in (0.01, 0.2)]

    def truth(self, truth: str, centres: np.ndarray) -> np.ndarray | None:
        if truth not in LARGE:
            return None
        share = LARGE[truth]
        return np.array([centres[0] - np.log(share + (1.0 - share) * np.exp(-9.0)) - 9.0, self.widths[0], 9.0, self.widths[0], np.log(share / (1.0 - share)), np.log(ENRICHMENT)])

    def densities(self, parameters) -> tuple[np.ndarray, np.ndarray]:
        place, small, apart, large, logit = parameters[:5]
        shift = parameters[5] if parameters.size > 5 else 0.0
        logs, slopes = [], []
        kinds = np.arange(self.prior.class_count)[:, None]
        for location, width in ((place, np.exp(small)), (place + apart, np.exp(large))):
            distance = (self.nodes[None, :] - location - shift * kinds) / width
            row = -0.5 * distance**2
            logs.append(row - logsumexp(row, axis=1, keepdims=True))
            mass = np.exp(logs[-1])
            slopes.append([slope - np.sum(mass * slope, axis=1, keepdims=True) for slope in (distance / width, distance**2)])
        share = 1.0 / (1.0 + np.exp(-logit))
        rows = np.logaddexp(np.log1p(-share) + logs[0], np.log(share) + logs[1])
        second = np.exp(np.log(share) + logs[1] - rows)
        by_place = (1.0 - second) * slopes[0][0] + second * slopes[1][0]
        return rows, np.array([by_place, (1.0 - second) * slopes[0][1], second * slopes[1][0], second * slopes[1][1], second - share, by_place * kinds][: parameters.size])


SHAPES = {"one": LogNormalFamily, "two": TwoLogNormalFamily}


def by_solutions(problem: Problem, sweeps: int) -> dict:
    """With the true prior given: what one mean-field solution's corrected bound lacks, region by region, and whether the sum
    over the region's solutions supplies it. The solutions are searched from the usual starts, and also from 64 draws of
    the exact posterior, which come to every place that matters."""
    values = problem.true_density
    log_density = np.ascontiguousarray(class_log_density(problem.prior, values.coefficients))
    log_node_variance = log_scale(problem.prior, values.coefficients)[:, None] + problem.prior.log_variance_grid[None, :]
    drawn = [np.concatenate([chain.draws[0][:: max(1, len(chain.draws[0]) // 16)][:16] for chain in block]) for block in problem.exact(values, sweeps, 1)]
    blocks = range(len(problem.grams))
    exact, error = np.array(list(problem.pool.map(lambda b: log_evidence(problem.grams[b], problem.scores[b], problem.noise, log_density, problem.classes[b], np.exp(log_node_variance[problem.spans[b]]),
                                                                         max(100, sweeps // 4), 3 + 7919 * b), blocks))).T
    first = list(problem.pool.map(lambda b: solution(problem, b, np.arange(problem.scores[b].size), np.zeros(problem.scores[b].size), log_density, log_node_variance), blocks))
    found = {"one solution, bound": np.array([part[1] for part in first]), "one solution, old form": np.array([part[1] + (part[2] if np.isfinite(part[2]) else 0.0) for part in first]),
             "one solution, finite form": np.array([part[1] + part[4] for part in first])}
    accuracy = {"exact": problem.accuracy(problem.exact_slopes(values, sweeps, 5)[1]), "one solution, bound": problem.accuracy(np.concatenate([part[0] for part in first]))}
    counts = {}
    for label, further, finite in (("sum, old form", None, False), ("sum, finite form", None, True), ("sum from the posterior's draws too, old form", drawn, False), ("sum from the posterior's draws too, finite form", drawn, True)):
        found[label], solutions, mean, counting = summed_evidence(problem, values, None, further, finite)
        accuracy[label], counts[label] = problem.accuracy(mean), {"solutions": [len(block) for block in solutions], "that_count": rounded(counting)}
    return {"exact_by_block": exact.tolist(), "error_by_block": error.tolist(), "by_block": {label: value.tolist() for label, value in found.items()}, "r2_slope": accuracy, "counts": counts,
            "infinite_old_forms_at_the_first_solution": sum(not np.isfinite(part[2]) for part in first)}


def compact_solutions(setting, found: dict) -> str:
    exact, error = np.array(found["exact_by_block"]), np.array(found["error_by_block"])
    lines = [f"SOLUTIONS {setting}: exact log evidence {exact.sum():.3f} ({np.sqrt(np.sum(error**2)):.3f}), r2 and slope {found['r2_slope']['exact'][0]:.4f} {found['r2_slope']['exact'][1]:.2f}"]
    for label, values in found["by_block"].items():
        apart = np.array(values) - exact
        count = found["counts"].get(label)
        lines.append(f"  {label}: {np.sum(values):.3f}, less exact {apart.sum():.3f}; by region median {np.median(apart):.3f}, {apart.min():.3f} to {apart.max():.3f}, more than 3 errors below in {np.sum(apart < -3 * error)} and above in {np.sum(apart > 3 * error)}"
                     + (f"; r2 and slope {found['r2_slope'][label][0]:.4f} {found['r2_slope'][label][1]:.2f}" if label in found["r2_slope"] else "")
                     + (f"; solutions {np.median(count['solutions']):.0f} ({min(count['solutions'])} to {max(count['solutions'])}), that count {np.median(count['that_count']):.2f} (to {max(count['that_count']):.2f})" if count else ""))
    return "\n".join(lines)


class Unsettled(ArithmeticError):
    """Sweeps that go on moving: a fault of the iteration, not of the prior."""


class Evidence:
    """One approximation's evidence as a function of the family's parameters, warm from the last call."""

    def __init__(self, problem: Problem, family: LogNormalFamily, name: str) -> None:
        self.problem, self.family, self.name = problem, family, name
        self.points, self.calls, self.refused = problem.points("ep" if name == "ep" else "bound"), 0, 0
        if name not in ("bound", "ep"):
            self.points.tolerance = 1e-9  # what the sweeps leave moves the bound in second order and a correction in first
        self.unsettled = 0
        self.indefinite = 0  # pieces whose R is not positive definite at the last prior: their correction counts as nothing
        if name in ("free", "inside"):
            self.roots = []
            for part in problem.parts:
                values, vectors = np.linalg.eigh(problem.grams[0][np.ix_(part, part)])
                self.roots.append(vectors * np.sqrt(np.maximum(values, 0.0)))
        self.held: list | None = None  # for "modes": every block's solutions, which the next prior starts from; None searches anew

    @property
    def mean(self) -> np.ndarray:
        return self.summed_mean if self.name == "modes" else self.points.mean.copy()

    def value(self, parameters) -> float:
        self.calls += 1
        values = self.family.hyperparameters(parameters)
        if self.name == "modes":
            by_block, self.held, self.summed_mean, self.counting = summed_evidence(self.problem, values, self.held)
            return float(by_block.sum())
        if self.name == "inside":
            return inside_evidence(self.problem, self.points, values, self.roots)
        if self.name == "ep":
            (point,) = self.points([values])
            if point is None:
                raise ArithmeticError(self.points.log[-1])
        else:
            self.points.bound(values)
        self.cavity = self.points.cavity
        if self.name == "free":
            correction, self.scale = free_response(self.points, self.problem.parts, self.roots, self.problem.rank)
            return self.points.evidence + correction
        if self.name == "finite":
            points = self.points
            self.finite = points.blocks(lambda block: finite_response(self.problem.grams[block], points.noise, *(field[points.spans[block]] for field in (points.mean, points.variance, points.shift))))
            self.indefinite = linear_response(points)[1]  # past a split the finite form has a value, but it is no estimate of the evidence
            return points.evidence + sum(part[0] for part in self.finite)
        parts = {"corrected": None, "by_part": self.problem.parts if self.name == "by_part" else None}
        correction, self.indefinite = linear_response(self.points, parts[self.name]) if self.name in parts else (0.0, 0)
        return self.points.evidence + correction

    def with_gradient(self, parameters) -> tuple[float, np.ndarray]:
        value = self.value(parameters)
        if self.name in ("inside", "modes"):  # not stationary in their fixed points: a gradient at fixed cavities would be wrong
            step = 0.05 if self.name == "modes" else 0.02
            moves = step * np.eye(parameters.shape[0])
            return value, np.array([self.value(parameters + move) - self.value(parameters - move) for move in moves]) / (2.0 * step)
        gradient = _data_objective(self.family.prior, self.family.hyperparameters(parameters).coefficients, self.cavity, BYTES).gradient
        by_density = gradient[: self.family.prior.density_size].reshape(self.family.prior.class_count, -1)
        by_noise = 0.5 * self.points.residual / self.points.noise - 0.5 * self.problem.degrees if self.family.learns_noise else 0.0
        if self.name in ("corrected", "by_part", "free", "finite"):
            further, further_noise = self.response_gradient(self.family.hyperparameters(parameters))
            by_density, by_noise = by_density + further, by_noise + further_noise
        return value, self.family.gradient(parameters, by_density, by_noise)

    def response_gradient(self, values: MixtureHyperparameters) -> tuple[np.ndarray, float]:
        """The correction's derivatives in the classes' log densities (classes x nodes) and in the log noise. The correction c
        depends on the prior through the variances v at the mean field's fixed point. With O = G / noise off the diagonal, k
        the third cumulants, R = O + diag(1 / v) and D the diagonal of the correction's own inverse in correlation form,
        w = dc / dv = (D - 1) / 2 v, a mean that moves by dm at a fixed shift moves all others through R, and
        dc = w'dv + l'dm with l = -(R^-1 O (w k)) / v, dv and dm at fixed shifts. The blocks' t is stationary in c.
        ``finite_response`` has its own variances in v's place and is stationary in its spreads, so its slope splits
        between the variance within the nodes and v."""
        points, problem = self.points, self.problem
        mean, variance, shift, omega = points.mean, points.variance, points.shift, points.squares / points.noise
        third, excess = tilted_cumulants(points.prior, values, self.cavity, BYTES)
        root, inverse, taken, widened = np.sqrt(variance), np.ones(mean.size), variance, np.ones(mean.size)

        def correlation(block, part, scale=1.0):
            span = points.spans[block]
            gram = problem.grams[block] if part is None else problem.grams[block][np.ix_(part, part)]
            place = np.arange(mean.size)[span] if part is None else part
            matrix = gram * (scale * root[place] / points.noise)[:, None] * root[place][None, :]
            matrix[np.diag_indices(place.size)] = 1.0 - (1.0 - scale) * omega[place] * variance[place]
            return place, matrix

        def one(piece):
            place, matrix = correlation(*piece)
            upper, failed = linalg.lapack.dpotrf(matrix, lower=0)
            if failed == 0:
                inverse[place] = np.diag(linalg.lapack.dpotri(upper, lower=0)[0])  # else the piece's correction counts as nothing

        blocks = range(len(problem.grams))
        if self.name == "finite":
            inverse, taken, widened = (np.concatenate([part[place] for part in self.finite]) for place in (1, 2, 3))
        else:
            list(points.pool.map(one, [(block, None) for block in blocks] if self.name == "corrected" else [(0, part, scale) for part, scale in zip(problem.parts, self.scale if self.name == "free" else np.ones(len(problem.parts)))]))
        node_variance = np.exp(log_scale(points.prior, values.coefficients)[:, None] + points.prior.log_variance_grid[None, :])
        relative = 1.0 + omega[:, None] * node_variance
        narrowed = node_variance / relative
        logs = class_log_density(points.prior, values.coefficients)[problem.class_index] - 0.5 * np.log(relative) + 0.5 * shift[:, None] ** 2 * narrowed
        share = np.exp(logs - logsumexp(logs, axis=1, keepdims=True))
        within = np.sum(share * narrowed, axis=1)
        slope = 0.5 * (inverse - 1.0) / taken
        by_variance, by_within = slope / widened, slope * (1.0 - 1.0 / widened)
        weighted = by_variance * third + by_within * shift * np.sum(share * (narrowed - within[:, None]) ** 2, axis=1)

        def back(block):
            span = points.spans[block]
            pushed = root[span] * (problem.grams[block] @ weighted[span] / points.noise - omega[span] * weighted[span])
            return -linalg.solve(correlation(block, None)[1], pushed, assume_a="sym", check_finite=False) / root[span]

        by_mean = np.concatenate(list(points.pool.map(back, blocks)))
        apart = shift[:, None] * narrowed - mean[:, None]
        moved = share * (by_variance[:, None] * (narrowed + apart**2 - variance[:, None]) + by_within[:, None] * (narrowed - within[:, None]) + by_mean[:, None] * apart)
        by_density = np.array([moved[problem.class_index == kind].sum(axis=0) for kind in range(points.prior.class_count)])
        if not self.family.learns_noise:
            return by_density, 0.0
        fourth = excess + 3.0 * variance**2
        mean_step = -variance * shift + 0.5 * omega * (third + 2.0 * mean * variance)
        variance_step = -third * shift + omega * (0.5 * (fourth - variance**2) + mean * third)
        leaning = 0.5 * omega[:, None] * narrowed - shift[:, None] ** 2 * narrowed * (1.0 - 0.5 * omega[:, None] * narrowed)
        within_step = np.sum(share * (omega[:, None] * narrowed**2 + (narrowed - within[:, None]) * leaning), axis=1)
        return by_density, float(by_variance @ variance_step + by_within @ within_step + by_mean @ mean_step - slope @ taken)

    def maximize(self, start) -> np.ndarray:
        if self.name != "modes":
            return self._maximize(start)
        for _search in range(4):  # until a new search for solutions at the optimum finds nothing that was missed
            self.held = None
            start = self._maximize(start)
            warm, self.held = self.value(start), None
            if self.value(start) <= warm + 0.01:
                break
        return start

    def _maximize(self, start) -> np.ndarray:
        start_value = self.value(start)  # raises where the start itself has no solution

        def negative(parameters):
            try:
                value, gradient = self.with_gradient(parameters)
            except (ArithmeticError, np.linalg.LinAlgError) as error:  # no solution at this trial prior: the line search turns back
                self.refused, self.unsettled = self.refused + 1, self.unsettled + isinstance(error, Unsettled)
                return -start_value + 1e3, np.zeros(parameters.shape[0])
            return -value, -gradient

        return minimize(negative, start, jac=True, method="L-BFGS-B", bounds=self.family.bounds, options={"ftol": 1e-10, "gtol": 1e-2, "maxiter": 200}).x


def linear_response(points: BlockPoints, parts: list[np.ndarray] | None = None) -> tuple[float, int]:
    """1/2 (sum log 1/v - log|R|), what the bound leaves out where the posterior is Gaussian, and how many blocks' R are
    not positive definite (they count as nothing). With ``parts``, sets of records within one block, only R's part inside
    each set counts: the sum over LD blocks that leaves out the chance LD between them."""
    total, indefinite = 0.0, 0
    pieces = [(b, slice(None)) for b in range(len(points.grams))] if parts is None else [(0, part) for part in parts]

    def one(piece):
        block, part = piece
        variance = points.variance[points.spans[block]][part]
        gram = points.grams[block] if parts is None else points.grams[block][np.ix_(part, part)]
        root = np.sqrt(variance)
        matrix = gram * (root / points.noise)[:, None] * root[None, :]
        np.fill_diagonal(matrix, 1.0)
        try:
            return -float(np.sum(np.log(np.diag(linalg.cholesky(matrix, lower=True, overwrite_a=True, check_finite=False)))))
        except np.linalg.LinAlgError:
            return None

    for value in points.pool.map(one, pieces):
        total, indefinite = (total, indefinite + 1) if value is None else (total + value, indefinite)
    return total, indefinite


def finite_response(gram: np.ndarray, noise: float, mean: np.ndarray, variance: np.ndarray, shift: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """A form of what the bound leaves out, which stays finite where a solution splits:
    min over l > 0 of 1/2 [sum (l - 1 - log l) - log|I + T O|], O = G / noise off the diagonal, T = diag(w + b / l), with w
    the variance within a tilted law's nodes and b = v - w that between their means. At l = 1 it is the linear response. Where
    it is stationary, l = 1 + b (D - 1) / (l T) with D = diag (I + T O)^-1. Returns the value, D, T and l. The moments and the
    noise have to come from one update of each record: only then is w = mean / shift below noise / G_jj, and the form finite."""
    within = np.where(shift != 0.0, mean / np.where(shift != 0.0, shift, 1.0), variance)
    if np.any(within < 0.0) or np.any(within * np.diag(gram) >= noise):
        raise ValueError("these means, shifts and noise are not from the same update")
    between = np.maximum(variance - within, 0.0)
    off = gram / noise
    np.fill_diagonal(off, 0.0)

    def at(widened):
        taken = within + between / widened
        root = np.sqrt(taken)
        upper, failed = linalg.lapack.dpotrf(np.eye(root.size) + off * root[:, None] * root[None, :], lower=0)
        if failed:
            return np.inf, None, taken, widened, None
        value = 0.5 * float(np.sum(widened - 1.0 - np.log(widened))) - float(np.sum(np.log(np.diag(upper))))
        inverse = np.diag(linalg.lapack.dpotri(upper, lower=0)[0]).copy()
        return value, inverse, taken, widened, np.maximum(1.0 + between * (inverse - 1.0) / (widened * taken), 1e-3 * widened) - widened

    now, step = at(np.ones(mean.size)), 1.0
    while not np.isfinite(now[0]):
        now = at(np.where(between > 0.0, 2.0 * now[3], 1.0))
    for _step in range(500):
        value, move = now[0], now[4]
        left = np.abs(move).max()
        if left <= 1e-6:  # the value is of second order in what is left, its slopes of first
            return now[:4]
        new = at(now[3] + step * move)
        # So close to the minimum that rounding hides a fall of the value, what is left has to fall.
        if new[0] < value - 1e-9 or (new[0] <= value + 1e-9 and np.abs(new[4]).max() < left):
            now = new
        else:
            step *= 0.5
    raise ArithmeticError("the spreads of the finite form do not settle")


def free_response(points: BlockPoints, parts: list[np.ndarray], roots: list[np.ndarray], people: float, cavity: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """The linear response over all records from the LD blocks ``parts`` alone, where these share their people but are
    otherwise independent, so that their terms in people's space add like free random matrices. With a block's effective
    number of parameters per person s = tr[t G / noise (A + t G / noise)^-1] / people, A = 1 / v less the cavity precision
    (omega, or the blocks' ``cavity`` times it), and
    t = (1 - sum of all s) / (1 - s), log|R| is the sum of log|A + t G / noise| + people log(1 - s), less people
    log(1 - sum of all s). ``roots`` holds an L with L L' = G for every block. Where A > 0 there is always a t in (0, 1].
    Raises where there is none, or where a block's part of R is not positive definite. Returns the response and the blocks' t."""
    omega = points.squares / points.noise
    if cavity is not None:
        omega = omega.copy()
        for part, value in zip(parts, cavity):
            omega[part] *= value

    def one(job):
        part, root = job
        inverse = 1.0 / points.variance[part]
        held = inverse - omega[part]
        np.linalg.cholesky(root @ root.T / points.noise + np.diag(held))
        return float(np.sum(np.log(np.abs(held)))), np.linalg.eigvalsh(root.T @ (root / held[:, None])) / points.noise, float(np.sum(np.log(inverse)))

    found = list(points.pool.map(one, zip(parts, roots)))
    scale = np.ones(len(parts))
    for _round in range(1_000):
        shares = np.array([np.sum(value * spectrum / (1.0 + value * spectrum)) for value, (_held, spectrum, _inverse) in zip(scale, found)]) / people
        if np.any(shares >= 1.0):
            raise ArithmeticError("a block explains more than all people")
        others = shares / (scale * (1.0 - shares))
        moved = 1.0 / (1.0 + others.sum() - others)  # at rest the same as (1 - sum of all s) / (1 - s), and it settles from above
        if np.any((moved <= 0.0) | (moved > 1.0 + 1e-9)):
            raise ArithmeticError("no share of the people is left for the noise")
        change, scale = np.abs(moved - scale).max(), moved
        if change < 1e-12:
            break
    else:
        raise ArithmeticError("the blocks' shares of the people do not settle")
    for value, part, root in zip(scale, parts, roots):
        np.linalg.cholesky(value * (root @ root.T) / points.noise + np.diag(1.0 / points.variance[part] - omega[part]))
    log_determinant = sum(held + float(np.sum(np.log(np.abs(1.0 + value * spectrum)))) for value, (held, spectrum, _inverse) in zip(scale, found))
    log_determinant += people * float(np.sum(np.log1p(-shares)) - np.log1p(-shares.sum()))
    return 0.5 * (sum(inverse for _held, _spectrum, inverse in found) - log_determinant), scale


def inside_evidence(problem: Problem, points: BlockPoints, values: MixtureHyperparameters, roots: list[np.ndarray]) -> float:
    """The mean field that knows the chance LD between the blocks. What the other blocks leave unexplained acts on a record
    as noise, so its own precision in the sweep is t omega, with ``free_response``'s t at that fixed point; nothing else
    changes. For a Gaussian prior and unlinked records the variances are then the posterior's. The evidence is expectation
    propagation's with these cavities; at t = 1 it is the bound with its linear response. For linked records it is not
    stationary in the variances or in t, so its gradient needs differences of the whole value. The sweeps no longer ascend
    anything: below t = 1/2 a record with a weak prior can swing, and then they do not settle."""
    log_density = np.ascontiguousarray(class_log_density(points.prior, values.coefficients))
    log_node_variance = log_scale(points.prior, values.coefficients)[:, None] + points.prior.log_variance_grid[None, :]
    node_variance, points.noise = np.exp(log_node_variance), problem.noise_of(values)
    gram, score, count = problem.grams[0], problem.scores[0], problem.scores[0].size
    cavity, squares, settled = np.ones(len(problem.parts)), np.empty(count), False
    for sweep in range(5_000):
        for part, value in zip(problem.parts, cavity):
            squares[part] = value * points.squares[part]
        before = points.mean.copy()
        divergence, _spread, _sizes = _sweep_block(gram, score - gram @ points.mean, np.arange(count), np.ones(count), squares, points.prior.class_index, log_density, node_variance,
                                                   log_node_variance, points.noise, points.mean, points.variance, points.shift, points.third, points.fourth, np.zeros(count), 0.0, np.zeros(count))
        moved = float(np.max(np.abs(points.mean - before) / np.sqrt(points.variance)))
        if settled and moved < 1e-6:
            break
        if sweep % 5 == 4 or moved < 1e-6:
            try:
                _response, new = free_response(points, problem.parts, roots, problem.rank, cavity)
            except (ArithmeticError, np.linalg.LinAlgError):
                if moved < 1e-6:
                    raise
                continue  # on the way there; at rest it counts
            settled, cavity = np.abs(new - cavity).max() < 1e-8, new
    else:
        raise Unsettled("the sweeps with the chance LD inside do not settle")
    response, _scale = free_response(points, problem.parts, roots, problem.rank, cavity)
    mean, own = points.mean, squares / points.noise
    normalizers = float(points.shift @ mean) - 0.5 * float(own @ (mean**2 + points.variance)) - divergence
    fitted = 0.5 * float(mean @ (gram @ mean)) / points.noise - 0.5 * float(own @ mean**2)
    return normalizers + fitted + response - 0.5 * problem.degrees * np.log(2.0 * np.pi * points.noise) - 0.5 * problem.square / points.noise


def response_spectrum(points: BlockPoints, values: MixtureHyperparameters) -> dict:
    """The response matrix R in correlation form, V^(1/2) R V^(1/2), whose diagonal is 1: the linear response is -1/2 of its
    log determinants. -R is the bound's Hessian in the posterior means, so R is singular where the mean-field solution
    splits in two; the term grows without limit there, whatever the exact evidence does. Where an eigenvalue is below 0.1
    the solve goes on to a far tighter tolerance, to tell a solution near a split from one that had not settled."""
    def one(block):
        root = np.sqrt(points.variance[points.spans[block]])
        matrix = points.grams[block] * root[:, None] * root[None, :] / points.noise
        np.fill_diagonal(matrix, 1.0)
        return np.linalg.eigvalsh(matrix)

    spectra = points.blocks(one)
    definite = [values for values in spectra if values[0] > 0.0]
    kept = np.concatenate(definite) if definite else np.ones(1)
    near, solved_on = [block for block, spectrum in enumerate(spectra) if spectrum[0] < 0.1], {}
    if near:
        mean, variance, reached, tolerance = points.mean.copy(), points.variance.copy(), points.evidence, points.tolerance
        points.tolerance = 1e-4 * tolerance
        gained = points.solve_bound(values) - reached
        points.tolerance = tolerance
        after, moves = points.blocks(one), (points.mean - mean) / np.sqrt(variance)
        solved_on = {"bound_gained_by_solving_on": gained, "near_a_split": [
            {"block": block, "smallest": float(spectra[block][0]), "after_solving_on": float(after[block][0]), "largest_move_in_sd": float(np.abs(moves[points.spans[block]]).max())} for block in near]}
    return {**solved_on, "smallest_by_block": rounded(values[0] for values in spectra), "indefinite_blocks": len(spectra) - len(definite), "smallest_eigenvalue": float(kept.min()), "smallest_of_all": float(min(values[0] for values in spectra)),
            "blocks_below_0.1_and_0.01": [sum(bool(values[0] < edge) for values in definite) for edge in (0.1, 0.01)],
            "linear_response": -0.5 * float(np.sum(np.log(kept))), "of_it_from_eigenvalues_below_0.1": -0.5 * float(np.sum(np.log(kept[kept < 0.1])))}


def linkage(problem: Problem) -> dict:
    """How strong the LD is: the share of neighbouring pairs with |r| or r^2 above 0.9, and of records with any such partner in their block."""
    pairs, partners, strong = [], [], []
    for gram in problem.grams:
        root = np.sqrt(np.diag(gram))
        size = np.abs(gram / root[:, None] / root[None, :])
        np.fill_diagonal(size, 0.0)
        pairs.append(np.diag(size, 1))
        partners.append(size.max(axis=1))
        strong.append(np.mean(partners[-1] > 0.95))
    pairs, partners = np.concatenate(pairs), np.concatenate(partners)
    return {"neighbours_r_above_0.9": float(np.mean(pairs > 0.9)), "neighbours_r2_above_0.9": float(np.mean(pairs**2 > 0.9)), "records_with_a_partner_r_above_0.9": float(np.mean(partners > 0.9)), "with_a_partner_above_0.95_by_block": rounded(strong)}


def solution(problem: Problem, block: int, order: np.ndarray, start: np.ndarray, log_density, log_node_variance) -> tuple[np.ndarray, float, float, np.ndarray, float]:
    """One block's mean-field solution by coordinate ascent in ``order`` from the means ``start``: its means, its bound, its
    linear response (-inf where R is not positive definite), every record's shift, and the response's finite form."""
    gram, score, member = np.ascontiguousarray(problem.grams[block][np.ix_(order, order)]), problem.scores[block][order], problem.classes[block][order]
    log_node_variance = np.ascontiguousarray(log_node_variance[problem.spans[block]][order])
    count, squares, node_variance = order.size, np.diag(gram).copy(), np.exp(log_node_variance)
    mean, variance, shift, third, fourth = start[order].copy(), *np.zeros((4, count))
    value = last = -np.inf
    while True:
        divergence, spread, _sizes = _sweep_block(gram, score - gram @ mean, np.arange(count), np.ones(count), squares, member, log_density, node_variance, log_node_variance,
                                                  problem.noise, mean, variance, shift, third, fourth, np.zeros(count), 0.0, np.zeros(count))
        new = -divergence - 0.5 * (spread + float(mean @ (gram @ mean)) - 2.0 * float(mean @ score)) / problem.noise
        gain, value = new - value, new
        rate = min(max(gain, 0.0) / last, 0.999) if 0.0 < last < np.inf else 0.999
        last = max(gain, 1e-300)
        if gain / (1.0 - rate) <= 1e-9:
            break
    root = np.sqrt(variance)
    matrix = gram * root[:, None] * root[None, :] / problem.noise
    np.fill_diagonal(matrix, 1.0)
    spectrum, back = np.linalg.eigvalsh(matrix), np.empty((2, count))
    back[:, order] = mean, shift
    return back[0], value, -0.5 * float(np.sum(np.log(spectrum))) if spectrum[0] > 0.0 else -np.inf, back[1], finite_response(gram, problem.noise, mean, variance, shift)[0]


STARTS, OVERLAP_DRAWS = 8, 256


def summed_evidence(problem: Problem, values: MixtureHyperparameters, held: list | None, further: list | None = None, finite: bool = False) -> tuple[np.ndarray, list, np.ndarray, list]:
    """The bound with its linear response, summed over each block's mean-field solutions: the maximum over weights w of
    sum_c w_c (E_c + C_c + E_qc[log q_c - log sum_d w_d q_d]), whose last term makes solutions that overlap count once. The
    solutions start from ``held`` or, without it, from zero in the records' order, from the ridge posterior, and from zero
    with each of the ``STARTS`` - 2 records of largest evidence of its own visited first, and from the means in ``further``
    (one array per block). Returns the evidence by block, the distinct solutions, the weighted posterior mean, and per block
    1 / sum w^2. ``finite`` takes the response's finite form."""
    log_density = np.ascontiguousarray(class_log_density(problem.prior, values.coefficients))
    log_node_variance = log_scale(problem.prior, values.coefficients)[:, None] + problem.prior.log_variance_grid[None, :]

    def one(block):
        gram, score, span = problem.grams[block], problem.scores[block], problem.spans[block]
        count, squares, variances = score.size, np.diag(gram), np.exp(log_node_variance[span])
        ratio = 1.0 + variances * squares[:, None] / problem.noise
        flat, conditional = log_density[problem.classes[block]] - 0.5 * np.log(ratio), variances / ratio
        natural = np.arange(count)
        if held is None:
            alone = logsumexp(flat + 0.5 * (score[:, None] / problem.noise) ** 2 * conditional, axis=1)
            ridge_mean = solve(gram, score, np.full(count, (1.0 - problem.noise) / problem.class_index.size), problem.noise)[0]
            starts = [(natural, np.zeros(count)), (natural, ridge_mean)]
            starts += [(np.append(first, np.delete(natural, first)), np.zeros(count)) for first in np.argsort(-alone)[: STARTS - 2]]
        else:
            starts = [(natural, mean) for mean in held[block]]
        starts += [(natural, mean) for mean in further[block]] if further is not None else []
        found = []
        for order, start in starts:
            new = solution(problem, block, order, start, log_density, log_node_variance)
            if all(np.max(np.abs(new[3] - kept[3]) * np.sqrt(conditional.max(axis=1))) > 1e-3 for kept in found):
                found.append(new)
        height = np.array([bound + (whole if finite else response if np.isfinite(response) else 0.0) for _mean, bound, response, _shift, whole in found])
        if len(found) == 1:
            return float(height[0]), [found[0][0]], found[0][0], 1.0
        shifts = np.array([part[3] for part in found])
        logs = flat[None] + 0.5 * shifts[:, :, None] ** 2 * conditional[None]
        normalizer = logsumexp(logs, axis=2)
        rng = np.random.default_rng([block, 5])
        moving = np.flatnonzero(np.ptp(shifts, axis=0) * np.sqrt(conditional.max(axis=1)) > 1e-3)
        uniform, normal = rng.random((OVERLAP_DRAWS, count))[:, moving], rng.normal(size=(OVERLAP_DRAWS, count))[:, moving]
        towards = np.empty((len(found), OVERLAP_DRAWS, len(found)))  # log q_d / q_c at the draws from q_c
        for index in range(len(found)):
            below = np.cumsum(np.exp(logs[index, moving] - normalizer[index, moving, None]), axis=1)
            node = np.minimum(np.sum(below[None] < uniform[:, :, None], axis=2), below.shape[1] - 1)
            narrowed = conditional[moving[None, :], node]
            draws = shifts[index, moving] * narrowed + np.sqrt(narrowed) * normal
            towards[index] = draws @ (shifts[:, moving] - shifts[index, moving]).T - np.sum(normalizer[:, moving] - normalizer[index, moving], axis=1)
        log_weights = height - logsumexp(height)
        for _round in range(60):
            apart = -np.mean(logsumexp(log_weights[None, None, :] + towards, axis=2), axis=1)
            total = float(np.exp(log_weights) @ (height + apart))
            log_weights = log_weights + height + apart
            log_weights -= logsumexp(log_weights)
        weights = np.exp(log_weights)
        return total, [part[0] for part in found], weights @ np.array([part[0] for part in found]), 1.0 / float(np.sum(weights**2))

    parts = list(problem.pool.map(one, range(len(problem.grams))))
    return np.array([part[0] for part in parts]), [part[1] for part in parts], np.concatenate([part[2] for part in parts]), [part[3] for part in parts]


def distinct(distance: np.ndarray, bound: np.ndarray) -> list[int]:
    """The solutions left when one within the draws' resolution of a held one is merged into it, the higher bound kept."""
    held: list[int] = []
    for index in range(bound.size):
        same = next((place for place, kept in enumerate(held) if distance[index, kept] <= 1.0 / ORDERS), None)
        if same is None:
            held.append(index)
        elif bound[index] > bound[held[same]]:
            held[same] = index
    return held


def weighed_solutions(problem: Problem, values: MixtureHyperparameters) -> dict:
    """Under one prior: the accuracy of a single mean-field solution and of mixtures over the solutions reached from zero,
    from the ridge posterior and from zero in random orders. "together" weighs whole solutions by exp(bound) over all
    blocks, as the engine does; "by_block" weighs each block's own solutions; "by_block_corrected" adds the linear response
    to each solution's bound. The blocks here are independent, so a block's solutions and their weights do not depend on
    the other blocks'. On a genome they do, across block borders."""
    blocks, count = range(len(problem.grams)), problem.class_index.size
    dense = [solve(gram, score, np.full(score.size, (1.0 - problem.noise) / count), problem.noise)[0] for gram, score in zip(problem.grams, problem.scores)]
    log_density = np.ascontiguousarray(class_log_density(problem.prior, values.coefficients))
    log_node_variance = log_scale(problem.prior, values.coefficients)[:, None] + problem.prior.log_variance_grid[None, :]

    def one(job):
        block, index = job
        size = problem.scores[block].size
        order = np.random.default_rng([block, index]).permutation(size) if index > 1 else np.arange(size)
        return solution(problem, block, order, dense[block] if index == 1 else np.zeros(size), log_density, log_node_variance)

    starts = ORDERS + 2
    solved = list(problem.pool.map(one, [(block, index) for block in blocks for index in range(starts)]))
    solved = [solved[block * starts:(block + 1) * starts] for block in blocks]
    means = [np.array([part[0] for part in block]) for block in solved]
    bound, response = (np.array([[part[place] for part in block] for block in solved]) for place in (1, 2))
    distance = []
    for gram, mean in zip(problem.grams, means):
        inner = mean @ gram @ mean.T / problem.noise
        distance.append(np.diag(inner)[:, None] + np.diag(inner)[None, :] - 2.0 * inner)

    def average(values, kept) -> np.ndarray:
        return np.exp(values[kept] - logsumexp(values[kept]))

    whole = bound.sum(axis=0)
    kept, top = distinct(sum(distance), whole), int(np.argmax(whole))
    share = average(whole, kept)

    def counting(weights) -> float:
        return 1.0 / float(np.sum(np.square(weights)))

    by_block = [distinct(apart, values) for apart, values in zip(distance, bound)]
    corrected = [values + further if np.any(np.isfinite(further[held])) else values for values, further, held in zip(bound, response, by_block)]
    scores = {
        "first": np.concatenate([mean[0] for mean in means]), "best_whole": np.concatenate([mean[top] for mean in means]),
        "together": np.concatenate([share @ mean[kept] for mean in means]),
        "by_block": np.concatenate([average(values, held) @ mean[held] for values, held, mean in zip(bound, by_block, means)]),
        "by_block_corrected": np.concatenate([average(values, held) @ mean[held] for values, held, mean in zip(corrected, by_block, means)]),
    }
    return {
        **{label: {"r2_slope": problem.accuracy(mean), "error_by_block": rounded(problem.errors(mean))} for label, mean in scores.items()},
        "whole_solutions": len(kept), "solutions_by_block": [len(held) for held in by_block], "solutions_that_count": {
            "together": counting(share), **{label: rounded(counting(average(values, held)) for values, held in zip(evidence, by_block))
                                            for label, evidence in (("by_block", bound), ("by_block_corrected", corrected))}},
        "indefinite_solutions": sum(int(np.sum(~np.isfinite(further[held]))) for further, held in zip(response, by_block)),
        "evidence": {
            "first": float(bound[:, 0].sum()), "best_whole": float(whole[top]), "best_by_block": float(bound.max(axis=1).sum()),
            "by_block": float(sum(logsumexp(values[held]) for values, held in zip(bound, by_block))),
            "by_block_corrected": float(sum(logsumexp(values[held]) for values, held in zip(corrected, by_block)))},
    }


def mixtures(problem: Problem, rows: dict) -> dict:
    """``weighed_solutions`` for every prior that an earlier run printed, beside its exact posterior."""
    family, again = SHAPES[rows.get("shape", "one")](problem), ridge(problem)["ridge"]["exact_evidence"]
    if abs(again - rows["ridge"]["exact_evidence"]) > 1e-6 * abs(again):
        return {"NOT_USABLE": f"these are other data: ridge's log evidence is {again:.6f} and was {rows['ridge']['exact_evidence']:.6f}"}
    return {name: {"exact_r2_slope": row["exact_r2_slope"], "single_r2_slope_before": row.get("own_r2_slope"), "exact_evidence": row["exact_evidence"],
                   **weighed_solutions(problem, family.hyperparameters(np.array(row["parameters"])))}
            for name, row in rows.items() if isinstance(row, dict) and "parameters" in row}


def priors_of(problem: Problem, shape: str, evidences) -> list[tuple[str, MixtureHyperparameters]]:
    """The priors that each of ``evidences`` learns, and the true one."""
    family = SHAPES[shape](problem)
    starts = family.starts(np.log((1.0 - problem.noise) / problem.class_index.shape[0]))
    learned = {name: learn(problem, family, name, starts) for name in dict.fromkeys((*evidences, "corrected"))}  # the corrected one's prior is a further start
    rows, optima = {name: row for name, (row, _optimum) in learned.items()}, {name: optimum for name, (_row, optimum) in learned.items() if optimum is not None}
    climbed_again(problem, family, rows, optima)
    return [(name, family.hyperparameters(optima[name])) for name in evidences if name in optima] + [("true_prior", problem.true_density)]


def by_ep(problem: Problem, shape: str, evidences) -> dict:
    """EP's means and evidence under the same priors as ``by_posterior``, region by region in exact algebra (``ep_dense``). Where
    it does not settle, one mean-field solution stands in for the means, and the region is named with its reason."""
    found = {}
    for name, values in priors_of(problem, shape, evidences):
        started = time.time()
        log_density = np.ascontiguousarray(class_log_density(problem.prior, values.coefficients))
        log_node_variance = log_scale(problem.prior, values.coefficients)[:, None] + problem.prior.log_variance_grid[None, :]

        def one(block):
            gram, score = problem.grams[block], problem.scores[block]
            end = ep_dense(gram, score, problem.noise, log_density, problem.classes[block], log_node_variance[problem.spans[block]], most=1_000)
            alone = solution(problem, block, np.arange(score.size), np.zeros(score.size), log_density, log_node_variance)
            return end, alone[0]

        ends = list(problem.pool.map(one, range(len(problem.grams))))
        mean = np.concatenate([end["mean"] if end["settled"] else alone for end, alone in ends])
        alone = np.concatenate([alone for _end, alone in ends])
        found[name] = {
            "ep_r2_slope": problem.accuracy(mean), "one_solution_r2_slope": problem.accuracy(alone), "ep_error_by_block": rounded(problem.errors(mean)),
            "ep_evidence_by_block": rounded(end["log_evidence"] for end, _alone in ends), "largest_gap": max(end["gap"] for end, _alone in ends if end["settled"]) if any(end["settled"] for end, _alone in ends) else None,
            "unsettled": {block: end["reason"] for block, (end, _alone) in enumerate(ends) if not end["settled"]}, "seconds": time.time() - started,
        }
    return found


def by_posterior(problem: Problem, sweeps: int, shape: str, evidences) -> dict:
    """What the posterior's approximation costs, apart from the choice of the prior: one mean-field solution and mixtures of
    them against the exact posterior, under the prior that each of ``evidences`` learns and under the true one."""
    found = {}
    for name, values in priors_of(problem, shape, evidences):
        mean, errors, squares = problem.posterior(values, sweeps, 601)
        found[name] = {"exact_r2_slope": problem.accuracy(mean), "posterior_squares": squares, "exact_error_real_and_claimed": errors, "exact_error_by_block": rounded(problem.errors(mean)),
                       **problem.summary(values), **weighed_solutions(problem, values)}
    return found


def posterior_table(found: dict[tuple, list[dict]]) -> str:
    """Over the traits of each kind and over all: r2 lost by one solution against the exact posterior, and gained by weighing
    each block's own solutions instead of whole ones, with the standard error of the mean and the extremes."""
    def shown(values) -> str:
        values = np.array(values)
        return f"{values.mean():+.4f} ({values.std(ddof=1) / np.sqrt(values.size) if values.size > 1 else np.nan:.4f}), {values.min():+.4f} to {values.max():+.4f}"

    lines, pairs = [], {"exact less one solution": ("exact", "first"), "by block less whole": ("by_block", "together"), "exact less by block": ("exact", "by_block")}
    for prior in [prior for prior in next(iter(found.values()))[0] if all(prior in row for traits in found.values() for row in traits)]:
        everything = {label: [] for label in pairs}
        for kind, traits in found.items():
            r2 = [{label: row[prior][label]["r2_slope"][0] for label in ("first", "together", "by_block")} | {"exact": row[prior]["exact_r2_slope"][0]} for row in traits]
            differences = {label: [row[more] - row[less] for row in r2] for label, (more, less) in pairs.items()}
            for label, values in differences.items():
                everything[label] += values
            lines.append(f"POSTERIORS {kind}, {prior}, {len(traits)} traits: " + "; ".join(f"{label} {shown(values)}" for label, values in differences.items()))
        lines.append(f"POSTERIORS every kind, {prior}: " + "; ".join(f"{label} {shown(values)}" for label, values in everything.items()))
    return "\n".join(lines)


def compact_mixtures(setting, found: dict) -> str:
    if "NOT_USABLE" in found:
        return f"MIXED {setting} NOT USABLE: {found['NOT_USABLE']}"
    lines = [f"MIXED {setting}"]
    for name, row in found.items():
        scores = ", ".join(f"{label} {row[label]['r2_slope'][0]:.4f} {row[label]['r2_slope'][1]:.2f}" for label in ("first", "best_whole", "together", "by_block", "by_block_corrected"))
        lines.append(f"  {name}: r2 {scores}, exact {row['exact_r2_slope'][0]:.4f} {row['exact_r2_slope'][1]:.2f}; {row['indefinite_solutions']} solutions indefinite")
        count = row["solutions_that_count"]
        lines.append(f"    solutions that count, 1 / sum of squared weights: together {count['together']:.2f} of {row['whole_solutions']}; by block, median and range: "
                     + ", ".join(f"{label} {np.median(count[label]):.2f} ({min(count[label]):.2f} to {max(count[label]):.2f})" for label in ("by_block", "by_block_corrected"))
                     + f" of {np.median(row['solutions_by_block']):.0f} ({min(row['solutions_by_block'])} to {max(row['solutions_by_block'])})")
        if "exact_evidence" in row:
            lines.append("    log evidence less the exact one: " + ", ".join(f"{label} {value - row['exact_evidence'][0]:.2f}" for label, value in row["evidence"].items()))
    return "\n".join(lines)


def same_data(rows: dict, earlier: dict) -> None:
    now, then = rows["ridge"]["exact_evidence"], earlier["ridge"]["exact_evidence"]
    if abs(now - then) > 1e-6 * abs(then):
        raise ValueError(f"these are other data than the earlier run's: ridge's log evidence is {now:.6f} and was {then:.6f}")


def learn(problem: Problem, family: LogNormalFamily, name: str, starts) -> tuple[dict, np.ndarray | None]:
    """The prior at the higher of an evidence's optima from ``starts``, with the accuracy of the method's own means there."""
    lower, upper = np.array(family.bounds).T
    started, ends, notes = time.time(), [], []
    for start in starts:
        evidence = Evidence(problem, family, name)
        try:
            end = evidence.maximize(np.clip(start, lower, upper))
            ends.append((evidence.value(end), len(ends), end, evidence.mean, evidence.points.variance.copy(), evidence.indefinite))
            notes.append({"evidence": ends[-1][0], "parameters": end.round(3).tolist(), "priors_without_a_solution": evidence.refused, "of_them_unsettled_sweeps": evidence.unsettled, **({"solutions_that_count": rounded(evidence.counting), "solutions": [len(block) for block in evidence.held]} if name == "modes" else {})})
        except (ArithmeticError, np.linalg.LinAlgError) as error:
            notes.append({"failed": str(error), "priors_without_a_solution": evidence.refused, "of_them_unsettled_sweeps": evidence.unsettled})
    row = {"from_two_starts": notes, "seconds": time.time() - started}
    if not ends:
        return row, None
    own, _order, optimum, mean, variance, indefinite = max(ends)
    claimed = float(variance @ np.concatenate([np.diag(test) for test in problem.tests])) / problem.genetic()
    return row | {**problem.summary(family.hyperparameters(optimum)), "indefinite_pieces": indefinite, "own_evidence": own, "own_r2_slope": problem.accuracy(mean), "own_error_by_block": rounded(problem.errors(mean)),
                  **({} if name == "modes" else {"own_error_real_and_claimed": (float(problem.errors(mean).sum()), claimed), "own_posterior_squares": float(mean @ mean + variance.sum())})}, optimum


def climbed_again(problem: Problem, family: LogNormalFamily, rows: dict, optima: dict[str, np.ndarray], further=()) -> None:
    """From its two starts an arm can end below its evidence's highest optimum, and would then be judged at a prior it does not
    prefer. So each arm's evidence is taken at every other arm's prior and at the ``further`` ones; where it is higher there
    than at the arm's own, the arm climbs again from it, until none moves."""
    for _round in range(4):
        moved = False
        for name in [name for name in optima if name not in ("modes", "ep")]:
            evidence, own, higher = Evidence(problem, family, name), rows[name]["own_evidence"], []
            for place in [*(place for other, place in optima.items() if other != name), *further]:
                try:
                    if evidence.value(place) > own + 1e-3:
                        higher.append(place)
                except (ArithmeticError, np.linalg.LinAlgError):
                    continue
            row, optimum = learn(problem, family, name, higher) if higher else ({}, None)
            if optimum is not None and row["own_evidence"] > own + 1e-3:
                again = [*rows[name].get("climbed_again_by", []), row["own_evidence"] - own]
                rows[name], optima[name], moved = row | {"from_two_starts": rows[name].get("from_two_starts", []) + row["from_two_starts"], "climbed_again_by": again}, optimum, True
        if not moved:
            return


def added(problem: Problem, earlier: dict, sweeps: int, methods) -> dict:
    """An earlier run's rows with those of further ``methods``, which start from its bound's and its corrected bound's priors
    and are compared with the exact optimum it found."""
    same_data(ridge(problem), earlier)
    rows, family = dict(earlier), SHAPES[earlier["shape"]](problem)
    starts, best = [np.array(rows[name]["parameters"]) for name in ("bound", "corrected") if "parameters" in rows.get(name, {})], np.array(rows["exact"]["parameters"])
    for name in (name for name in methods if name not in rows):
        rows[name], optimum = learn(problem, family, name, starts)
        if optimum is not None:
            rows[name] |= {"parameters": optimum.round(3).tolist(), **against_exact(problem, best, optimum, sweeps, family)}
            gain, error = rows[name]["exact_evidence_less_best"]
            if gain > max(NATS_LEFT, 4.0 * error):
                rows["exact"] = {**rows["exact"], "NOT_THE_OPTIMUM": max(gain, rows["exact"].get("NOT_THE_OPTIMUM", 0.0))}
    return rows


def learned_prior(problem: Problem, sweeps: int, newton_steps: int, earlier: dict | None = None, shape: str = "one", methods=("bound", "corrected", "ep"), total_sweeps: int | None = None,
                  learn_noise: bool = False) -> dict:
    """One data set: what each evidence learns, and what that costs against the exact evidence's own optimum. With an
    ``earlier`` run's row the approximations' priors and the exact optimum start from its own, and methods it lacks are learned."""
    if learn_noise and "modes" in methods:
        raise ValueError("the evidence summed over solutions takes the noise as known")
    family = SHAPES[shape](problem, learn_noise)
    lower, upper = np.array(family.bounds).T
    starts = [np.append(start, np.log(0.9)) if learn_noise else start for start in family.starts(np.log((1.0 - problem.noise) / problem.class_index.shape[0]))]
    optima, rows = {}, {"shape": shape, **({"truth": problem.summary(problem.true_density)} if hasattr(problem, "true_density") else {}), "linkage": linkage(problem), **ridge(problem)}
    if earlier is not None:
        same_data(rows, earlier)
        for name in (name for name in methods if name in earlier and "own_evidence" in earlier[name]):
            rows[name] = {key: earlier[name][key] for key in ("from_two_starts", "climbed_again_by", "from_narrow_and_wide", "h2", "enrichment", "evenness", "own_evidence", "own_r2_slope", "own_posterior_squares", "own_error_by_block", "own_error_real_and_claimed", "indefinite_pieces") if key in earlier[name]}
            if "parameters" in earlier[name]:
                optima[name] = np.array(earlier[name]["parameters"])
    for name in (name for name in methods if name not in rows):
        rows[name], optimum = learn(problem, family, name, [optima[other] for other in ("bound", "corrected") if other in optima] if name == "modes" else starts)
        if optimum is not None:
            optima[name] = optimum
    climbed_again(problem, family, rows, optima)
    # The exact optimum, climbed from the corrected bound's or an earlier run's; again from any other prior that turns out higher.
    start, climbs = np.array(earlier["exact"]["parameters"]) if earlier is not None and "parameters" in earlier.get("exact", {}) else optima.get("corrected", optima["bound"]), []
    truth = family.truth(problem.truth, problem.centres) if hasattr(problem, "true_density") and not learn_noise else None
    while True:
        metric = curvature(Evidence(problem, family, "bound"), start)
        current, mean, left = climb(problem, family, start, metric, sweeps, newton_steps, 101 + 50 * len(climbs))
        climbs.append({"from": start.round(3).tolist(), "to": current.round(3).tolist(), "nats_left_and_monte_carlo": left})
        climbed_again(problem, family, rows, optima, [current])
        compared = optima | ({} if truth is None else {"true_prior": np.clip(truth, lower, upper)})
        found = {name: against_exact(problem, current, optimum, sweeps, family) for name, optimum in compared.items()}
        ahead = max(found, key=lambda name: found[name]["exact_evidence_less_best"][0])
        gain, error = found[ahead]["exact_evidence_less_best"]
        if gain <= max(NATS_LEFT, 4.0 * error) or len(climbs) == 4:
            break
        start = compared[ahead]
    best, (promised, noise) = family.hyperparameters(current), left[-1]
    missed = max(promised if promised > max(NATS_LEFT, 4.0 * noise) else 0.0, gain if gain > max(NATS_LEFT, 4.0 * error) else 0.0)
    points, total = problem.points("bound"), problem.exact_evidence(best, total_sweeps or max(100, sweeps // 5), 701)
    points([best])
    _mean, errors, squares = problem.posterior(best, sweeps, 601)
    rows["exact"] = {**problem.summary(best), "error_real_and_claimed": errors, "posterior_squares": squares, "true_squares": float(problem.effects @ problem.effects), "climbs": climbs, "exact_evidence": total, "exact_r2_slope": problem.accuracy(mean), "error_by_block": rounded(problem.errors(mean)),
                     "parameters": current.round(3).tolist(), "bound_there": points.evidence, **response_spectrum(points, best)} | checked(*total, points.evidence)
    if missed:
        rows["exact"]["NOT_THE_OPTIMUM"] = missed
    for name, optimum in compared.items():
        values = family.hyperparameters(optimum)
        points([values])
        change, error = found[name]["exact_evidence_less_best"]
        there = total[0] + change, float(np.hypot(total[1], error))
        rows[name] = rows.get(name, problem.summary(values)) | found[name] | {"exact_evidence": there, "bound_there": points.evidence, "parameters": optimum.round(3).tolist(), **response_spectrum(points, values)} | checked(*there, points.evidence)
    if hasattr(problem, "true_density") and problem.truth != "lognormal":  # the family holds the other truths only nearly
        rows["true_prior"] = rows.get("true_prior", {}) | {"exact_r2_slope": problem.accuracy(problem.exact_slopes(problem.true_density, sweeps, 801)[1])}
    return rows


def curvature(evidence: Evidence, at: np.ndarray, step: float = 0.05) -> np.ndarray:
    """Minus an approximate evidence's second derivatives by differences of its gradient, made positive definite."""
    return definite([(evidence.with_gradient(at + move)[1] - evidence.with_gradient(at - move)[1]) / (2.0 * step) for move in step * np.eye(at.shape[0])])


def definite(second_derivatives) -> np.ndarray:
    values, vectors = np.linalg.eigh(-0.5 * (np.array(second_derivatives) + np.array(second_derivatives).T))
    return (vectors * np.maximum(np.abs(values), 0.01)) @ vectors.T


def bent_metric(metric, move, bend) -> np.ndarray:
    """BFGS's next curvature from the slope's fall ``bend`` along ``move``, with Powell's damping: it stays positive definite
    where the evidence is flat or convex along the step."""
    image = metric @ move
    length, bent = float(move @ image), float(move @ bend)
    if bent < 0.2 * length:
        bend = bend + (0.2 * length - bent) / (length - bent) * (image - bend)
    return metric - np.outer(image, image) / length + np.outer(bend, bend) / float(move @ bend)


def climb(problem: Problem, family: LogNormalFamily, start, metric, sweeps: int, steps: int, seed: int) -> tuple[np.ndarray, np.ndarray, list]:
    """Quasi-Newton on the exact evidence's Monte Carlo gradient: ``metric`` is only the first guess of the curvature, and the
    exact gradients correct it (BFGS with Powell's damping). A step ends at the first bound it meets, and counts only if the
    evidence rises over it, by the mean of the slopes at its two ends; else it is shortened. The climb ends when the gradient
    promises no more than ``NATS_LEFT`` beyond its noise, with the curvature then measured by differences of exact gradients,
    or after ``steps`` gradients. Returns the last point, the exact posterior mean there and, per accepted point, the nats
    that the gradient still promises with their Monte Carlo part."""
    lower, upper = np.array(family.bounds).T
    used = 0

    def slope(parameters):
        nonlocal used
        by_density, mean, by_noise = problem.exact_slopes(family.hyperparameters(parameters), sweeps, seed + used)
        used += 1
        by_chain = np.array([family.gradient(parameters, *part) for part in zip(by_density.sum(axis=0), by_noise.sum(axis=0))])
        return by_chain.mean(axis=0), np.atleast_2d(np.cov(by_chain.T)) / by_chain.shape[0], mean

    current, left, measured = np.clip(start, lower, upper), [], False
    gradient, spread, mean = slope(current)
    while True:
        at_lower, at_upper = current <= lower + 1e-9, current >= upper - 1e-9
        free, move = np.ones(current.shape[0], dtype=bool), gradient
        while True:  # a parameter that would leave its range stays at the bound, and the others' step is taken without it
            free &= ~((at_lower & (move < 0.0)) | (at_upper & (move > 0.0)))
            inverse, move = np.linalg.inv(metric[np.ix_(free, free)]), np.zeros(current.shape[0])
            move[free] = inverse @ gradient[free]
            if not np.any((at_lower & (move < 0.0)) | (at_upper & (move > 0.0))):
                break
        left.append((0.5 * float(gradient[free] @ inverse @ gradient[free]), 0.5 * float(np.trace(inverse @ spread[np.ix_(free, free)]))))
        settled = left[-1][0] <= max(NATS_LEFT, 4.0 * left[-1][1])
        if used >= steps or (settled and measured):
            return current, mean, left
        if settled:
            moves = np.where(current + 0.1 > upper, -0.1, 0.1)
            metric, measured = definite([(slope(current + move * axis)[0] - gradient) / move for move, axis in zip(moves, np.eye(current.shape[0]))]), True
            continue
        room = np.where(move > 0.0, upper - current, current - lower)
        move /= max(1.0, float(np.max(np.abs(move))), float(np.max(np.abs(move[free]) / np.maximum(room[free], 1e-9))))
        measured = False
        while used < steps:
            there, spread_there, mean_there = slope(np.clip(current + move, lower, upper))
            promised, metric = float(gradient @ move), bent_metric(metric, move, gradient - there)
            if promised + float(there @ move) > 0.1 * promised:
                current, gradient, spread, mean = np.clip(current + move, lower, upper), there, spread_there, mean_there
                break
            move = move * np.clip(promised / (promised - float(there @ move)), 0.1, 0.5)


def checked(evidence: float, error: float, bound: float) -> dict:
    """The bound can never lie above the exact evidence: a row where it does, beyond the Monte Carlo error, is not to be used."""
    return {} if bound <= evidence + 4.0 * error + 1e-6 * abs(evidence) else {"NOT_USABLE": f"the exact evidence is {bound - evidence:.3g} below its own lower bound"}


def ridge(problem: Problem) -> dict:
    """One Gaussian variance per class at the optimum of its exact evidence and of its bound, over the null model's; closed
    forms. Where the noise is learned (``degrees`` known) it is part of both, and the evidence is that of y."""
    data, noise = (problem.grams, problem.scores, problem.classes, problem.prior.class_count, problem.square, problem.degrees, problem.pool), np.log(problem.noise)
    limits, constant = (np.log(0.01), np.log(2.0)) if problem.degrees else (noise, noise), 0.5 * problem.degrees * np.log(2.0 * np.pi)
    counts, rows = np.bincount(problem.class_index), {}
    for name, kind in (("ridge", "exact"), ("ridge_bound", "bound")):
        found = fit(kind, np.append(np.log(np.full(counts.size, (1.0 - problem.noise) / counts.sum())), noise), limits, *data)[0]
        variance = np.exp(found[:-1])
        mean = np.concatenate([solve(gram, score, variance[member], float(np.exp(found[-1])))[0] for gram, score, member in zip(problem.grams, problem.scores, problem.classes)])
        rows[name] = {"h2": float(counts @ variance), "enrichment": float(variance[-1] / variance[0]), "exact_evidence": -negative_evidence(found, "exact", *data)[0] - constant, "noise": float(np.exp(found[-1])),
                      "bound": -negative_evidence(found, "bound", *data)[0] - constant, "exact_r2_slope": problem.accuracy(mean)}
        rows[name] |= checked(rows[name]["exact_evidence"], 0.0, rows[name]["bound"])
    return rows


def rounded(values) -> list[float]:
    return [float(f"{value:.4g}") for value in values]


def against_exact(problem: Problem, best, prior, sweeps: int, family: LogNormalFamily | None = None) -> dict:
    """The exact evidence a prior loses against the best one, and the exact posterior mean's accuracy under it; both by block
    too. Both priors are ``family``'s parameters. For one outside the family the integral is taken with 8 and with 16 points."""
    change, error, by_block = problem.evidence_change(best, prior, sweeps // 2, 501, family)
    found = {}
    if family is None:
        coarse, (change, error, by_block) = change, problem.evidence_change(best, prior, sweeps // 2, 551, points=16)
        found["integral_16_less_8_points"] = change - coarse
    mean, errors, squares = problem.posterior(prior if family is None else family.hyperparameters(prior), sweeps, 601)
    return {**found, "error_real_and_claimed": errors, "posterior_squares": squares, "exact_evidence_less_best": (change, error), "less_best_by_block": rounded(by_block), "exact_r2_slope": problem.accuracy(mean), "error_by_block": rounded(problem.errors(mean))}


def engine_prior(problem: Problem, best: MixtureHyperparameters, sweeps: int) -> dict:
    """The engine's own outer loop on the bound, with its nonparametric densities and learned smoothness."""
    started, points = time.time(), problem.points("bound")
    squares = np.concatenate([np.diag(gram) for gram in problem.grams])
    start = initial_hyperparameters(problem.prior, 0.5 * (1.0 - problem.noise) * problem.people / float(squares.sum()))
    (outer,) = fit_hyperparameters(problem.prior, [start], points, BYTES, 0.5 / DRAWS)
    values = outer.hyperparameters
    (_point,) = points([values])
    return {**problem.summary(values), "own_evidence": points.evidence, "own_r2_slope": problem.accuracy(points.mean), "seconds": time.time() - started, "converged": bool(outer.certified), "refusal": outer.refusal,
            "newton_decrement": outer.newton_decrement, "remaining_gain": outer.remaining_gain, "last_gains": [float(gain) for gain in outer.history[-8:]], "steps_and_refused": (outer.iterations, outer.halvings),
            "log_weights": np.round(values.log_smoothing, 1).tolist(), **against_exact(problem, best, values, sweeps)}


def compact(setting, rows: dict) -> str:
    """One data set in a few short lines: per prior the exact evidence lost and its Monte Carlo error, r2 and slope of the exact
    posterior mean and of the method's own, h2, and the smallest eigenvalue of R; with near copies the loss and the exact
    posterior mean's error by their correlation."""
    best = rows["exact"]
    promised, noise = best["climbs"][-1]["nats_left_and_monte_carlo"][-1]
    lines = [f"LINE {setting} shape {rows.get('shape', 'one')}, true h2 {rows['truth']['h2']:.5f}; best: r2 {best['exact_r2_slope'][0]:.4f} slope {best['exact_r2_slope'][1]:.2f} h2 {best['h2']:.5f}, {promised:.3f} nats left (noise {noise:.3f})"
             + (f" NOT THE OPTIMUM by {best['NOT_THE_OPTIMUM']:.2f}: no loss below counts" if "NOT_THE_OPTIMUM" in best else "") + f"; true prior: r2 {rows['true_prior']['exact_r2_slope'][0]:.4f}"
             + (f", less evidence than the best by {-rows['true_prior']['exact_evidence_less_best'][0]:.3f} ({rows['true_prior']['exact_evidence_less_best'][1]:.3f})" if "exact_evidence_less_best" in rows["true_prior"] else "")]
    for name in ("ridge", "bound", "corrected", "modes", "ep"):
        row = rows.get(name, {})
        if "exact_r2_slope" not in row:
            lines.append(f"  {name}: no solution")
            continue
        errors = "".join(f", {label} {row[key][0] / row[key][1]:.2f}" for label, key in (("error over claimed", "error_real_and_claimed"), ("own", "own_error_real_and_claimed")) if key in row)
        lost, error = (best["exact_evidence"][0] - row["exact_evidence"], best["exact_evidence"][1]) if name == "ridge" else (-row["exact_evidence_less_best"][0], row["exact_evidence_less_best"][1])
        own = f", own {row['own_r2_slope'][0]:.4f} {row['own_r2_slope'][1]:.2f}" if "own_r2_slope" in row else ""
        eigenvalue = f", eig {row['smallest_eigenvalue']:.2g}" if "smallest_eigenvalue" in row else ""
        lines.append(f"  {name}: lost {lost:.3f} ({error:.3f}{', inside its error' if abs(lost) < 2.0 * error else ''}), r2 {row['exact_r2_slope'][0]:.4f} {row['exact_r2_slope'][1]:.2f}{own}, h2 {row['h2']:.5f}{errors}{eigenvalue}{' NOT USABLE' if 'NOT_USABLE' in row else ''}")
        if len(setting) > 4 and "less_best_by_block" in row:
            levels = len(COPY_LEVELS)
            lines.append("    by r " + ", ".join(f"{level}: lost {-sum(row['less_best_by_block'][index::levels]):.3f} error {sum(row['error_by_block'][index::levels]) / sum(best['error_by_block'][index::levels]):.3f}x"
                                                   for index, level in enumerate(COPY_LEVELS)))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=["fixed", "solutions", "posterior", "ep", "learned", "again", "add", "mixture", "engine"], required=True)
    parser.add_argument("--results", help="for ``again``, ``add``, ``mixture`` and ``engine``: the log of a ``learned`` run with the same blocks and records")
    parser.add_argument("--people", type=int, nargs="+", default=[100_000, 20_000])
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--records", type=int, default=300)
    parser.add_argument("--heritability", type=float, nargs="+", default=[0.05, 0.3], help="per 100,000 records")
    parser.add_argument("--truth", nargs="+", default=["gaussian", "lognormal", "sparse"])
    parser.add_argument("--shape", choices=list(SHAPES), default="one", help="of the learned densities: one log-normal per class, or two with the structural variants' shifted")
    parser.add_argument("--evidences", nargs="+", default=["bound", "corrected", "ep"], help="of bound, corrected (with its linear response), finite (its form that stays finite where a solution splits), modes (that summed over solutions; after the first two) and ep")
    parser.add_argument("--sweeps", type=int, default=2_000)
    parser.add_argument("--newton-steps", type=int, default=30, help="the most gradients of one climb to the exact optimum")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--mosaic", type=Path, help="a cohort of real haplotypes in mosaic to take the blocks from, instead of the coalescent")
    parser.add_argument("--done", nargs="*", default=[], help="logs whose finished data sets are left out")
    parser.add_argument("--copies", nargs="*", default=[], help="settings with near copies, before all others: seed,people,heritability,truth")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    blocks = mosaic_blocks(arguments.mosaic, arguments.blocks, arguments.records) if arguments.mosaic else simulated_blocks(arguments.blocks, arguments.records, 500 * arguments.records, 1, arguments.workers)
    with threadpool_limits(1), ThreadPoolExecutor(arguments.workers) as pool:
        # Fixed before any result was seen: should time run out, whole seeds and then whole heritabilities are complete.
        settings = [(seed, people, heritability, truth) for seed in arguments.seeds for heritability in arguments.heritability for people in arguments.people for truth in arguments.truth]
        copied = [near_copies(values, COPY_LEVELS[index % len(COPY_LEVELS)], index) for index, values in enumerate(blocks)] if arguments.copies or arguments.results else []
        added = [(int(seed), int(people), float(heritability), truth, "copies") for seed, people, heritability, truth in (text.split(",") for text in arguments.copies)]

        def problem_of(setting):
            seed, people, heritability, truth = setting[:4]
            return Problem(copied if setting[4:] else blocks, people, heritability * arguments.blocks * arguments.records / 1e5, truth, seed, pool)

        def results(path) -> list[dict]:
            with open(path, encoding="utf-8") as log:
                rows = [json.loads(line[len("RESULT "):]) for line in log if line.startswith("RESULT ") and line.endswith("\n")]  # a running job's last line may be unfinished
            kept = [row for row in rows if row["setting"][2] * arguments.blocks * arguments.records < 1e5]
            if len(kept) < len(rows):
                print(f"left out {len(rows) - len(kept)} data sets of a trial with other blocks: no variance is left for the noise at this size", flush=True)
            return kept

        def show(setting, rows) -> None:
            print("RESULT", json.dumps({"setting": setting, **rows}, default=float), flush=True)
            print(compact(setting, rows), flush=True)

        differences = {}

        def spread(setting, rows) -> None:
            """How much the traits of one setting differ in r2, bound less corrected, without saying which is ahead."""
            if "bound" in rows and "corrected" in rows:
                kept = differences.setdefault(setting[1:], [])
                kept.append([rows["bound"][name][0] - rows["corrected"][name][0] for name in ("exact_r2_slope", "own_r2_slope")])
                if len(kept) % 8 == 0:
                    print(f"SPREAD {setting[1:]}: {len(kept)} traits, standard deviation of the difference in r2 {np.round(np.std(kept, axis=0, ddof=1), 5).tolist()} (exact posterior, one solution)", flush=True)

        finished = [tuple(rows["setting"]) for path in arguments.done for rows in results(path)]
        if arguments.results:
            for rows in [rows for rows in results(arguments.results) if tuple(rows["setting"]) not in finished]:
                setting, problem = tuple(rows["setting"]), problem_of(rows["setting"])
                if arguments.part == "again":
                    show(setting, learned_prior(problem, arguments.sweeps, arguments.newton_steps, rows, rows.get("shape", "one"), arguments.evidences))
                elif arguments.part == "add":
                    show(setting, added(problem, rows, arguments.sweeps, arguments.evidences))
                elif arguments.part == "mixture":
                    found = mixtures(problem, rows)
                    print("MIXTURE", json.dumps({"setting": setting, **found}, default=float), flush=True)
                    print(compact_mixtures(setting, found), flush=True)
                else:  # the engine's own loop, on the same data sets
                    found = engine_prior(problem, SHAPES[rows.get("shape", "one")](problem).hyperparameters(np.array(rows["exact"]["parameters"])), arguments.sweeps)
                    print("ENGINE", json.dumps({"setting": setting, "engine": found}, default=float), flush=True)
            return
        by_kind: dict[tuple, list[dict]] = {}
        for setting in [setting for setting in added + settings if setting not in finished]:
            print("\n####", setting, flush=True)
            if arguments.part == "fixed":
                fixed_prior(problem_of(setting), arguments.sweeps, True)
            elif arguments.part == "solutions":
                found = by_solutions(problem_of(setting), arguments.sweeps)
                print("BY_SOLUTIONS", json.dumps({"setting": setting, **found}, default=float), flush=True)
                print(compact_solutions(setting, found), flush=True)
            elif arguments.part == "posterior":
                found = by_posterior(problem_of(setting), arguments.sweeps, arguments.shape, arguments.evidences)
                print("BY_POSTERIOR", json.dumps({"setting": setting, "shape": arguments.shape, **found}, default=float), flush=True)
                print(compact_mixtures(setting, found), flush=True)
                by_kind.setdefault(setting[1:], []).append(found)
                print(posterior_table(by_kind), flush=True)
            elif arguments.part == "ep":
                found = by_ep(problem_of(setting), arguments.shape, arguments.evidences)
                print("BY_EP", json.dumps({"setting": setting, "shape": arguments.shape, **found}, default=float), flush=True)
                for name, row in found.items():
                    print(f"  {name}: r2 and slope of EP {row['ep_r2_slope'][0]:.4f} {row['ep_r2_slope'][1]:.2f}, of one solution {row['one_solution_r2_slope'][0]:.4f} {row['one_solution_r2_slope'][1]:.2f}; EP's log evidence "
                          f"{sum(row['ep_evidence_by_block']):.3f}; {len(row['unsettled'])} regions unsettled; {row['seconds']:.0f} s", flush=True)
            else:
                rows = learned_prior(problem_of(setting), arguments.sweeps, arguments.newton_steps, None, arguments.shape, arguments.evidences)
                show(setting, rows)
                spread(setting, rows)


if __name__ == "__main__":
    main()
