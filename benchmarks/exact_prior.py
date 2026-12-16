"""Is the engine's learned prior right? Its posterior approximations and its empirical Bayes against the exact posterior.

Simulated LD blocks of a few hundred records at a chosen number of people, a quantitative trait whose effects follow a known
density with a separate scale for structural variants, and the engine's own prior on its own lattice:

1. With the true density given: posterior means, variances, the score's accuracy and the evidence of the mean-field
   bound and of EP, against Gibbs sampling (``benchmarks.gibbs``).
2. With the density learned, within one log-normal per class (``LogNormalFamily``): the optimum of the bound, of the bound
   with its linear-response term and of EP's evidence, against the exact evidence's optimum by Newton steps on its Monte
   Carlo gradient, and what each optimum loses in exact evidence and in accuracy. Beside them ridge, one variance per
   class, whose evidence is a closed form, and the engine's own outer loop.

    uv run --with msprime python -m benchmarks.exact_prior --part learned --people 100000
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import wishart
from threadpoolctl import threadpool_limits

from benchmarks.block_fit import BYTES, BlockPoints
from benchmarks.exact_blocks import TEST_PEOPLE, mosaic_blocks, simulated_blocks
from benchmarks.exact_gaussian import fit, negative_evidence, solve
from benchmarks.gibbs import log_evidence, sample
from sv_pgs.scale_mixture_ep import (
    MixtureHyperparameters, _data_objective, class_log_density, derived_lattice, fit_hyperparameters, initial_hyperparameters, log_scale, prior_second_moment, scale_mixture_prior,
)

ENRICHMENT = 10.0
LARGE = {"sparse": 0.01, "causal2": 0.02}  # the share of records with a large effect
DRAWS = 100  # the engine's resolution is 1 / (2 DRAWS) nats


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


class Problem:
    """The blocks at one number of people, and one trait drawn on them."""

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

    def _density(self, truth: str, heritability: float, nodes: np.ndarray) -> np.ndarray:
        """(classes x nodes), with a mean variance ``ENRICHMENT`` times larger for structural variants: "gaussian" has one
        variance, "sparse" and "causal2" one for 1% or 2% of the records and e^-9 times it for the rest, "lognormal" a spread of 2 in its log."""
        scale = np.array([1.0, ENRICHMENT])
        base = heritability / float(np.bincount(self.class_index) @ scale)

        def point(log_variance):
            """All mass at one variance: the two nodes around it, weighted to give it as their mean."""
            above = int(np.searchsorted(nodes, log_variance))
            low, high = np.exp(nodes[above - 1]), np.exp(nodes[above])
            share = (np.exp(log_variance) - low) / (high - low)
            return np.where(np.arange(nodes.size) == above, share, np.where(np.arange(nodes.size) == above - 1, 1.0 - share, 0.0))

        rows = []
        for centre in np.log(base * scale):
            if truth == "gaussian":
                rows.append(point(centre))
            elif truth in LARGE:
                share = LARGE[truth]
                large = centre - np.log(share + (1.0 - share) * np.exp(-9.0))
                rows.append(share * point(large) + (1.0 - share) * point(large - 9.0))
            else:
                row = np.exp(-0.5 * ((nodes - centre + 2.0) / 2.0) ** 2)
                rows.append(row / row.sum())
        return np.array(rows)

    def points(self, inference: str) -> BlockPoints:
        return BlockPoints(self.prior, self.grams, self.scores, self.noise, inference, self.pool)

    def exact(self, hyperparameters, sweeps: int, seed: int, chains: int = 4, starts: np.ndarray | None = None):
        """Gibbs on every block and chain: (per block ``Posterior``)."""
        log_density = class_log_density(self.prior, hyperparameters.coefficients)
        variance = np.exp(log_scale(self.prior, hyperparameters.coefficients)[:, None] + self.prior.log_variance_grid[None, :])

        def one(job):
            block, chain = job
            span = self.spans[block]
            return sample(self.grams[block], self.scores[block], self.noise, log_density, self.classes[block], variance[span], sweeps, seed * 100_003 + 1_009 * block + chain, 1,
                          None if starts is None or chain % 2 else starts[None, span])

        jobs = [(block, chain) for block in range(len(self.grams)) for chain in range(chains)]
        found = list(self.pool.map(one, jobs))
        return [[found[block * chains + chain] for chain in range(chains)] for block in range(len(self.grams))]

    def exact_evidence(self, hyperparameters, sweeps: int, seed: int) -> tuple[float, float]:
        log_density = class_log_density(self.prior, hyperparameters.coefficients)
        variance = np.exp(log_scale(self.prior, hyperparameters.coefficients)[:, None] + self.prior.log_variance_grid[None, :])
        found = list(self.pool.map(lambda b: log_evidence(self.grams[b], self.scores[b], self.noise, log_density, self.classes[b], variance[self.spans[b]], sweeps, seed + 7919 * b),
                                   range(len(self.grams))))
        return sum(value for value, _error in found), float(np.sqrt(sum(error**2 for _value, error in found)))

    def exact_slopes(self, values: MixtureHyperparameters, sweeps: int, seed: int, chains: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """d log Z / d log density (blocks x chains x classes x nodes), and the exact posterior mean of every effect."""
        found = self.exact(values, sweeps, seed, chains)
        density = np.exp(class_log_density(self.prior, values.coefficients))
        expected = [np.bincount(kind, minlength=self.prior.class_count)[:, None] * density for kind in self.classes]
        return (np.array([[chain.responsibility[0] - mass for chain in block] for block, mass in zip(found, expected)]),
                np.concatenate([np.mean([chain.mean[0] for chain in block], axis=0) for block in found]))

    def evidence_change(self, start: MixtureHyperparameters, end: MixtureHyperparameters, sweeps: int, seed: int) -> tuple[float, float, np.ndarray]:
        """log Z at ``end`` less that at ``start``, integrated along the straight line between the log densities, its Monte
        Carlo error, and the change by block."""
        move = (self.prior.coefficient_map @ (end.coefficients - start.coefficients)).reshape(self.prior.class_count, -1)
        nodes, weights = np.polynomial.legendre.leggauss(4)
        slopes = []
        for index, node in enumerate(nodes):
            between = MixtureHyperparameters(coefficients=start.coefficients + 0.5 * (node + 1.0) * (end.coefficients - start.coefficients), log_smoothing=start.log_smoothing)
            slopes.append(np.sum(self.exact_slopes(between, sweeps, seed + index)[0] * move, axis=(2, 3)))
        slopes = np.array(slopes)  # nodes x blocks x chains
        by_block, total = 0.5 * np.tensordot(weights, slopes.mean(axis=2), axes=1), slopes.sum(axis=1)
        return float(by_block.sum()), 0.5 * float(np.sqrt(weights**2 @ total.var(axis=1, ddof=1) / total.shape[1])), by_block

    def errors(self, mean) -> np.ndarray:
        """By block, the test people's mean squared error of the genetic value over that value's variance in all blocks."""
        genetic = sum(float(self.effects[span] @ (test @ self.effects[span])) for test, span in zip(self.tests, self.spans))
        moves = [(self.effects[span] - mean[span], test) for test, span in zip(self.tests, self.spans)]
        return np.array([float(move @ (test @ move)) for move, test in moves]) / genetic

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
        return {"h2": float(np.bincount(self.class_index) @ by_class), "enrichment": float(by_class[-1] / by_class[0]),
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

    def __init__(self, problem: Problem) -> None:
        self.prior, self.nodes = problem.prior, problem.prior.log_variance_grid
        spacing = self.nodes[1] - self.nodes[0]
        self.inverse = np.linalg.pinv(self.prior.coefficient_map)
        self.bounds = [(self.nodes[0], self.nodes[-1]), (np.log(0.7 * spacing), np.log(self.nodes[-1] - self.nodes[0]))] * self.prior.class_count

    def hyperparameters(self, parameters) -> MixtureHyperparameters:
        location, width = parameters[0::2, None], np.exp(parameters[1::2, None])
        rows = -0.5 * ((self.nodes[None, :] - location) / width) ** 2
        return MixtureHyperparameters(coefficients=self.inverse @ (rows - rows.mean(axis=1, keepdims=True)).ravel(), log_smoothing=np.full(len(self.prior.smoothing_blocks), np.inf))

    def pull_back(self, parameters, by_density: np.ndarray) -> np.ndarray:
        """The gradient in the parameters from the one in the classes' log densities (classes x nodes)."""
        location, width = parameters[0::2, None], np.exp(parameters[1::2, None])
        distance = (self.nodes[None, :] - location) / width
        return np.column_stack([np.sum(by_density * distance / width, axis=1), np.sum(by_density * distance**2, axis=1)]).ravel()


class Evidence:
    """One approximation's evidence as a function of the family's parameters, warm from the last call."""

    def __init__(self, problem: Problem, family: LogNormalFamily, name: str) -> None:
        self.problem, self.family, self.name = problem, family, name
        self.points, self.calls, self.refused = problem.points("ep" if name == "ep" else "bound"), 0, 0

    def value(self, parameters) -> float:
        self.calls += 1
        values = self.family.hyperparameters(parameters)
        (point,) = self.points([values])
        if point is None:
            raise ArithmeticError(self.points.log[-1])
        self.cavity = point.cavity
        return self.points.evidence + (linear_response(self.points)[0] if self.name == "corrected" else 0.0)

    def with_gradient(self, parameters) -> tuple[float, np.ndarray]:
        value = self.value(parameters)
        if self.name == "corrected":
            step = 0.02
            moves = step * np.eye(parameters.shape[0])
            return value, np.array([self.value(parameters + move) - self.value(parameters - move) for move in moves]) / (2.0 * step)
        gradient = _data_objective(self.family.prior, self.family.hyperparameters(parameters).coefficients, self.cavity, BYTES).gradient
        return value, self.family.pull_back(parameters, gradient[: self.family.prior.density_size].reshape(self.family.prior.class_count, -1))

    def maximize(self, start) -> np.ndarray:
        start_value = self.value(start)  # raises where the start itself has no solution

        def negative(parameters):
            try:
                value, gradient = self.with_gradient(parameters)
            except (ArithmeticError, np.linalg.LinAlgError):  # EP has no solution at this trial prior: the line search turns back
                self.refused += 1
                return -start_value + 1e3, np.zeros(parameters.shape[0])
            return -value, -gradient

        return minimize(negative, start, jac=True, method="L-BFGS-B", bounds=self.family.bounds, options={"ftol": 1e-10, "gtol": 1e-2, "maxiter": 60}).x


def linear_response(points: BlockPoints) -> tuple[float, int]:
    """1/2 (sum log 1/v - log|R|), what the bound leaves out where the posterior is Gaussian, and how many blocks' R are
    not positive definite (they count as nothing)."""
    total, indefinite = 0.0, 0
    omega = points.squares / points.noise
    for sign, value, span in points.blocks(lambda b: (*np.linalg.slogdet(
            points.grams[b] / points.noise + np.diag(1.0 / points.variance[points.spans[b]] - omega[points.spans[b]])), points.spans[b])):
        if sign > 0:
            total -= 0.5 * float(np.sum(np.log(points.variance[span]))) + 0.5 * value
        else:
            indefinite += 1
    return total, indefinite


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


def responses(problem: Problem, rows: dict, sweeps: int) -> dict:
    """For every prior that an earlier run printed: the spectrum of R at the mean-field solution it gives from a cold start,
    and its exact loss and error by block."""
    family, found = LogNormalFamily(problem), {"linkage": linkage(problem)}
    for name, row in rows.items():
        if isinstance(row, dict) and "parameters" in row:
            points, values = problem.points("bound"), family.hyperparameters(np.array(row["parameters"]))
            points([values])
            found[name] = {"bound_again": points.evidence, "bound_there": row.get("bound_there"), **response_spectrum(points, values),
                           **against_exact(problem, family.hyperparameters(np.array(rows["exact"]["parameters"])), values, sweeps)}
    return found


def learned_prior(problem: Problem, sweeps: int, newton_steps: int) -> dict:
    """One data set: what each evidence learns, and what that costs against the exact evidence's own optimum."""
    family = LogNormalFamily(problem)
    lower, upper = np.array(family.bounds).T
    classes = problem.prior.class_count
    centre = np.log(np.full(classes, (1.0 - problem.noise) / problem.class_index.shape[0]))
    # A narrow and a wide start with the same mean variance: an evidence may have an even and a sparse optimum.
    starts = [np.column_stack([centre - 0.5 * width**2, np.full(classes, np.log(width))]).ravel() for width in (1.0, 3.0)]
    optima, rows = {}, {**({"truth": problem.summary(problem.true_density)} if hasattr(problem, "true_density") else {}), "linkage": linkage(problem), **ridge(problem)}
    for name in ("bound", "corrected", "ep"):
        started, ends, notes = time.time(), [], []
        for start in starts:
            evidence = Evidence(problem, family, name)
            try:
                end = evidence.maximize(np.clip(start, lower, upper))
                ends.append((evidence.value(end), len(ends), end, evidence.points.mean.copy()))
                notes.append({"evidence": ends[-1][0], "parameters": end.round(3).tolist(), "priors_without_a_solution": evidence.refused})
            except (ArithmeticError, np.linalg.LinAlgError) as error:
                notes.append({"failed": str(error), "priors_without_a_solution": evidence.refused})
        rows[name] = {"from_narrow_and_wide": notes, "seconds": time.time() - started}
        if ends:
            own, _order, optima[name], mean = max(ends)
            rows[name] |= {**problem.summary(family.hyperparameters(optima[name])), "own_evidence": own, "own_r2_slope": problem.accuracy(mean), "own_error_by_block": rounded(problem.errors(mean))}
    # The exact optimum, climbed from EP's or the bound's; again from any other optimum that turns out higher.
    guide = next(name for name in ("ep", "bound", "corrected") if name in optima)
    try:
        metric = curvature(Evidence(problem, family, guide), optima[guide])
    except (ArithmeticError, np.linalg.LinAlgError):  # EP may have a solution at a prior and none beside it
        metric = curvature(Evidence(problem, family, "bound"), optima[guide])
    start, climbs = optima[guide], []
    while True:
        current, mean, left = climb(problem, family, start, metric, sweeps, newton_steps, 101 + 50 * len(climbs))
        climbs.append({"from": start.round(3).tolist(), "to": current.round(3).tolist(), "nats_left_and_monte_carlo": left})
        best = family.hyperparameters(current)
        found = {name: against_exact(problem, best, family.hyperparameters(optimum), sweeps) for name, optimum in optima.items()}
        ahead = max(found, key=lambda name: found[name]["exact_evidence_less_best"][0])
        gain, error = found[ahead]["exact_evidence_less_best"]
        if gain <= max(0.02, 4.0 * error) or len(climbs) == 3:
            break
        start = optima[ahead]
    points, total = problem.points("bound"), problem.exact_evidence(best, max(100, sweeps // 20), 701)
    points([best])
    rows["exact"] = {**problem.summary(best), "climbs": climbs, "exact_evidence": total, "exact_r2_slope": problem.accuracy(mean), "error_by_block": rounded(problem.errors(mean)),
                     "parameters": current.round(3).tolist(), "bound_there": points.evidence, **response_spectrum(points, best)} | checked(*total, points.evidence)
    for name, optimum in optima.items():
        values = family.hyperparameters(optimum)
        points([values])
        change, error = found[name]["exact_evidence_less_best"]
        there = total[0] + change, float(np.hypot(total[1], error))
        rows[name] |= found[name] | {"exact_evidence": there, "bound_there": points.evidence, "parameters": optimum.round(3).tolist(), **response_spectrum(points, values)} | checked(*there, points.evidence)
    return rows


def curvature(evidence: Evidence, at: np.ndarray, step: float = 0.05) -> np.ndarray:
    """Minus an approximate evidence's second derivatives by differences of its gradient, made positive definite."""
    columns = np.array([(evidence.with_gradient(at + move)[1] - evidence.with_gradient(at - move)[1]) / (2.0 * step) for move in step * np.eye(at.shape[0])])
    values, vectors = np.linalg.eigh(-0.5 * (columns + columns.T))
    return (vectors * np.maximum(np.abs(values), 0.1)) @ vectors.T


def climb(problem: Problem, family: LogNormalFamily, start, metric, sweeps: int, steps: int, seed: int) -> tuple[np.ndarray, np.ndarray, list]:
    """Quasi-Newton on the exact evidence's Monte Carlo gradient: ``metric`` is only the first guess of the curvature, and the
    exact gradients correct it (BFGS). Returns the last point, the exact posterior mean there and, per step, the nats that
    the gradient still promises with their Monte Carlo part."""
    lower, upper = np.array(family.bounds).T
    current, left, last = start, [], None
    for index in range(steps + 1):
        slopes, mean = problem.exact_slopes(family.hyperparameters(current), sweeps * (1 + index), seed + index)
        by_chain = np.array([family.pull_back(current, slope) for slope in slopes.sum(axis=0)])
        gradient = by_chain.mean(axis=0)
        if last is not None:
            move, bend = current - last[0], last[1] - gradient
            if float(move @ bend) > 0.05 * float(move @ metric @ move):
                image = metric @ move
                metric = metric - np.outer(image, image) / float(move @ image) + np.outer(bend, bend) / float(move @ bend)
        free = ~(((current <= lower) & (gradient < 0.0)) | ((current >= upper) & (gradient > 0.0)))
        inverse = np.linalg.inv(metric[np.ix_(free, free)]) if free.any() else np.zeros((0, 0))
        left.append((0.5 * float(gradient[free] @ inverse @ gradient[free]), 0.5 * float(np.trace(inverse @ np.atleast_2d(np.cov(by_chain[:, free].T)))) / by_chain.shape[0] if free.any() else 0.0))
        if index < steps:
            last, move = (current, gradient), np.zeros(current.shape[0])
            move[free] = inverse @ gradient[free]
            current = np.clip(current + np.clip(move, -1.0, 1.0), lower, upper)
    return current, mean, left


def checked(evidence: float, error: float, bound: float) -> dict:
    """The bound can never lie above the exact evidence: a row where it does, beyond the Monte Carlo error, is not to be used."""
    return {} if bound <= evidence + 4.0 * error + 1e-6 * abs(evidence) else {"NOT_USABLE": f"the exact evidence is {bound - evidence:.3g} below its own lower bound"}


def ridge(problem: Problem) -> dict:
    """One Gaussian variance per class at the optimum of its exact evidence and of its bound, over the null model's; closed forms."""
    data, noise = (problem.grams, problem.scores, problem.classes, problem.prior.class_count, 0.0, 0, problem.pool), np.log(problem.noise)
    counts, rows = np.bincount(problem.class_index), {}
    for name, kind in (("ridge", "exact"), ("ridge_bound", "bound")):
        found = fit(kind, np.append(np.log(np.full(counts.size, (1.0 - problem.noise) / counts.sum())), noise), (noise, noise), *data)[0]
        variance = np.exp(found[:-1])
        mean = np.concatenate([solve(gram, score, variance[member], problem.noise)[0] for gram, score, member in zip(problem.grams, problem.scores, problem.classes)])
        rows[name] = {"h2": float(counts @ variance), "enrichment": float(variance[-1] / variance[0]), "exact_evidence": -negative_evidence(found, "exact", *data)[0],
                      "bound": -negative_evidence(found, "bound", *data)[0], "exact_r2_slope": problem.accuracy(mean)}
        rows[name] |= checked(rows[name]["exact_evidence"], 0.0, rows[name]["bound"])
    return rows


def rounded(values) -> list[float]:
    return [float(f"{value:.4g}") for value in values]


def against_exact(problem: Problem, best: MixtureHyperparameters, values: MixtureHyperparameters, sweeps: int) -> dict:
    """The exact evidence a density loses against the exact optimum, and the exact posterior mean's accuracy under it; both by block too."""
    change, error, by_block = problem.evidence_change(best, values, sweeps, 501)
    mean = problem.exact_slopes(values, sweeps, 601)[1]
    return {"exact_evidence_less_best": (change, error), "less_best_by_block": rounded(by_block), "exact_r2_slope": problem.accuracy(mean), "error_by_block": rounded(problem.errors(mean))}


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
    lines = [f"LINE {setting} true h2 {rows['truth']['h2']:.5f}; best: r2 {best['exact_r2_slope'][0]:.4f} slope {best['exact_r2_slope'][1]:.2f} h2 {best['h2']:.5f}"]
    for name in ("ridge", "bound", "corrected", "ep"):
        row = rows[name]
        if "exact_r2_slope" not in row:
            lines.append(f"  {name}: no solution")
            continue
        lost, error = (best["exact_evidence"][0] - row["exact_evidence"], best["exact_evidence"][1]) if name == "ridge" else (-row["exact_evidence_less_best"][0], row["exact_evidence_less_best"][1])
        own = f", own {row['own_r2_slope'][0]:.4f} {row['own_r2_slope'][1]:.2f}" if "own_r2_slope" in row else ""
        eigenvalue = f", eig {row['smallest_eigenvalue']:.2g}" if "smallest_eigenvalue" in row else ""
        lines.append(f"  {name}: lost {lost:.3f} ({error:.3f}), r2 {row['exact_r2_slope'][0]:.4f} {row['exact_r2_slope'][1]:.2f}{own}, h2 {row['h2']:.5f}{eigenvalue}{' NOT USABLE' if 'NOT_USABLE' in row else ''}")
        if len(setting) > 4 and "less_best_by_block" in row:
            levels = len(COPY_LEVELS)
            lines.append("    by r " + ", ".join(f"{level}: lost {-sum(row['less_best_by_block'][index::levels]):.3f} error {sum(row['error_by_block'][index::levels]) / sum(best['error_by_block'][index::levels]):.3f}x"
                                                   for index, level in enumerate(COPY_LEVELS)))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=["fixed", "learned", "response", "engine"], required=True)
    parser.add_argument("--results", help="for ``response`` and ``engine``: the log of a ``learned`` run with the same blocks and records")
    parser.add_argument("--people", type=int, nargs="+", default=[100_000, 20_000])
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--records", type=int, default=300)
    parser.add_argument("--heritability", type=float, nargs="+", default=[0.05, 0.3], help="per 100,000 records")
    parser.add_argument("--truth", nargs="+", default=["gaussian", "lognormal", "sparse"])
    parser.add_argument("--sweeps", type=int, default=2_000)
    parser.add_argument("--newton-steps", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--mosaic", type=Path, help="a cohort of real haplotypes in mosaic to take the blocks from, instead of the coalescent")
    parser.add_argument("--done", help="for ``learned``: a log whose finished data sets are left out")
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

        if arguments.results:
            with open(arguments.results, encoding="utf-8") as log:
                earlier = [json.loads(line[len("RESULT "):]) for line in log if line.startswith("RESULT ")]
            for rows in earlier:
                problem = problem_of(rows["setting"])
                if arguments.part == "response":
                    found = responses(problem, rows, arguments.sweeps)
                else:  # the engine's own loop, on the same data sets
                    found = {"engine": engine_prior(problem, LogNormalFamily(problem).hyperparameters(np.array(rows["exact"]["parameters"])), arguments.sweeps)}
                print(arguments.part.upper(), json.dumps({"setting": rows["setting"], **found}, default=float), flush=True)
            return
        finished = []
        if arguments.done:
            with open(arguments.done, encoding="utf-8") as log:
                finished = [tuple(json.loads(line[len("RESULT "):])["setting"]) for line in log if line.startswith("RESULT ")]
        for setting in [setting for setting in added + settings if setting not in finished]:
            print("\n####", setting, flush=True)
            if arguments.part == "fixed":
                fixed_prior(problem_of(setting), arguments.sweeps, True)
            else:
                rows = learned_prior(problem_of(setting), arguments.sweeps, arguments.newton_steps)
                print("RESULT", json.dumps({"setting": setting, **rows}, default=float), flush=True)
                print(compact(setting, rows), flush=True)


if __name__ == "__main__":
    main()
