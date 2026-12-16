"""Is the engine's learned prior right? Its posterior approximations and its empirical Bayes against the exact posterior.

Simulated LD blocks of about 1,000 records at a chosen number of people, a quantitative trait whose effects follow a known
density with a separate scale for structural variants, and the engine's own prior on its own lattice:

1. With the true density given: posterior means, variances, the score's accuracy and the evidence of the mean-field
   bound and of EP, against Gibbs sampling (``benchmarks.gibbs``).
2. With the density learned (``fit_hyperparameters``): the gradient of the exact evidence at each optimum, the exact
   optimum by Newton steps on that gradient, and what each says about the heritability and the classes.

    uv run --with msprime python -m benchmarks.exact_prior --people 100000 --heritability 0.007 --truth sparse
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.block_fit import BYTES, BlockPoints
from benchmarks.exact_blocks import TEST_PEOPLE, simulated_blocks
from benchmarks.gibbs import log_evidence, sample
from sv_pgs.empirical_bayes import _edge_basis, _state, fit_hyperparameters
from sv_pgs.scale_mixture_ep import MixtureHyperparameters, class_log_density, derived_lattice, initial_hyperparameters, log_scale, prior_second_moment, scale_mixture_prior

ENRICHMENT = 10.0
DRAWS = 100  # the engine's resolution is 1 / (2 DRAWS) nats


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
        squares = np.concatenate([np.diag(gram) for gram in self.grams])
        count = squares.shape[0]
        # The engine's lattice depends on the trait, so a first trait of equal effects sets it, and the trait's effects are
        # then drawn from the lattice density itself: the prior given to every method is exactly the true one.
        self._draw(np.sqrt(np.full(count, heritability / count)) * rng.normal(size=count), rng)
        nodes, floor, top = derived_lattice(squares / self.noise, np.concatenate(self.scores) / self.noise, np.zeros(count), 0.5 / DRAWS)
        self.prior = scale_mixture_prior(class_index=self.class_index, log_variance_offset=np.zeros(count), annotation_design=np.zeros((count, 0)), annotation_groups=(),
                                         nodes=nodes, floor=floor, top=top)
        density = self._density(truth, heritability, nodes)
        rows = np.log(density + 1e-300) - np.log(density + 1e-300).mean(axis=1, keepdims=True)
        self.true_density = MixtureHyperparameters(
            coefficients=np.linalg.lstsq(self.prior.coefficient_map, rows.ravel(), rcond=None)[0], log_smoothing=np.full(len(self.prior.smoothing_blocks), np.inf),
        )
        drawn = np.array([rng.choice(nodes.size, p=density[kind]) for kind in self.class_index])
        self._draw(np.exp(0.5 * nodes[drawn]) * rng.normal(size=count), rng)
        print(f"lattice of {nodes.size} nodes from {nodes[0]:.1f} to {nodes[-1]:.1f}, kernels from {floor:.1f} to {top:.1f}; {count} records, {int(self.class_index.sum())} structural", flush=True)

    def _draw(self, effects, rng) -> None:
        self.effects, self.scores = effects, []
        for gram, span in zip(self.grams, self.spans):
            values, vectors = np.linalg.eigh(gram)
            self.scores.append(gram @ effects[span] + np.sqrt(self.noise) * (vectors @ (np.sqrt(np.maximum(values, 0.0)) * rng.normal(size=values.shape[0]))))

    def _density(self, truth: str, heritability: float, nodes: np.ndarray) -> np.ndarray:
        """(classes x nodes), with a mean variance ``ENRICHMENT`` times larger for structural variants: "gaussian" has one
        variance, "sparse" one for 1% of the records and e^-9 times it for the rest, "lognormal" a spread of 2 in its log."""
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
            elif truth == "sparse":
                large = centre - np.log(0.01 + 0.99 * np.exp(-9.0))
                rows.append(0.01 * point(large) + 0.99 * point(large - 9.0))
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

    def exact_gradient(self, hyperparameters, sweeps: int, seed: int, chains: int = 4, starts=None) -> tuple[np.ndarray, np.ndarray]:
        """d log Z / dx less the penalty's, per chain (chains x coefficients), and the posterior means (chains x records)."""
        found = self.exact(hyperparameters, sweeps, seed, chains, starts)
        density = np.exp(class_log_density(self.prior, hyperparameters.coefficients))
        sizes = np.bincount(self.class_index)
        rows = []
        for chain in range(chains):
            by_class = sum(block[chain].responsibility[0] for block in found) - sizes[:, None] * density
            slopes = np.concatenate([block[chain].slope[0] for block in found])
            rows.append(self.prior.coefficient_map.T @ np.concatenate([by_class.ravel(), self.prior.scale_design.T @ slopes]))
        pull = np.zeros(self.prior.coefficient_size)
        for block, weight in zip(self.prior.smoothing_blocks, hyperparameters.log_smoothing):
            if np.isfinite(weight):
                pull[block.coordinates] += np.exp(weight) * block.factor.T @ (block.factor @ hyperparameters.coefficients[block.coordinates])
        return np.array(rows) - pull, np.array([np.concatenate([block[chain].mean[0] for block in found]) for chain in range(chains)])

    def accuracy(self, mean) -> str:
        cross = own = genetic = 0.0
        for test, span in zip(self.tests, self.spans):
            image = test @ self.effects[span]
            cross += float(mean[span] @ image)
            own += float(mean[span] @ (test @ mean[span]))
            genetic += float(self.effects[span] @ image)
        return f"r2 with the genetic value {cross**2 / max(own * genetic, 1e-300):.4f}, slope {cross / max(own, 1e-300):.3f}"

    def shares(self, hyperparameters) -> str:
        moments = prior_second_moment(self.prior, hyperparameters)
        by_class = np.bincount(self.class_index, weights=moments)
        sizes = np.bincount(self.class_index)
        return f"h2 {by_class.sum():.5f}, structural variance per record over small variants' {by_class[1] / sizes[1] / (by_class[0] / sizes[0]):.3g}"


def fixed_prior(problem: Problem, sweeps: int, with_evidence: bool) -> None:
    values = problem.true_density
    print("== the true density given:", problem.shares(values), flush=True)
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
            omega = points.squares / points.noise
            response = [np.linalg.slogdet(gram / points.noise + np.diag(1.0 / points.variance[span] - omega[span])) for gram, span in zip(points.grams, points.spans)]
            corrected = points.evidence - 0.5 * float(np.sum(np.log(points.variance))) - 0.5 * sum(value for _sign, value in response)
            line += f", with the linear response {corrected:.3f} ({sum(sign <= 0 for sign, _value in response)} blocks indefinite)"
        fields[inference] = points
        print(line, f"after {points.iterations} iterations, {time.time() - started:.0f} s;", problem.accuracy(points.mean), flush=True)
    found = problem.exact(values, sweeps, 1, starts=fields["bound"].mean)
    means = np.concatenate([np.stack([chain.mean[0] for chain in block], axis=1) for block in found])
    second = np.concatenate([np.stack([chain.second[0] for chain in block], axis=1) for block in found])
    mean = means.mean(axis=1)
    variance = second.mean(axis=1) - mean**2
    monte_carlo = means.var(axis=1, ddof=1) / means.shape[1]
    print(f"exact after {time.time() - started:.0f} s: Monte Carlo error of a mean, in posterior SDs, median {np.sqrt(np.median(monte_carlo / variance)):.3g}, largest "
          f"{np.sqrt(np.max(monte_carlo / variance)):.3g};", problem.accuracy(mean), flush=True)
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
        value, error = problem.exact_evidence(values, max(200, sweeps // 10), 2)
        print(f"exact evidence {value:.3f} +- {error:.3f} over the null model's; {', '.join(f'{name} {points.evidence:.3f}' for name, points in fields.items())}; {time.time() - started:.0f} s", flush=True)


def learned_prior(problem: Problem, sweeps: int, newton_steps: int) -> None:
    fits = {}
    squares = np.concatenate([np.diag(gram) for gram in problem.grams])
    start = initial_hyperparameters(problem.prior, 0.5 * (1.0 - problem.noise) * problem.people / float(squares.sum()))
    for inference in ("bound", "ep"):
        started, points = time.time(), problem.points(inference)
        (outer,) = fit_hyperparameters(problem.prior, [start], points, BYTES, 0.5 / DRAWS)
        fits[inference] = points, outer
        print(f"== {inference} learned in {time.time() - started:.0f} s, {points.iterations} iterations, {'converged' if outer.certified else outer.refusal}: "
              f"{problem.shares(outer.hyperparameters)}; {problem.accuracy(points.mean)}; log weights {np.round(outer.hyperparameters.log_smoothing, 1)}", flush=True)
    for name, (_points, outer) in fits.items():
        toward_exact(problem, name, outer.hyperparameters, sweeps, newton_steps)


def toward_exact(problem: Problem, name: str, values: MixtureHyperparameters, sweeps: int, newton_steps: int) -> None:
    """The exact evidence's gradient at a fitted optimum, under its own penalty weights, and Newton steps on it to the exact
    optimum. EP's curvature there is the metric: it only sets the steps' length and the unit of what is left (nats)."""
    points = problem.points("ep")
    (point,) = points([values])
    if point is None:
        print(f"{name}: no EP fixed point at its optimum: {points.log}", flush=True)
        return
    basis = _edge_basis(problem.prior, np.isinf(values.log_smoothing))
    curvature = _state(problem.prior, values, point, BYTES, 0.5 / DRAWS).curvature.on(basis)
    for block, weight in zip(problem.prior.smoothing_blocks, values.log_smoothing):
        if np.isfinite(weight):
            rows = np.exp(0.5 * weight) * block.factor @ basis[block.coordinates]
            curvature += rows.T @ rows
    eigenvalues, vectors = np.linalg.eigh(curvature)
    kept = eigenvalues > 1e-8 * eigenvalues[-1]
    inverse = (vectors[:, kept] / eigenvalues[kept]) @ vectors[:, kept].T
    print(f"== from the {name} optimum: {basis.shape[1]} free coefficients, {int(np.sum(~kept))} of them without curvature", flush=True)
    current = values
    for step in range(newton_steps + 1):
        started = time.time()
        rows, means = problem.exact_gradient(current, sweeps * 2 ** min(step, 2), 101 + step)
        projected = rows @ basis
        centre = projected.mean(axis=0)
        gain = 0.5 * float(centre @ inverse @ centre)
        noise = 0.5 * float(np.trace(inverse @ np.cov(projected.T))) / rows.shape[0]
        print(f"exact evidence left after {step} Newton steps: {gain:.3g} nats, of which Monte Carlo {noise:.2g}; {problem.shares(current)}; "
              f"exact posterior mean there: {problem.accuracy(means.mean(axis=0))} ({time.time() - started:.0f} s)", flush=True)
        current = MixtureHyperparameters(coefficients=current.coefficients + basis @ (inverse @ centre), log_smoothing=current.log_smoothing)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--people", type=int, nargs="+", default=[100_000])
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--records", type=int, default=1_000)
    parser.add_argument("--genome-heritability", type=float, nargs="+", default=[0.007, 0.05], help="per 100 blocks (100,000 records), as a chromosome would carry")
    parser.add_argument("--truth", nargs="+", default=["lognormal", "sparse"])
    parser.add_argument("--sweeps", type=int, default=4_000)
    parser.add_argument("--newton-steps", type=int, default=3)
    parser.add_argument("--evidence", action="store_true")
    parser.add_argument("--fixed-only", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    blocks = simulated_blocks(arguments.blocks, arguments.records, 500 * arguments.records, 1, arguments.workers)
    with threadpool_limits(1), ThreadPoolExecutor(arguments.workers) as pool:
        for people in arguments.people:
            for heritability in arguments.genome_heritability:
                for truth in arguments.truth:
                    print(f"\n#### {people} people, h2 {heritability} per 100,000 records, {truth} effects, seed {arguments.seed}", flush=True)
                    problem = Problem(blocks, people, heritability * arguments.blocks * arguments.records / 1e5, truth, arguments.seed, pool)
                    fixed_prior(problem, arguments.sweeps, arguments.evidence)
                    if not arguments.fixed_only:
                        learned_prior(problem, arguments.sweeps, arguments.newton_steps)


if __name__ == "__main__":
    main()
