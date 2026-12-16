"""Does a binary trait's approximate evidence learn the right genetic variance? Many small effects with one Gaussian prior, simulated
people, a flat intercept: the exact evidence by Gibbs sampling against two Gaussian posteriors of the same dense algebra.

- "bound": the Polya-Gamma (Jaakkola and Jordan) bound, every person's weight tanh(xi / 2) / (2 xi), xi^2 = E eta^2;
- "expected": the likelihood's expectation under the posterior, every person's weight E sigmoid'(eta);
- "package": the package's own ascent, with a dense Gaussian step that learns v itself. The package's binary objective is the bound
  or, in a later version, the expected likelihood; the script runs with either.

The slope of any of these evidences in log v is (E sum beta^2 / v - p) / 2 under its own posterior, so each evidence is known up
to one constant from posteriors on a grid of v. The sampler draws every person's Polya-Gamma variable, then all effects together.

**What the bound must do with unlinked records and small effects.** The score s of a record at beta = 0 has variance n I (1 + n I
g / p), I = E sigmoid'(eta) and g the genetic variance on the logit scale, but the bound takes n w for its null variance, w its mean
weight. Its highest evidence is therefore at g' = p / (n w) (I (1 + n I g / p) / w - 1), and at zero where that is negative:
wherever g is below (w - I) p / (n I^2). Left out are terms of order p / n: at zero a score also sees the other records."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from scipy import linalg
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit
from scipy.stats import rankdata

from sv_pgs import binary_likelihood
from sv_pgs.binary_likelihood import BernoulliSites, bernoulli_ascent, covariate_evidence

NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(40)
WEIGHTS = WEIGHTS / WEIGHTS.sum()
GRID = np.geomspace(0.01, 10.0, 11)  # genetic variances on the logit scale
NEW_PEOPLE = 50_000
ARMS = ("exact", "package", "bound", "expected")


def chance_and_curvature(mean: np.ndarray, variance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    chance = expit(mean[:, None] + np.sqrt(variance)[:, None] * NODES)
    return chance @ WEIGHTS, (chance * (1.0 - chance)) @ WEIGHTS


def bound_weight(second_moment: np.ndarray) -> np.ndarray:
    xi = np.sqrt(np.maximum(second_moment, 1e-12))
    return np.tanh(0.5 * xi) / (2.0 * xi)


def polya_gamma(tilt: np.ndarray, rng, terms: int = 100) -> np.ndarray:
    """PG(1, tilt) as its series of exponentials, the terms after the first ``terms`` by their mean."""
    rates = 2.0 * np.pi**2 * ((np.arange(1, terms + 1) - 0.5) ** 2 + (tilt[:, None] / (2.0 * np.pi)) ** 2)
    size = np.maximum(np.abs(tilt), 1e-6)
    return np.sum(rng.standard_exponential(rates.shape) / rates, axis=1) + np.tanh(0.5 * size) / (2.0 * size) - np.sum(1.0 / rates, axis=1)


def solved(design: np.ndarray, weights: np.ndarray, pull: np.ndarray, variance: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean, covariance, precision's Cholesky factor) of the effects behind the intercept in column 0."""
    precision = design.T @ (weights[:, None] * design)
    precision[np.diag_indices(design.shape[1])] += np.append(0.0, np.full(design.shape[1] - 1, 1.0 / variance))
    lower = linalg.cholesky(precision, lower=True)
    return linalg.cho_solve((lower, True), pull), linalg.cho_solve((lower, True), np.eye(design.shape[1])), lower


def approximate(design: np.ndarray, labels: np.ndarray, variance: float, name: str, tolerance: float = 1e-7) -> tuple[float, np.ndarray]:
    """(E sum beta^2, mean effects) at the joint fixed point of the Gaussian posterior and the people's weights."""
    prevalence = labels.mean()
    centre, spread, taken = np.full(labels.size, np.log(prevalence / (1.0 - prevalence))), np.zeros(labels.size), None
    for _iteration in range(1_000):
        if name == "bound":
            weights, pull = bound_weight(centre**2 + spread), labels - 0.5
        else:
            chance, weights = chance_and_curvature(centre, spread)
            pull = labels - chance + weights * centre
        mean, covariance, _lower = solved(design, weights, design.T @ pull, variance)
        moved = design @ mean - centre
        shrunk = np.einsum("ij,ij->i", design @ covariance, design) - spread
        step = 1.0 if name == "bound" else 0.7  # the second is no bound, and a full step can overshoot
        centre, spread = centre + step * moved, spread + step * shrunk
        squares = float(mean[1:] @ mean[1:] + np.trace(covariance) - covariance[0, 0])
        if taken is not None and abs(squares - taken) < tolerance * squares and np.abs(moved).max() < 1e-4:
            return squares, mean[1:]
        taken = squares
    raise ArithmeticError(f"{name} did not settle at variance {variance:.3g}")


def sampled(design: np.ndarray, labels: np.ndarray, variance: float, draws: int, seed: int) -> tuple[float, float, np.ndarray]:
    """(E sum beta^2, its Monte Carlo error, mean effects) of the exact posterior; the first fifth of the draws is left out. Every
    draw gives the effects' moments given the people's variables, not the effects themselves."""
    rng, predictor, kept, total = np.random.default_rng(seed), np.zeros(labels.size), [], np.zeros(design.shape[1])
    pull = design.T @ (labels - 0.5)
    for draw in range(draws + draws // 4):
        mean, covariance, lower = solved(design, polya_gamma(predictor, rng), pull, variance)
        predictor = design @ (mean + linalg.solve_triangular(lower, rng.normal(size=mean.size), lower=True, trans="T"))
        if draw >= draws // 4:
            kept.append(float(mean[1:] @ mean[1:] + np.trace(covariance) - covariance[0, 0]))
            total += mean
    parts = np.array([part.mean() for part in np.array_split(np.array(kept), 20)])
    return float(np.mean(kept)), float(parts.std(ddof=1) / np.sqrt(parts.size)), total[1:] / len(kept)


def highest(slopes: np.ndarray) -> tuple[float, float]:
    """(the genetic variance at the evidence's highest point on the grid's range, its height above the lower end); the lower end
    stands for zero."""
    logs = np.log(GRID)
    curve = PchipInterpolator(logs, slopes)
    fine = np.linspace(logs[0], logs[-1], 4_001)
    heights = curve.antiderivative()(fine)
    best = int(np.argmax(heights))
    return (0.0 if best == 0 else float(np.exp(fine[best]))), float(heights[best])


def drawn(prevalence: float, genetic: float, link: float, people: int, count: int, seed: int):
    """(design with the intercept, labels, effects, the records' correlation) of a cohort: people are not chosen by their labels."""
    rng = np.random.default_rng([seed, int(1e4 * prevalence), int(100 * genetic), int(100 * link)])
    correlation = link ** np.abs(np.subtract.outer(np.arange(count), np.arange(count))) if link else np.eye(count)
    records = rng.normal(size=(people, count)) @ np.linalg.cholesky(correlation).T
    effects = rng.normal(size=count)
    effects *= np.sqrt(genetic / (effects @ correlation @ effects))
    law = np.sqrt(genetic) * NODES
    intercept = brentq(lambda at: float(expit(at + law) @ WEIGHTS) - prevalence, -30.0, 30.0)
    labels = (rng.random(people) < expit(intercept + records @ effects)).astype(float)
    new = rng.normal(size=(NEW_PEOPLE, count)) @ np.linalg.cholesky(correlation).T
    return np.column_stack([np.ones(people), records]), labels, effects, correlation, new, rng.random(NEW_PEOPLE) < expit(intercept + new @ effects)


def package(design: np.ndarray, labels: np.ndarray) -> tuple[float, np.ndarray]:
    """(learned variance of an effect, mean effects) by the package's own ascent."""
    count = design.shape[1] - 1
    if hasattr(binary_likelihood, "GaussianPriorStep"):
        detail = bernoulli_ascent(binary_likelihood.GaussianPriorStep(design[:, 1:], design[:, :1], np.ones(count)), BernoulliSites.start(labels), 1e-4).state.detail
        return float(detail["scale"]), detail["effects"]
    _sites, state, _ascent = bernoulli_ascent(lambda sites: learned_step(design, sites), BernoulliSites.start(labels), 1e-4)
    return state.detail


def learned_step(design: np.ndarray, sites: BernoulliSites) -> binary_likelihood.GaussianStep:
    """The weighted Gaussian solve at fixed sites, with the effects' common variance at its marginal likelihood's maximum."""
    root = np.sqrt(sites.weights)
    unit = root / np.linalg.norm(root)
    target, columns = root * sites.response, root[:, None] * design[:, 1:]
    target, columns = target - unit * (unit @ target), columns - np.outer(unit, unit @ columns)
    values, vectors = np.linalg.eigh(columns.T @ columns)
    values, field, square = np.maximum(values, 0.0), vectors.T @ (columns.T @ target), float(target @ target)

    def negative(log_variance: float) -> float:
        inflated = 1.0 + np.exp(log_variance) * values
        return 0.5 * float(np.sum(np.log(inflated)) - np.sum(np.exp(log_variance) * field**2 / inflated) + square)

    variance = float(np.exp(minimize_scalar(negative, bounds=(np.log(1e-8 / values[-1]), np.log(1e8 / values[-1])), method="bounded", options={"xatol": 1e-9}).x))
    shrunk = variance / (1.0 + variance * values)
    effects = vectors @ (shrunk * field)
    mean = sites.response - (target - columns @ effects) / root
    spread = ((columns @ vectors) ** 2 @ shrunk + unit**2) / sites.weights
    return binary_likelihood.GaussianStep(mean, spread, -negative(np.log(variance)) + covariate_evidence(sites.weights, design[:, :1]), 1e-9 * (1.0 + square), (variance, effects))


def discrimination(score: np.ndarray, cases: np.ndarray) -> float:
    """AUC; a score that is the same for everybody has one half."""
    return float((rankdata(score)[cases].sum() - cases.sum() * (cases.sum() + 1) / 2) / (cases.sum() * np.sum(~cases)))


def accuracy(mean: np.ndarray, effects: np.ndarray, correlation: np.ndarray, genetic: float) -> dict[str, float]:
    """r2 with the genetic value on the logit scale and that value's slope on the score; no score has neither."""
    own, cross = float(mean @ correlation @ mean), float(mean @ correlation @ effects)
    return {"r2": cross**2 / (own * genetic), "slope": cross / own} if own > 0.0 else {"r2": 0.0, "slope": float("nan")}


def one(people: int, count: int, draws: int, arms, setting) -> dict:
    prevalence, genetic, link, seed = setting
    design, labels, effects, correlation, new, new_cases = drawn(prevalence, genetic, link, people, count, seed)
    row = {"setting": setting, "cases": int(labels.sum())}
    predictor = design[:, 1:] @ effects
    offset = brentq(lambda at: float(expit(at + predictor).mean() - labels.mean()), -30.0, 30.0)
    chance = expit(offset + predictor)
    curvature, weight = float(np.mean(chance * (1.0 - chance))), float(np.mean(bound_weight((offset + predictor) ** 2)))
    row["bound_predicted"] = max(0.0, count / (people * weight) * (curvature * (1.0 + people * curvature * genetic / count) / weight - 1.0))
    row["auc_of_the_truth"] = discrimination(new @ effects, new_cases)
    if "package" in arms:
        variance, fitted = package(design, labels)
        row["package"] = {"learned": count * variance, "auc": discrimination(new @ fitted, new_cases), **accuracy(fitted, effects, correlation, genetic)}
    for name in [name for name in arms if name != "package"]:
        slopes, errors, means = [], [], []
        for place, value in enumerate(GRID):
            variance = value / count
            if name == "exact":
                squares, error, mean = sampled(design, labels, variance, draws, 1_000 * seed + place)
            else:
                (squares, mean), error = approximate(design, labels, variance, name), 0.0
            slopes.append(0.5 * (squares / variance - count))
            errors.append(0.5 * error / variance)
            means.append(mean)
        learned, height = highest(np.array(slopes))
        below = min(int(np.searchsorted(GRID, max(learned, GRID[0]), side="right")) - 1, GRID.size - 2)
        share = np.log(max(learned, GRID[0]) / GRID[below]) / np.log(GRID[1] / GRID[0])
        mean = (1.0 - share) * means[below] + share * means[below + 1]  # at the lower end's where nothing is learned: the order of people as the variance goes to zero
        row[name] = {"learned": learned, "height": height, "slopes": np.round(slopes, 3).tolist(), "errors": np.round(errors, 3).tolist(),
                     "auc": discrimination(new @ mean, new_cases), **accuracy(mean, effects, correlation, genetic)}
    return row


def table(rows: list[dict]) -> str:
    """Per setting the learned genetic variance, AUC and r2: mean and standard error over traits, and how often nothing is learned."""
    lines = []
    for setting in dict.fromkeys(row["setting"][:3] for row in rows):
        traits = [row for row in rows if row["setting"][:3] == setting]
        lines.append(f"TABLE prevalence {setting[0]}, true variance {setting[1]}, correlation of neighbours {setting[2]}, {len(traits)} traits, {np.mean([row['cases'] for row in traits]):.0f} cases; "
                     f"predicted for the bound without LD {np.mean([row['bound_predicted'] for row in traits]):.3f}; AUC of the true effects {np.mean([row['auc_of_the_truth'] for row in traits]):.3f}")
        for name in [name for name in ARMS if name in traits[0]]:
            values = np.array([[row[name][key] for key in ("learned", "auc", "r2")] for row in traits])
            error = values.std(axis=0, ddof=1) / np.sqrt(len(traits)) if len(traits) > 1 else np.full(3, np.nan)
            lines.append(f"  {name}: " + ", ".join(f"{label} {mean:.3f} ({spread:.3f})" for label, mean, spread in zip(("learned", "AUC", "r2"), values.mean(axis=0), error))
                         + f"; less than {GRID[0]:g} learned in {np.sum(values[:, 0] < GRID[0])}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prevalence", type=float, nargs="+", default=[0.5, 0.3, 0.1, 0.02])
    parser.add_argument("--genetic", type=float, nargs="+", default=[1.0])
    parser.add_argument("--link", type=float, nargs="+", default=[0.0, 0.9])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--people", type=int, default=2_000)
    parser.add_argument("--records", type=int, default=400)
    parser.add_argument("--draws", type=int, default=1_000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    arguments = parser.parse_args()
    settings = [(prevalence, genetic, link, seed) for seed in arguments.seeds for link in arguments.link for genetic in arguments.genetic for prevalence in arguments.prevalence]
    print("the package's binary objective:", binary_likelihood.__file__, "the bound" if hasattr(binary_likelihood, "GaussianPriorStep") else "the expected likelihood", flush=True)
    work, rows = partial(one, arguments.people, arguments.records, arguments.draws, arguments.arms), []
    if arguments.workers == 1:
        done = map(work, settings)
    else:
        pool = ProcessPoolExecutor(arguments.workers)
        done = pool.map(work, settings)
    for row in done:
        rows.append(row)
        print("BINARY " + json.dumps(row), flush=True)
    print(table(rows), flush=True)


if __name__ == "__main__":
    main()
