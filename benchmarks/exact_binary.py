"""Does a binary trait's approximate evidence learn the right genetic variance, and what does an error in it do to a person's risk?
Simulated people, a flat intercept, one learned scale v: the exact posterior by Gibbs sampling against two approximations.

- "exact": every person's Polya-Gamma variable is drawn, then every effect's size, then all effects together;
- "bound": the Polya-Gamma (Jaakkola and Jordan) bound, every person's weight tanh(xi / 2) / (2 xi), xi^2 = E eta^2;
- "expected": the likelihood's expectation under the posterior, every person's weight E sigmoid'(eta);
- "package": the package's own ascent, with a dense Gaussian step that learns v itself. The package's binary objective is the bound
  or, in a later version, the expected likelihood; the script runs with either.

The effects' prior is a mixture of N(0, v r_k) with known shares: one size, or many small effects and a few large ones that hold
half of the variance. With one size the approximations' posterior is one Gaussian over all effects, with two sizes it is the
package's mean field, from zero. The slope of each evidence in log v is (E sum beta^2 / r - p) / 2 under its own posterior, so each is known up
to one constant from posteriors on a grid of v. Every arm is then solved once more at the variance it learned, and scored there.

**What the bound must do with one size, unlinked records and small effects.** The score of a record at beta = 0 has variance
n I (1 + n I g / p), I = E sigmoid'(eta) and g the genetic variance on the logit scale, but the bound takes n w for its null
variance, w its mean weight. Its highest evidence is therefore at g' = p / (n w) (I (1 + n I g / p) / w - 1), and at zero where that is negative:
wherever g is below (w - I) p / (n I^2). Left out are terms of order p / n: at zero a score also sees the other records."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Callable, NamedTuple

import numpy as np
from numba import njit
from scipy import linalg
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit, logit
from scipy.stats import rankdata

from sv_pgs import binary_likelihood
from sv_pgs.binary_likelihood import BernoulliSites, bernoulli_ascent, covariate_evidence

NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(40)
WEIGHTS = WEIGHTS / WEIGHTS.sum()
GRID = np.geomspace(0.01, 10.0, 11)  # genetic variances on the logit scale
NOTHING = 1e-8  # the variance at which an arm that learns nothing is scored
NEW_PEOPLE = 20_000
ARMS = ("exact", "package", "bound", "expected")
SHAPES = {"one": (np.array([1.0]), np.array([1.0])), "two": (np.array([0.98, 0.02]), np.array([0.5 / 0.98, 25.0]))}  # shares, sizes r


class Fit(NamedTuple):
    """A posterior at one variance: E sum beta^2 / r and its Monte Carlo error, the mean coefficients with the intercept first,
    the predictor's variance for any design, and, for the sampler, the new people's mean risk."""

    squares: float
    error: float
    coefficients: np.ndarray
    spread: Callable[[np.ndarray], np.ndarray] | None
    risk: np.ndarray | None = None


def bound_weight(second_moment: np.ndarray) -> np.ndarray:
    xi = np.sqrt(np.maximum(second_moment, 1e-12))
    return np.tanh(0.5 * xi) / (2.0 * xi)


def polya_gamma(tilt: np.ndarray, rng, terms: int = 100) -> np.ndarray:
    """PG(1, tilt) as its series of exponentials, the terms after the first ``terms`` by their mean."""
    rates = 2.0 * np.pi**2 * ((np.arange(1, terms + 1) - 0.5) ** 2 + (tilt[:, None] / (2.0 * np.pi)) ** 2)
    size = np.maximum(np.abs(tilt), 1e-6)
    return np.sum(rng.standard_exponential(rates.shape) / rates, axis=1) + np.tanh(0.5 * size) / (2.0 * size) - np.sum(1.0 / rates, axis=1)


def solved(gram: np.ndarray, pull: np.ndarray, variances) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean, covariance, precision's Cholesky factor) of the coefficients, the flat intercept first."""
    precision = gram.copy()
    precision[np.diag_indices(pull.size)] += np.append(0.0, np.broadcast_to(1.0 / np.asarray(variances), pull.size - 1))
    lower = linalg.cholesky(precision, lower=True)
    return linalg.cho_solve((lower, True), pull), linalg.cho_solve((lower, True), np.eye(pull.size)), lower


def joint(design: np.ndarray, weights: np.ndarray, pull: np.ndarray, variance: float) -> Fit:
    mean, covariance, _lower = solved(design.T @ (weights[:, None] * design), design.T @ pull, variance)
    return Fit(float(mean[1:] @ mean[1:] + np.trace(covariance) - covariance[0, 0]), 0.0, mean, lambda columns: np.einsum("ij,ij->i", columns @ covariance, columns))


@njit
def _sweeps(gram, field, log_share, variances, mean, moments, uniform, normal):
    """One sweep that draws every effect's size and value (``uniform`` and ``normal`` given), or, with neither, mean-field sweeps
    until no effect moves. ``moments``: the variance and the expected square over the variances' own; in a draw, the size."""
    count, sizes, drawing = field.size, variances.size, uniform.size > 0
    image, logs, precision = gram @ mean, np.empty(sizes), np.empty(sizes)
    for _sweep in range(1 if drawing else 10_000):
        largest = 0.0
        for index in range(count):
            own = field[index] - image[index] + gram[index, index] * mean[index]
            for size in range(sizes):
                precision[size] = gram[index, index] + 1.0 / variances[size]
                logs[size] = log_share[size] - 0.5 * np.log(variances[size] * precision[size]) + 0.5 * own * own / precision[size]
            share = np.exp(logs - logs.max())
            share /= share.sum()
            if drawing:
                taken, total = 0, share[0]
                while uniform[index] > total and taken < sizes - 1:
                    taken += 1
                    total += share[taken]
                new = own / precision[taken] + normal[index] / np.sqrt(precision[taken])
                moments[index, 0] = taken
            else:
                new, square, scaled = 0.0, 0.0, 0.0
                for size in range(sizes):
                    here = own * own / precision[size] ** 2 + 1.0 / precision[size]
                    new += share[size] * own / precision[size]
                    square += share[size] * here
                    scaled += share[size] * here / variances[size]
                moments[index, 0], moments[index, 1] = square - new * new, scaled
            move = new - mean[index]
            mean[index] = new
            image += gram[index] * move
            largest = max(largest, move * move * gram[index, index])
        if largest < 1e-12:
            return


def profiled(gram: np.ndarray, pull: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The effects' Gram matrix and field once the intercept in the first place is integrated out."""
    return np.ascontiguousarray(gram[1:, 1:] - np.outer(gram[0, 1:], gram[0, 1:]) / gram[0, 0]), pull[1:] - gram[0, 1:] * pull[0] / gram[0, 0]


def mean_field(design: np.ndarray, weights: np.ndarray, pull: np.ndarray, variance: float, shape: str, start: np.ndarray) -> Fit:
    shares, sizes = SHAPES[shape]
    gram, field, moments = design.T @ (weights[:, None] * design), design.T @ pull, np.empty((design.shape[1] - 1, 2))
    centres, mean = gram[0, 1:] / gram[0, 0], start[1:].copy()
    _sweeps(*profiled(gram, field), np.log(shares), variance * sizes, mean, moments, np.empty(0), np.empty(0))
    return Fit(variance * float(moments[:, 1].sum()), 0.0, np.append(field[0] / gram[0, 0] - centres @ mean, mean), lambda columns: (columns[:, 1:] - centres) ** 2 @ moments[:, 0] + 1.0 / gram[0, 0])


def approximate(design: np.ndarray, labels: np.ndarray, variance: float, name: str, shape: str = "one", tolerance: float = 1e-7) -> Fit:
    """The joint fixed point of the posterior and the people's weights."""
    fit = Fit(np.nan, 0.0, np.append(logit(labels.mean()), np.zeros(design.shape[1] - 1)), None)
    centre, spread = np.full(labels.size, fit.coefficients[0]), np.zeros(labels.size)
    for _iteration in range(2_000):
        if name == "bound":
            weights, pull = bound_weight(centre**2 + spread), labels - 0.5
        else:
            chance = expit(centre[:, None] + np.sqrt(spread)[:, None] * NODES)
            weights = (chance * (1.0 - chance)) @ WEIGHTS
            pull = labels - chance @ WEIGHTS + weights * centre
        before, fit = fit, joint(design, weights, pull, variance) if shape == "one" else mean_field(design, weights, pull, variance, shape, fit.coefficients)
        moved = design @ fit.coefficients - centre
        step = 1.0 if name == "bound" else 0.7  # the second is no bound, and a full step can overshoot
        centre, spread = centre + step * moved, spread + step * (fit.spread(design) - spread)
        if abs(fit.squares - before.squares) < tolerance * fit.squares and np.abs(moved).max() < 1e-4:
            return fit
    raise ArithmeticError(f"{name} did not settle at variance {variance:.3g}")


def sampled(design: np.ndarray, labels: np.ndarray, variance: float, draws: int, seed: int, shape: str = "one", new: np.ndarray | None = None) -> Fit:
    """The exact posterior; the first fifth of the draws is left out. Every draw gives the effects' moments given the people's
    variables and the effects' sizes, and every fifth one the ``new`` people's risk under the drawn effects."""
    (shares, sizes), count = SHAPES[shape], design.shape[1] - 1
    rng, predictor, coefficients, pull = np.random.default_rng(seed), np.zeros(labels.size), np.zeros(count + 1), design.T @ (labels - 0.5)
    kept, total, taken, risks = [], np.zeros(count + 1), np.zeros((count, 2)), []
    for draw in range(draws + draws // 4):
        gram = design.T @ (polya_gamma(predictor, rng)[:, None] * design)
        if sizes.size > 1:
            _sweeps(*profiled(gram, pull), np.log(shares), variance * sizes, coefficients[1:].copy(), taken, rng.random(count), rng.normal(size=count))
        size = sizes[taken[:, 0].astype(np.int64)]
        mean, covariance, lower = solved(gram, pull, variance * size)
        coefficients = mean + linalg.solve_triangular(lower, rng.normal(size=count + 1), lower=True, trans="T")
        predictor = design @ coefficients
        if draw >= draws // 4:
            kept.append(float(np.sum((mean[1:] ** 2 + np.diag(covariance)[1:]) / size)))
            total += mean
            if new is not None and draw % 5 == 0:
                risks.append(expit(new @ coefficients))
    parts = np.array([part.mean() for part in np.array_split(np.array(kept), 20)])
    return Fit(float(np.mean(kept)), float(parts.std(ddof=1) / np.sqrt(parts.size)), total / len(kept), None, np.mean(risks, axis=0) if risks else None)


def highest(slopes: np.ndarray) -> tuple[float, float]:
    """(the genetic variance at the evidence's highest point on the grid's range, its height above the lower end); the lower end
    stands for zero."""
    logs = np.log(GRID)
    curve = PchipInterpolator(logs, slopes)
    fine = np.linspace(logs[0], logs[-1], 4_001)
    heights = curve.antiderivative()(fine)
    best = int(np.argmax(heights))
    return (0.0 if best == 0 else float(np.exp(fine[best]))), float(heights[best])


def drawn(prevalence: float, genetic: float, link: float, shape: str, people: int, count: int, seed: int):
    """(design with the intercept, labels, effects, the records' correlation, new people's design, their true risk) of a cohort:
    people are not chosen by their labels."""
    rng = np.random.default_rng([seed, int(1e4 * prevalence), int(100 * genetic), int(100 * link)])
    correlation = link ** np.abs(np.subtract.outer(np.arange(count), np.arange(count))) if link else np.eye(count)
    root = np.linalg.cholesky(correlation).T
    records, effects = rng.normal(size=(people, count)) @ root, rng.normal(size=count)
    shares, sizes = SHAPES[shape]
    if sizes.size > 1:
        effects *= np.sqrt(rng.permutation(np.repeat(sizes, np.round(shares * count).astype(int))))
    effects *= np.sqrt(genetic / (effects @ correlation @ effects))
    law = np.sqrt(genetic) * NODES
    intercept = brentq(lambda at: float(expit(at + law) @ WEIGHTS) - prevalence, -30.0, 30.0)
    labels = (rng.random(people) < expit(intercept + records @ effects)).astype(float)
    new = rng.normal(size=(NEW_PEOPLE, count)) @ root
    return np.column_stack([np.ones(people), records]), labels, effects, correlation, np.column_stack([np.ones(NEW_PEOPLE), new]), expit(intercept + new @ effects)


def package(design: np.ndarray, labels: np.ndarray) -> tuple[float, np.ndarray, Fit]:
    """(learned variance of an effect, the package's mean effects, the posterior at its last sites) by the package's own ascent."""
    count = design.shape[1] - 1
    if hasattr(binary_likelihood, "GaussianPriorStep"):
        ascent = bernoulli_ascent(binary_likelihood.GaussianPriorStep(design[:, 1:], design[:, :1], np.ones(count)), BernoulliSites.start(labels), 1e-4)
        sites, (variance, effects) = ascent.sites, (float(ascent.state.detail["scale"]), ascent.state.detail["effects"])
    else:
        sites, state, _ascent = bernoulli_ascent(lambda sites: learned_step(design, sites), BernoulliSites.start(labels), 1e-4)
        variance, effects = state.detail
    return variance, effects, joint(design, sites.weights, sites.weights * sites.response, variance)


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


def predicted_risk(fit: Fit, design: np.ndarray, labels: np.ndarray, new: np.ndarray) -> np.ndarray:
    """E sigmoid(eta) of new people under a normal predictor, its intercept moved so that the training people's mean risk is
    their prevalence, as the package does."""
    if fit.risk is not None:
        return fit.risk
    centre, spread = design @ fit.coefficients, np.sqrt(fit.spread(design))[:, None] * NODES
    shift = brentq(lambda at: float(np.mean(expit(at + centre[:, None] + spread) @ WEIGHTS)) - labels.mean(), -20.0, 20.0)
    return expit(shift + (new @ fit.coefficients)[:, None] + np.sqrt(fit.spread(new))[:, None] * NODES) @ WEIGHTS


def scores(risk: np.ndarray, truth: np.ndarray, cases: np.ndarray) -> dict[str, float]:
    """AUC; the slope of the logistic regression of the outcome on the predicted logit, taken with every person's true risk for the
    outcome, so without its noise; and the mean predicted and true risk of the tenths with the highest and the lowest prediction."""
    predicted = logit(risk)
    width = predicted.std()
    columns, coefficients = np.column_stack([np.ones(risk.size), (predicted - predicted.mean()) / width]), np.array([logit(truth.mean()), 0.0])
    for _step in range(50):
        chance = expit(columns @ coefficients)
        move = np.linalg.solve(columns.T @ ((chance * (1.0 - chance))[:, None] * columns), columns.T @ (truth - chance))
        coefficients += move
        if np.abs(move).max() < 1e-10:
            break
    order, tenth = np.argsort(risk), risk.size // 10
    area = (rankdata(risk)[cases].sum() - cases.sum() * (cases.sum() + 1) / 2) / (cases.sum() * np.sum(~cases))
    return {"auc": float(area), "slope": float(coefficients[1] / width), "top": float(risk[order[-tenth:]].mean()), "top_true": float(truth[order[-tenth:]].mean()),
            "bottom": float(risk[order[:tenth]].mean()), "bottom_true": float(truth[order[:tenth]].mean())}


def one(people: int, count: int, draws: int, arms, setting) -> dict:
    prevalence, genetic, link, shape, seed = setting
    design, labels, effects, correlation, new, truth = drawn(prevalence, genetic, link, shape, people, count, seed)
    cases = np.random.default_rng([seed, 1]).random(NEW_PEOPLE) < truth
    row = {"setting": setting, "cases": int(labels.sum()), "truth": {"learned": genetic, "r2": 1.0} | scores(truth, truth, cases)}
    predictor = design[:, 1:] @ effects
    offset = brentq(lambda at: float(expit(at + predictor).mean() - labels.mean()), -30.0, 30.0)
    chance = expit(offset + predictor)
    curvature, weight = float(np.mean(chance * (1.0 - chance))), float(np.mean(bound_weight((offset + predictor) ** 2)))
    row["bound_predicted"] = max(0.0, count / (people * weight) * (curvature * (1.0 + people * curvature * genetic / count) / weight - 1.0))
    for name in arms:
        if name == "package":
            if shape != "one":
                continue
            variance, _effects, fit = package(design, labels)
            learned, further = count * variance, {}
        else:
            solve = partial(sampled, draws=draws, shape=shape) if name == "exact" else partial(approximate, name=name, shape=shape)
            fits = [solve(design, labels, value / count, **({"seed": 1_000 * seed + place} if name == "exact" else {})) for place, value in enumerate(GRID)]
            slopes = np.array([0.5 * (fit.squares * count / value - count) for fit, value in zip(fits, GRID)])
            learned, height = highest(slopes)
            further = {"height": height, "slopes": np.round(slopes, 3).tolist(), "errors": np.round([0.5 * fit.error * count / value for fit, value in zip(fits, GRID)], 3).tolist()}
            fit = solve(design, labels, max(learned, NOTHING) / count, **({"seed": 1_000 * seed + 999, "new": new} if name == "exact" else {}))
        mean = fit.coefficients[1:]
        row[name] = {"learned": learned, "r2": float((mean @ correlation @ effects) ** 2 / ((mean @ correlation @ mean) * genetic)), **scores(predicted_risk(fit, design, labels, new), truth, cases), **further}
    return row


def table(rows: list[dict]) -> str:
    """Per setting and arm the mean over traits and its standard error, and how often nothing is learned. Those traits are left
    out of the slope: their predicted logits have almost no width, and one of them would be the whole mean."""
    lines, keys = [], ("learned", "auc", "r2", "slope", "top", "top_true", "bottom", "bottom_true")
    for setting in dict.fromkeys(tuple(row["setting"][:4]) for row in rows):
        traits = [row for row in rows if tuple(row["setting"][:4]) == setting]
        lines.append(f"TABLE prevalence {setting[0]}, true variance {setting[1]}, correlation of neighbours {setting[2]}, {setting[3]} size(s) of effects, {len(traits)} traits, {np.mean([row['cases'] for row in traits]):.0f} cases; "
                     f"predicted for the bound with one size and without LD {np.mean([row['bound_predicted'] for row in traits]):.3f}")
        for name in [name for name in ("truth", *ARMS) if name in traits[0]]:
            values = np.array([[row[name][key] for key in keys] for row in traits])
            something = values[:, 0] >= GRID[0]
            shown = []
            for key, column in zip(keys, values.T):
                column = column[something] if key == "slope" else column
                shown.append("none" if not column.size else f"{column.mean():.4g} ({column.std(ddof=1) / np.sqrt(column.size) if column.size > 1 else np.nan:.2g})")
            lines.append(f"  {name}: learned {shown[0]}, AUC {shown[1]}, r2 {shown[2]}, slope {shown[3]} of {something.sum()} traits; highest tenth predicted {shown[4]} true {shown[5]}; lowest tenth predicted {shown[6]} true {shown[7]}"
                         + f"; less than {GRID[0]:g} learned in {np.sum(~something)}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prevalence", type=float, nargs="+", default=[0.5, 0.3, 0.1, 0.02])
    parser.add_argument("--genetic", type=float, nargs="+", default=[1.0])
    parser.add_argument("--link", type=float, nargs="+", default=[0.0, 0.9])
    parser.add_argument("--shape", nargs="+", default=["one"], choices=list(SHAPES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--people", type=int, default=2_000)
    parser.add_argument("--records", type=int, default=400)
    parser.add_argument("--draws", type=int, default=1_000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    arguments = parser.parse_args()
    settings = [(prevalence, genetic, link, shape, seed) for seed in arguments.seeds for shape in arguments.shape for link in arguments.link for genetic in arguments.genetic for prevalence in arguments.prevalence]
    print("the package's binary objective:", "the bound" if hasattr(binary_likelihood, "GaussianPriorStep") else "the expected likelihood", binary_likelihood.__file__, flush=True)
    work, rows = partial(one, arguments.people, arguments.records, arguments.draws, arguments.arms), []
    for row in (map(work, settings) if arguments.workers == 1 else ProcessPoolExecutor(arguments.workers).map(work, settings)):
        rows.append(row)
        print("BINARY " + json.dumps(row), flush=True)
    print(table(rows), flush=True)


if __name__ == "__main__":
    main()
