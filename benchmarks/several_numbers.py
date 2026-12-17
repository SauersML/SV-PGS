"""Can a fit learn a number for each of twenty annotations at once, when most of them say nothing?

    python benchmarks/several_numbers.py fit OUT.tsv FIRST LAST WORKERS
    python benchmarks/several_numbers.py table OUT.tsv...

Without the package, as in ``one_number.py``: every record has a normal effect, whose log variance per allele is one level plus the sum of g_k z_jk
over twenty annotations, ten of them 0/1 (true for 5 to 50 % of the records) and ten normal with variance 1. None, one or three of them matter: a
0/1 one makes the variance four times as large, a normal one twice as large per standard deviation. The variance per allele does not depend on
the frequency, and structural variants are like the rest, so with none that matters the model without annotations is the true one.

Every g_k ~ N(0, width^2), with one width for all. Either the width is given, or it is learned: the six widths count by their evidence, all equally
likely beforehand, so that the data on twenty annotations say together how much annotations matter. The peak of the level and the twenty numbers is
found by Fisher scoring, the evidence of a width by Laplace's method there; a yes/no trait has its logistic likelihood. A fit uses the numbers at the
peak. Averaging over them was tried first and given up: weighted by their exact posterior fewer than one draw in ten counted from a width of .4 on,
and unweighted draws around the peak were no better than the peak and could leave the range in which a yes/no trait can be solved.

All records act, or 5 % or 1 % of them with effects as much stronger. The one variance that this model gives every record is then wrong: with a share
s acting, the derivative by a number g varies more between data sets than the model believes, by 1 + r^2 (3 / s - 3) / 2, with r = u p / (1 + u p)
for a prior variance u and a record's precision p. So with few strong effects an annotation that says nothing can look certain. ``one_number.py``'s
rows show it: at h2 .2 the squared error of the structural variants' factor was .95 times what the stated error allows where all records act, and
2.35 times where one in twenty does.

``weighed`` takes the evidence to a power that corrects this, from one solve and without a model of how many records act. With no annotation in use,
let s_j be the evidence's derivative by record j's log variance. For an annotation that has nothing to do with the effects, given to the records at
random, the derivative by its number is sum_j z_jk s_j, whose variance is sum_j z_jk^2 s_j^2 whatever the effects' distribution and the LD. The model
expects z_k'Iz_k with its own information I. The power is the sum of the second over that of the first, over all annotations, and at most 1.

The rule, fixed before the first run (seeds 1300 to 1427): a way of setting the width passes if with no annotation that matters the mean r2 of the
six settings falls by at most .001 in all five kinds of trait, and that of the two settings with 1 % acting too. Of those that pass, the one with the
largest mean gain over one and three that matter is used, ``weighed`` or not. If none passes only because of the 1 % settings, the numbers have to be
learned by a model that lets few records act.
Expected: given widths of .8 and more miss badly (-.005 to -.03), .1 passes and gains next to nothing; the learned width passes narrowly or misses
by less than .001 at h2 .02 and with 50 cases, and gains most: .02 to .05 at h2 .2, a few thousandths with weak data. With 1 % acting at h2 .2 the
useless numbers come out two to four times as large as where all act. ``weighed`` changes nothing where all act, and with 1 % acting brings the
useless numbers down to the size they have there, at the price of part of the gain.
"""

from __future__ import annotations

import csv
import itertools
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import correctness  # noqa: E402
from benchmarks.one_number import ENOUGH, MOST_STEPS, TRAITS  # noqa: E402

ANNOTATIONS, MATTER = 20, (0, 1, 3)
WIDTHS = 2.0 ** np.arange(-4, 2)
FIELDS = ("trait", "ld", "causal", "matter", "seed", "method", "r2", "slope", "useful", "useless", "width", "power", "seconds")


class Measured:
    """The evidence of the effects' variances for a measured trait, the noise integrated out."""

    def __init__(self, training: np.ndarray, trait: np.ndarray, freedom: int) -> None:
        self.gram, self.seen, self.square, self.freedom = training @ training.T, training @ trait, float(trait @ trait), freedom

    def at(self, root: np.ndarray, slopes: bool = False) -> tuple:
        """(log evidence, posterior mean effects), and with ``slopes`` the evidence's derivative by each log variance and I - A^-1."""
        system = root[:, None] * self.gram * root
        system[np.diag_indices_from(system)] += 1.0
        factor = cho_factor(system, lower=True, overwrite_a=True)
        standard = cho_solve(factor, root * self.seen)
        left = self.square - float(root * self.seen @ standard)
        evidence = -np.log(np.diag(factor[0])).sum() - 0.5 * self.freedom * np.log(left)
        if not slopes:
            return evidence, root * standard
        shrunk = -cho_solve(factor, np.eye(root.size))
        shrunk[np.diag_indices_from(shrunk)] += 1.0
        return evidence, root * standard, 0.5 * (self.freedom * np.square(standard) / left - np.diag(shrunk)), shrunk


class YesNo:
    """The same for a yes/no trait, by Laplace's method, the covariates with a flat prior. ``root`` is in units of the noise on the log odds."""

    def __init__(self, training: np.ndarray, covariates: np.ndarray, trait: np.ndarray) -> None:
        self.training, self.covariates, self.trait = training, covariates.T, trait
        share = trait.mean()
        self.noise, self.start = 1.0 / np.sqrt(share * (1.0 - share)), np.zeros(covariates.shape[1] + training.shape[0])
        self.start[0] = np.log(share / (1.0 - share))

    def at(self, root: np.ndarray, slopes: bool = False) -> tuple:
        root = root * self.noise
        design, fixed = np.vstack([self.covariates, root[:, None] * self.training]), self.covariates.shape[0]
        precision = np.concatenate([np.zeros(fixed), np.ones(root.size)])

        def height(place: np.ndarray) -> float:
            value = place @ design
            return float(self.trait @ value - np.logaddexp(0.0, value).sum() - 0.5 * precision @ np.square(place))

        at = self.start.copy()
        now = height(at)
        for _step in range(MOST_STEPS):
            chance = expit(at @ design)
            gradient = design @ (self.trait - chance) - precision * at
            weighted = design * np.sqrt(chance * (1.0 - chance))
            curvature = weighted @ weighted.T
            curvature[np.diag_indices_from(curvature)] += precision
            factor = cho_factor(curvature, lower=True, overwrite_a=True)
            step = cho_solve(factor, gradient)
            if gradient @ step < ENOUGH + 1e-10 * abs(now):
                break
            length = 1.0
            while (new := height(at + length * step)) < now:
                length *= 0.5
                if length < 1e-10:
                    raise FloatingPointError("no step raises the height")
            at, now = at + length * step, new
        else:
            raise FloatingPointError(f"no maximum within {MOST_STEPS} steps")
        evidence, effects = now - np.log(np.diag(factor[0])).sum(), at[fixed:] * root
        if not slopes:
            return evidence, effects
        # Nearby places start here; the curvature's own change with the place is left out of the derivative, which only guides the search.
        self.start = at
        shrunk = -cho_solve(factor, np.eye(at.size))[fixed:, fixed:]
        shrunk[np.diag_indices_from(shrunk)] += 1.0
        return evidence, effects, 0.5 * (np.square(at[fixed:]) - np.diag(shrunk)), shrunk


def power_of(model, columns: np.ndarray, root: np.ndarray) -> float:
    """The power of the evidence at which a useless annotation's number varies as much as is stated (``weighed``)."""
    _evidence, _effects, by_record, shrunk = model.at(root, slopes=True)
    information = 0.5 * np.square(shrunk)
    of_level = information.sum(axis=0)
    beyond_level = columns[:, 1:] - of_level @ columns[:, 1:] / of_level.sum()
    return min(1.0, float(np.sum(beyond_level * (information @ beyond_level)) / (np.square(by_record) @ np.square(beyond_level).sum(axis=1))))


def posterior(model, columns: np.ndarray, log_variance: np.ndarray, squares: np.ndarray, width: float, begin: np.ndarray, power: float) -> tuple[np.ndarray, float]:
    """The level and the numbers at their peak given one width, and the width's log evidence, with the data's evidence taken to ``power``."""
    precision = np.concatenate([[0.0], np.full(columns.shape[1] - 1, width**-2)])

    def beforehand(place: np.ndarray) -> tuple[float, float, np.ndarray]:
        """The prior: normal numbers, and the effects' summed variance over itself and the noise uniform."""
        parts = np.log(squares) + log_variance + columns @ place
        level = float(logsumexp(parts))
        return -0.5 * float(precision @ np.square(place)) + level - 2.0 * np.logaddexp(0.0, level), level, np.exp(parts - level) @ columns

    def root(place: np.ndarray) -> np.ndarray:
        return np.exp(0.5 * (log_variance + columns @ place))

    at = begin.copy()
    evidence, _effects, by_record, shrunk = model.at(root(at), slopes=True)
    prior, level, moves = beforehand(at)
    now = power * evidence + prior
    for _step in range(MOST_STEPS):
        share = float(expit(level))
        gradient = power * columns.T @ by_record - precision * at + (1.0 - 2.0 * share) * moves
        curvature = 0.5 * power * columns.T @ np.square(shrunk) @ columns + np.diag(precision) + 2.0 * share * (1.0 - share) * np.outer(moves, moves)
        step, length = np.linalg.solve(curvature, gradient), 1.0
        step *= min(1.0, 2.0 / float(np.abs(columns @ step).max()))
        while length > 1e-3:
            found = model.at(root(at + length * step), slopes=True)
            prior, level, moves = beforehand(at + length * step)
            if power * found[0] + prior > now:
                break
            length *= 0.5
        else:
            break
        gained, at, now = power * found[0] + prior - now, at + length * step, power * found[0] + prior
        _evidence, _effects, by_record, shrunk = found
        if gained < 1e-3:
            break
    share, (_prior, level, moves) = float(expit(beforehand(at)[1])), beforehand(at)
    curvature = 0.5 * power * columns.T @ np.square(shrunk) @ columns + np.diag(precision) + 2.0 * share * (1.0 - share) * np.outer(moves, moves)
    halves = np.log(np.diag(np.linalg.cholesky(curvature))).sum()
    return at, now + 0.5 * np.log(2.0 * np.pi) + 0.5 * np.log(precision[1:]).sum() - halves


def fit(task: tuple) -> list[dict]:
    name, ld, causal, matter, seed = task
    began, (heritability, cases) = time.time(), TRAITS[name]
    correctness.SV_FOLD, correctness.FREQUENCY_POWER = 1.0, 0.0
    chosen = np.random.default_rng([correctness.SEED, seed, 3])
    binary = chosen.random((correctness.RECORDS, ANNOTATIONS // 2)) < chosen.uniform(0.05, 0.5, ANNOTATIONS // 2)
    annotations = np.column_stack([binary.astype(np.float64), chosen.standard_normal((correctness.RECORDS, ANNOTATIONS - ANNOTATIONS // 2))])
    true = np.zeros(ANNOTATIONS)
    useful = chosen.permutation(ANNOTATIONS)[:matter]
    true[useful] = np.where(useful < ANNOTATIONS // 2, np.log(4.0), np.log(2.0) * chosen.choice([-1.0, 1.0], matter))
    draw = correctness.drawn(correctness.Setting(ld, causal, heritability, cases), seed, extra=annotations @ true)
    genotypes, scale = correctness.standardized(draw)
    kept, count = scale > 0.0, correctness.TRAINED
    raw, scored = genotypes[kept, :count], genotypes[kept, count:]
    if not np.any(draw.effects[kept]):
        return []  # with 1 % acting, one trait in 400 has no effect at all, and so nothing to predict
    training, freedom = correctness.beyond_covariates(draw, raw), count - draw.covariates.shape[1]
    true_score, log_variance = draw.effects[kept] * scale[kept] @ scored, 2.0 * np.log(scale[kept])
    model = Measured(training, correctness.beyond_covariates(draw, draw.trait[:count]), freedom) if cases is None else YesNo(raw, draw.covariates[:count], draw.trait[:count])
    # The trait's noise has variance 1 in both models, so a level is the effects' summed variance over the noise.
    squares = np.square(training).sum(axis=1) / freedom
    columns = np.column_stack([np.ones(int(kept.sum())), annotations[kept]])
    rows = []

    def say(method: str, effects: np.ndarray, numbers: np.ndarray, width: float | None = None, power: float | None = None) -> None:
        product = np.cov(true_score, effects @ scored)
        others = np.setdiff1d(np.arange(ANNOTATIONS), useful)
        rows.append({
            "trait": name, "ld": ld, "causal": causal, "matter": matter, "seed": seed, "method": method,
            "r2": product[0, 1] ** 2 / (product[0, 0] * product[1, 1]), "slope": product[0, 1] / product[1, 1],
            "useful": float(np.mean(numbers[1 + useful] / true[useful])) if matter else None, "useless": float(np.sqrt(np.square(numbers[1 + others]).mean())),
            "width": width, "power": power, "seconds": time.time() - began,
        })

    def level_alone(numbers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The effects averaged over the level alone, with these numbers."""
        shape = log_variance + columns[:, 1:] @ numbers
        levels = np.arange(np.log(1e-4), np.log(2.0), 0.6)
        solved = [model.at(np.exp(0.5 * (shape - logsumexp(np.log(squares) + shape) + level))) for level in levels]
        logs = np.array([one[0] for one in solved]) + levels - 2.0 * np.logaddexp(0.0, levels)
        weights = np.exp(logs - logsumexp(logs))
        return weights @ np.array([one[1] for one in solved]), np.concatenate([[float(weights @ levels)], numbers])

    effects, numbers = level_alone(np.zeros(ANNOTATIONS))
    say("none learned", effects, numbers)
    say("the truth", *level_alone(true))
    begin = np.zeros(ANNOTATIONS + 1)
    begin[0] = numbers[0] - logsumexp(np.log(squares) + log_variance)
    for note, power in (("", 1.0), (", weighed", power_of(model, columns, np.exp(0.5 * (log_variance + begin[0]))))):
        peaks, logs, place = [], [], begin
        for width in WIDTHS:
            place, evidence = posterior(model, columns, log_variance, squares, float(width), place, power)
            peaks.append(place)
            logs.append(evidence)
            say(f"width {width:g}{note}", *level_alone(place[1:]), float(width), power)
        weights = np.exp(np.array(logs) - logsumexp(logs))
        say(f"learned width{note}", *level_alone((weights @ np.array(peaks))[1:]), float(np.exp(weights @ np.log(WIDTHS))), power)
    return rows


def table(paths: list[str]) -> None:
    cells: dict = {}
    for path in paths:
        with open(path) as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                cells.setdefault((int(row["matter"]), row["trait"]), {}).setdefault(row["method"], {}).setdefault((row["ld"], row["causal"]), {})[int(row["seed"])] = row
    print("r2 less that with none learned: mean of the settings (standard error) | each setting | useful numbers over their true value, size of the useless ones,",
          "the width, the power, median calibration slope")

    def mean_of(rows: list[dict], name: str) -> str:
        values = [float(row[name]) for row in rows if row[name] not in ("", None)]
        return f"{np.mean(values):.2f}" if values else "-"

    for (matter, trait), methods in sorted(cells.items(), key=lambda item: (item[0][0], list(TRAITS).index(item[0][1]))):
        base = methods["none learned"]
        print(f"\n{matter} of {ANNOTATIONS} matter, {trait}, {min(map(len, base.values()))} traits a setting; r2 with none learned:",
              ", ".join(f"{ld} LD {causal} causal {np.mean([float(row['r2']) for row in rows.values()]):.4f}" for (ld, causal), rows in base.items()))
        for method, settings in methods.items():
            if method == "none learned":
                continue
            changes = [np.array([float(row["r2"]) - float(base[setting][seed]["r2"]) for seed, row in rows.items()]) for setting, rows in settings.items()]
            means, errors = [change.mean() for change in changes], [change.std(ddof=1) / np.sqrt(change.size) for change in changes]
            every = [row for rows in settings.values() for row in rows.values()]
            few = [k for k, (_ld, causal) in enumerate(settings) if float(causal) == 0.01]
            print(f"  {method:26s} {np.mean(means):+.4f} ({np.sqrt(np.sum(np.square(errors))) / len(errors):.4f}), 1 % acting {np.mean([means[k] for k in few]):+.4f} ({np.sqrt(np.sum(np.square([errors[k] for k in few]))) / len(few):.4f}) | " + "  ".join(f"{m:+.4f} ({e:.4f})" for m, e in zip(means, errors, strict=True))
                  + " | " + ", ".join(mean_of(every, name) for name in ("useful", "useless", "width", "power"))
                  + f", useless with 1 % acting {mean_of([row for (_ld, causal), rows in settings.items() if float(causal) == 0.01 for row in rows.values()], 'useless')}" + f", {np.median([float(row['slope']) for row in every]):.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(sys.argv[2:])
    else:
        out, first, last, workers = Path(sys.argv[2]), *map(int, sys.argv[3:6])
        settings = list(itertools.product(("none", "strong"), (1.0, 0.05, 0.01)))
        tasks = [(name, ld, causal, matter, seed) for seed in range(first, last) for name in TRAITS for ld, causal in settings for matter in MATTER]
        with open(out, "w", newline="") as handle, multiprocessing.Pool(workers) as pool:
            writer = csv.DictWriter(handle, FIELDS, delimiter="\t")
            writer.writeheader()
            for rows in pool.imap(fit, tasks):
                writer.writerows(rows)
                handle.flush()
