"""What does it bring, and what does it cost, that a fit learns one number of its prior, averaging over what the data leave open?

    python benchmarks/one_number.py fit OUT.tsv FIRST LAST WORKERS slope -1 -.38 0
    python benchmarks/one_number.py fit OUT.tsv FIRST LAST WORKERS sv 9 4 1 .25 [--sv-every 29]
    python benchmarks/one_number.py table OUT.tsv...

Without the package: every record has a normal effect, and record j's variance per allele is exp(g z_j) times one level that all effects share.
``sv``: z_j is 1 for a structural variant and 0 for every other record, so exp(g) is how many times larger a structural variant's variance is;
the truths given are that factor. ``slope``: z_j is log Var(genotype_j), so g is the power of the genotype variance; the truths are that power,
and structural variants are like the rest. g = 0 is one variance per allele for every record, what the package starts from.

Every g on a grid counts by its evidence and its prior N(centre, width^2), each with every level. A measured trait's evidence is exact with the
noise integrated out; a yes/no trait has its logistic likelihood, by Laplace's method. The people, records and effects are those of
``correctness.py``. ``at its mean`` and ``at its peak`` use the posterior's mean or most probable g alone, in place of averaging the scores.

``weighed`` takes the evidence to a power that keeps a useless number's stated error honest where few records act (``normal_effects``), from the
column z itself; ``weighed by all`` from every possible column at once, which is less noisy but knows nothing of z. The table's last number is the
squared error of the learned g over what its stated error allows, 1 where that is honest.

Published values. The slope: mean -.38, .08 between traits (Schoech et al. 2019, Nature Communications 10:790), or median -.58, .10 between traits
(Zeng et al. 2021, Nature Communications 12:1164). Structural variants: the heritability per variant over that per small variant has median 9 among
105 traits and lies between 6.6 and 61.5 in the 31 where it is clearly over 1 (Nguyen et al. 2026, preprint, Research Square rs-9226299).

The rule for the slope, fixed before its first run on these seeds (1300 to 1619): a prior passes if at a true slope of 0 the mean r2 of the four
settings falls by at most .001 in all five kinds of trait. Of those centred on 0 the widest that passes is used; N(-.38, .2^2) or N(-.38, .5^2)
is used instead if it passes too and gains more at a true -.38. If none passes, no slope is learned.
Expected: N(0, .5^2) misses at h2 .02 and with 50 cases (-.002), N(0, .25^2) passes; both priors centred on -.38 lose .002 to .006 at 0 and miss.
N(0, .25^2) keeps four fifths of the gain at -1 for h2 .2, a quarter at h2 .02 and with 50 cases, and brings less than .003 at -.38.

``published`` as a truth of the slope: each seed has its own, from N(-.38, .08^2) or N(-.58, .08^2) in turn, the two published centres with the spread
between traits that is left without the estimates' errors. Of 44 traits none has a slope near 0. The rule, fixed before its first run (seeds 1800 to
1959, one record in 20 and one in 100 acting): the slope is learned if with N(-.5, .15^2), the published centre and both uncertainties, at its peak,
the mean gain over the traits' kinds is above 0 by two standard errors for published slopes, and at a true slope of 0 no kind of trait loses more
than .002 on average. Expected: the first holds, by .002 to .005; the second doesn't, N(-.48, .3^2) lost .006 to .007 there. N(0, .5^2) loses at most
.002 at 0 and gains a third as much; it is shown beside it.

``bent`` as a truth of the slope: an allele's effect variance goes with (h + t)^a, h the genotype's variance 2p(1 - p), and each seed has its own
a and t, a from N(-.5, .15^2) and log t from N(log .012, 1). So it follows a power among common variants and is flat among rare ones, as in the
simulations of selection of Schoech et al., who find -.35 above a frequency of 5 % and -.38 from .07 % on.

``turned`` learns the power a of (h + .012) in place of that of h. The fit uses it with N(-.5, .15^2), at its peak. The rule, fixed before its
first run (seeds 1800 to 1839, one record in 20 and one in 100 acting, a third of the records at .1 to .5 % or at .5 to 2 %, the others common): it
stays if for the truths published and bent, at both ranges of rare records, its mean gain over the traits' kinds is no more than .001 below that of the
straight slope with N(-.35, .15^2), and no kind of trait loses more than .002 against no slope. Otherwise the straight one takes its place.
Expected: within .001 of each other everywhere, because at .1 to .5 % both say that an allele's variance is about four times a common one's.

An annotation of one record in 40 is ``sv`` with ``--sv-every 4``. Conserved places are 2.6 % of the common variants with 13.3 times the heritability of
the average one (O'Connor et al., preprint, bioRxiv 420497, supplementary table 6), so with 20 times that of the others, log 20 = 3. May a published
factor be the centre of a learned one? The rule, fixed before its first run (truths 20, 1 and .05, seeds 1880 to 1919, one record in 20 and one in 100
acting): the first of these priors is used that, at its peak, loses at most .002 in every kind of trait at the truths 1 and .05 against no number,
and at 20 gains more than N(0, 1.5^2) by two standard errors: N(3, .5^2) or N(0, 1.5^2), N(3, 1.5^2), N(3, .5^2). If none does, a published factor stays
out and the centre is 0. Expected: N(3, .5^2) misses clearly at 1; either of two keeps within .002 there but for the weakest traits, h2 .02 and 50
cases, whose data can't tell 20 from 1. Here a factor enlarges the effects that act; in people it may raise their number, which this doesn't test.

``weighed``, fixed before its first run (seeds 1620 to 1779, slope, all records, one in 20 and one in 100 acting): it is worth having if for the
prior a fit uses, at its peak, it is nowhere worse by more than .001 on average over the traits' kinds at any true slope and share acting, and
better by more than two standard errors at one in 100. Expected: no change where all act; at one in 100 and h2 .2 the squared error falls from
three to ten times the stated one to below two, and r2 rises by .002 to .01 at a true slope of 0.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import correctness, judge  # noqa: E402
from benchmarks.normal_effects import ENOUGH, MOST_STEPS, Measured, YesNo, power_of  # noqa: E402

TRAITS = {"measured, h2 .2": (0.2, None), "measured, h2 .05": (0.05, None), "measured, h2 .02": (0.02, None), "300 cases": (0.2, 0.3), "50 cases": (0.2, 0.05)}
LEVELS = np.arange(np.log(1e-4), np.log(2.0), 0.4)  # log of the effects' variance over the noise variance; its share g / (1 + g) is uniform
GRIDS = {"sv": np.arange(-4.0, 6.1, 0.5), "slope": np.arange(-2.0, 1.3, 0.125), "turned": np.arange(-2.0, 1.3, 0.125)}
RARE_VARIANCE = 0.012  # the rarer allele at .6 %, below which size hardly depends on frequency in the simulations of Schoech et al. 2019
PRIORS = {
    "sv": ((0.0, 1.5), (0.0, 1.0), (0.0, 0.8), (1.1, 1.5), (3.0, 0.5), (3.0, 1.5), ((3.0, 0.5), (0.0, 1.5))),  # the last: either of two, equally likely
    "slope": ((0.0, 1.0), (0.0, 0.5), (0.0, 0.35), (0.0, 0.25), (0.0, 0.15), (-0.38, 0.5), (-0.38, 0.2), (-0.48, 0.3), (-0.5, 0.15), (-0.35, 0.15)),
    "turned": ((-0.5, 0.15), (-0.5, 0.3), (0.0, 0.5)),
}
PUBLISHED = ((-0.38, 0.08), (-0.58, 0.08))
BEND = ((-0.5, 0.15), (np.log(RARE_VARIANCE), 1.0))  # of the power and of log t
DRAWN = ("published", "bent")  # truths that each seed has its own of
FIELDS = ("number", "sv_every", "rare", "trait", "ld", "causal", "truth", "seed", "method", "r2", "slope", "mean", "sd", "honest", "power", "seconds")
WEIGHED = {"sv": ((0.0, 1.5), (0.0, 1.0)), "slope": ((0.0, 0.5), (0.0, 0.25), (-0.38, 0.5), (-0.38, 0.2)), "turned": ()}


def linear(training: np.ndarray, trait: np.ndarray, root: np.ndarray, scored: np.ndarray, freedom: int) -> tuple[np.ndarray, np.ndarray]:
    """The log evidence at every level with the noise integrated out, and the scores there [people, levels]. ``root``: the effects' relative
    prior standard deviations; ``training`` and ``trait`` beyond the covariates."""
    strength, directions = np.linalg.eigh(root[:, None] * (training @ training.T) * root)
    strength, along = np.maximum(strength, 0.0), directions.T @ (root * (training @ trait))
    ratio = np.exp(LEVELS)[:, None]
    solution = along / (strength + 1.0 / ratio)
    evidence = -0.5 * freedom * np.log(float(trait @ trait) - solution @ along) - 0.5 * np.log1p(ratio * strength).sum(axis=1)
    return evidence, ((directions.T * root) @ scored).T @ solution.T


def logistic(training: np.ndarray, covariates: np.ndarray, trait: np.ndarray, root: np.ndarray, scored: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same for the logistic likelihood by Laplace's method, the covariates with a flat prior. Each level starts from the one below it."""
    design, noise = np.vstack([covariates.T, root[:, None] * training]), 1.0 / (trait.mean() * (1.0 - trait.mean()))
    fixed, count = covariates.shape[1], root.size
    at = np.zeros(fixed + count)
    at[0] = np.log(trait.mean() / (1.0 - trait.mean()))
    evidence, scores = np.zeros(LEVELS.size), np.zeros((scored.shape[1], LEVELS.size))
    for index, level in enumerate(LEVELS):
        precision = np.concatenate([np.zeros(fixed), np.full(count, np.exp(-level) / noise)])

        def height(place: np.ndarray, precision: np.ndarray = precision) -> float:
            value = place @ design
            return float(trait @ value - np.logaddexp(0.0, value).sum() - 0.5 * precision @ np.square(place))

        now = height(at)
        for _step in range(MOST_STEPS):
            chance = expit(at @ design)
            gradient = design @ (trait - chance) - precision * at
            weighted = design * np.sqrt(chance * (1.0 - chance))
            curvature = weighted @ weighted.T
            curvature[np.diag_indices_from(curvature)] += precision
            factor = cho_factor(curvature, lower=True)
            step = cho_solve(factor, gradient)
            if gradient @ step < ENOUGH:
                break
            length = 1.0
            while (new := height(at + length * step)) < now:
                length *= 0.5
                if length < 1e-10:
                    raise FloatingPointError("no step raises the height")
            at, now = at + length * step, new
        else:
            raise FloatingPointError(f"no maximum within {MOST_STEPS} steps")
        evidence[index] = now - 0.5 * count * (level + np.log(noise)) - np.log(np.diag(factor[0])).sum()
        scores[:, index] = (at[fixed:] * root) @ scored
    return evidence, scores


def fit(task: tuple) -> list[dict]:
    number, sv_every, rare, name, ld, causal, truth, seed = task
    began, grid, (heritability, cases) = time.time(), GRIDS[number], TRAITS[name]
    correctness.SV_EVERY, correctness.RARE = sv_every, rare
    asked, own, bent = truth, np.random.default_rng([1, seed]), truth == "bent"
    truth = float(own.normal(*(BEND[0] if bent else PUBLISHED[seed % 2])) if truth in DRAWN else truth)
    bend = float(np.exp(own.normal(*BEND[1]))) if bent else 0.0
    correctness.SV_FOLD, correctness.FREQUENCY_POWER = (truth, -0.38) if number == "sv" else (1.0, 0.0)

    def over_frequency(variance: np.ndarray) -> np.ndarray:
        """The records' true log variance per allele over their genotypes' variance, but for a constant; ``sv`` has its own."""
        return 0.0 * variance if number == "sv" else truth * np.log(variance + bend)

    draw = correctness.drawn(correctness.Setting(ld, causal, heritability, cases), seed, over_frequency)
    genotypes, scale = correctness.standardized(draw)
    kept, count = scale > 0.0, correctness.TRAINED
    if not np.any(draw.effects[kept]):
        return []  # with 1 % acting, one trait in 400 has no effect at all, and so nothing to predict
    raw, scored = genotypes[kept, :count], genotypes[kept, count:]
    training, trait = correctness.beyond_covariates(draw, raw), correctness.beyond_covariates(draw, draw.trait[:count])
    true_score, log_variance = draw.effects[kept] * scale[kept] @ scored, 2.0 * np.log(scale[kept])
    if number == "sv":
        column = draw.is_sv[kept].astype(np.float64)
    else:
        column = np.logaddexp(log_variance, np.log(RARE_VARIANCE)) if number == "turned" else log_variance
        column = column - column.mean()
    freedom, squares = count - draw.covariates.shape[1], np.square(training).sum(axis=1)

    def solved(shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        prior = np.exp(log_variance + shift)
        root = np.sqrt(prior * freedom / float(prior @ squares))
        return linear(training, trait, root, scored, freedom) if cases is None else logistic(raw, draw.covariates[:count], draw.trait[:count], root, scored)

    of_level, rows = LEVELS - 2.0 * np.log1p(np.exp(LEVELS)), []

    right = float(np.log(truth)) if number == "sv" else truth if number == "slope" and not bent else None

    def say(method: str, values: np.ndarray, evidence: np.ndarray, scores: np.ndarray, beforehand: np.ndarray, power: float = 1.0, prior: tuple[float, float] | None = None) -> np.ndarray:
        total = power * evidence + beforehand[:, None] + of_level
        weights = np.exp(total - total.max())
        weights /= weights.sum()
        score, share = np.einsum("ml,mpl->p", weights, scores), weights.sum(axis=1)
        (r2, slope), mean = judge.accuracy(true_score, score), float(share @ values)
        variance, honest = float(share @ np.square(values - mean)), None
        if prior is not None and right is not None:  # a normal posterior with this variance lies so far from the truth on average
            pull = min(variance / prior[1] ** 2, 1.0)
            honest = (mean - right) ** 2 / (variance * (1.0 - pull) + (pull * (right - prior[0])) ** 2 + 1e-9)
        rows.append({
            "number": number, "sv_every": sv_every, "rare": f"{rare[0]:g} to {rare[1]:g}", "trait": name, "ld": ld, "causal": causal, "truth": asked, "seed": seed, "method": method,
            "r2": r2, "slope": slope,
            "mean": mean, "sd": float(np.sqrt(variance)), "honest": honest, "power": power, "seconds": time.time() - began,
        })
        return share

    def alone(method: str, value: float, shift: np.ndarray | None = None) -> None:
        one, there = solved(value * column if shift is None else shift)
        say(method, np.array([value]), one[None], there[None], np.zeros(1))

    evidence, scores = map(np.array, zip(*(solved(value * column) for value in grid), strict=True))
    alone("none learned", 0.0)
    if right is None:
        alone("the truth", np.nan, over_frequency(np.exp(log_variance)))
    else:
        alone("the truth", right)

    def at_place(method: str, place: int) -> None:
        say(method, grid[place : place + 1], evidence[place : place + 1], scores[place : place + 1], np.zeros(1))

    at_place("highest evidence", int(np.argmax(np.logaddexp.reduce(evidence + of_level, axis=1))))
    plain = np.exp(log_variance)
    best = LEVELS[np.argmax(np.logaddexp.reduce(evidence[[np.argmin(np.abs(grid))]] + of_level, axis=0))]
    root = np.sqrt(plain * freedom / float(plain @ squares) * np.exp(best))
    model = Measured(training, trait, freedom) if cases is None else YesNo(raw, draw.covariates[:count], draw.trait[:count])
    powers = {"": (1.0, PRIORS[number]), ", weighed": (power_of(model, root, column[:, None]), WEIGHED[number]), ", weighed by all": (power_of(model, root, np.eye(root.size)), WEIGHED[number])}
    for note, (power, priors) in powers.items():
        for prior in priors:
            parts = prior if isinstance(prior[0], tuple) else (prior,)
            name_of = " or ".join(f"N({centre:g}, {width:g})" for centre, width in parts) + note
            beforehand = np.logaddexp.reduce([-0.5 * np.square((grid - centre) / width) - np.log(width) for centre, width in parts])
            share = say(name_of, grid, evidence, scores, beforehand, power, parts[0] if len(parts) == 1 else None)
            alone(f"{name_of} at its mean", float(share @ grid))
            at_place(f"{name_of} at its peak", int(np.argmax(share)))
    return rows


def table(paths: list[str]) -> None:
    cells: dict = {}
    for path in paths:
        with open(path) as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                key = row["number"], int(row["sv_every"]), row["rare"], row["truth"], row["trait"]
                cells.setdefault(key, {}).setdefault(row["method"], {}).setdefault((row["ld"], row["causal"]), {})[int(row["seed"])] = row
    print("r2 less that with none learned: mean of the settings (standard error) | each setting | learned number (sd within a trait), median calibration slope, power, squared error over the stated one")
    for (number, sv_every, rare, truth, trait), methods in sorted(cells.items(), key=lambda item: (*item[0][:3], np.inf if item[0][3] in DRAWN else float(item[0][3]), item[0][3], list(TRAITS).index(item[0][4]))):
        base = methods["none learned"]
        print(f"\n{number}, an SV in every {sv_every * correctness.BLOCK} records, a third at frequencies {rare}, truth {truth}, {trait}, {min(map(len, base.values()))} traits a setting; r2 with none learned:",
              ", ".join(f"{ld} LD {causal} causal {np.mean([float(row['r2']) for row in rows.values()]):.4f}" for (ld, causal), rows in base.items()))
        for method, settings in methods.items():
            if method == "none learned":
                continue
            changes = [np.array([float(row["r2"]) - float(base[setting][seed]["r2"]) for seed, row in rows.items()]) for setting, rows in settings.items()]
            means, errors = [change.mean() for change in changes], [change.std(ddof=1) / np.sqrt(change.size) for change in changes]
            every = [row for rows in settings.values() for row in rows.values()]
            of_all = {name: [float(row[name]) for row in every if row.get(name) not in ("", None)] for name in ("power", "honest")}
            last = ", ".join(f"{np.mean(values):.2f}" if values else "-" for values in of_all.values())
            print(f"  {method:40s} {np.mean(means):+.4f} ({np.sqrt(np.sum(np.square(errors))) / len(errors):.4f}) | " + "  ".join(f"{m:+.4f} ({e:.4f})" for m, e in zip(means, errors, strict=True))
                  + f" | {np.mean([float(row['mean']) for row in every]):+.2f} ({np.mean([float(row['sd']) for row in every]):.2f}), {np.median([float(row['slope']) for row in every]):.2f}, {last}")


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(sys.argv[2:])
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("fit", choices=["fit"])
        parser.add_argument("out", type=Path)
        for name in ("first", "last", "workers"):
            parser.add_argument(name, type=int)
        parser.add_argument("number", choices=GRIDS)
        parser.add_argument("truths", nargs="+", help="numbers, ``published`` for slopes drawn as found in traits, or ``bent``")
        parser.add_argument("--sv-every", type=int, default=1)
        parser.add_argument("--rare", type=float, nargs="+", default=list(correctness.RARE), help="the edges of the rare records' ranges of frequency, each range apart")
        parser.add_argument("--acting", type=float, nargs="+", default=[1.0, 0.05], help="the shares of records that act")
        asked = parser.parse_args()
        settings = list(itertools.product(("none", "strong"), asked.acting))
        tasks = [
            (asked.number, asked.sv_every, rare, name, ld, causal, truth, seed)
            for seed in range(asked.first, asked.last) for rare in itertools.pairwise(asked.rare) for name in TRAITS for ld, causal in settings for truth in asked.truths
        ]
        with open(asked.out, "w", newline="") as handle, multiprocessing.Pool(asked.workers) as pool:
            writer = csv.DictWriter(handle, FIELDS, delimiter="\t")
            writer.writeheader()
            for rows in pool.imap(fit, tasks):
                writer.writerows(rows)
                handle.flush()
