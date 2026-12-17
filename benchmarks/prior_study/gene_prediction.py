"""What the best scores hold of variants that break the same gene, calculated before the first trait was drawn (benchmarks/results/gene_sharing).

    python -m benchmarks.prior_study.gene_prediction law --out benchmarks/results/gene_sharing/predicted_law.tsv
    python -m benchmarks.prior_study.gene_prediction spread --out benchmarks/results/gene_sharing/predicted_spread.tsv
    python -m benchmarks.prior_study.gene_prediction cohort --set '' <genes> 0 32 --set ', second genes' <second genes> 0 32 --out benchmarks/results/gene_sharing/predicted.tsv
    python -m benchmarks.prior_study.gene_prediction cohort --set ', new traits' <genes> 1000 128 --set ', second genes, new traits' <second genes> 2000 128 --out benchmarks/results/gene_columns/predicted.tsv

The setting is that of ``genes``: an effect per allele is b_j = sqrt(rho) c + sqrt(1 - rho) d_j, with one c for a gene's lost copies and one
for its added ones, and CAUSAL of the c and of the d_j not 0. Variants are unlinked, so a variant with k copies in training says
as much about its effect as one estimate with error variance 1 / k, for a phenotype of variance 1. Then the posterior means under the true
prior need no fit: with own effects only each variant stands alone, with genes only each gene's mean estimate does, and with both the
gene's shared effect is integrated on a grid, given which the variants are independent.

For unlinked normal effects of m equally frequent variants there is a closed form. With l = people x variance one variant explains,
L(x) = x / (1 + x) and k = rho + (1 - rho) / m, the scores hold the shares L(l), k L(k m l), and for both the second plus
(1 - 1 / m) (1 - rho) L((1 - rho) l). It is proved in the module SharedGeneEffect of github.com/SauersML/Descent.

``law``: each row is a mean over ``--traits`` traits, each with 100 genes of its own, ``low`` and ``high`` two standard errors of a mean over 16.
``spread``: how far the mean over many traits moves from one set of 100 genes to the next. ``cohort``: the same scores for the very genes and
people of a cohort that ``genes`` wrote. ``predicted`` is for the traits drawn there, from their phenotypes, ``se`` its standard error over these traits,
and between ``low`` and ``high`` lie 95% of what as many traits with new effects would give. No fit is read. Rare variants of different genes count as unlinked, and the
rest of the genome stays in the noise.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.prior_study import arms
from benchmarks.prior_study.genes import CAUSAL, DOUBLING_SHARE, FREQUENCY, GENE, SV_SHARE, VARIANT
from benchmarks.summarize import PREDICTED, table_text

GROUPS = {"EUR": 2208, "AFR_admixed": 2919, "AMR_admixed": 1477, "EAS": 2178, "SAS": 2219}
"""How the cohort's people divide into ancestry groups, in 11,001 of them."""
SHARES = np.array(list(GROUPS.values())) / sum(GROUPS.values())
GENES, VARIANTS_PER_GENE = 100, 23.0
TRAINING = 10_000
"""The people for whom a strength is given."""
SCENARIOS = {"gene_0": 0.0, "gene_30": 0.3, "gene_70": 0.7, "gene_100": 1.0}
METHODS = "own effects only", "genes only", "both"
AT_ONCE = 50
PART = "r2 of the genes' part"
UNSEEN = f"{PART} from variants without a carrier in training"
REPORTED = "all", "EUR", "AFR_admixed"
"""Where the law's rows are for. With Europeans in training every other group is like the Africans, and with all groups all are alike."""


def draw(rng: np.random.Generator, traits: int, people: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each variant: its column (gene, and lost or added copy), its trait, the mean copies in a person of each group, and the
    copies among ``people``, the training people of each group."""
    genes = traits * GENES
    gene = np.repeat(np.arange(genes), rng.poisson(rng.exponential(VARIANTS_PER_GENE, genes)))
    group = rng.choice(SHARES.size, gene.size, p=SHARES)
    frequency = 1.0 / rng.uniform(1.0 / FREQUENCY[1], 1.0 / FREQUENCY[0], gene.size) / SHARES[group]
    copies = 2.0 * frequency[:, None] * (group[:, None] == np.arange(SHARES.size))
    return gene + genes * (rng.random(gene.size) < SV_SHARE * DOUBLING_SHARE), gene // GENES, copies, rng.poisson(copies @ people).astype(np.float64)


def effect_variance(strength: float) -> float:
    """The variance of an effect that is not 0: with rho = 1 people x variance of a gene is then ``strength`` on average."""
    mean_frequency = np.log(FREQUENCY[1] / FREQUENCY[0]) / (1.0 / FREQUENCY[0] - 1.0 / FREQUENCY[1])
    return strength / TRAINING / (VARIANTS_PER_GENE * 2.0 * mean_frequency)


def alone(precision: np.ndarray, estimate: np.ndarray, parts: list[tuple[float, float | np.ndarray]]) -> np.ndarray:
    """The posterior mean of each effect by itself; ``parts``: the probability and the variance of each part of its prior."""
    variance = np.array([np.broadcast_to(value, precision.shape) for _probability, value in parts])
    shrink = precision * variance / (1.0 + precision * variance)
    logs = np.log([probability for probability, _value in parts])[:, None] - 0.5 * np.log1p(precision * variance) + 0.5 * precision * estimate**2 * shrink
    weights = np.exp(logs - logs.max(axis=0))
    return (weights * shrink).sum(axis=0) * estimate / weights.sum(axis=0)


def together(column: np.ndarray, precision: np.ndarray, estimate: np.ndarray, columns: int, shared: float, own: float, causal: float = CAUSAL, points: int = 401) -> np.ndarray:
    """The posterior mean of each effect when both parts are there. ``shared``, ``own``: their variances where they are not 0. A variant
    nobody carried has the mean of its column's shared part."""
    seen = np.flatnonzero(precision > 0.0)
    at, k, y = column[seen], precision[seen], estimate[seen]
    grid = np.sqrt(shared) * 5.0 * np.sinh(np.linspace(-4.0, 4.0, points)) / np.sinh(4.0)
    density = causal * np.gradient(grid) * np.exp(-0.5 * grid**2 / shared) / np.sqrt(2.0 * np.pi * shared)
    values, chances = np.append(grid, 0.0), np.append(density, 1.0 - causal)
    shrink, half = k * own / (1.0 + k * own), 0.5 * np.log1p(k * own)
    logs, rest = np.empty((values.size, columns)), np.empty((values.size, seen.size))
    for index, (value, chance) in enumerate(zip(values, chances)):
        left = y - value
        fits = 0.5 * k * left**2
        present = causal * np.exp(np.minimum(fits * shrink - half, 700.0))
        logs[index] = np.bincount(at, np.log(1.0 - causal + present) - fits, columns) + np.log(chance + 1e-300)
        rest[index] = present / (1.0 - causal + present) * shrink * left
    weights = np.exp(logs - logs.max(axis=0))
    weights /= weights.sum(axis=0)
    effects = (values @ weights)[column]
    effects[seen] += np.einsum("ij,ij->j", weights[:, at], rest)
    return effects


def posterior_means(column: np.ndarray, columns: int, carried: np.ndarray, estimate: np.ndarray, rho: float, variance: float, as_fitted: bool = False) -> dict[str, np.ndarray]:
    """The three scores' effects. ``carried`` is an estimate's precision. ``as_fitted``: with genes only under the prior ``genes.priors`` gives
    a fit, in which 1 - CAUSAL of the genes have no effect at all, rather than what is left of their variants' own."""
    whole = np.bincount(column, carried, columns)
    divisor = np.where(whole > 0.0, whole, 1.0)
    slope = np.bincount(column, carried * estimate, columns) / divisor
    own = (1.0 - rho) * variance * np.bincount(column, carried**2, columns) / divisor**2
    parts = [(1.0 - CAUSAL, 0.0), (CAUSAL, rho * variance + own)] if as_fitted else [(1.0 - CAUSAL, CAUSAL * own), (CAUSAL, rho * variance + CAUSAL * own)]
    one = CAUSAL * (1.0 - CAUSAL)
    scores = {
        "own effects only": alone(carried, estimate, [((1.0 - CAUSAL) ** 2, 0.0), (one, rho * variance), (one, (1.0 - rho) * variance), (CAUSAL**2, variance)]),
        "genes only": alone(whole, slope, parts)[column],
    }
    return scores | {"both": together(column, carried, estimate, columns, rho * variance, (1.0 - rho) * variance) if rho else scores["own effects only"]}


def new_effects(rng: np.random.Generator, column: np.ndarray, columns: int, rho: float, variance: float) -> np.ndarray:
    shared, own = (np.sqrt(variance) * rng.standard_normal(size) * (rng.random(size) < CAUSAL) for size in (columns, column.size))
    return np.sqrt(rho) * shared[column] + np.sqrt(1.0 - rho) * own


def estimates(rng: np.random.Generator, effect: np.ndarray, carried: np.ndarray) -> np.ndarray:
    return np.where(carried > 0.0, effect + rng.standard_normal(effect.size) / np.sqrt(np.where(carried > 0.0, carried, 1.0)), 0.0)


def judged(trait: np.ndarray, copies: np.ndarray, score: np.ndarray, effect: np.ndarray) -> np.ndarray:
    """r2 of each trait's score with its truth."""
    def total(values: np.ndarray) -> np.ndarray:
        return np.bincount(trait, copies * values, AT_ONCE)

    products, of_score, of_truth = (total(one * other) for one, other in ((score, effect), (score, score), (effect, effect)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(of_truth > 0.0, np.where(of_score > 1e-300, products**2 / (of_score * of_truth), 0.0), np.nan)


def case(task: tuple[str, float, str, int, int]) -> list[dict[str, object]]:
    """The rows of one scenario, strength, training group and number of people."""
    scenario, strength, trained, people, traits = task
    rho, variance = SCENARIOS[scenario], effect_variance(strength)
    rng = np.random.default_rng([20261216, int(strength), people, int(10 * rho), trained == "all"])
    training = people * (SHARES if trained == "all" else np.array([name == trained for name in GROUPS], dtype=np.float64))
    found: dict[tuple[str, str, str], list[np.ndarray]] = {}
    for _ in range(0, traits, AT_ONCE):
        column, trait, copies, carried = draw(rng, AT_ONCE, training)
        columns = 2 * AT_ONCE * GENES
        effect = new_effects(rng, column, columns, rho, variance)
        scores = posterior_means(column, columns, carried, estimates(rng, effect, carried), rho, variance)
        places = {"all": copies @ SHARES, **dict(zip(GROUPS, copies.T))}
        for (method, score), place, (measure, counted) in product(scores.items(), REPORTED, ((PART, 1.0), (UNSEEN, carried == 0.0))):
            found.setdefault((place, measure, method), []).append(judged(trait, places[place] * counted, score, effect))
    rows = []
    for (place, measure, method), parts in found.items():
        values = np.concatenate(parts)
        mean, error = float(np.nanmean(values)), float(np.nanstd(values, ddof=1)) / 4.0
        rows.append({"scenario": scenario, "heritability": f"{CAUSAL * GENES * strength / TRAINING:g}", "trained": trained, "people": people, "scored": place, "measure": measure,
                     "what": method, "predicted": round(mean, 4), "low": round(max(mean - 2.0 * error, 0.0), 4), "high": round(min(mean + 2.0 * error, 1.0), 4)})
    return rows


SPREAD = "scenario", "heritability", "trained", "people", "scored", "what", "mean", "between_sets", "between_traits", "sets", "commit"


def spread(task: tuple[str, float, str, int, int]) -> list[dict[str, object]]:
    """How far r2 moves from one set of genes to the next (``between_sets``) and between traits of one set (``between_traits``), as standard deviations."""
    scenario, strength, trained, people, sets = task
    rho, variance = SCENARIOS[scenario], effect_variance(strength)
    rng = np.random.default_rng([20261217, int(strength), people, int(10 * rho), trained == "all"])
    training = people * (SHARES if trained == "all" else np.array([name == trained for name in GROUPS], dtype=np.float64))
    found: dict[tuple[str, str], list[np.ndarray]] = {}
    for _ in range(sets):
        column, trait, copies, carried = draw(rng, 1, training)
        names, column = np.unique(column, return_inverse=True)
        every = (column[None] + names.size * np.arange(AT_ONCE)[:, None]).ravel()
        trait, copies, carried = np.repeat(np.arange(AT_ONCE), column.size), np.tile(copies, (AT_ONCE, 1)), np.tile(carried, AT_ONCE)
        effect = new_effects(rng, every, names.size * AT_ONCE, rho, variance)
        scores = posterior_means(every, names.size * AT_ONCE, carried, estimates(rng, effect, carried), rho, variance)
        for place, mean in {"all": copies @ SHARES, **dict(zip(GROUPS, copies.T))}.items():
            values = {method: judged(trait, mean, score, effect) for method, score in scores.items()}
            values["both less own"], values["both less genes"] = values["both"] - values["own effects only"], values["both"] - values["genes only"]
            for name, value in values.items():
                found.setdefault((place, name), []).append(value)
    rows = []
    for (place, name), parts in found.items():
        values = np.array(parts)
        inside = np.nanvar(values, axis=1, ddof=1).mean()
        between = max(np.nanvar(np.nanmean(values, axis=1), ddof=1) - inside / AT_ONCE, 0.0)
        rows.append({"scenario": scenario, "heritability": f"{CAUSAL * GENES * strength / TRAINING:g}", "trained": trained, "people": people, "scored": place, "what": name,
                     "mean": round(float(np.nanmean(values)), 4), "between_sets": round(float(np.sqrt(between)), 4), "between_traits": round(float(np.sqrt(inside)), 4), "sets": sets})
    return rows


FITTED = {"both": "oracle", "own effects only": "oracle, own effects only", "genes only": "oracle, genes only"}
"""The scores as the study's tables name them."""


def summed(parts: list[tuple[np.ndarray, np.ndarray]], traits: np.ndarray, pooled: bool) -> np.ndarray:
    """What each row of ``traits`` gives together: with ``pooled`` 1 - sum of errors / sum of true squares, otherwise the mean of single values."""
    above, below = (np.concatenate(values)[traits] for values in zip(*parts))
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.0 - above.sum(axis=-1) / below.sum(axis=-1) if pooled else np.nanmean(above / below, axis=-1)


def of_cohort(task: tuple[tuple[str, Path, int, int], str, float, str, int, int]) -> list[dict[str, object]]:
    """The rows for the genes and people of one cohort: over new effects, and for the traits drawn there."""
    (name, root, first, count), scenario, heritability, trained, people, traits = task
    rho, cohort = SCENARIOS[scenario], arms.Cohort.open(root, "truth", people, trained)
    part, records = cohort.table["part"], np.flatnonzero(cohort.table["part"] == VARIANT)
    samples = dict(np.load(root / "samples.npz"))
    column, columns = 2 * cohort.table["gene"] + cohort.table["adds"], 2 * int(cohort.table["gene"].max()) + 2
    variance = heritability / (CAUSAL * float(cohort.dosages(records, np.flatnonzero(~samples["is_test"])).var(axis=1, dtype=np.float64).sum()))

    def residual(values: np.ndarray, basis: np.ndarray) -> np.ndarray:
        """``values`` [people, k] less what the covariates say."""
        return values - basis @ (basis.T @ values)

    def basis(who: np.ndarray) -> np.ndarray:
        return np.linalg.qr(cohort.covariates[who])[0]

    genotypes, tested, inside = cohort.dosages(records, cohort.training), cohort.dosages(records, cohort.test).T.astype(np.float64), basis(cohort.training)
    seen, left = genotypes.any(axis=1), residual(genotypes.T.astype(np.float64), inside)
    squares = np.where(seen, np.square(left).sum(axis=0), 0.0)
    # A set of genes may have been drawn for some of the scenarios only.
    folders = [folder for seed in range(first, first + count) if (folder := root / "study" / f"{scenario}_h{heritability:g}_s{seed}").exists()]
    if not folders:
        return []
    phenotypes, drawn = [], []
    for folder in folders:
        with np.load(folder / "truth.npz") as truth:
            effects = np.zeros(part.size)
            effects[truth["causal"]] = truth["per_allele"]
            phenotypes.append(truth["phenotype"][cohort.training])
        shared = np.zeros(columns)
        shared[column[part == GENE]] = effects[part == GENE]
        drawn.append(effects[records] + shared[column[records]])
    phenotype = residual(np.array(phenotypes).T, inside)
    noise = np.square(phenotype).sum(axis=0) / (people - inside.shape[1])
    measured = np.divide(left.T @ phenotype, squares[:, None], out=np.zeros((records.size, len(folders))), where=seen[:, None])

    group = samples["group"][cohort.test]
    places = {"all": np.arange(group.size), **{str(name): np.flatnonzero(group == index) for index, name in enumerate(samples["group_names"])}}
    everywhere = basis(cohort.test)
    only_unseen = tested[:, ~seen].any(axis=1) & ~tested[:, seen].any(axis=1)

    def assess(effect: np.ndarray, estimate: np.ndarray, error: np.ndarray) -> dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]]:
        """For each trait two numbers whose ratio is r2, or the part of the squares that is not kept. ``effect``, ``estimate`` [variants, traits],
        ``error`` the noise variance of each trait."""
        count = effect.shape[1]
        every = (column[records][:, None] + columns * np.arange(count)).ravel()
        means = posterior_means(every, columns * count, (squares[:, None] / error).ravel(), estimate.ravel(), rho, variance, as_fitted=True)
        result, true = {}, tested @ effect
        for method, values in means.items():
            score = values.reshape(effect.shape)
            given = tested @ score
            one, other = residual(true, everywhere), residual(given, everywhere)
            of_truth, of_score = np.square(one).sum(axis=0), np.square(other).sum(axis=0)
            result["all", "part_r2", FITTED[method]] = np.where(of_score > 1e-18, (one * other).sum(axis=0) ** 2 / np.where(of_score > 1e-18, of_score, 1.0), 0.0), of_truth
            for place, who in places.items():
                for measure, members in (("carriers kept", who), ("unseen kept", who[only_unseen[who]])):
                    result[place, measure, FITTED[method]] = np.square(true[members] - given[members]).sum(axis=0), np.square(true[members]).sum(axis=0)
        for other in ("own effects only", "genes only"):
            with np.errstate(divide="ignore", invalid="ignore"):
                one, two = (np.divide(*result["all", "part_r2", FITTED[method]]) for method in ("both", other))
            more = f"{FITTED['both']} - {FITTED[other]}"
            result["all", "part_r2", more] = one - two, np.ones(count)
            for place, measure in product(places, ("carriers kept", "unseen kept")):
                (left_both, squares_true), (left_other, _same) = (result[place, measure, FITTED[method]] for method in ("both", other))
                result[place, measure, more] = squares_true - (left_other - left_both), squares_true
        return result

    rng = np.random.default_rng([20261218, len(name), int(1e4 * heritability), people, int(10 * rho), trained == "all"])
    many: dict[tuple[str, str, str], list[tuple[np.ndarray, np.ndarray]]] = {}
    for _ in range(0, traits, AT_ONCE):
        every = (column[records][:, None] + columns * np.arange(AT_ONCE)).ravel()
        effect = new_effects(rng, every, columns * AT_ONCE, rho, variance)
        error = np.full(AT_ONCE, noise.mean())
        estimate = estimates(rng, effect, (squares[:, None] / error).ravel())
        for key, values in assess(effect.reshape(-1, AT_ONCE), estimate.reshape(-1, AT_ONCE), error).items():
            many.setdefault(key, []).append(values)
    these, rows = assess(np.array(drawn).T, measured, noise), []
    sets, every = rng.integers(0, traits, (2_000, len(folders))), np.arange(len(folders))
    without_one = np.array([np.delete(every, index) for index in every])
    for (place, measure, what), parts in many.items():
        pooled, of_these = measure != "part_r2", [these[place, measure, what]]
        low, high = np.nanquantile(summed(parts, sets, pooled), (0.025, 0.975))
        row = {"predicted": float(summed(of_these, every, pooled)), "se": float(np.std(summed(of_these, without_one, pooled)) * np.sqrt(every.size - 1)) if every.size > 1 else np.nan, "low": float(low), "high": float(high)}
        rows.append({"scenario": f"{scenario}{name}", "heritability": f"{heritability:g}", "trained": trained, "people": people, "scored": place, "measure": measure, "what": what}
                    | {column: round(value, 4) for column, value in row.items()})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("of", choices=("law", "spread", "cohort"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--set", nargs=4, action="append", default=[], metavar=("NAME", "ROOT", "FIRST", "COUNT"), help="cohort: what follows the scenario's name, the set of genes, its seeds")
    parser.add_argument("--studies", nargs="+", default=["all:10000", "EUR:10000", "all:99999"], help="who trains, and how many")
    parser.add_argument("--traits", type=int, help="law: 10,000 traits; spread: 400 sets of genes; cohort: 1,000 traits")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.of == "cohort" and not args.set:
        parser.error("cohort needs --set")
    studies = [(trained, int(people)) for trained, people in (study.split(":") for study in args.studies)]
    predicted = (*PREDICTED[:-1], "se", "low", "high", "commit")
    make, columns, traits = {"law": (case, predicted, 10_000), "spread": (spread, SPREAD, 400), "cohort": (of_cohort, predicted, 1_000)}[args.of]
    settings = product((1.0, 10.0), studies, SCENARIOS)
    tasks = [(scenario, strength, trained, people, args.traits or traits) for strength, (trained, people), scenario in settings]
    if args.of == "cohort":
        tasks = [((name, Path(root), int(first), int(count)), scenario, CAUSAL * GENES * strength / TRAINING, *rest) for (name, root, first, count), (scenario, strength, *rest) in product(args.set, tasks)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for part in pool.map(make, tasks) for row in part]
    args.out.write_text(table_text(columns, rows), encoding="utf-8")


if __name__ == "__main__":
    main()
