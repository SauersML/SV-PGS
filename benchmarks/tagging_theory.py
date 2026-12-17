"""How well should SNPs predict a structural variant? Calculated from human history alone, with nothing fitted to data.

A variant that arose once sits on one branch of the local family tree of all haplotypes. A SNP on the same branch tags it
until recombination separates them, so tagging is a race between mutation and recombination. A variant that mutates again
and again (repeats, multi-copy variants) loses part of its tags to every new mutation. This script draws such trees with
recombination from a published history of an African and a European population (Jouganous et al. 2017, through stdpopsim),
puts variants on them, and predicts each from the SNPs around it, as ``prior_study/tagging.py`` does with real people:

- ``once``: variants that arose once, neutral. They are the tree's own mutations, each predicted from all others.
- ``again``: copy numbers that go up or down by one, at a given rate per generation.

R2 is always 1 - Var(z - x't) / Var(z) in haplotypes that the weights did not see: in the population they were learned
in and, with the same weights, in the other one. ``kept`` is the covariance of the variant with its prediction, per
variance of the variant, in the other population over that at home. ``law`` is exp(-2 c t), the part of a tag's covariance
that remains t generations after a split at recombination fraction c, for the variant's best single tag.

``left`` and ``right`` are the squared correlations with the best single SNP on each side. If only SNPs on the variant's
own branch counted, their share below x would be x^k and the mean of -log would be 1/k, with k = mutation rate x branch
length / (2 x recombination rate x age). ``two tags`` is what those two SNPs predict if correlations multiply along the
sequence: 1 - (1 - left)(1 - right) / (1 - left x right). What all SNPs predict beyond it comes from other branches.

The penalty is chosen for the population the weights were learned in, and with many people it is weak. Such weights can
cancel each other at home and not elsewhere. ``strong`` keeps the strongest penalty and ``two`` uses the best SNP on each
side only: what they lose in the other population is lost to recombination and drift, not to the weights.

    uv run --with stdpopsim python -m benchmarks.tagging_theory --out <folder> --workers 16
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import linalg

MODEL = "OutOfAfrica_4J17"
POPULATIONS = ("CEU", "YRI")
LENGTH = 200_000
"""Base pairs of one draw; the variants to predict lie in its middle half."""
RATES = (1e-9, 3e-9, 1e-8, 3e-8, 1e-7)
"""Recombination per base pair and generation; the genome's average is about 1.2e-8."""
PEOPLE = (2_100, 10_000)
"""People whose haplotypes teach the weights."""
TESTED, CHOOSING = 1_500, 1_000
"""People who test the prediction, and people who choose its penalty."""
PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1)
"""Ridge penalties on standardized records, per haplotype."""
FEWEST = 3
"""Minor alleles among the taught haplotypes that make a record usable, as a tag or as a variant to predict."""
EDGES = (0.001, 0.01, 0.05, 0.5)
"""Bins of the minor allele frequency at home."""
PER_BIN = 25
"""Variants of each bin that one draw predicts."""
REPEAT_RATES = (1e-6, 1e-5, 1e-4, 1e-3)
REPEAT_SITES = 8
GENERATIONS = 119_000 / 29
"""Since the split between the two populations in the same model."""


def left_out(gram: np.ndarray, rows: np.ndarray, penalty: float) -> np.ndarray:
    """[records, rows]: each row's ridge weights on all other records, from one inverse of the whole Gram matrix."""
    ridge = gram.copy()
    ridge[np.diag_indices_from(ridge)] += penalty
    unit = np.zeros((len(gram), rows.size))
    unit[rows, np.arange(rows.size)] = 1.0
    inverse = linalg.cho_solve(linalg.cho_factor(ridge, lower=True, overwrite_a=True, check_finite=False), unit, check_finite=False)
    weights = -inverse / inverse[rows, np.arange(rows.size)]
    weights[rows, np.arange(rows.size)] = 0.0
    return weights


def explained(truth: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """1 - Var(z - x't) / Var(z) by row; not a number where the variant doesn't vary."""
    total = truth.var(axis=1)
    return 1.0 - np.divide((truth - predicted).var(axis=1), total, out=np.full(total.size, np.nan), where=total > 0)


def slope(truth: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    total = truth.var(axis=1)
    shared = ((truth - truth.mean(axis=1, keepdims=True)) * predicted).mean(axis=1)
    return np.divide(shared, total, out=np.full(total.size, np.nan), where=total > 0)


def predict(taught: np.ndarray, targets: np.ndarray, own: np.ndarray | None, parts: dict[str, tuple[np.ndarray, np.ndarray]],
            positions: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Each target's R2 and slope in every part, and its squared correlation with every single tag [records, targets]. ``taught`` [records, haplotypes] are the tags, ``own`` the targets' rows
    among them if they are records themselves, and ``parts`` the other people's tags and targets by name. The penalty, or
    the best single tag instead of all, is the choice that does best in the part ``choosing``. ``strong`` is the R2 with
    the strongest penalty, and ``two`` with the best tag on each side if the ``positions`` of tags and targets are given."""
    many = taught.shape[1]
    centre, middle = taught.mean(axis=1, dtype=np.float64)[:, None], targets.mean(axis=1, dtype=np.float64)[:, None]
    # Counts of at most a few million are exact in single precision, so the covariances are exact in double.
    gram, cross = (taught @ taught.T).astype(np.float64) / many - centre * centre.T, (taught @ targets.T).astype(np.float64) / many - centre * middle.T
    spread = np.sqrt(np.diag(gram))[:, None]
    gram, cross = gram / spread / spread.T, cross / spread
    candidates = []
    for penalty in PENALTIES:
        if own is None:
            ridge = gram.copy()
            ridge[np.diag_indices_from(ridge)] += penalty
            weights = linalg.cho_solve(linalg.cho_factor(ridge, lower=True, overwrite_a=True, check_finite=False), cross, check_finite=False)
        else:
            weights = left_out(gram, own, penalty) * spread[own, 0]
        candidates.append(weights)
    columns, single = np.arange(len(targets)), np.abs(cross)
    if own is not None:
        single[own, columns] = 0.0
    best = np.argmax(single, axis=0)
    weights = np.zeros_like(cross)
    weights[best, columns] = cross[best, columns]
    candidates.append(weights)
    scaled = {name: ((tags - centre) / spread).astype(np.float32) for name, (tags, _targets) in parts.items()}
    choice = np.nanargmax(np.nan_to_num([explained(parts["choosing"][1], weights.T.astype(np.float32) @ scaled["choosing"]) for weights in candidates], nan=-9.0), axis=0)
    two = np.full_like(cross, np.nan if positions is None else 0.0)
    for column in columns if positions is not None else ():
        where, target = positions[0], positions[1][column]
        pair = [int(np.argmax(np.where(side, single[:, column], -1.0))) for side in (where < target, where > target) if side.any()]
        two[pair, column] = np.linalg.solve(gram[np.ix_(pair, pair)] + 1e-6 * np.eye(len(pair)), cross[pair, column])
    weights = np.stack(candidates)[choice, :, columns].T.astype(np.float32)
    out: dict[str, np.ndarray] = {"best": best, "single": np.square(single) / np.maximum(targets.var(axis=1, dtype=np.float64), 1e-12)}
    for name, (_tags, truth) in parts.items():
        predicted = weights.T @ scaled[name]
        out |= {f"r2_{name}": explained(truth, predicted), f"slope_{name}": slope(truth, predicted)}
        out |= {f"{kind}_{name}": explained(truth, other.T.astype(np.float32) @ scaled[name]) for kind, other in (("strong", candidates[len(PENALTIES) - 1]), ("two", two))}
    return out


def one_draw(task: tuple[float, str, int]) -> list[dict]:
    rate, home, seed = task
    import msprime
    import stdpopsim

    model = stdpopsim.get_species("HomSap").get_demographic_model(MODEL)
    away = POPULATIONS[1 - POPULATIONS.index(home)]
    count = {home: max(PEOPLE) + CHOOSING + TESTED, away: TESTED}
    trees = msprime.sim_ancestry(samples=count, demography=model.model, sequence_length=LENGTH, recombination_rate=rate, random_seed=seed)
    names = {population.metadata.get("id", population.metadata.get("name")): population.id for population in trees.populations()}
    columns = {name: trees.samples(population=names[name]) for name in POPULATIONS}
    mutated = msprime.sim_mutations(trees, rate=model.mutation_rate, model=msprime.BinaryMutationModel(), discrete_genome=False, random_seed=seed)
    positions, haplotypes = mutated.tables.sites.position, mutated.genotype_matrix().astype(np.float32)
    taught_all = 2 * max(PEOPLE)
    choosing, home_test, away_test = columns[home][taught_all : taught_all + 2 * CHOOSING], columns[home][taught_all + 2 * CHOOSING :], columns[away]
    rng = np.random.default_rng(seed)
    everyone = haplotypes[:, columns[home]].mean(axis=1)
    minor = np.minimum(everyone, 1.0 - everyone)
    middle = np.abs(positions - LENGTH / 2) < LENGTH / 4
    chosen = []
    for low, high in zip(EDGES, EDGES[1:]):
        members = np.flatnonzero(middle & (minor >= low) & (minor < high))
        chosen.append(rng.permutation(members)[:PER_BIN])
    chosen = np.sort(np.concatenate(chosen))
    repeats, repeat_rates = [], []
    for repeat_rate in REPEAT_RATES:
        for site in rng.integers(LENGTH // 4, 3 * LENGTH // 4, REPEAT_SITES):
            where = msprime.RateMap(position=[0, site, site + 1, LENGTH], rate=[0, repeat_rate, 0])
            stepped = msprime.sim_mutations(trees, rate=where, model=msprime.SMM(lo=1, hi=60), random_seed=int(rng.integers(1, 2**31)))
            for variant in stepped.variants():
                copies = np.array([float(allele) if allele is not None else np.nan for allele in variant.alleles])[variant.genotypes]
                if copies[columns[home]].var() > 0:
                    repeats.append(copies.astype(np.float32))
                    repeat_rates.append(repeat_rate)
    repeated = np.array(repeats, dtype=np.float32).reshape(len(repeats), trees.num_samples)
    rows = []
    for people in PEOPLE:
        taught = columns[home][: 2 * people]
        carriers = haplotypes[:, taught].sum(axis=1)
        usable = np.minimum(carriers, taught.size - carriers) >= FEWEST
        index = np.cumsum(usable) - 1
        tags = haplotypes[usable]
        targets = chosen[usable[chosen]]
        parts = {"choosing": choosing, "home": home_test, "away": away_test}
        common = {"recombination": rate, "home": home, "people": people, "seed": seed}
        where = positions[usable]
        once = predict(tags[:, taught], haplotypes[np.ix_(targets, taught)], index[targets], {name: (tags[:, part], haplotypes[np.ix_(targets, part)]) for name, part in parts.items()}, (where, positions[targets]))
        for k, target in enumerate(targets):
            distance = abs(where[once["best"][k]] - positions[target])
            away_frequency = float(haplotypes[target, away_test].mean())
            left, right = (float(once["single"][side, k].max(initial=1e-6)) for side in (where < positions[target], where > positions[target]))
            rows.append(common | {"kind": "once", "rate": 0.0, "frequency": minor[target], "frequency_away": min(away_frequency, 1 - away_frequency), "distance": distance, "left": left, "right": right,
                                  "law": np.exp(-2.0 * rate * distance * GENERATIONS)} | {name: once[name][k] for name in once if name not in ("best", "single")})
        varying = np.flatnonzero(repeated[:, taught].var(axis=1) > 0) if len(repeated) else np.zeros(0, dtype=int)
        if varying.size:
            again = predict(tags[:, taught], repeated[np.ix_(varying, taught)], None, {name: (tags[:, part], repeated[np.ix_(varying, part)]) for name, part in parts.items()})
            for k, target in enumerate(varying):
                rows.append(common | {"kind": "again", "rate": repeat_rates[target], "frequency": float(repeated[target, columns[home]].var()), "frequency_away": float(repeated[target, away_test].var()),
                                      "distance": np.nan, "left": np.nan, "right": np.nan, "law": np.nan} | {name: again[name][k] for name in again if name not in ("best", "single")})
    return rows


def mean_and_error(values: np.ndarray, seeds: np.ndarray) -> str:
    """The mean and its standard error, with draws, not variants, as the independent units."""
    kept = np.isfinite(values)
    if np.unique(seeds[kept]).size < 3:
        return "-"
    units = np.array([[values[kept & (seeds == seed)].sum(), (kept & (seeds == seed)).sum()] for seed in np.unique(seeds[kept])])
    mean = units[:, 0].sum() / units[:, 1].sum()
    error = np.sqrt(np.square(units[:, 0] - mean * units[:, 1]).sum() * len(units) / (len(units) - 1)) / units[:, 1].sum()
    return f"{mean:.2f} ({error:.2f})"


def report(rows: list[dict]) -> str:
    table = {name: np.array([row[name] for row in rows]) for name in rows[0]}
    lines = []

    def add(title: str, groups: list[tuple[str, np.ndarray]], value) -> None:
        lines.extend(["", title, "", "| | " + " | ".join(f"{rate * 1e8:g} cM/Mb" for rate in RATES) + " |", "|---|" + "---|" * len(RATES)])
        for label, members in groups:
            lines.append(f"| {label} | " + " | ".join(mean_and_error(value(members & (table["recombination"] == rate)), table["seed"][members & (table["recombination"] == rate)]) for rate in RATES) + " |")

    def bins(base: np.ndarray) -> list[tuple[str, np.ndarray]]:
        return [(f"{100 * low:g} to {100 * high:g}%", base & (table["frequency"] >= low) & (table["frequency"] < high)) for low, high in zip(EDGES, EDGES[1:])]

    once, again = table["kind"] == "once", table["kind"] == "again"
    for home in POPULATIONS:
        for people in PEOPLE:
            here = (table["home"] == home) & (table["people"] == people)
            add(f"R2 of variants that arose once, by frequency; {people:,} people, {home}", bins(once & here), lambda m: np.maximum(table["r2_home"][m], 0.0))
            add(f"R2 of copy numbers, by new mutations per generation; {people:,} people, {home}", [(f"{rate:g}", again & here & (table["rate"] == rate)) for rate in REPEAT_RATES], lambda m: np.maximum(table["r2_home"][m], 0.0))
    people = max(PEOPLE)
    for home in POPULATIONS:
        here = once & (table["home"] == home) & (table["people"] == people)
        shared = here & (table["frequency_away"] >= 0.01) & (table["slope_home"] > 0.05)
        left, right = np.minimum(table["left"], 1.0 - 1e-9), np.minimum(table["right"], 1.0 - 1e-9)
        add(f"R2 of two tags, the best on each side, {home}", bins(here), lambda m: 1.0 - (1.0 - left[m]) * (1.0 - right[m]) / (1.0 - left[m] * right[m]))
        add("Mean of -log of the squared correlation with the best tag of one side: 1/k", bins(here), lambda m: -0.5 * (np.log(left[m]) + np.log(right[m])))
        for bound in (0.2, 0.5, 0.8):
            add(f"Share of the sides whose best tag is below {bound}: {bound}^k", bins(here), lambda m: 0.5 * ((left[m] < bound).astype(float) + (right[m] < bound)))
        add(f"R2 in the other population with the weights of {home}; variants of at least 1% there", bins(shared), lambda m: table["r2_away"][m])
        add("The same variants at home", bins(shared), lambda m: table["r2_home"][m])
        for kind, label in (("strong", f"the penalty {PENALTIES[-1]:g} for all"), ("two", "the best tag on each side only")):
            for place, where in (("away", "in the other population"), ("home", "at home")):
                add(f"The same variants {where}, {label}", bins(shared), lambda m, name=f"{kind}_{place}": table[name][m])
        for name, value in (("kept", lambda m: table["slope_away"][m] / table["slope_home"][m]), ("law", lambda m: table["law"][m])):
            add(f"{name}, weights of {home}", bins(shared), value)
        add(f"Share of the variants of {home} that are below 0.1% in the other population", bins(here), lambda m: (table["frequency_away"][m] < 0.001).astype(float))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=12)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = [(rate, home, 1 + draw + args.draws * (place + len(RATES) * side)) for draw in range(args.draws) for place, rate in enumerate(RATES) for side, home in enumerate(POPULATIONS)]
    rows: list[dict] = []
    with ProcessPoolExecutor(args.workers) as pool:
        for part in pool.map(one_draw, tasks):
            rows += part
            print(f"{len(rows)} rows", flush=True)
            with open(args.out / "tagging_theory.csv", "w", newline="") as handle:
                writer = csv.DictWriter(handle, rows[0])
                writer.writeheader()
                writer.writerows(rows)
    text = report(rows)
    (args.out / "tagging_theory.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
