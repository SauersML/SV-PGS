"""What will the simulated study find when a score trained in Europeans is used in other ancestries? Calculated beforehand.

The study (``prior_study``: ``sv_0`` to ``sv_30``) builds people from real haplotypes of chromosome 22, keeps every SV
and about one in seven other records, and fits scores with and without the SVs. This script predicts its gains without
its genotypes and without its fits. The haplotypes come from simulated family trees (``tagging_theory``: Jouganous et al.
2017), with the study's numbers of donors and its own way of putting people together (``cohort.haplotype_path``). Any
variant can stand for an SV here, as an SV that arose once is a mutation like any other. Then:

1. each stand-in is predicted from the thinned records around it, learned in European people, and the prediction is
   measured in Europeans, East Asians and admixed Africans;
2. ``sv_abroad`` says what a score learns of its effect with and without its genotype, given that prediction, the
   people, the heritability and the true prior;
3. all causal records together give each arm's r2 with the true genetic value in each group.

Not in it: South Asians and admixed Americans (the published history has neither), SVs that arose more than once, errors
in the SV's genotype, causal neighbours, and everything a fit loses against the exact posterior.

It writes the gains to ``predicted.tsv`` too, which ``theory_score`` reads. With ``--measured`` it puts the study's own R2 of its SVs (``prior_study/tagging.py``) beside the first step's.

    uv run --with stdpopsim python -m benchmarks.sv_study_prediction --out <folder> --workers 16
    ... --measured <tagging>/tagging.tsv
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.prior_study.cohort import GROUPS, MINIMUM_DONOR_COUNT, SUPERPOPS, haplotype_path
from benchmarks.prior_study.traits import ALPHA
from benchmarks.sv_abroad import effects, shared_and_spread
from benchmarks.tagging_theory import MODEL, predict

DONORS = {"YRI": 400, "CEU": 300, "CHB": 300}
"""People whose haplotypes make up the others: 60% of the panel's founders of each ancestry, about."""
ANCESTRY = {"YRI": "AFR", "CEU": "EUR", "CHB": "EAS"}
SCORED = ("EUR", "EAS", "AFR_admixed")
COHORT_WEIGHTS = {"EUR": 0.35, "EAS": 0.35, "AFR_admixed": 0.30}
"""For a record's frequency in the whole cohort, on which the traits' effects depend. South Asians count half as Europeans
and half as East Asians, admixed Americans likewise."""
LENGTH, SEGMENT = 600_000, 5_000
UNEVEN = 0.35
"""Shape of the gamma law of the recombination rates of 5-kb segments. With it a tenth of the sequence holds about half of
the crossovers and three tenths about nine tenths, as in people (Myers et al. 2005; HapMap)."""
THINNING = 7.4
"""One in so many of the panel's other records is in the study's set (72,332 of 5 Mb, 9,824 kept)."""
STAND_INS = 60
TESTED, CHOOSING = 1_500, 1_000
SMALL, SVS = 9_824, 176
"""The study's records in 5 Mb."""
CAUSAL = 0.01
KINDS = ("sv_without", "sv_guessed", "sv_with", "other")
"""What a score holds of a variant: an SV without its genotype, one replaced by its best guess from SNPs with European
weights, one with its genotype, and another record with its genotype."""
SETTINGS = (
    *((10_000, heritability, often, (10.0,)) for heritability in (0.05, 0.005, 0.0008) for often in (0.1, 0.01)),
    (10_000, 0.05, 0.01, (1.0, 3.0, 30.0)),
    *((16_000, heritability, 0.01, (10.0, 30.0)) for heritability in (0.05, 0.005, 0.0008)),
)
"""People, heritability, the share of SVs that are causal, and how many times another record's variance a causal SV has."""
PREDICTED = {"share": "sv_share", "without": "r2_without_svs", "per_share": "gain_per_share", "over_guess": "gain_per_share_over_guess"}
EDGES = (0.0, 0.01, 0.05, 0.5001)
TAGGED = (-1.0, 0.2, 0.5, 0.8, 1.0)


def one_draw(task: tuple[int, int, float]) -> list[dict]:
    """The stand-ins of one simulated region: frequency by group, and how the European prediction does in each group."""
    seed, people, average = task
    import msprime
    import stdpopsim

    rng = np.random.default_rng(seed)
    edges = np.arange(0, LENGTH + SEGMENT, SEGMENT)
    rates = average * rng.gamma(UNEVEN, 1.0 / UNEVEN, edges.size - 1)
    crossovers = msprime.RateMap(position=edges, rate=rates)
    model = stdpopsim.get_species("HomSap").get_demographic_model(MODEL)
    trees = msprime.sim_ancestry(samples=DONORS, demography=model.model, recombination_rate=crossovers, random_seed=seed)
    trees = msprime.sim_mutations(trees, rate=model.mutation_rate, model=msprime.BinaryMutationModel(), discrete_genome=False, random_seed=seed)
    names = {population.metadata.get("id", population.metadata.get("name")): population.id for population in trees.populations()}
    haplotypes, positions = trees.genotype_matrix().astype(np.uint8), trees.tables.sites.position
    copies = haplotypes.sum(axis=1)
    enough = np.minimum(copies, haplotypes.shape[1] - copies) >= MINIMUM_DONOR_COUNT
    haplotypes, positions = haplotypes[enough], positions[enough]
    middle = np.flatnonzero(np.abs(positions - LENGTH / 2) < LENGTH / 4)
    stand_ins = np.sort(rng.choice(middle, min(STAND_INS, middle.size), replace=False))
    others = np.setdiff1d(np.flatnonzero(rng.random(positions.size) < 1.0 / THINNING), stand_ins)
    cm = 100.0 * crossovers.get_cumulative_mass(positions)
    donor_columns = [np.zeros(0, dtype=int)] * len(SUPERPOPS)
    for name, ancestry in ANCESTRY.items():
        donor_columns[SUPERPOPS.index(ancestry)] = trees.samples(population=names[name])

    def drawn(group: str, count: int) -> np.ndarray:
        _superpopulation, mean, generations = GROUPS[group]
        proportions = np.array(mean) * [columns.size > 0 for columns in donor_columns]
        out = np.empty((count, positions.size), dtype=np.uint8)
        for row in out:
            begins, columns, _ancestries = haplotype_path(cm, proportions / proportions.sum(), generations, donor_columns, rng)
            for begin, stop, column in zip(begins, np.append(begins[1:], positions.size), columns):
                row[begin:stop] = haplotypes[begin:stop, column]
        return out.T.astype(np.float32)

    taught = drawn("EUR", 2 * people)
    parts = {"choosing": drawn("EUR", 2 * CHOOSING)} | {group: drawn(group, 2 * TESTED) for group in SCORED}
    varying = taught.var(axis=1) > 0
    tags, targets = others[varying[others]], stand_ins[varying[stand_ins]]
    found = predict(taught[tags], taught[targets], None, {name: (part[tags], part[targets]) for name, part in parts.items()})
    where = {target: index for index, target in enumerate(targets)}
    rows = []
    for site in stand_ins:
        near = np.abs(positions[site] - (edges[:-1] + SEGMENT / 2)) < 10_000
        row = {"seed": seed, "recombination": rates[near].mean(), "frequency_taught": float(taught[site].mean())}
        for group in SCORED:
            row[f"frequency_{group}"] = float(parts[group][site].mean())
            for name in ("r2", "slope"):
                row[f"{name}_{group}"] = float(found[f"{name}_{group}"][where[site]]) if site in where else np.nan
        rows.append(row)
    return rows


def arms(rows: list[dict], people: int, heritability: float, often: float, ratio: float) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Per stand-in what each arm's score holds of it as an SV and as another record, and per group each arm's r2."""
    table = {name: np.array([row[name] for row in rows]) for name in rows[0]}
    everywhere = sum(weight * table[f"frequency_{group}"] for group, weight in COHORT_WEIGHTS.items())
    varies = 2.0 * everywhere * (1.0 - everywhere)
    per_allele = np.maximum(varies, 1e-6) ** ALPHA
    level = heritability / ((SMALL * CAUSAL + SVS * often * ratio) * (per_allele * varies).mean())
    at_home = 2.0 * table["frequency_taught"] * (1.0 - table["frequency_taught"])
    tagging = np.clip(np.nan_to_num(table["r2_EUR"], nan=0.0), 1e-4, 0.999)
    noise = 1.0 - 0.6 * heritability
    parts: dict[str, np.ndarray] = {"tagging": tagging, "recombination": table["recombination"], "frequency_taught": table["frequency_taught"], "seed": table["seed"]}
    for group in SCORED:
        parts[f"variance_{group}"] = level * per_allele * 2.0 * table[f"frequency_{group}"] * (1.0 - table[f"frequency_{group}"])
        for kind in KINDS:
            parts[f"shared_{kind}_{group}"], parts[f"spread_{kind}_{group}"] = np.zeros(len(rows)), np.zeros(len(rows))
    for index in range(len(rows)):
        if at_home[index] == 0.0:
            continue
        for kind in KINDS:
            fold, chance = (1.0, CAUSAL) if kind == "other" else (ratio, often)
            signal = people * level * per_allele[index] * fold * at_home[index] / noise
            hidden = SVS * often / SMALL if kind == "sv_without" else None
            effect, weights = effects(max(signal, 1e-3), tagging[index], chance, kind in ("sv_with", "other"), fold, 8_000, CAUSAL, hidden)
            for group in SCORED:
                home_slope = max(table["slope_EUR"][index], 1e-4) if np.isfinite(table["slope_EUR"][index]) else np.nan
                slope, fit = table[f"slope_{group}"][index], table[f"r2_{group}"][index]
                kept, loose = (slope / home_slope, (2.0 * slope - fit) / max(2.0 * home_slope - table["r2_EUR"][index], 1e-4)) if np.isfinite(slope + fit + home_slope) else (0.0, 0.0)
                parts[f"shared_{kind}_{group}"][index], parts[f"spread_{kind}_{group}"][index] = shared_and_spread(effect, weights, tagging[index], kept, loose)
    return parts, {group: summary(parts, group, often * ratio, np.arange(len(rows))) for group in SCORED}


def summary(parts: dict[str, np.ndarray], group: str, weight: float, chosen: np.ndarray) -> dict[str, float]:
    """r2 without and with the SVs' genotypes, if the SVs are the ``chosen`` stand-ins and the other records all of them.
    ``weight`` is the share of SVs that are causal times a causal SV's variance relative to another record's."""
    variance = parts[f"variance_{group}"]
    small = {name: SMALL * CAUSAL * (variance * parts[f"{name}_other_{group}"]).mean() for name in ("shared", "spread")}
    svs = {name: SVS * weight * (variance[chosen] * parts[f"{name}_{group}"][chosen]).mean() for name in (f"{part}_{kind}" for part in ("shared", "spread") for kind in KINDS[:3])}
    of_svs = SVS * weight * variance[chosen].mean()
    total = SMALL * CAUSAL * variance.mean() + of_svs
    without, guessed, with_svs = ((small["shared"] + svs[f"shared_{arm}"]) ** 2 / ((small["spread"] + svs[f"spread_{arm}"]) * total) for arm in KINDS[:3])
    unlearned = variance[chosen][parts["frequency_taught"][chosen] * (1.0 - parts["frequency_taught"][chosen]) == 0.0].sum() / variance[chosen].sum()
    return {"share": of_svs / total, "without": without, "gain": with_svs - without, "per_share": (with_svs - without) * total / of_svs, "over_guess": (with_svs - guessed) * total / of_svs, "absent": unlearned}


def standard_error(parts: dict[str, np.ndarray], group: str, weight: float, chosen: np.ndarray, name: str) -> float:
    """From leaving out one simulated region at a time."""
    seeds = np.unique(parts["seed"])
    values = []
    for seed in seeds:
        stays = parts["seed"] != seed
        reduced = {key: column[stays] for key, column in parts.items()}
        positions = np.flatnonzero(np.isin(np.flatnonzero(stays), chosen))
        values.append(summary(reduced, group, weight, positions)[name])
    return float(np.sqrt((len(seeds) - 1) * np.var(values)))


def with_error(parts: dict[str, np.ndarray], group: str, weight: float, chosen: np.ndarray, name: str) -> str:
    return f"{summary(parts, group, weight, chosen)[name]:.2f} ({standard_error(parts, group, weight, chosen, name):.2f})" if chosen.size >= 10 else "-"


def report(rows: list[dict]) -> tuple[str, list[dict]]:
    """The tables to read, and each prediction as a row."""
    lines, predictions = [], []
    for people, heritability, often, ratios in SETTINGS:
        lines += ["", f"{people:,} Europeans teach the score, h2 {heritability:g}, {100 * often:g}% of the SVs are causal. Gain in r2 with the true genetic value per share of the genetic variance in SVs.", "",
                  "| a causal SV's variance | scored in | SVs' share | r2 without SVs | gain | gain per share | beyond a guess from SNPs | SVs' variance absent in the training people |", "|---|---|---|---|---|---|---|---|"]
        for ratio in ratios:
            parts, found = arms(rows, people, heritability, often, ratio)
            everyone = np.arange(len(rows))
            for group in SCORED:
                one = found[group]
                setting = {"people": people, "heritability": heritability, "svs_causal": often, "times": ratio, "scored": group}
                predictions += [{**setting, "quantity": quantity, "value": f"{one[name]:.5g}", "error": f"{standard_error(parts, group, often * ratio, everyone, name):.5g}"} for name, quantity in PREDICTED.items()]
                lines.append(f"| {ratio:g} times | {group} | {one['share']:.3f} | {one['without']:.3f} | {one['gain']:.4f} | {with_error(parts, group, often * ratio, everyone, 'per_share')} | {with_error(parts, group, often * ratio, everyone, 'over_guess')} | {100 * one['absent']:.0f}% |")
            if ratio == 10.0 and heritability == 0.05:
                minor = np.minimum(parts["frequency_taught"], 1.0 - parts["frequency_taught"])
                split = [(f"in Europeans {100 * low:g} to {100 * min(high, 0.5):g}%", (minor > low) & (minor <= high)) for low, high in zip(EDGES, EDGES[1:])]
                split += [(f"predicted at home with R2 {max(low, 0):g} to {high:g}", (minor > 0) & (parts["tagging"] > low) & (parts["tagging"] <= high)) for low, high in zip(TAGGED, TAGGED[1:])]
                lines += ["", f"The same per share by the SV's kind, {ratio:g} times:", "", "| if all SVs were | of the stand-ins | " + " | ".join(SCORED) + " |", "|---|---|" + "---|" * len(SCORED)]
                for label, members in split:
                    chosen = np.flatnonzero(members)
                    lines.append(f"| {label} | {100 * members.mean():.0f}% | " + " | ".join(with_error(parts, group, often * ratio, chosen, "per_share") for group in SCORED) + " |")
                lines.append("")
    table = {name: np.array([row[name] for row in rows]) for name in rows[0]}
    strong = table["r2_EUR"] > 0.2
    lines += ["", "Part of the tags' covariance with the SV that is kept, for SVs predicted with R2 above .2 at home, weighted by it:"]
    for group in SCORED[1:]:
        there = strong & (np.minimum(table[f"frequency_{group}"], 1 - table[f"frequency_{group}"]) > 0.005)
        lines.append(f"{group}: {np.average(table[f'slope_{group}'][there] / table['slope_EUR'][there], weights=table['r2_EUR'][there]):.2f}, of {there.sum()} SVs")
    return "\n".join(lines), predictions


def average(values: np.ndarray) -> str:
    """The mean and its standard error over variants, as if they were unlinked, and their number."""
    return f"{values.mean():.2f} ({values.std(ddof=1) / np.sqrt(values.size):.2f}), {values.size}" if values.size > 2 else f"-, {values.size}"


def beside(rows: list[dict], measured: Path) -> str:
    """The calculated R2 of the stand-ins and the measured R2 of the study's SVs, both with weights learned in Europeans."""
    with open(measured) as handle:
        lines = list(csv.DictReader(handle, delimiter="\t"))
    kinds = np.array([line["svtype"] or "none" for line in lines])
    real = {group: (np.array([float(line[f"frequency_{group}"]) for line in lines]), np.array([float(line[f"cohort_european_{group}"]) for line in lines])) for group in (*SCORED, "SAS", "AMR_admixed")}
    drawn = {group: (np.array([row[f"frequency_{group}"] for row in rows]), np.array([row[f"r2_{group}"] for row in rows])) for group in SCORED}
    total = np.array([float(line["frequency"]) for line in lines])
    everywhere = {"measured": total, "calculated": sum(weight * drawn[group][0] for group, weight in COHORT_WEIGHTS.items())}
    sides = {"calculated": drawn, "measured": real}

    def common(side: str, group: str, least: float) -> np.ndarray:
        frequency, fit = sides[side][group]
        return (np.minimum(frequency, 1.0 - frequency) >= least) & np.isfinite(fit)

    out = ["", "R2 at home, in Europeans, by frequency there: mean (standard error), number of variants; share above 0.8; share below 0.5", "", "| | calculated | measured |", "|---|---|---|"]
    for low, high in ((0.0025, 0.01), (0.01, 0.05), (0.05, 0.5001)):
        cells = []
        for side in sides:
            frequency, fit = sides[side]["EUR"]
            values = fit[common(side, "EUR", low) & (np.minimum(frequency, 1.0 - frequency) < high)]
            cells.append(f"{average(values)}; {(values > 0.8).mean():.2f}; {(values < 0.5).mean():.2f}")
        out.append(f"| {100 * low:g} to {100 * min(high, 0.5):g}% | " + " | ".join(cells) + " |")
    out += ["", "The same for measured SVs of at least 5% by kind:", ""]
    for kind in np.unique(kinds):
        out.append(f"{kind}: {average(real['EUR'][1][common('measured', 'EUR', 0.05) & (kinds == kind)])}")
    out += ["", "What the same weights leave open, 1 - R2, by R2 at home, for variants of at least 1% in both groups: mean with R2 cut at -1 (standard error), number; median", "",
            "| R2 at home | group | calculated | measured |", "|---|---|---|---|"]
    for low, high in zip(TAGGED, TAGGED[1:]):
        for group in ("EUR", *(name for name in real if name != "EUR")):
            cells = []
            for side in sides:
                if group not in sides[side]:
                    cells.append("not calculated")
                    continue
                home = sides[side]["EUR"][1]
                values = 1.0 - np.maximum(sides[side][group][1][common(side, "EUR", 0.01) & common(side, group, 0.01) & (home > low) & (home <= high)], -1.0)
                cells.append(f"{average(values)}; {np.median(values):.2f}" if values.size else "none")
            out.append(f"| {max(low, 0):g} to {high:g} | {group} | " + " | ".join(cells) + " |")
    out += ["", "Share of the SVs' genetic variance in a group that belongs to SVs the Europeans don't carry:", ""]
    for group in real:
        cells = []
        for side in sides:
            if group in sides[side]:
                frequency, home = sides[side][group][0], sides[side]["EUR"][0]
                variance = np.maximum(2.0 * everywhere[side] * (1.0 - everywhere[side]), 1e-6) ** ALPHA * 2.0 * frequency * (1.0 - frequency)
                cells.append(f"{side} {variance[home * (1.0 - home) == 0.0].sum() / variance.sum():.2f}")
        out.append(f"{group}: " + ", ".join(cells))
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=30)
    parser.add_argument("--people", type=int, default=10_000)
    parser.add_argument("--average", type=float, default=2e-8, help="mean recombination per base pair; chromosome 22 has about 2 cM per Mb")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--measured", type=Path, help="the study's tagging.tsv: print only the comparison of R2")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for part in pool.map(one_draw, [(1000 + draw, args.people, args.average) for draw in range(args.draws)]) for row in part]
    tables = {"sv_study_prediction.csv": (rows, ",")}
    if args.measured:
        text = beside(rows, args.measured)
    else:
        text, predictions = report(rows)
        tables["predicted.tsv"] = predictions, "\t"
    for name, (lines, delimiter) in tables.items():
        with open(args.out / name, "w", newline="") as handle:
            writer = csv.DictWriter(handle, lines[0], delimiter=delimiter, lineterminator="\n")
            writer.writeheader()
            writer.writerows(lines)
    (args.out / "sv_study_prediction.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
