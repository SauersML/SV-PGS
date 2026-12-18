"""What is published about people's traits, as a prior on the learned law's own numbers, and what it says of given laws.

    uv run python -m benchmarks.prior_study.law_prior table --out FOLDER
    uv run python -m benchmarks.prior_study.law_prior laws --cohort COHORT --prior PRIOR --out FOLDER --normal=PLACE,WIDTH ... --acting COUNT ...

**Shape.** Laws of different forms (one log-normal, a share that acts) are compared by a number that has been estimated in people without assuming a form: the effective number of associated variants of O'Connor et al.,

    Ma = h^4 / sum over records j, k of v_j r_jk^2 v_k,        h^2 = sum of v_j,

with v_j the variance a record explains and r their correlation. n equal effects far apart have Ma = n. ``laws`` draws the variances from a law on a cohort's own records, keeps those from a frequency of 5 % on, as
the paper does, and counts what is there: a log-normal's own moments hang on records so large that none of them occurs among the ones at hand. A region's Ma times ``AUTOSOMES`` over its megabases is a genome's.
Ma speaks of common SNPs only: that rarer records and structural variants have the width of the common ones is an assumption.

**Split over sizes.** A few large effects set Ma, and laws with one Ma can differ in what the middle ones carry. So ``laws`` counts a second published number beside it, the share of the common records' heritability in
the largest 1 % and .1 % of a genome's 1.07 million (130 and 13 in 35 megabases). It is shown and has no vote: it comes from another model of the same traits and isn't independent of Ma. The paper counts independent
variants; where a law lets all records of a linked group act, its share here is too low.

**Votes.** For each law: the prior's log density of its Ma, of its power of the frequency and of its exons' enrichment, less those of the first law. The level isn't counted: a made-up trait's heritability a megabase is
a matter of design.

PRIOR is the solution that ``prior_regions.py`` saves for a law ``normal:PLACE:WIDTH``: the records of a fit (``store_rows``), their log variances (``log_scale``) and the lattice (``nodes``). A law is one log-normal at PLACE with WIDTH, the law that the cohort's trait was
drawn from, or COUNT equal effects anywhere, with ``POWER`` over frequency.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from benchmarks.prior_study.published_prior import POWER, POWER_SPREAD

AUTOSOMES, COMMON = 2_880, 0.05
O_CONNOR = {
    "disease": {"schizophrenia": 4.14, "cardiovascular disease": 3.81, "inflammatory bowel disease": 3.60, "eczema": 3.20, "asthma": 3.12, "rheumatoid arthritis": 3.03, "autoimmune disease": 2.93, "Alzheimer": 2.90, "type 2 diabetes": 2.85},
    "measured": {
        "number of children": 4.50, "smoking": 4.11, "college": 4.08, "morning person": 4.02, "age at first birth": 3.99, "neuroticism": 3.99, "vital capacity": 3.87, "blood pressure": 3.81, "body mass index": 3.78, "height": 3.56,
        "waist-hip ratio": 3.50, "age at menarche": 3.47, "FEV1/FVC": 3.38, "white cells": 3.30, "eosinophils": 3.05, "platelets": 2.97, "heel bone density": 2.90, "red cell width": 2.70, "red cells": 2.67, "platelet width": 2.64,
        "balding": 2.59, "age at menopause": 2.55, "sunburn": 1.99, "red hair": 1.02},
}
"""log10 of Ma for variants from 5 % on, without the MHC region (preprint, bioRxiv 420497, table 1). A genome in which every variant acts has 4.69."""
ZHANG = {
    "measured": {
        "age at menarche": (13_200, 380, 0.047, 0.088), "body mass index": (15_000, 100, 0.017, 0.179), "height": (9_500, 900, 0.132, 0.192), "hip": (11_900, 270, 0.022, 0.114), "waist": (12_800, 200, 0.016, 0.102),
        "waist-hip ratio": (9_200, 200, 0.013, 0.071), "HDL": (10_500, 190, 0.029, 0.078), "LDL": (9_300, 130, 0.029, 0.082), "cholesterol": (6_400, 160, 0.036, 0.086), "triglycerides": (9_500, 60, 0.014, 0.094),
        "birth length": (2_700, 0, 0, 0.149), "birth weight": (5_500, 300, 0.027, 0.078), "head circumference": (5_300, 0, 0, 0.300), "childhood IQ": (51_000, 0, 0, 0.238),
        "cognition": (11_200, 0, 0, 0.117), "intelligence": (14_900, 0, 0, 0.224), "schooling": (19_400, 0, 0, 0.131), "neuroticism": (5_400, 600, 0.005, 0.008)},
    "disease": {
        "Alzheimer": (2_600, 40, 0.075, 0.276), "asthma": (1_600, 30, 0.136, 0.336), "coronary artery disease": (2_500, 20, 0.026, 0.363), "type 2 diabetes": (4_800, 40, 0.079, 0.614), "Crohn": (6_200, 360, 1.380, 1.170),
        "inflammatory bowel disease": (5_600, 390, 0.842, 0.649), "ulcerative colitis": (2_700, 190, 0.565, 0.895), "rheumatoid arthritis": (3_900, 170, 0.292, 0.619), "childhood obesity": (6_100, 50, 0.049, 0.308),
        "autism": (10_400, 0, 0, 0.896), "bipolar disorder": (10_900, 0, 0, 2.030), "major depression": (30_400, 0, 0, 0.367), "schizophrenia": (19_300, 0, 0, 2.100)},
}
"""Zhang et al. 2018, table 1: independent common variants that act, those of them in the class of larger effects, and what each class explains. College completion, measured as yes/no, is left out."""
HAPMAP = 1_070_000
PRINTED = (
    ("share of common variants acting", "disease", 0.007, None, 18, "Zeng 2021, preprint 752527v1; median"),
    ("share of common variants acting", "all", 0.018, None, 44, "Zeng 2021, preprint 752527v1; mean, ends .001 and .05"),
    ("power of the frequency", "all", -0.578, 0.096, 155, "Zeng 2021 (SBayesS); median"),
    ("power of the frequency", "all", -0.65, None, 248, "Prive 2023 (LDpred2-auto); mode, most from -1 to -.3"),
    ("power of the frequency", "all", -0.37, 0.11, None, "BayesS, as quoted by Prive 2023; median"),
    ("power of the frequency", "all", -0.38, 0.08, 25, "Schoech 2019; mean, estimation error taken out of the spread"),
    ("variants that carry 50 % of heritability, of 7.0 million", "all", 8_900, None, 16, "Weissbrod 2020; median, an upper bound; 28 to 2 million"),
    ("variants that carry 95 % of heritability, of 7.0 million", "all", 4_400_000, None, 16, "Weissbrod 2020; median, an upper bound"),
    ("enrichment, conserved (3 % of variants)", "all", 13.29, 0.51, 21, "O'Connor 2019, preprint; spread column: standard error"),
    ("enrichment, conserved (2.6 %)", "all", 13.5, None, 9, "Finucane 2015; 35 % of heritability"),
    ("enrichment, coding (2 %)", "all", 9.38, 0.64, 16, "O'Connor 2019, preprint; standard error"),
    ("enrichment, 3' UTR (1 %)", "all", 4.89, 0.41, 11, "O'Connor 2019, preprint; standard error"),
    ("enrichment, promoter (5 %)", "all", 4.71, 0.48, 12, "O'Connor 2019, preprint; standard error"),
    ("enrichment, transcription start (2 %)", "all", 9.61, 1.00, 10, "O'Connor 2019, preprint; standard error"),
    ("enrichment, enhancer (4 %)", "all", 4.94, 0.34, 19, "O'Connor 2019, preprint; standard error"),
    ("enrichment, super enhancer (2 %)", "all", 7.03, 0.33, 18, "O'Connor 2019, preprint; standard error"),
    ("enrichment, FANTOM5 enhancer (.4 %)", "disease", 37.5, None, 3, "Finucane 2015; three immune diseases, none in other traits"),
    ("enrichment in NUMBER acting, conserved", "all", 14.23, 1.28, 21, "O'Connor 2019, preprint; standard error"),
    ("enrichment in NUMBER acting, coding", "all", 6.63, 0.97, 16, "O'Connor 2019, preprint; standard error"),
    ("enrichment in NUMBER acting, enhancer", "all", 3.22, 0.30, 19, "O'Connor 2019, preprint; standard error"),
    ("enrichment in NUMBER acting, promoter", "all", 2.57, 0.50, 12, "O'Connor 2019, preprint; standard error"),
)
"""Quantity, kind of trait, middle, spread between traits unless the source says otherwise, traits, source."""
EXON, EXON_SPREAD = float(np.log(7.0)), 0.5
"""log enrichment of exons: between coding (9.4) and untranslated (4.9) sequence. The printed standard errors times the root of the number of traits are .2 to .35; ours is wider."""


def top_share(acting: int, large: int, by_large: float, by_small: float, count: float) -> float:
    """The share of heritability in the ``count`` variants that explain the most, of ``acting`` with normal effects in two classes."""
    if acting <= count:
        return 1.0
    classes = [(number, explained) for number, explained in ((large, by_large), (acting - large, by_small)) if number]
    size = [np.sqrt(explained / number) for number, explained in classes]
    edge = brentq(lambda at: sum(number * 2 * norm.sf(at / one) for (number, _), one in zip(classes, size)) - count, 0, 50 * max(size))
    return sum(explained * 2 * (edge / one * norm.pdf(edge / one) + norm.sf(edge / one)) for (_, explained), one in zip(classes, size)) / (by_large + by_small)


def shape_prior(kind: str) -> tuple[float, float]:
    values = np.array(list(O_CONNOR[kind].values()))
    return float(values.mean()), float(values.std(ddof=1))


def write(path: Path, head: tuple[str, ...], rows: list[tuple]) -> None:
    text = "\n".join("\t".join("" if cell is None else f"{cell:.4g}" if isinstance(cell, float) else str(cell) for cell in row) for row in (head, *rows))
    path.write_text(text + "\n")
    print("\n".join(f"{path.stem.upper()} {line}" for line in text.split("\n")), flush=True)


def table(arguments: argparse.Namespace) -> None:
    rows = []
    for kind, traits in O_CONNOR.items():
        values = np.array(list(traits.values()))
        rows.append(("log10 of Ma, the effective number acting", kind, float(np.median(values)), float(values.std(ddof=1)), values.size, f"O'Connor 2019, preprint; mean {values.mean():.2f}, {values.min()} to {values.max()}"))
    for kind, traits in ZHANG.items():
        counts = np.log10([row[0] for row in traits.values()])
        rows.append(("log10 of the number acting, of 1.07 million", kind, float(np.median(counts)), float(counts.std(ddof=1)), counts.size, "Zhang 2018, table 1"))
        model = np.array([np.log10((one + two) ** 2 / ((one**2 / large if large else 0) + two**2 / (acting - large))) for acting, large, one, two in traits.values()])
        rows.append(("log10 of Ma, from the two classes", kind, float(np.median(model)), float(model.std(ddof=1)), model.size, "calculated from Zhang 2018, table 1"))
        for share in (0.01, 0.001, 0.0001):
            top = np.array([top_share(*row, share * HAPMAP) for row in traits.values()])
            rows.append((f"heritability in the top {share:.2%}", kind, float(np.median(top)), float(top.std(ddof=1)), top.size, f"calculated from Zhang 2018, table 1; {top.min():.2f} to {top.max():.2f}"))
        explained = np.log10([row[2] + row[3] for row in traits.values()])
        rows.append(("log10 of heritability" + (" (log odds)" if kind == "disease" else ""), kind, float(np.median(explained)), float(explained.std(ddof=1)), explained.size, "Zhang 2018, table 1"))
    write(arguments.out / "published.tsv", ("quantity", "kind", "middle", "spread", "traits", "source"), rows + list(PRINTED))


def laws(arguments: argparse.Namespace) -> None:
    from benchmarks import simulate
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.dosage_store import StoreRowReader

    prior, records, people = dict(np.load(arguments.prior)), dict(np.load(arguments.cohort / "cohort" / "records.npz")), np.load(arguments.cohort / "cohort" / "people.npz")
    rows, offset = prior["store_rows"], prior["log_scale"]
    sample = np.sort(np.random.default_rng(1).choice(np.flatnonzero(people["training"]), arguments.people, replace=False))
    frequency, kind, exons = records["frequency"][rows], records["kind"][rows], records["in_exon"][rows].astype(bool)
    spread, common, genome = 2 * frequency * (1 - frequency), np.minimum(frequency, 1 - frequency) >= COMMON, AUTOSOMES / arguments.megabases
    acting = int(np.count_nonzero(records["effect"]))
    print("COHORT", rows.size, "records,", int(common.sum()), "common,", int(exons.sum()), "in exons;", int(np.count_nonzero(records["effect"][rows][common])), "of", acting, "acting ones are common; the log variances rise by", round(float(np.polyfit(np.log(spread), offset, 1)[0]), 3), "per log 2p(1 - p), 1 for one variance per allele", flush=True)
    given = {}  # a law's name: what each record is expected to explain, and one draw of what each explains
    for place, width in arguments.normal:
        mass = np.exp(-0.5 * np.square((prior["nodes"] - place) / width))
        mass /= mass.sum()
        given[f"normal {place:g} {width:g}"] = (np.exp(offset) * (mass @ np.exp(prior["nodes"])), lambda rng, mass=mass: np.exp(offset + rng.choice(prior["nodes"], rows.size, p=mass)))
    weight = simulate.causal_weight(kind, exons)
    true = simulate.EFFECT_SCALE[kind] ** 2 * spread**simulate.FREQUENCY_POWER * np.exp(offset)
    for name, count, chance, size in (("the true law", acting, weight, true), *((f"{number} act", number, np.ones(rows.size), spread**POWER * np.exp(offset)) for number in arguments.acting)):
        chance = np.minimum(1.0, count * chance / chance.sum())
        size = size * arguments.heritability / np.sum(chance * size)
        given[name] = (chance * size, lambda rng, chance=chance, size=size: np.where(rng.random(rows.size) < chance, size, 0.0))
    measured = {}
    with DosageStore.open(arguments.cohort / "store") as store:
        reader = StoreRowReader(store, sample)
        for name, (expected, draw_from) in given.items():
            found = []
            for draw in range(arguments.draws):
                variance = draw_from(np.random.default_rng([20261217, draw]))
                mine = np.where(common, variance, 0.0)
                top = np.sort(np.argsort(mine)[::-1][: arguments.largest])
                top = top[mine[top] > 1e-6 * mine.max()]
                values = np.concatenate([reader.read(part).astype(np.float32) for part in np.array_split(rows[top], 1 + top.size // 1_024)])
                values -= values.mean(axis=1, keepdims=True)
                values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-9)
                squares = np.square((values @ values.T).astype(np.float64))
                squares = np.maximum(squares - (1 - squares) / (sample.size - 2), 0)
                np.fill_diagonal(squares, 1.0)
                linked = mine[top] @ squares @ mine[top] + np.square(np.delete(mine, top)).sum()
                order, sizes = np.sort(variance)[::-1], np.sort(mine)[::-1]
                largest = [sizes[: max(1, round(share * HAPMAP / genome))].sum() / sizes.sum() for share in (0.01, 0.001)]
                found.append((variance.sum(), genome * mine.sum() ** 2 / linked, genome * mine.sum() ** 2 / np.square(mine).sum(), order[: rows.size // 100].sum() / order.sum(), *largest))
            low, middle, high = np.quantile(np.array(found), (0.1, 0.5, 0.9), axis=0)
            measured[name] = {
                "expected": float(expected.sum()), "there": float(middle[0]), "Ma": float(middle[1]), "Ma_low": float(low[1]), "Ma_high": float(high[1]), "Ma_without_LD": float(middle[2]), "top_1_percent": float(middle[3]),
                "common_top_1_percent": float(middle[4]), "common_top_0.1_percent": float(middle[5]), "common_top_0.1_percent_low": float(low[5]), "common_top_0.1_percent_high": float(high[5]),
                "power": float(np.polyfit(np.log(spread), np.log(expected / spread), 1)[0]), "exons": float(expected[exons].mean() / expected.mean()),
            }
            print("LAW", name, measured[name], flush=True)
    base, lines = next(iter(measured.values())), []
    for name, row in measured.items():
        votes = [float(norm.logpdf(np.log10(row["Ma"]), *shape_prior(kind)) - norm.logpdf(np.log10(base["Ma"]), *shape_prior(kind))) for kind in ("measured", "disease")]
        votes += [float(norm.logpdf(row["power"], POWER, POWER_SPREAD) - norm.logpdf(base["power"], POWER, POWER_SPREAD)), float(norm.logpdf(np.log(row["exons"]), EXON, EXON_SPREAD) - norm.logpdf(np.log(base["exons"]), EXON, EXON_SPREAD))]
        lines.append((name, *row.values(), *votes))
    write(arguments.out / "laws.tsv", ("law", *base, "vote_shape_measured", "vote_shape_disease", "vote_power", "vote_exons"), lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("table", "laws"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--megabases", type=float, default=35.0)
    parser.add_argument("--heritability", type=float, default=0.05)
    parser.add_argument("--normal", type=lambda text: tuple(map(float, text.split(","))), action="append", default=[], metavar="PLACE,WIDTH")
    parser.add_argument("--acting", type=int, nargs="*", default=[])
    parser.add_argument("--draws", type=int, default=9)
    parser.add_argument("--people", type=int, default=4_000)
    parser.add_argument("--largest", type=int, default=5_000)
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)
    {"table": table, "laws": laws}[arguments.what](arguments)


if __name__ == "__main__":
    main()
