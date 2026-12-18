"""own_table.py OUT.tsv[,OUT.tsv] PRINTED[,PRINTED] [WAY,WAY,...] [TRAIT,TRAIT,...] : how often each way's 90 % ranges hold, how wide they are and what they cost. Only traits that every way has, and of those the named ones. r2 is compared with the second way's."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.averages.type_coverage import SLACK, rows_of

rows = [row for row in rows_of(map(Path, sys.argv[1].split(","))) if row["mean_2"]]
ways = sys.argv[3].split(",") if len(sys.argv) > 3 else ["true law", "package", "own 16", "own 32", "wide 16", "wide 32"]
of_trait = defaultdict(set)
for row in rows:
    of_trait[row["trait"]].add(row["start"])
traits = [trait for trait, has in of_trait.items() if has >= set(ways) and (len(sys.argv) < 5 or trait in sys.argv[4].split(","))]
whole = {row["trait"]: float(row["truth"]) for row in rows if (row["type"], row["quantity"], row["start"]) == ("all", "genetic_variance", ways[0])}
print("TRAITS", len(traits), *traits)

cells = defaultdict(dict)
for row in rows:
    if row["trait"] in whole and (row["quantity"] in ("variance", "share", "ratio_to_small", "variance_beyond_small", "slope_with_frequency") or (row["type"], row["quantity"]) in (("all", "genetic_variance"), ("law", "genetic_variance"), ("law", "acting"))):
        truth, mean, low, high = (float(row[name]) for name in ("truth", "mean", "at_0.05", "at_0.95"))
        scale = whole[row["trait"]] if "variance" in row["quantity"] else 1.0
        slack = SLACK * scale if row["quantity"] in ("variance", "share", "genetic_variance") else 0.0
        cells[row["start"], row["type"], row["quantity"]][row["trait"]] = (low - slack <= truth <= high + slack, truth > high + slack, truth < low - slack, mean, truth, (high / low if low > 0.0 else np.inf) if row["quantity"] == "ratio_to_small" else (high - low) / scale)


def line(way: str, group: str, quantity: str, chosen: list[str]) -> str | None:
    found = [cells[way, group, quantity][trait] for trait in chosen if trait in cells[way, group, quantity]]
    found = [own for own in found if np.isfinite(own[3:5]).all() and not np.isnan(own[5])]
    if not found:
        return None
    held, above, below, means, truths, widths = np.array(found, dtype=float).T
    total = means.sum() / truths.sum() if truths.sum() else np.nan
    return f"{len(found)}\t{held.mean():.3f}\t{above.mean():.3f}\t{below.mean():.3f}\t{total:.3g}\t{np.median(widths):.3g}"


GROUPS = ["all", "small", "snv", "short_indel", "all_structural", "deletion", "duplication", "insertion", "str_vntr_repeat"]
different, alike = [trait for trait in traits if not trait.startswith("none_")], [trait for trait in traits if trait.startswith("none_")]
for title, chosen in (("all kinds", traits), ("structural nine times as strong", different), ("structural like the others", alike)):
    print(f"## {title}\nway\ttype\tquantity\ttraits\theld\tabove\tbelow\tmeans/truths\twidth")
    for quantity in ("variance", "share", "ratio_to_small", "variance_beyond_small", "slope_with_frequency"):
        for group in GROUPS:
            for way in ways:
                if (told := line(way, group, "genetic_variance" if (group, quantity) == ("all", "variance") else quantity, chosen)) is not None:
                    print(way, group, quantity, told, sep="\t")
print("## what the laws expect: medians over the traits of its middle over the truth, and in how many traits that is above 1\nway\tquantity\t" + "\t".join(["all", *(kinds := sorted({trait.rsplit("_", 1)[0] for trait in traits}))]))
for quantity, group in (("genetic_variance", "law"), ("acting", "law"), ("genetic_variance", "all")):
    for way in ways:
        ratios = {trait: found[3] / found[4] for trait, found in cells[way, group, quantity].items() if trait in traits and found[4] > 0}
        told = [[ratio for trait, ratio in ratios.items() if kind in ("all", trait.rsplit("_", 1)[0])] for kind in ["all", *kinds]]
        print(way, f"{group} {quantity}", *(f"{np.median(own):.2f} ({sum(ratio > 1 for ratio in own)}/{len(own)})" if own else "-" for own in told), sep="\t")
print("## by kind: share of traits held\nway\ttype\tquantity\t" + "\t".join(kinds := sorted({trait.rsplit("_", 1)[0] for trait in traits})))
for group, quantity in (("all", "genetic_variance"), ("snv", "variance"), ("all_structural", "variance"), ("deletion", "variance"), ("all_structural", "share"), ("deletion", "share")):
    for way in ways:
        told = [[cells[way, group, quantity][trait][0] for trait in traits if trait.rsplit("_", 1)[0] == kind and trait in cells[way, group, quantity]] for kind in kinds]
        print(way, group, quantity, *(f"{np.mean(own):.2f}" if own else "-" for own in told), sep="\t")

people = defaultdict(dict)
for printed in (line for name in sys.argv[2].split(",") for line in open(name, encoding="utf-8")):
    if printed.startswith("PEOPLE "):
        _word, trait, *way, r2, held, slope, learning, drawing = printed.split()
        people[" ".join(way)][trait] = tuple(map(float, (r2, held, slope, learning, drawing)))
print("## people outside the fit, and seconds on this job's processors\nway\ttraits\tr2\tr2 less the first one's here\terror\theld\tslope\tlearning\tdrawing")
for way in ways[1:]:
    own, base = (np.array([people[one][trait] for trait in traits]) for one in (way, ways[1]))
    gain = own[:, 0] - base[:, 0]
    print(way, len(own), f"{own[:, 0].mean():.4f}", f"{gain.mean():+.4f}", f"{gain.std(ddof=1) / np.sqrt(len(gain)):.4f}", *(f"{own[:, at].mean():.3f}" for at in (1, 2)), *(f"{own[:, at].mean():.1f}" for at in (3, 4)), sep="\t")
of_kind = lambda kind: [trait for trait in traits if trait.rsplit("_", 1)[0] == kind]
print("## people outside the fit, by kind: r2 less the first one's here (its error); how often their scores' ranges hold\nway\twhat\t" + "\t".join(kinds))
for way in ways[1:]:
    gains = [np.array([people[way][trait][0] - people[ways[1]][trait][0] for trait in of_kind(kind)]) for kind in kinds]
    print(way, "r2", *(f"{own.mean():+.4f} ({own.std(ddof=1) / np.sqrt(len(own)):.4f})" if len(own) > 1 else f"{own.mean():+.4f} (-)" for own in gains), sep="\t")
    print(way, "held", *(f"{np.mean([people[way][trait][1] for trait in of_kind(kind)]):.3f}" for kind in kinds), sep="\t")
