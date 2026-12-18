"""What the small variants beside an SV tell of it, by the better of two methods, each SV counted by what it is worth in a score.

    python -m benchmarks.neighbours_told EACH --out neighbours_told.tsv

EACH is the table of single SVs that ``called_twice`` writes. Its regression takes common small variants and leaves much untold. ``results/sv_neighbours/neighbours.tsv`` has a better one for most of the same SVs of the
phased panel. An SV is the same in both if place and size differ by at most ``NEAR`` bases and the frequency by less than .01, and only one fits. SVs without such a partner get the better method's mean at their frequency.
The standard errors come from leaving out one million bases after the other.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

NEIGHBOURS = Path(__file__).parent / "results" / "sv_neighbours" / "neighbours.tsv"
NEAR = 5
BLOCK = 1_000_000
BINS = (("under 0.1%", 0.001), ("0.1 to 1%", 0.01), ("1 to 5%", 0.05), ("over 5%", math.inf))


def read(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as table:
        return list(csv.DictReader(table, delimiter="\t"))


def bin_of(frequency: float) -> str:
    return next(name for name, top in BINS if frequency < top)


def panel_svs(each: Path) -> list[dict]:
    """The panel's SVs with their worth, what the plain regression tells and, where the better table has the same SV, what that one tells."""
    svs = [
        {"start": int(row["start"]), "size": int(row["size"]), "frequency": float(row["frequency"]), "worth": float(row["worth"]), "plain": float(row["told"]), "better": None}
        for row in read(each)
        if row["list"] == "own"
    ]
    for row in read(NEIGHBOURS):
        place, size, frequency = int(row["position"]), abs(int(row["change"] or 0)), float(row["frequency"])
        fits = [sv for sv in svs if abs(sv["start"] - place) <= NEAR and abs(sv["size"] - size) <= NEAR and abs(sv["frequency"] - frequency) < 0.01]
        if len(fits) == 1:
            fits[0]["better"] = float(row["told"])
    return svs


def told(svs: list[dict]) -> dict[str, dict[str, float]]:
    """For every range of frequencies and for all: share of the worth, how much of it the better table has, and what both methods tell."""
    total = sum(sv["worth"] for sv in svs)
    result, plain, better = {}, 0.0, 0.0
    for name, _ in BINS:
        inside = [sv for sv in svs if bin_of(sv["frequency"]) == name]
        known = [sv for sv in inside if sv["better"] is not None]
        worth, of_known = sum(sv["worth"] for sv in inside), sum(sv["worth"] for sv in known)
        mean = sum(sv["worth"] * sv["better"] for sv in known) / of_known
        by_plain = sum(sv["worth"] * sv["plain"] for sv in inside)
        result[name] = {"share of worth": worth / total, "of it in both": of_known / worth, "plain": by_plain / worth, "better": mean}
        plain, better = plain + by_plain, better + worth * mean
    in_both = sum(sv["worth"] for sv in svs if sv["better"] is not None)
    result["all"] = {"share of worth": 1.0, "of it in both": in_both / total, "plain": plain / total, "better": better / total}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("each", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    svs = panel_svs(options.each)
    whole = told(svs)
    blocks = sorted({sv["start"] // BLOCK for sv in svs})
    parts = [told([sv for sv in svs if sv["start"] // BLOCK != block]) for block in blocks]

    def error(name: str, value: str) -> float:
        values = [part[name][value] for part in parts]
        centre = sum(values) / len(values)
        return math.sqrt((len(values) - 1) / len(values) * sum((one - centre) ** 2 for one in values))

    with open(options.out, "w", encoding="utf-8", newline="") as out:
        table = csv.writer(out, delimiter="\t", lineterminator="\n")
        table.writerow(["frequency", "SVs", "in both", "share of worth", "of it in both", "plain", "plain se", "better", "better se"])
        for name, values in whole.items():
            inside = [sv for sv in svs if name in ("all", bin_of(sv["frequency"]))]
            numbers = (values["share of worth"], values["of it in both"], values["plain"], error(name, "plain"), values["better"], error(name, "better"))
            table.writerow([name, len(inside), sum(sv["better"] is not None for sv in inside), *(f"{number:.4f}" for number in numbers)])


if __name__ == "__main__":
    main()
