"""Every place between the raw calls of structural variants (SVs) and the finished score where their benefit can be lost, sorted by how much: ``results/sv_losses``.

    python -m benchmarks.summarize sv_losses

``places.toml`` there has a table for every place: what a perfect treatment gives and what main gives, with where both numbers come from. A number that is worked out here has the name of a function of
this module in ``calculated``; the others were measured, and ``source`` names the folder of results that has them. This script puts all of them on one scale, the r2 that is lost where SVs hold a tenth of
the genetic variance, sorts them, and writes ``losses.tsv`` and the page's table.

On that scale 0.1 would be everything that SVs can bring. ``per`` says what a loss was measured on: "share", the r2 lost for each unit of the SVs' share of the genetic variance; a number, the r2 lost at
that share; "whole", the whole score's r2, SVs or not, which stays apart because it can't be put on the scale."""
from __future__ import annotations

import csv
import math
import tomllib
from collections import defaultdict
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from statistics import fmean, stdev

from benchmarks.summarize import filled, table_text

RESULTS = Path(__file__).resolve().parent / "results"
SHARE = 0.1
"""The SVs' share of the genetic variance on the common scale."""
COLUMNS = ("place", "what is lost", "setting", "perfect", "today", "lost", "se", "per", "lost at a share of 10%", "se at 10%", "known by", "source", "commit", "file", "repair")
HALF, POWER = 15.0, 1.5
"""How much of an SV's effect a score holds when ``people x explained variance / noise`` is s: 1 / (1 + (15 / s)^1.5), the rule of ``results/sv_grid``."""


def held(strength: float) -> float:
    return 1.0 / (1.0 + (HALF / strength) ** POWER) if strength > 0.0 else 0.0


def grid(share: str, times: str) -> tuple[float, float, float]:
    """What the exact posterior gains from SVs, what the package gains, and the error of the difference over the studies in which the package ended with SVs and without."""
    r2: dict[tuple[str, str, str, str], float] = {}
    with open(RESULTS / "sv_grid" / "fits.tsv", encoding="utf-8", newline="") as table:
        for row in csv.DictReader(table, delimiter="\t"):
            if float(row["share"]) == float(share) and float(row["times"]) == float(times) and row["r2"] and int(row["acting_svs"]) <= int(row["svs"]):
                r2[row["study"], row["trait"], row["score"], row["variants"]] = float(row["r2"])
    gains = defaultdict(dict)
    for study, trait, score, variants in r2:
        if variants == "all" and (study, trait, score, "without SVs") in r2:
            gains[study, trait][score] = r2[study, trait, score, "all"] - r2[study, trait, score, "without SVs"]
    both = [(one["best"], one["package"]) for one in gains.values() if len(one) == 2]
    return fmean(best for best, _package in both), fmean(package for _best, package in both), stdev(best - package for best, package in both) / math.sqrt(len(both))


def weak_svs() -> tuple[float, float, float]:
    """SVs as strong as a small variant, at a share of 10%."""
    return grid("0.1", "1")


ABROAD = {0.0: 0.0, 0.5: 0.001, 0.8: 0.007, 0.9: 0.014, 0.95: 0.027, 0.99: 0.100, 1.0: 0.122}
"""r2 lost in admixed Africans by the r2 between an SV and its neighbour in the Europeans who trained the score (``results/sv_pays``, question 2)."""


def tag_loss(tagged: float) -> float:
    """What part of the SVs' gain in admixed Africans is lost when Europeans, in whom a neighbour has this r2 with the SV, are the people in training: measured with one density for all records
    (``results/sv_pays``, question 2), and a straight line between the values."""
    for (low, least), (high, most) in pairwise(ABROAD.items()):
        if tagged <= high:
            return (least + (most - least) * max(tagged - low, 0.0) / (high - low)) / ABROAD[1.0]
    return 1.0


def tagged_abroad() -> tuple[float, float, float]:
    """The loss over the r2 that real SVs have with their neighbours (``results/expression/svs.tsv``), each counted by Var(G)^.5. A perfect law, in which an SV acts nine times as strongly as its
    neighbour, gives a neighbour that is the same record a tenth of the effect and not half of it. So it loses that much less."""
    with open(RESULTS / "expression" / "svs.tsv", encoding="utf-8", newline="") as table:
        found = [(float(row["frequency"]), float(row["r2"])) for row in csv.DictReader(table, delimiter="\t") if row["r2"]]
    weights = [math.sqrt(2.0 * p * (1.0 - p)) for p, _r2 in found]
    lost = sum(weight * tag_loss(r2) for weight, (_p, r2) in zip(weights, found, strict=True)) / sum(weights)
    gain = 0.18  # per share in admixed Africans, trained on Europeans (``results/sv_pays``, question 3)
    # With a part a of the effect on the neighbour that says nothing abroad, the SV's part of the score has an r2 of (1 - a)^2 / ((1 - a)^2 + a^2): 1/2 for halves, .99 for a tenth.
    left = 1.0 - (0.9**2 / (0.9**2 + 0.1**2))
    return gain * (1.0 + lost) - gain * lost * left / 0.5, gain, 0.0


def called_in_some(strength: float = 12.0, called: float = 0.23, tagged: float = 0.75) -> tuple[float, float, float]:
    """An SV that was called in some of the people, as many as in ``results/called_svs``, and has no imputed partner. Today the others get the mean of their group. The rest of the record is what its neighbours say, which the score has from
    them. A perfect treatment would estimate the SV's effect from everybody, with the neighbours' prediction of it where it wasn't called."""
    today = tagged * held(tagged * strength) + (1.0 - tagged) * called * held((1.0 - tagged) * called * strength)
    perfect = (tagged + (1.0 - tagged) * called) * held(strength * (called + (1.0 - called) * tagged))
    return max(perfect, today), today, 0.0


def one_person_s_doubt(strength: float = 12.0, people: float = 100_000.0) -> tuple[float, float, float]:
    """A fit that weighs a person by how sure their genotype is. Someone's doubt adds at most b^2 Var(G) to the noise, which is strength / people of it, so the information grows by no more than that."""
    return held(strength * (1.0 + strength / people)), held(strength), 0.0


def changed_neighbour(frequency: float = 0.05, near: float = 0.02) -> tuple[float, float, float]:
    """An SV that switches off what a neighbour on the same chromosome does. Of the neighbour's effect the sum of both effects misses the part frequency x (1 - frequency) at most; ``near`` is the share
    of the genetic variance in neighbours of an SV that could do this."""
    return near * frequency * (1.0 - frequency) / SHARE, 0.0, 0.0


CALCULATED: dict[str, Callable[..., tuple[float, float, float]]] = {
    function.__name__: function for function in (weak_svs, tagged_abroad, called_in_some, one_person_s_doubt, changed_neighbour)
}


def rows(folder: Path) -> list[dict[str, object]]:
    found = []
    for place in tomllib.loads((folder / "places.toml").read_text(encoding="utf-8"))["place"]:
        perfect, today, error = CALCULATED[place["calculated"]]() if "calculated" in place else (place.get("perfect"), place.get("today"), place.get("se"))
        lost = place.get("lost", None if perfect is None or today is None else perfect - today)
        per = place.get("per")
        scale = {"share": SHARE, "whole": None, None: None}.get(per, None if isinstance(per, str) or per is None else SHARE / float(per))
        found.append({
            **{column: place.get(column.replace(" ", "_"), "") for column in COLUMNS}, "what is lost": place["what"], "known by": place["known_by"],
            "perfect": perfect, "today": today, "lost": lost, "se": error or None, "per": per,
            "lost at a share of 10%": None if lost is None or scale is None else lost * scale, "se at 10%": None if not error or scale is None else error * scale,
        })
    return sorted(found, key=lambda row: (row["lost at a share of 10%"] is None, -(row["lost at a share of 10%"] or 0.0), -(row["lost"] or 0.0)))


def shown(value: object) -> str:
    return "" if value in (None, "") else f"{value:.4f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)


def tables(folder: Path) -> dict[str, str]:
    """``losses.tsv`` and the page with its table."""
    found = rows(folder)
    lines = ["| Place | What is lost | Lost at a share of 10% | Known by | State |", "|---|---|---|---|---|"]
    for row in found:
        lost, error = row["lost at a share of 10%"], row["se at 10%"]
        if lost is not None:
            told = "under .0005" if lost < 0.0005 else f"{lost:.3f}".lstrip("0") + (f" ({error:.3f})".replace("(0", "(") if error else "")
        else:
            told = "not known yet" if row["lost"] is None else f"{row['lost']:.3f}".lstrip("0") + (f" ({row['se']:.3f})".replace("(0", "(") if row["se"] else "") + " of the whole score"
        lines.append(f"| {row['place']} | {row['what is lost']} | {told} | {row['known by']} | {row['repair']} |")
    page = (folder / "README.md").read_text(encoding="utf-8")
    return {
        "losses.tsv": table_text(COLUMNS, [{name: shown(value) for name, value in row.items()} for row in found]),
        "README.md": filled(page, "losses", "\n".join(lines) + "\n"),
    }
