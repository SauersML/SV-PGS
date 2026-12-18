"""Every place between the raw calls of structural variants (SVs) and the finished score where their benefit can be lost, ranked by what it is worth: ``results/sv_losses``.

    python -m benchmarks.summarize sv_losses

``places.toml`` there has a table for every place. The gain is the r2 with the true genetic value that a perfect treatment adds to what main does today, for 100,000 people and where SVs hold a tenth of the
genetic variance: 0.1 is all that they can bring. Each place has it for four kinds of traits. ``gain`` holds what was found at that size, with its standard error; ``calculated`` names a function of this
module that works it out from something found at another size. This script ranks the places by the largest of their four gains and writes ``losses.tsv`` and the page's table. Places that main has
already repaired and places without a number come last. ``under`` puts a second setting of a place below it, without a rank of its own."""
from __future__ import annotations

import csv
import math
import tomllib
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from statistics import NormalDist, fmean, stdev

from benchmarks.summarize import filled, table_text

RESULTS = Path(__file__).resolve().parent / "results"
SHARE = 0.1
"""The SVs' share of the genetic variance on the common scale."""
PEOPLE = 100_000
KINDS: dict[str, tuple[float | None, float]] = {"measured": (None, 0.23), "20% cases": (0.2, 0.11), "5% cases": (0.05, 0.11), "1% cases": (0.01, 0.11)}
"""The share of cases, and the heritability on the liability scale: the medians of 85 measured traits (.179) and 282 diseases (.084) in Ge and others 2017 (doi 10.1371/journal.pgen.1006711), which count
common SNPs, times the 1.3 that whole genomes add."""
Gain = tuple[float, float] | None
"""A gain and its standard error, 0 where it has none; None where it isn't known."""
HALF, POWER, MEDIUM = 15.0, 1.5, 12.0
"""How much of an SV's effect a score holds when ``people x explained variance / noise`` is s: 1 / (1 + (15 / s)^1.5), the rule of ``results/sv_grid``. MEDIUM is s of an SV of medium strength in a measured
trait."""
COLUMNS = ("rank", "place", "what is lost", *(f"{kind}{part}" for kind in KINDS for part in ("", " se", " known by")), "on main", "found", "source", "commit", "file", "next")


def information(cases: float | None) -> float:
    """What one person says about an effect on the liability, as a share of what a measured value of variance 1 would, by the normal curve at the threshold."""
    return 1.0 if cases is None else NormalDist().pdf(NormalDist().inv_cdf(cases)) ** 2 / (cases * (1.0 - cases))


def signal(kind: str) -> float:
    """People x heritability, a person counted by what they say."""
    cases, heritability = KINDS[kind]
    return PEOPLE * information(cases) * heritability


def held(strength: float) -> float:
    return 1.0 / (1.0 + (HALF / strength) ** POWER) if strength > 0.0 else 0.0


def medium(kind: str) -> float:
    """The strength of an SV that is of medium strength in a measured trait."""
    return MEDIUM * signal(kind) / signal("measured")


def as_medium(gain: float) -> dict[str, Gain]:
    """``gain`` holds for a measured trait and goes with how much of an SV of medium strength the score holds."""
    return {kind: (gain * held(medium(kind)) / held(MEDIUM), 0.0) for kind in KINDS}


def learning(signal: float) -> float:
    """The r2 that a trait loses by learning its law from its own data: d numbers cost d / signal, and where there is little to learn from the prior stops it at a cap. Both numbers were fitted to 10,000 to
    300,000 records of measured traits, before the learning step of 591f4350, and gave the losses of other traits after it (.0213 for .0224, .0030 for .0032)."""
    return 1.0 / (1.0 / 0.165 + signal / 19.75)


def learned_alone() -> dict[str, Gain]:
    """Eight measured traits with a signal of 809 lost .0501 (.0221) of the SVs' part of r2 when each learned its law alone. The loss falls with the signal of the whole genome as ``learning`` says."""
    return {kind: tuple(SHARE * found * learning(signal(kind)) / learning(809.0) for found in (0.0501, 0.0221)) for kind in KINDS}


RELATED = {"20% cases": ("20 % cases",), "5% cases": ("6.2 % cases", "3.4 % cases"), "1% cases": ("1.1 % cases",)}
FAMILY = 0.2, 0.11, 0.062, 0.034, 0.019, 0.011, 0.0058, 0.0032, 0.0018, 0.001
"""The shares of cases of the ten traits of a family in ``results/shared_effects``."""


def between(low: float, middle: float, high: float, shared: float) -> float:
    """A gain at a shared part of the effects from those at none, a quarter and half: what sharing adds follows the power law through the last two. At 1.1% cases that says .45 for nine tenths, where the study has
    .44, and at 20% .19 for .17."""
    return low + (middle - low) * (shared / 0.25) ** math.log2((high - low) / (middle - low))


def related_traits(shared: float = 0.25) -> dict[str, Gain]:
    """Families of ten yes/no traits that share a part of their effects, 99,999 people, half a genome (``results/shared_effects``): the exact posterior from all traits' data against the step on main, which adds up
    finished scores. SVs are drawn like all other records there, so their part is taken to gain as much as the whole. 5% is the mean of 6.2 and 3.4%. At a quarter it is the study's own number, paired by
    seed; at other parts ``between``.

    A measured trait isn't in the study, and main's step doesn't take one. Here it stands in the place of the trait with 20% cases. What a score reaches grows with the logarithm of the people's information, by
    that trait alone and by what the whole family says of a shared effect, and of the way from one to the other a measured trait gets the same part as that trait."""
    r2: dict[tuple[str, str, str, str], float] = {}
    with open(RESULTS / "shared_effects" / "fits.tsv", encoding="utf-8", newline="") as table:
        for row in csv.DictReader(table, delimiter="\t"):
            r2[row["scenario"], row["seed"], row["scored"], row["method"]] = float(row["r2"])
    seeds = sorted({seed for _scenario, seed, _scored, _method in r2})

    def mean(scenario: str, scored: str, method: str) -> float:
        return fmean(r2[scenario, seed, scored, method] for seed in seeds)

    def more(scored: str, method: str) -> float:
        return between(*(mean(scenario, scored, method) - mean(scenario, scored, "nothing") for scenario in ("share_0", "share_25", "share_50")), shared)

    found: dict[str, Gain] = {}
    for kind, scored in RELATED.items():
        apart = [fmean(r2["share_25", seed, one, "told"] - r2["share_25", seed, one, "relatives"] for one in scored) for seed in seeds]
        found[kind] = (SHARE * fmean(apart), SHARE * stdev(apart) / math.sqrt(len(apart))) if shared == 0.25 else (SHARE * fmean(more(one, "told") - more(one, "relatives") for one in scored), 0.0)
    own, everybody = information(FAMILY[0]), sum(map(information, FAMILY))
    alone = mean("share_25", "20 % cases", "nothing")
    pooled = (mean("share_90", "1.1 % cases", "told") - 0.1 * mean("share_90", "1.1 % cases", "nothing")) / 0.9
    slope = (pooled - alone) / math.log(everybody / own)
    part = (more("20 % cases", "told") - (mean("share_0", "20 % cases", "told") - mean("share_0", "20 % cases", "nothing"))) / (pooled - alone)
    found["measured"] = SHARE * part * slope * math.log(everybody - own + 1.0), 0.0
    return found


def related_a_tenth() -> dict[str, Gain]:
    """The same where a tenth of the effects is shared."""
    return related_traits(0.1)


def same_gene() -> dict[str, Gain]:
    """``rare_genes.tsv`` from ``benchmarks.gene_ceiling``: the SVs' part at genes as strong as published, .7 of the effect shared, all variants that break the gene against each alone. What a kind of trait doesn't
    have there is read between the two nearest signals, on logarithms; a signal is people x information x strength."""
    kept: dict[tuple[float, float], dict[str, float]] = {}
    with open(RESULTS / "sv_losses" / "rare_genes.tsv", encoding="utf-8", newline="") as table:
        for row in csv.DictReader(table, delimiter="\t"):
            if row["shared"] == "0.7" and row["of"] == "SVs":
                says = information(float(row["cases"]) if row["cases"] else None)
                kept.setdefault((float(row["strength"]), float(row["people"]) / PEOPLE * says), {})[row["law"]] = float(row["kept"])
    gains = {strength_and_says: laws["all share"] - laws["alone"] for strength_and_says, laws in kept.items()}
    curve = sorted((strength * says, gain) for (strength, says), gain in gains.items())
    found: dict[str, Gain] = {}
    for kind, (cases, _heritability) in KINDS.items():
        says = information(cases)
        if (1.0, says) in gains:
            found[kind] = SHARE * gains[1.0, says], 0.0
            continue
        (low, least), (high, most) = next((below, above) for below, above in pairwise(curve) if below[0] <= says <= above[0])
        found[kind] = SHARE * least * (most / least) ** (math.log(says / low) / math.log(high / low)), 0.0
    return found


ABROAD = {0.0: 0.0, 0.5: 0.001, 0.8: 0.007, 0.9: 0.014, 0.95: 0.027, 0.99: 0.100, 1.0: 0.122}
"""r2 lost in admixed Africans by the r2 between an SV and its neighbour in the Europeans who trained the score (``results/sv_pays``, question 2)."""


def tag_loss(tagged: float) -> float:
    """What part of the SVs' gain in admixed Africans is lost when Europeans, in whom a neighbour has this r2 with the SV, are the people in training: measured with one density for all records
    (``results/sv_pays``, question 2), and a straight line between the values."""
    for (low, least), (high, most) in pairwise(ABROAD.items()):
        if tagged <= high:
            return (least + (most - least) * max(tagged - low, 0.0) / (high - low)) / ABROAD[1.0]
    return 1.0


def tagged_abroad() -> dict[str, Gain]:
    """The loss over the r2 that real SVs have with their neighbours (``results/expression/svs.tsv``), each counted by Var(G)^.5. A perfect law, in which an SV acts nine times as strongly as its
    neighbour, gives a neighbour that is the same record a tenth of the effect and not half of it. So it loses that much less."""
    with open(RESULTS / "expression" / "svs.tsv", encoding="utf-8", newline="") as table:
        found = [(float(row["frequency"]), float(row["r2"])) for row in csv.DictReader(table, delimiter="\t") if row["r2"]]
    weights = [math.sqrt(2.0 * p * (1.0 - p)) for p, _r2 in found]
    lost = sum(weight * tag_loss(r2) for weight, (_p, r2) in zip(weights, found, strict=True)) / sum(weights)
    gain = 0.18  # per share in admixed Africans, trained on Europeans (``results/sv_pays``, question 3)
    # With a part a of the effect on the neighbour that says nothing abroad, the SV's part of the score has an r2 of (1 - a)^2 / ((1 - a)^2 + a^2): 1/2 for halves, .99 for a tenth.
    left = 1.0 - (0.9**2 / (0.9**2 + 0.1**2))
    return as_medium(SHARE * gain * lost * (1.0 - left / 0.5))


def called_in_some(called: float = 0.23, tagged: float = 0.75) -> dict[str, Gain]:
    """An SV that was called in some of the people, as many as in ``results/called_svs``, and has no imputed partner. Today the others get the mean of their group. The rest of the record is what its neighbours say, which the score has from
    them. A perfect treatment would estimate the SV's effect from everybody, with the neighbours' prediction of it where it wasn't called."""
    found: dict[str, Gain] = {}
    for kind in KINDS:
        strength = medium(kind)
        today = tagged * held(tagged * strength) + (1.0 - tagged) * called * held((1.0 - tagged) * called * strength)
        perfect = (tagged + (1.0 - tagged) * called) * held(strength * (called + (1.0 - called) * tagged))
        found[kind] = SHARE * max(perfect - today, 0.0), 0.0
    return found


def one_person_s_doubt() -> dict[str, Gain]:
    """A fit that weighs a person by how sure their genotype is. Someone's doubt adds at most b^2 Var(G) to the noise, which is strength / people of it, so the information grows by no more than that."""
    return {kind: (SHARE * (held(medium(kind) * (1.0 + medium(kind) / PEOPLE)) - held(medium(kind))), 0.0) for kind in KINDS}


def changed_neighbour(frequency: float = 0.05, near: float = 0.02) -> dict[str, Gain]:
    """An SV that switches off what a neighbour on the same chromosome does. Of the neighbour's effect the sum of both effects misses the part frequency x (1 - frequency) at most; ``near`` is the share
    of the genetic variance in neighbours of an SV that could do this."""
    return as_medium(near * frequency * (1.0 - frequency))


def x_chromosome() -> dict[str, Gain]:
    """X has 3% of the heritability of all other chromosomes, and .38 of the SVs' part can be learned (``results/sv_pays``)."""
    return as_medium(SHARE * 0.03 * 0.38)


CALCULATED: dict[str, Callable[[], dict[str, Gain]]] = {
    function.__name__: function for function in (same_gene, related_traits, related_a_tenth, learned_alone, tagged_abroad, called_in_some, one_person_s_doubt, changed_neighbour, x_chromosome)
}
MAIN = "yes", "in part", "no", "nothing to do"


def ranked(folder: Path) -> list[dict[str, object]]:
    found = []
    for place in tomllib.loads((folder / "places.toml").read_text(encoding="utf-8"))["place"]:
        if place["on_main"] not in MAIN or place.get("gain", {}).keys() - KINDS.keys():
            raise ValueError(f"{place['place']}: on_main is one of {MAIN}, and a gain is for one of {tuple(KINDS)}")
        gains = CALCULATED[place["calculated"]]() if "calculated" in place else {}
        row: dict[str, object] = {column: place.get(column.replace(" ", "_"), "") for column in COLUMNS} | {"what is lost": place["what"]}
        for kind in KINDS:
            own, worked_out = place.get("gain", {}).get(kind), gains.get(kind)
            row[kind], error = own or worked_out or (None, None)
            row[f"{kind} se"] = error or None
            row[f"{kind} known by"] = place["known_by"] if own else "" if worked_out is None else place.get("calculated_by", "calculated") if error else "calculated"
        row["under"] = place.get("under")
        row["largest"] = max((row[kind] for kind in KINDS if row[kind] is not None), default=None)
        found.append(row)
    found.sort(key=lambda row: (row["on main"] in ("yes", "nothing to do"), row["largest"] is None, -(row["largest"] or 0.0)))
    below = [row for row in found if row["under"]]
    found = [row for row in found if not row["under"]]
    for number, row in enumerate((row for row in found if row["on main"] in ("no", "in part") and row["largest"] is not None), 1):
        row["rank"] = number
    for row in below:
        found.insert(1 + next(place for place, one in enumerate(found) if one["place"] == row["under"]), row)
    return found


def plain(value: object) -> str:
    return "" if value in (None, "") else "0" if value == 0.0 else f"{value:.5f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)


def cell(gain: float | None, error: float | None) -> str:
    if gain is None:
        return "?"
    small = f"{gain:.4f}".lstrip("0")
    return "0" if gain < 0.00005 else small + (f" ({error:.4f})".replace("(0", "(") if error else "")


def tables(folder: Path) -> dict[str, str]:
    """``losses.tsv`` and the page with its table."""
    found = ranked(folder)
    lines = ["| | Place | What is lost | Measured trait | 20% cases | 5% cases | 1% cases | On main | Next |", "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {row['rank']} | {row['place']} | {row['what is lost']} | {' | '.join(cell(row[kind], row[f'{kind} se']) for kind in KINDS)} | {row['on main']} | {row['next']} |" for row in found]
    page = (folder / "README.md").read_text(encoding="utf-8")
    return {
        "losses.tsv": table_text(COLUMNS, [{name: plain(row[name]) for name in COLUMNS} for row in found]),
        "README.md": filled(page, "losses", "\n".join(lines) + "\n"),
    }
