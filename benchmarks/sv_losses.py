"""Every place between the raw calls of structural variants (SVs) and the finished score where their benefit can be lost, ranked by what it is worth: ``results/sv_losses``.

    python -m benchmarks.summarize sv_losses

``places.toml`` there has a table for every place. The gain is the r2 with the true genetic value that a perfect treatment adds to what main does today, for 100,000 people and where SVs hold a tenth of the
genetic variance: 0.1 is all that they can bring. Each place has it for four kinds of traits. ``gain`` holds what was found at that size, with its standard error; ``calculated`` names a function of this
module that works it out from something found at another size. This script ranks the places by the largest of their four gains and writes ``losses.tsv`` and the page's table. Places that main has
already repaired and places without a number come last. ``under`` puts a second setting of a place below it, without a rank of its own, and
``at_most`` names the kinds of traits for which the number is only an upper limit: no gain, so it doesn't count in the ranking."""
from __future__ import annotations

import csv
import math
import tomllib
from collections import defaultdict
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from statistics import NormalDist, fmean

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


REACHED = {"measured": 0.19, "20% cases": 0.05, "5% cases": 0.024, "1% cases": 0.008}
"""About the r2 of a whole genome's score under the true law, calculated for small effects everywhere, 1,200 effective records in 35 Mb."""


OF_SVS = 0.4001 / 0.3466
"""What the true law reaches in the SVs' part of the genetic value over what it reaches in all of it, in eight measured traits."""


def learning(signal: float, reached: float, numbers: float) -> float:
    """The r2 that a trait loses by learning its law from its own data: ``numbers`` learned from the data cost numbers / signal, and no trait loses more than half of the r2 that the true law reaches.
    That half is an assumption, and where a trait says little about its law it is nearly all of the number: 1% of it for measured traits, 13% at 20% cases, 40% at 5% and 86% at 1%, for the whole score. A learner that
    stays near the middle of its prior there can lose much less."""
    return 1.0 / (2.0 / reached + signal / numbers)


def learned_alone() -> dict[str, Gain]:
    """Eight measured traits with a signal of 809 lost .0501 (.0221) of the .4001 that the true law reaches in the SVs' part, when each learned its law alone. That is ``learning`` with 54 numbers. With the signal
    of all eight it says .008, and learning one law together lost .0022 (.0023), so the loss may fall faster than this."""
    numbers = 809.0 / (1.0 / 0.0501 - 2.0 / 0.4001)
    return {kind: (SHARE * learning(signal(kind), OF_SVS * REACHED[kind], numbers), 0.0) for kind in KINDS}


def learned_alone_by_all() -> dict[str, Gain]:
    """What the whole score loses, all variants. Provisional: 19.75 numbers were fitted to measured traits of 10,000 to 1,000,000 records before the learning step of 591f4350, with a guessed error for the
    largest. Two results after that step give nearly the same, 21, with large errors."""
    return {kind: (learning(signal(kind), REACHED[kind], 19.75), 0.0) for kind in KINDS}


FAMILY = 0.2, 0.11, 0.062, 0.034, 0.019, 0.011, 0.0058, 0.0032, 0.0018, 0.001
"""The shares of cases of the ten traits of a family in ``results/shared_effects``."""
STUDIED = 0.48
"""The heritability of a whole genome in that study: .008 for each sixtieth."""


def between(low: float, middle: float, high: float, shared: float) -> float:
    """A gain at a shared part of the effects from those at none, a quarter and half: what sharing adds follows the power law through the last two. At 1.1% cases that says .45 for nine tenths, where the study has
    .44, and at 20% .19 for .17."""
    return low + (middle - low) * (shared / 0.25) ** math.log2((high - low) / (middle - low))


def line(points: list[tuple[float, float]], says: float) -> float:
    """A straight line between points over the logarithm of the information, and beyond them the nearest one's value."""
    for (low, least), (high, most) in pairwise(points):
        if low <= says <= high:
            return least + (most - least) * math.log(says / low) / math.log(high / low)
    return points[0][1] if says < points[0][0] else points[-1][1]


def related_traits(shared: float = 0.25) -> dict[str, Gain]:
    """Families of ten yes/no traits that share a part of their effects, 99,999 people (``results/shared_effects``): the exact posterior from all traits' data against the step on main, which adds up finished
    scores. The study's heritability is .48, so here a person says less, by the ratio of the heritabilities.

    What a score reaches follows from the information, by the trait's own data and by the whole family's for a shared effect. Of the way from one to the other a trait gets a part that is nearly the same for all
    ten, .20 to .22 where a quarter is shared, and main's step gets .01 to .07. Both parts are the study's, read at the trait's own information; ``between`` has them for other shared parts. A measured trait
    isn't in the study and main's step doesn't take one: it stands here in the place of the trait with 20% cases. SVs are drawn like all other records there, but act more often and more strongly, and it's an
    assumption that their part gains as much as the whole."""
    r2: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    with open(RESULTS / "shared_effects" / "fits.tsv", encoding="utf-8", newline="") as table:
        for row in csv.DictReader(table, delimiter="\t"):
            r2[row["scenario"], row["scored"], row["method"]].append(float(row["r2"]))
    mean = {key: fmean(values) for key, values in r2.items()}
    names = {cases: f"{100.0 * cases:g} % cases" for cases in FAMILY}
    everybody = sum(map(information, FAMILY))
    pooled = (mean["share_90", names[0.011], "told"] - 0.1 * mean["share_90", names[0.011], "nothing"]) / 0.9
    own: list[tuple[float, float]] = []
    parts: dict[str, list[tuple[float, float]]] = {"told": [], "relatives": []}
    for cases in sorted(FAMILY):
        alone = fmean(mean[scenario, names[cases], "nothing"] for scenario in ("share_0", "share_25", "share_50"))
        own.append((information(cases), alone))
        for method, points in parts.items():
            gains = [mean[scenario, names[cases], method] - mean[scenario, names[cases], "nothing"] for scenario in ("share_0", "share_25", "share_50")]
            points.append((information(cases), between(*gains, shared) / (pooled - alone)))
    own.append((everybody, pooled))
    diseases = KINDS["1% cases"][1] / STUDIED
    found: dict[str, Gain] = {}
    for kind, (cases, heritability) in KINDS.items():
        says = information(cases) * heritability / STUDIED
        family = everybody * diseases if cases is not None else (everybody - information(FAMILY[0])) * diseases + says
        left = line(parts["told"], says) - (line(parts["relatives"], says) if cases is not None else 0.0)
        found[kind] = SHARE * left * (line(own, family) - line(own, says)), 0.0
    return found


def related_a_tenth() -> dict[str, Gain]:
    """The same where a tenth of the effects is shared."""
    return related_traits(0.1)


def rows_of(name: str) -> list[dict[str, str]]:
    with open(RESULTS / "sv_losses" / name, encoding="utf-8", newline="") as table:
        return list(csv.DictReader(table, delimiter="\t"))


IN_GENES = 18_000 * 0.1 / PEOPLE / KINDS["measured"][1]
"""The part of the genetic variance that lies in rare variants that break a gene: 18,000 genes, a tenth of them act, each explains 1 / ``PEOPLE`` of a measured trait. Seven tenths of that are shared by a gene's variants, the published
burden heritability of 1.3%. A disease is taken to have the same part. Then its genes are weaker than those of ``rare_genes.tsv``, which makes its gains a little too large."""


def same_gene(of: str = "SVs", whole: float | None = None) -> dict[str, Gain]:
    """``rare_genes.tsv`` from ``benchmarks.gene_ceiling``: genes as strong as published, .7 of the effect shared, all variants that break the gene against each alone. ``of`` them the SVs hold a part of their own, or
    ``whole`` of the genetic variance."""
    found: dict[float | None, Gain] = {}
    for row in rows_of("rare_genes.tsv"):
        if (row["strength"], row["people"], row["shared"], row["of"], row["law"]) == ("1", str(PEOPLE), "0.7", of, "all share"):
            share = IN_GENES * float(row["variance_share"]) if whole is None else whole
            found[float(row["cases"]) if row["cases"] else None] = share * float(row["gain"]), share * float(row["gain_se"])
    return {kind: found[cases] for kind, (cases, _heritability) in KINDS.items()}


def same_gene_all() -> dict[str, Gain]:
    return same_gene("all variants")


def limits(sv: str, small: str, of: str) -> dict[str, Gain]:
    """``limits.tsv``: what limits on frequency take from the variants that break a gene, each with an effect of its own."""
    return {row["trait"]: (float(row["lost"]), float(row["lost se"])) for row in rows_of("limits.tsv")
            if (row["SVs from"], row["small variants from"], row["effect"], row["of"]) == (sv, small, "each by itself", of)}


def sv_limits() -> dict[str, Gain]:
    return limits("0.0001", "0", "SVs")


def all_limits() -> dict[str, Gain]:
    """Small variants that break a gene have the SVs' limit, but for those that aren't recognised, one letter that makes a stop (``gene_breaking.tsv``): they count as if they carried as much as the others."""
    row = next(row for row in rows_of("gene_breaking.tsv") if row["chromosome"] == "1 to 22")
    missed = float(row["of them one letter that makes a stop, by the frequency in everybody"]) / float(row["by the frequency in everybody"])
    low, high = (limits("0.0001", small, "all variants") for small in ("0.0001", "0.01"))
    return {kind: ((1 - missed) * low[kind][0] + missed * high[kind][0], (1 - missed) * low[kind][1] + missed * high[kind][1]) for kind in KINDS}


def same_gene_at_most() -> dict[str, Gain]:
    """If everything that SVs hold lay in rare ones that break a gene."""
    return same_gene(whole=SHARE)


IN_REPEATS = 0.4088
"""The part of the SVs on chromosome 22 that lie in a repeat with other alleles, each SV counted by its standard deviation (``benchmarks.repeat_length``, public phased haplotypes)."""


def repeat_length() -> dict[str, Gain]:
    """If every repeat acted by its length in a straight line: how much of the SVs' part in repeats the alleles miss, each with an effect of its own, where one number for the length would hold it
    (``repeat_length.tsv``, places with an SV). It is read at an SV of medium strength for each kind of trait."""
    points = [(float(row["s"]), float(row["lost"]) / float(row["one_number"])) for row in rows_of("repeat_length.tsv") if row["places"] == "with an SV"]
    return {kind: (SHARE * OF_SVS * REACHED[kind] * IN_REPEATS * line(points, medium(kind)), 0.0) for kind in KINDS}


def where_long_reads(*found: str) -> dict[str, Gain]:
    """All that common SVs could bring that long reads found and for which a list of short-read calls has only this (``long_reads.tsv``). It counts them as if nothing beside them told of them."""
    row = next(row for row in rows_of("long_reads.tsv") if (row["type"], row["where or size"], row["frequency"]) == ("all", "all", "all"))
    return {kind: (SHARE * OF_SVS * REACHED[kind] * sum(float(row[name]) for name in found), 0.0) for kind in KINDS}


def only_failed_calls() -> dict[str, Gain]:
    return where_long_reads("fails a filter")


def no_call() -> dict[str, Gain]:
    return where_long_reads("only a breakend", "none")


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


def called_twice(part: str) -> dict[str, Gain]:
    """This part of what the SVs from short reads are worth, all types and frequencies (``called_twice.tsv``)."""
    row = next(row for row in rows_of("called_twice.tsv") if (row["way"], row["type"], row["frequency"]) == ("OTHER in OWN", "all", "all"))
    untold = 1.0 - float(row["told"])
    share, error = (float(row["told"]), 0.0) if part == "told" else (untold * float(row["back"]), untold * float(row["back se"]))
    return {kind: (SHARE * OF_SVS * REACHED[kind] * share, SHARE * OF_SVS * REACHED[kind] * error) for kind in KINDS}


def found_near() -> dict[str, Gain]:
    """What a near record in the files of people who were called in another way tells of a model's SV beyond the small variants beside it."""
    return called_twice("back")


def without_svs() -> dict[str, Gain]:
    """Small variants would carry this much of the SVs' part in a model that was fitted without SVs. One that was fitted with them has it in the SVs, and a file without SVs loses it."""
    return called_twice("told")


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
    function.__name__: function for function in (same_gene, same_gene_all, same_gene_at_most, sv_limits, all_limits, repeat_length, only_failed_calls, no_call, related_traits, related_a_tenth, learned_alone, learned_alone_by_all, tagged_abroad, called_in_some, without_svs, found_near, one_person_s_doubt, changed_neighbour, x_chromosome)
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
            row[f"{kind} known by"] = place["known_by"] if own else "" if worked_out is None else "at most" if kind in place.get("at_most", ()) else "calculated"
        row["under"] = place.get("under")
        row["largest"] = max((row[kind] for kind in KINDS if row[kind] is not None and row[f"{kind} known by"] != "at most"), default=None)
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


def cell(gain: float | None, error: float | None, known_by: object = "") -> str:
    if gain is None:
        return "?"
    small = f"{gain:.4f}".lstrip("0")
    return "0" if gain < 0.00005 else ("limit " if known_by == "at most" else "") + small + (f" ({error:.4f})".replace("(0", "(") if error and error >= 0.00005 else "")


GROUPS = {
    "all": ("all", "all"), "deletions under 100 bases": ("DEL", "under 100 bases"), "of 100 to 999": ("DEL", "100 to 999"), "of 1,000 to 9,999": ("DEL", "1,000 to 9,999"),
    "of 10,000 and more": ("DEL", "10,000 and more"), "insertions under 100 bases": ("INS", "under 100 bases"), "of 100 to 999 ": ("INS", "100 to 999"),
    "of 1,000 to 9,999 ": ("INS", "1,000 to 9,999"), "of 10,000 and more ": ("INS", "10,000 and more"), "in a tandem repeat": ("all", "in a tandem repeat"), "elsewhere": ("all", "elsewhere"),
}


def missing() -> str:
    """The page's table of what short reads have where long reads found an SV."""
    rows = {(row["type"], row["where or size"], row["frequency"]): row for row in rows_of("long_reads.tsv")}
    lines = ["| SVs that long reads found | Number | A call that is kept | *by chance* | Only calls that fail | *by chance* | Only a loose end, or nothing |", "|---|---|---|---|---|---|---|"]
    chosen = {name: rows[*group, "all"] for name, group in GROUPS.items()} | {f"with a frequency {name}": rows["all", "all", name] for name in ("1 to 5%", "over 5%")}
    for name, row in chosen.items():
        kept, failed, loose, none = (float(row[column]) for column in ("kept", "fails a filter", "only a breakend", "none"))
        chance = (float(row[f"{column} by chance"]) for column in ("kept", "fails a filter"))
        said = [f"{value:.2f}".removeprefix("0") for value in (kept, next(chance), failed, next(chance), loose + none)]
        lines.append(f"| {name.strip()} | {int(row['records']):,} | {said[0]} | *{said[1]}* | {said[2]} | *{said[3]}* | {said[4]} |")
    return "\n".join(lines) + "\n"


def tables(folder: Path) -> dict[str, str]:
    """``losses.tsv`` and the page with its two tables."""
    found = ranked(folder)
    lines = ["| | Place | What is lost | Measured trait | 20% cases | 5% cases | 1% cases | On main | Next |", "|---|---|---|---|---|---|---|---|---|"]
    lines.append(f"| | *What SVs bring under the true law, each trait by itself* | | {' | '.join(cell(SHARE * OF_SVS * REACHED[kind], None) for kind in KINDS)} | | |")
    lines += [f"| {row['rank']} | {row['place']} | {row['what is lost']} | {' | '.join(cell(row[kind], row[f'{kind} se'], row[f'{kind} known by']) for kind in KINDS)} | {row['on main']} | {row['next']} |" for row in found]
    page = (folder / "README.md").read_text(encoding="utf-8")
    return {
        "losses.tsv": table_text(COLUMNS, [{name: plain(row[name]) for name in COLUMNS} for row in found]),
        "README.md": filled(filled(page, "losses", "\n".join(lines) + "\n"), "missing", missing()),
    }
