"""Traits that evolved: people whose variants, frequencies, LD and effects all come out of one forward simulation.

    benchmarks/slim_environment.sh SLIM
    uv run --with msprime --with pyslim python -m benchmarks.evolve genomes --slim SLIM/bin/slim --maps MAPS --strength middle --seeds 0 16 --workers 16 --out GENOMES

``evolve.slim`` holds the history of the four groups and what a mutation does. This module writes the region's layout for it: where the
genes' exons and the regulatory elements are, what losing each one costs, what it does to each of three traits, which differ in how many
places of the genome they depend on, and the recombination of a random stretch of the human genome, from Beagle's maps (``MAPS``, the zip file in
``fetch.FILES``). ``STRENGTHS`` scales what a loss costs.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.ld_reach import stretch

SEED = 20261217
LENGTH = 2_000_000
OLDEST = 7_310
"""People in the oldest epoch, as in ``evolve.slim``."""
BURN_IN = 10 * OLDEST
SPAN = 2.36e-8 / 1.25e-8
"""Generations of people for one of the simulation. The history was estimated for 2.36e-8 mutations a base and generation (Gravel et al. 2011,
Tennessen et al. 2012), and people have about 1.25e-8, so its numbers of people and of generations are too small by this factor. Instead of
making both larger, one generation of the simulation does what ``SPAN`` real ones do: mutation, recombination and selection are so much stronger
there. Every rate and cost in this module and in the files it writes is for one real generation."""
GROUPS = ("African", "European", "East Asian", "admixed")
SAMPLE = {"African": 10_000, "European": 35_000, "East Asian": 10_000, "admixed": 10_000}
SMALL_RATE = 1.4e-8
"""Small mutations per base and generation: 1.25e-8 single letters, and a ninth of all are indels."""
INDEL_SHARE = 1 / 9
SILENT = 0.3
"""The share of small mutations inside an element that do nothing, such as synonymous ones. They are laid on the trees afterwards."""
SV_RATE = 5e-11
"""Structural mutations per base and generation: .29 a birth (Collins et al. 2020)."""
SV_SHARES = (0.55, 0.3, 0.15)
"""Deletions, insertions, duplications."""
SV_TAIL = (0.4, 0.3)
"""Of a new deletion's and a new duplication's length above 50 bases: the share longer than x is (50 / x) to this power."""
LONGEST_SV = 500_000
INSERTION_SIZES, INSERTION_SHARES = (300, 1_500, 6_000), (0.8, 0.08, 0.12)
"""Alu, SVA and L1."""
GAIN = 0.25
"""What a second copy of a whole unit does, as a share of its loss, with the other sign for a trait."""
DAMAGE = (0.3, 0.7)
"""The beta distribution of the share of a unit's work that a new letter in it takes away."""
WIDTH = 20.0
"""The variance of the fitness curve of each trait, in units of the trait's variance."""
STRENGTHS = {"weak": 0.05, "middle": 0.2, "strong": 1.0, "harsh": 5.0, "tempered": 1.0}
"""What every cost below is multiplied by. Set by the true effects alone: over 24 regions the effects of small variants went with 2p(1 - p) to the
power -.36 (standard error .04) in ``weak``, -.34 (.05) in ``middle`` and -.48 (.04) in ``strong``. Published are -.38 (Schoech et al. 2019), -.58
(Zeng et al. 2021) and -.74 in coding sequence, so ``harsh`` was added for the upper end. ``tempered`` costs what ``strong`` does."""
COUPLING = {"weak": (1.0, 2.0), "middle": (1.0, 2.0), "strong": (1.0, 2.0), "harsh": (1.0, 2.0), "tempered": (0.8, 0.8)}
"""The powers with which a mutation's squared effect on a trait grows: with the cost of losing the place, and with the share of the place's work that the
mutation takes away. Its harm is the product of the two. The share varies far more than the cost, so in the first four the squared effect of a new letter goes
about with its harm to the power 1.9, and the variance per allele of common variants falls nearly as 1 / h, h = 2p(1 - p). In people it falls more
slowly, above a frequency of 5% with the power -.35. The simulations of Schoech et al. (2019) have the power .8 for both, and so has ``tempered``."""
GENE_SPACING, EXONS, EXON, GENE_SPAN = 145_000, 9, 150, 27_000
REGULATORY_SHARE, REGULATORY = 0.068, 250
"""The share of the sequence in regulatory elements, and their mean length. With the exons it is the 8% that selection keeps (Rands et al. 2014)."""
GENE_HARM, REGULATORY_HARM = (5e-3, 1.5), (4e-4, 1.2)
"""What losing one copy costs: the median and the standard deviation of the logarithm."""
TRAITS = {"few": 0.003, "some": 0.01, "many": 0.04}
"""Each trait's target: the share of the sequence it depends on."""
PLACE_VARIANCE = {"weak": 1.5e-6, "middle": 3.4e-6, "strong": 1.35e-5, "harsh": 4.3e-5, "tempered": 5.2e-6}
"""The variance of what losing a unit does to a trait, times the trait's target. It is larger where selection takes more away, so that a megabase
always has about the variance of a trait with a heritability of .5 over 2,900 megabases, .00017."""


def layout(folder: Path, seed: int, strength: str, maps: Path) -> None:
    """Write the region's elements, units and recombination map to ``folder``. The places are those of the seed, whatever the strength."""
    rng = np.random.default_rng([SEED, seed])
    taken = np.zeros(LENGTH, dtype=bool)
    pieces: list[tuple[int, int, int]] = []
    genes = max(1, rng.poisson(LENGTH / GENE_SPACING))
    for gene in range(genes):
        span = int(np.clip(rng.lognormal(np.log(GENE_SPAN) - 0.5, 1.0), EXONS * EXON * 3, LENGTH // 4))
        start = int(rng.integers(0, LENGTH - span))
        for place in start + np.sort(rng.choice(span // (2 * EXON), size=EXONS, replace=False)) * 2 * EXON:
            if not taken[place : place + EXON + 1].any():
                pieces.append((int(place), int(place) + EXON - 1, gene))
                taken[place : place + EXON + 1] = True
    kept = np.unique([unit for *_, unit in pieces], return_inverse=True)[1]
    pieces = [(start, end, int(unit)) for (start, end, _), unit in zip(pieces, kept)]
    genes = int(kept.max()) + 1
    units, wanted = genes, REGULATORY_SHARE * LENGTH
    while wanted > 0:
        size = 20 + int(rng.exponential(REGULATORY - 20))
        start = int(rng.integers(1, LENGTH - size - 1))
        if not taken[start - 1 : start + size + 1].any():
            pieces.append((start, start + size - 1, units))
            taken[start - 1 : start + size + 1] = True
            units, wanted = units + 1, wanted - size
    gene = np.arange(units) < genes
    median, spread = (np.where(gene, *values) for values in zip(GENE_HARM, REGULATORY_HARM))
    relative = np.exp(spread * rng.standard_normal(units))
    working = REGULATORY_SHARE + EXONS * EXON / GENE_SPACING
    harm = np.minimum(STRENGTHS[strength] * median * relative, 0.5)
    effects = [(rng.random(units) < target / working) * rng.standard_normal(units) * np.sqrt(PLACE_VARIANCE[strength] / target * (median * relative / REGULATORY_HARM[0]) ** COUPLING[strength][0]) for target in TRAITS.values()]
    pieces.sort()
    (folder / "elements.csv").write_text("start,end,unit\n" + "".join(f"{start},{end},{unit}\n" for start, end, unit in pieces))
    rows = zip(gene.astype(int), harm, *effects)
    (folder / "units.csv").write_text(f"gene,harm,{','.join(TRAITS)}\n" + "".join(",".join(f"{value:.6g}" for value in row) + "\n" for row in rows))
    rates = stretch(maps, LENGTH, np.random.default_rng([SEED, seed, 4]))
    ends = rates.position[1:].astype(np.int64) - 1
    (folder / "recombination.csv").write_text("rate,end\n" + "".join(f"{rate:.8g},{end}\n" for rate, end in zip(rates.rate, ends)))


def evolved(slim: Path, folder: Path, seed: int, strength: str, burn_in: int, maps: Path) -> str:
    """Evolve one region in the new directory ``folder``; the program's last line."""
    folder.mkdir(parents=True)
    layout(folder, seed, strength, maps)
    constants = {
        "SEED": seed + 1, "FOLDER": f"'{folder}'", "LENGTH": LENGTH, "BURN_IN": burn_in, "SPAN": SPAN, "SMALL_RATE": SPAN * SMALL_RATE * (1 - SILENT), "SV_RATE": SPAN * SV_RATE, "INDEL_SHARE": INDEL_SHARE,
        "DAMAGE_A": DAMAGE[0], "DAMAGE_B": DAMAGE[1], "SV_SHARES": SV_SHARES, "SV_TAIL": SV_TAIL, "LONGEST_SV": LONGEST_SV, "INSERTION_SIZES": INSERTION_SIZES,
        "INSERTION_SHARES": INSERTION_SHARES, "GAIN": GAIN, "ON_SHARE": COUPLING[strength][1] / 2, "WIDTH": WIDTH / SPAN, "SAMPLE": tuple(SAMPLE[group] for group in GROUPS),
    }
    told = [part for name, value in constants.items() for part in ("-d", f"{name}={'c' + str(value) if isinstance(value, tuple) else value}")]
    with open(folder / "log.txt", "w") as log:
        ended = subprocess.run([str(slim), *told, str(Path(__file__).with_suffix(".slim"))], stdout=log, stderr=subprocess.STDOUT)
    last = (folder / "log.txt").read_text().splitlines()[-1:]
    if ended.returncode:
        raise RuntimeError(f"{folder.name}: SLiM ended with {ended.returncode}: {last}")
    return last[0]


def settled(folder: Path, seed: int) -> dict[str, float]:
    """Finish the trees of ``folder``: ancestors before the simulation's start, and the mutations that do nothing. Writes ``people.trees``, in which
    every mutation has a site of its own, and ``sites.npz`` with what each one is; the simulation's own large file goes."""
    import msprime
    import pyslim
    import tskit

    rng = np.random.default_rng([SEED, seed, 1])
    with open(folder / "recombination.csv") as handle:
        rows = [(float(row["rate"]), int(row["end"]) + 1) for row in csv.DictReader(handle)]
    rates = msprime.RateMap(position=[0, *(end for _, end in rows)], rate=[SPAN * rate for rate, _ in rows])
    trees = tskit.load(folder / "evolved.trees")
    trees = pyslim.recapitate(trees, recombination_rate=rates, ancestral_Ne=OLDEST, random_seed=int(rng.integers(1, 2**31))).simplify(filter_populations=False)
    with open(folder / "elements.csv") as handle:
        elements = np.array([(int(row["start"]), int(row["end"]) + 1) for row in csv.DictReader(handle)])
    edges = np.unique(np.concatenate([[0], elements.ravel(), [LENGTH]]))
    quiet = msprime.RateMap(position=edges, rate=np.where(np.isin(edges[:-1], elements[:, 0]), SILENT, 1.0) * SPAN * SMALL_RATE)
    tables = trees.dump_tables()
    tables.sites.clear()
    tables.mutations.clear()
    tables.sites.metadata_schema = tables.mutations.metadata_schema = tskit.MetadataSchema(None)
    laid = msprime.sim_mutations(tables.tree_sequence(), rate=quiet, model=msprime.BinaryMutationModel(), random_seed=int(rng.integers(1, 2**31)))
    tables = laid.dump_tables()
    silent = tables.sites.position.copy()
    with open(folder / "mutations.csv") as handle:
        known = {int(row["id"]): row for row in csv.DictReader(handle)}
    states, position, names = [set(filter(None, mutation.derived_state.split(","))) for mutation in trees.mutations()], [], []
    for mutation, state in zip(trees.mutations(), states):
        fresh = state - (states[mutation.parent] if mutation.parent != tskit.NULL else set())
        for name in sorted(int(name) for name in fresh if int(name) in known):
            position.append(float(trees.site(mutation.site).position) + 0.25 + 0.5 * rng.random())  # between two bases, so no other mutation is there
            names.append(name)
            tables.mutations.add_row(site=tables.sites.add_row(position[-1], "0"), node=mutation.node, derived_state="1")
    tables.mutations.time = np.full(tables.mutations.num_rows, tskit.UNKNOWN_TIME)
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    people = tables.tree_sequence()
    people.dump(folder / "people.trees")

    own, indel = [known[name] for name in names], rng.random(silent.size) < INDEL_SHARE
    where = np.concatenate([silent, position])
    order = np.argsort(where)
    columns = {
        "position": where, "kind": np.concatenate([np.where(indel, np.where(rng.random(silent.size) < 0.54, 1, 2), 0), [int(row["kind"]) for row in own]]),
        "size": np.concatenate([np.where(indel, rng.geometric(0.35, silent.size), 0), [int(row["size"]) for row in own]]),
        "harm": np.concatenate([np.zeros(silent.size), [float(row["harm"]) for row in own]]),
        **{trait: np.concatenate([np.zeros(silent.size), [float(row[trait]) for row in own]]) for trait in TRAITS},
    }
    population = people.tables.nodes.population[people.samples()]
    copies = people.sample_count_stat([people.samples()[population == place + 1] for place in range(len(GROUPS))], lambda count: count, len(GROUPS), windows="sites", polarised=True, span_normalise=False, strict=False)
    np.savez_compressed(folder / "sites.npz", copies=np.rint(copies).astype(np.int32), **{name: values[order] for name, values in columns.items()})
    (folder / "evolved.trees").unlink()
    return {"sites": where.size, "structural": int(np.sum(columns["kind"] >= 4)), "in_100": int(np.sum(np.minimum(copies[:, 1], 2 * SAMPLE["European"] - copies[:, 1]) >= 0.01 * 2 * SAMPLE["European"]))}


def genomes(arguments: argparse.Namespace) -> None:
    def one(seed: int) -> None:
        folder, started = arguments.out / f"{arguments.strength}_{seed}", time.perf_counter()
        if (folder / "sites.npz").exists():
            return
        try:
            told = evolved(arguments.slim, folder, seed, arguments.strength, arguments.burn_in, arguments.maps)
        except RuntimeError as error:
            print(error, flush=True)
            return
        between = time.perf_counter()
        print(folder.name, told, settled(folder, seed), f"{between - started:.0f} s and {time.perf_counter() - between:.0f} s", flush=True)

    with ThreadPoolExecutor(arguments.workers) as pool:
        list(pool.map(one, range(*arguments.seeds)))


def power_of(effects: np.ndarray, frequency: np.ndarray) -> float:
    """The power of 2p(1 - p) that the mean squared effect follows, as Schoech et al. (2019) define their alpha: the root of the likelihood
    equation of normal effects with that variance. Variants without an effect count."""
    from scipy.optimize import brentq

    varies = np.log(2 * frequency * (1 - frequency))
    varies = varies - varies.mean()

    def tilt(power: float) -> float:
        weight = np.square(effects) * np.exp(-power * varies)
        return float(weight @ varies)  # zero where the mean weighted by the effects over their variance is the plain one

    return float(brentq(tilt, -3, 3)) if np.count_nonzero(effects) > 1 and tilt(-3) * tilt(3) < 0 else float("nan")


SHAPE_EDGES = (0.0007, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
"""Classes of the minor allele frequency, from the least one of Schoech et al. on."""


def _bending(effects: np.ndarray, frequency: np.ndarray) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], float]]:
    """The values of h = 2p(1 - p), each one's share of the variants, and less the log likelihood per variant of variances e^shift at them times the
    level that fits best."""
    different, place, count = np.unique(frequency, return_inverse=True, return_counts=True)
    share, square = count / frequency.size, np.bincount(place, np.square(effects)) / np.square(effects).sum()
    return 2 * different * (1 - different), share, lambda shift: float(0.5 * np.log(square @ np.exp(-shift)) + 0.5 * share @ shift)


def turn_of(effects: np.ndarray, frequency: np.ndarray) -> tuple[float, float]:
    """The a and the t of (h + t)^-a, the form in Schoech et al. (2019), that fit the squared effects best: flat below t, a power of -a above it."""
    from scipy.optimize import minimize

    if np.count_nonzero(effects) < 3:
        return float("nan"), float("nan")
    spread, _, cost = _bending(effects, frequency)
    starts = [(power, turn) for power in (0.3, 1.0) for turn in (0.003, 0.05)]
    found = [minimize(lambda pair: cost(-pair[0] * np.log(spread + np.exp(pair[1]))), np.array([power, np.log(turn)]), method="Nelder-Mead", bounds=((0, 4), (np.log(1e-5), np.log(10)))) for power, turn in starts]
    best = min(found, key=lambda one: one.fun).x
    return float(best[0]), float(np.exp(best[1]))


def bend_of(effects: np.ndarray, frequency: np.ndarray) -> tuple[float, float, float]:
    """What a straight line in the logarithm of h = 2p(1 - p) misses, with the likelihood of ``power_of``: the coefficient of the line's square, below
    zero where the relation is flat for rare variants and steep for common ones; the h at which 1 / (1 + h / bend), the relation that stabilizing
    selection gives at a constant number of people, turns from flat to steep; and that curve's log likelihood less the line's."""
    from scipy.optimize import minimize, minimize_scalar

    power = power_of(effects, frequency)
    if np.isnan(power):
        return float("nan"), float("nan"), float("nan")
    spread, share, cost = _bending(effects, frequency)
    line = np.log(spread) - share @ np.log(spread)
    curved = minimize(lambda pair: cost(pair[0] * line + pair[1] * np.square(line)), np.array([power, -0.01]), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-12}).x[1]
    bend = minimize_scalar(lambda where: cost(-np.log1p(spread / np.exp(where))), bounds=(np.log(1e-4), np.log(1e3)), method="bounded")
    return float(curved), float(np.exp(bend.x)), frequency.size * (cost(power * line) - float(bend.fun))


def shape(regions: list[dict[str, np.ndarray]], traits: tuple[str, ...]) -> list[tuple[str, str, float, float]]:
    """How the mean squared effect goes with the frequency in Europeans, for small and for structural variants: the kind, what is measured, its value
    and its standard error from leaving out one region at a time. With several traits each counts with its effects over their root mean square."""
    size, parts = len(SHAPE_EDGES) - 1, []
    root = {trait: np.sqrt(sum(np.square(region[trait]).sum() for region in regions)) for trait in traits}
    for region in regions:
        frequency = np.tile(region["copies"][:, GROUPS.index("European")] / (2 * SAMPLE["European"]), len(traits))
        effects, structural = np.concatenate([region[trait] / root[trait] for trait in traits]), np.tile(region["kind"] >= 4, len(traits))
        used = np.minimum(frequency, 1 - frequency) >= SHAPE_EDGES[0]
        parts.append((effects[used], frequency[used], structural[used]))
    names = ["power", "power from 0.05", "square", "bend", "gain", "exponent", "turn", *(f"variance from {low:g}" for low in SHAPE_EDGES[:-1]), *(f"causal from {low:g}" for low in SHAPE_EDGES[:-1])]

    def values(kept: list[tuple[np.ndarray, ...]]) -> np.ndarray:
        effects, frequency, structural = (np.concatenate(part) for part in zip(*kept))
        found = []
        for side in (~structural, structural):
            mine, at = effects[side], frequency[side]
            place = np.digitize(np.minimum(at, 1 - at), SHAPE_EDGES[1:-1])
            means = np.bincount(place, np.square(mine), size) / np.maximum(np.bincount(place, minlength=size), 1)
            common = np.minimum(at, 1 - at) >= 0.05
            found.append(np.concatenate([[power_of(mine, at), power_of(mine[common], at[common])], bend_of(mine, at), turn_of(mine, at), means / np.square(mine).mean(), np.bincount(place, mine != 0, size)]))
        return np.concatenate([*found, [found[1][0] - found[0][0]]])

    whole, left_out = values(parts), np.array([values(parts[:index] + parts[index + 1 :]) for index in range(len(parts))])
    error = np.sqrt((len(parts) - 1) * left_out.var(axis=0))
    labels = [(kind, name) for kind in ("small", "SVs") for name in names] + [("SVs less small", "power")]
    return [(*label, float(value), float(se)) for label, value, se in zip(labels, whole, error)]


def census(arguments: argparse.Namespace) -> None:
    """What evolved, in Europeans, beside what is published: one line for each region, one for all of them, and the shape of each trait's relation."""
    from scipy.stats import hypergeom

    regions = [dict(np.load(path)) for path in sorted(arguments.out.glob(f"{arguments.strength}_*/sites.npz")) if int(path.parent.name.partition("_")[2]) in range(*arguments.seeds)]
    people, place = 2 * SAMPLE["European"], GROUPS.index("European")

    def told(regions: list[dict[str, np.ndarray]]) -> dict[str, object]:
        sites = {name: np.concatenate([region[name] for region in regions]) for name in regions[0]}
        copies = sites["copies"][:, place]
        frequency, structural = copies / people, sites["kind"] >= 4
        seen, minor = (copies > 0) & (copies < people), np.minimum(frequency, 1 - frequency)
        spread, rare = 2 * frequency * (1 - frequency), minor < 0.01
        megabases, in_study = len(regions) * LENGTH / 1e6, minor >= 0.0007  # the frequencies of Schoech et al.
        svs = seen & structural
        once = hypergeom.pmf(1, people, copies[svs], 2 * 14_891 // 2) + hypergeom.pmf(1, people, people - copies[svs], 2 * 14_891 // 2)  # half of the 14,891 genomes of Collins et al. were other groups
        found = 1 - hypergeom.pmf(0, people, copies[svs], 14_891) - hypergeom.pmf(14_891, people, copies[svs], 14_891)
        facts: dict[str, object] = {
            "common_per_mb": round(float(np.sum(minor >= 0.01) / megabases), 1), "svs_per_genome": round(float(np.sum(1 - (1 - frequency[svs]) ** 2) / megabases * 2_900)),
            "sv_singletons": round(float(once.sum() / found.sum()), 3), "sv_rare": round(float((found * rare[svs]).sum() / found.sum()), 3),
            "sv_median": float(np.median(np.repeat(sites["size"][svs], np.rint(100 * found).astype(int)))), "harmful_svs": round(float(np.mean(sites["harm"][svs] > 0)), 3),
        }
        for trait in TRAITS:
            effects = sites[trait]
            variance = np.square(effects) * spread
            total = variance.sum()
            if total == 0:
                continue
            small = seen & in_study & ~structural
            facts[trait] = {
                "variance_per_mb": float(f"{total / megabases:.3g}"), "alpha": round(power_of(effects[small], frequency[small]), 2), "alpha_svs": round(power_of(effects[svs & in_study], frequency[svs & in_study]), 2),
                "rare_share": round(float(variance[small & rare].sum() / variance[small].sum()), 3), "below_study": round(float(variance[~in_study].sum() / total), 3), "sv_share": round(float(variance[structural].sum() / total), 3),
                "harm": float(f"{(variance * sites['harm']).sum() / total:.3g}"), "causal_common": int(np.sum((effects != 0) & (minor >= 0.01))), "largest": round(float(variance.max() / total), 3),
            }
        return facts

    for number, region in enumerate(regions):
        print(arguments.strength, number, told([region]), flush=True)
    print(arguments.strength, "all", len(regions), told(regions), flush=True)
    with (arguments.shape.open("a") if arguments.shape else contextlib.nullcontext(sys.stdout)) as out:
        for name, traits in {**{trait: (trait,) for trait in TRAITS}, "all": tuple(TRAITS)}.items():
            for kind, measure, value, error in shape(regions, traits):
                print(arguments.strength, name, kind, measure, f"{value:.4g}", f"{error:.2g}", len(regions), sep="\t", file=out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("genomes", help="evolve regions")
    command.add_argument("--slim", type=Path, required=True)
    command.add_argument("--maps", type=Path, required=True)
    command.add_argument("--strength", choices=STRENGTHS, required=True)
    command.add_argument("--seeds", type=int, nargs=2, required=True, metavar=("FIRST", "END"))
    command.add_argument("--workers", type=int, default=1)
    command.add_argument("--burn-in", type=int, default=BURN_IN, help="generations before the first growth")
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=genomes)
    command = commands.add_parser("census", help="compare what evolved with what is published")
    command.add_argument("--strength", choices=STRENGTHS, required=True)
    command.add_argument("--seeds", type=int, nargs=2, default=(0, 24), metavar=("FIRST", "END"))
    command.add_argument("--out", type=Path, required=True, help="the folder with the evolved regions")
    command.add_argument("--shape", type=Path, help="a file to add the relation of effect size and frequency to, instead of printing it")
    command.set_defaults(run=census)
    arguments = parser.parse_args()
    arguments.run(arguments)


if __name__ == "__main__":
    main()
