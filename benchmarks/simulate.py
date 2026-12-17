"""Simulated cohorts for the benchmarks: coalescent genotypes with structural variants, imputation error and traits.

msprime draws the haplotypes of three populations under the out-of-Africa history of Gutenkunst et al. 2009 with
recombination hotspots, so allele frequencies and linkage disequilibrium decay as in people. Some sites become indels,
tandem repeats and structural variants with lengths and annotations. A method sees dosages, not genotypes: each
haplotype's allele is known with probability r^2 and is otherwise the whole cohort's allele frequency, which gives a
dosage of that r^2 that is calibrated in the cohort (not in each population); r^2 is lower for repeats, structural
variants and rare alleles.

A trait has causal records of every class; the structural ones are enriched and larger. The binary trait is a
liability above a threshold. Everything is a function of the size and the seed.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

CODES_PER_ALLELE = 127
CLASSES = ("snv", "deletion", "insertion", "str_vntr_repeat", "sv_deletion", "sv_insertion", "sv_duplication")
CLASS_SHARE = np.array([0.84, 0.065, 0.055, 0.015, 0.014, 0.008, 0.003])
MEAN_R2 = np.array([0.97, 0.93, 0.92, 0.75, 0.85, 0.80, 0.60])
CAUSAL_WEIGHT = np.array([1.0, 1.5, 1.5, 4.0, 6.0, 6.0, 6.0])
EFFECT_SCALE = np.array([1.0, 1.2, 1.2, 1.5, 2.0, 2.0, 2.0])
ANCESTRY = {"YRI": 0.25, "CEU": 0.60, "CHB": 0.15}
FREQUENCY_POWER = -0.38  # effect variance per allele is (2p(1-p))^alpha: Schoech et al. 2019
PREVALENCE = 0.15
MINIMUM_MINOR_COUNT = 10
PRINCIPAL_COMPONENTS = 5
MUTATION_RATE = 1.25e-8
HISTORY_PACE = 2.35e-8 / MUTATION_RATE
"""The history's numbers of people and of generations were estimated with 2.35e-8 mutations a base and generation. At today's lower
rate they are too small by this factor, and what they imply for people today comes out with both rates, of mutation and of
recombination, this much higher."""


@dataclass(frozen=True)
class Size:
    training: int
    test: int
    records: int
    chromosomes: int
    megabases: float
    causal: int
    heritability: float
    early_migration: bool = True  # between Africans and the others' ancestors; "100k" was first drawn without it
    pace: float = 1.0  # of mutation and recombination under the history: HISTORY_PACE is right, and at 1 LD reaches almost twice too far
    still_megabases: float = 0.0  # in each chromosome's middle, with a fiftieth of the recombination, as in an inversion or beside a centromere


SIZES = {
    "tiny": Size(training=400, test=200, records=600, chromosomes=2, megabases=0.5, causal=10, heritability=0.5),
    "cis": Size(training=600, test=1_000, records=5_000, chromosomes=1, megabases=2.0, causal=5, heritability=0.2),  # one gene's window
    "small": Size(training=2_000, test=2_000, records=10_000, chromosomes=2, megabases=5.0, causal=60, heritability=0.5),
    "medium": Size(training=10_000, test=4_000, records=100_000, chromosomes=5, megabases=15.0, causal=500, heritability=0.5),
    "large": Size(training=40_000, test=5_000, records=300_000, chromosomes=10, megabases=20.0, causal=2_000, heritability=0.5),
    # speed.py: 100,000 people take 40 GB of memory and 10 minutes to simulate; 2,000 people have the same records a megabase.
    "2k": Size(training=2_000, test=500, records=4_000, chromosomes=1, megabases=1.4, causal=40, heritability=0.05),
    "100k": Size(training=100_000, test=10_000, records=100_000, chromosomes=1, megabases=35.0, causal=1_000, heritability=0.05, early_migration=False),
    # Its still stretch has about 17,000 records in LD, more than two blocks of 8,192.
    "linked": Size(training=30_000, test=10_000, records=100_000, chromosomes=1, megabases=35.0, causal=1_000, heritability=0.05, still_megabases=6.0),
    # The three above with the history's own pace. New tables take these; the ones above go when the comparisons on them are through.
    "2k-v2": Size(training=2_000, test=500, records=4_000, chromosomes=1, megabases=1.4, causal=40, heritability=0.05, pace=HISTORY_PACE),
    "100k-v2": Size(training=100_000, test=10_000, records=100_000, chromosomes=1, megabases=35.0, causal=1_000, heritability=0.05, pace=HISTORY_PACE),
    "linked-v2": Size(training=30_000, test=10_000, records=100_000, chromosomes=1, megabases=35.0, causal=1_000, heritability=0.05, pace=HISTORY_PACE, still_megabases=6.0),
}


def demography(early_migration: bool = True):
    """Gutenkunst et al. 2009, 25 years a generation."""
    import msprime

    out_of_africa, growth = 848, {"CEU": 0.004, "CHB": 0.0055}
    model = msprime.Demography()
    model.add_population(name="YRI", initial_size=12_300)
    model.add_population(name="CEU", initial_size=1_000 * np.exp(growth["CEU"] * out_of_africa), growth_rate=growth["CEU"])
    model.add_population(name="CHB", initial_size=510 * np.exp(growth["CHB"] * out_of_africa), growth_rate=growth["CHB"])
    model.add_population(name="OOA", initial_size=2_100)
    model.add_population(name="AMH", initial_size=12_300)
    model.add_population(name="ANC", initial_size=7_300)
    model.set_symmetric_migration_rate(["CEU", "CHB"], 9.6e-5)
    model.set_symmetric_migration_rate(["YRI", "CHB"], 1.9e-5)
    model.set_symmetric_migration_rate(["YRI", "CEU"], 3e-5)
    model.add_population_split(time=out_of_africa, derived=["CEU", "CHB"], ancestral="OOA")
    if early_migration:
        model.add_symmetric_migration_rate_change(time=out_of_africa, populations=["YRI", "OOA"], rate=25e-5)
    model.add_population_split(time=5_600, derived=["YRI", "OOA"], ancestral="AMH")
    model.add_population_split(time=8_800, derived=["AMH"], ancestral="ANC")
    return model


def recombination_map(length: int, rng: np.random.Generator, still: int = 0):
    """A mean of 1.2 cM/Mb, 80% of it in 2 kb hotspots about 50 kb apart with gamma-distributed intensities; then a fiftieth
    of that in the ``still`` bases in the middle."""
    import msprime

    starts = np.sort(rng.choice(np.arange(1, length // 4_000), size=length // 50_000, replace=False)) * 4_000
    edges = np.unique(np.concatenate([[0], np.column_stack([starts, starts + 2_000]).ravel(), [length]]))
    hot = np.isin(edges[:-1], starts)
    width = np.diff(edges)
    weight = np.where(hot, rng.gamma(0.5, size=hot.size), 0.0) * width
    morgans = 1.2e-8 * length * (0.8 * weight / weight.sum() + 0.2 * width / length)
    rate = morgans / width
    if still:
        low, high = (length - still) // 2, (length + still) // 2
        finer = np.unique(np.concatenate([edges, [low, high]]))
        rate = rate[np.searchsorted(edges, finer[:-1], side="right") - 1] / np.where((finer[:-1] >= low) & (finer[:-1] < high), 50.0, 1.0)
        edges = finer
    return msprime.RateMap(position=edges.astype(float), rate=rate)


def chromosome(people: dict[str, int], length: int, wanted: int, order: np.ndarray, seed: int, early_migration: bool, still: int, pace: float = 1.0):
    """``wanted`` sites of one chromosome: positions, map positions in cM and haplotypes [sites, 2 * people], whose
    people are reordered by ``order``. At least half of the sites have a minor allele frequency of 1% or more. ``pace`` speeds up
    mutation and recombination in the history, not the map."""
    import msprime

    rng = np.random.default_rng(seed)
    rates = recombination_map(length, rng, still)
    trees = msprime.sim_ancestry(people, demography=demography(early_migration), recombination_rate=msprime.RateMap(position=rates.position, rate=pace * rates.rate), random_seed=int(rng.integers(1, 2**31)))
    trees = msprime.sim_mutations(trees, rate=pace * MUTATION_RATE, model=msprime.BinaryMutationModel(), random_seed=int(rng.integers(1, 2**31)))
    haplotypes = trees.num_samples
    counts = trees.sample_count_stat([trees.samples()], lambda count: count, 1, windows="sites", polarised=True, span_normalise=False, strict=False)[:, 0]
    minor = np.minimum(counts, haplotypes - counts)
    common = np.flatnonzero(minor >= 0.01 * haplotypes)
    rare = np.flatnonzero((minor >= MINIMUM_MINOR_COUNT) & (minor < 0.01 * haplotypes))
    rare = rng.choice(rare, min(wanted // 2, rare.size), replace=False)
    if common.size < wanted - rare.size:
        raise ValueError(f"the chromosome has only {common.size} common sites; {wanted - rare.size} are wanted")
    kept = np.sort(np.concatenate([rng.choice(common, wanted - rare.size, replace=False), rare]))
    trees = trees.delete_sites(np.setdiff1d(np.arange(trees.num_sites), kept))
    position = trees.sites_position.astype(np.int64) + 1
    alleles = np.zeros((wanted, haplotypes), dtype=np.uint8)
    columns = np.column_stack([2 * order, 2 * order + 1]).ravel()
    for variant in trees.variants(copy=False):
        alleles[variant.site.id] = variant.genotypes[columns]
    return position, 100.0 * rates.get_cumulative_mass(trees.sites_position), alleles


def records_of(position: np.ndarray, frequency: np.ndarray, rng: np.random.Generator, share: np.ndarray = CLASS_SHARE) -> dict[str, np.ndarray]:
    """Each site's class, drawn with the probabilities ``share``, its allele lengths, imputation r^2 and annotations."""
    count = position.size
    kind = rng.choice(len(CLASSES), size=count, p=share / share.sum())
    small = 1 + rng.geometric(0.35, count)
    repeat = 1 + rng.geometric(0.05, count)
    structural = np.clip(np.exp(rng.normal(6.0, 1.4, count)), 50, 100_000).astype(np.int64)
    length = np.select([kind == 0, kind <= 2, kind == 3], [0, small, repeat], structural)
    loses = (kind == 1) | (kind == 4) | ((kind == 3) & (rng.random(count) < 0.5))
    rare = np.minimum(frequency, 1 - frequency) < 0.01
    r2 = rng.beta(20 * MEAN_R2[kind], 20 * (1 - MEAN_R2[kind])) * np.where(rare, 0.85, 1.0)
    genes = np.sort(rng.choice(np.arange(position[-1] + 1), size=max(1, int(position[-1] // 100_000)), replace=False))
    nearest = np.abs(position[:, None] - genes[None, :]).min(axis=1)
    return {
        "kind": kind, "ref_length": np.where(loses, length + 1, 1), "alt_length": np.where(loses, 1, length + 1), "sv_length": np.maximum(length, 1),
        "quality": r2, "log_tss_distance": np.log10(1.0 + nearest), "in_gene": nearest < 20_000, "in_exon": (nearest < 20_000) & (rng.random(count) < 0.05),
    }


def imputed(alleles: np.ndarray, frequency: np.ndarray, r2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Dosage codes [sites, people] of haplotypes [sites, 2 * people]: an allele is known with probability ``r2``."""
    known = rng.random(alleles.shape, dtype=np.float32) < r2[:, None]
    dosage = np.where(known, alleles, frequency[:, None].astype(np.float32))
    return np.rint(CODES_PER_ALLELE * (dosage[:, 0::2] + dosage[:, 1::2])).astype(np.uint8)


def principal_components(dosages: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """The leading components of standardized dosages [records, people], by a randomized range finder."""
    centred = dosages.astype(np.float32)
    centred -= centred.mean(axis=1, keepdims=True)
    centred /= np.maximum(centred.std(axis=1, keepdims=True), 1e-6)
    basis = np.linalg.qr(centred.T @ (centred @ rng.normal(size=(centred.shape[1], count + 10)).astype(np.float32)))[0]
    left, _, _ = np.linalg.svd(centred @ basis, full_matrices=False)
    scores = np.linalg.qr(centred.T @ left[:, :count])[0]
    return scores.astype(np.float64) * np.sqrt(centred.shape[1])


def causal_weight(kind: np.ndarray, in_exon: np.ndarray) -> np.ndarray:
    """How likely each record is to be causal, relative to the others."""
    return CAUSAL_WEIGHT[kind] * np.where(in_exon, 5.0, 1.0)


def causal_effects(kind: np.ndarray, in_exon: np.ndarray, frequency: np.ndarray, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``count`` causal records, structural ones and exons enriched, and their effects per allele before a trait's scale."""
    weight = causal_weight(kind, in_exon)
    chosen = rng.choice(kind.size, size=count, replace=False, p=weight / weight.sum())
    return chosen, rng.normal(size=count) * EFFECT_SCALE[kind[chosen]] * (2 * frequency[chosen] * (1 - frequency[chosen])) ** (FREQUENCY_POWER / 2)


def liability(genetic: np.ndarray, age: np.ndarray, sex: np.ndarray, heritability: float, rng: np.random.Generator) -> np.ndarray:
    return genetic + 0.2 * age + 0.2 * (sex - 0.5) + np.sqrt(1 - heritability) * rng.normal(size=genetic.size)


def with_cases(values: np.ndarray, share: float) -> np.ndarray:
    return (values > np.quantile(values, 1 - share)).astype(float)


def other_traits(cohort: Path, out: Path, count: int, cases: float | None, seed: int) -> list[str]:
    """The cohort with ``count`` other traits in the new directory ``out``, which links to its genotypes: their names. Each has causal
    records of its own by the cohort's rule, number and heritability; ``cases`` is the share of people with a disease, None for
    quantitative traits. The heritability counts the variance over all people, with the differences between ancestries. It is lower
    beyond the ancestry components, by an amount that depends on the trait's own effects: .016 of .05 for the trait of ``100k``.
    The genetic values are the dosages', since the cohort keeps no alleles."""
    out.mkdir(parents=True)
    for name in ("codes.npy", "records.npz", "people.npz", "summary.json"):
        (out / name).symlink_to((cohort / name).resolve())
    size, codes = json.loads((cohort / "summary.json").read_text()), np.load(cohort / "codes.npy", mmap_mode="r")
    records, covariates = np.load(cohort / "records.npz"), np.load(cohort / "people.npz")["covariates"]
    traits, names = {}, [f"trait{index}" for index in range(count)]
    for index, name in enumerate(names):
        rng = np.random.default_rng([seed, index])
        chosen, effect = causal_effects(records["kind"], records["in_exon"], records["frequency"], size["causal"], rng)
        genetic = np.zeros(codes.shape[1])
        for start in range(0, chosen.size, 256):
            genetic += effect[start : start + 256] @ codes[chosen[start : start + 256]].astype(np.float32)
        genetic = np.sqrt(size["heritability"]) / genetic.std() * (genetic - genetic.mean())
        values = liability(genetic, covariates[:, 0], covariates[:, 1], size["heritability"], rng)
        traits |= {name: values if cases is None else with_cases(values, cases), f"genetic_{name}": genetic}
    np.savez(out / "traits.npz", **traits)
    return names


def simulate(size: Size, seed: int, out: Path) -> dict:
    """Write one cohort to the new directory ``out``: ``codes.npy`` [records, people] (dosage x 127), ``records.npz``
    (the public table), ``people.npz`` (covariates, split) and ``traits.npz`` (both traits and the genetic values)."""
    out.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    people = size.training + size.test
    counts = {name: int(share * people) for name, share in ANCESTRY.items()}
    counts["CEU"] += people - sum(counts.values())
    order = rng.permutation(people)  # so that the split and the row order carry no ancestry
    codes = np.lib.format.open_memmap(out / "codes.npy", mode="w+", dtype=np.uint8, shape=(size.records, people))
    causal_share = rng.multinomial(size.causal, np.full(size.chromosomes, 1 / size.chromosomes))
    tables, panels, genetic, structural = [], [], np.zeros(people), np.zeros(people)
    wanted = np.diff(np.linspace(0, size.records, size.chromosomes + 1).astype(int))
    first = 0
    for index in range(size.chromosomes):
        position, centimorgans, alleles = chromosome(counts, int(size.megabases * 1e6), int(wanted[index]), order, int(rng.integers(2**31)), size.early_migration, int(size.still_megabases * 1e6), size.pace)
        frequency = alleles.mean(axis=1)
        table = records_of(position, frequency, rng)
        kind, effect = table["kind"], np.zeros(position.size)
        chosen, effects = causal_effects(kind, table["in_exon"], frequency, causal_share[index], rng)
        effect[chosen] = effects
        genotypes = alleles[:, 0::2] + alleles[:, 1::2]
        genetic += effect[chosen] @ genotypes[chosen]
        large = chosen[kind[chosen] >= 3]
        structural += effect[large] @ genotypes[large]
        del genotypes
        for start in range(0, position.size, 1024):
            block = slice(start, start + 1024)
            codes[first + start : first + min(start + 1024, position.size)] = imputed(alleles[block], frequency[block], table["quality"][block], rng)
        common = np.flatnonzero((np.minimum(frequency, 1 - frequency) > 0.05) & (kind == 0))
        panels.append(codes[first + np.sort(rng.choice(common, size=min(common.size, 5_000 // size.chromosomes), replace=False))])
        tables.append({"chromosome": np.full(position.size, index + 1), "position": position, "centimorgans": centimorgans, "frequency": frequency, "effect": effect, **table})
        first += position.size
        print(f"simulated chromosome {index + 1} of {size.chromosomes}", flush=True)
    codes.flush()
    scale = np.sqrt(size.heritability) / genetic.std()
    components = principal_components(np.concatenate(panels), PRINCIPAL_COMPONENTS, rng)
    age, sex = rng.normal(size=people), rng.integers(0, 2, people).astype(float)
    centred = scale * (genetic - genetic.mean())
    trait = liability(centred, age, sex, size.heritability, rng)
    np.savez(out / "records.npz", class_names=np.array(CLASSES), **{name: np.concatenate([table[name] for table in tables]) for name in tables[0]})
    np.savez(out / "people.npz", covariates=np.column_stack([age, sex, components]), covariate_names=np.array(["age", "sex", *[f"pc{k + 1}" for k in range(PRINCIPAL_COMPONENTS)]]),
             training=np.arange(people) < size.training)
    np.savez(out / "traits.npz", quantitative=trait, binary=with_cases(trait, PREVALENCE), genetic=centred)
    kinds = np.concatenate([table["kind"] for table in tables])
    summary = {**asdict(size), "seed": seed, "classes": dict(zip(CLASSES, np.bincount(kinds, minlength=len(CLASSES)).tolist())),
               "structural_share_of_genetic_variance": float(np.cov(scale * structural, centred)[0, 1] / centred.var())}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":  # SIZE SEED OUT
    simulate(SIZES[sys.argv[1]], int(sys.argv[2]), Path(sys.argv[3]))
