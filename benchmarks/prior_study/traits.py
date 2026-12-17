"""Traits drawn from known priors on a cohort of real haplotypes, to ask whether the learned prior earns its keep.

Every trait's effects are drawn from a prior written down in full, so the same fit can be given the true prior (the
oracle) and what the fit learns can be compared with the truth. An effect per ALT allele is

    b_j ~ sum_k w_ck N(0, exp(node_k + s_j)),   c the record's class,

with w a class's mixing weights over the log-variance nodes and s_j a function of the record's annotations. The nodes
are shifted so that the expected genetic variance is the scenario's heritability; the effects are not rescaled after
the draw, so the oracle's prior is exactly the one they came from.

Scenarios, fixed before any fit (ALPHA: log s_j falls with log 2p(1 - p), per-allele variance rising for rare alleles):

- ``infinitesimal``: every record causal, one variance per allele. One Gaussian is the truth; every class, length,
  frequency and annotation is noise.
- ``sparse``: 0.5% causal, one variance. One density is the truth; every annotation is noise.
- ``classes``: the share of causal records and their variance differ by class (CLASS_EFFECTS), with ALPHA.
- ``sv_per_record``: 1% causal; a causal record of at least 50 bp has 20 times the variance, with ALPHA.
- ``sv_per_base``: 1% causal; variance proportional to the square root of the length in bases, with ALPHA.
- ``annotated``: 1% causal; variance follows smooth curves of length and distance to the nearest gene start, and is
  higher in exons, with ALPHA.
- ``wrong``: 1% causal with t effects on 2.5 degrees of freedom; variance steps up within 5 kb of a gene start and
  oscillates with log length, which the spline of a few knots cannot follow.
- ``structured``: ``annotated``, plus an ancestry effect on the trait worth 5% of its variance.
- ``binary_5`` and ``binary_20``: ``annotated`` on the liability scale, with 5% and 20% cases.
- ``sparse_binary_0.5`` to ``infinitesimal_binary_5``: ``sparse`` and ``infinitesimal`` on the liability scale, with 0.5, 1, 2 and
  5% cases. A seed has the same effects and noise as in the quantitative trait, so only the cases differ.
- ``null``: no genetic effect at all, whatever heritability the folder names. A fit must find nothing.
- ``sv_0``, ``sv_1``, ``sv_3``, ``sv_10``, ``sv_30``: 1% causal, with ALPHA; a causal SV (a record of at least 50 bp) has
  that many times another record's variance. ``sv_10_often``: 10% of the SVs are causal. A seed has the same causal
  records, draws and noise in all of them; the heritability stays the same, so more for the SVs is less for the rest.
- ``cases_50``, ``cases_10``, ``cases_2``: ``annotated`` on the liability scale, with that many percent cases. A seed has the
  same liability in all three, and only the threshold differs.
- ``sv_10_often_binary_50``, ``_10``, ``_2``: ``sv_10_often`` as a liability, likewise.
- ``real_measured``, ``real_most_polygenic``, ``real_disease_binary_10``, ``real_few_cases_binary_1`` (REALISTIC): as many acting
  records, and as much signal, for each independent piece of the genome as published for people's traits. Every record acts with the
  same chance, with one variance but for POWER. Only for the cohort ``chromosome`` and 100,000 people, whose pieces were counted; the
  heritability in the folder's name is a multiple of the scenario's own.

    python -m benchmarks.prior_study.traits --cohort <cohort> --seeds 5
    python -m benchmarks.prior_study.traits --cohort <cohort> --seeds 32 --scenarios sv_0 sv_10 --heritabilities 0.0008 0.05
    python -m benchmarks.prior_study.traits --cohort <cohort> --measured
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import norm

from sv_pgs.config import VariantClass
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.variant_typing import (
    normalize_variant_token,
    structural_variant_class_from_token,
)

STUDY_SEED = 20261215
CONTEST = ("infinitesimal", "sparse", "classes", "sv_per_record", "sv_per_base", "annotated", "wrong", "structured", "binary_5", "binary_20")
OPEN_SEEDS = {*range(10), *range(20, 30), *range(40, 64), *range(300, 312), *range(330, 342), *range(342, 366)}
"""Every other seed of these scenarios is kept for a final table of the contest (benchmarks/CONTEST.md)."""
SV_SCENARIOS = {"sv_0": (0.0, 0.01), "sv_1": (1.0, 0.01), "sv_3": (3.0, 0.01), "sv_10": (10.0, 0.01), "sv_30": (30.0, 0.01), "sv_10_often": (10.0, 0.1)}
"""A causal SV's variance relative to another causal record's, and the share of SVs that are causal."""
CASE_SCENARIOS = {"cases_50": 0.5, "cases_10": 0.1, "cases_2": 0.02}
FEW_CASES = {f"{scenario}_binary_{share}": (scenario, float(share) / 100) for scenario in ("sparse", "infinitesimal") for share in ("0.1", "0.5", "1", "2", "5", "50")}
"""The quantitative scenario behind each, and the share of cases."""
SV_CASES = {f"sv_10_often_binary_{share}": ("sv_10_often", share / 100) for share in (50, 10, 2)}
BEHIND = {**FEW_CASES, **SV_CASES}
REALISTIC = {"real_measured": (0.12, 0.18, None), "real_most_polygenic": (0.5, 0.49, None), "real_disease_binary_10": (0.05, 0.061, 0.1), "real_few_cases_binary_1": (0.013, 0.034, 0.01)}
"""For each independent piece of the genome, among the records with a minor allele frequency from COUNTED on: how many act, and people x heritability that they
explain, on the scale of zeros and ones for a yes/no trait; and the share of cases. The numbers behind them are published ones for people's traits, as 100,000 people see
them. The disease with few cases is one of 500,000 people (``results/contest_realistic``)."""
COUNTED, PIECES, REALISTIC_PEOPLE = 0.01, 3017.3, 100_000
"""PIECES: the independent ones among those records of the cohort ``chromosome``, records^2 / (sum of r^2 over all pairs), as in ``results/independent_pieces``."""
POWER = -0.5
"""ALPHA of the realistic scenarios: between the -0.38 below and the -0.58 to -0.65 of Zeng et al. (2021) and Prive et al. (2023)."""
SCENARIOS = (*CONTEST, "null", *SV_SCENARIOS, *CASE_SCENARIOS, *BEHIND, *REALISTIC)
HERITABILITIES = (0.007, 0.05)
"""Chromosome 22 carries about 1/70 of a genome's heritability: 0.7% of the variance for a trait of heritability 0.5.
5% is the stronger setting."""
ALPHA = -0.38
"""Per-allele variance proportional to [2p(1 - p)]^ALPHA: the mean over 25 UK Biobank traits (Schoech et al. 2019)."""
CLASS_EFFECTS = {
    "snv": (0.005, 1.0), "deletion": (0.02, 2.0), "insertion": (0.02, 2.0), "str_vntr_repeat": (0.03, 4.0),
    "duplication": (0.2, 10.0), "inversion": (0.2, 10.0), "insertion_mei": (0.1, 5.0),
}
"""``classes``: each class's causal share and causal variance relative to an SNV's; other classes as duplications."""
ZERO_NODE = -40.0
"""The log variance, relative to a causal record's, that stands for no effect."""
TAIL_FREEDOM = 2.5
ANCESTRY_VARIANCE = 0.05
PREVALENCE = {"binary_5": 0.05, "binary_20": 0.2, **CASE_SCENARIOS, **{name: share for name, (_, share) in BEHIND.items()},
              **{name: share for name, (_, _, share) in REALISTIC.items() if share}}
COVARIATE_EFFECTS = {"sex": 0.2, "age": 0.15}
BLOCK = 2048
RELIABILITY = {"str_vntr_repeat": (6.0, 2.0), "long": (3.0, 2.0)}
"""``--measured``: the Beta law of r^2 of repeats (mean 0.75) and of other records of at least 50 bp (mean 0.6)."""
ABSENT = 0.15
"""``--measured``: the share of records of at least 50 bp that no one measured."""


def covariate_part(samples: dict) -> np.ndarray:
    """What sex and age add to every person's trait, or liability."""
    age = (samples["age"] - samples["age"].mean()) / samples["age"].std()
    return COVARIATE_EFFECTS["sex"] * samples["sex"] + COVARIATE_EFFECTS["age"] * age


def information(cases: float) -> float:
    """How many people with a measured liability tell as much about small effects on it as one person of whom only the yes or
    no is known, where a share ``cases`` says yes."""
    return float(norm.pdf(norm.ppf(cases)) ** 2 / (cases * (1.0 - cases)))


def own_heritability(scenario: str, table: dict) -> float:
    """What a heritability of 1 in a folder's name stands for: in REALISTIC the share of the variance, or of the liability's, that gives the scenario's signal."""
    if scenario not in REALISTIC:
        return 1.0
    _, signal, cases = REALISTIC[scenario]
    explains = np.power(2.0 * table["frequency"] * (1.0 - table["frequency"]), 1.0 + POWER)
    return signal * PIECES / (REALISTIC_PEOPLE * (information(cases) if cases else 1.0)) * float(explains.sum() / explains[counted(table)].sum())


def counted(table: dict) -> np.ndarray:
    return np.minimum(table["frequency"], 1.0 - table["frequency"]) >= COUNTED


def tail_nodes(freedom: float, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Log-variance nodes and weights of a t distribution as a normal scale mixture: its inverse-gamma mixing density."""
    nodes = np.arange(-6.0, 12.0, spacing)
    log_density = -0.5 * freedom * nodes - 0.5 * freedom * np.exp(-nodes)
    weights = np.exp(log_density - log_density.max())
    return nodes, weights / weights.sum()


def architecture(name: str, table: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(nodes [K], weights [classes, K], log scale [records], class [records]) of a scenario, before the heritability sets
    the level. The classes are the truth's own: the store's, or in SV_SCENARIOS other records and SVs. The nodes are
    evenly spaced, so the oracle can use them as the fit's lattice."""
    name = BEHIND[name][0] if name in BEHIND else name
    labels, classes = table["class_labels"], table["class_index"]
    length, frequency = np.log(table["sv_length"].astype(np.float64)), table["frequency"]
    log_variance = np.log(2.0 * frequency * (1.0 - frequency))
    scale = np.zeros(classes.size)
    share = np.full(len(labels), 0.01)
    nodes, tail = np.array([0.0]), np.array([1.0])
    if name == "infinitesimal":
        share[:] = 1.0
    elif name in ("sparse", "null"):
        share[:] = 0.005
    elif name in REALISTIC:
        share[:] = REALISTIC[name][0] * PIECES / counted(table).sum()
        scale += POWER * log_variance
    else:
        scale += ALPHA * log_variance
    if name == "classes":
        effects = [CLASS_EFFECTS.get(label, CLASS_EFFECTS["duplication"]) for label in labels]
        share = np.array([causal for causal, _fold in effects])
        scale += np.log([fold for _causal, fold in effects])[classes]
    elif name in SV_SCENARIOS:
        relative, causal = SV_SCENARIOS[name]
        classes, share = table["is_sv"].astype(np.int64), np.array([0.01, causal if relative else 0.0])
        scale += np.log(relative or 1.0) * classes
    elif name == "sv_per_record":
        scale += np.log(20.0) * (table["sv_length"] >= 50)
    elif name == "sv_per_base":
        scale += 0.5 * length
    elif name in ("annotated", "structured", *PREVALENCE) and name not in REALISTIC:
        scale += 2.5 * np.exp(-0.5 * np.square((length - np.log(1000.0)) / 2.0)) - 0.3 * (table["log_tss_distance"] - np.log(10_000.0)) + 1.5 * table["in_exon"]
    elif name == "wrong":
        scale += 1.5 * np.sin(2.0 * length) + 2.0 * (table["log_tss_distance"] < np.log(5_000.0))
        nodes, tail = tail_nodes(TAIL_FREEDOM, 0.5)
    spacing = 0.5 if nodes.size > 1 else -ZERO_NODE / 4.0
    lattice = np.arange(ZERO_NODE, nodes[-1] + 0.5 * spacing, spacing)
    weights = np.zeros((share.size, lattice.size))
    weights[:, lattice.size - nodes.size:] = share[:, None] * tail
    weights[:, 0] += 1.0 - share
    return lattice, weights, scale, classes


def study_table(variants: dict[str, np.ndarray], frequency: np.ndarray) -> dict:
    """The records' fields the truths and the fits read: the store's class, its length, frequency and annotations."""
    cls, change = variants["cls"], variants["len_change"]
    names = np.empty(cls.size, dtype=object)
    names[cls == 0] = VariantClass.SNV.value
    names[(cls == 1) & (change < 0)] = VariantClass.DELETION.value
    names[(cls == 1) & (change > 0)] = VariantClass.INSERTION.value
    names[cls == 2] = VariantClass.STR_VNTR_REPEAT.value
    for token in np.unique(variants["svtype"][cls == 3]):
        known = normalize_variant_token(str(token))
        members = (cls == 3) & (variants["svtype"] == token)
        if known in (None, ".", ""):
            names[members] = np.where(change[members] < 0, VariantClass.DELETION.value, VariantClass.INSERTION.value)
        else:
            names[members] = structural_variant_class_from_token(known).value
    labels, index = np.unique(names.astype(str), return_inverse=True)
    rng = np.random.default_rng(STUDY_SEED)
    count = cls.size
    return {
        "class_labels": labels.tolist(), "class_index": index, "class_names": names.astype(str),
        "sv_length": np.maximum(np.abs(change), 1), "is_sv": cls == 3, "frequency": frequency,
        "in_exon": variants["in_exon"].astype(np.float64), "in_gene": variants["in_gene"].astype(np.float64),
        "log_tss_distance": variants["log_tss_distance"],
        # Annotations that no scenario reads.
        "noise_smooth": np.sin(variants["pos"] / 150_000.0) + 0.3 * rng.standard_normal(count), "noise_normal": rng.standard_normal(count),
        "noise_common": (rng.random(count) < 0.3).astype(np.float64), "noise_rare": (rng.random(count) < 0.03).astype(np.float64),
    }


FIT_ANNOTATIONS = ("sv_length", "in_exon", "in_gene", "log_tss_distance", "noise_smooth", "noise_normal", "noise_common", "noise_rare")


def stream(scenario: str) -> int:
    """The number a scenario's random draws are seeded with: one for all of SV_SCENARIOS, one for all of CASE_SCENARIOS, and
    in BEHIND that of the quantitative trait behind it."""
    if scenario in BEHIND:
        scenario = BEHIND[scenario][0]
    return SCENARIOS.index(next((next(iter(group)) for group in (SV_SCENARIOS, CASE_SCENARIOS) if scenario in group), scenario))


def draw_effects(scenario: str, seed: int, table: dict, genotype_variance: np.ndarray, heritability: float) -> dict:
    """One trait's effects per ALT allele with the prior they were drawn from, its nodes at the level that gives the
    expected genetic variance ``heritability``. A seed's effects at two heritabilities differ by one factor only."""
    lattice, weights, scale, classes = architecture(scenario, table)
    heritability *= own_heritability(scenario, table)
    expected = float(np.sum(genotype_variance * np.exp(scale) * (weights @ np.exp(lattice))[classes]))
    level = np.log(heritability / expected)
    rng = np.random.default_rng([STUDY_SEED, stream(scenario), seed])
    node = (rng.random(classes.size)[:, None] > np.cumsum(weights, axis=1)[classes][:, :-1]).sum(axis=1)
    effects = rng.standard_normal(classes.size) * np.exp(0.5 * (lattice[node] + scale + level))
    if scenario == "null":
        weights = np.eye(1, lattice.size).repeat(len(weights), axis=0)
    effects[(node == 0) | (scenario == "null")] = 0.0
    return {"effects": effects, "nodes": lattice + level, "weights": weights, "log_scale": scale, "class_index": classes}


def write_measured(cohort: Path) -> None:
    """The cohort's codes with repeats and SVs measured with error: ``observed_measured.npy`` and its r^2.

    Each allele is read correctly with probability q and otherwise drawn from the allele's frequency p. The code is the
    conditional mean q o + 2 (1 - q) p of the genotype given its reading o: calibrated, with r^2 = q^2. An absent
    record has r^2 = 0 and one value in everybody. The traits stay those of the true genotypes.

    The reading errors ignore the neighbours, so a tag SNV knows something of the genotype that the code does not, and a
    correct fit moves effect onto it: a record read at r^2 = R with a perfect tag at correlation c keeps the share
    (1 - c^2) / (1 - R c^2) of its effect. Total accuracy and calibration are fair here; what a class or a length
    learned is not to be held against the truth, and the oracle's prior is no longer the best one."""
    codes, table = np.load(cohort / "observed_truth.npy", mmap_mode="r"), dict(np.load(cohort / "study_table.npz"))
    frequency = table["frequency"]
    count, people = codes.shape
    rng = np.random.default_rng([STUDY_SEED, 1_000, 0])
    repeat, long = table["class_names"] == "str_vntr_repeat", table["sv_length"] >= 50
    r2 = np.where(repeat, rng.beta(*RELIABILITY["str_vntr_repeat"], count), np.where(long, rng.beta(*RELIABILITY["long"], count), 1.0))
    r2[long & (rng.random(count) < ABSENT)] = 0.0
    observed = np.lib.format.open_memmap(cohort / "observed_measured.npy", mode="w+", dtype=np.uint8, shape=(count, people))
    for row in range(count):
        read, truth = np.sqrt(r2[row]), np.asarray(codes[row])
        if r2[row] == 1.0:
            observed[row] = truth
            continue
        alleles = np.stack([truth >= CODES_PER_DOSAGE, truth == 2 * CODES_PER_DOSAGE])
        drawn = rng.random((2, people)) < frequency[row]
        reading = np.where(rng.random((2, people)) < read, alleles, drawn).sum(axis=0)
        observed[row] = np.rint(CODES_PER_DOSAGE * (read * reading + 2.0 * (1.0 - read) * frequency[row]))
    observed.flush()
    np.savez(cohort / "imputation_measured.npz", info=r2)
    print(f"measured: {int(np.sum(r2 == 0.0))} records absent, {int(np.sum((r2 > 0.0) & (r2 < 1.0)))} with error, mean r2 {r2[(r2 > 0.0) & (r2 < 1.0)].mean():.3f}", flush=True)


def save(path: Path, **arrays: np.ndarray) -> None:
    """``path`` in one move: a fit that reads the cohort at this moment finds the old file or the new one, whole."""
    partial = path.with_suffix(".partial.npz")
    np.savez(partial, **arrays)
    partial.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=5, help="how many, counted from --first")
    parser.add_argument("--first", type=int, default=0, help="the first seed")
    parser.add_argument("--final", action="store_true", help="draw the final comparison's seeds too, in a cohort of their own")
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    parser.add_argument("--heritabilities", nargs="+", type=float, default=HERITABILITIES)
    parser.add_argument("--measured", action="store_true", help="only write the codes with repeats and SVs measured with error, after the traits")
    args = parser.parse_args()
    seeds = range(args.first, args.first + args.seeds)
    if not args.final and (kept := sorted(set(seeds) - OPEN_SEEDS)) and set(args.scenarios) & {*CONTEST, *FEW_CASES}:
        parser.error(f"seeds {', '.join(map(str, kept))} of the contest's scenarios are kept for its final tables (CONTEST.md) and need --final")
    if args.measured:
        write_measured(args.cohort)
        return
    codes = np.load(args.cohort / "observed_truth.npy", mmap_mode="r")
    samples = np.load(args.cohort / "samples.npz")
    count, people = codes.shape
    training = np.flatnonzero(~samples["is_test"])
    mean, variance = np.empty(count), np.empty(count)
    for first in range(0, count, BLOCK):
        block = np.asarray(codes[first:first + BLOCK])[:, training].astype(np.float32) / CODES_PER_DOSAGE
        mean[first:first + BLOCK], variance[first:first + BLOCK] = block.mean(axis=1), block.var(axis=1)
    np.save(args.cohort / "frequency.npy", np.clip(mean / 2.0, 0.5 / people, 1.0 - 0.5 / people))
    table = study_table(dict(np.load(args.cohort / "variants.npz")), np.load(args.cohort / "frequency.npy"))
    save(args.cohort / "study_table.npz", **table)
    print(dict(zip(table["class_labels"], np.bincount(table["class_index"]).tolist())), flush=True)

    keys = [(scenario, heritability, seed) for scenario in args.scenarios for heritability in args.heritabilities for seed in seeds]
    truths = [draw_effects(scenario, seed, table, variance, heritability) for scenario, heritability, seed in keys]
    effects = np.column_stack([truth["effects"] for truth in truths]).astype(np.float32)
    genetic = np.zeros((people, len(keys)), dtype=np.float64)
    for first in range(0, count, BLOCK):
        block = np.asarray(codes[first:first + BLOCK], dtype=np.float32) / CODES_PER_DOSAGE - mean[first:first + BLOCK, None].astype(np.float32)
        genetic += block.T @ effects[first:first + BLOCK]

    ancestry = samples["realized_proportions"].astype(np.float64)
    noise = np.random.default_rng(STUDY_SEED)
    # The fits' ancestry covariates: every person's proportions as principal components would give them, not exactly.
    save(args.cohort / "pcs_truth.npz", pcs=ancestry[:, :4] + 0.03 * noise.standard_normal((people, 4)))
    fixed = covariate_part(samples)
    for column, ((scenario, heritability, seed), truth) in enumerate(zip(keys, truths)):
        rng = np.random.default_rng([STUDY_SEED, stream(scenario), seed, 1])
        explained = heritability * own_heritability(scenario, table)
        liability = genetic[:, column] + np.sqrt(1.0 - explained) * rng.standard_normal(people)
        if scenario == "structured":
            levels = ancestry @ rng.standard_normal(ancestry.shape[1])
            liability += np.sqrt(ANCESTRY_VARIANCE) * (levels - levels.mean()) / levels.std()
        phenotype = fixed + liability
        risk = {}
        if scenario in PREVALENCE:
            threshold = np.quantile(phenotype, 1.0 - PREVALENCE[scenario])
            risk = {"risk": norm.cdf((fixed + genetic[:, column] - threshold) / np.sqrt(1.0 - explained))}  # what the genetic value and the covariates say
            phenotype = (phenotype > threshold).astype(np.float64)
        out = args.cohort / "study" / f"{scenario}_h{heritability}_s{seed}"
        out.mkdir(parents=True, exist_ok=True)
        causal = np.flatnonzero(truth["effects"])
        save(
            out / "truth.npz", genetic_value=genetic[:, column], phenotype=phenotype, **risk, causal=causal, per_allele=truth["effects"][causal],
            genotype_means=mean[causal], nodes=truth["nodes"], weights=truth["weights"], log_scale=truth["log_scale"], class_index=truth["class_index"],
        )
        print(scenario, heritability, seed, causal.size, round(float(genetic[:, column].var()), 5), flush=True)


if __name__ == "__main__":
    main()
