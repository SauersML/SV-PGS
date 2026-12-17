"""Genes with rare variants that break or double them, added to a cohort of the study, and traits in which such variants
share a part of their effect (benchmarks/results/gene_sharing).

    python -m benchmarks.prior_study.genes --base <cohort/chr22> --out <cohort of its own> --seeds 16

The base cohort's records and people stay as they are. Behind the last record come the genes: for each of them the copies a
person has lost and the copies added, as two records of their own, then its rare variants. An effect per allele is

    b_j = sqrt(rho) c_g + sqrt(1 - rho) d_j,

c_g for each gene, one for lost copies and one for added ones, and d_j for each variant, all from the same law: CAUSAL of them
are not 0, with one variance. So a variant's effect has the same variance whatever rho is. The traits are the base cohort's
of BASE_SCENARIO with these effects added; a folder's heritability is the expected variance of the added part alone.

``arms.py fit --measurement own`` hides the genes' records from a fit, ``--measurement genes`` their variants. All are judged on
the same people and the same truth.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from benchmarks.prior_study import traits
from benchmarks.prior_study.traits import STUDY_SEED, save
from sv_pgs.config import VariantClass
from sv_pgs.dosage_store import CODES_PER_DOSAGE

BASE_SCENARIO, BASE_HERITABILITY = "sv_10_often", 0.05
CAUSAL = 0.1
"""The share of the c_g, and of the d_j, that are not 0."""
SCENARIOS = {
    "gene_0": (0.0, None, None), "gene_30": (0.3, None, None), "gene_70": (0.7, None, None), "gene_100": (1.0, None, None),
    "gene_70_against": (0.7, "against", None), "gene_70_same_genes": (0.7, "same_genes", None),
    **{f"gene_{share}_cases_{percent}": (share / 100, None, percent / 100) for share in (0, 70) for percent in (10, 2)},
}
"""rho; what else is true; and the share of cases, if yes/no. ``against``: an added copy has the opposite effect of a lost one,
otherwise one of its own. ``same_genes``: d_j is not 0 only where c_g is not, as if a variant acted through its gene's expression;
the fits take the two for independent all the same."""
FREQUENCY = (4e-6, 3e-3)
"""A variant's frequency p in the whole cohort has density 1/p^2 between these. With an exponential law for a gene's expected number
of variants this is close to gnomAD 2.1.1 (125,748 exomes, 19,197 genes): 4, 11, 24 and 55 loss-of-function sites at the
quartiles and the 95th percentile of the genes, and a median of 1.5 carriers of a site in 100,000 people."""
SV_SHARE, DOUBLING_SHARE = 0.25, 0.3
"""The share of the variants that are structural, and of these that add a copy of the whole gene."""
GENE_SPACING = 200_000
LOST, ADDED = "lost", "added"
BREAKING = "breaking"
"""The label under which ``arms.assess`` judges the variants and the genes' records together: only their sum has a meaning."""
GENE_CLASS = VariantClass.OTHER_COMPLEX_SV.value
"""The class that stands for the genes' records in a fit with a learned prior. No record of the base cohort has it."""
BASE, VARIANT, GENE = 0, 1, 2
"""``study_table.npz``, ``part``: a record of the base cohort, a variant that breaks or doubles a gene, or a gene's own record."""
LATTICE_SPACING = 0.4
"""For the variants' prior without the genes' records: exp(-0.4) and exp(-1.2) are 0.67 and 0.30, for 0.7 and 0.3."""


def draw_gene(mean: float, everywhere: float, group: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(copies [variants, people], doubles [variants]) of a gene, over all genes with ``mean`` variants on average; those that
    nobody carries are left out. A variant belongs to one ancestry group, at p over the group's share of the people, but the share
    ``everywhere`` of them is found in all groups. Nobody has lost, or gained, more than two copies: such a gene is drawn again."""
    share = np.bincount(group) / group.size
    while True:
        count = rng.poisson(rng.exponential(mean))
        copies = np.zeros((count, group.size), dtype=np.uint8)
        doubles = (rng.random(count) < SV_SHARE) & (rng.random(count) < DOUBLING_SHARE)
        for row in range(count):
            frequency, members = 1.0 / rng.uniform(1.0 / FREQUENCY[1], 1.0 / FREQUENCY[0]), np.arange(group.size)
            if rng.random() >= everywhere:
                home = rng.choice(share.size, p=share)
                frequency, members = frequency / share[home], np.flatnonzero(group == home)
            haplotypes = rng.choice(2 * members.size, size=rng.binomial(2 * members.size, frequency), replace=False)
            np.add.at(copies[row], members[haplotypes // 2], 1)
        if all(copies[doubles == kind].sum(axis=0).max(initial=0) <= 2 for kind in (False, True)):
            carried = copies.any(axis=1)
            return copies[carried], doubles[carried]


def gene_records(copies: np.ndarray, doubles: np.ndarray, start: int, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """One gene's records in the order of their positions: the copies lost and added, where any are, then its variants.
    The genes' records span the gene, so the engine keeps it in one block."""
    kinds = [kind for kind in (LOST, ADDED) if np.any(doubles == (kind == ADDED))]
    count = doubles.size
    structural = doubles | (rng.random(count) < SV_SHARE * (1 - DOUBLING_SHARE) / (1 - SV_SHARE * DOUBLING_SHARE))
    length = np.exp(rng.uniform(np.log(50.0), np.log(50_000.0), count)).astype(np.int64)
    # Of the small variants a third shift the reading frame; the others change one base.
    change = np.where(doubles, length, np.where(structural, -length, rng.choice([0, 0, 0, 0, -1, 1], count)))
    position = np.sort(start + rng.integers(1, GENE_SPACING // 4, count))
    genes = len(kinds)
    fields = {
        "pos": np.concatenate([np.full(genes, start), position]), "len_change": np.concatenate([np.zeros(genes, dtype=np.int64), change]),
        "ref_len": np.concatenate([np.full(genes, GENE_SPACING // 2), 1 + np.maximum(-change, 0)]),
        "alt_len": np.concatenate([np.full(genes, GENE_SPACING // 2), 1 + np.maximum(change, 0)]),
        "cls": np.concatenate([np.zeros(genes, dtype=np.int64), np.where(structural, 3, np.where(change == 0, 0, 1))]),
        "svtype": np.concatenate([np.full(genes, ""), np.where(doubles, "DUP", np.where(structural, "DEL", ""))]),
        "part": np.concatenate([np.full(genes, GENE), np.full(count, VARIANT)]),
        "adds": np.concatenate([np.array(kinds) == ADDED, doubles]),
    }
    return np.concatenate([np.stack([copies[doubles == (kind == ADDED)].sum(axis=0) for kind in kinds]).astype(np.uint8), copies]), fields


def added_effects(rho: float, case: str | None, table: dict[str, np.ndarray], seed: int) -> np.ndarray:
    """The effects of the genes' records and of their variants, in units of the standard deviation of one that is not 0. A
    seed has the same draws for every rho."""
    rng = np.random.default_rng([STUDY_SEED, 2_001, seed])
    part, gene, adds = table["part"], table["gene"], table["adds"]
    chosen, own = rng.random(part.size) < CAUSAL, rng.standard_normal(part.size)
    shared = (rng.random((2, gene.max() + 1)) < CAUSAL) * rng.standard_normal((2, gene.max() + 1))
    if case == "against":
        shared[1] = -shared[0]
    elif case == "same_genes":
        chosen = shared[adds.astype(np.int64), gene] != 0.0
    effects = np.where(part == VARIANT, np.sqrt(1.0 - rho) * chosen * own, 0.0)
    records = part == GENE
    effects[records] = np.sqrt(rho) * shared[adds[records].astype(np.int64), gene[records]]
    return effects


def priors(base: dict[str, np.ndarray], table: dict[str, np.ndarray], variance: np.ndarray, rho: float, case: str | None, effect_variance: float) -> dict[str, dict[str, np.ndarray]]:
    """The true prior of a fit that sees everything (``truth``), only the variants (``own``) or only the genes' records
    (``genes``), each as ``truth.npz`` holds one. ``variance`` is the records' genotype variance and ``effect_variance`` that of
    an effect that is not 0.

    Without the genes' records a variant's effect is the sum of its two parts, a mixture of their variances. Without the
    variants, a gene's effect is c_g and the mean of the d_j over its carriers; its prior has the variance of that sum, with
    CAUSAL of the genes not 0."""
    part, gene, adds = table["part"], table["gene"], table["adds"]
    nodes = base["nodes"]
    sparse = np.zeros(nodes.size)
    sparse[[0, -1]] = 1.0 - CAUSAL, CAUSAL
    scale, classes = np.concatenate([base["log_scale"], np.zeros(np.sum(part != BASE))]), np.concatenate([base["class_index"], np.full(np.sum(part != BASE), 0)])
    first = base["weights"].shape[0]
    classes[part == VARIANT], classes[part == GENE] = first, first + 1
    level = np.log(effect_variance) - nodes[-1]

    def prior(weights: list[np.ndarray], scales: tuple[np.ndarray | float, np.ndarray | float], lattice: np.ndarray, others: np.ndarray) -> dict[str, np.ndarray]:
        scaled = scale.copy()
        scaled[part == VARIANT], scaled[part == GENE] = scales
        return {"nodes": lattice, "weights": np.vstack([others, *weights]), "log_scale": scaled, "class_index": classes}

    def share(value: float) -> tuple[np.ndarray, float]:
        """The mixture and the log scale of the part of the effect with ``value`` of its variance."""
        return (sparse, level + np.log(value)) if value > 0.0 else (np.eye(1, nodes.size)[0], 0.0)

    (own, own_scale), (shared, shared_scale) = share(1.0 - rho), share(rho)
    everything = prior([own, shared], (own_scale, shared_scale), nodes, base["weights"])

    lattice = nodes[-1] - LATTICE_SPACING * np.arange(round((nodes[-1] - nodes[0]) / LATTICE_SPACING), -1, -1)
    fine = np.zeros((first, lattice.size))
    fine[:, np.abs(lattice[:, None] - nodes).argmin(axis=0)] = base["weights"]
    alone = np.zeros(lattice.size)
    one = 0.0 if case == "same_genes" else CAUSAL * (1.0 - CAUSAL)
    two = CAUSAL if case == "same_genes" else CAUSAL**2
    for probability, value in ((1.0 - 2.0 * one - two, 0.0), (one, rho), (one, 1.0 - rho), (two, 1.0)):
        alone[0 if value == 0.0 else np.abs(lattice - lattice[-1] - np.log(value)).argmin()] += probability
    variants_only = prior([alone, np.eye(1, lattice.size)[0]], (level, 0.0), lattice, fine)

    both = [np.bincount(2 * gene[part == VARIANT] + adds[part == VARIANT], weights=variance[part == VARIANT] ** power, minlength=2 * gene.max() + 2) for power in (1, 2)]
    key = 2 * gene[part == GENE] + adds[part == GENE]
    # A gene without a carrier among those who may train isn't in any fit.
    mean_square = np.divide(both[1][key], np.square(both[0][key]), out=np.ones(key.size), where=both[0][key] > 0.0)
    genes_only = prior([np.eye(1, nodes.size)[0], sparse], (0.0, level + np.log(rho + (1.0 - rho) * mean_square)), nodes, base["weights"])
    return {"truth": everything, "own": variants_only, "genes": genes_only}


def write_cohort(base: Path, out: Path, genes: int, variants: float, everywhere: float, draw: int) -> None:
    """``base`` with ``genes`` genes, the ``draw``-th set of them, behind its last record, with ``variants`` variants each on average."""
    samples, records, table = (dict(np.load(base / name)) for name in ("samples.npz", "variants.npz", "study_table.npz"))
    codes = np.load(base / "observed_truth.npy", mmap_mode="r")
    if GENE_CLASS in table["class_labels"]:
        raise SystemExit(f"the base cohort has records of the class {GENE_CLASS}, which stands for the genes' own")
    rng = np.random.default_rng([STUDY_SEED, 2_000, draw])
    first = int(records["pos"].max()) + GENE_SPACING
    dosages, fields, gene = [], [], []
    for index in range(genes):
        copies, doubles = draw_gene(variants, everywhere, samples["group"], rng)
        if doubles.size:
            rows, values = gene_records(copies, doubles, first + index * GENE_SPACING, rng)
            dosages.append(rows)
            fields.append(values)
            gene.append(np.full(len(rows), index))
    added = {name: np.concatenate([values[name] for values in fields]) for name in fields[0]}
    part, adds, count = added.pop("part"), added.pop("adds"), len(np.concatenate(gene))
    added |= {
        "end": added["pos"] + added["ref_len"] - 1, "cm": records["cm"].max() + (added["pos"] - records["pos"].max()) / 1e6,
        "in_exon": np.ones(count, dtype=bool), "in_gene": np.ones(count, dtype=bool), "log_tss_distance": np.log1p(rng.uniform(0.0, GENE_SPACING // 4, count)),
    }
    out.mkdir(parents=True)
    np.savez(out / "variants.npz", **{name: np.concatenate([values, added[name].astype(values.dtype, casting="unsafe") if values.dtype.kind != "U" else added[name]]) for name, values in records.items()})
    joined = np.lib.format.open_memmap(out / "observed_truth.npy", mode="w+", dtype=np.uint8, shape=(len(codes) + count, codes.shape[1]))
    for start in range(0, len(codes), traits.BLOCK):
        block = codes[start:start + traits.BLOCK]
        joined[start:start + len(block)] = block
    new = np.concatenate(dosages)
    joined[len(codes):] = new * np.uint8(CODES_PER_DOSAGE)
    joined.flush()
    for name in ("samples.npz", "pcs_truth.npz"):
        shutil.copyfile(base / name, out / name)

    frequency = np.concatenate([np.load(base / "frequency.npy"), np.clip(new[:, ~samples["is_test"]].mean(axis=1) / 2.0, 0.5 / codes.shape[1], None)])
    np.save(out / "frequency.npy", frequency)
    fresh = traits.study_table(dict(np.load(out / "variants.npz")), frequency)
    whole = {name: np.concatenate([values, np.asarray(fresh[name])[len(codes):]]) for name, values in table.items() if name not in ("class_labels", "class_index")}
    whole["part"] = np.concatenate([np.full(len(codes), BASE), part])
    whole["gene"], whole["adds"] = np.concatenate([np.full(len(codes), -1), *gene]), np.concatenate([np.zeros(len(codes), dtype=bool), adds])
    whole["class_names"] = np.where(whole["part"] == GENE, GENE_CLASS, whole["class_names"])
    # The classes a fit is judged by, which are not those it sees.
    whole["class_labels"] = np.append(table["class_labels"], BREAKING)
    whole["class_index"] = np.concatenate([table["class_index"], np.full(count, table["class_labels"].size)])
    save(out / "study_table.npz", **whole)


def write_traits(base: Path, out: Path, scenarios: list[str], heritabilities: list[float], seeds: range) -> None:
    table, samples = dict(np.load(out / "study_table.npz")), dict(np.load(out / "samples.npz"))
    first = int(np.argmax(table["part"] != BASE))
    dosages = np.load(out / "observed_truth.npy", mmap_mode="r")[first:].astype(np.float32) / CODES_PER_DOSAGE
    training = ~samples["is_test"]
    mean = dosages[:, training].mean(axis=1, dtype=np.float64)
    variance = np.concatenate([np.zeros(first), dosages[:, training].var(axis=1, dtype=np.float64)])
    added = {name: table[name][first:] for name in ("part", "gene", "adds")}
    for seed in seeds:
        drawn = dict(np.load(base / "study" / f"{BASE_SCENARIO}_h{BASE_HERITABILITY}_s{seed}" / "truth.npz"))
        for heritability in heritabilities:
            effect_variance = heritability / (CAUSAL * variance[table["part"] == VARIANT].sum())
            for scenario in scenarios:
                rho, case, cases = SCENARIOS[scenario]
                effects = np.sqrt(effect_variance) * added_effects(rho, case, added, seed)
                value = effects @ (dosages - mean[:, None])
                phenotype = drawn["phenotype"] + value
                if cases is not None:
                    phenotype = (phenotype > np.quantile(phenotype, 1.0 - cases)).astype(np.float64)
                causal = np.flatnonzero(effects)
                folder = out / "study" / f"{scenario}_h{heritability}_s{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                for name, prior in priors(drawn, table, variance, rho, case, effect_variance).items():
                    save(folder / f"prior_{name}.npz", **prior)
                save(
                    folder / "truth.npz", genetic_value=drawn["genetic_value"] + value, phenotype=phenotype, causal=np.concatenate([drawn["causal"], first + causal]),
                    per_allele=np.concatenate([drawn["per_allele"], effects[causal]]), genotype_means=np.concatenate([drawn["genotype_means"], mean[causal]]),
                    **dict(np.load(folder / "prior_truth.npz")),
                )
                print(scenario, heritability, seed, causal.size, f"variance of the added part {value.var():.5f}", f"cases {phenotype.mean():.3f}" if cases else "", flush=True)


def carriers(cohort, truth: np.ndarray, score: np.ndarray) -> dict[str, dict[str, float]]:
    """How the part of a score that comes from these variants does in the held-out people who carry one, in all and by
    ancestry group: those with any (``carriers``), and those whose every such variant nobody in training carried (``unseen``).

    ``kept`` is the share of the carriers' true variance the score explains, 1 - sum (truth - score)^2 / sum truth^2; ``moved`` how
    far the score moves them (root mean square, in standard deviations of the trait); ``right`` how often in the right
    direction, over carriers whose true part is not 0, and ``right_by_size`` the same with each weighted by how far."""
    rows = np.flatnonzero(cohort.table["part"] == VARIANT)
    codes = np.load(cohort.root / "observed_truth.npy", mmap_mode="r")[rows]
    seen = codes[:, cohort.training].any(axis=1)
    carried = codes[:, cohort.test] > 0
    any_seen, any_unseen = carried[seen].any(axis=0), carried[~seen].any(axis=0)
    # Both parts are centred on the people in training: measured here from who carries nothing.
    nobody = ~(any_seen | any_unseen)
    truth, score = truth - truth[nobody].mean(), score - score[nobody].mean()
    samples = np.load(cohort.root / "samples.npz")
    group = samples["group"][cohort.test]
    sets = {"all": np.ones(group.size, dtype=bool), **{str(name): group == index for index, name in enumerate(samples["group_names"])}}
    result = {"variants": {"in training": int(seen.sum()), "not in training": int((~seen).sum())}}
    for kind, members in (("carriers", any_seen | any_unseen), ("unseen", any_unseen & ~any_seen)):
        for name, people in sets.items():
            true, given = truth[members & people], score[members & people]
            real = np.abs(true) > 1e-9
            agree, weight = np.sign(true[real]) == np.sign(given[real]), np.abs(given[real])
            result[f"{kind} {name}"] = {
                "people": int(true.size), "with an effect": int(real.sum()), "true_squares": float(np.square(true).sum()), "error_squares": float(np.square(true - given).sum()),
                "kept": float(1.0 - np.square(true - given).sum() / np.square(true).sum()) if real.any() else None,
                "moved": float(np.sqrt(np.mean(np.square(given)))) if true.size else None, "right": float(agree.mean()) if real.any() else None,
                "right_by_size": float((agree * weight).sum() / weight.sum()) if weight.sum() > 0.0 else None,
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", type=Path, required=True, help="a cohort with traits of BASE_SCENARIO")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--genes", type=int, default=100)
    parser.add_argument("--variants", type=float, default=23.0, help="the mean number of variants of a gene: 17.5 small ones and a quarter SVs")
    parser.add_argument("--everywhere", type=float, default=0.0, help="the share of the variants that every ancestry group has")
    parser.add_argument("--draw", type=int, default=0, help="which set of genes: another number, other genes with other carriers")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--heritabilities", nargs="+", type=float, default=[0.001, 0.01], help="the expected variance of the added part")
    args = parser.parse_args()
    if not (args.out / "study_table.npz").exists():
        write_cohort(args.base, args.out, args.genes, args.variants, args.everywhere, args.draw)
    write_traits(args.base, args.out, args.scenarios, args.heritabilities, range(args.first, args.first + args.seeds))


if __name__ == "__main__":
    main()
