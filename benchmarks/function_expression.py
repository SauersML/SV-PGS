"""Do the annotations of an SV predict which genes it moves? The definitions and rules are in ``results/function_expression/README.md``.

    python -m benchmarks.function_expression find --chrom chr22 --vcf <phased panel> --ped <pedigree> --mage MAGE --tables TABLES --out FOUND
    python -m benchmarks.function_expression judge FOUND

``find`` measures the effect of each SV of a chromosome on each gene within 1 Mb, and writes it with the SV's annotations.
``judge`` wants every autosome found, and writes ``summary.tsv``.
"""
from __future__ import annotations

import argparse
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from benchmarks.breaking_variants import QUANTITIES, expression, studied_genes
from benchmarks.expression import measured_people
from benchmarks.prior_study.cohort import SV_LENGTH
from sv_pgs.function_annotations import Reference, annotate, touched, variant_of
from sv_pgs.gene_changes import GeneChange, Transcript, Variant

REACH = 1_000_000
"""An SV is paired with the genes that start within so many bases of it."""
CARRIED = 5
"""The fewest copies of the rarer allele among the measured people, for SVs and for SNVs."""
NEAR_START = 100_000
"""Where the SNV is looked for that an SV's effect is also measured beside."""
PROMOTER = 200
"""ENCODE calls an element promoter-like if it lies within so many bases of a gene's start."""
WIDTH = 2.0
"""The standard deviation of the weights' normal prior, on the scale of the log variance for each standard deviation of an annotation."""
DISTANCES = (0, 1, 3_000, 10_000, 30_000, 100_000, 300_000, REACH + 1)
"""Bounds of the classes of distance within which SVs are compared; the first holds those that contain the gene's start."""
FOLDS = 5
KINDS = ("DEL", "DUP", "INS", "INV")
OF_THE_GENE = ("copy lost", "copy added", "part doubled", "other change", "coding_share", "promoter_of_gene")
OF_THE_SV = ("gene_tolerance", "conservation", "conserved_bases", "promoters", "enhancers", "duplicated_share")
RESULTS = Path(__file__).with_name("results") / "function_expression"


def svs_in(region: tuple[int, int], vcf: str, chrom: str, people: list[str]) -> list[tuple[int, Variant, float, np.ndarray]]:
    """The position, the change, the length and the dosages of each SV of a region that enough people carry."""
    from cyvcf2 import VCF

    first, last = region
    found = []
    for record in VCF(vcf, samples=people)(f"{chrom}:{first}-{last}"):
        if len(record.ALT) != 1 or not first <= record.POS <= last:
            continue
        ref, alt = record.REF, record.ALT[0]
        symbolic, longer = alt.startswith("<"), len(alt) - len(ref)
        if not symbolic and abs(longer) < SV_LENGTH:
            continue
        copies = record.genotype.array()[:, :2].sum(axis=1).astype(np.int8)
        if min(copies.sum(), 2 * copies.size - copies.sum()) < CARRIED:
            continue
        length, end = record.INFO.get("SVLEN"), record.INFO.get("END")
        length = None if length is None else abs(float(length))
        variant = variant_of(record.POS, ref, alt, record.INFO.get("SVTYPE"), length, end)
        found.append((record.POS, variant, length if symbolic and length else max(abs(longer), variant.stop - variant.first, 1), copies))
    return found


def beyond(values: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return values - (values @ basis) @ basis.T


def single_effects(columns: np.ndarray, outcome: np.ndarray, known: int) -> tuple[np.ndarray, np.ndarray]:
    """Each row's effect on the outcome, fitted by itself, and its standard error. Both are already beyond the ``known`` covariates."""
    squares = np.einsum("ij,ij->i", columns, columns)
    with np.errstate(divide="ignore", invalid="ignore"):
        effects = np.where(squares > 1e-6, columns @ outcome / squares, np.nan)
        return effects, np.sqrt((outcome @ outcome - effects**2 * squares) / (outcome.size - known - 1) / squares)


def gene_effects(task: tuple[int, np.ndarray, np.ndarray], vcf: str, chrom: str, people: list[str], basis: np.ndarray) -> np.ndarray:
    """[SVs, 4]: the effect of each SV near a gene on its expression with its error, alone and beside the SNV near the gene's start
    that predicts the expression best."""
    from cyvcf2 import VCF

    start, dosages, outcome = task
    svs, outcome = beyond(dosages.astype(np.float64), basis), beyond(outcome, basis)
    alone = single_effects(svs, outcome, basis.shape[1])
    snvs = []
    for record in VCF(vcf, samples=people)(f"{chrom}:{max(start + 1 - NEAR_START, 1)}-{start + 1 + NEAR_START}"):
        if len(record.REF) == 1 and [len(alt) for alt in record.ALT] == [1] and record.ALT[0] in "ACGT":
            copies = record.genotype.array()[:, :2].sum(axis=1)
            if min(copies.sum(), 2 * copies.size - copies.sum()) >= CARRIED:
                snvs.append(copies.astype(np.int8))
    if not snvs:
        return np.column_stack([*alone, *alone])
    others = beyond(np.array(snvs, dtype=np.float64), basis)
    effects, errors = single_effects(others, outcome, basis.shape[1])
    best = others[np.nanargmax(np.abs(effects / errors))]
    best = best / np.sqrt(best @ best)
    beside = single_effects(svs - np.outer(svs @ best, best), outcome - (outcome @ best) * best, basis.shape[1] + 1)
    return np.column_stack([*alone, *beside])


def pair_columns(gene: Transcript, variants: list[Variant], chosen: np.ndarray, changes: dict[tuple[int, str], GeneChange]) -> dict[str, np.ndarray]:
    """What each of the ``chosen`` SVs does to this gene."""
    lines = [changes.get((int(index), gene.gene)) for index in chosen]
    first, stop = (np.array([max(getattr(variants[index], name) + shift, 0) for index in chosen]) for name, shift in (("first", -1), ("stop", 1)))
    return {
        "copy lost": np.array([line is not None and line.copies == -1 for line in lines], dtype=float),
        "copy added": np.array([line is not None and line.copies == 1 for line in lines], dtype=float),
        "part doubled": np.array([line is not None and line.change.startswith("duplication") for line in lines], dtype=float),
        "other change": np.array([line is not None and line.copies is None and not line.change.startswith("duplication") for line in lines], dtype=float),
        "coding_share": np.array([0.0 if line is None else line.share for line in lines]),
        "promoter_of_gene": (touched(np.array([gene.start - PROMOTER]), np.array([gene.start + PROMOTER + 1]), first, stop) > 0).astype(float),
    }


def find(args: argparse.Namespace) -> None:
    from cyvcf2 import VCF

    panel = VCF(str(args.vcf))
    people = list(measured_people(args.mage, args.ped, panel.samples).index)
    if VCF(str(args.vcf), samples=people).samples != people:
        raise SystemExit("the panel gives the people in another order")
    covariates = pd.read_csv(args.mage / QUANTITIES / "eQTL_covariates.tab.gz", sep="\t", index_col=0)[people]
    basis = np.linalg.qr(np.vstack([np.ones(len(people)), covariates.loc["sex"] == "XY", covariates.drop(index="sex")]).T.astype(np.float64))[0]
    outcomes = expression(args.mage, "inverse_normal_TMM")[people]
    reference = Reference(args.tables, args.chrom)
    measured = {name.partition(".")[0]: name for name in studied_genes(args.mage, args.chrom)}
    genes = [gene for gene in reference.genes if gene.gene.partition(".")[0] in measured]
    edges = np.linspace(1, dict(zip(panel.seqnames, panel.seqlens))[args.chrom] + 1, 4 * args.workers + 1).astype(int)
    with ProcessPoolExecutor(args.workers) as pool:
        parts = pool.map(partial(svs_in, vcf=str(args.vcf), chrom=args.chrom, people=people), [(int(left), int(right) - 1) for left, right in pairwise(edges)])
        svs = [sv for part in parts for sv in part]
        variants, dosages = [variant for _position, variant, *_ in svs], np.array([copies for *_, copies in svs])
        annotations, lines = annotate(variants, reference)
        changes = {(line.variant, line.gene): line for line in lines}
        first, stop = (np.array([getattr(variant, name) for variant in variants]) for name in ("first", "stop"))
        tasks, tables = [], []
        for gene in genes:
            distance = np.maximum(np.maximum(first - gene.start, gene.start + 1 - stop), 0)
            chosen = np.flatnonzero(distance <= REACH)
            if chosen.size:
                tasks.append((gene.start, dosages[chosen], outcomes.loc[measured[gene.gene.partition(".")[0]]].to_numpy(np.float64)))
                tables.append(pd.DataFrame({
                    "chrom": args.chrom, "gene": gene.gene, "sv": chosen, "position": [svs[index][0] for index in chosen], "kind": [variants[index].kind for index in chosen],
                    "length": [svs[index][2] for index in chosen], "frequency": dosages[chosen].mean(axis=1) / 2, "distance": distance[chosen],
                    **pair_columns(gene, variants, chosen, changes), "gene_tolerance": reference.tolerance.get(gene.gene.partition(".")[0], np.nan),
                    **{name: annotations[name][chosen] for name in OF_THE_SV if name != "gene_tolerance"},
                }))
        effects = pool.map(partial(gene_effects, vcf=str(args.vcf), chrom=args.chrom, people=people, basis=basis), tasks, chunksize=1)
        for table, found in zip(tables, effects):
            table[["effect", "error", "effect_beside", "error_beside"]] = found
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.concat(tables)
    table.to_csv(args.out / f"{args.chrom}.tsv.gz", sep="\t", index=False, float_format="%.5g")
    print(f"{args.chrom}: {len(people)} people, {len(genes)} genes, {len(svs)} SVs, {len(table)} pairs, {int(table['copy lost'].sum())} with a copy lost, "
          f"{int((table['coding_share'] > 0).sum())} with a changed coding sequence, {int(table['promoter_of_gene'].sum())} with the gene's promoter", flush=True)


def columns_of(table: pd.DataFrame, names: Iterable[str]) -> np.ndarray:
    """These annotations as columns with mean 0 and standard deviation 1; one that is missing somewhere has a column that says so."""
    columns = []
    for name in names:
        values = table[name].to_numpy(np.float64)
        missing = np.isnan(values)
        columns += [np.where(missing, np.nanmean(values), values)] + ([missing.astype(float)] if missing.any() else [])
    columns = np.array(columns).reshape(-1, len(table)).T
    spread = columns.std(axis=0)
    return (columns - columns.mean(axis=0))[:, spread > 0] / spread[spread > 0]


def baseline(table: pd.DataFrame) -> pd.DataFrame:
    """The SV's kind, its length, frequency and distance from the gene's start, the last three with their squares."""
    known = {kind: (table["kind"] == kind).astype(float) for kind in KINDS}
    rare = np.minimum(table["frequency"], 1 - table["frequency"])
    for name, values in (("length", np.log(table["length"])), ("frequency", np.log(rare)), ("distance", np.log1p(table["distance"]))):
        known |= {name: values, f"{name} squared": (values - values.mean()) ** 2}
    return pd.DataFrame(known | {"contains the start": (table["distance"] == 0).astype(float)})


def log_likelihood(level: np.ndarray, effect: np.ndarray, error: np.ndarray) -> np.ndarray:
    """Of each effect, normal around 0 with the variance exp(level) and that of its error."""
    total = np.exp(level) + error**2
    return -0.5 * (np.log(2 * np.pi * total) + effect**2 / total)


def fitted(columns: np.ndarray, effect: np.ndarray, error: np.ndarray) -> np.ndarray:
    """The level and the weights of the columns."""
    design = np.column_stack([np.ones(len(columns)), columns])
    precision = np.append(0.0, np.full(columns.shape[1], WIDTH**-2))

    def loss(at: np.ndarray) -> tuple[float, np.ndarray]:
        level = design @ at
        variance = np.exp(level)
        total = variance + error**2
        slope = 0.5 * variance * (1 / total - effect**2 / total**2)
        return float(-log_likelihood(level, effect, error).sum() + precision @ at**2 / 2), design.T @ slope + precision * at

    start = np.append(np.log(max(np.mean(effect**2 - error**2), 1e-4)), np.zeros(columns.shape[1]))
    found = minimize(loss, start, jac=True, method="L-BFGS-B", bounds=[(-20, 5)] + [(None, None)] * columns.shape[1], options={"maxiter": 5_000, "maxfun": 10_000})
    if not found.success:
        raise SystemExit(f"the weights of the annotations weren't found: {found.message}")
    return found.x


def left_out(columns: np.ndarray, table: pd.DataFrame, effect: np.ndarray, error: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Each pair's log likelihood under the weights that the chromosomes of the other folds give."""
    result = np.empty(len(table))
    for fold in range(FOLDS):
        held = folds == fold
        weights = fitted(columns[~held], effect[~held], error[~held])
        result[held] = log_likelihood(weights[0] + columns[held] @ weights[1:], effect[held], error[held])
    return result


def jackknife(values: np.ndarray, chromosomes: np.ndarray) -> tuple[float, float]:
    """The sum of the values and its standard error, from leaving out one chromosome at a time."""
    parts = np.array([values[chromosomes == chrom].sum() for chrom in np.unique(chromosomes)])
    return float(parts.sum()), float(np.sqrt(parts.size / (parts.size - 1) * np.sum((parts - parts.mean()) ** 2)))


def shuffled(table: pd.DataFrame, names: list[str], seed: int) -> pd.DataFrame:
    """The table with these annotations exchanged, all at once, among the pairs whose SVs have the same kind and tenth of the lengths."""
    rng, result = np.random.default_rng(seed), table.copy()
    tenth = table["length"].rank(pct=True).mul(10).clip(upper=9.999).astype(int)
    for members in table.groupby(["kind", tenth]).indices.values():
        result.iloc[members, [result.columns.get_loc(name) for name in names]] = table[names].to_numpy()[rng.permutation(members)]
    return result


def mean_square(table: pd.DataFrame, effect: np.ndarray, error: np.ndarray, chosen: np.ndarray, others: np.ndarray) -> float:
    """The mean square effect, less what the errors add, of the ``chosen`` pairs over that of the ``others`` at the same distances."""
    place, square = np.digitize(table["distance"], DISTANCES), effect**2 - error**2
    usable = [group for group in np.unique(place[chosen]) if np.any(others & (place == group))]
    chosen = chosen & np.isin(place, usable)
    expected = sum(np.sum(chosen & (place == group)) * square[others & (place == group)].mean() for group in usable)
    return float(square[chosen].sum() / expected)


def judge(args: argparse.Namespace) -> None:
    table = pd.concat([pd.read_csv(args.found / f"chr{number}.tsv.gz", sep="\t") for number in range(1, 23)], ignore_index=True)
    table = table[np.isfinite(table[["effect", "error", "effect_beside", "error_beside"]]).all(axis=1)].reset_index(drop=True)
    names, chromosomes = [*OF_THE_GENE, *OF_THE_SV], table["chrom"].to_numpy(str)
    # Whole chromosomes, the next one always to the fold with the fewest pairs.
    folds, sizes = np.empty(len(table), dtype=int), np.zeros(FOLDS)
    for chrom, count in table["chrom"].value_counts().items():
        folds[chromosomes == chrom] = sizes.argmin()
        sizes[sizes.argmin()] += count
    lines = []

    def say(quantity: str, value: float, error: float = np.nan) -> None:
        lines.append({"quantity": quantity, "value": value, "low": value - 1.96 * error, "high": value + 1.96 * error, "standard_error": error})

    coding, promoter = table[list(OF_THE_GENE[:4])].any(axis=1).to_numpy(), table["promoter_of_gene"].to_numpy() > 0
    enhancer, promoters = table["enhancers"].to_numpy() > 0, table["promoters"].to_numpy() > 0
    say("pairs of an SV and a gene", len(table))
    say("genes", table["gene"].nunique())
    say("SVs", table.groupby("chrom")["sv"].nunique().sum())
    say("pairs in which the SV changes the gene's coding sequence", int(coding.sum()))
    known = columns_of(baseline(table), baseline(table).columns)
    for beside in ("", "_beside"):
        effect, error, words = table[f"effect{beside}"].to_numpy(), table[f"error{beside}"].to_numpy(), ", beside the best SNV" if beside else ""
        plain = ~coding & ~promoter
        for name, chosen, others in (
            ("SVs that change the gene's coding sequence", coding, plain), ("SVs that touch the gene's promoter and spare its coding sequence", promoter & ~coding, plain),
            ("SVs that touch an enhancer", plain & enhancer, plain & ~enhancer & ~promoters),
        ):
            say(f"pairs of {name}", int(chosen.sum()))
            without = np.array([mean_square(table, effect, error, chosen & away, others & away) for away in (chromosomes != chrom for chrom in np.unique(chromosomes))])
            say(f"mean square effect of {name}, over that of others at the same distance{words}", mean_square(table, effect, error, chosen, others),
                float(np.sqrt((without.size - 1) * np.var(without))))
        base = left_out(known, table, effect, error, folds)

        def gain(chosen: pd.DataFrame, used: list[str]) -> np.ndarray:
            return left_out(np.column_stack([known, columns_of(chosen, used)]), table, effect, error, folds) - base

        whole = gain(table, names)
        say(f"gain in log likelihood on genes left out, annotations over baseline, all pairs together{words}", *jackknife(whole, chromosomes))
        say(f"gain in log likelihood on genes left out, shuffled annotations over baseline, all pairs together{words}",
            *jackknife(np.mean([gain(shuffled(table, names, seed), names) for seed in range(args.shuffles)], axis=0), chromosomes))
        for name, dropped in (("the change of the gene and its coding share", OF_THE_GENE[:5]), ("the gene's promoter", ("promoter_of_gene",)), *((name, (name,)) for name in OF_THE_SV)):
            lost = whole - gain(table, [one for one in names if one not in dropped])
            say(f"gain that is lost without {name}{words}", *jackknife(lost, chromosomes))
            if dropped == OF_THE_GENE[:5]:
                say(f"part of the gain that is lost without {name}{words}", float(lost.sum() / whole.sum()))
    predicted = pd.read_csv(RESULTS / "predicted.tsv", sep="\t").rename(columns={"expected": "predicted", "low": "predicted_low", "high": "predicted_high"})
    summary = pd.DataFrame(lines).merge(predicted, on="quantity", how="left")
    if missing := set(predicted["quantity"]) - set(summary["quantity"]):
        raise SystemExit(f"predicted and not measured: {sorted(missing)}")
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "summary.tsv", sep="\t", index=False, float_format="%.4g")
    print(summary.to_string(float_format="%.4g"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    first, second = steps.add_parser("find"), steps.add_parser("judge")
    first.add_argument("--chrom", required=True)
    for name in ("vcf", "ped", "mage", "tables", "out"):
        first.add_argument(f"--{name}", type=Path, required=True)
    first.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1)
    second.add_argument("found", type=Path)
    second.add_argument("--out", type=Path, default=RESULTS)
    second.add_argument("--shuffles", type=int, default=5)
    args = parser.parse_args()
    find(args) if args.step == "find" else judge(args)


if __name__ == "__main__":
    main()
