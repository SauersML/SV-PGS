"""How much does a score gain when its prior knows what each variant does to the genome? The traits, the arms and what was expected
are in ``results/function_annotations/README.md``.

    python -m benchmarks.function_prior describe --cohort <cohort/chr22> --vcf <phased panel> --ped <pedigree> --refseq <UCSC ncbiRefSeqCurated> \
        --conserved <UCSC phastConsElements100way> --registry <ENCODE registry 4> --tables <folder for sv-pgs annotate> --out FUNCTION
    python -m benchmarks.function_prior limit --cohort <cohort/chr22> --function FUNCTION --people 10000 --heritability 0.05 --out <limit.tsv>
    python -m benchmarks.function_prior draw --cohort <cohort/chr22> --function FUNCTION --heritability 0.05 --out TRAITS
    python -m benchmarks.function_prior fit --cohort <cohort/chr22> --function FUNCTION --columns few --people 10000 --traits TRAITS/<trait> ... --out FITS

``describe`` finds the alleles of the cohort's records again and writes their annotations and the law that the effects follow.
``limit`` is the best score anybody can make: the exact posterior mean by Gibbs sampling, under each of ``PRIORS``. ``draw`` writes the
same traits for the engine, quantitative and yes/no, and ``fit`` fits them with one set of annotations.
"""
from __future__ import annotations

import argparse
import contextlib
import json
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from numba import njit, prange
import pandas as pd
from scipy import optimize
from scipy.special import logsumexp

from benchmarks import gibbs
from benchmarks.prior_study.arms import Cohort, accuracy, assess, fit_arm, provenance, replaced
from benchmarks.prior_study.ceiling import ALL_GIVEN, linked, posterior_mean
from benchmarks.prior_study.cohort import MINIMUM_DONOR_COUNT, draw_donors, read_founders, record_fields, table_rows
from benchmarks.prior_study.tagging import SV, all_counts, blocks, products
from benchmarks.prior_study.traits import ALPHA, COVARIATE_EFFECTS, STUDY_SEED, ZERO_NODE, save
from sv_pgs import full_data_fit
from sv_pgs.annotation_design import annotation_design
from sv_pgs.config import VariantClass
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.function_annotations import LEGENDS, Reference, annotate, changed_spans, touched, variant_of
from sv_pgs.gene_changes import Variant

ENRICHMENT = {"conserved exons": 19.8, "other exons": 7.2, "conserved": 6.15, "promoters": 5.1, "enhancers": 2.5}
"""The heritability of common SNVs in each kind of sequence over their number; the sources are in the README."""
CAUSAL = 0.01
"""The mean probability that a small variant has an effect."""
LAWS = {"share": 1.0, "share, SVs tenfold": 10.0, "size": 1.0}
"""Whether function raises the share of variants with an effect or the size of their effects, and the variance that an SV has for
each element, over that of a small variant."""
PRIORS = ("true", "annotations", "classes", "one", "size, true", "size, annotations", "size in classes, true", "size in classes, annotations")
DENSITIES = ("density, none", "density, true", "density, annotations")
"""Priors in the package's own form: each of the two classes has a density of the log variance, which annotations shift."""
LATTICE = np.arange(-12.0, 6.5, 0.5)
POINTS = 48
"""The nodes of such a density, in log variance from that of a small variant with an effect. At the lowest one an effect moves no score."""
CASES = {"quantitative": None, "cases_2": 0.02, "cases_10": 0.1, "cases_50": 0.5}
"""The share of cases of each kind of trait: 200, 1,000 and 5,000 of 10,000 people."""
FEW = ("gene_change", "conservation", "promoters")
"""The annotations that we expected most from, chosen before any fit."""
COLUMNS = {"none": ((), ()), "true": (("expected",), ()), "few": (FEW, ()), "few, useless": ((), FEW), "few and useless": (FEW, FEW), "all": (None, ()), "all, useless": ((), None), "none, SV class": ((), ()), "few, SV class": (FEW, ())}
"""What the engine is given beside length and frequency: annotations, and annotations of another variant. None stands for all of them.
With "SV class" all SVs are in one class of their own; otherwise the package's classes stand, in which a long deletion is with the short ones."""
SV_CLASS = VariantClass.OTHER_COMPLEX_SV.value


def cohort_variants(root: Path, vcf: Path, ped: Path, chrom: str) -> tuple[list[Variant], int]:
    """What each of the cohort's records changes, read again from the panel, and how many records had to be told from another one
    of the same place and lengths by their frequency."""
    from cyvcf2 import VCF

    records, frequency = np.load(root / "variants.npz"), np.load(root / "frequency.npy")
    names = ("pos", "end", "ref_len", "alt_len", "len_change", "svtype")
    keys = list(zip(*(records[name].tolist() for name in names)))
    wanted, found = set(keys), defaultdict(list)
    panel = VCF(str(vcf), samples=sorted(draw_donors(read_founders(ped))), threads=2)
    for record in panel(f"{chrom}:{records['pos'].min()}-{records['pos'].max()}"):
        if len(record.ALT) != 1:
            continue
        position, end, ref_length, alt_length, change, _cm, _symbolic, kind = record_fields(record)
        key = (position, end, ref_length, alt_length, change, kind)
        if key in wanted:
            alleles = record.genotype.array()[:, :2]
            if min(alleles.sum(), alleles.size - alleles.sum()) >= MINIMUM_DONOR_COUNT:
                length = record.INFO.get("SVLEN")
                found[key].append((alleles.mean(), variant_of(position, record.REF, record.ALT[0], kind or None, None if length is None else abs(float(length)), record.INFO.get("END"))))
    if missing := wanted - set(found):
        raise SystemExit(f"{len(missing)} of the cohort's records aren't in the panel, for example {next(iter(missing))}")
    chosen = [min(found[key], key=lambda one: abs(one[0] - expected))[1] for key, expected in zip(keys, frequency)]
    return chosen, sum(len(found[key]) > 1 for key in keys)


def merged(intervals: np.ndarray) -> np.ndarray:
    """The union of the intervals [n, 2], as intervals apart from one another."""
    intervals = intervals[np.argsort(intervals[:, 0], kind="stable")]
    reach = np.maximum.accumulate(intervals[:, 1])
    begins = np.concatenate([[True], intervals[1:, 0] > reach[:-1]])
    return np.column_stack([intervals[begins, 0], reach[np.append(begins[1:], True)]])


def elements(refseq: Path, conserved: Path, registry: Path, chrom: str) -> dict[str, np.ndarray]:
    """The stretches of each kind of ``ENRICHMENT``, from other tables than those the annotations read."""
    coding = []
    for gene in table_rows(refseq, chrom, 2):
        first, stop = int(gene[6]), int(gene[7])
        parts = np.array([[int(value) for value in gene[column].rstrip(",").split(",")] for column in (9, 10)]).T.clip(first, stop)
        coding += [part for part in parts if part[1] > part[0]]
    exons = merged(np.array(coding))
    kept = np.array([[int(row[2]), int(row[3])] for row in table_rows(conserved, chrom, 1)])
    with open(registry) as handle:
        rows = [line.rstrip("\n").split("\t") for line in handle if line.startswith(f"{chrom}\t")]
    kinds, bounds = np.array([row[5].partition(",")[0] for row in rows]), np.array([[int(row[1]), int(row[2])] for row in rows])
    inside = touched(*kept.T, *exons.T) > 0
    return {
        "conserved exons": exons[inside], "other exons": exons[~inside], "conserved": kept[touched(*exons.T, *kept.T) == 0],
        "promoters": bounds[kinds == "PLS"], "enhancers": bounds[np.isin(kinds, ("pELS", "dELS"))],
    }


def law(counts: dict[str, np.ndarray], structural: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    """The probability that a variant has an effect and the variance of the effect it then has, over that of a small variant in
    ordinary sequence before the frequency's part. ``counts``: how many elements of each kind it changes."""
    enrichment = np.array(list(ENRICHMENT.values()))
    number = np.column_stack([counts[kind] for kind in ENRICHMENT]).astype(np.float64)
    strongest = np.max(np.where(number > 0, enrichment, 0.0), axis=1)
    small, plain = ~structural, strongest == 0.0
    ordinary = (small.sum() - strongest[small].sum()) / np.sum(small & plain)
    if ordinary <= 0.0:
        raise SystemExit("the enrichments leave nothing for ordinary sequence")
    # A small variant counts once, with its strongest element; an SV with every element; either with one of ordinary sequence if it has none.
    number[small] = (enrichment == strongest[small, None]) & ~plain[small, None]
    number, enrichment = np.column_stack([number, plain]), np.append(enrichment, ordinary)
    if name == "size":
        share = -np.expm1(number.sum(axis=1) * np.log1p(-CAUSAL))
    else:
        share = -np.expm1(number @ np.log1p(-CAUSAL * enrichment))
    return share, CAUSAL * (number @ enrichment) / share * np.where(structural, LAWS[name], 1.0)


def fitted_mean(design: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The mean of the positive ``values`` as the exponential of a linear function of the design, by quasi-likelihood."""
    weights, ridge = np.linalg.lstsq(design, np.log(values), rcond=None)[0], 1e-6 * len(values) * np.eye(design.shape[1])

    def loss(at: np.ndarray) -> float:
        line = design @ at
        return float(np.sum(np.exp(line) - values * line) + at @ ridge @ at / 2)

    for _step in range(200):
        mean = np.exp(design @ weights)
        slope = design.T @ (mean - values) + ridge @ weights
        move = np.linalg.solve(design.T @ (mean[:, None] * design) + ridge, slope)
        size, before = 1.0, loss(weights)
        while not loss(weights - size * move) <= before and size > 1e-8:
            size /= 2
        weights = weights - size * move
        if slope @ move < 1e-10 * values.sum():
            return np.exp(design @ weights)
    raise SystemExit("the annotations' best prior didn't settle")


def priors(share: np.ndarray, size: np.ndarray, structural: np.ndarray, annotations: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each prior's probability of an effect and its variance: the truth, its best approximation by a function of the annotations,
    and what the SVs and the small variants have on average; then ``one`` for all records. ``size`` takes only the variances
    from the truth or from the annotations. The probability is then that of ``one``, or, ``in classes``, the averages of the SVs
    and of the small variants."""
    classes = structural.astype(np.int64)
    of_class = np.eye(2)[classes]
    design = np.column_stack([of_class, annotation_design(annotations, LEGENDS, class_index=classes).design])
    expected, whole = share * size, np.full(share.size, share.mean())
    result = {"true": (share, size), "one": (whole, np.full(share.size, expected.mean()) / whole), "size, true": (whole, expected / whole)}
    for name, columns in (("annotations", design), ("classes", of_class)):
        known, best = np.minimum(fitted_mean(columns, share), 0.99), fitted_mean(columns, expected)
        result |= {name: (known, best / known), f"size, {name}": (whole, best / whole)}
    averages = result["classes"][0]
    for name in ("true", "annotations"):
        result[f"size in classes, {name}"] = averages, result[name][0] * result[name][1] / averages
    return result


@njit(parallel=True, cache=True)
def _likelihood(log_density: np.ndarray, shift: np.ndarray, square: np.ndarray, weight: np.ndarray, error: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every record: the expected log likelihood of its estimate, the expected weight of every node, and the slope in its own log variance.
    ``log_density``: a record's line for its class. ``square``, ``weight``: the estimate's squares and their chance under the truth."""
    records, count = square.shape[0], nodes.size
    value, by_node, slope = np.zeros(records), np.zeros((records, count)), np.zeros(records)
    for record in prange(records):
        own = np.exp(np.minimum(nodes + shift[record], 700.0))
        whole, term = own + error[record], np.empty(count)
        level = log_density[record] - 0.5 * np.log(whole)
        for point in range(square.shape[1]):
            for node in range(count):
                term[node] = level[node] - 0.5 * square[record, point] / whole[node]
            largest = term.max()
            term = np.exp(term - largest)
            total = term.sum()
            value[record] += weight[record, point] * (largest + np.log(total))
            for node in range(count):
                part = weight[record, point] * term[node] / total
                by_node[record, node] += part
                slope[record] += 0.5 * part * own[node] / whole[node] * (square[record, point] / whole[node] - 1.0)
    return value, by_node, slope


def shifted_density(design: np.ndarray, classes: np.ndarray, share: np.ndarray, variance: np.ndarray, usual: np.ndarray, error: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The prior in the package's form that is nearest to the truth: each class's log density on ``LATTICE`` and each record's variance
    at every node. Nearest is where one estimate of each record's effect, with the variance ``error``, is expected to be likeliest.
    ``usual``: each record's variance where the lattice is zero and the design shifts nothing."""
    groups, columns, records = classes.max() + 1, design.shape[1], share.size
    # The estimate is noise's hyperbolic sine of an even grid: close together where only noise is, and far enough out for the largest effects.
    ratio = 1.0 + variance / error
    step = np.arcsinh(8.0 * np.sqrt(ratio)) / (POINTS - 1)
    grid = step[:, None] * np.arange(POINTS)
    square = np.square(np.sinh(grid))
    chance = (1.0 - share)[:, None] * np.exp(-0.5 * square) + (share / np.sqrt(ratio))[:, None] * np.exp(-0.5 * square / ratio[:, None])
    weight = 2.0 * step[:, None] * np.cosh(grid) * chance / np.sqrt(2.0 * np.pi)
    weight[:, 0] *= 0.5
    square *= error[:, None]
    flat = 1e-6 * records

    def loss(at: np.ndarray) -> tuple[float, np.ndarray]:
        density, shift = at[: groups * LATTICE.size].reshape(groups, -1), at[groups * LATTICE.size :]
        log_density = density - logsumexp(density, axis=1, keepdims=True)
        value, by_node, slope = _likelihood(log_density[classes], np.log(usual) + design @ shift, square, weight, error, LATTICE)
        held = np.array([by_node[classes == group].sum(axis=0) for group in range(groups)])
        gradient = np.concatenate([(held - held.sum(axis=1, keepdims=True) * np.exp(log_density)).ravel(), design.T @ slope])
        return float(-value.sum() + 0.5 * flat * at @ at / at.size), -gradient + flat * at / at.size

    level = np.log(np.maximum(np.array([np.average(share, weights=classes == group) for group in range(groups)]), 1e-12))
    best = None
    for part in (0.0, 1.0) if columns else (0.0,):  # from no shift, and from the whole difference in expected variance
        start = np.zeros(groups * LATTICE.size + columns)
        start[: groups * LATTICE.size] = (level[:, None] - 0.5 * np.square(LATTICE)).ravel()
        start[: groups * LATTICE.size : LATTICE.size] = 0.0
        if columns:
            expected = np.log(share * variance / usual)
            start[groups * LATTICE.size :] = part * np.linalg.lstsq(design, expected - np.array([expected[classes == group].mean() for group in range(groups)])[classes], rcond=None)[0]
        found = optimize.minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 5_000, "maxfun": 6_000, "ftol": 1e-13, "gtol": 1e-6 * records, "maxcor": 30})
        print(f"nearest density from {part:g} of the shift: {-found.fun / records:.7f} a record after {found.nfev} evaluations, largest slope {np.abs(found.jac).max():.2g}, {found.message}", flush=True)
        if best is None or found.fun < best.fun:
            best = found
    density = best.x[: groups * LATTICE.size].reshape(groups, -1)
    return density - logsumexp(density, axis=1, keepdims=True), usual[:, None] * np.exp(LATTICE + (design @ best.x[groups * LATTICE.size :])[:, None])


def describe(args: argparse.Namespace) -> None:
    variants, doubtful = cohort_variants(args.cohort, args.vcf, args.ped, args.chrom)
    found, genes = annotate(variants, Reference(args.tables, args.chrom))
    number, first, stop = changed_spans(variants)
    kinds = elements(args.refseq, args.conserved, args.registry, args.chrom)
    counts = {kind: np.bincount(number, weights=touched(*bounds.T, first, stop), minlength=len(variants)) for kind, bounds in kinds.items()}
    np.savez(args.out, **{f"annotation {name}": values for name, values in found.items()}, **{f"element {kind}": values for kind, values in counts.items()})
    structural = np.load(args.cohort / "variants.npz")["cls"] == SV
    print(f"{len(variants)} records, {structural.sum()} SVs, {doubtful} told apart by frequency, {len(genes)} lines of the gene table")
    table = pd.DataFrame(found).assign(SV=structural)
    print(table.assign(gene_change=[LEGENDS["gene_change"][level] for level in table["gene_change"]]).groupby(["SV", "gene_change"]).size().to_string())
    print(table.drop(columns="gene_change").groupby("SV").describe(percentiles=[0.5]).stack(level=0, future_stack=True).to_string(float_format="%.3g"))
    for name in LAWS:
        share, size = law(counts, structural, name)
        known = priors(share, size, structural, found)
        for group, members in (("small variants", ~structural), ("SVs", structural)):
            logs = [np.log(known[prior][0] * known[prior][1])[members] for prior in ("true", "annotations")]
            print(f"{name}: {group} have an effect with probability {share[members].mean():.4f}, {np.sum((share * size)[members]) / np.sum(share * size):.3f} of all variance per allele; "
                  f"correlation of the annotations' best log variance with the true one {np.corrcoef(logs)[0, 1]:.3f}")


def read_function(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The records' annotations, and how many elements of each kind they change."""
    function = np.load(path)
    return tuple({name.partition(" ")[2]: function[name] for name in function if name.startswith(kind)} for kind in ("annotation ", "element "))


def drawn(probability: np.ndarray, variance: np.ndarray, seed: int) -> np.ndarray:
    """A trait's effects. A seed's draws are the same in every law, so that laws differ in nothing but the effects' places and sizes."""
    rng = np.random.default_rng([STUDY_SEED, 8_000, seed])
    return np.where(rng.random(probability.size) < probability, rng.standard_normal(probability.size) * np.sqrt(variance), 0.0)


def noise(seed: int, people: int, heritability: float) -> np.ndarray:
    return np.sqrt(1.0 - heritability) * np.random.default_rng([STUDY_SEED, 8_001, seed]).standard_normal(people)


def spread_of(alleles: np.ndarray, people: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each record's mean and variance of the allele count. ``limit`` and ``draw`` both take everybody who isn't held out, whoever
    trains, so that their traits are the same and don't change with the people who train."""
    return tuple(np.concatenate([getattr(alleles[block][:, people], name)(axis=1) for block in blocks(len(alleles))]) for name in ("mean", "var"))


def limit(args: argparse.Namespace) -> None:
    (annotations, counts), samples = read_function(args.function), np.load(args.cohort / "samples.npz")
    cohort, names = Cohort.open(args.cohort, "truth", args.people, "EUR" if args.european else "all"), samples["group_names"]
    structural, alleles = cohort.variants["cls"] == SV, all_counts(cohort)
    frequency, (_mean, spread) = cohort.table["frequency"], spread_of(alleles, ~samples["is_test"])
    by_frequency = (2.0 * frequency * (1.0 - frequency)) ** ALPHA
    traits, known, truths = [], {}, {}
    for name in args.laws:
        share, size = law(counts, structural, name)
        known[name] = {}
        for prior, (probability, variance) in priors(share, size, structural, annotations).items():
            variance = variance * by_frequency
            known[name][prior] = probability, variance * args.heritability / np.sum(probability * variance * spread)
        probability, variance = known[name]["true"]
        truths[name] = share * size
        traits += [(name, seed, drawn(probability, variance, seed)) for seed in range(args.seeds)]
    effects = np.array([one for *_which, one in traits])
    genetic = sum(effects[:, block].astype(np.float32) @ alleles[block].astype(np.float32) for block in blocks(len(alleles)))
    rest = np.array([noise(seed, samples["is_test"].size, args.heritability) for _name, seed, _effects in traits])
    # Europeans alone have no ancestry to adjust for: the intercept, sex, age and batch.
    gram, score = products(alleles[:, cohort.training], (genetic + rest)[:, cohort.training], cohort.covariates[cohort.training][:, : 4 if args.european else None])
    (bounds, partners), whole = linked(gram), np.ascontiguousarray(gram, dtype=np.float64)
    gram, classes, error = gram.astype(np.float32), structural.astype(np.int64), (1.0 - args.heritability) / np.diag(gram)

    def nearest(task: tuple[str, str]) -> tuple[np.ndarray, np.ndarray]:
        name, prior = task
        given, legends = {"density, none": ({}, {}), "density, true": ({"expected": np.log(truths[name])}, {}), "density, annotations": (annotations, LEGENDS)}[prior]
        design = annotation_design(given, legends, class_index=classes).design if given else np.zeros((classes.size, 0))
        probability, variance = known[name]["true"]
        usual = by_frequency * np.median((variance / by_frequency)[~structural])
        return shifted_density(design, classes, probability, variance, usual, error)

    wanted = [(name, prior) for name in args.laws for prior in args.priors if prior in DENSITIES]
    with ThreadPoolExecutor(args.workers) as pool:
        for (name, prior), (log_density, variances) in zip(wanted, pool.map(nearest, wanted)):
            known[name][prior] = log_density, variances
            for label, members in (("SVs", structural), ("small variants", ~structural)):
                large = np.exp(log_density[classes[members]]) @ (LATTICE[:, None] >= -2.0)
                print(f"{name} | {prior} | {label}: {large.mean():.4f} of the density within two of an effect's log variance or above, shifts {np.ptp(np.log(variances[members, 0] / by_frequency[members])):.2f} wide", flush=True)
    held, group = alleles[:, cohort.test].astype(np.float32), samples["group"][cohort.test]
    covariates = cohort.covariates[cohort.test]
    print("products done", flush=True)

    def one(task: tuple[int, str]) -> list[dict]:
        index, prior = task
        name, seed, true = traits[index]
        if prior in DENSITIES:
            log_density, variances = known[name][prior]
            mean = gibbs.sample(whole, score[:, index], 1.0 - args.heritability, log_density, classes, variances, args.sweeps, index, chains=1).mean[0]
        else:
            probability, variance = known[name][prior]
            mean, *_ = posterior_mean(gram, score[:, index].copy(), 1.0 - args.heritability, probability, variance, bounds, partners, args.sweeps // 5, args.sweeps, index, ALL_GIVEN)
        rows = []
        for part, members in (("all", slice(None)), ("SVs", structural), ("small variants", ~structural)):
            value, said = ((one[members].astype(np.float32) @ held[members]).astype(np.float64) for one in (true, mean))
            for people, chosen in (("everyone", slice(None)), *((str(names[g]), group == g) for g in range(len(names)))):
                r2, slope = accuracy(value[chosen], said[chosen], covariates[chosen])
                rows.append({"law": name, "seed": seed, "prior": prior, "part": part, "tested_on": people, "r2": r2, "slope": slope})
        return rows

    with ThreadPoolExecutor(args.workers) as pool:
        rows = [row for rows in pool.map(one, [(index, prior) for index in range(len(traits)) for prior in args.priors]) for row in rows]
    table = pd.DataFrame(rows)
    table.insert(1, "people", args.people)
    table.insert(2, "trained_on", "Europeans" if args.european else "everyone")
    table.insert(3, "heritability", args.heritability)
    table.to_csv(args.out, sep="\t", index=False, float_format="%.6g")
    print(table.pivot_table(index=["law", "part", "tested_on"], columns="prior", values="r2").to_string(float_format="%.4f"))


def draw(args: argparse.Namespace) -> None:
    """``limit``'s traits as the engine's study reads them, a folder for each."""
    (_annotations, counts), samples = read_function(args.function), np.load(args.cohort / "samples.npz")
    table, alleles = dict(np.load(args.cohort / "study_table.npz")), np.load(args.cohort / "observed_truth.npy") // CODES_PER_DOSAGE
    people, structural = ~samples["is_test"], np.load(args.cohort / "variants.npz")["cls"] == SV
    mean, spread = spread_of(alleles, people)
    age = (samples["age"] - samples["age"].mean()) / samples["age"].std()
    fixed = COVARIATE_EFFECTS["sex"] * samples["sex"] + COVARIATE_EFFECTS["age"] * age
    nodes = np.linspace(ZERO_NODE, 0.0, 5)
    for name in args.laws:
        probability, size = law(counts, structural, name)
        scale = size * (2.0 * table["frequency"] * (1.0 - table["frequency"])) ** ALPHA
        level = args.heritability / np.sum(probability * scale * spread)
        # A class for each probability of an effect: no effect stands on the first node, an effect on the last.
        shares, classes = np.unique(probability, return_inverse=True)
        weights = np.zeros((shares.size, nodes.size))
        weights[:, 0], weights[:, -1] = 1.0 - shares, shares
        for seed in range(args.seeds):
            effects = drawn(probability, scale * level, seed)
            causal = np.flatnonzero(effects)
            genetic = effects[causal] @ (alleles[causal] - mean[causal, None])
            trait = fixed + genetic + noise(seed, people.size, args.heritability)
            for kind, cases in CASES.items():
                folder = args.out / f"{name.replace(', ', '_').replace(' ', '_')}_{kind}_h{args.heritability}_s{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                save(
                    folder / "truth.npz", genetic_value=genetic, phenotype=trait if cases is None else (trait > np.quantile(trait, 1.0 - cases)).astype(np.float64),
                    causal=causal, per_allele=effects[causal], genotype_means=mean[causal], nodes=nodes + np.log(level), weights=weights, log_scale=np.log(scale), class_index=classes,
                )
        print(f"{name}: {args.seeds} traits, SVs have {np.sum((probability * scale * spread)[structural]) / np.sum(probability * scale * spread):.3f} of the expected genetic variance", flush=True)


def columns_for(name: str, annotations: dict[str, np.ndarray], expected: np.ndarray, structural: np.ndarray, length: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, tuple[str, ...]]]:
    """The annotations of one of ``COLUMNS`` and the levels of the factors among them. The useless ones are the annotations of
    another variant, drawn among the SVs for an SV and among the small variants for a small one."""
    result, rng, other = {"sv_length": length.astype(np.float64)}, np.random.default_rng([STUDY_SEED, 8_002]), np.arange(structural.size)
    for members in (np.flatnonzero(structural), np.flatnonzero(~structural)):
        other[members] = rng.permutation(members)
    known = annotations | {"expected": np.log(expected)}
    right, useless = (tuple(annotations) if chosen is None else chosen for chosen in COLUMNS[name])
    result |= {column: known[column] for column in right} | {f"useless_{column}": known[column][other] for column in useless}
    return result, {column: LEGENDS[column.removeprefix("useless_")] for column in result if column.removeprefix("useless_") in LEGENDS}


def classes_for(name: str, class_names: np.ndarray, structural: np.ndarray) -> np.ndarray:
    """The variants' classes in one of ``COLUMNS``."""
    if not name.endswith("SV class"):
        return class_names
    if np.any(class_names[~structural] == SV_CLASS):
        raise SystemExit("small variants are in the class that is meant for the SVs alone")
    return np.where(structural, SV_CLASS, class_names)


@contextlib.contextmanager
def criterion_kept() -> Iterator[list[dict]]:
    """What the prior's search maximizes, the evidence with its penalties, where each search of one trait ended, in order. None where a search ended without it. Two fits' values can be compared."""
    ends, learn = [], full_data_fit._timed_hyperparameters

    def kept(prior, *arguments, **options):
        fits = learn(prior, *arguments, **options)
        for end in fits:
            value, error = (float(x) if np.isfinite(x) else None for x in (end.evidence, end.evidence_error))
            ends.append({"annotations": len(prior.annotation_groups), "value": value, "error": error, "certified": bool(end.certified)})
        return fits

    with replaced(full_data_fit, _timed_hyperparameters=kept):
        yield ends


def followed(log_scale: np.ndarray, expected: np.ndarray, classes: np.ndarray, spread: np.ndarray) -> float:
    """How much a record's learned log variance rises with the true one, at the same class and allele frequency: 1 is right."""
    line = np.log(spread)
    design = np.column_stack([np.log(expected), np.eye(classes.max() + 1)[classes], line, line**2])
    return float(np.linalg.lstsq(design, log_scale, rcond=None)[0][0])


def fit(args: argparse.Namespace) -> None:
    (annotations, counts), cohort = read_function(args.function), Cohort.open(args.cohort, "truth", args.people, "EUR" if args.european else "all")
    structural = cohort.variants["cls"] == SV
    laws = {name.replace(", ", "_").replace(" ", "_"): name for name in LAWS}
    group = "Europeans" if args.european else "everyone"
    for folder in args.traits:
        out = args.out / args.columns.replace(",", "").replace(" ", "_") / f"{folder.name}-{args.people}-{group}.json"
        if out.exists():
            continue
        share, size = law(counts, structural, laws[max((name for name in laws if folder.name.startswith(f"{name}_")), key=len)])
        chosen, legends = columns_for(args.columns, annotations, share * size, structural, cohort.table["sv_length"])
        # The fit reads its classes from the names; what is reported by class is the SVs' part of the score and all other records' part.
        table = {
            **cohort.table, "class_names": classes_for(args.columns, cohort.table["class_names"], structural),
            "class_index": structural.astype(np.int64), "class_labels": np.array(["others", "SVs"]),
        }
        seen = replace(cohort, table=table, annotations=chosen, legends=legends)
        with criterion_kept() as criterion:
            result, = fit_arm(seen, [folder], "full")
        out.parent.mkdir(parents=True, exist_ok=True)
        record = {**assess(seen, result), "columns": args.columns, "trained_on": group, "criterion": criterion, **provenance()}
        rows = result["rows"]
        inside, kinds = structural[rows], np.unique(np.asarray(table["class_names"])[rows], return_inverse=True)[1]
        learned, spread = np.log(result["prior_variance"]), np.sqrt(result["genotype_variance"])
        record["follows_the_true_variance"] = {
            name: followed(learned[chosen], (share * size)[rows][chosen], kinds[chosen], spread[chosen])
            for name, chosen in (("all", slice(None)), ("SVs", inside), ("small variants", ~inside))
        }
        out.write_text(json.dumps(record, indent=1))
        print(json.dumps({name: record.get(name) for name in ("columns", "scenario", "train_count", "trained_on", "r2", "slope", "converged", "untried", "fit_seconds", "peak_rss_gb")}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    first, second, third, fourth = (steps.add_parser(name) for name in ("describe", "limit", "draw", "fit"))
    for name in ("cohort", "vcf", "ped", "refseq", "conserved", "registry", "tables", "out"):
        first.add_argument(f"--{name}", type=Path, required=True)
    first.add_argument("--chrom", default="chr22")
    for step in (second, third, fourth):
        for name in ("cohort", "function", "out"):
            step.add_argument(f"--{name}", type=Path, required=True)
    for step in (second, third):
        step.add_argument("--heritability", type=float, required=True)
        step.add_argument("--laws", nargs="+", choices=LAWS, default=list(LAWS))
        step.add_argument("--seeds", type=int, default=32)
    for step in (second, fourth):
        step.add_argument("--people", type=int, required=True)
        step.add_argument("--european", action="store_true", help="train on Europeans only")
    fourth.add_argument("--columns", choices=COLUMNS, required=True)
    fourth.add_argument("--traits", type=Path, nargs="+", required=True, help="folders that draw wrote; a fit that is there already isn't made again")
    second.add_argument("--priors", nargs="+", choices=(*PRIORS, *DENSITIES), default=[*PRIORS, *DENSITIES])
    second.add_argument("--sweeps", type=int, default=4_000)
    second.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    {"describe": describe, "limit": limit, "draw": draw, "fit": fit}[args.step](args)


if __name__ == "__main__":
    main()
