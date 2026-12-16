"""Do different variants that break the same gene change its expression alike? The definitions and rules are in
``results/gene_sharing_expression/README.md``.

    python -m benchmarks.breaking_variants find --chrom chr22 --vcf <phased panel> --ped <pedigree> --mage MAGE \
        --gencode gencode.v38.basic.annotation.gtf.gz --fasta chr22.fa.gz --out FOUND
    python -m benchmarks.breaking_variants measure FOUND --mage MAGE

``find`` reads genotypes only: the variants that change the working copies of each gene, who carries them, and a control
for each. ``measure`` wants every autosome found, and writes ``variants.tsv`` and ``summary.tsv``.
"""
from __future__ import annotations

import argparse
import gzip
import os
import re
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cached_property, partial
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from benchmarks.expression import FIFTHS, measured_people, set_aside
from benchmarks.expression_gain import FINAL
from benchmarks.prior_study.cohort import SV_LENGTH

SV_CHANGES = {"whole deletion": -1, "deletion": -1, "insertion": -1, "inversion": -1, "whole duplication": 1}
SMALL_CHANGES = {"stop": -1, "frameshift": -1, "splice": -1}
WORKING_COPIES = SV_CHANGES | SMALL_CHANGES
"""What one allele adds to the working copies of its gene. Other changes are listed and not used."""
IN_INTRON = "in an intron"
STOPS = {"TAA", "TAG", "TGA"}
NEAR_LAST_JUNCTION = 50
CONTROL_FROM_EXON = 10
DRAWS = 2000
QUANTITIES = "QTL_results/eQTL_results/expression_quants"
RESULTS = Path(__file__).with_name("results") / "gene_sharing_expression"


@dataclass(frozen=True)
class Transcript:
    """Its exons and their coding parts, [parts, 2] in ascending order, counted from 0 with the end left out."""

    gene: str
    forward: bool
    exons: np.ndarray
    coding: np.ndarray

    def in_reading_order(self, parts: np.ndarray) -> np.ndarray:
        bases = np.concatenate([np.arange(*part) for part in parts])
        return bases if self.forward else bases[::-1]

    @cached_property
    def read(self) -> np.ndarray:
        return self.in_reading_order(self.coding)

    @cached_property
    def splice_sites(self) -> np.ndarray:
        return np.array([site for (_, left), (right, _) in pairwise(self.coding) for site in (left, left + 1, right - 2, right - 1)], dtype=np.int64)

    def destroyed(self, base: int) -> bool:
        """Whether the cell should destroy the RNA if its reading ends near this base of an exon."""
        lengths = self.exons[:, 1] - self.exons[:, 0]
        last_junction = lengths.sum() - lengths[-1 if self.forward else 0]
        return bool(np.flatnonzero(self.in_reading_order(self.exons) == base)[0] < last_junction - NEAR_LAST_JUNCTION)


def small_change(transcript: Transcript, position: int, ref: str, alt: str, sequence: str) -> str | None:
    """What a small variant does whose first reference base is ``position``; ``sequence`` is the chromosome's."""
    same = len(os.path.commonprefix([ref, alt]))
    ref, alt, first = ref[same:], alt[same:], position + same
    same = len(os.path.commonprefix([ref[::-1], alt[::-1]]))
    ref, alt = ref[: len(ref) - same], alt[: len(alt) - same]
    removed = np.arange(first, first + len(ref))
    sites, coding = removed[np.isin(removed, transcript.splice_sites)], removed[np.isin(removed, transcript.read)]
    if sites.size:
        change, base = "splice", transcript.read[np.argmin(np.abs(transcript.read - sites[0]))]
    elif len(ref) == len(alt) == 1:
        if not coding.size:
            return None
        index = np.flatnonzero(transcript.read == first)[0]
        codon = transcript.read[index // 3 * 3 :][:3]
        before = [sequence[place] for place in codon]
        after = [alt if place == first else letter for place, letter in zip(codon, before)]
        stops = STOPS if transcript.forward else {stop.translate(str.maketrans("ACGT", "TGCA")) for stop in STOPS}
        if "".join(after) not in stops or "".join(before) in stops:
            return None
        change, base = "stop", first
    else:
        inserted = len(alt) if any(start < first < end for start, end in transcript.coding) else 0
        if (inserted - coding.size) % 3 == 0:
            return None
        change, base = "frameshift", coding[0] if coding.size else first
    return change if transcript.destroyed(base) else f"late {change}"


def sv_change(transcript: Transcript, kind: str, first: int, stop: int) -> str | None:
    """What an SV does that takes away, doubles or turns the bases from ``first`` to ``stop``, or puts new ones before ``first``."""
    exons, coding = transcript.exons, transcript.coding
    if any(left < first and stop < right for (_, left), (right, _) in pairwise(exons)):
        return IN_INTRON
    whole = first <= exons[0, 0] and stop >= exons[-1, 1]
    touches = bool(np.any((coding[:, 0] < stop) & (coding[:, 1] > first)))
    if kind == "INS":
        return "insertion" if any(start < first < end for start, end in coding) else None
    if kind == "DEL":
        return "whole deletion" if whole else "deletion" if touches else None
    if kind == "DUP":
        ends = sum(exons[0, 0] < end < exons[-1, 1] for end in (first, stop))
        return "whole duplication" if whole else f"duplication, ends inside: {ends}" if touches else None
    if kind == "INV":
        ends = sum(coding[0, 0] < end < coding[-1, 1] for end in (first, stop))
        return "inversion" if ends == 1 or ends == 2 and touches else None
    return None


def transcripts(gencode: Path, chrom: str) -> dict[str, Transcript]:
    """The MANE Select transcript of each protein-coding gene."""
    parts: dict[tuple[str, str], list[list[int]]] = {}
    forward = {}
    with gzip.open(gencode, "rt") as handle:
        for line in handle:
            if not line.startswith(f"{chrom}\t") or 'tag "MANE_Select"' not in line:
                continue
            fields = line.rstrip("\n").split("\t")
            if fields[2] in ("exon", "CDS"):
                gene = re.search(r'gene_id "([^"]+)"', fields[8])[1]
                parts.setdefault((gene, fields[2]), []).append([int(fields[3]) - 1, int(fields[4])])
                forward[gene] = fields[6] == "+"
    return {gene: Transcript(gene, ahead, np.array(sorted(parts[gene, "exon"])), np.array(sorted(parts[gene, "CDS"]))) for gene, ahead in forward.items() if (gene, "CDS") in parts}


def studied_genes(mage: Path, chrom: str) -> list[str]:
    """MAGE's genes of the chromosome less those that other studies keep back."""
    genes = pd.read_csv(mage / QUANTITIES / "inverse_normal_TMM.filtered.TSS.MAGE.v1.0.bed.gz", sep="\t", usecols=range(4))
    genes.columns = ["chrom", "start", "end", "gene_id"]
    names = list(genes[(genes["chrom"] == chrom) & ~genes["gene_id"].map(set_aside)].sort_values("start")["gene_id"])
    kept_back = {name for fifth in range(FIFTHS) for place, name in enumerate(sorted(names[fifth::FIFTHS])) if place in FINAL} if chrom == "chr22" else set()
    return [name for name in names if name not in kept_back]


def same_carriers(one: np.ndarray, other: np.ndarray) -> bool:
    """Whether at least half of the people who carry either variant carry both."""
    return 2 * np.sum((one > 0) & (other > 0)) >= np.sum((one > 0) | (other > 0))


def different(dosages: np.ndarray) -> list[int]:
    """The variants that stay, those with more carriers first, when of any two with the same carriers one goes."""
    kept: list[int] = []
    for index in np.argsort(-np.sum(dosages > 0, axis=1), kind="stable"):
        if not any(same_carriers(dosages[index], dosages[other]) for other in kept):
            kept.append(int(index))
    return sorted(kept)


def find_in(genes: Sequence[Transcript], vcf: str, chrom: str, people: list[str], fasta: Path) -> list[tuple[dict, np.ndarray, np.ndarray]]:
    """Each gene's variants with the dosages of the variant and of its control, which are all 0 where there is none."""
    from cyvcf2 import VCF

    panel = VCF(vcf, samples=people)
    if panel.samples != people:
        raise SystemExit("the panel gives the people in another order")
    with gzip.open(fasta, "rt") as handle:
        sequence = "".join(line.strip() for line in handle if not line.startswith(">")).upper()

    def dosage(record) -> np.ndarray:
        return record.genotype.array()[:, :2].sum(axis=1).astype(np.int8)

    def variants_of(gene: Transcript) -> Iterator[tuple[dict, np.ndarray]]:
        for record in panel(f"{chrom}:{gene.exons[0, 0] + 1}-{gene.exons[-1, 1]}"):
            if len(record.ALT) != 1:
                continue
            ref, alt, kind = record.REF, record.ALT[0], str(record.INFO.get("SVTYPE") or "")
            symbolic, longer = alt.startswith("<"), len(alt) - len(ref)
            if symbolic or abs(longer) >= SV_LENGTH:
                stop = max(int(record.INFO.get("END") or 0), record.POS + len(ref) - 1)
                change = sv_change(gene, kind or ("DEL" if longer < 0 else "INS"), record.POS, stop)
                length = abs(int(record.INFO.get("SVLEN") or stop - record.POS)) if symbolic else abs(longer)
            elif np.any((gene.coding[:, 0] - 2 < record.POS + len(ref)) & (gene.coding[:, 1] + 2 >= record.POS)):
                if sequence[record.POS - 1 : record.POS - 1 + len(ref)] != ref:
                    raise SystemExit(f"{chrom}:{record.POS} has another reference base in the panel than in {fasta}")
                change, length = small_change(gene, record.POS - 1, ref, alt, sequence), abs(longer)
            else:
                continue
            if change is None:
                continue
            copies = dosage(record)
            if np.ptp(copies):
                yield {"gene": gene.gene, "chrom": chrom, "position": record.POS, "length": length, "change": change, "carriers": int(np.sum(copies > 0)), "copies": int(copies.sum())}, copies

    def control_of(gene: Transcript, position: int, copies: int, others: list[np.ndarray]) -> tuple[int, np.ndarray] | None:
        """The nearest SNV of the gene's introns with as many copies, carried by other people than any of ``others``."""
        first, last = gene.exons[0, 0], gene.exons[-1, 1]
        position, width = min(max(position, first), last - 1), 5000
        while True:
            low, high, nearest = max(first, position - width), min(last, position + width), None
            for record in panel(f"{chrom}:{low + 1}-{high}"):
                base = record.POS - 1
                if len(record.REF) != 1 or [len(alt) for alt in record.ALT] != [1] or not low <= base < high or nearest and abs(base - position) >= abs(nearest[0] - 1 - position):
                    continue
                if np.any((gene.exons[:, 0] - CONTROL_FROM_EXON <= base) & (base < gene.exons[:, 1] + CONTROL_FROM_EXON)):
                    continue
                found = dosage(record)
                if found.sum() == copies and not any(same_carriers(found, other) for other in others):
                    nearest = record.POS, found
            if nearest or low == first and high == last:
                return nearest
            width *= 4

    rows = []
    for gene in genes:
        found = list(variants_of(gene))
        breaking = [copies for row, copies in found if row["change"] in WORKING_COPIES]
        others = list(breaking)
        for row, copies in found:
            control = control_of(gene, row["position"], row["copies"], others) if len(breaking) > 1 and row["change"] in WORKING_COPIES else None
            if control:
                others.append(control[1])
            rows.append((row | {"control": control[0] if control else 0}, copies, control[1] if control else np.zeros_like(copies)))
    return rows


def expression(mage: Path, name: str) -> pd.DataFrame:
    """MAGE's expression [genes, people]."""
    table = pd.read_csv(mage / QUANTITIES / f"{name}.filtered.TSS.MAGE.v1.0.bed.gz", sep="\t")
    return table.set_index(table.columns[3])


def least_squares(columns: np.ndarray, outcome: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The effects of the rows of ``columns`` beyond the orthonormal ``basis``, fitted together, and the covariance of their errors."""
    columns, outcome = columns - (columns @ basis) @ basis.T, outcome - basis @ (basis.T @ outcome)
    inverse = np.linalg.inv(columns @ columns.T)
    effects = inverse @ (columns @ outcome)
    left = outcome - effects @ columns
    return effects, inverse * (left @ left) / (outcome.size - basis.shape[1] - effects.size)


Estimates = list[tuple[np.ndarray, np.ndarray]]
"""For each gene the effects of its variants and the covariance of their errors."""


def shared_parts(genes: Estimates, weights: np.ndarray | None = None) -> np.ndarray:
    """The mean effect and the variances of the genes' and of the variants' own parts, by maximum likelihood."""
    weights = np.ones(len(genes)) if weights is None else weights
    batches = []
    for size in sorted({len(effects) for effects, _ in genes}):
        chosen = [index for index, (effects, _) in enumerate(genes) if len(effects) == size and weights[index]]
        if chosen:
            batches.append((np.array([genes[index][0] for index in chosen]), np.array([genes[index][1] for index in chosen]), weights[chosen]))

    def loss(parts: np.ndarray) -> float:
        total = 0.0
        for effects, errors, weight in batches:
            covariance = errors + parts[1] + parts[2] * np.eye(effects.shape[1])
            away = effects - parts[0]
            total += weight @ (np.linalg.slogdet(covariance)[1] + np.sum(away * np.linalg.solve(covariance, away[..., None])[..., 0], axis=1))
        return total / 2

    starts = ((-0.5, 0.1, 0.5), (-0.5, 0.5, 0.1))
    return min((minimize(loss, start, method="L-BFGS-B", bounds=[(None, None), (0, None), (0, None)]) for start in starts), key=lambda fit: fit.fun).x


def rho(parts: np.ndarray) -> tuple[float, float]:
    """The shared part of an effect's mean square, with the common mean and without it."""
    mean, gene, own = parts
    return (mean**2 + gene) / (mean**2 + gene + own), gene / (gene + own) if gene + own else np.nan


def one_draw(genes: Estimates, seed: int) -> np.ndarray:
    return shared_parts(genes, np.random.default_rng(seed).multinomial(len(genes), np.full(len(genes), 1 / len(genes))).astype(np.float64))


PRODUCTS = ("mean product of two {} of a gene", "mean product of two {} of different genes", "mean square of the effects of the same {}", "rho of {} from products", "rho of {} without the mean, from products")


def products(genes: Estimates, spread: float, sides: list[np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray, int, int]:
    """The five numbers of ``PRODUCTS``, less what the errors add to them, and their jackknife errors over genes; then the
    number of genes and of pairs. Only genes with a pair count: two variants, or two on different ``sides`` where those are
    given. ``spread`` is about the mean square of an effect: a variant with a large error beside it weighs less."""
    sums, pairs = [], 0
    for index, (effects, errors) in enumerate(genes):
        noise = np.diag(errors)
        weight, pair = 1 / (spread + noise), ~np.eye(effects.size, dtype=bool) if sides is None else sides[index][:, None] != sides[index]
        if pair.any():
            both = pair * np.outer(weight, weight)
            single, total = weight @ effects, weight.sum()
            sums.append([np.sum(both * (np.outer(effects, effects) - errors)), both.sum(), weight**2 @ (effects**2 - noise), weight @ weight, single, total, single**2, total**2])
            pairs += int(pair.sum()) // 2
    if len(sums) < 3:
        return np.full(5, np.nan), np.full(5, np.nan), len(sums), pairs

    def said(totals: np.ndarray) -> np.ndarray:
        within, of_pairs, alone, of_alone, single, total, squares, of_squares = totals.T
        within, alone, between = within / of_pairs, alone / of_alone, (single**2 - squares) / (total**2 - of_squares)
        return np.array([within, between, alone, within / alone, (within - between) / (alone - between)])

    each = np.array(sums)
    without = said(each.sum(axis=0) - each)
    return said(each.sum(axis=0)), np.sqrt((len(each) - 1) * np.var(without, axis=1)), len(each), pairs


def measure(found: Path, mage: Path, out: Path, workers: int) -> None:
    tables = [pd.read_csv(found / f"chr{number}.tsv", sep="\t") for number in range(1, 23)]
    arrays = [np.load(found / f"chr{number}.npz") for number in range(1, 23)]
    people = arrays[0]["people"]
    if any(not np.array_equal(array["people"], people) for array in arrays):
        raise SystemExit("the chromosomes have other people")
    variants = pd.concat(tables, ignore_index=True)
    dosages, controls = (np.concatenate([array[name] for array in arrays]).astype(np.float64) for name in ("dosages", "controls"))
    covariates = pd.read_csv(mage / QUANTITIES / "eQTL_covariates.tab.gz", sep="\t", index_col=0)[people]
    design = np.vstack([np.ones(people.size), covariates.loc["sex"] == "XY", covariates.drop(index="sex")]).T.astype(np.float64)
    basis = np.linalg.qr(design)[0]
    normal, plain = (expression(mage, name)[people] for name in ("inverse_normal_TMM", "TMM"))

    groups = {"SVs": set(SV_CHANGES), "small variants": set(SMALL_CHANGES), "variants": set(WORKING_COPIES)}
    estimates: dict[str, Estimates] = {name: [] for name in (*groups, "SVs in introns", "control SNVs", "whole genes lost", "whole genes gained")}
    rows, sides = [], []
    for gene, own in variants.groupby("gene", sort=False):
        breaking, inside = own[own["change"].isin(WORKING_COPIES)], own[own["change"] == IN_INTRON]
        breaking = breaking.iloc[different(dosages[breaking.index])]
        inside = inside.iloc[np.flatnonzero([not any(same_carriers(dosages[index], dosages[other]) for other in breaking.index) for index in inside.index])]
        inside = inside.iloc[different(dosages[inside.index])]
        kept, count = pd.concat([breaking, inside]), len(breaking)
        if kept.empty:
            continue
        lost = -kept["change"].map(WORKING_COPIES | {IN_INTRON: -1}).to_numpy(np.float64)
        columns, outcome, amount = lost[:, None] * dosages[kept.index], normal.loc[gene].to_numpy(np.float64), plain.loc[gene].to_numpy(np.float64)
        effects, errors = least_squares(columns, outcome, basis)
        shares, share_errors = least_squares(columns, amount / amount.mean(), basis)
        changes, has = kept["change"].to_numpy(str), np.flatnonzero(kept["control"].to_numpy())
        control_effects, control_errors = np.full(len(kept), np.nan), np.full(len(kept), np.nan)
        if has.size:
            found_effects, found_errors = least_squares(lost[has, None] * controls[kept.index[has]], outcome - effects @ columns, basis)
            control_effects[has], control_errors[has] = found_effects, np.sqrt(np.diag(found_errors))
            estimates["control SNVs"].append((found_effects, found_errors))
        for name, chosen in (*((name, np.isin(changes, list(wanted))) for name, wanted in groups.items()), ("SVs in introns", changes == IN_INTRON)):
            if chosen.any():
                estimates[name].append((effects[chosen], errors[np.ix_(chosen, chosen)]))
        for name, chosen, sign in (("whole genes lost", changes == "whole deletion", 1), ("whole genes gained", changes == "whole duplication", -1)):
            if chosen.any():
                estimates[name].append((sign * shares[chosen], share_errors[np.ix_(chosen, chosen)]))
        if count:
            sides.append(np.isin(changes[:count], list(SV_CHANGES)))
        rows.append(kept.assign(effect=effects, error=np.sqrt(np.diag(errors)), share_of_mean=shares, share_error=np.sqrt(np.diag(share_errors)), control_effect=control_effects, control_error=control_errors))
    out.mkdir(parents=True, exist_ok=True)
    listed = pd.concat(rows)
    listed.to_csv(out / "variants.tsv", sep="\t", index=False, float_format="%.3g")

    lines = []

    def say(quantity: str, value: float, error: float = np.nan, draws: np.ndarray | None = None) -> None:
        low, high = (value - 1.96 * error, value + 1.96 * error) if draws is None else np.nanpercentile(draws, [2.5, 97.5])
        lines.append({"quantity": quantity, "value": value, "low": low, "high": high, "standard_error": error if draws is None else np.nanstd(draws, ddof=1)})

    say("genes looked at", sum(int(array["genes"]) for array in arrays))
    for name, wanted in {**groups, "SVs in introns": {IN_INTRON}}.items():
        counts = listed[listed["change"].isin(wanted)].groupby(["chrom", "gene"]).size()
        say(f"genes with {name}", len(counts))
        say(f"genes with two different {name}", int(np.sum(counts > 1)))
        if name == "SVs":
            say("genes with two different SVs on chromosome 22", int(np.sum(counts[counts.index.get_level_values("chrom") == "chr22"] > 1)))
    with ProcessPoolExecutor(workers) as pool:
        for name, genes in estimates.items():
            if len(genes) < 3 or name == "control SNVs":
                continue
            best, draws = shared_parts(genes), np.array(list(pool.map(partial(one_draw, genes), range(DRAWS), chunksize=20)))
            if name.startswith("whole genes"):
                say(f"change of the mean expression, {name}", best[0], draws=draws[:, 0])
                say(f"number of {name}", len(genes))
                continue
            say(f"mean effect of {name} per lost copy", best[0], draws=draws[:, 0])
            for place, words in ((1, "genes'"), (2, "variants' own")):
                say(f"variance of the {words} parts, {name}", best[place], draws=draws[:, place])
            for place, words in enumerate(("rho of {}", "rho of {} without the mean")):
                say(words.format(name), rho(best)[place], draws=np.array([rho(draw)[place] for draw in draws]))
    whole = shared_parts(estimates["variants"])
    spread = whole[0] ** 2 + whole[1] + whole[2]
    for name in (*groups, "SVs in introns", "control SNVs"):
        values, errors, genes, pairs = products(estimates[name], spread)
        for words, value, error in zip(PRODUCTS if name != "control SNVs" else PRODUCTS[:1], values, errors):
            say(words.format(name), value, error)
        say(f"genes behind the products of {name}", genes)
        say(f"pairs behind the products of {name}", pairs)
    values, errors, genes, pairs = products(estimates["variants"], spread, sides)
    say("mean product of an SV and a small variant of a gene", values[0], errors[0])
    say("pairs behind the products of an SV and a small variant", pairs)
    predicted = pd.read_csv(RESULTS / "predicted.tsv", sep="\t").rename(columns={"expected": "predicted", "low": "predicted_low", "high": "predicted_high"})
    summary = pd.DataFrame(lines).merge(predicted, on="quantity", how="left")
    if missing := set(predicted["quantity"]) - set(summary["quantity"]):
        raise SystemExit(f"predicted and not measured: {sorted(missing)}")
    summary.to_csv(out / "summary.tsv", sep="\t", index=False, float_format="%.4g")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    find, read = steps.add_parser("find"), steps.add_parser("measure")
    find.add_argument("--chrom", required=True)
    for name in ("vcf", "ped", "gencode", "fasta"):
        find.add_argument(f"--{name}", type=Path, required=True)
    read.add_argument("found", type=Path)
    for step, out in ((find, None), (read, RESULTS)):
        step.add_argument("--mage", type=Path, required=True)
        step.add_argument("--out", type=Path, default=out, required=out is None)
        step.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    if args.step == "measure":
        measure(args.found, args.mage, args.out, args.workers)
        return
    from cyvcf2 import VCF

    people = list(measured_people(args.mage, args.ped, VCF(args.vcf).samples).index)
    known = transcripts(args.gencode, args.chrom)
    genes = [known[name] for name in studied_genes(args.mage, args.chrom) if name in known]
    with ProcessPoolExecutor(args.workers) as pool:
        parts = pool.map(partial(find_in, vcf=str(args.vcf), chrom=args.chrom, people=people, fasta=args.fasta), [genes[start :: args.workers] for start in range(args.workers)])
        rows = sorted((row for part in parts for row in part), key=lambda row: (row[0]["gene"], row[0]["position"]))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row for row, _, _ in rows]).to_csv(args.out / f"{args.chrom}.tsv", sep="\t", index=False)
    np.savez_compressed(args.out / f"{args.chrom}.npz", dosages=np.array([copies for _, copies, _ in rows]), controls=np.array([control for *_, control in rows]), people=np.array(people), genes=len(genes))
    print(pd.DataFrame([row for row, _, _ in rows]).groupby("change")["gene"].agg(["size", "nunique"]).to_string())


if __name__ == "__main__":
    main()
