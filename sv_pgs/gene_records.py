"""What the variants share that change the same gene: each gene's lost and each gene's added working copies as a record of its own.

A variant that takes away or adds a working copy of a gene has the gene's effect, and beside it one of its own: b_j = sum_g w_jg c_g + d_j, over the genes that it changes. So a fit gets the store
with more records (``WithGenes``): for every gene the copies that its variants take away, summed in each person, and for every gene those that they add. The law learns how often such a record acts
and how much, as it does for any other kind of ``gene_change``; how much a gene's variants share is what it finds. Afterwards ``on_variants`` gives each variant its genes' effects beside its own, so a
score is one of the store's own records. A variant that nobody of the fit carries has its genes' effects too.
"""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import replace
from functools import cached_property
from pathlib import Path

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray, U8Array
from sv_pgs.config import VariantClass
from sv_pgs.dosage_store import CODES_PER_DOSAGE, VARIANT_CLASSES, DosageStore, StoreRowReader, VariantTable
from sv_pgs.draw_laws import SampledDraws, ThroughGenes
from sv_pgs.fast_scoring import SIGNED_CODE_OFFSET, ScoringModel

GENE_EFFECTS = ("trait", "variant", "chromosome", "position", "kind", "genes", "effect", "error", "own", "through_genes")
"""The columns of ``gene_effects``."""

ALL_COPIES = ("all lost copies", "all added copies")
"""The levels of ``gene_change`` of the genes' records."""
MOST_CODE = 254
"""The largest code of a record, two whole copies of ``CODES_PER_DOSAGE`` each."""
_AT_ONCE = 1 << 26
"""The bytes of genotypes, or of draws, that are worked on at a time."""


def working_copies(store: DosageStore, fitted: BoolArray) -> tuple[I64Array, I64Array, list[str]]:
    """Which of the ``fitted`` records takes part in which gene's record: the records' numbers and the store's rows, in the order of both, and what each record is called. They stand in the order
    of their first variants."""
    found: dict[tuple[str, bool], list[int]] = {}
    for row, gene, copies in store.gene_copies or ():
        if fitted[row]:
            found.setdefault((gene, copies > 0), []).append(row)
    names = sorted(found, key=lambda name: (min(found[name]), name))
    rows = [np.unique(found[name]) for name in names]
    record = np.repeat(np.arange(len(rows)), np.array([own.size for own in rows], dtype=np.int64))
    return record, np.concatenate([np.zeros(0, dtype=np.int64), *rows]), [f"{gene}: {ALL_COPIES[added]}" for gene, added in names]


class WithGenes:
    """The ``store`` with its genes' records, as a fit reads one: each stands before the first of its variants. ``store_row`` is every record's row in the store, -1 for a gene's; the ``member_row``s,
    ascending within each, are the variants of the genes' records ``member_record``."""

    def __init__(self, store: DosageStore, log_reliability: F64Array) -> None:
        self.store, self.root, self.n_samples, self.reader_threads, self.chromosomes = store, store.root, store.n_samples, store.reader_threads, store.chromosomes
        self.member_record, self.member_row, self.names = working_copies(store, np.isfinite(log_reliability))
        count = len(self.names)
        first = self.member_row[np.searchsorted(self.member_record, np.arange(count))]
        self.store_row = np.insert(np.arange(store.n_variants), first, -1)
        self.gene_row = np.flatnonzero(self.store_row < 0)
        self.chromosome_starts = store.chromosome_starts + np.searchsorted(first, store.chromosome_starts)
        self.codes_per_copy, sums = np.ones(count, dtype=np.int64), np.zeros((2, count), dtype=np.uint64)
        self._people, self._codes = [np.zeros(0, dtype=np.int32)] * count, [np.zeros(0, dtype=np.uint8)] * count
        for record, copies in self._summed():
            # Whole and half codes of a person who has lost more than two copies, by several variants, still fit into a byte.
            each = self.codes_per_copy[record] = min(CODES_PER_DOSAGE, int(MOST_CODE // max(float(copies.max()), 1.0)))
            codes = np.rint(copies * each).astype(np.uint8)
            self._people[record] = np.flatnonzero(codes).astype(np.int32)
            self._codes[record] = codes[self._people[record]]
            sums[:, record] = self._codes[record].sum(dtype=np.uint64), np.square(self._codes[record], dtype=np.uint64).sum()
        self.variant_table, self.log_reliability = self._table(first, sums, np.asarray(log_reliability, dtype=np.float64))

    @property
    def n_variants(self) -> int:
        return int(self.store_row.size)

    @cached_property
    def digest(self) -> str:
        """The store's and the genes' that were added to it."""
        said = hashlib.sha256(self.store.digest.encode())
        for values in (self.member_record, self.member_row, self.codes_per_copy):
            said.update(np.asarray(values, dtype=np.int64).tobytes())
        return said.hexdigest()

    def _summed(self) -> Iterator[tuple[int, F64Array]]:
        """Each gene's record and how many copies its variants take away or add in each person. The variants are read once, many genes' together."""
        reader, per_copy = StoreRowReader(self.store), np.asarray(self.store.variant_table.codes_per_unit, dtype=np.float32)
        bounds, most = np.searchsorted(self.member_record, np.arange(len(self.names) + 1)), max(1, _AT_ONCE // self.n_samples)
        low = 0
        while low < len(self.names):
            high = max(low + 1, int(np.searchsorted(bounds, bounds[low] + most, side="right")) - 1)
            rows, place = np.unique(self.member_row[bounds[low] : bounds[high]], return_inverse=True)
            codes = reader.read(rows)
            for record in range(low, high):
                own = place[bounds[record] - bounds[low] : bounds[record + 1] - bounds[low]]
                copies = np.zeros(self.n_samples, dtype=np.float32)
                for at in own.tolist():
                    copies += codes[at] / per_copy[rows[at]]
                yield record, copies
            low = high

    def _table(self, first: I64Array, sums: NDArray, log_reliability: F64Array) -> tuple[VariantTable, F64Array]:
        """The store's table and its records' reliability with the genes'. What the annotations say of a gene's record is what they say on average of its variants, each as much as it varies; of
        a kind, that of the one that varies most. It counts as measured as well as the sum of its variants is."""
        table, count = self.store.variant_table, len(self.names)
        people, per_copy = float(self.n_samples), np.asarray(table.codes_per_unit, dtype=np.float64)[self.member_row]
        mean = np.asarray(table.sum_code, dtype=np.float64)[self.member_row] / people
        varies = np.maximum(np.asarray(table.sum_code2, dtype=np.float64)[self.member_row] / people - mean**2, 0.0) / per_copy**2
        weight = varies + np.finfo(np.float64).tiny
        order = np.lexsort((-weight, self.member_record))
        leading = self.member_row[order[np.searchsorted(self.member_record, np.arange(count))]]

        def of_members(values: F64Array) -> F64Array:
            known = np.isfinite(values)
            total, whole = (np.bincount(self.member_record[known], weights=part[known], minlength=count) for part in (weight * np.where(known, values, 0.0), weight))
            return np.divide(total, whole, out=np.full(count, np.nan), where=whole > 0.0)

        def added(values: NDArray, own: NDArray | float | int) -> NDArray:
            return np.insert(np.asarray(values), first, own)

        annotations = {
            name: added(values, np.asarray(values)[leading] if name in table.annotation_legends else of_members(np.asarray(values, dtype=np.float64)[self.member_row]))
            for name, values in table.annotations.items()
        }
        legend = table.annotation_legends["gene_change"]
        annotations["gene_change"][self.gene_row] = [len(legend) + ALL_COPIES.index(name.partition(": ")[2]) for name in self.names]
        now = self.store_row >= 0
        place = np.flatnonzero(now)
        together = place[np.asarray(table.group_first, dtype=np.int64)]  # a gene's record is in the block of its first variant
        reliability = added(log_reliability, -np.log(of_members(np.exp(-log_reliability[self.member_row]))))
        return replace(
            table,
            chromosome=added(table.chromosome, np.asarray(table.chromosome)[first]), position=added(table.position, np.asarray(table.position)[first]),
            genetic_position_cm=added(table.genetic_position_cm, np.asarray(table.genetic_position_cm)[first]), ref_length=added(table.ref_length, 1), alt_length=added(table.alt_length, 1),
            # No kind of variant: ``gene_change`` says what it is.
            variant_class=added(table.variant_class, VARIANT_CLASSES.index(VariantClass.SNV)), codes_per_unit=added(table.codes_per_unit, self.codes_per_copy.astype(np.uint8)),
            value_origin=added(table.value_origin, 0), group_first=added(together, together[first]), sum_code=added(table.sum_code, sums[0]), sum_code2=added(table.sum_code2, sums[1]),
            annotations=annotations, annotation_legends=table.annotation_legends | {"gene_change": (*legend, *ALL_COPIES)}, id_offsets=np.insert(table.id_offsets, first, table.id_offsets[first]),
        ), reliability

    def read_codes(self, start: int, stop: int, sample_indices: NDArray | None = None, out: U8Array | None = None) -> U8Array:
        """``DosageStore.read_codes``, the genes' records among the others."""
        if out is None:
            out = np.empty((stop - start, self.n_samples if sample_indices is None else len(sample_indices)), dtype=np.uint8)
        own = self.store_row[start:stop]
        cuts = np.unique([0, *(np.flatnonzero(np.diff(own < 0)) + 1).tolist(), own.size]).tolist()
        for low, high in zip(cuts[:-1], cuts[1:]):
            if own[low] >= 0:
                self.store.read_codes(int(own[low]), int(own[high - 1]) + 1, sample_indices, out=out[low:high])
                continue
            for at in range(low, high):
                record, whole = int(np.searchsorted(self.gene_row, start + at)), np.zeros(self.n_samples, dtype=np.uint8)
                whole[self._people[record]] = self._codes[record]
                out[at] = whole if sample_indices is None else whole[sample_indices]
        return out

    def on_variants(self, scoring: ScoringModel, person: int, folder: Path) -> ScoringModel:
        """A model of these records as one of the store's own that gives everybody the same score, and every draw of it. ``person`` is a store column of somebody whom it was fitted on: a variant that
        doesn't vary among those people has the code there that this one has. The draws are a new file in ``folder``, without a name."""
        own = self.store_row[scoring.store_rows]
        variants, genes = np.flatnonzero(own >= 0), np.flatnonzero(own < 0)
        if not genes.size:
            return replace(scoring, store_rows=own)
        place = np.full(len(self.names), -1)
        place[np.searchsorted(self.gene_row, scoring.store_rows[genes])] = genes
        of = place[self.member_record]
        record, row, of = (values[of >= 0] for values in (self.member_record, self.member_row, of))
        rows = np.union1d(own[variants], row)
        kept, at = np.searchsorted(rows, own[variants]), np.searchsorted(rows, row)
        new = np.setdiff1d(np.arange(rows.size), kept)
        per_copy = np.asarray(self.store.variant_table.codes_per_unit, dtype=np.float64)
        means, scales = np.empty(rows.size), per_copy[rows]
        means[kept], scales[kept] = scoring.signed_means[variants], scoring.signed_scales[variants]
        means[new] = StoreRowReader(self.store, np.array([person])).read(rows[new])[:, 0] - SIGNED_CODE_OFFSET if new.size else 0.0
        # A variant's effect is per standard deviation of its codes, and the gene's per one of its own.
        share = self.codes_per_copy[record] / scoring.signed_scales[of] * scales[at] / per_copy[row]
        law = scoring.posterior_draws

        def moved(values: NDArray, by: F64Array) -> F64Array:
            found = np.zeros(rows.size)
            found[kept] = values[variants]
            np.add.at(found, at, by * values[of])
            return found

        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder) as file:
            effects = np.memmap(file, dtype=np.float32, mode="w+", shape=(rows.size, law.draw_count))
        step = max(1, _AT_ONCE // (effects.itemsize * law.draw_count))
        for start in range(0, kept.size, step):
            effects[kept[start : start + step]] = law.effects[variants[start : start + step]]
        changed, line = np.unique(at, return_inverse=True)
        total = np.asarray(effects[changed], dtype=np.float64)
        np.add.at(total, line, share[:, None] * np.asarray(law.effects[of], dtype=np.float64))
        effects[changed] = total
        mean = moved(law.mean, share)
        positive, variance = np.zeros((2, rows.size))
        positive[kept], variance[kept] = law.positive[variants], law.variance[variants]
        # The two effects of a variant aren't independent, given the genotypes: together only the draws know them.
        # ``draw_spread`` times a draw's distance from the draws' mean is its distance from the effects; without it the draws lie about the effects themselves.
        away = total - mean[changed, None] if scoring.draw_spread is None else scoring.draw_spread * (total - total.mean(axis=1, keepdims=True))
        positive[changed], variance[changed] = (mean[changed, None] + away > 0.0).mean(axis=1), np.square(away).mean(axis=1)
        by_member = np.argsort(at, kind="stable")
        through = ThroughGenes(at[by_member], np.searchsorted(genes, of[by_member]), share[by_member], np.asarray(law.effects[genes]), np.asarray(law.mean[genes]))
        return replace(
            scoring, store_rows=rows, signed_means=means, signed_scales=scales, coefficients=moved(scoring.coefficients, share),
            posterior_draws=SampledDraws(np.asarray(effects), mean, variance, positive, moved(law.prior_variance, share**2), law.key, genes=through),
        )


def changed_genes(store: DosageStore) -> dict[int, str]:
    """Which genes each row of ``store`` takes a working copy from, with a minus before the name, or adds one to; nothing for the others."""
    genes: dict[int, list[str]] = {}
    for row, gene, copies in store.gene_copies or ():
        genes.setdefault(row, []).append(f"{'-' if copies < 0 else '+'}{gene}")
    return {row: ",".join(names) for row, names in genes.items()}


def gene_effects(names: Sequence[str], models: Sequence[ScoringModel], store: DosageStore) -> Iterator[tuple[object, ...]]:
    """For each trait and each variant of ``store`` that takes away or adds a working copy of a gene: which genes, a minus before one that it takes away, its effect per allele with the standard error,
    and what of the effect is the variant's own and what it shares with all that change the same genes."""
    genes = changed_genes(store)
    table, among = store.variant_table, np.array(sorted(genes), dtype=np.int64)
    for name, model in zip(names, models, strict=True):
        law = model.posterior_draws
        if law.genes is None:
            continue
        there = np.flatnonzero(np.isin(model.store_rows, among))
        rows = model.store_rows[there]
        unit = np.asarray(table.codes_per_unit, dtype=np.float64)[rows] / model.signed_scales[there]
        whole, through, error = law.mean[there] * unit, law.through_genes[there] * unit, np.sqrt(law.variance[there]) * unit
        for at, (row, variant) in enumerate(zip(rows.tolist(), table.variant_ids(rows), strict=True)):
            chromosome = store.chromosomes[int(np.searchsorted(store.chromosome_starts, row, side="right")) - 1]
            kind = VARIANT_CLASSES[int(table.variant_class[row])].value
            yield name, variant, chromosome, int(table.position[row]), kind, genes[row], whole[at], error[at], whole[at] - through[at], through[at]
