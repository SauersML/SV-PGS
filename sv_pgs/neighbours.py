"""What the records beside a variant say about it, kept with a model, so that people whose files lack the variant keep part of its effect.

Alleles that lie close together are inherited together. So the records beside a variant tell its genotype, a structural one's often nearly
as well as a call of it would. A fit keeps, for the variants that carry its scores (``told_rows``), the few neighbours that tell each one best
and all correlations among them, from its own people (``learn``). Where new people's files lack such a variant, those of its neighbours that
are there take over its effect: with their correlations R among each other and r with the variant, each gets R^-1 r of it, which is the
variant's expected genotype given theirs, and r' R^-1 r of its variance is told (``Neighbours.tell``). Nothing in it belongs to one person.

The correlations are those of the fit's people. In others alleles can be linked otherwise, and the neighbours are then further off than 1 - r' R^-1 r. How far shows in
those people's own file, on variants that it has together with their neighbours (``other_records.further_off``). So that every model has enough of these, a fit also keeps
the neighbours of ``GAUGES`` variants drawn as the scores depend on them (``gauge_rows``).

Only single changed letters are taken as neighbours, for these are in nearly every file, while a file that lacks one structural variant
often lacks them all."""
from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numba
import numpy as np
from numpy.typing import NDArray

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.compiled import compiled
from sv_pgs.config import VariantClass
from sv_pgs.dosage_store import VARIANT_CLASSES, DosageStore
from sv_pgs.host_kernels import launch
from sv_pgs.piece_sweeps import _UNIT, PIECE, correlations
from sv_pgs.shared_codes import TrainingCodes
from sv_pgs.shared_crosses import crosses
from sv_pgs.shared_rows import SharedRows

NEIGHBOURS = "neighbours.npz"
"""The file beside a model that holds them."""

KEPT = 4
"""Neighbours kept for each variant. In held-out founders of the 1000 Genomes, chromosome 22, single changed letters brought back .74 of the variance of SVs that people lack where four were kept, .72 with two and .76 with eight."""

CARRIED = 0.99
"""The variants with neighbours are the fewest that carry this share of a score's variance: the others together are worth less than what people differ by for want of the neighbours' last digits."""

PEOPLE = 20_000
"""From at most so many people the correlations are taken. Theirs are then .007 off, one over the root of their number, and ``KEPT`` ratios from them tell .0004 less of a variant than the true ones would."""

GAUGES = 1_000
"""On so many variants it is measured how far neighbours are off in one person. On 1,285 SNVs of the 1000 Genomes' chromosome 22 what stays open in one person was 12 to 44% off by chance, the more the rarer the variants. That is why
the people of a file are drawn together (``other_records._drawn_together``)."""

_APART = 0.01
"""A record of which those already chosen leave no more than this says nothing of its own; its ratio would be made of rounding and chance."""


@compiled(nogil=True, error_model="numpy")
def _by_chance(correlation, reach, people):
    """The logarithm of 1 over the largest chance that two records which have nothing to do with each other correlate so among so many ``people``, by Bennett's inequality. ``reach``: the product of how many standard deviations one copy
    makes in either. Of two common records it is people * correlation^2 / 2, as for normal deviates. Two rare ones have it from a carrier or two that they share by accident, and that takes much more to be no accident."""
    far = correlation * reach
    return people / (reach * reach) * ((1.0 + far) * np.log(1.0 + far) - far)


@compiled(parallel=True, nogil=True, error_model="numpy")
def _choose(table, told, may, reach, people, needed, beside, own, among):
    """For each of the members ``told`` of a ``table`` of correlations among so many ``people`` the members that ``may`` tell it, best first: each is the one that tells most of what those before it leave of the variant, among those of
    which it is no accident (``_by_chance`` over ``needed``; ``reach``: how many standard deviations one copy makes in each member). Into ``beside`` their places, -1 behind the last, into ``own`` their correlations with it and into
    ``among`` those with one another, row after row below the diagonal."""
    count, most, least = table.shape[0], beside.shape[1], 2.0 * needed / people
    for number in numba.prange(told.shape[0]):
        pull, spread, lines, left = np.empty(count), np.ones(count), np.empty((most, count)), 1.0
        for k in range(count):
            pull[k] = table[told[number], k] * _UNIT
        for step in range(most):
            best, tells = -1, 0.0
            for k in range(count):
                if may[k] and k != told[number] and spread[k] > _APART and pull[k] * pull[k] > tells * spread[k]:
                    if _by_chance(abs(pull[k]) / np.sqrt(spread[k] * left), reach[k] * reach[told[number]], people) > needed:
                        best, tells = k, pull[k] * pull[k] / spread[k]
            if best < 0 or left <= least:
                break
            line, root = lines[step], 1.0 / np.sqrt(spread[best])
            for k in range(count):
                line[k] = table[best, k] * _UNIT
            for before in range(step):
                part = lines[before, best]
                for k in range(count):
                    line[k] -= part * lines[before, k]
            step_pull = pull[best] * root
            for k in range(count):
                line[k] *= root
                pull[k] -= step_pull * line[k]
                spread[k] -= line[k] * line[k]
            left -= step_pull * step_pull
            beside[number, step], own[number, step] = best, table[told[number], best]
            for before in range(step):
                among[number, step * (step - 1) // 2 + before] = table[best, beside[number, before]]


@dataclass(frozen=True)
class Neighbours:
    """For the variants at the store rows ``rows``, ascending: the store rows of up to ``KEPT`` neighbours ``beside`` each [variants, KEPT], -1 where there are fewer, their correlations with it, ``own``, and those with
    one another, ``among`` [variants, KEPT (KEPT - 1) / 2], the lower triangle row after row. Correlations take 16 bits, in ``piece_sweeps._UNIT``."""

    rows: I64Array
    beside: I64Array
    own: NDArray[np.int16]
    among: NDArray[np.int16]

    @classmethod
    def none(cls) -> Neighbours:
        """Those of a model that keeps none."""
        return cls(np.zeros(0, np.int64), np.full((0, KEPT), -1, np.int64), np.zeros((0, KEPT), np.int16), np.zeros((0, KEPT * (KEPT - 1) // 2), np.int16))

    def tell(self, lacking: I64Array, there: BoolArray) -> tuple[I64Array, F64Array, F64Array]:
        """For the store rows ``lacking``, in files that have those of the store's rows that are ``there``: each one's neighbours [lacking, KEPT], the standard deviations of the variant that go to each of theirs, 0 for one
        that isn't there, and the share of its variance that they tell, 0 for a variant without neighbours."""
        place = np.minimum(np.searchsorted(self.rows, lacking), max(self.rows.size - 1, 0))
        known = np.flatnonzero(self.rows[place] == lacking) if self.rows.size else np.zeros(0, np.int64)
        beside, weights, told = np.zeros((lacking.size, KEPT), np.int64), np.zeros((lacking.size, KEPT)), np.zeros(lacking.size)
        if not known.size:
            return beside, weights, told
        place = place[known]
        near = self.beside[place]
        use = (near >= 0) & there[near]
        # One that isn't there is as if it had nothing to do with any other: then its ratio is 0 and the others' are what they are without it.
        table, (below, before) = np.zeros((known.size, KEPT, KEPT)), np.tril_indices(KEPT, -1)
        table[:, below, before] = table[:, before, below] = self.among[place] * _UNIT * (use[:, below] & use[:, before])
        table[:, range(KEPT), range(KEPT)] = 1.0
        own = np.where(use, self.own[place] * _UNIT, 0.0)
        found = np.linalg.solve(table, own[:, :, None])[:, :, 0]
        beside[known], weights[known] = np.where(use, near, 0), found
        told[known] = np.clip(np.einsum("vk,vk->v", found, own), 0.0, 1.0)
        return beside, weights, told

    def write(self, path: Path) -> None:
        aside = path.with_name(f".{path.name}")
        with open(aside, "wb") as sink:
            np.savez_compressed(sink, **{field.name: getattr(self, field.name) for field in fields(self)})
        os.replace(aside, path)

    @classmethod
    def read(cls, path: Path) -> Neighbours | None:
        """None where a fit left no such file."""
        if not path.exists():
            return None
        with np.load(path) as saved:
            return cls(**{field.name: saved[field.name] for field in fields(cls)})


def told_rows(store_rows: Sequence[I64Array], coefficients: Sequence[F64Array]) -> I64Array:
    """The store rows that get neighbours: for each trait the fewest that carry ``CARRIED`` of its score's variance."""
    chosen = [np.zeros(0, np.int64)]
    for rows, effects in zip(store_rows, coefficients, strict=True):
        square = np.square(effects)
        order = np.argsort(-square, kind="stable")
        carried = np.cumsum(square[order])
        if carried.size and carried[-1] > 0.0:
            chosen.append(np.asarray(rows)[order[: int(np.searchsorted(carried, CARRIED * carried[-1])) + 1]])
    return np.unique(np.concatenate(chosen))


def gauge_rows(store_rows: Sequence[I64Array], sizes: Sequence[F64Array], seed: int) -> I64Array:
    """Up to ``GAUGES`` store rows, each as likely as its share of the traits' expected squared effects, the ``sizes``: what is measured on them then holds for what the scores are made of."""
    records = 1 + max((int(rows[-1]) for rows in store_rows if rows.size), default=-1)
    share = np.zeros(records)
    for rows, size in zip(store_rows, sizes, strict=True):
        if (whole := float(size.sum())) > 0.0:
            share[rows] += size / whole
    if not share.any():
        return np.zeros(0, np.int64)
    return np.sort(np.random.default_rng(seed).choice(records, min(GAUGES, np.count_nonzero(share)), replace=False, p=share / share.sum()))


def _windows(store: DosageStore, told: I64Array) -> list[tuple[int, int, I64Array]]:
    """The stretches of the store that are read, first row and the row after the last, and which of ``told`` each is for. Half of a stretch is its own part, and a quarter before and behind it are neighbours alone."""
    windows, starts = [], np.asarray(store.chromosome_starts)
    aside = PIECE // 4  # a quarter on each side: so a record has at least 256 on both, and every record is read twice at most
    for first, last in zip(starts[:-1].tolist(), starts[1:].tolist()):
        here = told[slice(*np.searchsorted(told, (first, last)))]
        while here.size:
            begin = max(first, int(here[0]) - aside)
            mine = here[here < begin + PIECE - aside]
            windows.append((begin, min(last, begin + PIECE), mine))
            here = here[mine.size :]
    return windows


def learn(store: DosageStore, columns: I64Array, told: I64Array, seed: int) -> Neighbours:
    """The neighbours of the variants at the store rows ``told``, from the people in the store's ``columns``, or ``PEOPLE`` of them at random."""
    if not told.size:
        return Neighbours.none()
    if columns.size > PEOPLE:
        columns = np.random.default_rng(seed).choice(columns, PEOPLE, replace=False)
    columns, letters = np.sort(columns), np.asarray(store.variant_table.variant_class) == VARIANT_CLASSES.index(VariantClass.SNV)
    found, units = [], np.asarray(store.variant_table.codes_per_unit).astype(np.float64)
    for first, last, mine in _windows(store, told):
        rows = np.arange(first, last)
        codes = TrainingCodes(store, rows, columns)
        count = float(columns.size)
        variance = codes.squares / count - np.square(codes.sums / count)
        varies = variance > 0.0
        scales = np.sqrt(np.where(varies, variance, 1.0))
        here = SharedRows(codes, np.arange(rows.size), codes.sums / count, scales)
        beside, own = np.full((mine.size, KEPT), -1, np.int64), np.zeros((mine.size, KEPT), np.int16)
        among = np.zeros((mine.size, KEPT * (KEPT - 1) // 2), np.int16)
        may = letters[rows] & varies
        # Of so many records that have nothing to do with a variant about one passes for a neighbour where each does with a chance of one in so many.
        needed, reach = np.log(max(np.count_nonzero(may), 2)), units[rows] / scales
        launch(_choose, correlations(crosses(here)), mine - first, may, reach, count, needed, beside, own, among)
        found.append(Neighbours(mine, np.where(beside >= 0, beside + first, -1), own, among))
    return Neighbours(**{field.name: np.concatenate([getattr(part, field.name) for part in found]) for field in fields(Neighbours)})
