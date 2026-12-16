"""Shared helpers for the Stage 0 tests: synthetic LD dosage codes and brute-force references."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sv_pgs.genotype_buffers import SampleLayout
from sv_pgs.gram_space import _BAND_FILES, _BAND_INDEX, BandStore, read_block
from sv_pgs.lag_profiles import LAG_PROFILE_ROWS, extent_from_profile, lag_excess_rows, lag_pairs, lag_profile
from sv_pgs.ld_partition import fixed_point_pair_weights


def mosaic_codes(
    rng: np.random.Generator,
    samples: int,
    variants: int,
    founders: int = 10,
    hotspot_spacing: int = 60,
    regular_hotspots: bool = False,
) -> NDArray[np.uint8]:
    """Variant-major 8-bit dosage codes with block-structured LD.

    Each haplotype copies one of ``founders`` founder haplotypes and switches founder
    rarely inside LD blocks and often at hotspots, every ``hotspot_spacing`` variants
    (exactly, or on average). Dosages get imputation-like noise; a few variants are
    monomorphic.
    """
    frequency = rng.uniform(0.02, 0.5, size=variants)
    founder_alleles = rng.random((founders, variants)) < frequency
    switch_rate = np.full(variants, 0.004)
    if regular_hotspots:
        switch_rate[hotspot_spacing::hotspot_spacing] = 0.9
    else:
        switch_rate[rng.random(variants) < 1.0 / hotspot_spacing] = 0.6
    haplotypes = 2 * samples
    switches = rng.random((haplotypes, variants)) < switch_rate
    switches[:, 0] = True
    segment = np.cumsum(switches, axis=1) - 1
    segment_founder = rng.integers(0, founders, size=(haplotypes, variants))
    founder = np.take_along_axis(segment_founder, segment, axis=1)
    alleles = founder_alleles[founder, np.arange(variants)[None, :]].astype(np.float64)
    dosage = alleles[0::2] + alleles[1::2]
    noisy = np.clip(dosage + rng.normal(0.0, 0.08, size=dosage.shape), 0.0, 2.0)
    codes = np.rint(noisy * 127.0).astype(np.uint8).T.copy()
    codes[rng.choice(variants, size=max(1, variants // 100), replace=False)] = 3
    return codes


def bubble_groups(rng: np.random.Generator, variants: int, maximum_run: int = 4) -> NDArray[np.int64]:
    """Unsplittable group ids: runs of 1..``maximum_run`` adjacent variants share an id."""
    runs = rng.integers(1, maximum_run + 1, size=variants)
    return np.repeat(np.arange(variants), runs)[:variants].astype(np.int64)


@dataclass
class InMemoryTileSource:
    codes: dict[str, NDArray[np.uint8]]
    groups: dict[str, NDArray[np.int64]]

    @property
    def sample_count(self) -> int:
        return next(iter(self.codes.values())).shape[1]

    def chromosomes(self) -> list[str]:
        return list(self.codes)

    def variant_count(self, chromosome: str) -> int:
        return self.codes[chromosome].shape[0]

    def unsplittable_groups(self, chromosome: str) -> NDArray[np.int64]:
        return self.groups[chromosome]

    def read_rows(self, chromosome: str, start: int, stop: int, out: NDArray[np.uint8]) -> None:
        out[...] = self.codes[chromosome][start:stop]

    def store_rows(self, chromosome: str) -> NDArray[np.int64]:
        offset = 0
        for name, codes in self.codes.items():
            if name == chromosome:
                return offset + np.arange(codes.shape[0], dtype=np.int64)
            offset += codes.shape[0]
        raise KeyError(chromosome)


def reference_cut_costs(codes: NDArray[np.uint8], layout: SampleLayout, block_cap: int) -> NDArray[np.int64]:
    """``C(k)`` from every profile pair at once, with exact int64 products."""
    profile_store_columns = np.concatenate(
        [
            layout.source_columns[layout.group_offsets[group] : layout.group_offsets[group] + layout.profile_counts[group]]
            for group in range(layout.group_count)
        ]
    )
    signed = codes[:, profile_store_columns].astype(np.int64) - 127
    band = signed @ signed.T
    sums = signed.sum(axis=1)
    squares = (signed * signed).sum(axis=1)
    variants = codes.shape[0]
    weights = fixed_point_pair_weights(band, sums, squares, sums, squares, layout.profile_count, 0, block_cap - 1)
    costs = np.zeros(variants + 1, dtype=np.int64)
    for cut in range(1, variants):
        costs[cut] = weights[:cut, cut:].sum()
    return np.maximum(costs, 0)


def reference_cuts(costs: NDArray[np.int64], allowed: NDArray[np.bool_], block_cap: int) -> list[int]:
    """Brute-force minimum-cost cuts with leftmost-predecessor ties (the partitioner's rule)."""
    positions = costs.shape[0] - 1
    best = [None] * (positions + 1)
    predecessor = [-1] * (positions + 1)
    best[0] = 0
    for cut in range(1, positions + 1):
        if not allowed[cut]:
            continue
        for previous in range(max(0, cut - block_cap), cut):
            if best[previous] is None:
                continue
            candidate = best[previous] + int(costs[cut])
            if best[cut] is None or candidate < best[cut]:
                best[cut] = candidate
                predecessor[cut] = previous
    cuts = []
    position = positions
    while position > 0:
        cuts.append(position)
        position = predecessor[position]
    return [0] + cuts[::-1]


def stored_lag_profile(gram: np.ndarray, sample_count: int) -> tuple[np.ndarray, np.ndarray]:
    """One block's lag profile and pairs from its Gram as stored, in the row chunks Stage 0 sums it in."""
    stored = np.asarray(gram, dtype=np.float32)
    width, diagonal = stored.shape[0], np.diagonal(stored).astype(np.float64)
    parts = (lag_excess_rows(stored, diagonal, first, min(first + LAG_PROFILE_ROWS, width), sample_count) for first in range(0, width, LAG_PROFILE_ROWS))
    return lag_profile(parts, width), lag_pairs(width, width)


def copied_band_store(
    ld: Any, sample_count: int, directory: Path, level: float, null_scale: float,
) -> BandStore:
    """The summary band by the direct route: each Stage 0 block's Gram read, its LD extent measured on it and every part
    copied out of it at once. Written whole, ``gram_space.summary_band`` writes the same files, byte for byte."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    widths: list[int] = []
    within_offsets: list[int] = []
    cross_offsets: list[int] = []
    extents: list[dict] = []
    positions = {"within": 0, "cross": 0}
    handles = {name: open(directory / file_name, "wb") for name, file_name in _BAND_FILES.items()}

    def write(name: str, values: np.ndarray) -> int:
        offset = positions[name]
        handles[name].write(np.ascontiguousarray(values, dtype=np.float32))
        positions[name] += int(values.size)
        return offset

    try:
        previous: slice | None = None
        for block in range(ld.block_count):
            width = int(ld.block_width(block))
            if width == 0:
                previous = None
                continue
            within = read_block(ld, "within", block)
            extent = int(extent_from_profile(*stored_lag_profile(within, sample_count), int(sample_count), width, level, null_scale)) if width > 1 else 1
            parts = max(1, -(-width // extent))
            cuts = np.linspace(0, width, parts + 1).round().astype(np.int64)
            spans = [slice(int(cuts[part]), int(cuts[part + 1])) for part in range(parts)]
            extents.append({"block": block, "width": width, "extent": extent, "parts": parts})
            first_cross = -1
            if previous is not None and ld.has_adjacent(block):
                adjacent = read_block(ld, "cross", block - 1)
                first_cross = write("cross", adjacent[previous, spans[0]])
                del adjacent
            for position, span in enumerate(spans):
                widths.append(span.stop - span.start)
                within_offsets.append(write("within", within[span, span]))
                cross_offsets.append(first_cross if position == 0 else write("cross", within[spans[position - 1], span]))
            previous = spans[-1]
            del within
    finally:
        for handle in handles.values():
            handle.close()
    stored = sum(positions.values()) * np.dtype(np.float32).itemsize
    index = {"widths": widths, "within_offsets": within_offsets, "cross_offsets": cross_offsets, "extents": extents, "stored_bytes": stored}
    (directory / _BAND_INDEX).write_text(json.dumps(index), encoding="utf-8")
    return BandStore(directory)


def moment_starts_read_all(statistics: Any, prior: Any) -> list:
    """``full_data_fit.moment_starts`` as the package ran it before Stage 0 kept its Grams' sums: every within-block
    and adjacent Gram read again and squared on the fit's device (``scale_mixture_ep.device_scope``)."""
    from sv_pgs.dual_solve import _host
    from sv_pgs.scale_mixture_ep import _DEVICE, moment_start
    from sv_pgs.tie_members import TieGroups

    xp = _DEVICE.get()
    ld = statistics.ld
    ties = TieGroups.from_tie_map(statistics.tie_map)
    weights = np.zeros(ties.group_count)
    np.add.at(weights, ties.group, np.exp(prior.log_variance_offset))
    covariate_count = statistics.covariate_rank
    fitted = statistics.covariate_target.T @ statistics.covariate_gram_pseudo_inverse @ statistics.covariate_target
    target_square = np.diag(statistics.target_gram) - np.diag(fitted)
    score_square = np.zeros(target_square.shape[0])
    column_square = np.zeros(ties.group_count)
    gram_trace = 0.0
    gram_square = 0.0
    weighted_diagonal = 0.0
    previous_columns = None
    for block_index in range(ld.block_count):
        block = ld.block(block_index)
        columns = np.asarray(block.reduced_columns, dtype=np.int64)
        gram = xp.asarray(read_block(ld, "within", block_index)).astype(xp.float64)
        score_square += np.sum(np.square(np.asarray(block.projected_score, dtype=np.float64)), axis=0)
        diagonal = _host(xp.diag(gram))
        gram_trace += float(diagonal.sum())
        weighted_diagonal += float(weights[columns] @ diagonal)
        gram *= gram
        column_square[columns] += _host(gram.sum(axis=0))
        gram_square += float(_host(gram.sum()))
        del gram
        if ld.has_adjacent(block_index):
            cross_squares = xp.asarray(read_block(ld, "cross", block_index - 1)).astype(xp.float64)
            cross_squares *= cross_squares
            column_square[previous_columns] += _host(cross_squares.sum(axis=1))
            column_square[columns] += _host(cross_squares.sum(axis=0))
            gram_square += 2.0 * float(_host(cross_squares.sum()))
            del cross_squares
        previous_columns = columns
    return [
        moment_start(
            target_square=float(target_square[target]), residual_dimension=float(statistics.sample_count - covariate_count),
            score_square=float(score_square[target]), gram_trace=gram_trace, weighted_diagonal=weighted_diagonal,
            weighted_square=float(weights @ column_square), gram_square=gram_square,
        )
        for target in range(target_square.shape[0])
    ]
