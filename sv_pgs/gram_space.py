"""The summary band: Stage 0's Grams cut to the reach of the LD, whose factor prepares a quantitative fit's solves (``band_solve``).

Stage 0 stores the Gram of the covariate-projected genotypes within each LD block and between neighbouring blocks
(``genotype_statistics.LdGramStore``). ``summary_band`` cuts them into parts as wide as the LD they show, against the LD that
unlinked pairs have by chance or by structure (``far_field_scale``). What lies beyond the band is left out of the factor only: the
products of a solve are the genotypes' own."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.column_space import column_space
from sv_pgs.memory_broker import HOST, Lease, current_broker
from sv_pgs.phase_timer import GB, timing
from sv_pgs.progress import log
from sv_pgs.store_rows import StoreRowReader


class GramBand:
    """A banded Gram read block by block on demand: R_b within each block and R_{b,b+1} between neighbours (float32), from ``store`` (a
    ``BandStore``) or Stage 0's own blocks, and the groups' squares ||x_g||^2. A block read is charged to the shared ledger, and kept
    until the ledger evicts it."""

    def __init__(self, ld: Any, sample_count: int, store: Any = None) -> None:
        self.ld = ld if store is None else store
        self.block_count = int(self.ld.block_count)
        self.starts = np.cumsum([0, *(self.ld.block_width(block) for block in range(self.block_count))], dtype=np.int64)
        # R_jj stored in float32, kept as R_jj / n in float64: n times it rounds back to the stored float32 exactly (its
        # relative error, two float64 roundings, is far below float32's half unit).
        self.squares = (np.asarray(ld.ld_diagonal(), dtype=np.float64) * sample_count).astype(np.float32).astype(np.float64)
        self._cache: dict[tuple[str, int], tuple[np.ndarray, Lease]] = {}
        self.read_bytes = 0

    def span(self, block: int) -> slice:
        return slice(int(self.starts[block]), int(self.starts[block + 1]))

    def within(self, block: int) -> np.ndarray:
        """R_b."""
        return self._block("within", block)

    def cross(self, block: int) -> np.ndarray | None:
        """R_{b,b+1} (|b| x |b+1|), or None where no Gram links the two blocks (across a chromosome's end)."""
        return self._block("cross", block) if 0 <= block < self.block_count - 1 and self.ld.has_adjacent(block + 1) else None

    def _block(self, kind: str, block: int) -> np.ndarray:
        place = (kind, block)
        if place in self._cache:
            return self._cache[place][0]
        values, lease = _charged_block(self.ld, kind, block)
        self.read_bytes += int(values.nbytes)
        if lease is not None:
            self._cache[place] = (values, lease)
            lease.keep(lambda: self._cache.pop(place, None))
        return values

    def release(self) -> None:
        self._cache.clear()


def read_block(ld: Any, kind: str, block: int) -> np.ndarray:
    """A stored Gram read from Stage 0's files (``LdGramStore.read_gram``, not mapped): "within", R_b, or "cross",
    R_{b,b+1}; its bytes charged to the current ledger for as long as the array lives."""
    return _charged_block(ld, kind, block)[0]


def _charged_block(ld: Any, kind: str, block: int) -> tuple[np.ndarray, Lease | None]:
    """``read_block``'s array and its lease, None outside a ledger's scope."""
    shape = (ld.block_width(block),) * 2 if kind == "within" else (ld.block_width(block), ld.block_width(block + 1))
    broker = current_broker()
    values = np.empty(shape, dtype=np.float32)
    lease = None
    if broker is not None:
        lease = broker.reserve(HOST, int(values.nbytes), "a Stage 0 Gram block")
        lease.release_with(values)
    if kind == "within":
        ld.read_gram(block, values)
    else:
        ld.read_adjacent(block + 1, values)
    return values, lease


_BAND_INDEX = "band.json"
_BAND_FILES = {"within": "band_within.f32", "cross": "band_cross.f32"}


class BandStore:
    """The summary band on disk: Stage 0's Grams re-cut into parts no wider than their region's LD extent, each part's
    Gram and each part's Gram with the next (``summary_band``), float32. It reads as ``LdGramStore`` does for
    ``GramBand`` (``block_width``, ``has_adjacent``, ``read_gram``, ``read_adjacent``), the parts in the reduced columns'
    order, so a ``GramBand`` over it indexes the same groups."""

    def __init__(self, directory: Path) -> None:
        from sv_pgs.genotype_statistics import read_array

        self.directory = Path(directory)
        index = json.loads((self.directory / _BAND_INDEX).read_text(encoding="utf-8"))
        self.widths = np.asarray(index["widths"], dtype=np.int64)
        self.within_offsets = np.asarray(index["within_offsets"], dtype=np.int64)
        # cross_offsets[b]: the Gram of part b - 1 against part b, or -1 where none (a chromosome's first part).
        self.cross_offsets = np.asarray(index["cross_offsets"], dtype=np.int64)
        self._read = read_array

    @property
    def block_count(self) -> int:
        return int(self.widths.shape[0])

    def block_width(self, block: int) -> int:
        return int(self.widths[block])

    def has_adjacent(self, block: int) -> bool:
        return 0 < block < self.block_count and int(self.cross_offsets[block]) >= 0

    def read_gram(self, block: int, out: np.ndarray | None = None) -> np.ndarray:
        width = self.block_width(block)
        return self._read(self.directory / _BAND_FILES["within"], int(self.within_offsets[block]), (width, width), np.dtype(np.float32), out)

    def read_adjacent(self, block: int, out: np.ndarray | None = None) -> np.ndarray:
        shape = (self.block_width(block - 1), self.block_width(block))
        return self._read(self.directory / _BAND_FILES["cross"], int(self.cross_offsets[block]), shape, np.dtype(np.float32), out)


def summary_band(ld: Any, sample_count: int, directory: Path, level: float, null_scale: float = 1.0) -> BandStore:
    """Stage 0's Grams (``ld``) cut into the summary band, written to ``directory``.

    Each Stage 0 block's LD extent is the lag beyond which its pairs' excess r^2 is within its null resolution, kappa / n with
    kappa = ``null_scale`` (``extent_from_profile`` on ``LdGramStore.lag_excess``). The block is cut into near-equal parts no wider
    than it, each kept with its own Gram and the next part's, so every pair closer than the extent is in the band. An extent is
    never capped: where LD reaches far (an inversion, admixture) the parts stay wide."""
    from sv_pgs.lag_profiles import extent_from_profile, lag_pairs

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    widths: list[int] = []
    offsets: dict[str, list[int]] = {"within": [], "cross": []}
    extents: list[tuple[int, int, int, int]] = []
    started = time.perf_counter()
    with open(directory / _BAND_FILES["within"], "wb") as within, open(directory / _BAND_FILES["cross"], "wb") as cross:
        files = {"within": within, "cross": cross}

        def keep(kind: str, gram: np.ndarray) -> None:
            offsets[kind].append(files[kind].tell() // np.dtype(np.float32).itemsize)
            files[kind].write(np.ascontiguousarray(gram))

        previous: slice | None = None
        for block in range(ld.block_count):
            width = int(ld.block_width(block))
            if width == 0:
                previous = None
                continue
            extent = int(extent_from_profile(ld.lag_excess(block), lag_pairs(width, width), int(sample_count), width, level, null_scale)) if width > 1 else 1
            parts = max(1, -(-width // extent))
            extents.append((block, width, extent, parts))
            cuts = np.linspace(0, width, parts + 1).round().astype(np.int64).tolist()
            gram = read_block(ld, "within", block)
            for part, own in enumerate(slice(*ends) for ends in zip(cuts, cuts[1:])):
                if part:
                    keep("cross", gram[previous, own])
                elif previous is not None and ld.has_adjacent(block):
                    keep("cross", read_block(ld, "cross", block - 1)[previous, own])
                else:
                    offsets["cross"].append(-1)
                keep("within", gram[own, own])
                widths.append(own.stop - own.start)
                previous = own
            del gram
        stored = within.tell() + cross.tell()
    index = {"widths": widths, "within_offsets": offsets["within"], "cross_offsets": offsets["cross"]}
    (directory / _BAND_INDEX).write_text(json.dumps(index), encoding="utf-8")
    reach = np.array([extent for _block, _width, extent, _parts in extents])
    log(
        f"summary band: {len(extents)} Stage 0 blocks re-cut into {len(widths)} parts by their LD extents against kappa {float(null_scale):.4g} / n "
        f"(median {np.median(reach):.0f}, 90% {np.quantile(reach, 0.9):.0f}, max {reach.max()} variants; blocks at their full width: "
        f"{sum(extent >= width for _block, width, extent, _parts in extents)}), {stored / 1e9:.2f} GB against Stage 0's {ld.stored_bytes / 1e9:.2f} GB, "
        f"in {time.perf_counter() - started:.0f} s"
    )
    for block, width, extent, parts in extents:
        log(f"summary band: block {block}: {width} columns, LD extent {extent}, {parts} parts")
    timing("summary_band", time.perf_counter() - started, blocks=len(extents), parts=len(widths), gb=stored / GB)
    return BandStore(directory)


def far_field_scale(
    store: Any, training_columns: I64Array, covariates: F64Array, statistics: Any, starts: I64Array, linked: np.ndarray, draw_count: int, seed: int,
    codes: Any = None,
) -> tuple[float, float, int]:
    """kappa, the mean r^2 n' of the pairs beyond the band (chance alone: 1), with its standard error and the pairs it
    is taken over, measured on the store: m reduced columns drawn at random, read on the training samples, standardized
    and projected on the covariates as Stage 0 projects its Grams, and their pairwise r^2 over the pairs no block reaches
    (``starts`` the blocks' first columns and ``linked[b]`` whether blocks b and b + 1 are neighbours: pairs in other
    blocks than a column's own and its linked neighbours'). Stage 0's blocks serve before the band is cut: the extent
    test reads its excess against this kappa (``summary_band``). Structure that the covariates leave, as in a cohort pooled
    over ancestries, puts kappa above 1. m is the least count whose chance standard error,
    2 / m for m (m - 1) / 2 pairs of chi-square(1) r^2 n', is within the fit's resolution 1 / (2K) of the scale: 4K
    columns, one read of each, never a pass over the store; none at all where ``codes``, the training codes Stage 0's pass
    kept (``training_codes.TrainingCodes``), hold them, which give the store's own codes."""
    started = time.perf_counter()
    generator = np.random.default_rng(seed)
    starts = np.asarray(starts, dtype=np.int64)
    group_count = int(starts[-1])
    count = min(group_count, 4 * int(draw_count))
    chosen = np.sort(generator.choice(group_count, size=count, replace=False))
    ties = statistics.tie_map
    kept = np.asarray(ties.kept_indices, dtype=np.int64)
    rows = np.asarray(statistics.active_rows, dtype=np.int64)[kept[chosen]]
    columns = np.asarray(training_columns, dtype=np.int64)
    read = codes.unsigned(rows) if codes is not None and codes.serves(columns) else None
    if read is None:
        read = StoreRowReader(store, columns).read(rows)
    values = np.array(read.T, dtype=np.float64, order="C")
    design = np.asarray(covariates, dtype=np.float64)
    basis = column_space(design)[0]
    values -= basis @ (basis.T @ values)
    norms = np.linalg.norm(values, axis=0)
    values = values[:, norms > 0.0] / norms[norms > 0.0]
    chosen = chosen[norms > 0.0]
    residual = float(columns.shape[0] - basis.shape[1])
    part = np.searchsorted(starts, chosen, side="right") - 1
    near = np.abs(part[:, None] - part[None, :]) <= 1
    step = part[:, None] - part[None, :]
    # Neighbouring parts reach each other only where a Gram links them (none across a chromosome's end).
    lower = np.minimum(part[:, None], part[None, :])
    links = np.concatenate([np.asarray(linked, dtype=bool), [False]])
    near &= (step == 0) | links[np.clip(lower, 0, links.shape[0] - 1)]
    upper = np.triu(~near, 1)
    squares = (values.T @ values)[upper] ** 2 * residual
    pairs = int(squares.shape[0])
    timing("far_field", time.perf_counter() - started, columns=count)
    if pairs < 2:
        return 1.0, 0.0, pairs
    return float(np.mean(squares)), float(np.std(squares) / np.sqrt(pairs)), pairs


