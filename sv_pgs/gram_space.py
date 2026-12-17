"""Stage 0's banded Gram: G = Xp'Xp within each LD block, R_b, and between genome-adjacent ones, R_{b,b+1}, float32.

It preconditions the curvature's solves of quantitative models (``band_solve``) where a pass over it is cheaper than one over the
genotypes (``pass_costs``). The summary band (``summary_band``) is the same Grams re-cut into parts no wider than their region's LD.

LD beyond the band does not vanish: an unlinked pair has r^2 of mean 1 / n. ``far_field_scale`` measures what the store's has.

Blocks are read one at a time, never mapped whole, each charged to the shared ledger (``memory_broker``) while it lives, and kept
only as long as the ledger has room."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.column_space import column_space
from sv_pgs.host_kernels import promoted_product
from sv_pgs.memory_broker import HOST, Lease, current_broker, device_pool, grantable, transient_device_arrays
from sv_pgs.phase_timer import GB, timing
from sv_pgs.progress import log
from sv_pgs.store_rows import StoreRowReader

_FLOAT_BYTES = np.dtype(np.float64).itemsize


class GramBand:
    """Stage 0's banded Gram, read block by block on demand: R_b within each block and R_{b,b+1} between genome-adjacent
    blocks (float32, as stored) and the groups' squares ||x_g||^2 (R's diagonal, float32-exact).

    ``working_bytes`` sizes the float64 row chunks a stored block is promoted in for a product. Each block read is
    charged to the shared ledger once, for as long as its array lives, and kept on the host for later passes until the ledger evicts
    it; where the fit runs on a device, also there, if the ledger admits it."""

    def __init__(self, statistics: Any, working_bytes: int, store: Any = None) -> None:
        # The Grams from ``store`` where given (a ``BandStore``: the summary band's parts, in the reduced columns' order),
        # else Stage 0's own blocks; the squares are Stage 0's either way.
        ld = statistics.ld
        grams = ld if store is None else store
        self.ld = grams
        self.block_count = int(grams.block_count)
        widths = np.array([grams.block_width(block) for block in range(self.block_count)], dtype=np.int64)
        self.starts = np.concatenate([[0], np.cumsum(widths)]).astype(np.int64)
        self.group_count = int(self.starts[-1])
        # linked[b]: a stored Gram between block b and block b + 1 (none across a chromosome's end).
        self.linked = np.array([grams.has_adjacent(block + 1) for block in range(self.block_count - 1)], dtype=bool)
        self.sample_count = int(statistics.sample_count)
        self.working_bytes = int(working_bytes)
        # R_jj stored in float32, kept as R_jj / n in float64: n times it rounds back to the stored float32 exactly (its
        # relative error, two float64 roundings, is far below float32's half unit).
        self.squares = (np.asarray(ld.ld_diagonal(), dtype=np.float64) * statistics.sample_count).astype(np.float32).astype(np.float64)
        self.band_width = max(
            (int(widths[block]) + (int(widths[block - 1]) if block and self.linked[block - 1] else 0)
             + (int(widths[block + 1]) if block + 1 < self.block_count and self.linked[block] else 0)
             for block in range(self.block_count)), default=0,
        )
        self._broker = current_broker()
        self._cache: dict[tuple, tuple[Any, Any]] = {}
        self.read_bytes = 0

    # blocks

    def span(self, block: int) -> slice:
        return slice(int(self.starts[block]), int(self.starts[block + 1]))

    def within(self, block: int, array_module: Any = np) -> Any:
        """R_b (float32) on ``array_module``."""
        return self._block(("within", block), array_module)

    def cross(self, block: int, array_module: Any = np) -> Any:
        """R_{b,b+1} (float32, |b| x |b+1|) on ``array_module``, or None where no Gram links the two blocks."""
        if block < 0 or block + 1 >= self.block_count or not self.linked[block]:
            return None
        return self._block(("cross", block), array_module)

    def _read(self, key: tuple) -> np.ndarray:
        values, lease = _charged_block(self.ld, *key)
        self.read_bytes += int(values.nbytes)
        if lease is not None:
            # Kept on the host as well where the fit runs on a device: a block the device cannot hold is then uploaded
            # from memory at the next pass, not read from the disk again.
            place = (key, "host")
            self._cache[place] = (values, None)
            lease.keep(lambda: self._cache.pop(place, None))
        return values

    def _block(self, key: tuple, array_module: Any) -> Any:
        on_device = array_module is not np
        place = (key, "device" if on_device else "host")
        held = self._cache.get(place)
        if held is not None:
            return held[0]
        host = self._cache.get((key, "host"))
        values = host[0] if host is not None else self._read(key)
        if not on_device:
            return values
        device = array_module.asarray(values)
        pool = device_pool(int(array_module.cuda.runtime.getDevice()))
        if self._broker is not None and pool in self._broker.meters:
            self._keep(place, device, pool)
        return device

    def _keep(self, place: tuple, device: Any, pool: str) -> None:
        lease = self._broker.admit(pool, int(device.nbytes), "a cached Stage 0 Gram block", lambda: self._cache.pop(place, None), allocated=True)
        if lease is not None:
            self._cache[place] = (device, lease)

    def release(self) -> None:
        for _values, lease in self._cache.values():
            if lease is not None:
                lease.release()
        self._cache.clear()

    # products

    def _times(self, matrix: Any, values: Any, xp: Any, transposed: bool = False) -> Any:
        """matrix @ values (or matrix' @ values) in float64, the stored float32 promoted a row chunk at a time."""
        if xp is np:
            return promoted_product(matrix, values, transposed)
        rows, columns = int(matrix.shape[0]), int(matrix.shape[1])
        out = xp.zeros((columns if transposed else rows,) + tuple(values.shape[1:]))
        # As many rows as the fit's working set and the device hold in float64.
        step = max(1, grantable(xp, self.working_bytes) // max(1, _FLOAT_BYTES * columns))
        for first in range(0, rows, step):
            last = min(first + step, rows)
            # The promoted rows are transient: reserved on their own and returned when freed.
            with transient_device_arrays(xp):
                chunk = xp.asarray(matrix[first:last], dtype=xp.float64)
            if transposed:
                out += chunk.T @ values[first:last]
            else:
                out[first:last] = chunk @ values
            del chunk
        return out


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


def pass_costs(band: GramBand, source: Any, array_module: Any) -> tuple[float, float]:
    """Seconds per pass over the design in sample space (the store's codes: ``dual_solve``'s tiles) and in Gram space
    (the band), each measured on the first LD block and scaled to every block: its read by the bytes (n x |b| codes;
    |b| (|b| + |b+1|) float32 Grams) and its products by the work (n |b|; |b| (|b| + 2 |b+1|)).
    The samples' read counts only where the devices cannot hold the codes (``holds_codes``): a held set is read from the
    store once, and every later pass is its products alone."""
    xp = array_module

    def synchronized() -> float:
        if xp is not np:
            xp.cuda.Stream.null.synchronize()
        return time.perf_counter()

    own = band.span(0)
    width = own.stop - own.start
    following = band.cross(0, np) is not None
    started = synchronized()
    within = band.within(0, xp)
    cross = band.cross(0, xp)
    gram_read = synchronized() - started
    values = xp.ones((band.group_count, 1))

    def gram_products() -> None:
        band._times(within, values[own], xp)
        if cross is not None:
            later = band.span(1)
            band._times(cross, values[later], xp)
            band._times(cross, values[own], xp, transposed=True)

    gram_products()
    started = synchronized()
    gram_products()
    gram_compute = synchronized() - started
    widths = np.diff(band.starts)
    next_widths = np.concatenate([widths[1:], [0]]) * np.concatenate([band.linked, [False]])
    read_total = float(np.sum(widths * (widths + next_widths)))
    work_total = float(np.sum(widths * (widths + 2 * next_widths)))
    first_next = float(next_widths[0]) if following else 0.0
    gram_seconds = gram_read * read_total / (width * (width + first_next)) + gram_compute * work_total / (width * (width + 2.0 * first_next))
    del within, cross

    blocks = iter(source.blocks())
    started = synchronized()
    start, stop, tile = next(blocks)
    sample_read = synchronized() - started
    left = xp.ones((int(source.sample_count), 1))
    right = xp.ones((stop - start, 1))
    tile.rmatmat(left)
    tile.matmat(right)
    started = synchronized()
    tile.rmatmat(left)
    tile.matmat(right)
    sample_compute = synchronized() - started
    held = bool(source.holds_codes())
    close = getattr(blocks, "close", None)
    if close is not None:
        close()
    sample_seconds = ((0.0 if held else sample_read) + sample_compute) * float(band.group_count) / float(stop - start)
    return sample_seconds, gram_seconds


_BAND_INDEX = "band.json"
_BAND_FILES = {"within": "band_within.f32", "cross": "band_cross.f32"}


class BandStore:
    """The summary band on disk: Stage 0's Grams re-cut into parts no wider than their region's LD extent, each part's
    Gram and each part's Gram with the next (``summary_band``), float32. It reads as ``LdGramStore`` does for
    ``GramBand`` (``block_width``, ``has_adjacent``, ``read_gram``, ``read_adjacent``), the parts in the reduced columns'
    order, so a ``GramBand`` over it indexes the same groups.

    Its index lays out every part at once, and each Stage 0 block's parts are written when first needed: ``complete``
    writes every one not yet written, and a read of a part not yet written writes its Stage 0 block's parts first, from
    ``ld`` (Stage 0's ``LdGramStore``); without it, such a read is refused rather than served from the file's unwritten
    zeros. The index on disk says which blocks are written, so a store opened from it again knows."""

    def __init__(self, directory: Path, ld: Any = None) -> None:
        from sv_pgs.genotype_statistics import read_array

        self.directory = Path(directory)
        index = json.loads((self.directory / _BAND_INDEX).read_text(encoding="utf-8"))
        self._index = index
        self.widths = np.asarray(index["widths"], dtype=np.int64)
        self.within_offsets = np.asarray(index["within_offsets"], dtype=np.int64)
        # cross_offsets[b]: the Gram of part b - 1 against part b, or -1 where none (a chromosome's first part).
        self.cross_offsets = np.asarray(index["cross_offsets"], dtype=np.int64)
        self.extents = index["extents"]
        self.stored_bytes = int(index["stored_bytes"])
        self._read = read_array
        self._ld = ld
        # pieces[k]: one Stage 0 block's writes, each (file, offset, source, rows, columns), the source "within" (the
        # block's Gram) or "adjacent" (its Gram with the previous block), rows and columns [start, stop) within it.
        self._pieces = index.get("pieces", [])
        self._unwritten = set(int(piece) for piece in index.get("unwritten", []))
        # owner[b]: the piece that writes part b's Gram and its Gram with part b - 1.
        self._owner = np.repeat(np.arange(len(self._pieces), dtype=np.int64), [int(piece["parts"]) for piece in self._pieces])
        self._writing = threading.Lock()

    @property
    def block_count(self) -> int:
        return int(self.widths.shape[0])

    def block_width(self, block: int) -> int:
        return int(self.widths[block])

    def has_adjacent(self, block: int) -> bool:
        return 0 < block < self.block_count and int(self.cross_offsets[block]) >= 0

    def read_gram(self, block: int, out: np.ndarray | None = None) -> np.ndarray:
        self._written(block)
        width = self.block_width(block)
        return self._read(self.directory / _BAND_FILES["within"], int(self.within_offsets[block]), (width, width), np.dtype(np.float32), out)

    def read_adjacent(self, block: int, out: np.ndarray | None = None) -> np.ndarray:
        self._written(block)
        shape = (self.block_width(block - 1), self.block_width(block))
        return self._read(self.directory / _BAND_FILES["cross"], int(self.cross_offsets[block]), shape, np.dtype(np.float32), out)

    @property
    def written_bytes(self) -> int:
        """The bytes of the parts written so far."""
        return sum(int(piece["bytes"]) for number, piece in enumerate(self._pieces) if number not in self._unwritten) if self._pieces else self.stored_bytes

    def complete(self) -> None:
        """Write every Stage 0 block's parts not yet written (one read of those blocks' Grams)."""
        if not self._unwritten:
            return
        started = time.perf_counter()
        pending = sorted(self._unwritten)
        for piece in pending:
            self._write_piece(piece)
        written = sum(int(self._pieces[piece]["bytes"]) for piece in pending)
        log(f"summary band: wrote the parts of {len(pending)} more Stage 0 blocks, {written / 1e9:.2f} GB, in {time.perf_counter() - started:.0f} s")

    def _written(self, block: int) -> None:
        if self._unwritten:
            piece = int(self._owner[block])
            if piece in self._unwritten:
                self._write_piece(piece)

    def _write_piece(self, number: int) -> None:
        with self._writing:
            if number not in self._unwritten:
                return
            if self._ld is None:
                raise RuntimeError(f"the summary band at {self.directory} has not written Stage 0 block {self._pieces[number]['block']}'s parts, and was opened without Stage 0's Grams to write them from")
            piece = self._pieces[number]
            block = int(piece["block"])
            grams = {"within": read_block(self._ld, "within", block)}
            if any(source == "adjacent" for _file, _offset, source, _rows, _columns in piece["writes"]):
                grams["adjacent"] = read_block(self._ld, "cross", block - 1)
            for file, offset, source, rows, columns in piece["writes"]:
                values = np.ascontiguousarray(grams[source][rows[0] : rows[1], columns[0] : columns[1]], dtype=np.float32)
                with open(self.directory / _BAND_FILES[file], "r+b") as handle:
                    handle.seek(int(offset) * np.dtype(np.float32).itemsize)
                    handle.write(values)
            del grams
            self._unwritten.discard(number)
            self._index["unwritten"] = sorted(self._unwritten)
            _write_index(self.directory, self._index)


def _write_index(directory: Path, index: dict) -> None:
    """The band's index, replaced whole (a reader never sees half of one)."""
    staged = directory / f"{_BAND_INDEX}.partial"
    staged.write_text(json.dumps(index), encoding="utf-8")
    os.replace(staged, directory / _BAND_INDEX)


def summary_band(ld: Any, sample_count: int, directory: Path, level: float, null_scale: float = 1.0) -> BandStore:
    """Stage 0's Grams (``ld``, an ``LdGramStore``) as the summary band: each Stage 0 block's LD extent read from its
    own lag profile (``LdGramStore.lag_excess``, summed by Stage 0 from the block's
    Gram; ``extent_from_profile``: the whole tail's test within the block, the lag beyond which its pairs'
    excess r^2 is within its null resolution), the block cut into near-equal consecutive parts no wider than it, and
    each part's Gram with itself and with the next part (across a block's end from Stage 0's adjacent Gram; none
    across a chromosome's end). Every pair closer than its block's extent is then within one part or two neighbouring
    ones, so the band holds the LD the data show and 2 p w float32 entries in place of Stage 0's sum of squared block
    widths. An extent is never capped: a region whose LD reaches far (admixture's local-ancestry tracts, an inversion)
    keeps its wide parts, and each block's extent is logged. ``null_scale`` is kappa, the unlinked pairs' measured
    mean r^2 n (``far_field_scale``): each extent is read against kappa / n (``extent_from_profile``). In a cohort pooled
    over ancestries kappa exceeds 1, and extents read against 1 / n would reach every block's edge.

    The parts are laid out here, every one's place in its file, and only the Stage 0 blocks that hold the first two
    parts are written, which ``pass_costs`` reads to price a pass over the band; ``BandStore.complete`` writes the
    rest once the curvature takes the band, so a fit whose solves take none never copies it."""
    from sv_pgs.lag_profiles import extent_from_profile, lag_pairs

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    itemsize = np.dtype(np.float32).itemsize
    widths: list[int] = []
    within_offsets: list[int] = []
    cross_offsets: list[int] = []
    extents: list[dict] = []
    pieces: list[dict] = []
    positions = {"within": 0, "cross": 0}
    started = time.perf_counter()

    def place(name: str, rows: tuple[int, int], columns: tuple[int, int]) -> int:
        offset = positions[name]
        positions[name] += (rows[1] - rows[0]) * (columns[1] - columns[0])
        return offset

    previous: tuple[int, int] | None = None
    for block in range(ld.block_count):
        width = int(ld.block_width(block))
        if width == 0:
            previous = None
            continue
        extent = int(extent_from_profile(ld.lag_excess(block), lag_pairs(width, width), int(sample_count), width, level, null_scale)) if width > 1 else 1
        parts = max(1, -(-width // extent))
        cuts = np.linspace(0, width, parts + 1).round().astype(np.int64)
        spans = [(int(cuts[part]), int(cuts[part + 1])) for part in range(parts)]
        extents.append({"block": block, "width": width, "extent": extent, "parts": parts})
        writes: list[tuple[str, int, str, tuple[int, int], tuple[int, int]]] = []
        first_cross = -1
        if previous is not None and ld.has_adjacent(block):
            first_cross = place("cross", previous, spans[0])
            writes.append(("cross", first_cross, "adjacent", previous, spans[0]))
        for position, span in enumerate(spans):
            widths.append(span[1] - span[0])
            within_offsets.append(place("within", span, span))
            writes.append(("within", within_offsets[-1], "within", span, span))
            if position == 0:
                cross_offsets.append(first_cross)
            else:
                cross_offsets.append(place("cross", spans[position - 1], span))
                writes.append(("cross", cross_offsets[-1], "within", spans[position - 1], span))
        written = sum((rows[1] - rows[0]) * (columns[1] - columns[0]) for _file, _offset, _source, rows, columns in writes) * itemsize
        pieces.append({"block": block, "parts": parts, "bytes": written, "writes": writes})
        previous = spans[-1]
    for name, file_name in _BAND_FILES.items():
        with open(directory / file_name, "wb") as handle:
            handle.truncate(positions[name] * itemsize)
    stored = sum(positions.values()) * itemsize
    index = {
        "widths": widths, "within_offsets": within_offsets, "cross_offsets": cross_offsets, "extents": extents, "stored_bytes": stored,
        "pieces": pieces, "unwritten": list(range(len(pieces))),
    }
    _write_index(directory, index)
    band = BandStore(directory, ld)
    # What pass_costs reads: part 0's Gram and part 1's Gram with it.
    for part in range(min(2, band.block_count)):
        band._written(part)
    values = np.array([entry["extent"] for entry in extents])
    log(
        f"summary band: {len(extents)} Stage 0 blocks re-cut into {len(widths)} parts by their LD extents against kappa {float(null_scale):.4g} / n "
        f"(median {np.median(values):.0f}, "
        f"90% {np.quantile(values, 0.9):.0f}, max {values.max()} variants; blocks at their full width: "
        f"{sum(entry['extent'] >= entry['width'] for entry in extents)}), {stored / 1e9:.2f} GB against Stage 0's {ld.stored_bytes / 1e9:.2f} GB, "
        f"{band.written_bytes / 1e9:.2f} GB of it written for the route's pricing, in {time.perf_counter() - started:.0f} s"
    )
    for entry in extents:
        log(f"summary band: block {entry['block']}: {entry['width']} columns, LD extent {entry['extent']}, {entry['parts']} parts")
    timing("summary_band", time.perf_counter() - started, blocks=len(extents), parts=len(widths), gb=stored / GB)
    return band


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


