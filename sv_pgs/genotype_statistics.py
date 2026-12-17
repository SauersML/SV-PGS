"""What Stage 0 (``product_statistics``) keeps of the genotypes of one training set, and its files."""

from __future__ import annotations

import json
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from sv_pgs.data import TieMap
from sv_pgs.ld_partition import LdBlockBoundaries
from sv_pgs.memory_broker import begin
from sv_pgs.progress import log
from sv_pgs.tie_map import tie_map_from_representatives


class _VariantGroups(Protocol):
    group_first: NDArray[np.int64]


class DosageCodeStore(Protocol):
    """What Stage 0 reads from ``dosage_store.DosageStore``."""

    chromosomes: tuple[str, ...]
    chromosome_starts: NDArray[np.int64]
    variant_table: _VariantGroups

    @property
    def n_variants(self) -> int: ...


class DosageStoreTileSource:
    """The candidate rows of a dosage store by chromosome. Adjacent candidates with the same ``group_first`` (bubble, same-POS set,
    duplicate group or repeat locus) are never cut apart."""

    def __init__(self, store: DosageCodeStore, candidate_rows: NDArray[np.int64]) -> None:
        rows = np.asarray(candidate_rows, dtype=np.int64)
        if rows.ndim != 1 or rows.shape[0] == 0 or np.any(np.diff(rows) <= 0) or rows[0] < 0 or rows[-1] >= store.n_variants:
            raise ValueError("candidate_rows must be sorted, distinct store rows")
        chromosome_of_row = np.searchsorted(store.chromosome_starts, rows, side="right") - 1
        self._store = store
        self._rows = {
            name: rows[chromosome_of_row == index]
            for index, name in enumerate(store.chromosomes)
            if np.any(chromosome_of_row == index)
        }

    def chromosomes(self) -> list[str]:
        return list(self._rows)

    def unsplittable_groups(self, chromosome: str) -> NDArray[np.int64]:
        return np.asarray(self._store.variant_table.group_first, dtype=np.int64)[self._rows[chromosome]]

    def store_rows(self, chromosome: str) -> NDArray[np.int64]:
        return self._rows[chromosome]


@dataclass(slots=True)
class ChromosomeSummary:
    chromosome: str
    boundaries: NDArray[np.int64]
    cut_costs: NDArray[np.int64]
    forced_cuts: int
    seconds: float


@dataclass(slots=True)
class GenotypePassSummary:
    chromosomes: dict[str, ChromosomeSummary] = field(default_factory=dict)
    seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class ProjectedLdBlock:
    """One LD block of the reduced model, covariate-projected (Frisch-Waugh-Lovell).

    With ``X`` the population-sd standardized training genotypes of the block's reduced
    columns and ``C`` the covariates (intercept included):
    ``projected_gram = X^T (I - H_C) X`` (fp32), ``projected_score = X^T (I - H_C) Y`` and
    ``covariate_cross = X^T C`` (unprojected). A Stage 0 made from products (``product_statistics``) keeps no Gram: None.
    """

    chromosome: str
    reduced_columns: NDArray[np.int64]
    projected_gram: NDArray[np.float32] | None
    projected_score: NDArray[np.float64]
    covariate_cross: NDArray[np.float64]


_LD_INDEX = "ld_blocks.json"
_LD_ARRAYS = {
    "gram": ("ld_grams.f32", np.float32),
    "score": ("ld_projected_scores.f64", np.float64),
    "cross": ("ld_covariate_cross.f64", np.float64),
    "diagonal": ("ld_diagonal.f64", np.float64),
    "adjacent": ("ld_adjacent.f32", np.float32),
    # The fit's sums over each block's Grams, taken while Stage 0 holds them, so that no later step
    # reads the Grams for them: its squared Gram's column sums and squared coupling's row and column sums (the EB start, ``moment_starts``).
    "square_columns": ("ld_square_columns.f64", np.float64),
    "adjacent_square_rows": ("ld_adjacent_square_rows.f64", np.float64),
    "adjacent_square_columns": ("ld_adjacent_square_columns.f64", np.float64),
}


class LdGramStore:
    """The projected LD blocks of one fit on disk (memory-mapped, read by Stage 2).

    Block b's LD is ``block(b).projected_gram / n`` = X~_b^T X~_b / n, with
    the per-column diagonal computed once in Stage 0, and the sums the fit would otherwise read every Gram again for: each
    block's squared Grams' sums (``square_columns``, ``adjacent_square_rows``,
    ``adjacent_square_columns``, ``square_sum``, ``adjacent_square_sum``).
    """

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        index = json.loads((self.directory / _LD_INDEX).read_text(encoding="utf-8"))
        self.sample_count = int(index["sample_count"])
        self.target_count = int(index["target_count"])
        self.covariate_count = int(index["covariate_count"])
        self._blocks = index["blocks"]
        self.block_boundaries = np.asarray([0] + [int(entry["reduced_stop"]) for entry in self._blocks], dtype=np.int64)
        self._arrays = {
            name: np.memmap(self.directory / file_name, dtype=dtype, mode="r")
            for name, (file_name, dtype) in _LD_ARRAYS.items()
            if (self.directory / file_name).exists() and (self.directory / file_name).stat().st_size
        }

    @property
    def block_count(self) -> int:
        return len(self._blocks)

    @property
    def stored_bytes(self) -> int:
        return sum(array.nbytes for array in self._arrays.values())

    def block(self, block_index: int) -> ProjectedLdBlock:
        entry = self._blocks[block_index]
        width = self.block_width(block_index)

        def view(name: str, columns: int) -> NDArray:
            if width * columns == 0:
                return np.zeros((width, columns), dtype=_LD_ARRAYS[name][1])
            offset = int(entry[f"{name}_offset"])
            return np.asarray(self._arrays[name][offset : offset + width * columns]).reshape(width, columns)

        return ProjectedLdBlock(
            chromosome=entry["chromosome"],
            reduced_columns=np.arange(int(entry["reduced_start"]), int(entry["reduced_stop"]), dtype=np.int64),
            projected_gram=view("gram", width) if "gram_offset" in entry else None,
            projected_score=view("score", self.target_count),
            covariate_cross=view("cross", self.covariate_count),
        )

    def adjacent_block(self, block_index: int) -> NDArray[np.float32] | None:
        """``X~_{b-1}^T X~_b`` (float32) between block ``b`` and its chromosome's previous block, in
        the units of ``projected_gram``; None for a chromosome's first block."""
        if not self.has_adjacent(block_index):
            return None
        rows, columns = self.block_width(block_index - 1), self.block_width(block_index)
        if rows * columns == 0:
            return np.zeros((rows, columns), dtype=np.float32)
        offset = int(self._blocks[block_index]["adjacent_offset"])
        return np.asarray(self._arrays["adjacent"][offset : offset + rows * columns]).reshape(rows, columns)

    def block_width(self, block_index: int) -> int:
        entry = self._blocks[block_index]
        return int(entry["reduced_stop"]) - int(entry["reduced_start"])

    def has_adjacent(self, block_index: int) -> bool:
        """Whether block ``block_index`` has a stored Gram with its predecessor (not a chromosome's first block, and none where
        Stage 0 kept no Gram)."""
        return "adjacent_offset" in self._blocks[block_index] and not self.starts_chromosome(block_index)

    def starts_chromosome(self, block_index: int) -> bool:
        return block_index == 0 or self._blocks[block_index - 1]["chromosome"] != self._blocks[block_index]["chromosome"]

    def square_columns(self, block_index: int) -> NDArray[np.float64]:
        """sum_i G_ij^2 for each column j of block ``block_index``'s stored float32 Gram G, squared and summed in
        float64 (``full_data_fit.moment_starts``); from products alone, its estimate over every record i (``product_statistics``)."""
        return self._vector("square_columns", block_index, self.block_width(block_index))

    def square_sum(self, block_index: int) -> float:
        """sum_ij G_ij^2 over block ``block_index``'s stored float32 Gram, in float64."""
        return float(self._blocks[block_index]["square_sum"])

    def adjacent_square_rows(self, block_index: int) -> NDArray[np.float64]:
        """The row sums of ``adjacent_block(block_index)`` squared in float64: one per column of the previous block."""
        return self._vector("adjacent_square_rows", block_index, self.block_width(block_index - 1))

    def adjacent_square_columns(self, block_index: int) -> NDArray[np.float64]:
        """The column sums of ``adjacent_block(block_index)`` squared in float64: one per column of this block."""
        return self._vector("adjacent_square_columns", block_index, self.block_width(block_index))

    def adjacent_square_sum(self, block_index: int) -> float:
        """The sum of ``adjacent_block(block_index)`` squared in float64."""
        return float(self._blocks[block_index]["adjacent_square_sum"])

    def _vector(self, name: str, block_index: int, length: int) -> NDArray[np.float64]:
        if length == 0:
            return np.zeros(0, dtype=np.float64)
        if name not in self._arrays:
            raise ValueError(f"{self.directory} has no {_LD_ARRAYS[name][0]}: its Stage 0 kept no sums for the fit; run Stage 0 again")
        offset = int(self._blocks[block_index][f"{name}_offset"])
        return np.array(self._arrays[name][offset : offset + length], dtype=np.float64)

    def ld_diagonal(self) -> NDArray[np.float64]:
        """``R_jj`` for every reduced column, in reduced order."""
        return np.concatenate([self._vector("diagonal", block, self.block_width(block)) for block in range(self.block_count)])


class _LdGramWriter:
    """Appends projected blocks as they arrive from any device, on its own thread so the disk
    overlaps the devices; the index is written in store order.

    One block is in flight: ``append`` waits until the previous block is written. The writer still
    overlaps the next block's computation, so the pass takes max(compute, write) per block, and a
    deeper queue would only hold more blocks' arrays in host memory (``host_buffer_bytes`` counts one).
    """

    def __init__(self, directory: Path, sample_count: int, target_count: int, covariate_count: int) -> None:
        self.directory = Path(directory)
        self._sample_count = sample_count
        self.directory.mkdir(parents=True, exist_ok=True)
        self._files = {name: open(self.directory / file_name, "wb") for name, (file_name, _) in _LD_ARRAYS.items()}
        self._offsets = {name: 0 for name in _LD_ARRAYS}
        self._target_count = target_count
        self._covariate_count = covariate_count
        self._lock = threading.Lock()
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stage0-ld-writer")
        self._writing: Future[None] | None = None
        self.entries: dict[tuple[str, int], dict[str, Any]] = {}

    def append(self, chromosome: str, start: int, arrays: dict[str, NDArray], sums: dict[str, float]) -> None:
        """Queue one block (the arrays must stay unchanged until written) and its scalar sums, which its index entry
        holds."""
        with self._lock:
            if self._writing is not None:
                self._writing.result()
            self._writing = begin(self._writer, self._write, chromosome, start, arrays, sums)

    def _write(self, chromosome: str, start: int, arrays: dict[str, NDArray], sums: dict[str, float]) -> None:
        entry: dict[str, Any] = {"chromosome": chromosome, **sums}
        for name, values in arrays.items():
            entry[f"{name}_offset"] = self._offsets[name]
            # Written through its own buffer: memoryview.cast refuses the zero in the shape of a block with no active row.
            self._files[name].write(np.ascontiguousarray(values, dtype=_LD_ARRAYS[name][1]))
            self._offsets[name] += int(values.size)
        self.entries[(chromosome, start)] = entry

    def finish(self, ordered_blocks: list[tuple[str, int, int, int]]) -> LdGramStore:
        """Write the index for ``(chromosome, start, reduced_start, reduced_stop)`` in store order."""
        if self._writing is not None:
            self._writing.result()
        self._writer.shutdown()
        for handle in self._files.values():
            handle.close()
        blocks = []
        for chromosome, start, reduced_start, reduced_stop in ordered_blocks:
            entry = dict(self.entries[(chromosome, start)])
            entry.update(reduced_start=reduced_start, reduced_stop=reduced_stop)
            blocks.append(entry)
        index = {
            "sample_count": self._sample_count,
            "target_count": self._target_count,
            "covariate_count": self._covariate_count,
            "blocks": blocks,
        }
        (self.directory / _LD_INDEX).write_text(json.dumps(index), encoding="utf-8")
        return LdGramStore(self.directory)


@dataclass(frozen=True, slots=True)
class GenotypeSufficientStatistics:
    """Everything the fast path needs from the genotypes of one training set (reduced space)."""

    sample_count: int
    active_rows: NDArray[np.int64]
    means: NDArray[np.float64]
    scales: NDArray[np.float64]
    tie_map: TieMap
    block_of_reduced: NDArray[np.int32]
    covariate_gram: NDArray[np.float64]
    covariate_gram_pseudo_inverse: NDArray[np.float64]
    covariate_rank: int
    covariate_target: NDArray[np.float64]
    target_gram: NDArray[np.float64]
    ld: LdGramStore
    boundaries: LdBlockBoundaries


STATISTICS = "statistics.npz"


def save_statistics(directory: Path, statistics: GenotypeSufficientStatistics) -> None:
    """Stage 0's arrays beside its LD files (``directory``/ld): every field with its stored dtype and exact values, the
    tie map as its three arrays and the boundaries' cut costs per chromosome, never a pickle."""
    ties, boundaries = statistics.tie_map, statistics.boundaries
    arrays = {name: np.asarray(getattr(statistics, name)) for name in _names(statistics) if name not in ("ld", "tie_map", "boundaries")}
    arrays.update(tie_kept=ties.kept_indices, tie_reduced=ties.original_to_reduced, tie_signs=ties.signs)
    arrays.update({f"boundary_{name}": np.asarray(getattr(boundaries, name)) for name in _names(boundaries) if name != "cut_costs"})
    names = sorted(boundaries.cut_costs)
    arrays["cut_names"] = np.array(names, dtype=np.str_)
    arrays.update({f"cut{index}": np.asarray(boundaries.cut_costs[name]) for index, name in enumerate(names)})
    np.savez(directory / STATISTICS, **arrays)


def load_statistics(directory: Path) -> GenotypeSufficientStatistics:
    """The statistics ``save_statistics`` wrote in ``directory``, its LD store opened from ``directory``/ld."""
    with np.load(directory / STATISTICS, allow_pickle=False) as saved:
        arrays: dict[str, Any] = {name: np.array(saved[name]) for name in saved.files}
    for name in ("sample_count", "covariate_rank", "boundary_block_cap", "boundary_forced_cuts"):
        arrays[name] = int(arrays[name])
    ties = TieMap(arrays.pop("tie_kept"), arrays.pop("tie_reduced"), arrays.pop("tie_signs"))
    boundary = {
        "cut_costs": {str(name): arrays.pop(f"cut{index}") for index, name in enumerate(arrays.pop("cut_names"))},
        "chromosomes": tuple(str(name) for name in arrays.pop("boundary_chromosomes")),
    }
    boundary.update({name.removeprefix("boundary_"): arrays.pop(name) for name in list(arrays) if name.startswith("boundary_")})
    return GenotypeSufficientStatistics(**arrays, tie_map=ties, boundaries=LdBlockBoundaries(**boundary), ld=LdGramStore(directory / "ld"))


def _names(record: Any) -> list[str]:
    return [each.name for each in fields(record)]


@dataclass(frozen=True, slots=True)
class _BlockSummary:
    """Host results of one block: per streamed row, and ties among its active rows."""

    active: NDArray[np.bool_]
    means: NDArray[np.float64]
    scales: NDArray[np.float64]
    representative: NDArray[np.int64]
    sign: NDArray[np.float32]
    reduced_count: int


def _assemble_statistics(
    source: DosageStoreTileSource,
    summary: GenotypePassSummary,
    summaries: dict[tuple[str, int], tuple[int, _BlockSummary]],
    writer: _LdGramWriter,
    sample_count: int,
    block_cap: int,
    covariate_gram: NDArray[np.float64],
    covariate_gram_pseudo_inverse: NDArray[np.float64],
    covariate_rank: int,
    covariate_target: NDArray[np.float64],
    target_gram: NDArray[np.float64],
) -> GenotypeSufficientStatistics:
    """Put the per-block results in store order and index the reduced space."""
    chromosomes = tuple(source.chromosomes())
    active_rows, means, scales = [], [], []
    representatives: list[NDArray[np.int64]] = []
    signs: list[NDArray[np.float32]] = []
    ordered_blocks, block_of_reduced = [], []
    block_chromosomes, block_starts, block_stops = [], [], []
    active_cursor = reduced_cursor = 0
    for chromosome_index, chromosome in enumerate(chromosomes):
        store_rows = np.asarray(source.store_rows(chromosome), dtype=np.int64)
        boundaries = summary.chromosomes[chromosome].boundaries
        for start, stop in zip(boundaries[:-1].tolist(), boundaries[1:].tolist()):
            _, block_summary = summaries[(chromosome, start)]
            local_active = np.flatnonzero(block_summary.active)
            active_rows.append(store_rows[start + local_active])
            means.append(block_summary.means[local_active])
            scales.append(block_summary.scales[local_active])
            representatives.append(active_cursor + block_summary.representative)
            signs.append(block_summary.sign)
            ordered_blocks.append((chromosome, start, reduced_cursor, reduced_cursor + block_summary.reduced_count))
            block_of_reduced.append(np.full(block_summary.reduced_count, len(ordered_blocks) - 1, dtype=np.int32))
            block_chromosomes.append(chromosome_index)
            block_starts.append(int(store_rows[start]))
            block_stops.append(int(store_rows[stop - 1]) + 1)
            active_cursor += local_active.shape[0]
            reduced_cursor += block_summary.reduced_count
    tie_map = tie_map_from_representatives(np.concatenate(representatives), np.concatenate(signs))
    boundaries = LdBlockBoundaries(
        block_cap=block_cap,
        chromosomes=chromosomes,
        block_chromosomes=np.asarray(block_chromosomes, dtype=np.int32),
        block_starts=np.asarray(block_starts, dtype=np.int64),
        block_stops=np.asarray(block_stops, dtype=np.int64),
        cut_costs={name: item.cut_costs for name, item in summary.chromosomes.items()},
        forced_cuts=sum(item.forced_cuts for item in summary.chromosomes.values()),
    )
    ld = writer.finish(ordered_blocks)
    log(
        f"stage0: {active_cursor:,} active variants, {reduced_cursor:,} reduced columns in "
        f"{len(ordered_blocks):,} LD blocks ({boundaries.forced_cuts} forced cuts); pass {summary.seconds:.1f}s, "
        f"LD store {ld.stored_bytes / 1e9:.2f} GB"
    )
    return GenotypeSufficientStatistics(
        sample_count=sample_count,
        active_rows=np.concatenate(active_rows),
        means=np.concatenate(means),
        scales=np.concatenate(scales),
        tie_map=tie_map,
        block_of_reduced=np.concatenate(block_of_reduced),
        covariate_gram=covariate_gram,
        covariate_gram_pseudo_inverse=covariate_gram_pseudo_inverse,
        covariate_rank=covariate_rank,
        covariate_target=covariate_target,
        target_gram=target_gram,
        ld=ld,
        boundaries=boundaries,
    )
