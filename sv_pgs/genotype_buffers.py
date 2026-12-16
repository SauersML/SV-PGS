"""Device buffers of the Stage 0 genotype pass: exact integer genotype products on a CPU or a GPU.

A buffer holds ``s = code - 127`` (``code`` = round(127 DS) in 0..254) as int8, one variant
per row, with the samples in a ``SampleLayout``. Its products are exact integers:

* CUDA: cuBLAS ``gemmEx`` with int8 inputs and int32 accumulation (IMMA tensor cores on
  sm_75 and newer, DP4A on sm_70) over at most ``INT32_EXACT_ROWS`` samples per call;
  longer sample ranges are split and summed in int64.
* Host: float32 GEMMs over sample chunks of at most ``FLOAT32_EXACT_ROWS`` columns, whose
  every partial sum is an integer below 2^24 whatever the BLAS blocking; chunk results
  accumulate in fp64 (exact below 2^53). Float32 operands are stored chunk-major
  (``[chunk, variant, sample]``) so every GEMM operand is contiguous and never copied.
  Independent output panels run on a thread pool of single-threaded BLAS workers, so the
  summation order never depends on the threads.

The pair weights that choose LD-block boundaries are ``ld_partition.fixed_point_pair_weights``
on the host and one CUDA kernel taking the same correctly rounded steps on the device, so both
choose the same blocks. CuPy is passed in by the caller (``compute_budget._try_import_cupy``); this
module never imports it.
"""

from __future__ import annotations

import contextlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Callable, Iterator

import numpy as np
from numpy.typing import NDArray
from threadpoolctl import ThreadpoolController

from sv_pgs.dosage_store import MAXIMUM_CODE
from sv_pgs.ld_partition import PAIR_WEIGHT_SCALE, fixed_point_pair_weights

SIGNED_CODE_OFFSET = 127
"""``s = code - SIGNED_CODE_OFFSET`` lies in [-127, 127] for every stored code."""

INT32_EXACT_ROWS = int(np.iinfo(np.int32).max) // (SIGNED_CODE_OFFSET * SIGNED_CODE_OFFSET)
"""Largest sample count whose int32 sum of ``s_i s_j`` cannot overflow (133,144)."""

FLOAT32_EXACT_ROWS = 2 ** (np.finfo(np.float32).nmant + 1) // (SIGNED_CODE_OFFSET * SIGNED_CODE_OFFSET)
"""Largest sample count whose float32 sum of ``s_i s_j`` stays an exact integer in any order (1,040)."""

LAYOUT_ALIGNMENT = 64
"""Column alignment of the profile samples and of the others: int8 tensor-core operands need aligned rows."""

PROFILE_SAMPLE_TARGET = 16384
"""Size of the cut-cost profile subsample. A cut cost ``C`` (a sum of squared correlations)
has relative standard error about ``2 / sqrt(C n)``: below 1.6% for ``C >= 1`` here."""

_ROW_ALIGNMENT = 16
_STAGING_BUFFERS = 2
_HOST_SAMPLE_CHUNK = 1 << (FLOAT32_EXACT_ROWS.bit_length() - 1)
_HOST_PANEL = 512
_HOST_CROSS_ROWS = 64
_CROSS_SAMPLE_CHUNK = 8192
_CUDA_SAMPLE_CHUNK = INT32_EXACT_ROWS // LAYOUT_ALIGNMENT * LAYOUT_ALIGNMENT
_CUDA_GRAM_PANEL = 512


@dataclass(frozen=True, slots=True)
class SampleLayout:
    """Buffer columns: the pass's samples, the profile's first, both runs padded to ``LAYOUT_ALIGNMENT``.

    ``source_columns[k]`` is the store column behind buffer column ``k`` (``-1``: a zero pad column, which adds nothing to
    any product). The profile samples are every ``stride``-th sample in store order."""

    source_columns: NDArray[np.int64]
    sample_count: int
    profile_count: int
    store_width: int

    @property
    def width(self) -> int:
        return int(self.source_columns.shape[0])

    @property
    def profile_width(self) -> int:
        return _aligned(self.profile_count)

    @property
    def gram_dtype(self) -> np.dtype:
        """int32 when a Gram is exact in it (at most ``INT32_EXACT_ROWS`` samples), else int64."""
        return np.dtype(np.int32 if self.sample_count <= INT32_EXACT_ROWS else np.int64)


def _aligned(count: int) -> int:
    return -(-count // LAYOUT_ALIGNMENT) * LAYOUT_ALIGNMENT


def _aligned_rows(count: int) -> int:
    return -(-count // _ROW_ALIGNMENT) * _ROW_ALIGNMENT


def build_sample_layout(columns: NDArray[np.int64], store_width: int, profile_target: int = PROFILE_SAMPLE_TARGET) -> SampleLayout:
    """Lay out the store's ``columns`` (sorted, distinct); a pass reads no other sample."""
    kept = np.asarray(columns, dtype=np.int64)
    if kept.ndim != 1 or kept.shape[0] < 3:
        raise ValueError("Stage 0 needs at least three samples")
    if kept[0] < 0 or kept[-1] >= store_width or np.any(np.diff(kept) <= 0):
        raise ValueError("Stage 0's samples must be sorted, distinct store columns")
    is_profile = np.zeros(kept.shape[0], dtype=np.bool_)
    is_profile[:: -(-kept.shape[0] // profile_target)] = True
    profile, others = kept[is_profile], kept[~is_profile]
    start = _aligned(profile.shape[0])
    source_columns = np.full(start + _aligned(others.shape[0]), -1, dtype=np.int64)
    source_columns[: profile.shape[0]] = profile
    source_columns[start : start + others.shape[0]] = others
    return SampleLayout(source_columns=source_columns, sample_count=kept.shape[0], profile_count=profile.shape[0], store_width=store_width)


def _laid_out_columns(layout: SampleLayout, columns: NDArray[np.float64] | None) -> NDArray[np.float64] | None:
    """Cross-product columns ``[store samples, q]`` in buffer order, zero on pad columns."""
    if columns is None:
        return None
    values = np.asarray(columns, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != layout.store_width:
        raise ValueError("cross-product columns must be (store samples, columns)")
    gather = np.where(layout.source_columns >= 0, layout.source_columns, 0)
    return np.where(layout.source_columns[:, None] >= 0, values[gather], 0.0)


def _chunks(samples: int) -> int:
    return -(-samples // _HOST_SAMPLE_CHUNK)


def _store_chunked(target: NDArray[np.float32], rows: slice, values: NDArray[np.int8]) -> None:
    """Write ``values`` ``[rows, samples]`` into chunk-major ``target[:, rows, :]``, zero-padding the last chunk."""
    samples = values.shape[1]
    for chunk in range(target.shape[0]):
        low = chunk * _HOST_SAMPLE_CHUNK
        high = min(low + _HOST_SAMPLE_CHUNK, samples)
        target[chunk, rows, : high - low] = values[:, low:high]
        target[chunk, rows, high - low :] = 0.0


def host_buffer_bytes(layout: SampleLayout, capacity_rows: int, block_cap: int, cross_columns: int, workers: int) -> int:
    """Host bytes the Stage 0 pass holds at its peak on a ``HostGenotypeBuffer`` (``genotype_statistics``: one block's
    products and projection in flight while the LD writer holds the previous block's).

    Besides the buffer, its upload staging and its cross-product columns, a block of width ``w`` holds its Grams and its
    Grams with the previous block (``layout.gram_dtype``), and then either both blocks' float32 sample rows while the
    adjacent Gram forms, or the projection's fp64 square, its float32 projected Gram and its float32 coupling to the
    previous block with two fp64 ``_HOST_PANEL x w`` temporaries per worker: the square holds the correlation and
    then, while the coupling is built in panels and after, the Gram and the coupling squared for the fit's sums
    (``genotype_statistics._project_block``), so all three squares are live at once.
    The writer holds the previous block's float32 projected and adjacent Grams. Every other array is a column of width
    ``w``: 8 fp64 arrays ``cross_columns`` wide (the block's cross-products; their raw, centred and
    standardized rows; the covariate loading, the projected score and its temporary; the previous block's loading and
    the writer's copy) and at most 28 vectors (moments, scales, the tie screen's positions and signs, and the fit's sums:
    the lag profile and the squared Grams' column and row sums), or a constant per worker (its GEMM and cross-product
    panels).
    """
    rows = capacity_rows + _ROW_ALIGNMENT
    buffer = rows * (layout.width + 4 * _chunks(layout.profile_width) * _HOST_SAMPLE_CHUNK + 16)
    staging = (_STAGING_BUFFERS + 1) * (block_cap // 2 + LAYOUT_ALIGNMENT) * layout.store_width
    square = block_cap * block_cap
    grams = 2 * layout.gram_dtype.itemsize * square
    sample_rows = 2 * block_cap * _chunks(layout.width) * _HOST_SAMPLE_CHUNK * 4
    projection = (8 + 4 + 4) * square + workers * 2 * _HOST_PANEL * block_cap * 8
    written = (4 + 4) * square
    columns = block_cap * 8 * (8 * cross_columns + 28)
    workers_scratch = workers * (_HOST_PANEL * _HOST_PANEL * (8 + 4) + _HOST_CROSS_ROWS * _CROSS_SAMPLE_CHUNK * 8)
    return buffer + staging + grams + max(sample_rows, projection) + written + columns + workers_scratch + layout.width * cross_columns * 8


def cuda_buffer_bytes(layout: SampleLayout, capacity_rows: int, tile_rows: int, block_cap: int, cross_columns: int) -> int:
    """Device bytes a ``CudaGenotypeBuffer`` holds at its peak."""
    rows = capacity_rows + _ROW_ALIGNMENT
    resident = rows * (layout.width + 16) + _STAGING_BUFFERS * tile_rows * layout.store_width + 8 * layout.width
    band_rows = _aligned_rows(block_cap + tile_rows)
    band = band_rows * _aligned_rows(tile_rows) * (4 + 8)
    gram_rows = _aligned_rows(block_cap)
    gram = gram_rows * gram_rows * (8 + 4 + (8 if layout.width > _CUDA_SAMPLE_CHUNK else 0))
    # the Gram against the previous block has the same shape bound as the block's own
    adjacent = gram
    cross = layout.width * cross_columns * 8 + block_cap * _CROSS_SAMPLE_CHUNK * 8
    # the projection step's own block-square arrays, live together with the Grams: the fp64 square (the correlation
    # matrix, then the projected Gram and the coupling squared for the fit's sums), the float32 projected Gram and the
    # float32 coupling to the previous block (built in panels); plus its per-panel temporaries (two fp64 and two
    # boolean panel x width arrays for the rank-one update and the tie screen, or the lag profile's rows and lags)
    projection = gram_rows * gram_rows * (8 + 4 + 4) + _HOST_PANEL * gram_rows * (8 + 8 + 1 + 1)
    return resident + max(band, gram + adjacent + cross + projection)


class HostGenotypeBuffer:
    """The genotype buffer in host memory (see the module docstring)."""

    array_module = np

    def __init__(
        self,
        layout: SampleLayout,
        capacity_rows: int,
        cross_product_columns: NDArray[np.float64] | None,
        worker_count: int,
    ) -> None:
        self.layout = layout
        rows = capacity_rows + _ROW_ALIGNMENT
        self._buffer = np.zeros((rows, layout.width), dtype=np.int8)
        included_column = int(layout.source_columns[layout.source_columns >= 0][0])
        self._gather = np.where(layout.source_columns >= 0, layout.source_columns, included_column)
        self._pad_columns = np.flatnonzero(layout.source_columns < 0)
        self._profile = np.zeros((_chunks(layout.profile_width), rows, _HOST_SAMPLE_CHUNK), dtype=np.float32)
        self._profile_sums = np.zeros(rows, dtype=np.int64)
        self._profile_squares = np.zeros(rows, dtype=np.int64)
        self._cross = _laid_out_columns(layout, cross_product_columns)
        self._staged: dict[int, NDArray[np.uint8]] = {}
        self._pool = ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="stage0-host")
        self._worker_count = worker_count
        self._blas = ThreadpoolController()

    def close(self) -> None:
        self._pool.shutdown()

    def context(self) -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()

    def _parallel(self, function: Callable[[Any], None], tasks: list[Any]) -> None:
        with self._blas.limit(limits=1, user_api="blas"):
            for _ in self._pool.map(function, tasks):
                pass

    def _row_ranges(self, total: int, piece: int) -> list[tuple[int, int]]:
        return [(start, min(start + piece, total)) for start in range(0, total, piece)]

    def to_host(self, array: NDArray) -> NDArray:
        """Host arrays are already on the host."""
        return array

    def parallel_rows(self, function: Callable[[int, int], None], rows: int) -> None:
        """Run ``function(start, stop)`` over row panels on the worker threads."""
        self._parallel(lambda row_range: function(*row_range), self._row_ranges(rows, _HOST_PANEL))

    def host_tile(self, tile_rows: int) -> NDArray[np.uint8]:
        return np.empty((tile_rows, self.layout.store_width), dtype=np.uint8)

    def stage_tile(self, codes: NDArray[np.uint8], staging_index: int) -> None:
        _check_tile(codes, self.layout)
        self._staged[staging_index] = codes

    def release_staged_tile(self, staging_index: int) -> None:
        """Loading copies the host tile, so it is free as soon as it is loaded."""

    def check_codes(self) -> None:
        """Codes are validated while they load."""

    def load_staged_tile(self, staging_index: int, rows: int, slot: int) -> None:
        """Shift, validate and lay out the staged rows at ``slot``; record their profile moments."""
        codes = self._staged.pop(staging_index)[:rows]
        invalid = np.zeros(1, dtype=np.bool_)

        def load(row_range: tuple[int, int]) -> None:
            start, stop = row_range
            gathered = np.take(codes[start:stop], self._gather, axis=1)
            if int(gathered.max()) > MAXIMUM_CODE:
                invalid[0] = True
            target = self._buffer[slot + start : slot + stop]
            np.subtract(gathered.view(np.int8), np.int8(SIGNED_CODE_OFFSET), out=target)
            target[:, self._pad_columns] = 0
            profile = target[:, : self.layout.profile_width]
            _store_chunked(self._profile, slice(slot + start, slot + stop), profile)
            self._profile_sums[slot + start : slot + stop] = profile.sum(axis=1, dtype=np.int64)
            self._profile_squares[slot + start : slot + stop] = np.square(profile.astype(np.int32)).sum(axis=1, dtype=np.int64)

        self._parallel(load, self._row_ranges(rows, -(-rows // self._worker_count)))
        if invalid[0]:
            raise ValueError(f"a dosage code above {MAXIMUM_CODE} (missing) reached Stage 0")

    def pair_weights(
        self, window_slot: int, tile_slot: int, tile_rows: int, maximum_distance: int
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Row and column sums of the fixed-point pair weights of window ``[window_slot, tile end)``
        against tile ``[tile_slot, tile_slot + tile_rows)``."""
        window_stop = tile_slot + tile_rows
        band = np.empty((window_stop - window_slot, tile_rows), dtype=np.int64)
        _host_exact_products(
            self._profile[:, window_slot:window_stop], self._profile[:, tile_slot:window_stop], self._parallel,
            self._worker_count, symmetric=False, out=band,
        )
        row_panels = self._row_ranges(band.shape[0], _HOST_PANEL)
        column_panels = self._row_ranges(tile_rows, _HOST_PANEL // 2)
        row_parts = np.zeros((len(column_panels), band.shape[0]), dtype=np.int64)
        column_parts = np.zeros((len(row_panels), tile_rows), dtype=np.int64)
        panels = [(row_index, column_index) for row_index in range(len(row_panels)) for column_index in range(len(column_panels))]

        def weigh(panel: tuple[int, int]) -> None:
            (row_start, row_stop), (column_start, column_stop) = row_panels[panel[0]], column_panels[panel[1]]
            weights = fixed_point_pair_weights(
                band[row_start:row_stop, column_start:column_stop],
                self._profile_sums[window_slot + row_start : window_slot + row_stop],
                self._profile_squares[window_slot + row_start : window_slot + row_stop],
                self._profile_sums[tile_slot + column_start : tile_slot + column_stop],
                self._profile_squares[tile_slot + column_start : tile_slot + column_stop],
                self.layout.profile_count,
                tile_slot - window_slot + column_start - row_start,
                maximum_distance,
            )
            row_parts[panel[1], row_start:row_stop] = weights.sum(axis=1)
            column_parts[panel[0], column_start:column_stop] = weights.sum(axis=0)

        self._parallel(weigh, panels)
        return row_parts.sum(axis=0), column_parts.sum(axis=0)

    def _float_rows(self, slot: int, rows: int, sums: NDArray[np.int64] | None = None) -> NDArray[np.float32]:
        """Rows ``[slot, slot + rows)`` as chunk-major float32; their sums go into ``sums`` when it is given."""
        block = self._buffer[slot : slot + rows]
        values = np.empty((_chunks(self.layout.width), rows, _HOST_SAMPLE_CHUNK), dtype=np.float32)

        def convert(row_range: tuple[int, int]) -> None:
            start, stop = row_range
            _store_chunked(values, slice(start, stop), block[start:stop])
            if sums is not None:
                sums[start:stop] = block[start:stop].sum(axis=1, dtype=np.int64)

        self._parallel(convert, self._row_ranges(rows, -(-rows // self._worker_count)))
        return values

    def block_statistics(
        self, slot: int, rows: int
    ) -> tuple[NDArray[np.int64], NDArray, NDArray[np.float64] | None]:
        """Exact sums ``(rows,)``, Gram ``(rows, rows)`` (``layout.gram_dtype``) and cross-products."""
        sums = np.zeros(rows, dtype=np.int64)
        gram = np.empty((rows, rows), dtype=self.layout.gram_dtype)
        values = self._float_rows(slot, rows, sums)
        _host_exact_products(values, values, self._parallel, self._worker_count, symmetric=True, out=gram)
        return sums, gram, None if self._cross is None else self.cross_products(slot, rows)

    def cross_block_gram(self, first_slot: int, first_rows: int, second_slot: int, second_rows: int) -> NDArray:
        """The exact Gram between two blocks' rows, ``sum_i s_i^(1) s_i^(2)T`` ``(first_rows, second_rows)``: adjacent LD
        blocks' coupling."""
        gram = np.empty((first_rows, second_rows), dtype=self.layout.gram_dtype)
        first, second = self._float_rows(first_slot, first_rows), self._float_rows(second_slot, second_rows)
        _host_exact_products(first, second, self._parallel, self._worker_count, symmetric=False, out=gram)
        return gram

    def cross_products(self, slot: int, rows: int) -> NDArray[np.float64]:
        """``sum_i s_i y_i^T`` ``(rows, columns)`` in fp64, in a fixed summation order."""
        if self._cross is None:
            raise ValueError("the buffer was built without cross-product columns")
        cross = self._cross
        block = self._buffer[slot : slot + rows]
        result = np.zeros((rows, cross.shape[1]), dtype=np.float64)

        def panel(row_range: tuple[int, int]) -> None:
            start, stop = row_range
            for low in range(0, self.layout.width, _CROSS_SAMPLE_CHUNK):
                high = min(low + _CROSS_SAMPLE_CHUNK, self.layout.width)
                result[start:stop] += block[start:stop, low:high].astype(np.float64) @ cross[low:high]

        self._parallel(panel, self._row_ranges(rows, _HOST_CROSS_ROWS))
        return result

    def move_rows(self, source_slot: int, target_slot: int, rows: int) -> None:
        """Copy rows to a lower slot (NumPy resolves overlapping copies)."""
        for array in (self._buffer, self._profile_sums, self._profile_squares):
            array[target_slot : target_slot + rows] = array[source_slot : source_slot + rows]
        self._profile[:, target_slot : target_slot + rows] = self._profile[:, source_slot : source_slot + rows]


def _check_tile(codes: NDArray[np.uint8], layout: SampleLayout) -> None:
    if codes.dtype != np.uint8 or codes.ndim != 2 or codes.shape[1] != layout.store_width:
        raise ValueError("a tile must be uint8 [rows, store samples]")


def _host_exact_products(
    left: NDArray[np.float32],
    right: NDArray[np.float32],
    parallel: Callable[[Callable[[Any], None], list[Any]], None],
    workers: int,
    symmetric: bool,
    out: NDArray,
) -> None:
    """``out = left @ right.T`` over all chunks for chunk-major integer-valued float32 operands
    ``[chunk, rows, _HOST_SAMPLE_CHUNK]`` with ``|value| <= 127``, exactly (``out``'s integer dtype must hold the
    products).

    Output panels shrink from ``_HOST_PANEL`` until every worker has two; ``symmetric``
    (``left is right``) computes the panels on and above the diagonal, and each one above it also
    writes its transpose below, so no full-size temporary exists. NumPy's matmul releases the GIL
    (SciPy's BLAS wrappers do not), so the workers overlap, and it calls SYRK for the diagonal panels.
    """
    rows, columns = left.shape[1], right.shape[1]
    size = _HOST_PANEL
    while size > _ROW_ALIGNMENT and -(-rows // size) * -(-columns // size) < 2 * workers * (2 if symmetric else 1):
        size //= 2
    panels = [
        (row_start, column_start)
        for row_start in range(0, rows, size)
        for column_start in range(0, columns, size)
        if not symmetric or column_start >= row_start
    ]

    def panel(corner: tuple[int, int]) -> None:
        row_start, column_start = corner
        row_stop, column_stop = min(row_start + size, rows), min(column_start + size, columns)
        total = np.zeros((row_stop - row_start, column_stop - column_start), dtype=np.float64)
        for chunk in range(left.shape[0]):
            total += left[chunk, row_start:row_stop] @ right[chunk, column_start:column_stop].T
        out[row_start:row_stop, column_start:column_stop] = total
        if symmetric and column_start > row_start:
            out[column_start:column_stop, row_start:row_stop] = total.T

    parallel(panel, panels)


_CUDA_SHIFT_GATHER = r"""
extern "C" __global__ void stage0_shift_gather(
    const unsigned char* __restrict__ codes, const long long code_stride,
    const long long* __restrict__ source_columns, const int width,
    signed char* __restrict__ out, const long long out_stride, int* __restrict__ invalid)
{
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const long long row = blockIdx.y;
    if (column >= width) return;
    const long long source = source_columns[column];
    signed char value = 0;
    if (source >= 0) {
        const int code = codes[row * code_stride + source];
        if (code > MAXIMUM_CODE) atomicOr(invalid, 1);
        value = (signed char)(code - SIGNED_CODE_OFFSET);
    }
    out[row * out_stride + column] = value;
}
""".replace("MAXIMUM_CODE", str(MAXIMUM_CODE)).replace("SIGNED_CODE_OFFSET", str(SIGNED_CODE_OFFSET))

_CUDA_PAIR_WEIGHTS = r"""
extern "C" __global__ void stage0_pair_weights(
    const int* __restrict__ band, const int band_lead, const int window_rows, const int tile_rows,
    const long long* __restrict__ row_sums, const long long* __restrict__ row_squares,
    const long long* __restrict__ column_sums, const long long* __restrict__ column_squares,
    const long long profile_count, const double null_value, const int first_distance,
    const int maximum_distance, long long* __restrict__ weights)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int column = blockIdx.y;
    if (row >= window_rows) return;
    const long long row_sum = row_sums[row];
    const long long column_sum = column_sums[column];
    const long long row_variance = profile_count * row_squares[row] - row_sum * row_sum;
    const long long column_variance = profile_count * column_squares[column] - column_sum * column_sum;
    const int distance = first_distance + column - row;
    long long weight = 0;
    if (distance >= 1 && distance <= maximum_distance && row_variance > 0 && column_variance > 0) {
        const long long numerator = profile_count * (long long)band[(long long)column * band_lead + row] - row_sum * column_sum;
        const double numerator_float = (double)numerator;
        const double squared = __ddiv_rn(__dmul_rn(numerator_float, numerator_float),
                                         __dmul_rn((double)row_variance, (double)column_variance));
        weight = __double2ll_rn(__dmul_rn(__dsub_rn(squared, null_value), PAIR_WEIGHT_SCALE));
    }
    weights[(long long)column * window_rows + row] = weight;
}
""".replace("PAIR_WEIGHT_SCALE", repr(PAIR_WEIGHT_SCALE))

_CUDA_R_8I = 3
_CUDA_R_32I = 10
_CUBLAS_COMPUTE_32I = 72
_CUBLAS_GEMM_DEFAULT = -1


def int8_products(cupy: ModuleType, left: Any, right: Any, output: Any) -> None:
    """``output[c, r] = sum_k left[r, k] right[c, k]`` in int32, exact while the sum fits, on the current stream.

    The one form cuBLAS multiplies int8 in (``CUBLAS_OP_T``, ``CUBLAS_OP_N``): both factors hold the summed dimension
    contiguously. Each array may be a view with longer rows; every size and offset is a multiple of 4."""
    cublas, (rows, depth), columns = cupy.cuda.cublas, left.shape, right.shape[0]
    handle = cupy.cuda.device.get_cublas_handle()
    cublas.setStream(handle, cupy.cuda.get_current_stream().ptr)
    one, zero = np.ones(1, dtype=np.int32), np.zeros(1, dtype=np.int32)
    # An array of one row may have any stride, so none is taken below its row.
    cublas.gemmEx(
        handle, cublas.CUBLAS_OP_T, cublas.CUBLAS_OP_N, rows, columns, depth,
        one.ctypes.data, left.data.ptr, _CUDA_R_8I, max(left.strides[0], depth), right.data.ptr, _CUDA_R_8I, max(right.strides[0], depth),
        zero.ctypes.data, output.data.ptr, _CUDA_R_32I, max(output.strides[0] // output.itemsize, rows), _CUBLAS_COMPUTE_32I, _CUBLAS_GEMM_DEFAULT,
    )


class CudaGenotypeBuffer:
    """The genotype buffer on one CUDA device (see the module docstring).

    Host tiles upload on a copy stream into one of two staging buffers while the previous
    tile computes on the compute stream.
    """

    def __init__(
        self,
        cupy: ModuleType,
        device_id: int,
        layout: SampleLayout,
        capacity_rows: int,
        tile_rows: int,
        cross_product_columns: NDArray[np.float64] | None,
    ) -> None:
        self.layout = layout
        self.array_module = cupy
        self._cupy = cupy
        self._device = cupy.cuda.Device(device_id)
        rows = capacity_rows + _ROW_ALIGNMENT
        with self._device:
            self._buffer = cupy.zeros((rows, layout.width), dtype=cupy.int8)
            self._profile_sums = cupy.zeros(rows, dtype=cupy.int64)
            self._profile_squares = cupy.zeros(rows, dtype=cupy.int64)
            self._source_columns = cupy.asarray(layout.source_columns, dtype=cupy.int64)
            self._staging = [cupy.empty((tile_rows, layout.store_width), dtype=cupy.uint8) for _ in range(_STAGING_BUFFERS)]
            self._invalid = cupy.zeros(1, dtype=cupy.int32)
            self._compute = cupy.cuda.Stream(non_blocking=True)
            self._copy = cupy.cuda.Stream(non_blocking=True)
            self._staged = [cupy.cuda.Event() for _ in range(_STAGING_BUFFERS)]
            self._consumed = [cupy.cuda.Event() for _ in range(_STAGING_BUFFERS)]
            for event in self._consumed:
                event.record(self._compute)
            laid_out = _laid_out_columns(layout, cross_product_columns)
            self._cross = None if laid_out is None else cupy.asarray(laid_out)
        self._shift_gather = cupy.RawKernel(_CUDA_SHIFT_GATHER, "stage0_shift_gather")
        self._pair_weights = cupy.RawKernel(_CUDA_PAIR_WEIGHTS, "stage0_pair_weights")
        self._square_sum = cupy.ReductionKernel(
            "T value", "int64 total", "(long long)value * value", "a + b", "total = a", "0", "stage0_square_sum"
        )

    def close(self) -> None:
        with self._device:
            self._compute.synchronize()
            self._copy.synchronize()

    @contextlib.contextmanager
    def context(self) -> Iterator[None]:
        """The device and compute stream every array of this buffer belongs to."""
        with self._device, self._compute:
            yield

    def parallel_rows(self, function: Callable[[int, int], None], rows: int) -> None:
        """The rows as panels of ``_HOST_PANEL`` rows, in order on the compute stream, so that ``function``'s temporaries are
        panel x width, not width x width."""
        for start in range(0, rows, _HOST_PANEL):
            function(start, min(start + _HOST_PANEL, rows))

    def to_host(self, array: Any) -> NDArray:
        """Copy a device array into ordinary (pageable) host memory, complete on return; a host array comes back contiguous.

        Never pinned: CuPy's pinned pool keeps each freed block for its exact size, and the per-block Grams have a new
        size at nearly every block, so pinned copies would grow without bound and outside the ledger. The fixed-size
        upload tiles are pinned (``host_tile``)."""
        if isinstance(array, np.ndarray):
            return np.ascontiguousarray(array)
        with self.context():
            host = self._cupy.ascontiguousarray(array).get(stream=self._compute)
            self._compute.synchronize()
        return host

    def host_tile(self, tile_rows: int) -> NDArray[np.uint8]:
        """A pinned host tile, so its upload runs asynchronously."""
        size = tile_rows * self.layout.store_width
        with self._device:
            memory = self._cupy.cuda.alloc_pinned_memory(size)
        return np.frombuffer(memory, dtype=np.uint8, count=size).reshape(tile_rows, self.layout.store_width)

    def stage_tile(self, codes: NDArray[np.uint8], staging_index: int) -> None:
        """Start uploading ``codes`` into staging buffer ``staging_index`` on the copy stream."""
        _check_tile(codes, self.layout)
        with self._device:
            self._copy.wait_event(self._consumed[staging_index])
            self._staging[staging_index][: codes.shape[0]].set(codes, stream=self._copy)
            self._staged[staging_index].record(self._copy)

    def release_staged_tile(self, staging_index: int) -> None:
        """Block until the upload from the host tile of ``staging_index`` finished."""
        self._staged[staging_index].synchronize()

    def load_staged_tile(self, staging_index: int, rows: int, slot: int) -> None:
        """Shift and lay out staged rows at ``slot`` and record their profile moments."""
        cupy = self._cupy
        with self.context():
            self._compute.wait_event(self._staged[staging_index])
            target = self._buffer[slot : slot + rows]
            threads = 256
            self._shift_gather(
                ((self.layout.width + threads - 1) // threads, rows),
                (threads,),
                (self._staging[staging_index], np.int64(self.layout.store_width), self._source_columns,
                 np.int32(self.layout.width), target, np.int64(self.layout.width), self._invalid),
            )
            self._consumed[staging_index].record(self._compute)
            profile = target[:, : self.layout.profile_width]
            self._profile_sums[slot : slot + rows] = profile.sum(axis=1, dtype=cupy.int64)
            self._profile_squares[slot : slot + rows] = self._square_sum(profile, axis=1)

    def check_codes(self) -> None:
        """Raise if any loaded code exceeded the dosage range (code 255 = missing)."""
        with self._device:
            if int(self._invalid.get(stream=self._compute)[0]):
                raise ValueError(f"a dosage code above {MAXIMUM_CODE} (missing) reached Stage 0")

    def pair_weights(
        self, window_slot: int, tile_slot: int, tile_rows: int, maximum_distance: int
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Row and column sums of the fixed-point pair weights of window ``[window_slot, tile end)``
        against tile ``[tile_slot, tile_slot + tile_rows)``."""
        cupy = self._cupy
        window_rows = tile_slot + tile_rows - window_slot
        padded_window, padded_tile = _aligned_rows(window_rows), _aligned_rows(tile_rows)
        with self.context():
            band = cupy.empty((padded_tile, padded_window), dtype=cupy.int32)
            profile = self._buffer[:, : self.layout.profile_width]
            int8_products(cupy, profile[window_slot : window_slot + padded_window], profile[tile_slot : tile_slot + padded_tile], band)
            weights = cupy.empty((tile_rows, window_rows), dtype=cupy.int64)
            threads = 256
            self._pair_weights(
                ((window_rows + threads - 1) // threads, tile_rows),
                (threads,),
                (band, np.int32(padded_window), np.int32(window_rows), np.int32(tile_rows),
                 self._profile_sums[window_slot:], self._profile_squares[window_slot:],
                 self._profile_sums[tile_slot:], self._profile_squares[tile_slot:],
                 np.int64(self.layout.profile_count), np.float64(1.0 / (self.layout.profile_count - 1)),
                 np.int32(tile_slot - window_slot), np.int32(maximum_distance), weights),
            )
            return weights.sum(axis=0).get(stream=self._compute), weights.sum(axis=1).get(stream=self._compute)

    def block_statistics(self, slot: int, rows: int) -> tuple[Any, Any, Any]:
        """Exact sums ``(rows,)``, Gram ``(rows, rows)`` and cross-products, on the device."""
        cupy = self._cupy
        padded, width = _aligned_rows(rows), self.layout.width
        long = width > _CUDA_SAMPLE_CHUNK
        with self.context():
            sums = self._buffer[slot : slot + rows].sum(axis=1, dtype=cupy.int64)
            gram = cupy.empty((rows, rows), dtype=cupy.int64 if long else cupy.int32)
            output = cupy.empty((padded, padded), dtype=cupy.int32)
            total = None
            for low in range(0, width, _CUDA_SAMPLE_CHUNK):
                codes = self._buffer[slot : slot + padded, low : low + _CUDA_SAMPLE_CHUNK]
                for panel_row in range(0, padded, _CUDA_GRAM_PANEL):
                    int8_products(cupy, codes[panel_row : panel_row + _CUDA_GRAM_PANEL], codes[panel_row:], output[panel_row:, panel_row:])
                if long:
                    total = output.astype(cupy.int64) if total is None else total + output
            lower = (output if total is None else total)[:rows, :rows]
            index = cupy.arange(rows)
            # By row panels: a whole block's condition and result (5 bytes a pair) are not in cuda_buffer_bytes, and
            # beside the AoU chr22 with_sv arm's 29,696-row block they ran the A100 out of memory.
            for panel_row in range(0, rows, _CUDA_GRAM_PANEL):
                panel = slice(panel_row, min(panel_row + _CUDA_GRAM_PANEL, rows))
                gram[panel] = cupy.where(index[panel, None] >= index[None, :], lower[panel], lower.T[panel])
            cross = None if self._cross is None else self.cross_products(slot, rows)
        return sums, gram, cross

    def cross_block_gram(self, first_slot: int, first_rows: int, second_slot: int, second_rows: int) -> Any:
        """The exact Gram between two blocks' rows ``(first_rows, second_rows)``, on the device."""
        cupy = self._cupy
        first_padded, second_padded, width = _aligned_rows(first_rows), _aligned_rows(second_rows), self.layout.width
        with self.context():
            output = cupy.empty((second_padded, first_padded), dtype=cupy.int32)
            total = None
            for low in range(0, width, _CUDA_SAMPLE_CHUNK):
                codes = self._buffer[:, low : low + _CUDA_SAMPLE_CHUNK]
                int8_products(cupy, codes[first_slot : first_slot + first_padded], codes[second_slot : second_slot + second_padded], output)
                if width > _CUDA_SAMPLE_CHUNK:
                    total = output.astype(cupy.int64) if total is None else total + output
            return cupy.ascontiguousarray((output if total is None else total)[:second_rows, :first_rows].T)

    def cross_products(self, slot: int, rows: int) -> Any:
        """``sum_i s_i y_i^T`` ``(rows, columns)`` in fp64 cuBLAS GEMMs, on the device."""
        cupy = self._cupy
        if self._cross is None:
            raise ValueError("the buffer was built without cross-product columns")
        with self.context():
            block = self._buffer[slot : slot + rows]
            result = cupy.zeros((rows, self._cross.shape[1]), dtype=cupy.float64)
            for low in range(0, self.layout.width, _CROSS_SAMPLE_CHUNK):
                high = min(low + _CROSS_SAMPLE_CHUNK, self.layout.width)
                result += block[:, low:high].astype(cupy.float64) @ self._cross[low:high]
        return result

    def move_rows(self, source_slot: int, target_slot: int, rows: int) -> None:
        """Copy rows to a lower slot, front to back in pieces that never overlap."""
        step = source_slot - target_slot
        if step == 0:
            return
        with self.context():
            for offset in range(0, rows, step):
                count = min(step, rows - offset)
                for array in (self._buffer, self._profile_sums, self._profile_squares):
                    array[target_slot + offset : target_slot + offset + count] = array[
                        source_slot + offset : source_slot + offset + count
                    ]
