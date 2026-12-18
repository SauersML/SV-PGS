"""Standardized-genotype products of one LD block from its signed dosage codes.

A block is int8 codes ``s = code - 127`` ``[p_b, n]``, and x_j = (s_j - mean_j) / scale_j (training mean, population SD). Every
product folds the centering into a rank-one correction, so ``X_b`` is never formed:

    X_b R       = S^T (R / scale) - 1 (mean / scale)^T R                     R [p_b, K]
    X_b^T L     = (S L - mean (1^T L)) / scale                               L [n, K]
    (X_b * X_b)^T W = ((S * S) W - 2 mean (S W) + mean^2 (1^T W)) / scale^2  W [n, K]
    (X_b * X_b) v   = (S * S)^T u - 2 S^T (mean u) + 1 (mean^2)^T u          v [p_b], u = v / scale^2

On the host ``shared_rows.SharedRows`` multiplies what the people share, exact but for fp64 rounding. On CUDA the float operand is
split into ``m`` balanced base-128 int8 digits per entry with a power-of-two scale per column. int8 GEMMs compute every digit
product exactly, over at most ``INT32_EXACT_DIGIT_ROWS`` rows a chunk, so only the split's error is left: 2^-(7m - 2) of the
column's maximum. ``m`` is the least that keeps the caller's error budget, which is relative to the operand's column norms.

A CUDA product's transients fit in the tile's ``workspace_bytes``. A ``SampleOperand`` serves a whole read and is planned apart."""

from __future__ import annotations

import math
from functools import cache
from types import ModuleType
from typing import Any

import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.memory_broker import grantable, to_host
from sv_pgs.shared_codes import SIGNED_CODE_OFFSET, SharedCodes
from sv_pgs.shared_rows import SharedRows

DIGIT_BITS = 7
"""Each operand digit covers 7 bits: balanced digits lie in [-64, 63], safely inside int8."""

OPERAND_DIGITS = 8
"""The most digits an operand entry takes: 7 * 8 - 2 = 54 bits hold the 53-bit fp64 mantissa of
the column maximum, so quantization is at most 2^-54 of it and the products carry fp64 GEMM
accuracy. A caller's error budget asks for fewer (``operand_digits_for``)."""

_DIGIT_HALF = 1 << (DIGIT_BITS - 1)
_DIGIT_MASK = (1 << DIGIT_BITS) - 1

# int32 range 2^31 - 1.
INT32_EXACT_DIGIT_ROWS = (2**31 - 1) // (SIGNED_CODE_OFFSET * _DIGIT_HALF)
"""Largest sample count whose int32 sum of ``s_i d_i`` (|d| <= 64) cannot overflow (264,208)."""

# 8, 4: byte accounting of this module's arrays: itemsizes and the number of simultaneously live arrays.
_FLOAT64_BYTES = 8
_INT32_BYTES = 4


# 3, 10, 72: cudaDataType and cublasComputeType_t values (library_types.h, cublas_api.h).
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


def _digit_working_bytes(digit_count: int) -> int:
    """Bytes per entry for the digits and the fp64 buffers of the split and the sums, more than the split itself needs."""
    # Byte accounting of this module's arrays: itemsizes and the number of simultaneously live arrays.
    return digit_count + 4 * _FLOAT64_BYTES


_FLOAT64_ROUNDING = float(np.finfo(np.float64).eps) / 2
"""A budget no digit count below ``OPERAND_DIGITS`` meets: products exact to fp64 rounding."""


def _digits_for_ratio(ratio: float, relative_error: float) -> int:
    """The least digit count m with ratio * 2^-(7m-2) <= relative_error, at most OPERAND_DIGITS."""
    if not relative_error > 0:
        raise ValueError("relative_error must be positive")
    if ratio == 0:
        return 1
    return max(1, min(OPERAND_DIGITS, math.ceil((math.log2(ratio / relative_error) + 2) / DIGIT_BITS)))


def operand_digits_for(dense: Any, relative_error: float, array_module: ModuleType) -> int:
    """The fewest digits, at most ``OPERAND_DIGITS``, whose split of ``dense`` [rows, K] moves no column k by more than
    ``relative_error * ||dense_k||_2``: it moves by at most sqrt(nnz_k) 2^-(7m-2) max|dense_k|, exact zeros staying zero."""
    xp = array_module
    values = xp.asarray(dense, dtype=xp.float64)
    if values.size == 0:
        return _digits_for_ratio(0.0, relative_error)
    magnitude = xp.abs(values)
    norm = xp.sqrt(xp.square(values).sum(axis=0))
    live = norm > 0
    ratio = xp.where(live, xp.sqrt((magnitude > 0).sum(axis=0)) * magnitude.max(axis=0) / xp.where(live, norm, 1.0), 0.0)
    return _digits_for_ratio(float(ratio.max()), relative_error)


def operand_digits(dense: Any, array_module: ModuleType, digit_count: int = OPERAND_DIGITS) -> tuple[Any, Any]:
    """``(digits, scale)`` of ``dense`` [rows, K]: int8 digits [rows, digit_count * K], column-major, with
    ``sum_d digits[:, d * K + k] * 128^d == rint(dense[:, k] * scale[k])`` exactly. ``scale`` is a power of two per column that puts
    the column maximum in (2^(7m-3), 2^(7m-2)]."""
    if not isinstance(digit_count, (int, np.integer)) or not 1 <= digit_count <= OPERAND_DIGITS:
        raise ValueError(f"digit_count must be an integer in [1, {OPERAND_DIGITS}]")
    values = array_module.asarray(dense, dtype=array_module.float64)
    rows, columns = values.shape
    magnitude = _column_max(array_module.abs(values), array_module) if rows else array_module.zeros(columns)
    exponent = (DIGIT_BITS * digit_count - 2) - array_module.ceil(array_module.log2(array_module.where(magnitude > 0, magnitude, 1.0)))
    # CUDA exp2 can return a neighbouring float even for an integer exponent. The digit recurrence requires an
    # exact power of two: construct it by shifting the exponent rather than approximating an exponential.
    scale = array_module.ldexp(array_module.ones_like(magnitude), exponent.astype(array_module.int32))
    digits = array_module.empty((rows, digit_count * columns), dtype=array_module.int8, order="F")
    if array_module is np:
        _split_digits_cpu(values, scale, digits, digit_count)
    elif values.size:
        # One float64 layout copy makes input loads and all digit stores
        # coalesced. Avoid a strided store for each digit of a C-order operand.
        by_column = array_module.asfortranarray(values)
        # CuPy indexes a raw argument in C order over its shape, not by memory offset: the kernel writes into the C-contiguous
        # transpose, where its index is the column-major digits' offset.
        _split_digits_cuda(array_module)(by_column.T, scale, np.int64(rows), np.int64(columns), np.int32(digit_count), digits.T)
    return digits, scale


@compiled(nogil=True, fastmath=False)
def _split_digits_cpu(values, scale, digits, digit_count):
    """The balanced integer recurrence, with each entry's temporaries in registers."""
    rows, columns = values.shape
    for column in range(columns):
        for row in range(rows):
            integer = np.int64(np.rint(values[row, column] * scale[column]))
            for digit in range(digit_count):
                low = ((integer + _DIGIT_HALF) & _DIGIT_MASK) - _DIGIT_HALF
                digits[row, digit * columns + column] = low
                integer = (integer - low) >> DIGIT_BITS


@cache
def _split_digits_cuda(cupy):
    """The split in one launch, without a dense int64 array. The rounding is spelled out, so the digits are the host's."""
    return cupy.ElementwiseKernel(
        "float64 value, raw float64 scale, int64 rows, int64 columns, int32 count",
        "raw int8 digits",
        f"""
        const long long row = i % rows;
        const long long column = i / rows;
        long long integer = __double2ll_rn(__dmul_rn(value, scale[column]));
        for (int digit = 0; digit < count; ++digit) {{
            const long long low = ((integer + {_DIGIT_HALF}) & {_DIGIT_MASK}) - {_DIGIT_HALF};
            digits[row + (digit * columns + column) * rows] = (signed char)low;
            integer = (integer - low) >> {DIGIT_BITS};
        }}
        """,
        "svpgs_split_balanced_digits",
    )


def recombine_digit_products(products: Any, scale: Any, array_module: ModuleType) -> Any:
    """Undo ``operand_digits`` on the right of an exact integer product [rows, m * K]."""
    columns = int(scale.shape[0])
    digit_count = int(products.shape[1]) // columns
    total = products[:, (digit_count - 1) * columns :].astype(array_module.float64)
    for digit_index in range(digit_count - 2, -1, -1):
        total = total * float(1 << DIGIT_BITS) + products[:, digit_index * columns : (digit_index + 1) * columns]
    return total / scale[None, :]


INT8_GEMM_ALIGNMENT = 4
"""cuBLAS runs int8 GEMMs only when the reduction length, both leading dimensions and every operand
offset are multiples of 4 (CUBLAS_STATUS_NOT_SUPPORTED otherwise). A block is zero-padded to
multiples of 4 on both axes: a zero signed code adds nothing to any product."""


def _column_max(values: Any, array_module: ModuleType) -> Any:
    """The largest entry of each column of a C-order [rows, K] array. On CUDA over groups of ceil(sqrt(rows)) rows first: one
    reduction along the leading axis runs a single thread block per column."""
    rows = int(values.shape[0])
    if array_module is np or rows == 0:
        return values.max(axis=0)
    group = math.isqrt(rows - 1) + 1
    whole = rows // group * group
    largest = values[:whole].reshape(rows // group, group, -1).max(axis=1).max(axis=0)
    if whole < rows:
        largest = array_module.maximum(largest, values[whole:].max(axis=0))
    return largest


def _aligned(count: int) -> int:
    return -(-count // INT8_GEMM_ALIGNMENT) * INT8_GEMM_ALIGNMENT


_TRANSPOSE_SOURCE = r"""
extern "C" __global__
void transpose_codes(const signed char* __restrict__ source, signed char* __restrict__ target,
                     long long rows, long long lead, long long column_start, long long columns) {
    // target [columns, rows] = source[:, column_start:column_start + columns].T, source row-major [rows, lead]
    __shared__ int tile[WARP][WARP + 1];
    long long column = column_start + (long long)blockIdx.x * WARP + threadIdx.x;
    long long row0 = (long long)blockIdx.y * WARP;
    for (int step = threadIdx.y; step < WARP; step += blockDim.y) {
        long long row = row0 + step;
        tile[step][threadIdx.x] = (row < rows && column < column_start + columns) ? (int)source[row * lead + column] : 0;
    }
    __syncthreads();
    long long target_row0 = (long long)blockIdx.x * WARP;
    long long target_column = row0 + threadIdx.x;
    for (int step = threadIdx.y; step < WARP; step += blockDim.y) {
        long long target_row = target_row0 + step;
        if (target_row < columns && target_column < rows) {
            target[target_row * rows + target_column] = (signed char)tile[threadIdx.x][step];
        }
    }
}
"""

_ACCUMULATE_SOURCE = r"""
extern "C" __global__
void accumulate_recombined(const int* __restrict__ products, long long lead, int digits, long long columns,
                           const double* __restrict__ scale, const double* __restrict__ offset,
                           double* __restrict__ image, long long row_start, long long rows) {
    // image[row_start + i, k] += recombined(products[i, :, k]) / scale[k] - offset[k], image row-major,
    // products column-major [lead, digits * columns]: recombine_digit_products' operations in its order,
    // with explicit roundings so that no multiply-add is contracted.
    __shared__ double tile[WARP][WARP + 1];
    long long row0 = (long long)blockIdx.x * WARP;
    long long column0 = (long long)blockIdx.y * WARP;
    for (int step = threadIdx.y; step < WARP; step += blockDim.y) {
        long long column = column0 + step;
        long long row = row0 + threadIdx.x;
        double total = 0.0;
        if (column < columns && row < rows) {
            total = (double)products[((long long)(digits - 1) * columns + column) * lead + row];
            for (int digit = digits - 2; digit >= 0; --digit) {
                total = __dadd_rn(__dmul_rn(total, (double)(1 << DIGIT_BITS)), (double)products[((long long)digit * columns + column) * lead + row]);
            }
            total = __dsub_rn(__ddiv_rn(total, scale[column]), offset[column]);
        }
        tile[step][threadIdx.x] = total;
    }
    __syncthreads();
    for (int step = threadIdx.y; step < WARP; step += blockDim.y) {
        long long row = row0 + step;
        long long column = column0 + threadIdx.x;
        if (column < columns && row < rows) {
            long long at = (row_start + row) * columns + column;
            image[at] = __dadd_rn(image[at], tile[threadIdx.x][step]);
        }
    }
}
"""

_KERNELS: dict[tuple[int, int, str], Any] = {}


def _cuda_kernel(cupy: ModuleType, name: str) -> tuple[Any, int]:
    """The named kernel for the current device, compiled once, and its tile edge: the warp size, so a warp moves one tile row."""
    device = cupy.cuda.Device()
    key = (id(cupy), int(device.id), name)
    if key not in _KERNELS:
        warp = int(device.attributes["WarpSize"])
        source = _TRANSPOSE_SOURCE if name == "transpose_codes" else _ACCUMULATE_SOURCE
        options = (f"-DWARP={warp}", f"-DDIGIT_BITS={DIGIT_BITS}")
        _KERNELS[key] = (cupy.RawKernel(source, name, options=options), warp)
    return _KERNELS[key]


def _launch_shape(cupy: ModuleType, warp: int, rows: int, columns: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Grid and block of a warp-tiled kernel over [rows, columns] (rows along grid x)."""
    warp_rows = min(warp, int(cupy.cuda.Device().attributes["MaxThreadsPerBlock"]) // warp)
    return (-(-rows // warp), -(-columns // warp)), (warp, warp_rows)


def _transpose_codes(cupy: ModuleType, codes: Any, column_start: int, column_stop: int) -> Any:
    """``cupy.ascontiguousarray(codes[:, column_start:column_stop].T)`` for C-contiguous int8 codes."""
    kernel, warp = _cuda_kernel(cupy, "transpose_codes")
    rows, lead = (int(extent) for extent in codes.shape)
    columns = column_stop - column_start
    target = cupy.empty((columns, rows), dtype=cupy.int8)
    grid, block = _launch_shape(cupy, warp, columns, rows)
    kernel(grid, block, (codes, target, np.int64(rows), np.int64(lead), np.int64(column_start), np.int64(columns)))
    return target


class SampleOperand:
    """The sample-side operand ``L`` [n, K] of one read on CUDA, prepared once for every block's ``X_b' L`` by
    ``CodeBlockTile.sample_operand``: the balanced digits of ``L`` (one set per int32-exact span of samples, which the
    read's memory plan holds whole) and its column sums ``1' L``. ``nbytes`` counts what it holds.
    """

    def __init__(self, column_sums: Any, chunks: list[tuple[int, int, Any, Any]], padded_samples: int, digit_count: int) -> None:
        self.column_sums = column_sums
        self.digit_count = digit_count
        self.columns = int(column_sums.shape[0])
        self.chunks = chunks
        self.padded_samples = padded_samples
        self.nbytes = int(column_sums.nbytes) + sum(int(digits.nbytes) + int(scale.nbytes) for _, _, digits, scale in chunks)


def random_rows(generator: np.random.Generator, tile: Any, columns: int) -> np.ndarray:
    """Standard normal numbers for each of a tile's records [records, columns]. They change their sign with the allele a record
    counts, as its codes do about their mean, so that a fit is the same whichever allele that is."""
    means = to_host(tile.means)
    return np.where(means > 0.0, -1.0, 1.0)[:, None] * generator.standard_normal((means.shape[0], columns))


class CodeBlockTile:
    """``X_b = (S - mean) / scale`` of one LD block from its int8 codes [p_b, n] on ``array_module``'s device; ``means`` and
    ``scales`` are per variant in signed-code units. The codes are held zero-padded to ``INT8_GEMM_ALIGNMENT`` on both axes; every
    product returns the unpadded shape."""

    def __init__(self, signed_codes: Any, means: Any, scales: Any, array_module: ModuleType, workspace_bytes: int) -> None:
        codes = array_module.asarray(signed_codes)
        if codes.dtype != array_module.int8 or codes.ndim != 2:
            raise ValueError("signed_codes must be a 2-D int8 [variants, samples] array")
        variant_count, sample_count = (int(extent) for extent in codes.shape)
        aligned = array_module.zeros((_aligned(variant_count), _aligned(sample_count)), dtype=array_module.int8)
        aligned[:variant_count, :sample_count] = codes
        scale_values = array_module.asarray(scales, dtype=array_module.float64)
        spread = float(scale_values.max() / scale_values.min()) if variant_count else 1.0
        self._hold(aligned, variant_count, sample_count, means, scale_values, spread, array_module, workspace_bytes)

    @classmethod
    def from_aligned(
        cls, aligned_codes: Any, variant_count: int, sample_count: int, means: Any, scales: Any, scale_spread: float,
        array_module: ModuleType, workspace_bytes: int,
    ) -> CodeBlockTile:
        """A tile over codes in a buffer that is already aligned to ``INT8_GEMM_ALIGNMENT``, not copied; the padding is cleared
        in place. ``scale_spread`` is max(scales) / min(scales), given so that ``accumulate_matmat`` need not wait for the device."""
        codes = array_module.asarray(aligned_codes)
        if codes.dtype != array_module.int8 or codes.shape != (_aligned(variant_count), _aligned(sample_count)):
            raise ValueError(f"aligned_codes must be int8 [{_aligned(variant_count)}, {_aligned(sample_count)}]")
        codes[variant_count:] = 0
        codes[:, sample_count:] = 0
        tile = cls.__new__(cls)
        tile._hold(
            codes, int(variant_count), int(sample_count), means, scales, float(scale_spread), array_module, workspace_bytes,
        )
        return tile

    @classmethod
    def from_rows(cls, codes: SharedCodes, rows: np.ndarray, means: np.ndarray, scales: np.ndarray) -> CodeBlockTile:
        """A host tile whose variant j is record ``rows[j]`` of ``codes``, which its products read where they lie. It has no
        ``aligned_codes`` of its own (``host_codes``)."""
        tile = cls.__new__(cls)
        tile._array_module, tile._variant_count, tile._sample_count = np, int(rows.shape[0]), codes.people
        tile._means, tile._scales = means, scales
        tile._host = SharedRows(codes, rows, means, scales)
        return tile

    def _hold(
        self, aligned_codes: Any, variant_count: int, sample_count: int, means: Any, scales: Any, scale_spread: float,
        array_module: ModuleType, workspace_bytes: int,
    ) -> None:
        self._array_module = array_module
        self._scale_spread = scale_spread
        self._variant_count, self._sample_count = variant_count, sample_count
        self._codes = aligned_codes
        self._means = array_module.asarray(means, dtype=array_module.float64)
        self._scales = array_module.asarray(scales, dtype=array_module.float64)
        if self._means.shape != (variant_count,) or self._scales.shape != (variant_count,):
            raise ValueError("means and scales need one entry per variant")
        self._workspace_bytes = int(workspace_bytes)
        self._host = None
        if array_module is np:
            shared = SharedCodes.of(aligned_codes[:variant_count, :sample_count])
            self._host = SharedRows(shared, np.arange(variant_count), self._means, self._scales)

    def part(self, start: int, stop: int) -> CodeBlockTile:
        """The tile of the variants ``start`` to ``stop``, on the same codes: both are multiples of ``INT8_GEMM_ALIGNMENT``, or ``stop`` the last."""
        if self._host is not None:
            return self.from_rows(self._host.packed, self._host.place[start:stop], self._means[start:stop], self._scales[start:stop])
        if start % INT8_GEMM_ALIGNMENT or stop % INT8_GEMM_ALIGNMENT and stop != self._variant_count:
            raise ValueError(f"a part of a tile begins and ends at a multiple of {INT8_GEMM_ALIGNMENT} variants")
        tile = type(self).__new__(type(self))
        tile._hold(
            self._codes[start : start + _aligned(stop - start)], stop - start, self._sample_count, self._means[start:stop], self._scales[start:stop],
            self._scale_spread, self._array_module, self._workspace_bytes,
        )
        return tile

    @property
    def variant_count(self) -> int:
        return self._variant_count

    @property
    def sample_count(self) -> int:
        return self._sample_count

    @property
    def aligned_codes(self) -> Any:
        """The held int8 codes [variants, samples], zero-padded to ``INT8_GEMM_ALIGNMENT`` on both axes."""
        return self._codes

    @property
    def host_codes(self) -> SharedRows:
        """A host tile's codes and the rows they lie in."""
        return self._host

    def codes_of(self, local: Any) -> Any:
        """The int8 codes of the variants ``local``, a row each [len(local), n]."""
        return self._codes[local, : self._sample_count] if self._host is None else self._host.packed.signed(self._host.place[local])

    @property
    def means(self) -> Any:
        return self._means

    @property
    def scales(self) -> Any:
        return self._scales

    def matmat(self, right: Any) -> Any:
        """X_b @ right for right of shape (p_b, K); returns (n, K)."""
        xp = self._array_module
        if self._host is not None:
            image = np.zeros((self._sample_count, int(right.shape[1])))
            self._host.accumulate(right, image)
            return image
        scaled = xp.asarray(right, dtype=xp.float64) / self._scales[:, None]
        return self._codes_transposed_times(scaled) - (self._means @ scaled)[None, :]

    def accumulate_matmat(self, right: Any, image: Any, relative_error: float) -> None:
        """``image += X_b R~`` in place, ``image`` C-contiguous float64 (n, K), with ``||R~_k - right_k||_2 <= relative_error
        ||right_k||_2``. The CUDA split holds R / scale, so it moves R's column k by at most sqrt(p_b) (max scale / min scale)
        2^-(7m-2) ||R_k||_2, which sets m. At a budget of fp64 rounding the values are ``matmat``'s but for the order of the sums."""
        xp = self._array_module
        columns = int(right.shape[1])
        if image.shape != (self._sample_count, columns) or image.dtype != xp.float64 or not image.flags.c_contiguous:
            raise ValueError(f"image must be C-contiguous float64 [{self._sample_count}, {columns}]")
        if self._host is not None:
            self._host.accumulate(right, image)
            return
        scaled = xp.asarray(right, dtype=xp.float64) / self._scales[:, None]
        offset = self._means @ scaled
        variants, samples = (int(extent) for extent in self._codes.shape)
        padded = self._padded_rows(scaled, variants)
        if variants > INT32_EXACT_DIGIT_ROWS:
            raise ValueError(f"an LD block of {variants} variants exceeds the int32-exact depth {INT32_EXACT_DIGIT_ROWS}")
        digit_count = _digits_for_ratio(math.sqrt(self._variant_count) * self._scale_spread, relative_error)
        digits, scale = operand_digits(padded, xp, digit_count)
        if digit_count < OPERAND_DIGITS:
            # center with the operand the digits represent, so the image gets exactly X_b R~
            represented = recombine_digit_products(digits.astype(xp.int32), scale, xp)[: self._variant_count]
            offset = self._means @ represented
        digit_columns = digit_count * columns
        # fixed: the operand and its digits; per sample: its variant-contiguous codes and integer products
        fixed = _FLOAT64_BYTES * variants * columns + digit_columns * variants
        chunk = self._sample_chunk(fixed, variants + _INT32_BYTES * digit_columns, samples)
        products = xp.empty((chunk, digit_columns), dtype=xp.int32, order="F")
        kernel, warp = _cuda_kernel(xp, "accumulate_recombined")
        scale, offset = xp.ascontiguousarray(scale), xp.ascontiguousarray(offset)
        for start in range(0, min(samples, self._sample_count), chunk):
            stop = min(start + chunk, samples)
            int8_products(xp, _transpose_codes(xp, self._codes, start, stop), digits.T, products.T)
            rows = min(stop, self._sample_count) - start
            grid, block = _launch_shape(xp, warp, rows, columns)
            kernel(
                grid, block,
                (products, np.int64(chunk), np.int32(digit_count), np.int64(columns), scale, offset, image, np.int64(start), np.int64(rows)),
            )

    def sample_operand(self, left: Any, relative_error: float) -> Any:
        """``left`` [n, K] prepared once for the ``rmatmat`` of every block of a read, as an L~ with ``||L~_k - left_k||_2 <=
        relative_error ||left_k||_2``; the host's products are exact fp64 at any budget. At a budget of fp64 rounding it gives
        ``rmatmat(left)``'s own bits where that product fits one chunk, and else another order of the same sum."""
        xp = self._array_module
        values = xp.asarray(left, dtype=xp.float64)
        if values.ndim != 2 or values.shape[0] != self._sample_count:
            raise ValueError(f"left must be [{self._sample_count}, K]")
        if self._host is not None:
            return np.ascontiguousarray(values)
        samples = int(self._codes.shape[1])
        padded = self._padded_rows(values, samples)
        column_sums = values.sum(axis=0)
        digit_count = operand_digits_for(values, relative_error, xp)
        span = INT32_EXACT_DIGIT_ROWS // INT8_GEMM_ALIGNMENT * INT8_GEMM_ALIGNMENT
        chunks = [
            (start, min(start + span, samples), *operand_digits(padded[start : start + span], xp, digit_count))
            for start in range(0, samples, span)
        ]
        if digit_count < OPERAND_DIGITS:
            # center with the operand the digits represent, so rmatmat gives exactly X_b' L~
            column_sums = sum(recombine_digit_products(digits.astype(xp.int32), scale, xp).sum(axis=0) for _, _, digits, scale in chunks)
        return SampleOperand(column_sums, chunks, samples, digit_count)

    def rmatmat(self, left: Any) -> Any:
        """X_b.T @ left for left of shape (n, K), or for its read's ``SampleOperand``; returns (p_b, K)."""
        if self._host is not None:
            return self._host.back(left)
        xp = self._array_module
        if isinstance(left, SampleOperand):
            products, column_sums = self._codes_times_operand(left), left.column_sums
        else:
            values = xp.asarray(left, dtype=xp.float64)
            products, column_sums = self._codes_times(values), values.sum(axis=0)
        centered = products - self._means[:, None] * column_sums[None, :]
        return centered / self._scales[:, None]

    def weighted_column_squares(self, weights: Any) -> Any:
        """(X_b * X_b).T @ weights, weights (n, c); returns (p_b, c). On CUDA s * s = 128 A + B with A and B in [0, 127], so each
        digit GEMM stays within the int32-exact bound of the codes themselves."""
        if self._host is not None:
            return self._host.back_squared(weights)
        operand = self.sample_operand(weights, _FLOAT64_ROUNDING)
        linear = self._codes_times_operand(operand)
        squares = self._squared_codes_times_operand(operand)
        centered = squares - 2.0 * self._means[:, None] * linear + (self._means * self._means)[:, None] * operand.column_sums[None, :]
        return centered / (self._scales * self._scales)[:, None]

    def weighted_row_squares(self, weights: Any) -> Any:
        """(X_b * X_b) @ weights for weights of shape (p_b,); returns (n,)."""
        if self._host is not None:
            return self._host.row_squares(weights)
        scaled = (self._array_module.asarray(weights, dtype=self._array_module.float64) / (self._scales * self._scales))[:, None]
        linear = self._codes_transposed_times(self._means[:, None] * scaled)
        return (self._codes_transposed_times(scaled, squared=True) - 2.0 * linear)[:, 0] + (self._means * self._means) @ scaled[:, 0]

    def columns(self, local: Any) -> Any:
        """The standardized columns X_b[:, local] as a dense float64 (n, len(local)) array."""
        if self._host is not None:
            return self._host.columns(local)
        xp = self._array_module
        index = xp.asarray(local, dtype=xp.int64)
        codes = self._codes[index, : self._sample_count].astype(xp.float64)
        return ((codes - self._means[index][:, None]) / self._scales[index][:, None]).T

    def _sample_chunk(self, fixed_bytes: int, bytes_per_sample: int, exact_rows: int) -> int:
        """Samples per chunk: the largest multiple of ``INT8_GEMM_ALIGNMENT`` whose buffers fit the workspace."""
        padded_samples = int(self._codes.shape[1])
        fitting = (self._workspace_bytes - fixed_bytes) // bytes_per_sample
        chunk = min(exact_rows, padded_samples, fitting) // INT8_GEMM_ALIGNMENT * INT8_GEMM_ALIGNMENT
        if chunk < INT8_GEMM_ALIGNMENT:
            raise MemoryError(
                f"a workspace of {self._workspace_bytes} bytes cannot hold a product's fixed buffers "
                f"({fixed_bytes} bytes) and a {INT8_GEMM_ALIGNMENT}-sample chunk ({bytes_per_sample} bytes per sample)"
            )
        return chunk

    def _padded_rows(self, operand: Any, rows: int) -> Any:
        """``operand`` [r, K] float64 with zero rows appended up to ``rows``."""
        xp = self._array_module
        padded = xp.zeros((rows, int(operand.shape[1])), dtype=xp.float64)
        padded[: operand.shape[0]] = operand
        return padded

    def _column_block(self, columns: int, per_column_bytes: int) -> int:
        """Columns of a product formed at once on the device: as many as keep their temporaries (``per_column_bytes`` each)
        within what it can still grant (``grantable``), at least one."""
        return max(1, grantable(self._array_module, columns * per_column_bytes) // max(per_column_bytes, 1))

    def _codes_times(self, operand: Any) -> Any:
        """S @ operand, [n, K] to [p_b, K] in float64. On a device a block of columns at a time (``_column_block``), whose room holds
        the operand's padded copy, the integer products, three fp64 terms of the recombination and one chunk's digits."""
        xp = self._array_module
        columns = int(operand.shape[1])
        if columns > 1:
            variants, samples = (int(extent) for extent in self._codes.shape)
            # Byte accounting of this module's arrays: itemsizes and the number of simultaneously live arrays.
            per_column = (
                2 * _FLOAT64_BYTES * samples
                + variants * (4 * _FLOAT64_BYTES + OPERAND_DIGITS * _INT32_BYTES)
                + _digit_working_bytes(OPERAND_DIGITS) * min(samples, INT32_EXACT_DIGIT_ROWS)
            )
            out = xp.empty((self._variant_count, columns), dtype=xp.float64)
            width = self._column_block(columns, per_column)
            if width < columns:
                for first in range(0, columns, width):
                    last = min(first + width, columns)
                    out[:, first:last] = self._codes_times_block(operand[:, first:last])
                return out
            del out
        return self._codes_times_block(operand)

    def _codes_times_block(self, operand: Any) -> Any:
        """S @ operand for operand [n, K] float64, every column at once; returns [p_b, K] float64."""
        xp = self._array_module
        variants, samples = (int(extent) for extent in self._codes.shape)
        columns = int(operand.shape[1])
        padded = self._padded_rows(operand, samples)
        operand_bytes = _FLOAT64_BYTES * columns * samples
        # fixed: the operand, the total, the integer products and two fp64 recombination terms;
        # per sample: the digit split of its operand row
        # Byte accounting of this module's arrays: itemsizes and the number of simultaneously live arrays.
        fixed = operand_bytes + variants * columns * (3 * _FLOAT64_BYTES + OPERAND_DIGITS * _INT32_BYTES)
        chunk = self._sample_chunk(fixed, _digit_working_bytes(OPERAND_DIGITS) * columns, INT32_EXACT_DIGIT_ROWS)
        chunks = ((start, min(start + chunk, samples), *operand_digits(padded[start : start + chunk], xp)) for start in range(0, samples, chunk))
        return self._digit_block_products(self._codes, chunks, columns, OPERAND_DIGITS)[: self._variant_count]

    def _digit_products(self, left_codes: Any, chunks: list[tuple[int, int, Any, Any]], columns: int, digit_count: int) -> Any:
        """sum over a prepared operand's sample chunks of left_codes @ chunk, from its digits (CUDA); [p_b, K]. A block
        of columns at a time (``_column_block``): per column the block's total, its integer products, three fp64
        recombination terms live at once (``recombine_digit_products``) and its digits gathered from every chunk (twice: the gather and its column-major copy)."""
        xp = self._array_module
        variants = int(left_codes.shape[0])
        chunk_rows = sum(stop - start for start, stop, _, _ in chunks)
        # Byte accounting of this module's arrays: itemsizes and the number of simultaneously live arrays.
        per_column = variants * (4 * _FLOAT64_BYTES + digit_count * _INT32_BYTES) + 2 * digit_count * chunk_rows
        out = xp.empty((variants, columns), dtype=xp.float64) if columns > 1 else None
        width = self._column_block(columns, per_column)
        if width >= columns:
            del out
            return self._digit_block_products(left_codes, chunks, columns, digit_count)
        for first in range(0, columns, width):
            last = min(first + width, columns)
            block = [
                (
                    start, stop,
                    xp.asfortranarray(xp.concatenate([digits[:, d * columns + first : d * columns + last] for d in range(digit_count)], axis=1)),
                    scale[first:last],
                )
                for start, stop, digits, scale in chunks
            ]
            out[:, first:last] = self._digit_block_products(left_codes, block, last - first, digit_count)
        return out

    def _digit_block_products(self, left_codes: Any, chunks: Any, columns: int, digit_count: int) -> Any:
        """sum over the operand's sample chunks of left_codes @ chunk, from its digits (CUDA), every column at once;
        [p_b, K]."""
        xp = self._array_module
        variants, samples = (int(extent) for extent in left_codes.shape)
        total = xp.zeros((variants, columns), dtype=xp.float64)
        products = xp.empty((variants, digit_count * columns), dtype=xp.int32, order="F")
        for start, stop, digits, scale in chunks:
            int8_products(xp, left_codes[:, start:stop], digits.T, products.T)
            total += recombine_digit_products(products, scale, xp)
        return total

    def _require_workspace(self, fixed_bytes: int) -> None:
        if fixed_bytes > self._workspace_bytes:
            raise MemoryError(f"a workspace of {self._workspace_bytes} bytes cannot hold a product's fixed buffers ({fixed_bytes} bytes)")

    def _check_operand(self, operand: SampleOperand) -> None:
        if operand.padded_samples != int(self._codes.shape[1]):
            raise ValueError("the operand was prepared for tiles of another sample count")

    def _codes_times_operand(self, operand: SampleOperand) -> Any:
        """S @ L for the read's prepared L; returns [p_b, K] float64."""
        self._check_operand(operand)
        variants = int(self._codes.shape[0])
        # fixed: the total, the integer products and two fp64 recombination terms
        # Byte accounting of this module's arrays: itemsizes and the number of simultaneously live arrays.
        self._require_workspace(variants * operand.columns * (3 * _FLOAT64_BYTES + operand.digit_count * _INT32_BYTES))
        return self._digit_products(self._codes, operand.chunks, operand.columns, operand.digit_count)[: self._variant_count]

    def _squared_codes_times_operand(self, operand: SampleOperand) -> Any:
        """(S * S) @ L for the read's prepared L; returns [p_b, K] float64."""
        self._check_operand(operand)
        xp = self._array_module
        variants = int(self._codes.shape[0])
        # fixed: the int16 squares, their two int8 halves, the total, the integer products and two
        # fp64 recombination terms
        code_bytes = int(self._codes.size)
        # Byte accounting of this module's arrays: itemsizes and the number of simultaneously live arrays.
        self._require_workspace(4 * code_bytes + variants * operand.columns * (3 * _FLOAT64_BYTES + operand.digit_count * _INT32_BYTES))
        (high, high_weight), (low, low_weight) = _square_digits(xp, self._codes)
        return (
            self._digit_products(high, operand.chunks, operand.columns, operand.digit_count) * high_weight
            + self._digit_products(low, operand.chunks, operand.columns, operand.digit_count) * low_weight
        )[: self._variant_count]

    def _codes_transposed_times(self, operand: Any, squared: bool = False) -> Any:
        """S^T @ operand, or (S * S)^T @ operand, for operand [p_b, K] float64; returns [n, K] float64."""
        xp = self._array_module
        variants, samples = (int(extent) for extent in self._codes.shape)
        columns = int(operand.shape[1])
        padded = self._padded_rows(operand, variants)
        output_bytes = _FLOAT64_BYTES * samples * columns
        if variants > INT32_EXACT_DIGIT_ROWS:
            raise ValueError(f"an LD block of {variants} variants exceeds the int32-exact depth {INT32_EXACT_DIGIT_ROWS}")
        # The reduction runs over variants, which the variant-major codes do not hold contiguously,
        # so each sample chunk is transposed to variant-contiguous order for the TN GEMM.
        digits, scale = operand_digits(padded, xp)
        digit_columns = OPERAND_DIGITS * columns
        # fixed: the operand, its digits and the output; per sample: its variant-contiguous codes,
        # its integer products and three fp64 recombination terms; squared, also the int16 squares and their int8 digits
        fixed = _FLOAT64_BYTES * variants * columns + digit_columns * variants + output_bytes
        # Byte accounting of a sample: three float64 recombination terms, and for the squares its codes, their int16 squares, the shifted copy of these and an
        # int8 digit.
        per_sample = (6 if squared else 1) * variants + _INT32_BYTES * digit_columns + 3 * _FLOAT64_BYTES * columns
        chunk = self._sample_chunk(fixed, per_sample, samples)
        products = xp.empty((chunk, digit_columns), dtype=xp.int32, order="F")
        out = xp.zeros((samples, columns), dtype=xp.float64)
        for start in range(0, samples, chunk):
            stop = min(start + chunk, samples)
            codes = _transpose_codes(xp, self._codes, start, stop)
            for digit, weight in _square_digits(xp, codes) if squared else ((codes, 1.0),):
                int8_products(xp, digit, digits.T, products.T)
                out[start:stop] += weight * recombine_digit_products(products[: stop - start], scale, xp)
        return out[: self._sample_count]


def _square_digits(xp: Any, codes: Any) -> tuple[tuple[Any, float], tuple[Any, float]]:
    """The squared codes as int8 digits in [0, 127] with their weights: S * S = 2^7 A + B."""
    squares = codes.astype(xp.int16)
    squares *= squares
    high = (squares >> DIGIT_BITS).astype(xp.int8)
    squares &= _DIGIT_MASK
    return (high, float(1 << DIGIT_BITS)), (squares.astype(xp.int8), 1.0)
