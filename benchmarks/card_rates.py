"""What one CUDA card reaches in the pieces a fit of many traits is made of.

    uv run --extra gpu python -m benchmarks.card_rates > rates.tsv

Hard calls lie on the card at 2 bits, 16 people to a word: person 512 g + 32 i + l is in word 32 g + l at bit 2 i, so the 32 threads of a warp read
neighbouring words and write neighbouring people. A tile is RECORDS x people. Every row is one repeat: the seconds, the bytes that have to cross the
card's memory (or the bus), and the multiply-adds. The numbers are made up; ``error`` is the largest difference from the same product in float64, as a
share of the largest value.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

PEOPLE = 100_352
"""100,000 people in whole groups of 512."""
RECORDS = 8_192
COLUMNS = 128
DIRECTIONS = 768
"""The directions kept of one chromosome's genotypes at 100,000 records."""
REPEATS = 5
BLOCK = 1_024
"""The records that a sweep steps together."""
HALF, SINGLE = 2, 0
"""``cudaDataType``."""
COMPUTE_SINGLE = 74
"""``cublasComputeType_t``: float32 sums of float16 factors, on the tensor cores."""

SOURCE = r"""
// Read: 16 bytes a step for each thread, neighbours beside each other. bytes read: 16 * steps * threads
extern "C" __global__ void read_all(const float4* __restrict__ from, float* __restrict__ out, const int steps, const long long threads)
{
    const long long thread = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    for (int step = 0; step < steps; ++step) { const float4 v = from[thread + step * threads]; sum += v.x + v.y + v.z + v.w; }
    if (sum == 1.2345f) out[0] = sum;
}

// Move: residual = residual + step, as a sweep changes every trait's residual. bytes: 32 read and 16 written an item
extern "C" __global__ void add_all(float4* __restrict__ to, const float4* __restrict__ from, const long long items)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= items) return;
    const float4 a = to[i], b = from[i];
    to[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

extern "C" __global__ void nothing() {}

// words[record][word] -> out[record][person], code - 1 in float16. bytes: n/4 read and 2n written a record of n people
extern "C" __global__ void decode_half(const unsigned* __restrict__ words, unsigned short* __restrict__ out, const long long count)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count) return;
    const unsigned word = words[at];
    unsigned short* const people = out + (at >> 5) * 512 + (at & 31);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const unsigned code = (word >> (2 * i)) & 3u;
        people[32 * i] = code == 0u ? 0xBC00 : code == 2u ? 0x3C00 : 0;
    }
}

extern "C" __global__ void decode_single(const unsigned* __restrict__ words, float* __restrict__ out, const long long count)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count) return;
    const unsigned word = words[at];
    float* const people = out + (at >> 5) * 512 + (at & 31);
    #pragma unroll
    for (int i = 0; i < 16; ++i) people[32 * i] = (float)((int)((word >> (2 * i)) & 3u) - 1);
}

__device__ __forceinline__ unsigned short whole_half(const int value)  // exact: |value| <= 2048
{
    if (value == 0) return 0;
    const unsigned bits = __float_as_uint((float)value);
    return (unsigned short)(((bits >> 16) & 0x8000u) | (((bits & 0x7FFFFFFFu) >> 13) - 0x1C000u));
}

// values[column][row] -> pieces[2 column + piece][row]: value = peak 2^-10 (high + 2^-11 low), both whole numbers of at most 1,024 in float16
extern "C" __global__ void split(const float* __restrict__ values, const float* __restrict__ peaks, unsigned short* __restrict__ pieces, const int rows, const int columns)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)rows * columns) return;
    const int column = (int)(at / rows), row = (int)(at % rows);
    const int whole = __float2int_rn(values[at] / peaks[column] * 2097152.0f), high = (whole + 1024) >> 11;
    pieces[(2LL * column) * rows + row] = whole_half(high);
    pieces[(2LL * column + 1) * rows + row] = whole_half(whole - (high << 11));
}

// sums[2 column + piece][row] -> values[column][row]
extern "C" __global__ void join(const float* __restrict__ sums, const float* __restrict__ peaks, float* __restrict__ values, const int rows, const int columns)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)rows * columns) return;
    const int column = (int)(at / rows), row = (int)(at % rows);
    const double high = sums[(2LL * column) * rows + row], low = sums[(2LL * column + 1) * rows + row];
    values[at] = (float)((high + low / 2048.0) * (double)peaks[column] / 1024.0);
}

// The product with the codes decoded in registers, no genotype written: out[column][person] = sum over records of (1 + code/4) values[record][column].
// A warp has 512 people and 8 columns, a block 64 columns. 128 multiply-adds, 32 integer operations and 3 loads a thread and record.
extern "C" __global__ void fused(const unsigned* __restrict__ words, const float* __restrict__ values, float* __restrict__ out, const int records, const int row_words, const int columns)
{
    const int lane = threadIdx.x & 31, first = blockIdx.y * 64 + (threadIdx.x >> 5) * 8;
    const unsigned* code = words + blockIdx.x * 32 + lane;
    const float4* given = (const float4*)(values + first);
    float sum[16][8];
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        #pragma unroll
        for (int c = 0; c < 8; ++c) sum[i][c] = 0.0f;
    for (int record = 0; record < records; ++record) {
        const unsigned word = *code;
        const float4 a = given[0], b = given[1];
        code += row_words;
        given += columns / 4;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned bits = i <= 10 ? word << (21 - 2 * i) : word >> (2 * i - 21);
            const float x = __uint_as_float((bits & 0x00600000u) | 0x3F800000u);
            sum[i][0] = fmaf(x, a.x, sum[i][0]); sum[i][1] = fmaf(x, a.y, sum[i][1]);
            sum[i][2] = fmaf(x, a.z, sum[i][2]); sum[i][3] = fmaf(x, a.w, sum[i][3]);
            sum[i][4] = fmaf(x, b.x, sum[i][4]); sum[i][5] = fmaf(x, b.y, sum[i][5]);
            sum[i][6] = fmaf(x, b.z, sum[i][6]); sum[i][7] = fmaf(x, b.w, sum[i][7]);
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c)
        #pragma unroll
        for (int i = 0; i < 16; ++i) out[(long long)(first + c) * row_words * 16 + blockIdx.x * 512 + 32 * i + lane] = sum[i][c];
}
"""


class Card:
    def __init__(self) -> None:
        import cupy

        self.cupy = cupy
        self.module = cupy.RawModule(code=SOURCE, options=("--std=c++14",))
        self.name = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()

    def launch(self, name: str, items: int, *arguments: Any, threads: int = 256) -> None:
        """One thread an item."""
        self.module.get_function(name)((-(-items // threads),), (threads,), arguments)

    def product(self, left: Any, right: Any, out: Any, across: bool) -> None:
        """out[column][row] = the float16 tile left[record][person] times right[column][.], over the records or (``across``) over the people."""
        cublas, handle = self.cupy.cuda.cublas, self.cupy.cuda.device.get_cublas_handle()
        cublas.setStream(handle, self.cupy.cuda.get_current_stream().ptr)
        one, zero = np.ones(1, np.float32), np.zeros(1, np.float32)
        records, people = left.shape
        cublas.gemmEx(
            handle, cublas.CUBLAS_OP_T if across else cublas.CUBLAS_OP_N, cublas.CUBLAS_OP_N, records if across else people, right.shape[0], people if across else records,
            one.ctypes.data, left.data.ptr, HALF, people, right.data.ptr, HALF, right.shape[1], zero.ctypes.data, out.data.ptr, SINGLE, out.shape[1], COMPUTE_SINGLE, -1,
        )

    def time(self, what: str, work: Callable[[], None], *, moved: float = 0.0, multiplied: float = 0.0, error: Callable[[], float] | None = None) -> None:
        stream = self.cupy.cuda.get_current_stream()
        work()
        stream.synchronize()
        for repeat in range(REPEATS):
            started = time.perf_counter()
            work()
            stream.synchronize()
            seconds = time.perf_counter() - started
            print(
                self.name, what, repeat, f"{seconds:.6f}", f"{moved / 1e9:.3f}", f"{multiplied / 1e9:.1f}", f"{moved / seconds / 1e9:.0f}",
                f"{multiplied / seconds / 1e12:.2f}", "" if error is None or repeat else f"{error():.1e}", sep="\t", flush=True,
            )


def memory(card: Card) -> None:
    cupy, size = card.cupy, 2**31
    first, second, out = cupy.ones(size // 4, np.float32), cupy.ones(size // 4, np.float32), cupy.zeros(1, np.float32)
    steps = 64
    card.time("memory, read", lambda: card.launch("read_all", size // 16 // steps, first, out, np.int32(steps), np.int64(size // 16 // steps)), moved=size)
    card.time("memory, y = y + x", lambda: card.launch("add_all", size // 16, first, second, np.int64(size // 16)), moved=3 * size)
    host = cupy.cuda.alloc_pinned_memory(size // 2)
    stream = cupy.cuda.get_current_stream()
    card.time("bus, to the card", lambda: first.data.copy_from_host_async(host.ptr, size // 2, stream), moved=size // 2)
    card.time("bus, to the host", lambda: first.data.copy_to_host_async(host.ptr, size // 2, stream), moved=size // 2)
    launches = 2_000

    def empty() -> None:
        for _launch in range(launches):
            card.launch("nothing", 256)

    card.time(f"{launches} launches of nothing", empty)


def products(card: Card) -> None:
    cupy = card.cupy
    row_words, people = PEOPLE // 16, PEOPLE
    generator = cupy.random.default_rng(1)
    # Two draws of a bit each: codes 0, 1 and 2 (never 3), at a frequency of a half.
    low, high = (generator.integers(0, 256, (RECORDS, 4 * row_words), dtype=np.uint8).view(np.uint32) for _ in range(2))
    words = (low & high & 0x55555555) << 1 | ((low ^ high) & 0x55555555)
    del low, high
    codes = cupy.empty((RECORDS, people), np.float16)
    count = np.int64(words.size)
    card.time("decode to float16", lambda: card.launch("decode_half", words.size, words, codes, count), moved=words.nbytes + codes.nbytes)

    def largest(found: Any, across: bool, right: Any, offset: float = 0.0) -> float:
        """Two columns against the same product in float64, a tile's eighth at a time."""
        given, wanted = right[:2].astype(np.float64), 0.0
        parts = []
        for start in range(0, RECORDS, RECORDS // 8):
            tile = codes[start : start + RECORDS // 8].astype(np.float64) + offset
            parts.append(given @ tile.T if across else given[:, start : start + RECORDS // 8] @ tile)
        wanted = cupy.concatenate(parts, axis=1) if across else sum(parts)
        return float(cupy.abs(found[:2] - wanted).max() / cupy.abs(wanted).max())

    for across in (False, True):
        given, made, way = (people, RECORDS, "X'u") if across else (RECORDS, people, "X v")
        right = generator.standard_normal((COLUMNS, given), dtype=np.float32)
        peaks = cupy.abs(right).max(axis=1)
        pieces, sums, out = cupy.empty((2 * COLUMNS, given), np.float16), cupy.empty((2 * COLUMNS, made), np.float32), cupy.empty((COLUMNS, made), np.float32)
        shape_in, shape_out = (np.int32(given), np.int32(COLUMNS)), (np.int32(made), np.int32(COLUMNS))

        def cut() -> None:
            card.launch("split", right.size, right, peaks, pieces, *shape_in)

        def whole() -> None:
            card.launch("decode_half", words.size, words, codes, count)
            cut()
            card.product(codes, pieces, sums, across)
            card.launch("join", out.size, sums, peaks, out, *shape_out)

        work = float(RECORDS) * people * COLUMNS
        card.time(f"{way}, split in two", cut, moved=2 * right.nbytes)
        for columns in (32, 128, 256):
            card.time(
                f"{way}, float16, {columns} columns", lambda: card.product(codes, pieces[:columns], sums[:columns], across), moved=codes.nbytes,
                multiplied=work * columns / COLUMNS,
            )
        few_given, few_made = (given, BLOCK) if across else (BLOCK, made)
        few, found = pieces.ravel()[: 2 * COLUMNS * few_given].reshape(-1, few_given), sums.ravel()[: 2 * COLUMNS * few_made].reshape(-1, few_made)
        card.time(
            f"{way}, float16, {2 * COLUMNS} columns, {BLOCK} records", lambda: card.product(codes[:BLOCK], few, found, across), moved=codes[:BLOCK].nbytes,
            multiplied=2.0 * BLOCK * people * COLUMNS,
        )
        card.time(f"{way}, {COLUMNS} traits from 2 bits in two float16 pieces", whole, moved=words.nbytes + 2 * codes.nbytes, multiplied=work, error=lambda: largest(out, across, right))
        del pieces, sums
        if not across:
            values = cupy.ascontiguousarray(right.T)

            def direct() -> None:
                card.module.get_function("fused")((people // 512, COLUMNS // 64), (256,), (words, values, out, np.int32(RECORDS), np.int32(row_words), np.int32(COLUMNS)))

            card.time(
                f"{way}, {COLUMNS} traits decoded in registers, float32", direct, moved=words.nbytes * 2, multiplied=work,
                error=lambda: largest(4.0 * (out - right.sum(axis=1)[:, None]), across, right, offset=1.0),
            )
            del values
        del right, out
    del codes
    cupy.get_default_memory_pool().free_all_blocks()

    for dtype, records in ((np.float32, RECORDS // 2), (np.float64, RECORDS // 4)):
        tile = cupy.empty((records, people), np.float32)
        card.launch("decode_single", records * row_words, words, tile, np.int64(records * row_words))
        tile = tile.astype(dtype)
        for across in (False, True):
            given, made, way = (people, records, "X'u") if across else (records, people, "X v")
            right, out = generator.standard_normal((COLUMNS, given), dtype=dtype), cupy.empty((COLUMNS, made), dtype)
            card.time(
                f"{way}, {np.dtype(dtype).name}, {COLUMNS} columns, {records} records", lambda: cupy.matmul(right, tile.T if across else tile, out=out), moved=tile.nbytes,
                multiplied=float(records) * people * COLUMNS,
            )
        del tile, right, out
        cupy.get_default_memory_pool().free_all_blocks()

    from sv_pgs.genotype_buffers import int8_products

    tile = generator.integers(-1, 2, (RECORDS, people), dtype=np.int8)
    right, out = generator.integers(-127, 128, (COLUMNS, people), dtype=np.int8), cupy.empty((COLUMNS, RECORDS), np.int32)
    card.time(f"X'u, int8, {COLUMNS} columns, one digit", lambda: int8_products(cupy, tile, right, out), moved=tile.nbytes, multiplied=float(RECORDS) * people * COLUMNS)


def grams(card: Card) -> None:
    """One disease's Z'WZ, and the genotypes' own Gram, which no disease changes."""
    cupy = card.cupy
    generator = cupy.random.default_rng(2)
    for rows, dtype in ((DIRECTIONS, np.float16), (DIRECTIONS, np.float32), (RECORDS, np.float16)):
        tile = generator.integers(-1, 2, (rows, PEOPLE), dtype=np.int8).astype(dtype)
        out = cupy.empty((rows, rows), np.float32)
        work = (lambda: card.product(tile, tile, out, True)) if dtype is np.float16 else (lambda: cupy.matmul(tile, tile.T, out=out))
        card.time(f"Gram of {rows} rows, {np.dtype(dtype).name}", work, moved=tile.nbytes, multiplied=float(rows) ** 2 * PEOPLE)
        del tile, out
        cupy.get_default_memory_pool().free_all_blocks()


def main() -> None:
    card = Card()
    print("card", "what", "repeat", "seconds", "gigabytes", "giga_multiply_adds", "gigabytes_a_second", "tera_multiply_adds_a_second", "error", sep="\t", flush=True)
    memory(card)
    card.cupy.get_default_memory_pool().free_all_blocks()
    products(card)
    card.cupy.get_default_memory_pool().free_all_blocks()
    grams(card)


if __name__ == "__main__":
    main()
