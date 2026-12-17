// The packed genotypes (packed.h) times a few columns, there (X d) and back (X'r), decoded in registers: no tile is written.
//
// A tile (genotypes.cu) costs its writing and a reading each way however few the columns are, 2 bytes a genotype each time, where the packed words are a
// quarter of a byte. Here a genotype takes three operations to decode and one for each column, in single precision, so with many columns the tile wins.
//
// A block of 256 threads takes 512 people, COLUMNS columns and one packed piece's records, an eighth for each warp; a thread has 16 people in registers. A
// value x is a quarter of the tile's, with the usual genotype 0 as there: a code's two bits in places 21 and 22 of 1.0f make 1, 1.25 or 1.5, less the usual
// one's. Codes that are no whole genotype come from their list. ``times_of`` makes x the tile's: 4 or, where a record has such codes, 4 x 127 / 128, and the sign.
//
// Bytes for a block of B records, N people, D columns: N B / 4 and the listed codes for every COLUMNS columns each way; back 4 N D more and N B D / 128 of partial
// sums, there 16 N D and more for each further piece. Operations: N B (3 + D) each way.
//
// Constants from the caller: COLUMNS (1, 2, 4 or 8) and COVARIATES.
// Shapes: residuals, weights, image [column][person]; pulls [column][record] from the group's first record on; sums [column][512 people][record of the block].

#include "packed.h"
#include "moves.h"

#define GROUP 512
#define WARPS 8
#define AT_ONCE (32 / COLUMNS)  // the records that ``back`` sums up together: with all columns 32 sums, one for each lane in the end
#define FETCHED (AT_ONCE < 8 ? AT_ONCE : 8)  // those whose people a thread fetches together

// A thread's 16 people of one record, in its ``way`` (genotypes.cu): ``codes``, with the usual genotype wherever ``left`` marks a listed code, and the next one of those,
// which ``other`` points to.
struct Sixteen { unsigned codes, left; int way, next; const signed char* other; };

__device__ __forceinline__ int usual_of(const int way) { return way & 2 ? way >> 2 : 2 - (way >> 2); }

__device__ __forceinline__ float times_of(const int way) { return (way & 2 ? -4.0f : 4.0f) * (way & 1 ? 0.9921875f : 1.0f); }

// The first ``many`` of FETCHED records, for all of which a warp waits twice: for their words and places in the list, and for the first listed codes. Record after record
// it would do little else, since a dosage's warp nearly always has a listed code.
__device__ __forceinline__ void fetch(
    Sixteen* const of, const unsigned* const words, const unsigned* const ahead, const long long* const first, const signed char* const others, const int* const records,
    const int* const ways, const int many, const int group, const int groups)
{
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int b = 0; b < FETCHED; ++b) {
        const int here = b < many ? b : 0;
        const long long record = records[here], at = record * groups + group;
        of[b].way = ways[here];
        of[b].codes = words[at * 32 + lane];
        of[b].other = others + first[record] + ahead[at];
    }
    #pragma unroll
    for (int b = 0; b < FETCHED; ++b) {
        of[b].left = 0u;
        if (!(of[b].way & 1)) continue;
        of[b].left = others_in(of[b].codes);
        of[b].codes ^= of[b].left * (3u ^ (unsigned)usual_of(of[b].way));
        unsigned held = __popc(of[b].left);
        of[b].other += held_before(lane, &held);
    }
    #pragma unroll
    for (int b = 0; b < FETCHED; ++b) of[b].next = of[b].left ? *of[b].other : 0;
}

__device__ __forceinline__ float value_of(const Sixteen& of, const int i)
{
    const unsigned bits = i <= 10 ? of.codes << (21 - 2 * i) : of.codes >> (2 * i - 21);
    return __uint_as_float((bits & 0x00600000u) | 0x3F800000u) - (1.0f + 0.25f * (float)usual_of(of.way));
}

// The next listed code's person, and its ``value``.
__device__ __forceinline__ int next_listed(Sixteen& of, float* const value)
{
    const int i = (__ffs((int)of.left) - 1) / 2;
    *value = (float)(of.next + 127 * (1 - usual_of(of.way))) * (1.0f / 508.0f);
    of.left &= of.left - 1;
    if (of.left) of.next = *++of.other;
    return i;
}

// Each record's x'r over every 512 people by themselves. ``records`` of the piece go to ``rows`` of the block, in their ``ways`` (genotypes.cu).
extern "C" __global__ void back(
    const unsigned* const words, const unsigned* const ahead, const long long* const first, const signed char* const others, const int* const records,
    const int* const rows, const int* const ways, const float* const residuals, float* const sums, const int count, const int groups, const int columns, const int lead)
{
    __shared__ float held[COLUMNS][GROUP];
    const int lane = threadIdx.x & 31, chunk = blockIdx.x * COLUMNS, group = blockIdx.y;
    for (int at = threadIdx.x; at < COLUMNS * GROUP; at += 32 * WARPS) {
        const int column = chunk + at / GROUP;
        held[at / GROUP][at % GROUP] = column < columns ? residuals[((long long)column * groups + group) * GROUP + at % GROUP] : 0.0f;
    }
    __syncthreads();
    float r[COLUMNS][16];
    #pragma unroll
    for (int k = 0; k < COLUMNS; ++k)
        #pragma unroll
        for (int i = 0; i < 16; ++i) r[k][i] = held[k][16 * lane + i];
    for (int start = (threadIdx.x >> 5) * AT_ONCE; start < count; start += WARPS * AT_ONCE) {
        float sum[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) sum[j] = 0.0f;
        #pragma unroll
        for (int from = 0; from < AT_ONCE; from += FETCHED) {
            const int many = count - start - from;
            if (many <= 0) continue;
            Sixteen of[FETCHED];
            fetch(of, words, ahead, first, others, records + start + from, ways + start + from, many, group, groups);
            #pragma unroll
            for (int b = 0; b < FETCHED; ++b) {
                if (b >= many) continue;
                float* const own = sum + (from + b) * COLUMNS;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float x = value_of(of[b], i);
                    #pragma unroll
                    for (int k = 0; k < COLUMNS; ++k) own[k] = fmaf(x, r[k][i], own[k]);
                }
                while (of[b].left) {
                    float x;
                    const int i = next_listed(of[b], &x);
                    #pragma unroll
                    for (int k = 0; k < COLUMNS; ++k) own[k] = fmaf(x, held[k][16 * lane + i], own[k]);
                }
                #pragma unroll
                for (int k = 0; k < COLUMNS; ++k) own[k] *= times_of(of[b].way);
            }
        }
        // Each step halves the sums a lane has and doubles the lanes they are of: in the end a lane has the one of its own number, over all 32.
        #pragma unroll
        for (int apart = 16; apart > 0; apart /= 2)
            #pragma unroll
            for (int j = 0; j < apart; ++j) {
                const float lower = sum[j], upper = sum[j + apart];
                const bool high = lane & apart;
                sum[j] = (high ? upper : lower) + __shfl_xor_sync(0xFFFFFFFFu, high ? lower : upper, apart);
            }
        const int at = start + lane / COLUMNS, column = chunk + lane % COLUMNS;
        if (at < count && column < columns) sums[((long long)column * groups + group) * lead + rows[at]] = sum[0];
    }
}

// products [column][record] = x'r of a block's records, ``lead`` from one column to the next, as ``join_records`` in genotypes.cu.
extern "C" __global__ void join_groups(
    const float* const sums, const double* const totals, const float* const means, const float* const scales, const int records, const int columns, const int groups,
    double* const products, const long long lead)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)records * columns) return;
    const int column = (int)(at / records), record = (int)(at % records);
    double found = 0.0;
    for (int group = 0; group < groups; ++group) found += (double)sums[((long long)column * groups + group) * records + record];
    products[column * lead + record] = (found - (double)means[record] * totals[column]) / (double)scales[record];
}

// The steps d of a group's records as pulls: d / scale by its peak, whole numbers of 2^-21 where ``propose`` (chain.cu) made them. ``peaks`` and ``centres`` as in ``cut_records``.
extern "C" __global__ void pull(
    const double* const steps, const long long lead, const float* const means, const float* const scales, const int records, float* const pulls, float* const peaks,
    double* const centres)
{
    const int column = blockIdx.x;
    const double* const given = steps + column * lead;
    double centre;
    const float peak = peak_of_steps(given, means, scales, records, &centre);
    for (int record = threadIdx.x; record < records; record += blockDim.x)
        pulls[(long long)column * records + record] = peak > 0.0f ? (float)(given[record] / (double)scales[record] / (double)peak) : 0.0f;
    if (threadIdx.x == 0) { peaks[column] = peak; centres[column] = centre; }
}

// A thread's i-th person among a block's 512 where the warps' sums meet: the lanes side by side, since 128 bytes apart they would all wait for one bank.
#define PLACE(lane, i) (32 * (i) + (lane))

// The warps' sums meet as whole numbers of 2^-40, in which the order of the additions doesn't count. |x times pull| is at most 2, so 2^11 records leave them below 2^52.
__device__ __forceinline__ void meet(long long* const place, const float value)
{
    atomicAdd((unsigned long long*)place, (unsigned long long)__float2ll_rn(value * 1099511627776.0f));
}

// r = r - w (X d) for the pulls of a group's records, one packed piece after the other: ``image`` has the pieces' X d so far from the first (``begins``) on, and
// with the last (``ends``) r moves. kept [column][512 people][PARTS] are the sums that ``covariate_steps`` takes. ``again`` as in ``move`` of genotypes.cu.
extern "C" __global__ void there(
    const unsigned* const words, const unsigned* const ahead, const long long* const first, const signed char* const others, const int* const records,
    const int* const rows, const int* const ways, const float* const pulls, const float* const peaks, const double* const centres, long long* const image,
    const float* const weights, const int* const owner, const float* const* const covariates, float* const residuals, double* const kept, const int count, const int groups,
    const int columns, const int lead, const int begins, const int ends, const int again)
{
    __shared__ long long line_of[COLUMNS][GROUP];
    __shared__ double part_of[WARPS][PARTS];
    const int lane = threadIdx.x & 31, chunk = blockIdx.x * COLUMNS, group = blockIdx.y, people = groups * GROUP;
    bool moves[COLUMNS], any = false;
    #pragma unroll
    for (int k = 0; k < COLUMNS; ++k) { moves[k] = chunk + k < columns && !(again && peaks[chunk + k] == 0.0f); any |= moves[k]; }
    if (!any) return;
    for (int at = threadIdx.x; at < COLUMNS * GROUP; at += 32 * WARPS) {
        const int column = chunk + at / GROUP;
        line_of[at / GROUP][at % GROUP] = begins || column >= columns ? 0 : image[(long long)column * people + group * GROUP + at % GROUP];
    }
    __syncthreads();
    float line[COLUMNS][16];
    #pragma unroll
    for (int k = 0; k < COLUMNS; ++k)
        #pragma unroll
        for (int i = 0; i < 16; ++i) line[k][i] = 0.0f;
    // A warp takes 32 records in a row whatever COLUMNS is, so that a column's bits don't depend on its company.
    for (int start = threadIdx.x >> 5 << 5; start < count; start += (start + FETCHED) % 32 ? FETCHED : 32 * (WARPS - 1) + FETCHED) {
        float pull[FETCHED][COLUMNS];
        #pragma unroll
        for (int b = 0; b < FETCHED; ++b)
            #pragma unroll
            for (int k = 0; k < COLUMNS; ++k) pull[b][k] = start + b < count && moves[k] ? pulls[(long long)(chunk + k) * lead + rows[start + b]] : 0.0f;
        Sixteen of[FETCHED];
        fetch(of, words, ahead, first, others, records + start, ways + start, count - start, group, groups);
        #pragma unroll
        for (int b = 0; b < FETCHED; ++b) {
            bool pulled = false;
            #pragma unroll
            for (int k = 0; k < COLUMNS; ++k) { pulled |= pull[b][k] != 0.0f; pull[b][k] *= times_of(of[b].way); }
            if (!pulled) continue;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float x = value_of(of[b], i);
                #pragma unroll
                for (int k = 0; k < COLUMNS; ++k) line[k][i] = fmaf(x, pull[b][k], line[k][i]);
            }
            while (of[b].left) {
                float x;
                const int i = next_listed(of[b], &x);
                #pragma unroll
                for (int k = 0; k < COLUMNS; ++k) meet(&line_of[k][PLACE(lane, i)], x * pull[b][k]);
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < COLUMNS; ++k)
        #pragma unroll
        for (int i = 0; i < 16; ++i) meet(&line_of[k][PLACE(lane, i)], line[k][i]);
    __syncthreads();
    if (!ends) {
        for (int at = threadIdx.x; at < COLUMNS * GROUP; at += 32 * WARPS)
            if (chunk + at / GROUP < columns) image[(long long)(chunk + at / GROUP) * people + group * GROUP + at % GROUP] = line_of[at / GROUP][at % GROUP];
        return;
    }
    for (int k = 0; k < COLUMNS; ++k) {
        if (!moves[k]) continue;
        const int column = chunk + k;
        const double unit = (double)peaks[column] / 1099511627776.0, centre = centres[column];
        const long long* const own = line_of[k];
        double part[PARTS];
        take_off(
            [=](const int person) { return (float)(unit * (double)own[PLACE(person % GROUP / 16, person % 16)] - centre); }, group * GROUP + threadIdx.x, (group + 1) * GROUP, 32 * WARPS,
            weights + (long long)owner[column] * people, covariates[owner[column]], people, residuals + (long long)column * people, part);
        keep(part, part_of, kept + ((long long)column * groups + group) * PARTS);
    }
}
