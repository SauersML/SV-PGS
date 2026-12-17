// The genotypes of one block of records times many columns, there (X d) and back (X' r), with every column's own weights of the people.
//
// The genotypes come packed (packed.h). A block is decoded once a pass into ``tile`` [record][person], float16, and multiplied both ways by cuBLAS: CUDA C has no instruction for the tensor cores. A code is exact in float16, and the
// other factor goes in two whole numbers of 11 bits: value = peak 2^-10 (high + 2^-11 low). The sums of whole genotypes are whole numbers too, exact
// in float32 below 2^24, so there a column's result doesn't depend on the columns beside it. Where 11 bits are enough, one piece halves the work.
//
// Shapes: people arrays [column][person], record arrays [column][record], pieces and sums [parts column + piece][.] with ``parts`` = 1 or 2; N people in whole GROUPs of 512,
// those past the last with weight 0. X = (tile - mean) / scale. The tile holds code / 127 + shift of a whole genotype and (code + 127 shift) / 128 of a
// dosage, with the shift, -1, 0 or 1, that makes a rare allele's usual genotype 0: its few carriers are then summed by themselves, where a sum of
// everybody's -1 would leave its variance as a small difference of large numbers.
//
// Bytes for a block of B records with F codes that are no whole genotype, and D columns: decode N B / 4 + F in, 2 N B out; ``move`` 20 N D in, 4 N D out; ``cut_people`` 8 N D in, 8 N D
// out. The products read 2 N B each. At 128 columns the 1,024 multiply-adds of two pieces both ways stand against 6 bytes a genotype.
//
// COVARIATES is a constant of the caller, the only one.

#include "packed.h"

#define WHOLE 2097152.0f  // 2^21: a column's peak in low's unit

__device__ __forceinline__ unsigned short half_of(const int value)  // exact for |value| <= 2048
{
    const unsigned bits = __float_as_uint((float)value);
    return value == 0 ? 0 : (unsigned short)(((bits >> 16) & 0x8000u) | (((bits & 0x7FFFFFFFu) >> 13) - 0x1C000u));
}

__device__ __forceinline__ void cut(const float value, const float per_peak, unsigned short* const high_place, unsigned short* const low_place)
{
    const int whole = __float2int_rn(value * per_peak), high = (whole + 1024) >> 11;
    *high_place = half_of(high);
    *low_place = half_of(whole - high * 2048);
}

// The same form with each piece rounded to its own first 11 digits, so that a value far below the peak keeps all of single precision's. The sums
// are then no whole numbers: for sums whose terms all have one sign, where the largest term says nothing about the others' weight.
// ``upwards``, below 2^13, is added to the 13 digits that go: half of 2^13 rounds to the nearest.
#define NEAREST 0x1000u
__device__ __forceinline__ float first_digits(const float value, unsigned short* const place, const unsigned upwards = NEAREST)
{
    const unsigned bits = __float_as_uint(value) + upwards, size = bits & 0x7FFFFFFFu;
    const bool any = size >= 0x38800000u;  // float16's least normal number, 2^-14
    *place = any ? (unsigned short)(((bits >> 16) & 0x8000u) | ((size >> 13) - 0x1C000u)) : 0;
    return any ? __uint_as_float(bits & 0xFFFFE000u) : 0.0f;
}

__device__ __forceinline__ void cut_finely(const float value, const float per_peak, unsigned short* const high_place, unsigned short* const low_place)
{
    const float scaled = value * (per_peak / 2048.0f), high = first_digits(scaled, high_place);
    first_digits((scaled - high) * 2048.0f, low_place);
}

// What ``decode`` writes: the values, or their squares as the sum of two numbers that float16 holds exactly (of a whole genotype the first is all).
#define VALUES 0
#define SQUARES 1
#define SQUARES_LOW 2

__device__ __forceinline__ unsigned short whole_of(const int value, const int what)
{
    return half_of(what == VALUES ? value : what == SQUARES ? value * value : 0);
}

__device__ __forceinline__ unsigned short dosage_of(const int code, const int what)
{
    const int square = code * code, whole = what == VALUES ? code : what == SQUARES ? square >> 8 : square & 255;
    return whole == 0 ? 0 : half_of(whole) - ((what == VALUES ? 7u : what == SQUARES ? 6u : 14u) << 10);
}

// Records of a packed piece into the tile: ``records[i]`` into row ``rows[i]``. ``ways[i]`` is 4 (shift + 1), 2 more where the record is negated and 1 more where
// one of its codes is no whole genotype. The people past the ``counted`` ones get 0.
extern "C" __global__ void decode(
    const unsigned* const words, const unsigned* const ahead, const long long* const first, const signed char* const others, const int* const records,
    const int* const rows, const int* const ways, ushort4* const tile, const long long count, const int row_words, const int counted, const int what)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count) return;
    const int number = (int)(at / row_words), place = (int)(at % row_words), record = records[number], way = ways[number];
    const long long from = (long long)record * row_words + place;
    const unsigned word = words[from];
    unsigned held = __popc(others_in(word));
    const signed char* other = others + first[record] + ahead[from / 32] + held_before(threadIdx.x & 31, &held);
    const int sign = way & 2 ? -1 : 1, shift = (way >> 2) - 1, real = counted - 16 * place;
    unsigned short usual[3], values[16];
    #pragma unroll
    for (int copies = 0; copies < 3; ++copies) {
        const int value = sign * (copies - 1) + shift;
        usual[copies] = way & 1 ? dosage_of(127 * value, what) : whole_of(value, what);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const unsigned copies = (word >> (2 * i)) & 3u;
        values[i] = copies == 0u ? usual[0] : copies == 1u ? usual[1] : copies == 2u ? usual[2] : dosage_of(sign * (int)*other++ + 127 * shift, what);
        if (i >= real) values[i] = 0;
    }
    ushort4* const people = tile + ((long long)rows[number] * row_words + place) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) people[k] = make_ushort4(values[4 * k], values[4 * k + 1], values[4 * k + 2], values[4 * k + 3]);
}

// One piece alone: a value's own first 11 digits.
__device__ __forceinline__ void cut_briefly(const float value, const float per_peak, unsigned short* const place, const unsigned upwards = NEAREST)
{
    first_digits(value * (per_peak / 2048.0f), place, upwards);
}

// How a value is cut: in two pieces, coarsely or finely, or in one.
#define COARSELY 0
#define FINELY 1
#define BRIEFLY 2

// What the sums of a column's pieces add up to, in units of its peak / 1024.
__device__ __forceinline__ double joined(const float* const sums, const long long lead, const int parts) { return parts == 1 ? (double)sums[0] : (double)sums[0] + (double)sums[lead] / 2048.0; }

// The steps d of the block's records as the factor of X d: pieces of d / scale, their peak, and the column's centre = sum of mean d / scale.
// One block a column, ``lead`` from one column of the steps to the next.
extern "C" __global__ void cut_records(
    const double* const steps, const long long lead, const float* const means, const float* const scales, const int records,
    const int cutting, unsigned short* const pieces, float* const peaks, double* const centres)
{
    __shared__ double centre_of[32];
    __shared__ float peak_of[32];
    const int column = blockIdx.x, thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
    const double* const given = steps + column * lead;
    double centre = 0.0;
    float peak = 0.0f;
    for (int record = thread; record < records; record += blockDim.x) {
        const double share = given[record] / (double)scales[record];
        centre += share * (double)means[record];
        peak = fmaxf(peak, fabsf((float)share));
    }
    #pragma unroll
    for (int apart = 16; apart > 0; apart /= 2) {
        centre += __shfl_xor_sync(0xFFFFFFFFu, centre, apart);
        peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, apart));
    }
    if (lane == 0) { centre_of[warp] = centre; peak_of[warp] = peak; }
    __syncthreads();
    centre = 0.0;
    for (int other = 0; other < blockDim.x / 32; ++other) { centre += centre_of[other]; peak = fmaxf(peak, peak_of[other]); }
    const float per_peak = peak > 0.0f ? WHOLE / peak : 0.0f;
    unsigned short* const high = pieces + (cutting == BRIEFLY ? 1LL : 2LL) * column * records;
    for (int record = thread; record < records; record += blockDim.x) {
        const float share = (float)(given[record] / (double)scales[record]);
        if (cutting == BRIEFLY) cut_briefly(share, per_peak, high + record);
        else if (cutting == FINELY) cut_finely(share, per_peak, high + record, high + records + record);
        else cut(share, per_peak, high + record, high + records + record);
    }
    if (thread == 0) { peaks[column] = peak; centres[column] = centre; }
}

// r = r - w (X d), and what the next step needs of the new r, a CHUNK of people to a block:
// kept [column][chunk][3 + COVARIATES] = largest |r|, sum of r, sum of w (X d)^2, C'r. ``again``: right after another move, a column without a step
// has all that already.
#define CHUNK 8192
#define PARTS (3 + COVARIATES)
extern "C" __global__ void move(
    const float* const sums, const float* const peaks, const double* const centres, const float* const weights, const int* const owner,
    const float* const covariates, float* const residuals, double* const kept, const int people, const int chunks, const int again,
    const int parts)
{
    __shared__ double part_of[8][PARTS];
    const int column = blockIdx.x, chunk = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (again && peaks[column] == 0.0f) return;
    const float* const own = sums + (long long)parts * column * people;
    const float* const weight = weights + (long long)owner[column] * people;
    float* const residual = residuals + (long long)column * people;
    const double unit = (double)peaks[column] / 1024.0, centre = centres[column];
    double part[PARTS];
    #pragma unroll
    for (int i = 0; i < PARTS; ++i) part[i] = 0.0;
    const int last = min((chunk + 1) * CHUNK, people);
    for (int person = chunk * CHUNK + threadIdx.x; person < last; person += blockDim.x) {
        const float line = (float)(unit * joined(own + person, people, parts) - centre), share = weight[person] * line;
        const float now = residual[person] - share;
        residual[person] = now;
        part[0] = fmax(part[0], fabs((double)now));
        part[1] += (double)now;
        part[2] += (double)share * (double)line;
        #pragma unroll
        for (int i = 0; i < COVARIATES; ++i) part[3 + i] += (double)covariates[(long long)i * people + person] * (double)now;
    }
    #pragma unroll
    for (int i = 0; i < PARTS; ++i) {
        #pragma unroll
        for (int apart = 16; apart > 0; apart /= 2) {
            const double other = __shfl_xor_sync(0xFFFFFFFFu, part[i], apart);
            part[i] = i ? part[i] + other : fmax(part[i], other);
        }
        if (lane == 0) part_of[warp][i] = part[i];
    }
    __syncthreads();
    if (threadIdx.x < PARTS) {
        const int i = threadIdx.x;
        double sum = 0.0;
        for (int other = 0; other < 8; ++other) sum = i ? sum + part_of[other][i] : fmax(sum, part_of[other][i]);
        kept[((long long)column * chunks + chunk) * PARTS + i] = sum;
    }
}

// The covariates' step a = (C'WC)^-1 C'r of each column, and with it r's peak, its sum, and the exact curvature d'X'WXd of the last move.
// ``inverses`` [disease][COVARIATES][COVARIATES], ``weighted`` [disease][COVARIATES] = C'w. A thread a column.
extern "C" __global__ void covariate_steps(
    const double* const kept, const double* const inverses, const double* const weighted, const int* const owner, const int columns, const int chunks,
    float* const steps, float* const peaks, double* const totals, double* const curvatures)
{
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    double part[PARTS];
    #pragma unroll
    for (int i = 0; i < PARTS; ++i) part[i] = 0.0;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const double* const given = kept + ((long long)column * chunks + chunk) * PARTS;
        #pragma unroll
        for (int i = 0; i < PARTS; ++i) part[i] = i ? part[i] + given[i] : fmax(part[i], given[i]);
    }
    const double* const inverse = inverses + (long long)owner[column] * COVARIATES * COVARIATES;
    for (int i = 0; i < COVARIATES; ++i) {
        double step = 0.0;
        for (int j = 0; j < COVARIATES; ++j) step += inverse[i * COVARIATES + j] * part[3 + j];
        steps[column * COVARIATES + i] = (float)step;
        part[1] -= step * weighted[owner[column] * COVARIATES + i];
        part[2] -= step * part[3 + i];
    }
    peaks[column] = (float)part[0];
    totals[column] = part[1];
    curvatures[column] = part[2];
}

// r = r - w (C a), and r as the factor of X'r. The peak is from before this step: float16 holds the pieces up to twice of it.
extern "C" __global__ void cut_people(
    float* const residuals, const float* const weights, const int* const owner, const float* const covariates, const float* const steps,
    const float* const peaks, unsigned short* const pieces, const int people, const int parts)
{
    const int column = blockIdx.y, person = blockIdx.x * blockDim.x + threadIdx.x;
    if (person >= people) return;
    const float* const step = steps + column * COVARIATES;
    float line = 0.0f;
    #pragma unroll
    for (int i = 0; i < COVARIATES; ++i) line = fmaf(step[i], covariates[(long long)i * people + person], line);
    const long long at = (long long)column * people + person;
    const float now = residuals[at] - weights[(long long)owner[column] * people + person] * line;
    residuals[at] = now;
    unsigned short* const high = pieces + (long long)parts * column * people + person;
    const float per_peak = peaks[column] > 0.0f ? WHOLE / peaks[column] : 0.0f;
    if (parts == 1) cut_briefly(now, per_peak, high);
    else cut(now, per_peak, high, high + people);
}

// products [column][record] = x'r from the sums of the pieces and r's own sum, ``lead`` from one column to the next.
extern "C" __global__ void join_records(
    const float* const sums, const float* const peaks, const double* const totals, const float* const means, const float* const scales,
    const int records, const int columns, double* const products, const long long lead, const int parts)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)records * columns) return;
    const int column = (int)(at / records), record = (int)(at % records);
    const double found = (double)peaks[column] / 1024.0 * joined(sums + (long long)parts * column * records + record, records, parts);
    products[column * lead + record] = (found - (double)means[record] * totals[column]) / (double)scales[record];
}

// Weights as the factor of X'(.), columns ``first`` on: every disease's w, finely, since a rare allele's few carriers may have small weights and all
// terms have one sign; or ``by_covariate`` every disease's w times each covariate, briefly: with u the covariates made orthonormal at the weights, that
// moves x'Wx by about 2^-10 |u'Wx| (sum of w x^2 |u|^2)^1/2, which is nothing among thousands of people. Many people can have one and the same product,
// which the nearest number would miss in the same direction for all of them: each person's is rounded up as often as it is close to the upper one instead,
// by multiples of the golden section, which fill the unit evenly.
extern "C" __global__ void cut_weights(
    const float* const weights, const float* const covariates, const float* const peaks, const int first, const int by_covariate, const int people, unsigned short* const pieces)
{
    const int column = blockIdx.y, person = blockIdx.x * blockDim.x + threadIdx.x, number = first + column;
    if (person >= people) return;
    const float per_peak = peaks[number] > 0.0f ? WHOLE / peaks[number] : 0.0f;
    if (by_covariate) {
        const float weight = weights[(long long)(number / COVARIATES) * people + person];
        const unsigned upwards = (unsigned)person * 2654435769u >> 19;
        cut_briefly(weight * covariates[(long long)(number % COVARIATES) * people + person], per_peak, pieces + (long long)column * people + person, upwards);
    } else {
        unsigned short* const high = pieces + (2LL * column) * people + person;
        cut_finely(weights[(long long)number * people + person], per_peak, high, high + people);
    }
}

// found [first + column][record] += the sums of the pieces, in the tile's own units.
extern "C" __global__ void join_sums(
    const float* const sums, const float* const peaks, const int first, const int parts, const int records, const int columns, double* const found)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)records * columns) return;
    const int column = (int)(at / records);
    found[(long long)first * records + at] += (double)peaks[first + column] / 1024.0 * joined(sums + (long long)parts * column * records + at % records, records, parts);
}

// squares [record][disease] = x'Wx less the covariates' part, from first and second [disease][record] = w'tile and w'tile^2, and
// across [disease][COVARIATES][record] = (w C)'tile. ``weighted`` and ``inverses`` as in ``covariate_steps``, and ``totals`` [disease] = sum of w.
// It is 0 where no more is left than half of single precision's digits, 2^-11.5 of x'Wx: the covariates span such a record.
// regressions [record][disease][COVARIATES] = (C'WC)^-1 C'Wx.
extern "C" __global__ void square_up(
    const double* const first, const double* const second, const double* const across, const double* const weighted, const double* const inverses, const double* const totals,
    const float* const means, const float* const scales, const int records, const int diseases, double* const squares, float* const regressions)
{
    const int record = blockIdx.x * blockDim.x + threadIdx.x, disease = blockIdx.y;
    if (record >= records) return;
    const double* const sums = across + (long long)disease * COVARIATES * records + record;
    const long long at = (long long)disease * records + record;
    const double* const inverse = inverses + (long long)disease * COVARIATES * COVARIATES;
    const double mean = means[record], scale = scales[record];
    double cross[COVARIATES], left = (second[at] - mean * (2.0 * first[at] - mean * totals[disease])) / (scale * scale);
    const double whole = left;
    #pragma unroll
    for (int i = 0; i < COVARIATES; ++i) cross[i] = (sums[(long long)i * records] - mean * weighted[disease * COVARIATES + i]) / scale;
    for (int i = 0; i < COVARIATES; ++i) {
        double regression = 0.0;
        for (int j = 0; j < COVARIATES; ++j) regression += inverse[i * COVARIATES + j] * cross[j];
        left -= cross[i] * regression;
        regressions[((long long)record * diseases + disease) * COVARIATES + i] = (float)regression;
    }
    squares[(long long)record * diseases + disease] = left > 3.4526698e-4 * whole ? left : 0.0;
}
