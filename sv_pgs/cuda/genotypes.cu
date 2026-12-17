// The genotypes of one block of records times many columns, there (X d) and back (X' r), with every column's own weights of the people.
//
// The codes stay on the card, each record at 2 bits (whole genotypes) or 8 (dosages, copy numbers). A block is decoded once a pass into ``tile``
// [record][person], float16, and multiplied both ways by cuBLAS: CUDA C has no instruction for the tensor cores. A code is exact in float16, and the
// other factor goes in two whole numbers of 11 bits: value = peak 2^-10 (high + 2^-11 low). The sums of whole genotypes are whole numbers too, exact
// in float32 below 2^24, so there a column's result doesn't depend on the columns beside it.
//
// Shapes: people arrays [column][person], record arrays [column][record], pieces and sums [2 column + piece][.]; N people in whole GROUPs of 512,
// those past the last with weight 0. X = (tile - mean) / scale, where the tile holds -1, 0 and 1 of a whole genotype and code / 128 of a dosage.
//
// Bytes for a block of B records and D columns: decode N B / 4 to N B in, 2 N B out; ``move`` 20 N D in, 4 N D out; ``cut_people`` 8 N D in, 8 N D
// out. The products read 2 N B each. At 128 columns the 1,024 multiply-adds of two pieces both ways stand against 6 bytes a genotype.
//
// COVARIATES is a constant of the caller, the only one.

#define GROUP 512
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

// Person 512 g + 32 i + l is in word 32 g + l at bit 2 i, so a warp reads neighbouring words and writes neighbouring people.
// ``dosage[record]`` becomes 1 where a code is not a whole genotype: such a record keeps its 8 bits.
extern "C" __global__ void pack(const signed char* const codes, unsigned* const words, int* const dosage, const long long count, const int row_words)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count) return;
    const signed char* const people = codes + (at >> 5) * GROUP + (at & 31);
    unsigned word = 0;
    bool whole = true;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int code = people[32 * i];
        word |= (code == 0 ? 1u : code > 0 ? 2u : 0u) << (2 * i);
        whole &= code == 0 || code == 127 || code == -127;
    }
    words[at] = word;
    if (!whole) dosage[at / row_words] = 1;
}

// The records of ``words`` into the tile's ``rows``.
extern "C" __global__ void decode_whole(const unsigned* const words, const int* const rows, unsigned short* const tile, const long long count, const int row_words)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count) return;
    const unsigned word = words[at];
    const int place = (int)(at % row_words);
    unsigned short* const people = tile + (long long)rows[at / row_words] * row_words * 16 + (place >> 5) * GROUP + (place & 31);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const unsigned code = (word >> (2 * i)) & 3u;
        people[32 * i] = code == 1u ? 0 : code == 2u ? 0x3C00 : 0xBC00;
    }
}

__device__ __forceinline__ unsigned short dosage_of(const int code)  // code / 128, exact
{
    return code == 0 ? 0 : half_of(code) - (7u << 10);
}

// The same for records of bytes, four people a thread.
extern "C" __global__ void decode_bytes(const char4* const codes, const int* const rows, ushort4* const tile, const long long count, const int row_fours)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count) return;
    const char4 four = codes[at];
    tile[(long long)rows[at / row_fours] * row_fours + at % row_fours] = make_ushort4(dosage_of(four.x), dosage_of(four.y), dosage_of(four.z), dosage_of(four.w));
}

// The steps d of the block's records as the factor of X d: pieces of d / scale, their peak, and the column's centre = sum of mean d / scale.
// One block a column.
extern "C" __global__ void cut_records(
    const double* const steps, const float* const means, const float* const scales, const int records,
    unsigned short* const pieces, float* const peaks, double* const centres)
{
    __shared__ double centre_of[32];
    __shared__ float peak_of[32];
    const int column = blockIdx.x, thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
    const double* const given = steps + (long long)column * records;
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
    unsigned short* const high = pieces + (2LL * column) * records;
    for (int record = thread; record < records; record += blockDim.x)
        cut((float)(given[record] / (double)scales[record]), per_peak, high + record, high + records + record);
    if (thread == 0) { peaks[column] = peak; centres[column] = centre; }
}

// r = r - w (X d), and what the next step needs of the new r, a CHUNK of people to a block:
// parts [column][chunk][3 + COVARIATES] = largest |r|, sum of r, sum of w (X d)^2, C'r.
#define CHUNK 8192
#define PARTS (3 + COVARIATES)
extern "C" __global__ void move(
    const float* const sums, const float* const peaks, const double* const centres, const float* const weights, const int* const owner,
    const float* const covariates, float* const residuals, double* const parts, const int people, const int chunks)
{
    __shared__ double part_of[8][PARTS];
    const int column = blockIdx.x, chunk = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const float* const high = sums + (2LL * column) * people;
    const float* const low = high + people;
    const float* const weight = weights + (long long)owner[column] * people;
    float* const residual = residuals + (long long)column * people;
    const double unit = (double)peaks[column] / 1024.0, centre = centres[column];
    double part[PARTS];
    #pragma unroll
    for (int i = 0; i < PARTS; ++i) part[i] = 0.0;
    const int last = min((chunk + 1) * CHUNK, people);
    for (int person = chunk * CHUNK + threadIdx.x; person < last; person += blockDim.x) {
        const float line = (float)(unit * ((double)high[person] + (double)low[person] / 2048.0) - centre), share = weight[person] * line;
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
        parts[((long long)column * chunks + chunk) * PARTS + i] = sum;
    }
}

// The covariates' step a = (C'WC)^-1 C'r of each column, and with it r's peak, its sum, and the exact curvature d'X'WXd of the last move.
// ``inverses`` [disease][COVARIATES][COVARIATES], ``weighted`` [disease][COVARIATES] = C'w. A thread a column.
extern "C" __global__ void covariate_steps(
    const double* const parts, const double* const inverses, const double* const weighted, const int* const owner, const int columns, const int chunks,
    float* const steps, float* const peaks, double* const totals, double* const curvatures)
{
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    double part[PARTS];
    #pragma unroll
    for (int i = 0; i < PARTS; ++i) part[i] = 0.0;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const double* const given = parts + ((long long)column * chunks + chunk) * PARTS;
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
    const float* const peaks, unsigned short* const pieces, const int people)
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
    unsigned short* const high = pieces + (2LL * column) * people + person;
    cut(now, peaks[column] > 0.0f ? WHOLE / peaks[column] : 0.0f, high, high + people);
}

// products [column][record] = x'r from the sums of the pieces and r's own sum.
extern "C" __global__ void join_records(
    const float* const sums, const float* const peaks, const double* const totals, const float* const means, const float* const scales,
    const int records, const int columns, double* const products)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)records * columns) return;
    const int column = (int)(at / records), record = (int)(at % records);
    const float* const high = sums + (2LL * column) * records + record;
    const double found = (double)peaks[column] / 1024.0 * ((double)high[0] + (double)high[records] / 2048.0);
    products[at] = (found - (double)means[record] * totals[column]) / (double)scales[record];
}
