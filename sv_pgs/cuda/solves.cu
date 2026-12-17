// (diag(t) + X'WX / noise)^-1 times many columns of many diseases, X without the covariates' part: minimal residuals (Paige and Saunders), all
// columns side by side, prepared by a cohort's few directions. The matrix needn't be positive definite, so every column goes this one way.
//
// The preparation of a disease is M = diag(kept) + k share^1/2 N C N' share^1/2 on each chromosome, with k = the disease's mean weight / noise. N
// holds each record's loadings on its LD block's few directions Z of the people, and C = Z'Z over all blocks of the chromosome; both are the same
// for all diseases. ``kept`` is |t| + x'Wx / noise less what the directions hold of it, so a record that goes with no other loses nothing. Then
//     M^-1 = 1 / kept - (share^1/2 / kept) N H N' (share^1/2 / kept),    H = (C^-1 / k + N' (share / kept) N)^-1,
// and N' (share / kept) N has no part between two blocks: H costs one factor and one inverse.
//
// Shapes: vectors [column][record] double; owner [column] = its disease, places [i] = the columns still at work; t and omega = x'Wx / noise
// [record][disease]; root, inverse [disease][record] single = share^1/2 / kept and 1 / kept. An LD block has the records [starts[b], starts[b + 1])
// and the directions [offsets[b], offsets[b + 1]) of all; those of a chromosome begin at firsts[chromosome]. loadings from entries[b] on
// [record of b][direction of b] single. inverses of C and matrices [WIDE][WIDE], double, lower; small [chromosome][disease][WIDE][WIDE] single = H;
// sums, turned [i][chromosome][WIDE] single. WIDE, a multiple of 256, is the caller's constant: the most directions of a chromosome.
//
// Bytes for P records, S columns and w directions a block: ``gather`` and ``scatter`` 4 P w each for every TOGETHER columns and 12 to 20 P S,
// ``lanczos`` 40 P S, ``advance`` 56 P S. Operations: ``weigh`` P w^2 a disease, ``gather`` and ``scatter`` 2 P w a column each.

#define TILE 64
#define DEPTH 32
#define SIDE 16
#define TOGETHER 8

// A record's share of the preparation. ``held`` [record] = the diagonal of N C N'.
extern "C" __global__ void diagonals(
    const double* const precision, const double* const omega, const float* const held, const double* const level, const int records, const int diseases,
    float* const root, float* const inverse)
{
    const int record = blockIdx.x * blockDim.x + threadIdx.x, disease = blockIdx.y;
    if (record >= records) return;
    const long long at = (long long)record * diseases + disease, to = (long long)disease * records + record;
    const double own = omega[at], whole = fabs(precision[at]) + own, part = level[disease] * (double)held[record];
    // Weighed otherwise than where they were made, the directions can say more of a record than there is of it.
    const double share = part > own ? own / part : 1.0, kept = fmax(whole - share * part, 1.2e-7 * whole);
    root[to] = (float)(sqrt(share) / kept);
    inverse[to] = (float)(1.0 / kept);
}

// The matrices of one chromosome before the records: C^-1 / k, and ones on the diagonal past its last direction.
extern "C" __global__ void lay(const double* const middle, const double* const level, const int directions, double* const matrices)
{
    const int disease = blockIdx.x, row = blockIdx.y;
    for (int column = threadIdx.x; column <= row; column += blockDim.x)
        matrices[((long long)disease * WIDE + row) * WIDE + column] = row < directions ? middle[row * WIDE + column] / level[disease] : row == column ? 1.0 : 0.0;
}

// matrices [disease][WIDE][WIDE], from row and column ``place`` on, += N' (share / kept) N over one LD block, lower part, summed in single precision:
// a preparation needs no more. blockIdx.y counts pairs of TILE directions. 2 TILE^2 operations and 8 TILE bytes for a record and pair.
// share / kept = root^2 / inverse.
extern "C" __global__ void weigh(
    const float* const loadings, const int width, const float* const root, const float* const inverse, const int start, const int stop, const int records,
    const int place, double* const matrices)
{
    __shared__ __align__(16) float given_left[DEPTH][TILE], given_right[DEPTH][TILE];
    const int disease = blockIdx.x, thread = threadIdx.x;
    int row_tile = 0, column_tile = blockIdx.y;
    while (column_tile > row_tile) { column_tile -= row_tile + 1; ++row_tile; }
    const float* const roots = root + (long long)disease * records;
    const float* const inverses = inverse + (long long)disease * records;
    const int column = 4 * (thread % SIDE), row = 4 * (thread / SIDE);
    float sum[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) sum[i][j] = 0.0f;
    for (int from = start; from < stop; from += DEPTH) {
        #pragma unroll
        for (int part = 0; part < TILE * DEPTH / (SIDE * SIDE); ++part) {
            const int at = part * SIDE * SIDE + thread, k = at / TILE, line = at % TILE, record = from + k;
            const bool present = record < stop;
            const float* const own = loadings + (long long)(record - start) * width;
            const float scale = present && inverses[record] > 0.0f ? roots[record] * (roots[record] / inverses[record]) : 0.0f;  // 0 for a record of infinite t
            given_left[k][line] = present && row_tile * TILE + line < width ? scale * own[row_tile * TILE + line] : 0.0f;
            given_right[k][line] = present && column_tile * TILE + line < width ? own[column_tile * TILE + line] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < DEPTH; ++k) {
            const float4 rows = *(const float4*)&given_left[k][row], columns = *(const float4*)&given_right[k][column];
            const float left[4] = {rows.x, rows.y, rows.z, rows.w}, right[4] = {columns.x, columns.y, columns.z, columns.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) sum[i][j] = fmaf(left[i], right[j], sum[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int line = row_tile * TILE + row + i, other = column_tile * TILE + column + j;
            if (line < width && other <= line) matrices[((long long)disease * WIDE + place + line) * WIDE + place + other] += (double)sum[i][j];
        }
}

// One chromosome's part of ``small``, both triangles, from the inverses' lower ones.
extern "C" __global__ void keep(const double* const inverses, float* const small)
{
    const long long disease = blockIdx.x;
    const int row = blockIdx.y;
    for (int column = threadIdx.x; column < WIDE; column += blockDim.x)
        small[(disease * WIDE + row) * WIDE + column] = (float)inverses[(disease * WIDE + max(row, column)) * WIDE + min(row, column)];
}

// sums = N' (share^1/2 / kept) r for TOGETHER of the columns at work and one LD block to a block of threads.
extern "C" __global__ void gather(
    const float* const loadings, const long long* const entries, const int* const starts, const int* const offsets, const int* const chromosomes,
    const int* const firsts, const float* const root, const int* const owner, const int* const places, const double* const r, float* const sums,
    const int records, const int columns, const int chromosome_count)
{
    const int thread = threadIdx.x, b = blockIdx.y, first = blockIdx.x * TOGETHER, count = min(TOGETHER, columns - first);
    const int start = starts[b], stop = starts[b + 1], width = offsets[b + 1] - offsets[b], chromosome = chromosomes[b], place = offsets[b] - firsts[chromosome];
    const float* const own = loadings + entries[b];
    long long base[TOGETHER], held[TOGETHER];
    #pragma unroll
    for (int c = 0; c < TOGETHER; ++c) { const int at = places[first + min(c, count - 1)]; base[c] = (long long)at * records; held[c] = (long long)owner[at] * records; }
    for (int direction = thread; direction < width; direction += blockDim.x) {
        float sum[TOGETHER];
        #pragma unroll
        for (int c = 0; c < TOGETHER; ++c) sum[c] = 0.0f;
        for (int record = start; record < stop; ++record) {
            const float loading = own[(long long)(record - start) * width + direction];
            #pragma unroll
            for (int c = 0; c < TOGETHER; ++c)
                if (c < count) sum[c] += loading * (root[held[c] + record] * (float)r[base[c] + record]);
        }
        for (int c = 0; c < count; ++c) sums[((long long)(first + c) * chromosome_count + chromosome) * WIDE + place + direction] = sum[c];
    }
}

// turned = H sums, a column and chromosome to a block of 256 threads.
extern "C" __global__ void turn(
    const float* const small, const float* const sums, const int* const owner, const int* const places, float* const turned, const int diseases, const int chromosome_count)
{
    const int column = blockIdx.x, chromosome = blockIdx.y;
    const float* const own = small + ((long long)chromosome * diseases + owner[places[column]]) * WIDE * WIDE;
    const long long at = ((long long)column * chromosome_count + chromosome) * WIDE;
    float sum[WIDE / 256];
    #pragma unroll
    for (int part = 0; part < WIDE / 256; ++part) sum[part] = 0.0f;
    for (int k = 0; k < WIDE; ++k) {
        const float given = sums[at + k];
        #pragma unroll
        for (int part = 0; part < WIDE / 256; ++part) sum[part] += own[(long long)k * WIDE + part * 256 + threadIdx.x] * given;
    }
    #pragma unroll
    for (int part = 0; part < WIDE / 256; ++part) turned[at + part * 256 + threadIdx.x] = sum[part];
}

// z = r / kept - (share^1/2 / kept) N turned, a record to a warp.
extern "C" __global__ void scatter(
    const float* const loadings, const long long* const entries, const int* const starts, const int* const offsets, const int* const chromosomes,
    const int* const firsts, const float* const root, const float* const inverse, const int* const owner, const int* const places, const float* const turned,
    const double* const r, double* const z, const int records, const int columns, const int chromosome_count)
{
    const int lane = threadIdx.x % 32, b = blockIdx.y, first = blockIdx.x * TOGETHER, count = min(TOGETHER, columns - first);
    const int stop = starts[b + 1], width = offsets[b + 1] - offsets[b], chromosome = chromosomes[b], place = offsets[b] - firsts[chromosome];
    for (int record = starts[b] + threadIdx.x / 32; record < stop; record += blockDim.x / 32) {
        const float* const own = loadings + entries[b] + (long long)(record - starts[b]) * width;
        float sum[TOGETHER];
        #pragma unroll
        for (int c = 0; c < TOGETHER; ++c) sum[c] = 0.0f;
        for (int k = lane; k < width; k += 32) {
            const float loading = own[k];
            #pragma unroll
            for (int c = 0; c < TOGETHER; ++c)
                if (c < count) sum[c] += loading * turned[((long long)(first + c) * chromosome_count + chromosome) * WIDE + place + k];
        }
        #pragma unroll
        for (int c = 0; c < TOGETHER; ++c) {
            #pragma unroll
            for (int apart = 16; apart > 0; apart /= 2) sum[c] += __shfl_xor_sync(0xFFFFFFFFu, sum[c], apart);
            if (c == lane && c < count) {
                const int column = places[first + c];
                const long long at = (long long)column * records + record, held = (long long)owner[column] * records + record;
                z[at] = (double)inverse[held] * r[at] - (double)root[held] * (double)sum[c];
            }
        }
    }
}

__device__ __forceinline__ double sum_of_block(double value, double* const part_of)  // over all threads of a block, the same for each
{
    #pragma unroll
    for (int apart = 16; apart > 0; apart /= 2) value += __shfl_xor_sync(0xFFFFFFFFu, value, apart);
    if (threadIdx.x % 32 == 0) part_of[threadIdx.x / 32] = value;
    __syncthreads();
    double sum = 0.0;
    for (int warp = 0; warp < blockDim.x / 32; ++warp) sum += part_of[warp];
    __syncthreads();
    return sum;
}

// A column's numbers: the links beta and the one before, alfa, the rotation and what it leaves, |residual| in M^-1's metric now and at the start,
// and the least and the largest gamma, which stand for the eigenvalues of M^-1 R.
#define BETA 0
#define BEFORE 1
#define ALFA 2
#define BAR 3
#define EPSILON 4
#define LEFT 5
#define COSINE 6
#define SINE 7
#define START 8
#define LEAST 9
#define MOST 10
#define NUMBERS 11

// One block a column from here on. The start, from newer = the right-hand side and z = M^-1 newer.
extern "C" __global__ void begin(const double* const newer, const double* const z, const int* const places, double* const numbers, const int records)
{
    __shared__ double part_of[32];
    const long long base = (long long)places[blockIdx.x] * records;
    double sum = 0.0;
    for (int record = threadIdx.x; record < records; record += blockDim.x) sum += newer[base + record] * z[base + record];
    sum = sum_of_block(sum, part_of);
    if (threadIdx.x) return;
    double* const own = numbers + places[blockIdx.x] * NUMBERS;
    #pragma unroll
    for (int i = 0; i < NUMBERS; ++i) own[i] = 0.0;
    own[BETA] = own[LEFT] = own[START] = sqrt(sum < 0.0 ? 0.0 : sum);  // not a number stays none
    own[COSINE] = -1.0;
    own[LEAST] = 1.7976931348623157e308;
}

// directions [i][record] = z / beta, of the columns at work.
extern "C" __global__ void direct(const double* const z, const double* const numbers, const int* const places, double* const directions, const int records)
{
    const long long from = (long long)places[blockIdx.x] * records, to = (long long)blockIdx.x * records;
    const double beta = numbers[places[blockIdx.x] * NUMBERS + BETA];
    for (int record = threadIdx.x; record < records; record += blockDim.x) directions[to + record] = z[from + record] / beta;
}

// The next vector takes the place of the older one: R v - (beta / before) older - (alfa / beta) newer. ``products`` [i][record] = -X'WXv.
extern "C" __global__ void lanczos(
    const double* const products, const double* const directions, const double* const precision, const double* const noise, const int* const owner, const int* const places,
    const double* const newer, double* const older, double* const numbers, const int records, const int diseases)
{
    __shared__ double part_of[32];
    const int column = places[blockIdx.x], disease = owner[column];
    const long long from = (long long)blockIdx.x * records, base = (long long)column * records;
    double* const own = numbers + column * NUMBERS;
    const double back = own[BEFORE] > 0.0 ? own[BETA] / own[BEFORE] : 0.0, beta = own[BETA], level = noise[disease];
    double sum = 0.0;
    for (int record = threadIdx.x; record < records; record += blockDim.x) {
        const double v = directions[from + record];
        const double image = precision[(long long)record * diseases + disease] * v - products[from + record] / level - back * older[base + record];
        older[base + record] = image;
        sum += v * image;
    }
    const double alfa = sum_of_block(sum, part_of);
    for (int record = threadIdx.x; record < records; record += blockDim.x) older[base + record] -= alfa / beta * newer[base + record];
    if (threadIdx.x == 0) own[ALFA] = alfa;
}

// The rotation that takes the new link, the step w in the place of the one before the last, and the solution. ``newer`` is ``lanczos``'s result,
// z = M^-1 newer.
extern "C" __global__ void advance(
    const double* const directions, const double* const newer, const double* const z, const int* const places, const double* const last, double* const oldest,
    double* const solution, double* const numbers, const int records)
{
    __shared__ double part_of[32];
    const long long from = (long long)blockIdx.x * records, base = (long long)places[blockIdx.x] * records;
    double* const own = numbers + places[blockIdx.x] * NUMBERS;
    double sum = 0.0;
    for (int record = threadIdx.x; record < records; record += blockDim.x) sum += newer[base + record] * z[base + record];
    const double beta = sqrt(fmax(sum_of_block(sum, part_of), 0.0));
    const double above = own[EPSILON], delta = own[COSINE] * own[BAR] + own[SINE] * own[ALFA], bar = own[SINE] * own[BAR] - own[COSINE] * own[ALFA];
    const double gamma = fmax(sqrt(bar * bar + beta * beta), 2.2250738585072014e-308), cosine = bar / gamma, sine = beta / gamma;
    const double step = cosine * own[LEFT], left = sine * own[LEFT];
    const double epsilon = own[SINE] * beta, next = -own[COSINE] * beta;
    __syncthreads();
    for (int record = threadIdx.x; record < records; record += blockDim.x) {
        const long long at = base + record;
        const double w = (directions[from + record] - above * oldest[at] - delta * last[at]) / gamma;
        oldest[at] = w;
        solution[at] += step * w;
    }
    if (threadIdx.x) return;
    own[BEFORE] = own[BETA]; own[BETA] = beta; own[BAR] = next; own[EPSILON] = epsilon; own[LEFT] = left; own[COSINE] = cosine; own[SINE] = sine;
    own[LEAST] = fmin(own[LEAST], gamma); own[MOST] = fmax(own[MOST], gamma);
}

// residual = right - R solution of the columns at work, from ``products`` [i][record] = -X'WX solution.
extern "C" __global__ void remain(
    const double* const right, const double* const solution, const double* const products, const double* const precision, const double* const noise,
    const int* const owner, const int* const places, double* const residual, const int records, const int diseases)
{
    const int column = places[blockIdx.x], disease = owner[column];
    const long long from = (long long)blockIdx.x * records, base = (long long)column * records;
    const double level = noise[disease];
    for (int record = threadIdx.x; record < records; record += blockDim.x)
        residual[base + record] = right[base + record] - precision[(long long)record * diseases + disease] * solution[base + record] + products[from + record] / level;
}
