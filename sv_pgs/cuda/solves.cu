// (diag(t) + X'WX / noise)^-1 times many columns of many diseases, X without the covariates' part: minimal residuals (Paige and Saunders), all
// columns side by side, prepared by a cohort's few directions. The matrix needn't be positive definite, so every column goes this one way.
//
// The preparation of a disease is M = diag(d) + k N N', with N [record][direction] the records' loadings on a few directions of a chromosome's
// people, the same for all diseases, and k = the disease's mean weight / noise. With S = I + k N'D N and D = share / kept,
//     M^-1 = 1 / kept - (share^1/2 / kept) N k S^-1 N' (share^1/2 / kept).
// ``kept`` is |t| + x'Wx / noise less what the directions hold of it, so a record that goes with no other loses nothing.
//
// Shapes: vectors [column][record] double; owner [column] = its disease, places [i] = the columns still at work; t and omega = x'Wx / noise
// [record][disease]; loadings [record][WIDE] single, zeros past a chromosome's last direction; root, inverse [disease][record] single
// (share^1/2 / kept and 1 / kept); small [chromosome][disease][WIDE][WIDE] single = k S^-1. WIDE, a multiple of TILE, is the caller's constant.
//
// Bytes for P records and S columns: ``apply`` 8 P WIDE for every TOGETHER columns, ``lanczos`` 40 P S, ``advance`` 64 P S.
// Operations: ``weigh`` P WIDE^2 a disease, ``apply`` 4 P WIDE a column.

#define TILE 64
#define DEPTH 32
#define SIDE 16
#define TOGETHER 8

// A record's share of the preparation. ``held`` [record] = |N_j|^2.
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

// matrices [disease - first][WIDE][WIDE], lower tiles = S over the records [start, stop) of one chromosome, summed in single precision: S >= I,
// and the preparation needs no more. 2 TILE^2 operations and 8 TILE bytes for a record and tile. D = root^2 / inverse.
extern "C" __global__ void weigh(
    const float* const loadings, const float* const root, const float* const inverse, const double* const level, const int first, const int start, const int stop,
    const int records, double* const matrices)
{
    __shared__ __align__(16) float given_left[DEPTH][TILE], given_right[DEPTH][TILE];
    const int disease = first + blockIdx.x, thread = threadIdx.x;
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
            const float* const own = loadings + (long long)record * WIDE;
            const float scale = present ? roots[record] * (roots[record] / inverses[record]) : 0.0f;
            given_left[k][line] = present ? scale * own[row_tile * TILE + line] : 0.0f;
            given_right[k][line] = present ? own[column_tile * TILE + line] : 0.0f;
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
    double* const target = matrices + ((long long)blockIdx.x * WIDE + row_tile * TILE) * WIDE + column_tile * TILE;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            target[(long long)(row + i) * WIDE + column + j] = level[disease] * (double)sum[i][j] + (row_tile == column_tile && row + i == column + j ? 1.0 : 0.0);
}

// One chromosome's part of ``small``, both triangles, from the inverses' lower ones.
extern "C" __global__ void keep(const double* const inverses, const double* const level, const int first, float* const small)
{
    const int row = blockIdx.y, column = blockIdx.z * blockDim.x + threadIdx.x, disease = first + blockIdx.x;
    if (column >= WIDE) return;
    const int high = max(row, column), low = min(row, column);
    small[((long long)disease * WIDE + row) * WIDE + column] = (float)(level[disease] * inverses[((long long)blockIdx.x * WIDE + high) * WIDE + low]);
}

// z = M^-1 r for TOGETHER of the columns at work and the records [starts[c], starts[c + 1]) of one chromosome to a block.
extern "C" __global__ void apply(
    const float* const loadings, const float* const small, const float* const root, const float* const inverse, const int* const owner, const int* const places,
    const int* const starts, const double* const r, double* const z, const int records, const int diseases, const int columns)
{
    __shared__ float sums[TOGETHER][WIDE];
    const int thread = threadIdx.x, first = blockIdx.x * TOGETHER, count = min(TOGETHER, columns - first), lane = thread % 32;
    const int start = starts[blockIdx.y], stop = starts[blockIdx.y + 1];
    long long base[TOGETHER], held[TOGETHER];
    #pragma unroll
    for (int c = 0; c < TOGETHER; ++c) { const int place = places[first + min(c, count - 1)]; base[c] = (long long)place * records; held[c] = (long long)owner[place] * records; }
    #pragma unroll 1
    for (int direction = thread; direction < WIDE; direction += blockDim.x) {
        float sum[TOGETHER];
        #pragma unroll
        for (int c = 0; c < TOGETHER; ++c) sum[c] = 0.0f;
        for (int record = start; record < stop; ++record) {
            const float loading = loadings[(long long)record * WIDE + direction];
            #pragma unroll
            for (int c = 0; c < TOGETHER; ++c)
                if (c < count) sum[c] += loading * (root[held[c] + record] * (float)r[base[c] + record]);
        }
        #pragma unroll
        for (int c = 0; c < TOGETHER; ++c) sums[c][direction] = sum[c];
    }
    __syncthreads();
    float turned[TOGETHER][(WIDE + 255) / 256];
    for (int c = 0; c < count; ++c) {
        const float* const own = small + ((long long)blockIdx.y * diseases + owner[places[first + c]]) * WIDE * WIDE;
        for (int part = 0; part * blockDim.x + thread < WIDE; ++part) {
            float sum = 0.0f;
            for (int k = 0; k < WIDE; ++k) sum += own[(long long)k * WIDE + part * blockDim.x + thread] * sums[c][k];
            turned[c][part] = sum;
        }
    }
    __syncthreads();
    for (int c = 0; c < count; ++c)
        for (int part = 0; part * blockDim.x + thread < WIDE; ++part) sums[c][part * blockDim.x + thread] = turned[c][part];
    __syncthreads();
    for (int record = start + thread / 32; record < stop; record += blockDim.x / 32) {
        const float* const own = loadings + (long long)record * WIDE;
        float sum[TOGETHER];
        #pragma unroll
        for (int c = 0; c < TOGETHER; ++c) sum[c] = 0.0f;
        for (int k = lane; k < WIDE; k += 32) {
            const float loading = own[k];
            #pragma unroll
            for (int c = 0; c < TOGETHER; ++c) sum[c] += loading * sums[c][k];
        }
        #pragma unroll
        for (int c = 0; c < TOGETHER; ++c) {
            #pragma unroll
            for (int apart = 16; apart > 0; apart /= 2) sum[c] += __shfl_xor_sync(0xFFFFFFFFu, sum[c], apart);
            if (c == lane && c < count) z[base[c] + record] = (double)inverse[held[c] + record] * r[base[c] + record] - (double)root[held[c] + record] * (double)sum[c];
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
extern "C" __global__ void begin(const double* const newer, const double* const z, double* const numbers, const int records)
{
    __shared__ double part_of[32];
    const long long base = (long long)blockIdx.x * records;
    double sum = 0.0;
    for (int record = threadIdx.x; record < records; record += blockDim.x) sum += newer[base + record] * z[base + record];
    sum = sum_of_block(sum, part_of);
    if (threadIdx.x) return;
    double* const own = numbers + blockIdx.x * NUMBERS;
    #pragma unroll
    for (int i = 0; i < NUMBERS; ++i) own[i] = 0.0;
    own[BETA] = own[LEFT] = own[START] = sqrt(fmax(sum, 0.0));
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

// The rotation that takes the new link, the step w in the place of the one before the last, the solution and its residual
// r = sine^2 r - left cosine newer / beta. ``newer`` is ``lanczos``'s result, z = M^-1 newer.
extern "C" __global__ void advance(
    const double* const directions, const double* const newer, const double* const z, const int* const places, const double* const last, double* const oldest,
    double* const solution, double* const residual, double* const numbers, const int records)
{
    __shared__ double part_of[32];
    const long long from = (long long)blockIdx.x * records, base = (long long)places[blockIdx.x] * records;
    double* const own = numbers + places[blockIdx.x] * NUMBERS;
    double sum = 0.0;
    for (int record = threadIdx.x; record < records; record += blockDim.x) sum += newer[base + record] * z[base + record];
    const double beta = sqrt(fmax(sum_of_block(sum, part_of), 0.0));
    const double above = own[EPSILON], delta = own[COSINE] * own[BAR] + own[SINE] * own[ALFA], bar = own[SINE] * own[BAR] - own[COSINE] * own[ALFA];
    const double gamma = fmax(sqrt(bar * bar + beta * beta), 2.2250738585072014e-308), cosine = bar / gamma, sine = beta / gamma;
    const double step = cosine * own[LEFT], left = sine * own[LEFT], turn = beta > 0.0 ? left * cosine / beta : 0.0;
    const double epsilon = own[SINE] * beta, next = -own[COSINE] * beta;
    __syncthreads();
    for (int record = threadIdx.x; record < records; record += blockDim.x) {
        const long long at = base + record;
        const double w = (directions[from + record] - above * oldest[at] - delta * last[at]) / gamma;
        oldest[at] = w;
        solution[at] += step * w;
        residual[at] = sine * sine * residual[at] - turn * newer[at];
    }
    if (threadIdx.x) return;
    own[BEFORE] = own[BETA]; own[BETA] = beta; own[BAR] = next; own[EPSILON] = epsilon; own[LEFT] = left; own[COSINE] = cosine; own[SINE] = sine;
    own[LEAST] = fmin(own[LEAST], gamma); own[MOST] = fmax(own[MOST], gamma);
}
