// Many symmetric positive definite matrices at once, in double: factor, log determinant, solve and inverse.
//
// Shapes: matrices [matrix][n][n], rows contiguous, n a multiple of TILE = 64, the lower triangle in use. A = L L' overwrites it.
// corners [matrix][n / TILE][TILE][TILE] = the inverses of L's diagonal tiles. inverse [matrix][n][n], in which L^-T is built first:
// every sum below then runs along the rows of both its factors, so all of them are the one kernel ``tiles``.
//
// ``tiles``, one block per matrix and tile: 2 TILE^2 operations and 16 TILE bytes read for each step of the sum, so a byte for 8 operations.
// At .9 TB/s that is 7 teraflops: memory and arithmetic of a V100 run out together. The threads keep the tile's sums in registers.
// A factor is n^3 / 3 operations a matrix: 128 matrices of 896 are 3.1e10.

#define TILE 64
#define DEPTH 16  // steps of the sum in shared memory at a time
#define SIDE 16   // threads along each side of a tile, each with 4 x 4 of its sums

// out = keep * out + sign * sum over k in [first + tile * first_step, last) of left[row][k] right[column][k], for each matrix and tile.
// Each array moves by ``_matrix`` doubles from one matrix, and by ``_tile`` from one tile, to the next.
extern "C" __global__ void tiles(
    double* const out, const long long out_matrix, const long long out_tile, const int out_lead,
    const double* const left, const long long left_matrix, const long long left_tile, const int left_lead,
    const double* const right, const long long right_matrix, const int right_lead, const int first, const int first_step, const int last,
    const double keep, const double sign, const int* const failed)
{
    __shared__ __align__(16) double given_left[DEPTH][TILE], given_right[DEPTH][TILE];
    const int matrix = blockIdx.x, tile = blockIdx.y, thread = threadIdx.x;
    if (failed[matrix]) return;
    double* const target = out + matrix * out_matrix + tile * out_tile;
    const double* const p = left + matrix * left_matrix + tile * left_tile;
    const double* const q = right + matrix * right_matrix;
    const int column = 4 * (thread % SIDE), row = 4 * (thread / SIDE);
    double sum[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) sum[i][j] = 0.0;
    for (int start = first + tile * first_step; start < last; start += DEPTH) {
        #pragma unroll
        for (int part = 0; part < TILE * DEPTH / (SIDE * SIDE); ++part) {
            const int at = part * SIDE * SIDE + thread, line = at / DEPTH, k = at % DEPTH;
            given_left[k][line] = p[(long long)line * left_lead + start + k];
            given_right[k][line] = q[(long long)line * right_lead + start + k];
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < DEPTH; ++k) {
            const double2 a = *(const double2*)&given_left[k][row], b = *(const double2*)&given_left[k][row + 2];
            const double2 c = *(const double2*)&given_right[k][column], d = *(const double2*)&given_right[k][column + 2];
            const double rows[4] = {a.x, a.y, b.x, b.y}, columns[4] = {c.x, c.y, d.x, d.y};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) sum[i][j] = fma(rows[i], columns[j], sum[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            double* const to = target + (long long)(row + i) * out_lead + column + j;
            *to = (keep == 0.0 ? 0.0 : keep * *to) + sign * sum[i][j];
        }
}

// The diagonal tile's own factor L, its inverse, and its part of log det A. At step j the columns before j already hold L^-1, those after
// it what is left of A. A pivot that is not positive ends the matrix: ``failed`` is its column, counted from 1.
extern "C" __global__ void corner(double* const matrices, const int n, const int tile, double* const corners, double* const log_determinant, int* const failed)
{
    __shared__ double held[TILE][TILE], line[TILE], pivot_row[TILE];
    const int matrix = blockIdx.x, thread = threadIdx.x, entries = TILE * TILE;
    if (failed[matrix]) return;
    double* const target = matrices + (long long)matrix * n * n + (long long)tile * TILE * (n + 1);
    for (int at = thread; at < entries; at += blockDim.x) held[at / TILE][at % TILE] = at % TILE <= at / TILE ? target[(long long)(at / TILE) * n + at % TILE] : 0.0;
    __syncthreads();
    double logs = 0.0;  // thread 0's
    for (int j = 0; j < TILE; ++j) {
        const double pivot = held[j][j];
        __syncthreads();
        if (!(pivot > 0.0 && pivot < 1.0e308)) {
            if (thread == 0) failed[matrix] = tile * TILE + j + 1;
            return;
        }
        const double root = sqrt(pivot), share = 1.0 / root;
        if (thread == 0) logs += log(pivot);
        if (thread < TILE) {
            line[thread] = held[thread][j] * share;
            pivot_row[thread] = thread < j ? held[j][thread] * share : thread == j ? share : 0.0;
            if (thread >= j) target[(long long)thread * n + j] = thread == j ? root : line[thread];
        }
        __syncthreads();
        for (int at = thread; at < entries; at += blockDim.x) {
            const int row = at / TILE, column = at % TILE;
            if (row == j) held[row][column] = pivot_row[column];
            else if (row > j && column <= row) held[row][column] = (column == j ? 0.0 : held[row][column]) - line[row] * (column <= j ? pivot_row[column] : line[column]);
        }
        __syncthreads();
    }
    for (int at = thread; at < entries; at += blockDim.x) corners[((long long)matrix * (n / TILE) + tile) * entries + at] = held[at / TILE][at % TILE];
    if (thread == 0) log_determinant[matrix] += logs;
}

// One right-hand side for each matrix, solved in place: L y = b by tiles of rows, then L' x = y from the last tile on. n^2 doubles read twice.
extern "C" __global__ void solve(const double* const matrices, const double* const corners, double* const sides, const int n, const int* const failed)
{
    __shared__ double given[TILE], found[TILE];
    const int matrix = blockIdx.x, thread = threadIdx.x, threads = blockDim.x, warps = threads / 32, tiles = n / TILE;
    if (failed[matrix]) return;
    const double* const factor = matrices + (long long)matrix * n * n;
    double* const x = sides + (long long)matrix * n;
    const int lane = thread % 32, warp = thread / 32;
    for (int tile = 0; tile < tiles; ++tile) {
        const double* const inverse = corners + ((long long)matrix * tiles + tile) * TILE * TILE;
        for (int pass = 0; pass < 2; ++pass) {  // given = b - L y over the tiles before, then y = L_tile^-1 given
            for (int row = warp; row < TILE; row += warps) {
                double sum = 0.0;
                const double* const line = pass ? inverse + row * TILE : factor + ((long long)tile * TILE + row) * n;
                const int count = pass ? TILE : tile * TILE;
                for (int k = lane; k < count; k += 32) sum += line[k] * (pass ? given[k] : x[k]);
                #pragma unroll
                for (int apart = 16; apart > 0; apart /= 2) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, apart);
                if (lane == 0) (pass ? found : given)[row] = pass ? sum : x[tile * TILE + row] - sum;
            }
            __syncthreads();
        }
        if (thread < TILE) x[tile * TILE + thread] = found[thread];
        __syncthreads();
    }
    for (int tile = tiles - 1; tile >= 0; --tile) {
        const double* const inverse = corners + ((long long)matrix * tiles + tile) * TILE * TILE;
        if (thread < TILE) {
            double sum = 0.0;
            for (int row = thread; row < TILE; ++row) sum += inverse[row * TILE + thread] * x[tile * TILE + row];
            found[thread] = sum;
        }
        __syncthreads();
        if (thread < TILE) x[tile * TILE + thread] = found[thread];
        for (int column = thread; column < tile * TILE; column += threads) {
            double sum = 0.0;
            for (int row = 0; row < TILE; ++row) sum += factor[((long long)tile * TILE + row) * n + column] * found[row];
            x[column] -= sum;
        }
        __syncthreads();
    }
}

// L^-T's diagonal tiles, before ``tiles`` fills the rest above them.
extern "C" __global__ void turn_corners(const double* const corners, double* const inverse, const int n)
{
    const int matrix = blockIdx.x, tile = blockIdx.y, tiles = n / TILE;
    const double* const from = corners + ((long long)matrix * tiles + tile) * TILE * TILE;
    double* const to = inverse + (long long)matrix * n * n + (long long)tile * TILE * (n + 1);
    for (int at = threadIdx.x; at < TILE * TILE; at += blockDim.x) to[(long long)(at / TILE) * n + at % TILE] = from[(at % TILE) * TILE + at / TILE];
}
