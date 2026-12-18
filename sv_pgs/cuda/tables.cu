// The correlations of a piece's records among the people of one trait, without what its covariates explain, and which records may trade places.
//
// With the people's weights w the records' values x in the tile and their means m there, two records have left of each other
// (x - m)'W(y - m) less the covariates' part. It is made from sums over people: of x y, of x and of x times each covariate. Where all weights are 1 or 0 the sums of x y are exact. All is worked out for the
// lower number first, so a table is the same both ways, to the bit: trades read it both ways.
//
// Constants from the caller: WIDTH (a multiple of 256: the most records of a piece), COVARIATES.
// Shapes: products, everybody [record][record]; first [record] = x'w; across [COVARIATES][record] = x'(w C), ``group`` from one covariate to the next; weighted [COVARIATES] = C'w;
// roots [COVARIATES][COVARIATES], whose square is (C'WC)^+; loads [record][COVARIATES]: what a record has along each of the covariates' own directions;
// per_root [record]: over the root of what the covariates leave of it, 0 where that is nothing.

#define SPANNED 3.4526698e-4  // of x'Wx, as in genotypes.cu: with no more left the covariates span a record
#define UNIT (1.0 / 32767.0)  // of the correlations, as in piece_sweeps.py

// The tile's records at the places of ``count`` people. One row of blocks a record.
extern "C" __global__ void choose(const unsigned short* const tile, const int* const people, const int count, const long long lead, unsigned short* const chosen)
{
    const int place = blockIdx.x * blockDim.x + threadIdx.x;
    if (place < count) chosen[blockIdx.y * lead + place] = tile[blockIdx.y * lead + people[place]];
}

// What two records have in common about their means. Where ``products`` are of the people who don't count, ``everybody`` has all people's.
__device__ __forceinline__ double common(
    const double* const products, const double* const everybody, const double* const first, const float* const means, const double total, const int records, const int one, const int other)
{
    const long long at = (long long)one * records + other;
    const double sum = everybody ? everybody[at] - products[at] : products[at], mean = means[one], other_mean = means[other];
    return sum - mean * first[other] - other_mean * (first[one] - mean * total);
}

extern "C" __global__ void load(
    const double* const products, const double* const everybody, const double* const first, const double* const across, const double* const weighted, const double* const roots,
    const float* const means, const double total, const int records, const int group, double* const loads, double* const per_root)
{
    const int record = blockIdx.x * blockDim.x + threadIdx.x;
    if (record >= records) return;
    const double whole = common(products, everybody, first, means, total, records, record, record);
    double left = whole;
    for (int direction = 0; direction < COVARIATES; ++direction) {
        double found = 0.0;
        for (int i = 0; i < COVARIATES; ++i) found += roots[i * COVARIATES + direction] * (across[(long long)i * group + record] - (double)means[record] * weighted[i]);
        loads[record * COVARIATES + direction] = found;
        left -= found * found;
    }
    per_root[record] = left > SPANNED * whole ? 1.0 / sqrt(left) : 0.0;
}

// table [WIDTH][WIDTH] in UNIT, zeros past the last record and where nothing is left of one, and links [WIDTH][WIDTH / 32]: a bit for each other record that correlates with
// this one by more than ``linked`` units. One block of 256 threads a row.
extern "C" __global__ void correlate(
    const double* const products, const double* const everybody, const double* const first, const float* const means, const double total, const double* const loads,
    const double* const per_root, const int records, const int linked, short* const table, unsigned* const links)
{
    __shared__ double own[COVARIATES];
    const int row = blockIdx.x, thread = threadIdx.x;
    if (row < records)
        for (int direction = thread; direction < COVARIATES; direction += 256) own[direction] = loads[row * COVARIATES + direction];
    __syncthreads();
    for (int column = thread; column < WIDTH; column += 256) {
        int found = 0;
        if (row < records && column < records && per_root[row] > 0.0 && per_root[column] > 0.0) {
            double left = common(products, everybody, first, means, total, records, min(row, column), max(row, column));
            for (int direction = 0; direction < COVARIATES; ++direction) left -= own[direction] * loads[column * COVARIATES + direction];
            found = row == column ? 32767 : (int)rint(fmin(fmax(left * (per_root[row] * per_root[column]), -1.0), 1.0) / UNIT);
        }
        table[(long long)row * WIDTH + column] = (short)found;
        const unsigned bits = __ballot_sync(0xFFFFFFFFu, row != column && abs(found) > linked);
        if (thread % 32 == 0) links[row * (WIDTH / 32) + column / 32] = bits;
    }
}
