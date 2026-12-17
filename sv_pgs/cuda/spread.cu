// The variance of every person's linear predictor in every disease, from the effects' variances v and the covariates' (C'WC)^-1 = A.
//
// An effect's column less its regression on the covariates is x_j - C b_j, b_j = A C'W x_j, so with x = (tile - mean) / scale
//     spread_i = sum_j v_j (x_ij - C_i b_j)^2 + C_i' A C_i
//              = sum_j v_j x_ij^2 - 2 C_i' (sum_j x_ij v_j b_j) + C_i' (A + sum_j v_j b_j b_j') C_i.
// The first sum takes one column with the tile's squares and one with the tile, in two pieces each, the second one for each covariate, in one piece:
// their part is small, and its rounding a few 10^-4 of it at random signs. They are multiplied as every other step (``cut_records`` and cuBLAS). Nothing
// of size people x covariates is kept: ``gather`` adds each at once.
//
// Shapes: variance [record][disease], double, and regressions b [record][disease][COVARIATES], single, from the block's first record on;
// steps [disease][record], or [disease][COVARIATES][record] for the covariates' part; spread [disease][person], double.
// Bytes for a block of B records, N people, D diseases, Q covariates: ``gather`` reads (16 + 4 Q) N D and writes 8 N D for each part.

// The parts: v / scale for the tile's squares, -2 mean v / scale, and v b. ``cut_records`` divides by the scale once more.
#define OF_SQUARES 0
#define OF_MEANS 1
#define OF_COVARIATES 2

extern "C" __global__ void spread_steps(
    const double* const variance, const float* const regressions, const float* const means, const float* const scales, const int first,
    const int records, const int diseases, const int part, double* const steps)
{
    const int record = blockIdx.x * blockDim.x + threadIdx.x, disease = first + blockIdx.y;
    if (record >= records) return;
    const long long at = (long long)record * diseases + disease;
    const double v = variance[at], scale = scales[record];
    if (part != OF_COVARIATES) { steps[(long long)blockIdx.y * records + record] = (part == OF_SQUARES ? 1.0 : -2.0 * (double)means[record]) * v / scale; return; }
    double* const to = steps + (long long)blockIdx.y * COVARIATES * records + record;
    for (int i = 0; i < COVARIATES; ++i) to[(long long)i * records] = v * (double)regressions[at * COVARIATES + i];
}

extern "C" __global__ void gather(
    const float* const sums, const float* const peaks, const double* const centres, const float* const* const covariates, const int first, const int people,
    const int part, double* const spread)
{
    const int person = blockIdx.x * blockDim.x + threadIdx.x, own = part == OF_COVARIATES ? COVARIATES : 1, parts = part == OF_COVARIATES ? 1 : 2;
    if (person >= people) return;
    double found = 0.0;
    for (int i = 0; i < own; ++i) {
        const int column = blockIdx.y * own + i;
        const float* const high = sums + (long long)parts * column * people + person;
        const double line = (double)peaks[column] / 1024.0 * ((double)high[0] + (parts == 2 ? (double)high[people] / 2048.0 : 0.0));
        if (part == OF_COVARIATES) found += -2.0 * (double)covariates[first + blockIdx.y][(long long)i * people + person] * (line - centres[column]);
        else found += part == OF_SQUARES ? line : line - 0.5 * centres[column];
    }
    spread[((long long)first + blockIdx.y) * people + person] += found;
}

// moments [disease][COVARIATES][COVARIATES], A at first, += sum of v b b' over these records; the threads share out the lower triangle's entries.
extern "C" __global__ void moments(
    const double* const variance, const float* const regressions, const int records, const int diseases, double* const out)
{
    const int disease = blockIdx.x;
    const long long start = (long long)disease * COVARIATES * COVARIATES;
    for (int entry = threadIdx.x; entry < COVARIATES * (COVARIATES + 1) / 2; entry += blockDim.x) {
        int row = 0, column = entry;
        while (column > row) { column -= row + 1; ++row; }
        double sum = 0.0;
        for (int record = 0; record < records; ++record) {
            const long long at = (long long)record * diseases + disease;
            sum += variance[at] * (double)regressions[at * COVARIATES + row] * (double)regressions[at * COVARIATES + column];
        }
        out[start + row * COVARIATES + column] = out[start + column * COVARIATES + row] = out[start + row * COVARIATES + column] + sum;
    }
}

// spread += C_i' M C_i, and 0 for a person who doesn't count.
extern "C" __global__ void spread_end(
    const double* const moment, const float* const* const covariates, const float* const weights, const int people, double* const spread)
{
    const int person = blockIdx.x * blockDim.x + threadIdx.x, disease = blockIdx.y;
    if (person >= people) return;
    const double* const held = moment + (long long)disease * COVARIATES * COVARIATES;
    const float* const own = covariates[disease];
    double found = 0.0;
    for (int i = 0; i < COVARIATES; ++i) {
        double line = 0.0;
        for (int j = 0; j < COVARIATES; ++j) line += held[i * COVARIATES + j] * (double)own[(long long)j * people + person];
        found += line * (double)own[(long long)i * people + person];
    }
    const long long at = (long long)disease * people + person;
    spread[at] = weights[at] > 0.0f ? spread[at] + found : 0.0;
}
