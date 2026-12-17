// The records of one block updated in order, for every disease, from exact products x'r: a step is corrected for the later records by the
// genotypes' own correlation, one for all diseases, times the disease's exact x'Wx. The caller then moves r by the true genotypes, so the
// correlation has no part where every step is 0, and the exact change of the objective is known.
//
// In units of an effect's own precision P = x'Wx / noise: z = h P^-1/2, m = mean P^1/2 and t = x'r / (noise P^1/2), so that z = t + m, and a
// step of m moves each other t by -correlation x step. All of it fits single precision; ``steps`` and the means move by the same double.
//
// The block's records are cut in STRETCHES equal stretches, one a warp has: the records at one place of all of them step together. A walk over
// the nodes, for all records side by side, gives each law near its z (``law_at``); a step then costs ten operations, and a walk only where z
// moved far.
//
// One block of 256 threads a disease. Bytes a round: 4 WIDTH^2 read, less what steps below ``least`` skip: at 1,024 records the correlation is
// 4 MB and stays in the card's cache. Operations: 25 NODES WIDTH for a walk, 2 WIDTH^2 a round.
//
// Constants from the caller: WIDTH (a multiple of 256: the most records of a block), STRETCHES (at most 256), NODES.
// Shapes: products, steps [disease][record of the block]; correlation [WIDTH][WIDTH]; record arrays [record][disease] from the block's first
// record on; classes [record]; density [disease][class][NODES]; node_exp [disease][NODES]; noise, changes, largest [disease].

#include "nodes.h"

#define PLACES (WIDTH / STRETCHES)
#define OWN (WIDTH / 256)
#define NEAR .3f  // how far a may lie from a law's own before a new walk

// The law at a, near ``law``: log Z by the same series.
__device__ __forceinline__ float log_normalizer_near(const Law& law, const float a)
{
    const float d = 0.5f * (a - law.at);
    return law.log_normalizer + d * (law.share + 0.5f * d * (law.second + d * (1.0f / 3.0f) * (law.third + 0.25f * d * law.fourth)));
}

extern "C" __global__ void chain(
    const double* __restrict__ products, const float* __restrict__ correlation, const double* __restrict__ squares, const double* __restrict__ log_scale,
    const int* __restrict__ classes, const float* __restrict__ density, const float* __restrict__ node_exp, const double* __restrict__ noise,
    double* __restrict__ mean, double* __restrict__ variance, double* __restrict__ shift, float* __restrict__ divergence, double* __restrict__ steps,
    double* __restrict__ changes, float* __restrict__ largest, const int records, const int diseases, const int class_count, const int rounds, const float least)
{
    __shared__ Law laws[WIDTH];
    __shared__ float t[WIDTH], m[WIDTH], z[WIDTH], odds[WIDTH];
    __shared__ float step_of[STRETCHES], most_of[STRETCHES];
    __shared__ double part_of[8];
    const int disease = blockIdx.x, thread = threadIdx.x;
    const double* const given = products + (long long)disease * records;
    const float* const lattice = node_exp + (long long)disease * NODES;
    const float* const densities = density + (long long)disease * class_count * NODES;

    for (int record = thread; record < WIDTH; record += 256) {  // odds of 0: a record without variation, which never steps
        const long long at = (long long)record * diseases + disease;
        const double precision = record < records ? squares[at] / noise[disease] : 0.0, root = sqrt(precision);
        const bool varies = precision > 0.0;
        odds[record] = varies ? (float)(exp(log_scale[at]) * precision) : 0.0f;
        t[record] = varies ? (float)(given[record] / (noise[disease] * root)) : 0.0f;
        m[record] = varies ? (float)(mean[at] * root) : 0.0f;
        z[record] = t[record] + m[record];
        laws[record].at = -1e30f;
    }
    __syncthreads();
    for (int round = 0; round < rounds; ++round) {
        for (int record = thread; record < WIDTH; record += 256) {
            const float now = t[record] + m[record], a = now * now;
            if (odds[record] > 0.0f && !(fabsf(a - laws[record].at) <= NEAR)) laws[record] = law_at(a, odds[record], densities + classes[record] * NODES, lattice, NODES);
        }
        if (thread < STRETCHES) most_of[thread] = 0.0f;
        __syncthreads();
        for (int place = 0; place < PLACES; ++place) {
            if (thread < STRETCHES) {
                const int record = thread * PLACES + place;
                float step = 0.0f;
                if (odds[record] > 0.0f) {
                    const float now = t[record] + m[record], a = now * now;
                    if (!(fabsf(a - laws[record].at) <= NEAR)) laws[record] = law_at(a, odds[record], densities + classes[record] * NODES, lattice, NODES);
                    float spread;
                    const float moved = now * share_near(laws[record], a, &spread);
                    step = moved - m[record];
                    m[record] = moved;
                    z[record] = now;
                }
                step_of[thread] = step;
                most_of[thread] = fmaxf(most_of[thread], fabsf(step));
            }
            __syncthreads();
            float moved[OWN];
            #pragma unroll
            for (int own = 0; own < OWN; ++own) moved[own] = 0.0f;
            #pragma unroll
            for (int stretch = 0; stretch < STRETCHES; ++stretch) {
                const float step = step_of[stretch];
                if (fabsf(step) > least) {
                    const float* const row = correlation + (long long)(stretch * PLACES + place) * WIDTH + thread;
                    #pragma unroll
                    for (int own = 0; own < OWN; ++own) moved[own] = fmaf(row[own * 256], step, moved[own]);
                }
            }
            #pragma unroll
            for (int own = 0; own < OWN; ++own) t[own * 256 + thread] -= moved[own];
            __syncthreads();
        }
        float most = 0.0f;
        for (int stretch = 0; stretch < STRETCHES; ++stretch) most = fmaxf(most, most_of[stretch]);
        if (round == 0 && thread == 0) largest[disease] = most;
        if (!(most > least)) break;
        __syncthreads();
    }
    double change = 0.0;
    for (int record = thread; record < records; record += 256) {
        const long long at = (long long)record * diseases + disease;
        const double precision = squares[at] / noise[disease];
        double step = 0.0;
        if (odds[record] > 0.0f) {
            const double root = sqrt(precision), before = mean[at] * root;
            const float a = z[record] * z[record];
            float spread;
            const float share = share_near(laws[record], a, &spread), own = z[record] * m[record] - 0.5f * m[record] * m[record] - log_normalizer_near(laws[record], a);
            const double moved = (double)m[record] - before;
            step = moved / root;
            mean[at] += step;
            variance[at] = (double)(share + a * spread) / precision;
            shift[at] = (double)z[record] * root;
            change += (double)own - (double)divergence[at] - moved * (given[record] / (noise[disease] * root));
            divergence[at] = own;
        }
        steps[(long long)disease * records + record] = step;
    }
    #pragma unroll
    for (int apart = 16; apart > 0; apart /= 2) change += __shfl_xor_sync(0xFFFFFFFFu, change, apart);
    if (thread % 32 == 0) part_of[thread / 32] = change;
    __syncthreads();
    if (thread == 0) {
        for (int warp = 1; warp < 8; ++warp) change += part_of[warp];
        changes[disease] = change;  // of the objective, without d'X'WXd / (2 noise), which the move of r gives
    }
}

// correlation [WIDTH][WIDTH] of a block's records without the covariates' part, from the sums of the products of their codes over the people.
// ``cross`` [covariate][record] = L^-1 C x with C C' = L L'. Records past the last, and those without variation, get zeros.
extern "C" __global__ void correlate(
    const float* const sums, const float* const means, const float* const scales, const float unit, const double* const cross, const int covariates,
    const double people, const int records, float* const correlation)
{
    const int row = blockIdx.y, column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= WIDTH) return;
    float found = 0.0f;
    if (row < records && column < records) {
        const int pairs[3][2] = {{row, column}, {row, row}, {column, column}};
        double value[3];
        for (int i = 0; i < 3; ++i) {
            const int one = pairs[i][0], other = pairs[i][1];
            const double codes = (double)unit * (double)unit * (double)sums[(long long)one * records + other] - people * (double)means[one] * (double)means[other];
            value[i] = codes / ((double)scales[one] * (double)scales[other]);
            for (int k = 0; k < covariates; ++k) value[i] -= cross[(long long)k * records + one] * cross[(long long)k * records + other];
        }
        if (value[1] > 0.0 && value[2] > 0.0) found = row == column ? 1.0f : (float)(value[0] / sqrt(value[1] * value[2]));
    }
    correlation[(long long)row * WIDTH + column] = found;
}

// After r has moved: the block's whole change of each disease's objective, added to ``objective``, and counted in ``rises`` where it went up.
extern "C" __global__ void tally(
    const double* const changes, const double* const curvatures, const double* const noise, double* const objective, int* const rises, const int diseases)
{
    const int disease = threadIdx.x + blockIdx.x * blockDim.x;
    if (disease >= diseases) return;
    const double bend = 0.5 * curvatures[disease] / noise[disease], change = changes[disease] + bend;
    objective[disease] += change;
    if (change > 1e-6 * bend) rises[disease] += 1;
}
