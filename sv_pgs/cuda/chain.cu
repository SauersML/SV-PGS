// The records of one block updated in order, for every disease, from exact products x'r: a step is corrected for the later records by the
// genotypes' own correlation, one for all diseases, times the disease's exact x'Wx. The caller then moves r by the true genotypes, so the
// correlation has no part where every step is 0, and the exact change of the objective is known.
//
// Several blocks from places far apart in the genome, a group, step from the same r, each with its own correlation, and r moves once for all of them:
// the arrays of people cross the card's memory once a group. What the blocks have in common counts like any other correlation that wasn't foreseen.
//
// A disease whose people have other correlations than all gets a shorter step, so that no group makes it worse. ``chain`` therefore only walks,
// and ``propose`` writes the new laws beside the old ones. Once r has moved, the step's true curvature Q = d'X'WXd / noise is known beside the foreseen Q~, and
// ``judge`` sets the length a. With D = sum of P d^2 and C the objective's change without Q / 2, going from the old laws to the new ones by a changes the
// objective by at most a (C + D / 2) + a^2 (Q - D) / 2, since KL is convex. a = E / (E + Q - Q~) with E = -2 C - D makes that at most -a^2 times the
// decrease that was foreseen, and is 1 where the correlation is exact. The whole step's exact change is known by then, and it stands if it decreases the objective
// by as much: a shorter one costs X d again. ``shorten`` finds the laws whose means have moved by a d.
// Only where E <= 0, which takes laws wider than the data alone would leave them, is no length sure to help: then the step is taken back and half
// as many records step together. One record's step needs no correlation and is exact, so a disease never gets stuck.
//
// In units of an effect's own precision P = x'Wx / noise: z = h P^-1/2, m = mean P^1/2 and t = x'r / (noise P^1/2), so that z = t + m, and a
// step of m moves each other t by -correlation x step. All of it fits single precision. r moves by whole numbers of 2^-21 of a group's largest
// d / scale (``cut_records``), so ``propose`` rounds the steps to those, and the means move by the same: r stays the means' own, however large one step is.
//
// Every disease visits a block's records in turns of its own; the correlation is the same for all of them. The turns are cut in STRETCHES equal
// stretches, one a warp has: the records at one place of all of them step together. A walk over
// the nodes, for all records side by side, gives each law near its z (``law_at``); a step then costs ten operations, and a walk only where z
// moved far, which the stretch's warp then shares.
//
// One block of 256 threads a disease and block of records. Bytes a round: 2 WIDTH^2 read, each row a place ahead of its step, since waiting for it takes as long
// as the step: at 1,024 records the correlation is 2 MB and stays in the card's cache. Operations: 25 NODES WIDTH for a walk, 2 WIDTH^2 a round.
//
// Constants from the caller: WIDTH (a multiple of 256: the most records of a block), STRETCHES (at most 8), NODES.
// Shapes: products, steps [disease][record of the group]; correlation [block of the group][WIDTH][WIDTH], in UNIT; starts [block of the group + 1]: their first
// records; turns [record][disease]: which record of its block a disease visits at each place; walked [5][record][disease]: t, m, z, variance and log Z after
// the walk; record arrays [record][disease] from the group's first record on; classes [record]; density [disease][class][NODES]; node_exp [disease][NODES];
// noise, largest [disease]; first, last [disease]: the records that step; settled [disease]: the noise at which the laws were made; sums [disease][SUMS];
// lengths, outcomes [disease]; proposed [2][record][disease]: variance and shift, and divergences [record][disease]; scales [record]: a code's per unit of
// the record.

#include "nodes.h"

#define PLACES (WIDTH / STRETCHES)
#define OWN (WIDTH / 256)
#define NEAR .3f  // how far a may lie from a law's own before a new walk
#define UNIT (1.0f / 32767.0f)  // of the correlations, as in piece_sweeps.py
#define WHOLE 2097152.0f  // 2^21, as in genotypes.cu
#define INFINITY __int_as_float(0x7F800000)  // there is no <math.h> where a kernel is compiled at run time

// The law at a, near ``law``: log Z by the same series.
__device__ __forceinline__ float log_normalizer_near(const Law& law, const float a)
{
    const float d = 0.5f * (a - law.at);
    return law.log_normalizer + d * (law.share + 0.5f * d * (law.second + d * (1.0f / 3.0f) * (law.third + 0.25f * d * law.fourth)));
}

// A block's sums for a disease: C; D; Q~; and how far C is off by rounding.
#define CHANGE 0
#define SQUARE 1
#define FORESEEN 2
#define ROUNDING 3
#define SUMS 4
#define SINGLE 1.2e-7

// What a record's law adds to C - (step x its product): z m - m^2 / 2 - log Z at the new law less the same at the old one. log Z is the integral of the
// mean over z, so for a small step the difference comes from both ends' z, m and variance, without the rounding of two logarithms. ``held`` is the
// old value: NaN before a first step, which stands whatever it does.
struct End { double z, m, v; };
__device__ __forceinline__ double law_change(const End& from, const End& to, const double own, const double held, const bool settled, double* const rounding)
{
    const double dz = to.z - from.z, dm = to.m - from.m;
    if (isnan(held)) { *rounding = INFINITY; return own; }
    if (settled && fabs(dz) < 0.1) {
        *rounding = 2.0 * SINGLE * fabs(dm) * (fabs(to.z) + fabs(to.m));
        return 0.5 * dm * (from.z + to.z - from.m - to.m) + dz * dz * (to.v - from.v) / 12.0;
    }
    *rounding = 2.0 * SINGLE * (1.0 + fabs(to.z * to.m));  // log Z is the logarithm of a sum near 1
    return own - held;
}

// The sums over a block's threads, the same for each of them.
__device__ __forceinline__ void sum_up(double* const values, double (*const part_of)[8])
{
    #pragma unroll
    for (int i = 0; i < SUMS; ++i) {
        #pragma unroll
        for (int apart = 16; apart > 0; apart /= 2) values[i] += __shfl_xor_sync(0xFFFFFFFFu, values[i], apart);
        if (threadIdx.x % 32 == 0) part_of[i][threadIdx.x / 32] = values[i];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < SUMS; ++i) {
        values[i] = 0.0;
        #pragma unroll
        for (int warp = 0; warp < 8; ++warp) values[i] += part_of[i][warp];
    }
    __syncthreads();
}

extern "C" __global__ void chain(
    const double* __restrict__ products, const short* __restrict__ correlation, const int* __restrict__ starts,
    const unsigned short* __restrict__ turns, const double* __restrict__ squares, const double* __restrict__ log_scale, const int* __restrict__ classes,
    const float* __restrict__ density, const float* __restrict__ node_exp, const double* __restrict__ noise, const double* __restrict__ mean,
    const int* __restrict__ first, const int* __restrict__ last, float* __restrict__ walked,
    const int group, const int diseases, const int class_count, const int rounds, const float least)
{
    __shared__ Law laws[WIDTH];
    __shared__ float t[WIDTH], m[WIDTH], z[WIDTH], odds[WIDTH];
    __shared__ float step_of[STRETCHES], most_of[STRETCHES];
    __shared__ unsigned short turn[WIDTH];
    const int disease = blockIdx.x, thread = threadIdx.x, warp = thread / 32, lane = thread % 32, start = starts[blockIdx.y], records = starts[blockIdx.y + 1] - start;
    const int from = first[disease] - start, to = last[disease] - start;
    const long long all = (long long)group * diseases;
    const double* const given = products + (long long)disease * group + start;
    const short* const own_correlation = correlation + (long long)blockIdx.y * WIDTH * WIDTH;
    const float* const lattice = node_exp + (long long)disease * NODES;
    const float* const densities = density + (long long)disease * class_count * NODES;

    for (int record = thread; record < WIDTH; record += 256) {  // odds of 0: a record that doesn't step
        const long long at = (long long)(start + record) * diseases + disease;
        const double precision = record < records ? squares[at] / noise[disease] : 0.0, root = sqrt(precision);
        const bool varies = precision > 0.0;
        odds[record] = varies && record >= from && record < to ? (float)(exp(log_scale[at]) * precision) : 0.0f;
        t[record] = varies ? (float)(given[record] / (noise[disease] * root)) : 0.0f;
        m[record] = varies ? (float)(mean[at] * root) : 0.0f;
        z[record] = t[record] + m[record];
        turn[record] = record < records ? turns[at] : record;
        laws[record].at = -1e30f;
    }
    __syncthreads();
    for (int round = 0; round < rounds; ++round) {
        for (int record = thread; record < WIDTH; record += 256) {
            const float now = t[record] + m[record], a = now * now;
            if (odds[record] > 0.0f && !(fabsf(a - laws[record].at) <= NEAR)) laws[record] = law_at(a, odds[record], densities + classes[start + record] * NODES, lattice, NODES);
        }
        if (thread < STRETCHES) most_of[thread] = 0.0f;
        __syncthreads();
        float coming[STRETCHES][OWN];  // the next place's rows, on their way from the card's memory while this place steps
        #pragma unroll
        for (int stretch = 0; stretch < STRETCHES; ++stretch)
            #pragma unroll
            for (int own = 0; own < OWN; ++own) coming[stretch][own] = (float)own_correlation[(long long)turn[stretch * PLACES] * WIDTH + own * 256 + thread];
        for (int place = 0; place < PLACES; ++place) {
            float row[STRETCHES][OWN];
            const int next = min(place + 1, PLACES - 1);
            #pragma unroll
            for (int stretch = 0; stretch < STRETCHES; ++stretch)
                #pragma unroll
                for (int own = 0; own < OWN; ++own) {
                    row[stretch][own] = coming[stretch][own];
                    coming[stretch][own] = (float)own_correlation[(long long)turn[stretch * PLACES + next] * WIDTH + own * 256 + thread];
                }
            if (warp < STRETCHES) {
                const int record = turn[warp * PLACES + place];
                float step = 0.0f;
                if (odds[record] > 0.0f) {
                    const float held = m[record], now = t[record] + held, a = now * now;
                    Law law = laws[record];
                    const bool far = !(fabsf(a - law.at) <= NEAR);
                    if (far) law = law_by_warp(a, odds[record], densities + classes[start + record] * NODES, lattice, NODES);
                    float spread;
                    const float moved = now * share_near(law, a, &spread);
                    step = moved - held;
                    __syncwarp();  // every lane has read what the first one now writes
                    if (lane == 0) {
                        if (far) laws[record] = law;
                        m[record] = moved;
                        z[record] = now;
                    }
                }
                if (lane == 0) {
                    step_of[warp] = step;
                    most_of[warp] = fmaxf(most_of[warp], fabsf(step));
                }
            }
            __syncthreads();
            float moved[OWN];
            #pragma unroll
            for (int own = 0; own < OWN; ++own) moved[own] = 0.0f;
            #pragma unroll
            for (int stretch = 0; stretch < STRETCHES; ++stretch) {
                const float step = step_of[stretch];
                if (!(fabsf(step) > least)) continue;
                #pragma unroll
                for (int own = 0; own < OWN; ++own) moved[own] = fmaf(row[stretch][own], step * UNIT, moved[own]);
            }
            #pragma unroll
            for (int own = 0; own < OWN; ++own) t[own * 256 + thread] -= moved[own];
            __syncthreads();
        }
        float most = 0.0f;
        for (int stretch = 0; stretch < STRETCHES; ++stretch) most = fmaxf(most, most_of[stretch]);
        if (!(most > least)) break;
        __syncthreads();
    }
    for (int record = thread; record < records; record += 256) {
        if (!(odds[record] > 0.0f)) continue;
        const long long at = (long long)(start + record) * diseases + disease;
        const float a = z[record] * z[record];
        float spread;
        const float share = share_near(laws[record], a, &spread);
        walked[at] = t[record];
        walked[all + at] = m[record];
        walked[2 * all + at] = z[record];
        walked[3 * all + at] = share + a * spread;
        walked[4 * all + at] = log_normalizer_near(laws[record], a);
    }
}

// The walked laws as proposals: the group's steps, rounded to what r can move by, and its sums. One block of 256 threads a disease.
extern "C" __global__ void propose(
    const double* __restrict__ products, const float* __restrict__ walked, const float* __restrict__ scales, const double* __restrict__ squares,
    const double* __restrict__ noise, const double* __restrict__ mean, const double* __restrict__ variance, const double* __restrict__ shift,
    const float* __restrict__ divergence, const double* __restrict__ settled, const int* __restrict__ first, const int* __restrict__ last,
    double* __restrict__ proposed, float* __restrict__ divergences, double* __restrict__ steps, double* __restrict__ sums, float* __restrict__ largest,
    const int group, const int diseases)
{
    __shared__ double part_of[SUMS][8];
    const int disease = blockIdx.x, thread = threadIdx.x, from = first[disease], to = last[disease];
    const long long all = (long long)group * diseases;
    const double* const given = products + (long long)disease * group;
    float most = 0.0f, peak = 0.0f;  // the largest step in its effect's own standard deviations, and the largest |d / scale|
    for (int record = thread; record < group; record += 256) {
        const long long at = (long long)record * diseases + disease;
        if (record < from || record >= to || !(squares[at] > 0.0)) continue;
        const double root = sqrt(squares[at] / noise[disease]), step = (double)walked[all + at] / root - mean[at];
        most = fmaxf(most, fabsf((float)(step * root)));
        peak = fmaxf(peak, fabsf((float)(step / (double)scales[record])));
    }
    #pragma unroll
    for (int apart = 16; apart > 0; apart /= 2) {
        most = fmaxf(most, __shfl_xor_sync(0xFFFFFFFFu, most, apart));
        peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, apart));
    }
    if (thread % 32 == 0) { part_of[0][thread / 32] = most; part_of[1][thread / 32] = peak; }
    __syncthreads();
    #pragma unroll
    for (int warp = 0; warp < 8; ++warp) { most = fmaxf(most, (float)part_of[0][warp]); peak = fmaxf(peak, (float)part_of[1][warp]); }
    __syncthreads();
    if (thread == 0 && from < to) largest[disease] = from ? fmaxf(largest[disease], most) : most;
    const float per_peak = peak > 0.0f ? WHOLE / peak : 0.0f;
    double found[SUMS] = {0.0, 0.0, 0.0, 0.0};
    for (int record = thread; record < group; record += 256) {
        const long long at = (long long)record * diseases + disease;
        double step = 0.0;
        if (record >= from && record < to && squares[at] > 0.0) {
            const double precision = squares[at] / noise[disease], root = sqrt(precision), start = given[record] / (noise[disease] * root);
            const int whole = __float2int_rn((float)(((double)walked[all + at] / root - mean[at]) / (double)scales[record]) * per_peak);
            step = (double)scales[record] * ((double)whole * ((double)peak / (double)WHOLE));
            const float z = walked[2 * all + at];
            const End from_law = {shift[at] / root, mean[at] * root, variance[at] * precision}, to_law = {(double)z, from_law.m + step * root, (double)walked[3 * all + at]};
            const float own = z * (float)to_law.m - 0.5f * (float)to_law.m * (float)to_law.m - walked[4 * all + at];
            const double moved = to_law.m - from_law.m;
            double rounding;
            found[CHANGE] += law_change(from_law, to_law, (double)own, (double)divergence[at], settled[disease] == noise[disease], &rounding) - moved * start;
            found[SQUARE] += moved * moved;
            found[FORESEEN] += moved * (start - (double)walked[at]);
            found[ROUNDING] += rounding;
            proposed[at] = to_law.v / precision;
            proposed[all + at] = to_law.z * root;
            divergences[at] = own;
        }
        steps[(long long)disease * group + record] = step;
    }
    sum_up(found, part_of);
    if (thread < SUMS) sums[disease * SUMS + thread] = found[thread];
}

// correlation [WIDTH][WIDTH], in UNIT, of a block's records without the covariates' part, from the sums of the products of their tile's rows over the people.
// ``cross`` [covariate][record] = L^-1 C x with C C' = L L'. Records past the last, and those without variation, get zeros.
extern "C" __global__ void correlate(
    const float* const sums, const float* const means, const float* const scales, const double* const cross, const int covariates,
    const double people, const int records, short* const correlation)
{
    const int row = blockIdx.y, column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= WIDTH) return;
    float found = 0.0f;
    if (row < records && column < records) {
        const int pairs[3][2] = {{row, column}, {row, row}, {column, column}};
        double value[3];
        for (int i = 0; i < 3; ++i) {
            const int one = pairs[i][0], other = pairs[i][1];
            const double codes = (double)sums[(long long)one * records + other] - people * (double)means[one] * (double)means[other];
            value[i] = codes / ((double)scales[one] * (double)scales[other]);
            for (int k = 0; k < covariates; ++k) value[i] -= cross[(long long)k * records + one] * cross[(long long)k * records + other];
        }
        if (value[1] > 0.0 && value[2] > 0.0) found = row == column ? 1.0f : (float)fmin(fmax(value[0] / sqrt(value[1] * value[2]), -1.0), 1.0);
    }
    correlation[(long long)row * WIDTH + column] = (short)__float2int_rn(found / UNIT);
}

// The step's length for each disease, once r has moved by all of it. ``outcomes``: 0 the whole step, whose exact change goes to ``objective``; 1 a shorter
// one; 2 none. ``peaks`` and ``centres`` of the products X d become those of what r has to move back by, -(1 - a) X d.
extern "C" __global__ void judge(
    const double* const sums, const double* const curvatures, const double* const noise, const int* const first, const int* const last,
    double* const objective, double* const lengths, int* const outcomes, int* const shortened, int* const rises, float* const peaks, double* const centres,
    const int diseases)
{
    const int disease = threadIdx.x + blockIdx.x * blockDim.x;
    if (disease >= diseases) return;
    const double* const found = sums + disease * SUMS;
    const double curvature = curvatures[disease] / noise[disease], change = found[CHANGE] + 0.5 * curvature, excess = curvature - found[FORESEEN];
    // The products are exact to about a millionth.
    const double rounding = found[ROUNDING] + 2e-6 * curvature, room = -2.0 * found[CHANGE] - found[SQUARE];
    const double foreseen = -found[CHANGE] - 0.5 * found[FORESEEN], shorter = room > 0.0 ? room / (room + excess) : 0.0;
    double length = 1.0;
    int outcome = 0;
    if (last[disease] - first[disease] > 1 && 0.5 * excess > rounding) {
        if (room > 0.0 && shorter * shorter * foreseen > -change) { length = shorter; outcome = 1; shortened[disease] += 1; }
        else if (room <= 0.0 && change > rounding) { length = 0.0; outcome = 2; rises[disease] += 1; }
    }
    if (!outcome) objective[disease] += change;
    // The part that goes back is what single precision makes of it: ``length`` is the rest of the step.
    const float peak = peaks[disease], less = peak * (float)(length - 1.0);
    const double part = peak > 0.0f ? (double)less / (double)peak : 0.0;
    lengths[disease] = 1.0 + part;
    outcomes[disease] = outcome;
    peaks[disease] = less;
    centres[disease] *= part;
}

// The proposed laws of the diseases with a shorter step become those with the means mean + a d (``steps``): z from z share(z^2) = that mean, which rises with z.
// Their exact change goes to ``objective``. One block of 256 threads a disease; about five walks a record.
extern "C" __global__ void shorten(
    const double* const products, const double* const squares, const double* const log_scale, const int* const classes, const float* const density,
    const float* const node_exp, const double* const noise, const double* const mean, const double* const variance, const double* const shift,
    const float* const divergence, const double* const settled, const int* const first, const int* const last, const double* const curvatures,
    const double* const lengths, const int* const outcomes, const double* const steps, double* const proposed, float* const divergences, double* const objective,
    const int records, const int diseases, const int class_count)
{
    __shared__ double part_of[SUMS][8];
    const int disease = blockIdx.x;
    if (outcomes[disease] != 1) return;
    const long long all = (long long)records * diseases;
    const double length = lengths[disease];
    const float* const lattice = node_exp + (long long)disease * NODES;
    const float* const densities = density + (long long)disease * class_count * NODES;
    double found[SUMS] = {0.0, 0.0, 0.0, 0.0};
    for (int record = first[disease] + threadIdx.x; record < last[disease]; record += 256) {
        const long long at = (long long)record * diseases + disease;
        if (!(squares[at] > 0.0)) continue;
        const double precision = squares[at] / noise[disease], root = sqrt(precision), step = length * steps[(long long)disease * records + record];
        const End from = {shift[at] / root, mean[at] * root, variance[at] * precision};
        const float odds = (float)(exp(log_scale[at]) * precision), wanted = (float)((mean[at] + step) * root);
        float z = (float)(from.z + length * (proposed[all + at] / root - from.z)), low = -INFINITY, high = INFINITY, share, spread;
        Law law;
        for (int turn = 0; ; ++turn) {
            law = law_at(z * z, odds, densities + classes[record] * NODES, lattice, NODES);
            share = share_near(law, z * z, &spread);
            const float off = z * share - wanted, reach = fmaxf(1.0f, fabsf(z));
            if (off > 0.0f) high = z; else low = z;
            float next = z - fminf(fmaxf(off / (share + z * z * spread), -reach), reach);
            if (!(next >= low && next <= high)) next = 0.5f * (low + high);
            if (turn == 40 || !(fabsf(next - z) > 1e-6f * reach)) break;
            z = next;
        }
        const double m = (mean[at] + step) * root;
        const float own = z * (float)m - 0.5f * (float)m * (float)m - log_normalizer_near(law, z * z);
        const End to = {(double)z, m, (double)(share + z * z * spread)};
        double rounding;
        found[CHANGE] += law_change(from, to, (double)own, (double)divergence[at], settled[disease] == noise[disease], &rounding)
            - step * products[(long long)disease * records + record] / noise[disease];
        proposed[at] = to.v / precision;
        proposed[all + at] = to.z * root;
        divergences[at] = own;
    }
    sum_up(found, part_of);
    if (threadIdx.x == 0) objective[disease] += found[CHANGE] + 0.5 * length * length * curvatures[disease] / noise[disease];
}

// The means move by their step's length, and the proposed laws come into their places, except the refused ones.
extern "C" __global__ void settle(
    const int* const outcomes, const double* const lengths, const double* const steps, const int* const first, const int* const last, const double* const squares,
    const double* const proposed, const float* const divergences, double* const mean, double* const variance, double* const shift, float* const divergence, const int records, const int diseases)
{
    const int record = blockIdx.x, disease = blockIdx.y * blockDim.x + threadIdx.x;
    if (disease >= diseases) return;
    const long long at = (long long)record * diseases + disease, all = (long long)records * diseases;
    if (outcomes[disease] == 2 || record < first[disease] || record >= last[disease] || !(squares[at] > 0.0)) return;
    mean[at] += lengths[disease] * steps[(long long)disease * records + record];
    variance[at] = proposed[at];
    shift[at] = proposed[all + at];
    divergence[at] = divergences[at];
}
