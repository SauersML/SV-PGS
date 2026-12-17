// Gibbs sampling of all effects, for many traits and several chains of each at once: every record's effect is drawn given all others. It is the sampler of
// piece_chains.py on a card.
//
// A column is a chain of the trait that ``owner`` names. ``draw`` walks through a piece's records in order, one at a time: the products x'r are exact when it
// begins, and each step is passed on to the later records by the records' correlation without what the covariates explain, one table for all traits that have the
// same ones, times the trait's exact x'Wx. The weights are not in the table: what they change in a correlation is made good by the next read only. Records
// that are linked must never step together, or the draws are no longer the posterior's. So only what isn't linked goes side by side: columns, and pieces from far
// apart in the genome, which have in common what unrelated records have by chance. ``take`` then rounds the steps to what r can move by, and the caller moves r
// by the true genotypes.
//
// In units of an effect's own precision P = x'Wx / noise: m = effect P^1/2, t = x'r / (noise P^1/2) and z = t + m, the record's estimate without its own
// part. At a node of prior variance v the effect has the share s = v P / (1 + v P) of it: m ~ N(z s, s), and the node has the weight pi (1 - s)^1/2 exp(z^2 s / 2).
// So a node is drawn, then m. The sums are not of the draws but of each law's mean and variance given the others, and of z, whose averages vary less.
//
// Random numbers come from a counter, Philox 4x32 with ten rounds (Salmon and others, 2011), of the record, the sweep, the trait and the chain. So a trait's random
// numbers don't depend on what else is on the card, nor on how the records are cut into pieces.
//
// After each pass linked records may trade their effects and nodes, or the negatives where they correlate negatively; without it an effect stays at the near copy that
// found it first. Which pairs are proposed depends on the correlations alone, and a trade undoes itself, so it is taken by the ratio of the posterior's densities.
// A warp weighs 32 proposals from the same state and takes the first that is accepted: those before it are refused as they would be one by one, those after it are
// weighed again.
//
// One block of 256 threads a column and piece. A place takes a walk of 25 NODES operations by one warp, and 2 WIDTH for its row of the table, which is on its way
// while the place before it steps. Bytes a pass: 2 WIDTH^2 read, from the card's cache.
//
// Constants from the caller: WIDTH (a multiple of 256: the most records of a piece), NODES.
// Shapes: products, steps [column][record of the group]; correlation [piece of the group][WIDTH][WIDTH], in UNIT; starts [piece of the group + 1]: their first records;
// members [record of the group]: its number among all; squares, log_scale [number][trait]; classes [number]; density [trait][class][NODES];
// node_exp [trait][NODES]; noise [trait]; owner [column]; names [column][2]: its trait and its chain, for the random numbers alone; sets [column]: the sums it adds to;
// bounds [record of the group + 1]: where its partners for a trade begin in partners, as places in its piece; effect [number][column];
// sums [4][number][set]: of the means, their squares, the variances and x'r / noise + P effect; scales [record of the group]: a code's per unit of the record.

#include "nodes.h"

#define OWN (WIDTH / 256)
#define LANE_NODES ((NODES + 31) / 32)
#define UNIT (1.0f / 32767.0f)  // of the correlations, as in piece_sweeps.py
#define WHOLE 2097152.0f  // 2^21, as in genotypes.cu
#if NODES > 256
#error "a drawn node is held in one byte"
#endif

// Four random words from a counter and a key.
__device__ __forceinline__ void random_words(unsigned* const words, unsigned first_key, unsigned second_key)
{
    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        const unsigned long long one = 0xD2511F53ull * words[0], other = 0xCD9E8D57ull * words[2];
        words[0] = (unsigned)(other >> 32) ^ words[1] ^ first_key;
        words[1] = (unsigned)other;
        words[2] = (unsigned)(one >> 32) ^ words[3] ^ second_key;
        words[3] = (unsigned)one;
        first_key += 0x9E3779B9u;
        second_key += 0xBB67AE85u;
    }
}

// A number above 0 and at most 1.
__device__ __forceinline__ float unit_of(const unsigned word) { return (float)((word >> 8) + 1u) * 5.9604645e-8f; }

extern "C" __global__ void draw(
    const double* __restrict__ products, const short* __restrict__ correlation, const int* __restrict__ starts, const int* __restrict__ members,
    const double* __restrict__ squares, const double* __restrict__ log_scale, const int* __restrict__ classes, const float* __restrict__ density,
    const float* __restrict__ node_exp, const double* __restrict__ noise, const int* __restrict__ owner, const int* __restrict__ names,
    const int* __restrict__ sets, const int* __restrict__ bounds, const short* __restrict__ partners, const double* __restrict__ effect, double* __restrict__ steps,
    float* const sums,
    const long long records, const int group, const int columns, const int traits, const int class_count, const int set_count, const int passes,
    const int turn, const unsigned long long seed)
{
    __shared__ float t[WIDTH], m[WIDTH], roots[WIDTH], odds[WIDTH], sum_of[4][WIDTH];
    __shared__ float chance[WIDTH], given[WIDTH];  // a draw's uniform number and its normal one; then a trade's uniform number and the pair's correlation
    __shared__ int pairs[WIDTH];
    __shared__ unsigned char nodes[WIDTH];
    __shared__ float step_of, other_step_of;
    __shared__ int traded;
    const int column = blockIdx.x, trait = owner[column], thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
    const int start = starts[blockIdx.y], count = starts[blockIdx.y + 1] - start;
    const long long first_of_column = (long long)column * group + start;
    const int* const own_members = members + start;
    const short* const own_correlation = correlation + (long long)blockIdx.y * WIDTH * WIDTH;
    const float *const lattice = node_exp + (long long)trait * NODES, *const densities = density + (long long)trait * class_count * NODES;

    for (int record = thread; record < WIDTH; record += 256) {  // odds of 0: a record that doesn't step
        float now = 0.0f, held = 0.0f, own_root = 0.0f, ratio = 0.0f;
        if (record < count) {
            const long long number = own_members[record], at = number * traits + trait;
            const double precision = squares[at] / noise[trait], root = sqrt(precision);
            if (precision > 0.0) {
                now = (float)(products[first_of_column + record] / (noise[trait] * root));
                held = (float)(effect[number * columns + column] * root);
                own_root = (float)root;
                ratio = (float)(exp(log_scale[at]) * precision);
            }
        }
        t[record] = now;
        m[record] = held;
        roots[record] = own_root;
        odds[record] = ratio;
        #pragma unroll
        for (int which = 0; which < 4; ++which) sum_of[which][record] = 0.0f;
    }
    for (int pass = 0; pass < passes; ++pass) {
        for (int record = thread; record < count; record += 256) {
            unsigned words[4] = {(unsigned)own_members[record], (unsigned)(turn + pass), (unsigned)names[2 * column], (unsigned)names[2 * column + 1]};
            random_words(words, (unsigned)seed, (unsigned)(seed >> 32));
            chance[record] = unit_of(words[0]);
            given[record] = sqrtf(-2.0f * logf(unit_of(words[1]))) * cospif(2.0f * unit_of(words[2]));
        }
        __syncthreads();
        float coming[OWN];  // the next place's row, on its way from the card's memory while this place steps
        #pragma unroll
        for (int own = 0; own < OWN; ++own) coming[own] = (float)own_correlation[own * 256 + thread];
        for (int place = 0; place < count; ++place) {
            float row[OWN];
            const long long next = min(place + 1, count - 1);
            #pragma unroll
            for (int own = 0; own < OWN; ++own) {
                row[own] = coming[own];
                coming[own] = (float)own_correlation[next * WIDTH + own * 256 + thread];
            }
            if (warp == 0) {
                const float ratio = odds[place], held = m[place], z = t[place] + held, a = z * z;
                if (ratio > 0.0f) {
                    const float* const own_density = densities + (long long)classes[own_members[place]] * NODES;
                    float share[LANE_NODES], root[LANE_NODES], upto[LANE_NODES], whole = 0.0f, one = 0.0f, two = 0.0f;
                    float peak = 0.0f;  // the largest exponent of a node that has a weight, for one without could take all others below what a float holds
                    #pragma unroll
                    for (int own = 0; own < LANE_NODES; ++own) {
                        const int node = own * 32 + lane;
                        share[own] = root[own] = 0.0f;
                        if (node < NODES) {
                            const float by = ratio * lattice[node], loss = rsqrtf(1.0f + by);
                            share[own] = by * loss * loss;
                            root[own] = own_density[node] * loss;
                            if (root[own] > 0.0f) peak = fmaxf(peak, 0.5f * a * share[own]);
                        }
                    }
                    #pragma unroll
                    for (int apart = 16; apart > 0; apart /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, apart));
                    #pragma unroll
                    for (int own = 0; own < LANE_NODES; ++own) {
                        const float weight = root[own] > 0.0f ? root[own] * expf(0.5f * a * share[own] - peak) : 0.0f;
                        whole += weight;
                        one += weight * share[own];
                        two += weight * share[own] * share[own];
                        upto[own] = whole;
                    }
                    // Lane after lane, each with its nodes in order: the running sum, in which the drawn node is the first to reach its chance.
                    float reached = whole;
                    #pragma unroll
                    for (int apart = 1; apart < 32; apart *= 2) {
                        const float before = __shfl_up_sync(0xFFFFFFFFu, reached, apart);
                        if (lane >= apart) reached += before;
                    }
                    #pragma unroll
                    for (int apart = 16; apart > 0; apart /= 2) {
                        one += __shfl_xor_sync(0xFFFFFFFFu, one, apart);
                        two += __shfl_xor_sync(0xFFFFFFFFu, two, apart);
                    }
                    const float all = __shfl_sync(0xFFFFFFFFu, reached, 31), target = chance[place] * all, before = reached - whole;
                    const int chosen = __ffs(__ballot_sync(0xFFFFFFFFu, reached >= target)) - 1;
                    __syncwarp();  // every lane has read what one of them now writes
                    if (lane == chosen) {
                        int pick = (NODES - 1 - lane) / 32;  // the lane's last
                        #pragma unroll
                        for (int own = LANE_NODES - 1; own >= 0; --own)
                            if (before + upto[own] >= target) pick = own;
                        const float drawn = z * share[pick] + sqrtf(share[pick]) * given[place];
                        m[place] = drawn;
                        nodes[place] = (unsigned char)(pick * 32 + lane);
                        step_of = drawn - held;
                    }
                    if (lane == 0) {
                        const float mean = one / all;
                        sum_of[0][place] += z * mean;
                        sum_of[1][place] += a * mean * mean;
                        sum_of[2][place] += mean + a * (two / all - mean * mean);
                        sum_of[3][place] += z;
                    }
                } else if (lane == 0) step_of = 0.0f;
            }
            __syncthreads();
            const float step = step_of * UNIT;
            #pragma unroll
            for (int own = 0; own < OWN; ++own) t[own * 256 + thread] -= row[own] * step;
            __syncthreads();
        }
        for (int proposal = thread; proposal < count; proposal += 256) {  // the highest bit tells these random numbers from the draws'
            unsigned words[4] = {(unsigned)own_members[proposal] | 0x80000000u, (unsigned)(turn + pass), (unsigned)names[2 * column], (unsigned)names[2 * column + 1]};
            random_words(words, (unsigned)seed, (unsigned)(seed >> 32));
            const int one = (int)__umulhi(words[0], (unsigned)count), from = bounds[start + one], among = bounds[start + one + 1] - from;
            pairs[proposal] = -1;
            if (among == 0) continue;
            const int other = partners[from + (int)__umulhi(words[1], (unsigned)among)];
            pairs[proposal] = one << 16 | other;
            chance[proposal] = unit_of(words[2]);
            given[proposal] = (float)own_correlation[(long long)one * WIDTH + other] * UNIT;
        }
        __syncthreads();
        for (int proposal = 0;;) {
            if (warp == 0) {
                int taker = -1;
                for (; taker < 0 && proposal < count; proposal += taker < 0 ? 32 : taker + 1) {
                    const int own = proposal + lane, pair = own < count ? pairs[own] : -1, one = pair >> 16, other = pair & 0xFFFF;
                    float step = 0.0f, other_step = 0.0f;
                    bool taken = false;
                    if (pair >= 0 && odds[one] > 0.0f && odds[other] > 0.0f) {
                        const float sign = given[own] > 0.0f ? 1.0f : -1.0f, held = m[one], other_held = m[other];
                        const float to = sign * other_held * (roots[one] / roots[other]), other_to = sign * held * (roots[other] / roots[one]);
                        const int node = nodes[one], other_node = nodes[other];
                        const float *const of_one = densities + (long long)classes[own_members[one]] * NODES, *const of_other = densities + (long long)classes[own_members[other]] * NODES;
                        step = to - held;
                        other_step = other_to - other_held;
                        float change = step * t[one] + other_step * t[other] - 0.5f * (step * step + other_step * other_step) - step * other_step * given[own];
                        change -= 0.5f * (to * to / (odds[one] * lattice[other_node]) - other_held * other_held / (odds[other] * lattice[other_node]));
                        change -= 0.5f * (other_to * other_to / (odds[other] * lattice[node]) - held * held / (odds[one] * lattice[node]));
                        change += logf(of_one[other_node] / of_other[other_node]) + logf(of_other[node] / of_one[node]);
                        taken = chance[own] <= expf(change);
                    }
                    taker = __ffs(__ballot_sync(0xFFFFFFFFu, taken)) - 1;
                    __syncwarp();  // every lane has read what one of them now writes
                    if (lane == taker) {
                        const unsigned char node = nodes[one];
                        m[one] += step;
                        m[other] += other_step;
                        nodes[one] = nodes[other];
                        nodes[other] = node;
                        step_of = step;
                        other_step_of = other_step;
                        traded = pair;
                    }
                }
                if (taker < 0 && lane == 0) traded = -1;
            }
            __syncthreads();
            if (traded < 0) break;
            const short *const row = own_correlation + (long long)(traded >> 16) * WIDTH, *const other_row = own_correlation + (long long)(traded & 0xFFFF) * WIDTH;
            const float step = step_of * UNIT, other_step = other_step_of * UNIT;
            #pragma unroll
            for (int own = 0; own < OWN; ++own) t[own * 256 + thread] -= (float)row[own * 256 + thread] * step + (float)other_row[own * 256 + thread] * other_step;
            __syncthreads();
        }
    }
    for (int record = thread; record < count; record += 256) {
        const long long number = own_members[record], at = number * set_count + sets[column], all = records * set_count;
        if (!(odds[record] > 0.0f)) { steps[first_of_column + record] = effect[number * columns + column]; continue; }
        const float root = roots[record];
        steps[first_of_column + record] = (double)m[record] / (double)root;
        // Chains of one set add to the same places.
        atomicAdd(sums + at, sum_of[0][record] / root);
        atomicAdd(sums + all + at, sum_of[1][record] / (root * root));
        atomicAdd(sums + 2 * all + at, sum_of[2][record] / (root * root));
        atomicAdd(sums + 3 * all + at, sum_of[3][record] * root);
    }
}

// The drawn effects in ``steps`` as steps from the old ones, rounded to whole numbers of 2^-21 of the group's largest per code, by which r moves exactly.
// The effects move by the same: r stays their own, however many sweeps there are. One block of 256 threads a column.
extern "C" __global__ void take(
    const int* const members, const float* const scales, double* const effect, double* const steps, const int group, const int columns)
{
    __shared__ float peak_of[8];
    const int column = blockIdx.x, thread = threadIdx.x;
    double* const own = steps + (long long)column * group;
    float peak = 0.0f;
    for (int record = thread; record < group; record += 256) {
        own[record] -= effect[(long long)members[record] * columns + column];
        if (own[record] != 0.0) peak = fmaxf(peak, fabsf((float)(own[record] / (double)scales[record])));
    }
    #pragma unroll
    for (int apart = 16; apart > 0; apart /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, apart));
    if (thread % 32 == 0) peak_of[thread / 32] = peak;
    __syncthreads();
    #pragma unroll
    for (int warp = 0; warp < 8; ++warp) peak = fmaxf(peak, peak_of[warp]);
    const float per_peak = peak > 0.0f ? WHOLE / peak : 0.0f;
    for (int record = thread; record < group; record += 256) {
        if (own[record] == 0.0) continue;
        const int whole = __float2int_rn((float)(own[record] / (double)scales[record]) * per_peak);
        own[record] = (double)scales[record] * ((double)whole * ((double)peak / (double)WHOLE));
        effect[(long long)members[record] * columns + column] += own[record];
    }
}
