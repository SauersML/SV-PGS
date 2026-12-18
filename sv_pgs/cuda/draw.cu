// Gibbs sampling of all effects, for many traits and several chains of each at once: every record's effect is drawn given all others. It is the sampler of
// visits.py on a card.
//
// A column is a chain of the trait that ``owner`` names. ``draw`` walks through a piece's records in order, one at a time: the products x'r are exact when it
// begins, and each step is passed on to the later records by the records' correlation without what the covariates explain, times the trait's exact x'Wx. The
// correlations are those among the trait's own people at their weights (tables.cu): everybody's where all count alike, and a table of its own for any other trait, a yes/no one among them. Records
// that are linked must never step together, or the draws are no longer the posterior's. So only what isn't linked goes side by side: columns, and pieces from far
// apart in the genome, which have in common what unrelated records have by chance. ``take`` then rounds the steps to what r can move by, and the caller moves r
// by the true genotypes.
//
// In units of an effect's own precision P = x'Wx / noise: m = effect P^1/2, t = x'r / (noise P^1/2) and z = t + m, the record's estimate without its own
// part. At a node of prior variance v the effect has the share s = v P / (1 + v P) of it: m ~ N(z s, s), and the node has the weight pi (1 - s)^1/2 exp(z^2 s / 2).
// So a node is drawn, then m. A record of which a trait's people show nothing, x'Wx = 0, is drawn from its law alone: P is LEAST there, and t is 0. All effects of a chain have a size of their own, a number that is added to the log variance of every node. Where records have a chance to act, a node's
// weight is times that chance if the node acts, and times 1 less it if not. The sums are not of the draws but of each law's mean and variance given the others, and of z, whose averages vary less.
//
// The law may be made of NUMBERS numbers, which change a node's log weight by its rate and its log variance by its stretch. The slope of the log evidence in one of them
// has a part from every record: the mean over its nodes of rate + stretch s ((1 - s) z^2 - 1) / 2.
//
// A yes/no trait's record has a likelihood of its own, exp(b pull - K(b + shift)) (yes_no.h), at a noise of 1; the shift is what the others have moved since the reference along its
// genotype. Its effect is counted in the record's own unit, of which its standard error has one or more. At a node that is narrow in that unit the likelihood is a parabola with K's slope and
// curvature at the shift: with pull - K' in place of z and K'' v in place of P v all is as above. The other nodes are summed over points, the same for all of a trait's records, whose
// masses yes_no.cu has made: a point has the weight mass exp(b pull - K(b + shift) + K(shift)). In a trade the likelihood of two effects is the mean of the two orders, one first and
// then the other, and their densities are those under their narrow nodes or under all wide ones together. An effect of a node that is narrow for one of the two records alone stays.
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
// Constants from the caller: WIDTH (a multiple of 256: the most records of a piece), NODES, ACTING (1 where records have a chance to act, else 0), NUMBERS, SIZES (0 for measured
// traits; for yes/no ones the points from 0 on, a multiple of 32).
// Shapes: products, steps [column][record of the group]; tables [trait]: where its correlations are, [piece of the group][WIDTH][WIDTH], in UNIT; starts [piece of the group + 1]: their first records;
// members [record of the group]: its number among all; squares, log_scale [number][trait]; classes [number]; density [trait][class][NODES];
// node_exp [trait][NODES]; acting [number][trait]; acts [trait][NODES]: 1 or 0; rates, stretches [trait][NUMBERS][NODES]; noise, sizes, owner [column]; names [column][2]: its trait and its chain, for the random numbers alone; sets [column]: the sums it adds to;
// links [trait]: where its records' partners for a trade are, [piece of the group][WIDTH][WIDTH / 32], a bit each; effect [number][column];
// laws [SUMS][column][record of the group]: of the means, their squares, the variances, x'r / noise + P effect and the slopes, a chain's sums over the passes that
// count, those after the first ``before``; sums [SUMS][number][set];
// scales [record of the group]: a code's per unit of the record;
// terms [number][trait][4]: pull, bend, share and square of yes_no.h in the record's unit; far [trait][SIZES]: the points in units; masses [law][record from starts[0] on][SIZES][1 + NUMBERS],
// as yes_no.cu leaves them for ``own_records`` records; law_of [column].

#include "nodes.h"
#include "yes_no.h"

#define OWN (WIDTH / 256)
#define LANE_NODES ((NODES + 31) / 32)
#define LANE_SIZES (SIZES / 32)
#define ENTRIES (LANE_NODES + 2 * LANE_SIZES)  // a lane's nodes, and then each of its points with its negative
#define WIDE 255  // in place of a drawn node: a point, of all wide nodes together
#define UNIT (1.0f / 32767.0f)  // of the correlations, as in piece_sweeps.py
#define WHOLE 2097152.0f  // 2^21, as in genotypes.cu
#define CHUNK 8192  // the people whose terms are added together, as there
#define LEAST 1e-12  // a precision that tells nothing beside any prior's, and whose products with one single precision still holds
#define LAWS 4  // what is summed of an effect's law given all others
#define SUMS (LAWS + NUMBERS)
#if SUMS > 32
#error "a lane has one sum"
#endif
#if NODES > WIDE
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

#define HIDDEN 5.9604645e-8f  // the share of a sum in single precision that rounding hides

// A number above 0 and at most 1.
__device__ __forceinline__ float unit_of(const unsigned word) { return (float)((word >> 8) + 1u) * 5.9604645e-8f; }

#if SIZES > 0
// What the people say of one of two linked records: its terms, how many units a standard error has, and what the others but these two have moved.
struct Told { float pull, bend, share, square, within, shift; };

__device__ __forceinline__ float lost_by(const Told& own, const float far) { return lost(far, own.bend, own.share, own.square); }

// The log likelihood of their two effects, in standard errors, but for what is the same at all: the mean of the two orders.
__device__ __forceinline__ float together(const Told& one, const Told& other, const float link, const float effect, const float other_effect)
{
    const float far = effect * one.within, other_far = other_effect * other.within;
    const float beside = one.shift + link * one.within * other_effect, other_beside = other.shift + link * other.within * effect;
    const float first = lost_by(one, one.shift + far) + lost_by(other, other_beside + other_far) - lost_by(other, other_beside);
    const float second = lost_by(other, other.shift + other_far) + lost_by(one, beside + far) - lost_by(one, beside);
    return far * one.pull + other_far * other.pull - 0.5f * (first + second);
}

// The log density of a record's law at an effect of ``far`` units under a narrow node, or under all wide ones together, but for (2 pi)^-1/2. None of these: -inf.
__device__ float log_law(const float far, const int node, const float ratio, const float* const lattice, const float* const own_density, const float* const own_acts, const float chance)
{
    #if ACTING
    #define WEIGHT(which) (own_density[which] * (own_acts[which] > 0.0f ? chance : 1.0f - chance))
    #else
    #define WEIGHT(which) own_density[which]
    #endif
    const float square = far * far;
    if (node != WIDE) {
        const float variance = ratio * lattice[node];
        return logf(WEIGHT(node)) - 0.5f * (logf(variance) + square / variance);
    }
    float widest = NARROW, total = 0.0f;
    for (int which = 0; which < NODES; ++which)
        if (WEIGHT(which) > 0.0f) widest = fmaxf(widest, ratio * lattice[which]);
    for (int which = 0; which < NODES; ++which) {
        const float variance = ratio * lattice[which];
        if (variance > NARROW) total += WEIGHT(which) * rsqrtf(variance) * expf(-0.5f * square * (1.0f / variance - 1.0f / widest));
    }
    return logf(total) - 0.5f * square / widest;
}
#endif

extern "C" __global__ void draw(
    const double* __restrict__ products, const short* const* __restrict__ tables, const int* __restrict__ starts, const int* __restrict__ members,
    const float* __restrict__ squares, const float* __restrict__ log_scale, const int* __restrict__ classes, const float* __restrict__ density,
    const float* __restrict__ node_exp, const double* __restrict__ noise, const double* __restrict__ sizes, const int* __restrict__ owner, const int* __restrict__ names,
    const float* __restrict__ acting, const float* __restrict__ acts, const float* __restrict__ rates, const float* __restrict__ stretches,
    const float* __restrict__ terms, const float* __restrict__ far, const float* __restrict__ masses, const int* __restrict__ law_of, const int own_records,
    const unsigned* const* __restrict__ links, const float* __restrict__ effect, double* __restrict__ steps, float* const laws,
    const int group, const int columns, const int traits, const int class_count, const int before, const int passes, const int* __restrict__ turns, const unsigned long long seed)
{
    __shared__ float t[WIDTH], m[WIDTH], roots[WIDTH], odds[WIDTH];
    // One a thread, for the next 256 places or proposals: with less shared memory a block, more blocks run at once.
    __shared__ float chance[256], given[256];  // a draw's uniform number and its normal one; then a trade's uniform number and the pair's correlation
    __shared__ int pairs[256];
    __shared__ unsigned char nodes[WIDTH];
    #if ACTING
    __shared__ float chances[WIDTH];
    #endif
    #if SIZES > 0
    __shared__ float told[8][256];  // the terms of the next 256 places' records, or of the two of each trade
    #endif
    __shared__ float step_of, other_step_of;
    __shared__ int traded;
    const int column = blockIdx.x, trait = owner[column], thread = threadIdx.x, warp = thread / 32, lane = thread % 32, turn = turns[column];
    const int start = starts[blockIdx.y], count = starts[blockIdx.y + 1] - start;
    const long long first_of_column = (long long)column * group + start;
    const int* const own_members = members + start;
    if (turn < 0) {  // the chain stays as it is: ``take`` finds no step
        for (int record = thread; record < count; record += 256) {
            steps[first_of_column + record] = (double)effect[(long long)own_members[record] * columns + column];
            for (int law = 0; law < SUMS; ++law) laws[((long long)law * columns + column) * group + start + record] = 0.0f;
        }
        return;
    }
    const short* const __restrict__ own_correlation = tables[trait] + (long long)blockIdx.y * WIDTH * WIDTH;
    const unsigned* const __restrict__ own_links = links[trait] + (long long)blockIdx.y * WIDTH * (WIDTH / 32);
    const float *const lattice = node_exp + (long long)trait * NODES, *const densities = density + (long long)trait * class_count * NODES;

    const bool sums_up = warp == 0 && lane < SUMS;  // each of these lanes one sum, which it fetches a place ahead
    float* const own_laws = laws + ((long long)lane * columns + column) * group + start;

    #if ACTING
    const float* const own_acts = acts + (long long)trait * NODES;
    #else
    const float* const own_acts = 0;
    #endif
    #if SIZES > 0
    const float* const own_masses = masses + (((long long)law_of[column] * own_records + start - starts[0]) * SIZES + lane) * (1 + NUMBERS);
    float points[LANE_SIZES];
    #pragma unroll
    for (int own = 0; own < LANE_SIZES; ++own) points[own] = far[(long long)trait * SIZES + own * 32 + lane];
    #endif
    #if NUMBERS > 0
    float rate[NUMBERS][LANE_NODES], stretch[NUMBERS][LANE_NODES];  // the lane's nodes', held from here on
    #pragma unroll
    for (int number = 0; number < NUMBERS; ++number)
        #pragma unroll
        for (int own = 0; own < LANE_NODES; ++own) {
            const int node = own * 32 + lane;
            const long long at = ((long long)trait * NUMBERS + number) * NODES + node;
            rate[number][own] = node < NODES ? rates[at] : 0.0f;
            stretch[number][own] = node < NODES ? stretches[at] : 0.0f;
        }
    #endif
    for (int record = thread; record < WIDTH; record += 256) {
        float now = 0.0f, held = 0.0f, own_root = 0.0f, ratio = 0.0f;
        if (record < count) {
            const long long number = own_members[record], at = number * traits + trait;
            const double precision = fmax((double)squares[at] / noise[column], LEAST), root = sqrt(precision);
            if (squares[at] > 0.0f) now = (float)(products[first_of_column + record] / (noise[column] * root));
            held = (float)(effect[number * columns + column] * root);
            own_root = (float)root;
            #if SIZES > 0
            ratio = (float)(exp((double)log_scale[at] + sizes[column]) * precision / terms[4 * at + 3]);  // to the bit as yes_no.cu has it: both must call the same nodes narrow
            #else
            ratio = (float)(exp((double)log_scale[at] + sizes[column]) * precision);
            #endif
            #if ACTING
            chances[record] = acting[at];
            #endif
        }
        t[record] = now;
        m[record] = held;
        roots[record] = own_root;
        odds[record] = ratio;
    }
    for (int pass = 0; pass < before + passes; ++pass) {
        float coming[OWN];  // the next place's row, on its way from the card's memory while this place steps
        #pragma unroll
        for (int own = 0; own < OWN; ++own) coming[own] = (float)own_correlation[own * 256 + thread];
        float coming_law = sums_up && pass > before ? own_laws[0] : 0.0f;
        #if SIZES > 0
        float coming_mass[LANE_SIZES][1 + NUMBERS];
        #pragma unroll
        for (int own = 0; own < LANE_SIZES; ++own)
            #pragma unroll
            for (int which = 0; which <= NUMBERS; ++which) coming_mass[own][which] = warp == 0 ? own_masses[own * 32 * (1 + NUMBERS) + which] : 0.0f;
        #endif
        for (int place = 0; place < count; ++place) {
            if (place % 256 == 0) {
                if (place + thread < count) {
                    unsigned words[4] = {(unsigned)own_members[place + thread], (unsigned)(turn + pass), (unsigned)names[2 * column], (unsigned)names[2 * column + 1]};
                    random_words(words, (unsigned)seed, (unsigned)(seed >> 32));
                    chance[thread] = unit_of(words[0]);
                    given[thread] = sqrtf(-2.0f * logf(unit_of(words[1]))) * cospif(2.0f * unit_of(words[2]));
                    #if SIZES > 0
                    const float* const own_terms = terms + 4 * ((long long)own_members[place + thread] * traits + trait);
                    #pragma unroll
                    for (int which = 0; which < 4; ++which) told[which][thread] = own_terms[which];
                    #endif
                }
                __syncthreads();
            }
            float row[OWN];
            const long long next = min(place + 1, count - 1);
            #pragma unroll
            for (int own = 0; own < OWN; ++own) {
                row[own] = coming[own];
                coming[own] = (float)own_correlation[next * WIDTH + own * 256 + thread];
            }
            const float law = coming_law;
            if (sums_up && pass > before) coming_law = own_laws[next];
            if (warp == 0) {
                const float ratio = odds[place], held = m[place], z = t[place] + held;
                const float* const own_density = densities + (long long)classes[own_members[place]] * NODES;
                float share[LANE_NODES], left[LANE_NODES], root[LANE_NODES], upto[ENTRIES], whole = 0.0f, one = 0.0f, two = 0.0f;
                // The largest exponent of a node that has a weight, for one without could take all others below what a float holds.
                #if SIZES > 0
                const float pull = told[0][place % 256], bend = told[1][place % 256], lean = told[2][place % 256], square = told[3][place % 256];
                const float within = rsqrtf(square), shift = pull / square - z * within;
                float mass[LANE_SIZES][1 + NUMBERS], heights[2 * LANE_SIZES], first = 0.0f, second = 0.0f, bent, peak = -INFINITY;
                #pragma unroll
                for (int own = 0; own < LANE_SIZES; ++own)
                    #pragma unroll
                    for (int which = 0; which <= NUMBERS; ++which) {
                        mass[own][which] = coming_mass[own][which];
                        coming_mass[own][which] = own_masses[(next * SIZES + own * 32) * (1 + NUMBERS) + which];
                    }
                const float steep = pull - leaning(shift, bend, lean, square, &bent), a = steep * steep, level = lost(shift, bend, lean, square);
                #pragma unroll
                for (int own = 0; own < LANE_SIZES; ++own)
                    #pragma unroll
                    for (int side = 0; side < 2; ++side) {
                        const float at = side ? -points[own] : points[own];
                        // 0 is its own negative and counts once.
                        const float height = side && own * 32 + lane == 0 ? -INFINITY : mass[own][0] + at * pull - (lost(at + shift, bend, lean, square) - level);
                        heights[2 * own + side] = height;
                        peak = fmaxf(peak, height);
                    }
                #else
                const float steep = z, a = z * z, bent = 1.0f;
                float peak = 0.0f;
                #endif
                #pragma unroll
                for (int own = 0; own < LANE_NODES; ++own) {
                    const int node = own * 32 + lane;
                    share[own] = left[own] = root[own] = 0.0f;
                    if (node < NODES) {
                        const float by = ratio * lattice[node], loss = rsqrtf(1.0f + by * bent);
                        left[own] = loss * loss;
                        share[own] = by * left[own];
                        root[own] = own_density[node] * loss;
                        #if ACTING
                        root[own] *= own_acts[node] > 0.0f ? chances[place] : 1.0f - chances[place];
                        #endif
                        #if SIZES > 0
                        if (by > NARROW) root[own] = 0.0f;  // it is in the points
                        #endif
                        if (root[own] > 0.0f) peak = fmaxf(peak, 0.5f * a * share[own]);
                    }
                }
                #pragma unroll
                for (int apart = 16; apart > 0; apart /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, apart));
                #if NUMBERS > 0
                float slope[NUMBERS] = {0.0f};
                #endif
                #pragma unroll
                for (int own = 0; own < LANE_NODES; ++own) {
                    const float weight = root[own] > 0.0f ? root[own] * expf(0.5f * a * share[own] - peak) : 0.0f;
                    whole += weight;
                    one += weight * share[own];
                    two += weight * share[own] * share[own];
                    upto[own] = whole;
                    #if NUMBERS > 0
                    #pragma unroll
                    for (int number = 0; number < NUMBERS; ++number)
                        slope[number] += weight * (rate[number][own] + 0.5f * stretch[number][own] * share[own] * (left[own] * a - bent));
                    #endif
                }
                #if SIZES > 0
                #pragma unroll
                for (int entry = 0; entry < 2 * LANE_SIZES; ++entry) {
                    const float weight = expf(heights[entry] - peak), at = entry % 2 ? -points[entry / 2] : points[entry / 2];
                    whole += weight;
                    first += weight * at;
                    second += weight * at * at;
                    upto[LANE_NODES + entry] = whole;
                    #if NUMBERS > 0
                    #pragma unroll
                    for (int number = 0; number < NUMBERS; ++number) slope[number] += weight * mass[entry / 2][1 + number];
                    #endif
                }
                #pragma unroll
                for (int apart = 16; apart > 0; apart /= 2) {
                    first += __shfl_xor_sync(0xFFFFFFFFu, first, apart);
                    second += __shfl_xor_sync(0xFFFFFFFFu, second, apart);
                }
                #endif
                // Lane after lane, each with its nodes in order: the running sum, in which the drawn node is the first to reach its chance. Each lane's is rounded in an order of its own, so one without a weight can
                // seem to reach further than the one before. A lane or a node whose weight rounding hides has none and is never drawn: it can be behind the law's own nodes, or the outermost point. The last of
                // the others takes what is left over.
                float reached = whole;
                #pragma unroll
                for (int apart = 1; apart < 32; apart *= 2) {
                    const float lower = __shfl_up_sync(0xFFFFFFFFu, reached, apart);
                    if (lane >= apart) reached += lower;
                }
                #pragma unroll
                for (int apart = 16; apart > 0; apart /= 2) {
                    one += __shfl_xor_sync(0xFFFFFFFFu, one, apart);
                    two += __shfl_xor_sync(0xFFFFFFFFu, two, apart);
                }
                const float all = __shfl_sync(0xFFFFFFFFu, reached, 31), target = chance[place % 256] * all, below = reached - whole;
                const unsigned weighed = __ballot_sync(0xFFFFFFFFu, whole > all * HIDDEN), there = weighed & __ballot_sync(0xFFFFFFFFu, reached >= target);
                const int chosen = there ? __ffs(there) - 1 : weighed ? 31 - __clz(weighed) : 0;
                __syncwarp();  // every lane has read what one of them now writes
                if (lane == chosen) {
                    int pick = -1;
                    #pragma unroll
                    for (int own = ENTRIES - 1; own >= 0; --own)
                        if (upto[own] - (own ? upto[own - 1] : 0.0f) > whole * HIDDEN && (pick < 0 || below + upto[own] >= target)) pick = own;
                    pick = max(pick, 0);
                    #if SIZES > 0
                    const int entry = pick - LANE_NODES;
                    const float drawn = (entry < 0 ? steep * share[pick] + sqrtf(share[pick]) * given[place % 256] : entry % 2 ? -points[entry / 2] : points[entry / 2]) / within;
                    nodes[place] = entry < 0 ? (unsigned char)(pick * 32 + lane) : WIDE;
                    #else
                    const float drawn = z * share[pick] + sqrtf(share[pick]) * given[place % 256];
                    nodes[place] = (unsigned char)(pick * 32 + lane);
                    #endif
                    m[place] = drawn;
                    step_of = drawn - held;
                }
                const float part = one / all, own_root = roots[place];
                #if SIZES > 0
                const float per_effect = own_root * within, middle = steep * part + first / all, mean = middle / per_effect;
                const float variance = (part + (a * two + second) / all - middle * middle) / (per_effect * per_effect);
                #else
                const float mean = z * part / own_root, variance = (part + a * (two / all - part * part)) / (own_root * own_root);
                #endif
                float found = lane == 0 ? mean : lane == 1 ? mean * mean : lane == 2 ? variance : z * own_root;
                #if NUMBERS > 0
                #pragma unroll
                for (int number = 0; number < NUMBERS; ++number) {
                    #pragma unroll
                    for (int apart = 16; apart > 0; apart /= 2) slope[number] += __shfl_xor_sync(0xFFFFFFFFu, slope[number], apart);
                    if (lane == LAWS + number) found = slope[number] / all;
                }
                #endif
                if (sums_up && pass >= before) own_laws[place] = law + found;
            }
            __syncthreads();
            const float step = step_of * UNIT;
            #pragma unroll
            for (int own = 0; own < OWN; ++own) t[own * 256 + thread] -= row[own] * step;
            __syncthreads();
        }
        for (int first = 0; first < count; first += 256) {
            pairs[thread] = -1;
            if (first + thread < count) {  // the highest bit tells these random numbers from the draws'
                unsigned words[4] = {(unsigned)own_members[first + thread] | 0x80000000u, (unsigned)(turn + pass), (unsigned)names[2 * column], (unsigned)names[2 * column + 1]};
                random_words(words, (unsigned)seed, (unsigned)(seed >> 32));
                const int one = (int)__umulhi(words[0], (unsigned)count);
                const unsigned* const linked = own_links + one * (WIDTH / 32);
                int among = 0;
                for (int word = 0; word < WIDTH / 32; ++word) among += __popc(linked[word]);
                if (among > 0) {
                    int left = (int)__umulhi(words[1], (unsigned)among), at = 0;  // so many partners come before the one that is proposed
                    for (int here = __popc(linked[0]); left >= here; here = __popc(linked[++at])) left -= here;
                    unsigned bits = linked[at];
                    for (; left > 0; --left) bits &= bits - 1u;
                    const int other = at * 32 + __ffs(bits) - 1;
                    pairs[thread] = one << 16 | other;
                    chance[thread] = unit_of(words[2]);
                    given[thread] = (float)own_correlation[(long long)one * WIDTH + other] * UNIT;
                    #if SIZES > 0
                    #pragma unroll
                    for (int which = 0; which < 8; ++which) told[which][thread] = terms[4 * ((long long)own_members[which < 4 ? one : other] * traits + trait) + which % 4];
                    #endif
                }
            }
            __syncthreads();
            for (int proposal = 0;;) {
                if (warp == 0) {
                    int taker = -1;
                    for (; taker < 0 && proposal < 256; proposal += taker < 0 ? 32 : taker + 1) {
                        const int own = proposal + lane, pair = own < 256 ? pairs[own] : -1, one = pair >> 16, other = pair & 0xFFFF;
                        float step = 0.0f, other_step = 0.0f;
                        bool taken = false;
                        if (pair >= 0) {
                            const float sign = given[own] > 0.0f ? 1.0f : -1.0f, held = m[one], other_held = m[other];
                            const float to = sign * other_held * (roots[one] / roots[other]), other_to = sign * held * (roots[other] / roots[one]);
                            const int node = nodes[one], other_node = nodes[other];
                            const float *const of_one = densities + (long long)classes[own_members[one]] * NODES, *const of_other = densities + (long long)classes[own_members[other]] * NODES;
                            step = to - held;
                            other_step = other_to - other_held;
                            #if SIZES > 0
                            const float link = given[own], within = rsqrtf(told[3][own]), other_within = rsqrtf(told[7][own]);
                            const Told by_one = {told[0][own], told[1][own], told[2][own], told[3][own], within, told[0][own] / told[3][own] - within * (t[one] + held + link * other_held)};
                            const Told by_other = {
                                told[4][own], told[5][own], told[6][own], told[7][own], other_within, told[4][own] / told[7][own] - other_within * (t[other] + other_held + link * held)};
                            #if ACTING
                            const float of_one_acts = chances[one], of_other_acts = chances[other];
                            #else
                            const float of_one_acts = 1.0f, of_other_acts = 1.0f;
                            #endif
                            const bool stays = (node != WIDE && odds[other] * lattice[node] > NARROW) || (other_node != WIDE && odds[one] * lattice[other_node] > NARROW);
                            float change = -INFINITY;
                            if (!stays) {
                                change = together(by_one, by_other, link, to, other_to) - together(by_one, by_other, link, held, other_held);
                                change += log_law(to * within, other_node, odds[one], lattice, of_one, own_acts, of_one_acts);
                                change += log_law(other_to * other_within, node, odds[other], lattice, of_other, own_acts, of_other_acts);
                                change -= log_law(held * within, node, odds[one], lattice, of_one, own_acts, of_one_acts);
                                change -= log_law(other_held * other_within, other_node, odds[other], lattice, of_other, own_acts, of_other_acts);
                            }
                            #else
                            float change = step * t[one] + other_step * t[other] - 0.5f * (step * step + other_step * other_step) - step * other_step * given[own];
                            change -= 0.5f * (to * to / (odds[one] * lattice[other_node]) - other_held * other_held / (odds[other] * lattice[other_node]));
                            change -= 0.5f * (other_to * other_to / (odds[other] * lattice[node]) - held * held / (odds[one] * lattice[node]));
                            change += logf(of_one[other_node] / of_other[other_node]) + logf(of_other[node] / of_one[node]);
                            #if ACTING
                            if ((own_acts[node] > 0.0f) != (own_acts[other_node] > 0.0f)) {  // else the chances leave the ratio
                                const int active = own_acts[node] > 0.0f ? one : other, still = own_acts[node] > 0.0f ? other : one;
                                change += logf(chances[still] / chances[active]) + logf((1.0f - chances[active]) / (1.0f - chances[still]));
                            }
                            #endif
                            #endif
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
    }
    for (int record = thread; record < count; record += 256) {
        steps[first_of_column + record] = (double)m[record] / (double)roots[record];
    }
}

// Every set's sums with the laws of its columns, one column after the other: so the sums have the same bits every time. ``seats`` are the records' places among
// the ``records`` that have sums here, -1 for none. One block of 256 threads for so many records and one of the SUMS.
extern "C" __global__ void add_up(
    const float* const laws, const int* const seats, const int* const sets, float* const sums, const long long records, const int group, const int columns,
    const int set_count)
{
    const int record = blockIdx.x * 256 + threadIdx.x, which = blockIdx.y;
    if (record >= group || seats[record] < 0) return;
    float* const own = sums + (which * records + seats[record]) * set_count;
    float sum = 0.0f;
    int set = sets[0];
    for (int column = 0; column < columns; ++column) {
        if (sets[column] != set) {
            own[set] += sum;
            sum = 0.0f;
            set = sets[column];
        }
        sum += laws[((long long)which * columns + column) * group + record];
    }
    own[set] += sum;
}

// The drawn effects in ``steps`` as steps from the old ones, rounded to whole numbers of 2^-21 of the group's largest per code, by which r moves exactly.
// The effects move by the same, up to single precision. One block of 256 threads a column.
extern "C" __global__ void take(
    const int* const members, const float* const scales, float* const effect, double* const steps, const int group, const int columns)
{
    __shared__ float peak_of[8];
    const int column = blockIdx.x, thread = threadIdx.x;
    double* const own = steps + (long long)column * group;
    float peak = 0.0f;
    for (int record = thread; record < group; record += 256) {
        own[record] -= (double)effect[(long long)members[record] * columns + column];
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
        float* const held = effect + (long long)members[record] * columns + column;
        *held = (float)((double)*held + own[record]);
    }
}

// All effects of a column times its factor c, seen from the people: r = c r + (1 - c) target, where the target [trait][person] is what r is without any effect.
// One block of 256 threads a column.
extern "C" __global__ void resize(
    float* const residuals, const float* const targets, const double* const factors, const int* const owner, const int people)
{
    const int column = blockIdx.x;
    const double factor = factors[column];
    float* const own = residuals + (long long)column * people;
    const float* const target = targets + (long long)owner[column] * people;
    for (int person = threadIdx.x; person < people; person += 256) own[person] = (float)(factor * (double)own[person] + (1.0 - factor) * (double)target[person]);
}

// r'W^-1 r, e'W^-1 e and e'W^-1 target of every column, where e = target - r is what its effects explain, as r and the target hold a factor W each, by the CHUNK of people:
// found [chunk][3][column]. From them come the chain's noise and its size. e'W^-1 e is added up by itself: as a difference of the others it would be their rounding where the
// effects are next to nothing, and could lie below 0. One block of 256 threads a column and chunk.
extern "C" __global__ void measure(
    const float* const residuals, const float* const targets, const float* const weights, const int* const owner, const int people, const int columns,
    double* const found)
{
    __shared__ double of_warp[3][8];
    const int column = blockIdx.x, chunk = blockIdx.y, thread = threadIdx.x, last = min((chunk + 1) * CHUNK, people);
    const float *const own = residuals + (long long)column * people, *const target = targets + (long long)owner[column] * people;
    const float* const weight = weights + (long long)owner[column] * people;
    double sums[3] = {0.0, 0.0, 0.0};
    for (int person = chunk * CHUNK + thread; person < last; person += 256) {
        if (!(weight[person] > 0.0f)) continue;
        const double left = (double)own[person], whole = (double)target[person], explained = whole - left, per_weight = explained / (double)weight[person];
        sums[0] += left / (double)weight[person] * left;
        sums[1] += per_weight * explained;
        sums[2] += per_weight * whole;
    }
    #pragma unroll
    for (int which = 0; which < 3; ++which) {
        #pragma unroll
        for (int apart = 16; apart > 0; apart /= 2) sums[which] += __shfl_xor_sync(0xFFFFFFFFu, sums[which], apart);
        if (thread % 32 == 0) of_warp[which][thread / 32] = sums[which];
    }
    __syncthreads();
    if (thread >= 3) return;
    double sum = 0.0;
    #pragma unroll
    for (int warp = 0; warp < 8; ++warp) sum += of_warp[thread][warp];
    found[((long long)chunk * 3 + thread) * columns + column] = sum;
}
