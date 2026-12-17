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
// So a node is drawn, then m. A record of which a trait's people show nothing, x'Wx = 0, is drawn from its law alone: P is LEAST there, and t is 0. All effects of a chain have a size of their own, a number that is added to the log variance of every node. Where records have a chance to act, a node's
// weight is times that chance if the node acts, and times 1 less it if not. The sums are not of the draws but of each law's mean and variance given the others, and of z, whose averages vary less.
//
// The law may be made of NUMBERS numbers, which change a node's log weight by its rate and its log variance by its stretch. The slope of the log evidence in one of them
// has a part from every record: the mean over its nodes of rate + stretch s ((1 - s) z^2 - 1) / 2.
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
// Constants from the caller: WIDTH (a multiple of 256: the most records of a piece), NODES, ACTING (1 where records have a chance to act, else 0), NUMBERS.
// Shapes: products, steps [column][record of the group]; correlation [piece of the group][WIDTH][WIDTH], in UNIT; starts [piece of the group + 1]: their first records;
// members [record of the group]: its number among all; squares, log_scale [number][trait]; classes [number]; density [trait][class][NODES];
// node_exp [trait][NODES]; acting [number][trait]; acts [trait][NODES]: 1 or 0; rates, stretches [trait][NUMBERS][NODES]; noise, sizes, owner [column]; names [column][2]: its trait and its chain, for the random numbers alone; sets [column]: the sums it adds to;
// bounds [record of the group + 1]: where its partners for a trade begin in partners, as places in its piece; effect [number][column];
// laws [SUMS][column][record of the group]: of the means, their squares, the variances, x'r / noise + P effect and the slopes, a chain's sums over the passes that
// count, those after the first ``before``; sums [SUMS][number][set];
// scales [record of the group]: a code's per unit of the record.

#include "nodes.h"

#define OWN (WIDTH / 256)
#define LANE_NODES ((NODES + 31) / 32)
#define UNIT (1.0f / 32767.0f)  // of the correlations, as in piece_sweeps.py
#define WHOLE 2097152.0f  // 2^21, as in genotypes.cu
#define CHUNK 8192  // the people whose terms are added together, as there
#define LEAST 1e-12  // a precision that tells nothing beside any prior's, and whose products with one single precision still holds
#define LAWS 4  // what is summed of an effect's law given all others
#define SUMS (LAWS + NUMBERS)
#if SUMS > 32
#error "a lane has one sum"
#endif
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
    const float* __restrict__ squares, const float* __restrict__ log_scale, const int* __restrict__ classes, const float* __restrict__ density,
    const float* __restrict__ node_exp, const double* __restrict__ noise, const double* __restrict__ sizes, const int* __restrict__ owner, const int* __restrict__ names,
    const float* __restrict__ acting, const float* __restrict__ acts, const float* __restrict__ rates, const float* __restrict__ stretches,
    const int* __restrict__ bounds, const short* __restrict__ partners, const float* __restrict__ effect, double* __restrict__ steps, float* const laws,
    const int group, const int columns, const int traits, const int class_count, const int before, const int passes, const int turn, const unsigned long long seed)
{
    __shared__ float t[WIDTH], m[WIDTH], roots[WIDTH], odds[WIDTH];
    // One a thread, for the next 256 places or proposals: with less shared memory a block, more blocks run at once.
    __shared__ float chance[256], given[256];  // a draw's uniform number and its normal one; then a trade's uniform number and the pair's correlation
    __shared__ int pairs[256];
    __shared__ unsigned char nodes[WIDTH];
    #if ACTING
    __shared__ float chances[WIDTH];
    #endif
    __shared__ float step_of, other_step_of;
    __shared__ int traded;
    const int column = blockIdx.x, trait = owner[column], thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
    const int start = starts[blockIdx.y], count = starts[blockIdx.y + 1] - start;
    const long long first_of_column = (long long)column * group + start;
    const int* const own_members = members + start;
    const short* const own_correlation = correlation + (long long)blockIdx.y * WIDTH * WIDTH;
    const float *const lattice = node_exp + (long long)trait * NODES, *const densities = density + (long long)trait * class_count * NODES;

    const bool sums_up = warp == 0 && lane < SUMS;  // each of these lanes one sum, which it fetches a place ahead
    float* const own_laws = laws + ((long long)lane * columns + column) * group + start;

    #if ACTING
    const float* const own_acts = acts + (long long)trait * NODES;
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
            ratio = (float)(exp((double)log_scale[at] + sizes[column]) * precision);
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
        for (int place = 0; place < count; ++place) {
            if (place % 256 == 0) {
                if (place + thread < count) {
                    unsigned words[4] = {(unsigned)own_members[place + thread], (unsigned)(turn + pass), (unsigned)names[2 * column], (unsigned)names[2 * column + 1]};
                    random_words(words, (unsigned)seed, (unsigned)(seed >> 32));
                    chance[thread] = unit_of(words[0]);
                    given[thread] = sqrtf(-2.0f * logf(unit_of(words[1]))) * cospif(2.0f * unit_of(words[2]));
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
                const float ratio = odds[place], held = m[place], z = t[place] + held, a = z * z;
                const float* const own_density = densities + (long long)classes[own_members[place]] * NODES;
                float share[LANE_NODES], left[LANE_NODES], root[LANE_NODES], upto[LANE_NODES], whole = 0.0f, one = 0.0f, two = 0.0f;
                float peak = 0.0f;  // the largest exponent of a node that has a weight, for one without could take all others below what a float holds
                #pragma unroll
                for (int own = 0; own < LANE_NODES; ++own) {
                    const int node = own * 32 + lane;
                    share[own] = left[own] = root[own] = 0.0f;
                    if (node < NODES) {
                        const float by = ratio * lattice[node], loss = rsqrtf(1.0f + by);
                        left[own] = loss * loss;
                        share[own] = by * left[own];
                        root[own] = own_density[node] * loss;
                        #if ACTING
                        root[own] *= own_acts[node] > 0.0f ? chances[place] : 1.0f - chances[place];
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
                        slope[number] += weight * (rate[number][own] + 0.5f * stretch[number][own] * share[own] * (left[own] * a - 1.0f));
                    #endif
                }
                // Lane after lane, each with its nodes in order: the running sum, in which the drawn node is the first to reach its chance.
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
                const int chosen = __ffs(__ballot_sync(0xFFFFFFFFu, reached >= target)) - 1;
                __syncwarp();  // every lane has read what one of them now writes
                if (lane == chosen) {
                    int pick = (NODES - 1 - lane) / 32;  // the lane's last
                    #pragma unroll
                    for (int own = LANE_NODES - 1; own >= 0; --own)
                        if (below + upto[own] >= target) pick = own;
                    const float drawn = z * share[pick] + sqrtf(share[pick]) * given[place % 256];
                    m[place] = drawn;
                    nodes[place] = (unsigned char)(pick * 32 + lane);
                    step_of = drawn - held;
                }
                const float part = one / all, own_root = roots[place], mean = z * part / own_root;
                float found = lane == 0 ? mean : lane == 1 ? mean * mean : lane == 2 ? (part + a * (two / all - part * part)) / (own_root * own_root) : z * own_root;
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
                const int one = (int)__umulhi(words[0], (unsigned)count), from = bounds[start + one], among = bounds[start + one + 1] - from;
                if (among > 0) {
                    const int other = partners[from + (int)__umulhi(words[1], (unsigned)among)];
                    pairs[thread] = one << 16 | other;
                    chance[thread] = unit_of(words[2]);
                    given[thread] = (float)own_correlation[(long long)one * WIDTH + other] * UNIT;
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

// r'W^-1 r and r'W^-1 target of every column, as r and the target hold a factor W each, by the CHUNK of people: found [chunk][2][column]. From them come the chain's
// noise and its size. One block of 256 threads a column and chunk.
extern "C" __global__ void measure(
    const float* const residuals, const float* const targets, const float* const weights, const int* const owner, const int people, const int columns,
    double* const found)
{
    __shared__ double of_warp[2][8];
    const int column = blockIdx.x, chunk = blockIdx.y, thread = threadIdx.x, last = min((chunk + 1) * CHUNK, people);
    const float *const own = residuals + (long long)column * people, *const target = targets + (long long)owner[column] * people;
    const float* const weight = weights + (long long)owner[column] * people;
    double sums[2] = {0.0, 0.0};
    for (int person = chunk * CHUNK + thread; person < last; person += 256) {
        if (!(weight[person] > 0.0f)) continue;
        const double per_weight = (double)own[person] / (double)weight[person];
        sums[0] += per_weight * (double)own[person];
        sums[1] += per_weight * (double)target[person];
    }
    #pragma unroll
    for (int which = 0; which < 2; ++which) {
        #pragma unroll
        for (int apart = 16; apart > 0; apart /= 2) sums[which] += __shfl_xor_sync(0xFFFFFFFFu, sums[which], apart);
        if (thread % 32 == 0) of_warp[which][thread / 32] = sums[which];
    }
    __syncthreads();
    if (thread >= 2) return;
    double sum = 0.0;
    #pragma unroll
    for (int warp = 0; warp < 8; ++warp) sum += of_warp[thread][warp];
    found[((long long)chunk * 2 + thread) * columns + column] = sum;
}
