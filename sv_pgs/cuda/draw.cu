// Gibbs sampling of all effects, for many traits and several chains of each at once: every record's effect is drawn given all others. It is the sampler of
// visits.py on a card.
//
// A column is a chain of the trait that ``owner`` names. ``draw`` walks through a piece's records in order, one at a time: the products x'r are exact when it
// begins, and each step is passed on to the others by the records' correlation without what the covariates explain, times the trait's exact x'Wx. The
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
// RUN pairs are proposed at once, the same in all chains of a block, so that their rows are read once for all of them; each chain takes or refuses them by random numbers of its own. A warp
// weighs them from the same state and takes the first that is accepted: those before it are refused as they would be one by one, those after it are weighed again. The block then passes what
// was traded on to the piece.
//
// One block of 256 threads a piece and eight columns that go by the same table, a warp each. The records step in runs of 32, one to a lane: a warp walks along its column's run and passes
// each step on inside it, and then the block passes the run's steps on to all other records, so that a row of the table is read once for eight columns. Every t has the steps taken off
// one after the other, in the records' order. A record takes a walk of 25 NODES operations (step.h) and WIDTH multiply-adds a column, and a proposal twice as many. Bytes a pass: 2 WIDTH^2
// read for eight columns while they are drawn and 4 WIDTH^2 while they trade, and WIDTH^2 / 2 read and as many written for each, from the card's cache.
//
// Constants from the caller: WIDTH (a multiple of 256: the most records of a piece), NODES, ACTING (1 where records have a chance to act, else 0), NUMBERS, SIZES (0 for measured
// traits; for yes/no ones the points from 0 on, a multiple of 32).
// Shapes: seats [block][8]: its columns, -1 for none, which go by the same table and are at the same turn; products, steps [column][record of the group], in which t and m, and a record's root and ratio, are held until the end; drawn_nodes [column][record of the group]; tables [trait]: where its correlations are, [piece of the group][WIDTH][WIDTH], in UNIT; starts [piece of the group + 1]: their first records;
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
#include "step.h"

#define RUN 32  // the records that a warp takes at once, one a lane
#define SEATS 8  // the columns of a block, one a warp
#define UNIT (1.0f / 32767.0f)  // of the correlations, as in piece_sweeps.py
#define WHOLE 2097152.0f  // 2^21, as in genotypes.cu
#define CHUNK 8192  // the people whose terms are added together, as there
#define LEAST 1e-12  // a precision that tells nothing beside any prior's, and whose products with one single precision still holds

extern "C" __global__ void draw(
    const int* __restrict__ seats, double* __restrict__ products, unsigned char* __restrict__ drawn_nodes, const short* const* __restrict__ tables, const int* __restrict__ starts,
    const int* __restrict__ members, const float* __restrict__ squares, const float* __restrict__ log_scale, const int* __restrict__ classes, const float* __restrict__ density,
    const float* __restrict__ node_exp, const double* __restrict__ noise, const double* __restrict__ sizes, const int* __restrict__ owner, const int* __restrict__ names,
    const float* __restrict__ acting, const float* __restrict__ acts, const float* __restrict__ rates, const float* __restrict__ stretches,
    const float* __restrict__ terms, const float* __restrict__ far, const float* __restrict__ masses, const int* __restrict__ law_of, const int own_records,
    const unsigned* const* __restrict__ links, const float* __restrict__ effect, double* __restrict__ steps, float* const __restrict__ laws,
    const int group, const int columns, const int traits, const int class_count, const int before, const int passes, const int* __restrict__ turns, const unsigned long long seed)
{
    __shared__ short among[RUN][RUN];  // the run's own correlations
    __shared__ float4 moved[SEATS][RUN / 4];  // what each of the run's records moves the others by, for a correlation of one unit
    __shared__ int pairs[2 * RUN];  // the first record of each pair that may trade, and then the second; the same one twice where there is none
    __shared__ short between[2 * RUN][2 * RUN];  // the correlations among these
    __shared__ float traded[SEATS][2 * RUN];  // what each of them moves the others by
    __shared__ float left_over[SEATS][RUN][PADDED];  // the sums over each record's nodes
    const int thread = threadIdx.x, warp = thread / 32, lane = thread % 32, column = seats[blockIdx.x * SEATS + warp], first_column = seats[blockIdx.x * SEATS];
    const int start = starts[blockIdx.y], count = starts[blockIdx.y + 1] - start, turn = turns[first_column], trait = owner[column < 0 ? first_column : column];
    const long long first_of_column = (long long)column * group + start;
    const int* const own_members = members + start;
    const short* const own_correlation = tables[trait] + (long long)blockIdx.y * WIDTH * WIDTH;
    const unsigned* const own_links = links[trait] + (long long)blockIdx.y * WIDTH * (WIDTH / 32);
    // While the block draws, a column's t and m stand where its products did, and its roots and ratios where its steps will.
    float2* const state = (float2*)products + first_of_column;
    float2* const scale = (float2*)steps + first_of_column;
    unsigned char* const nodes = drawn_nodes + first_of_column;
    const auto law_at = [&](const int law, const int record) -> float& { return laws[((long long)law * columns + column) * group + start + record]; };
    if (column >= 0)
        for (int record = lane; record < count; record += 32) {
            const long long number = own_members[record], at = number * traits + trait;
            const float held = effect[number * columns + column];
            if (turn < 0) {  // these chains stay as they are: ``take`` finds no step
                steps[first_of_column + record] = (double)held;
                for (int law = 0; law < SUMS; ++law) law_at(law, record) = 0.0f;
                continue;
            }
            const double precision = fmax((double)squares[at] / noise[column], LEAST), root = sqrt(precision);
            #if SIZES > 0
            const double unit = curve_at(terms, at).square;  // to the bit as yes_no.cu has it: both must call the same nodes narrow
            #else
            const double unit = 1.0;
            #endif
            state[record] = make_float2(squares[at] > 0.0f ? (float)(products[first_of_column + record] / (noise[column] * root)) : 0.0f, (float)(held * root));
            scale[record] = make_float2((float)root, (float)(exp((double)log_scale[at] + sizes[column]) * precision / unit));
        }
    if (turn < 0) return;
    const float *const lattice = node_exp + (long long)trait * NODES, *const densities = density + (long long)trait * class_count * NODES;
    const auto density_of = [&](const int record) { return densities + (long long)classes[own_members[min(record, count - 1)]] * NODES; };
    const auto chance_of = [&](const int record) {
        #if ACTING
        return acting[(long long)own_members[record] * traits + trait];
        #else
        return 1.0f;
        #endif
    };
    #if ACTING
    const float* const own_acts = acts + (long long)trait * NODES;
    #else
    const float* const own_acts = 0;
    #endif
    #if SIZES > 0
    const float* const own_masses = column < 0 ? 0 : masses + ((long long)law_of[column] * own_records + start - starts[0]) * SIZES * (1 + NUMBERS);
    const auto masses_of = [&](const int record) { return own_masses + (long long)min(record, count - 1) * SIZES * (1 + NUMBERS); };
    #else
    const auto masses_of = [&](const int) { return (const float*)0; };
    #endif
    const LaneLaw law = law_of_trait(node_exp, acts, rates, stretches, far, trait, lane);
    for (int pass = 0; pass < before + passes; ++pass) {
        const unsigned count_of = (unsigned)(turn + pass);
        for (int run = 0; run < count; run += RUN) {
            __syncthreads();  // the runs before have been passed on
            #pragma unroll
            for (int place = thread; place < RUN * RUN; place += 256) among[place / RUN][place % RUN] = own_correlation[(long long)(run + place / RUN) * WIDTH + run + place % RUN];
            __syncthreads();
            if (column >= 0) {
                const int own = run + lane, last = min(count - run, RUN);
                float t = 0.0f, held = 0.0f, root = 1.0f, ratio = 0.0f, chance = 0.0f, given = 0.0f, chance_to_act = 0.0f, z = 0.0f;
                Curve curve = {};
                Drawn drawn = {};
                if (lane < last) {
                    unsigned words[4] = {(unsigned)own_members[own], count_of, (unsigned)names[2 * column], (unsigned)names[2 * column + 1]};
                    random_words(words, (unsigned)seed, (unsigned)(seed >> 32));
                    chance = unit_of(words[0]);
                    given = sqrtf(-2.0f * logf(unit_of(words[1]))) * cospif(2.0f * unit_of(words[2]));
                    t = state[own].x;
                    held = state[own].y;
                    root = scale[own].x;
                    ratio = scale[own].y;
                    chance_to_act = chance_of(own);
                    #if SIZES > 0
                    curve = curve_at(terms, (long long)own_members[own] * traits + trait);
                    #endif
                }
                Ahead here = fetched(density_of(run), masses_of(run), lane), next = fetched(density_of(run + 1), masses_of(run + 1), lane);
                #if SIZES > 0
                Weights ready = {};
                float top = 0.0f;
                #else
                Weights ready = weights_at(from_lane(ratio, 0), from_lane(chance_to_act, 0), 1.0f, law, here, lane);
                float top = top_of(ready);
                #endif
                for (int place = 0; place < last; ++place) {
                    const Ahead now = here;
                    const Weights weights = ready;
                    const float now_top = top;
                    here = next;
                    next = fetched(density_of(run + place + 2), masses_of(run + place + 2), lane);
                    #if SIZES > 0
                    const float now_ratio = from_lane(ratio, place), now_acting = from_lane(chance_to_act, place);
                    const Curve now_curve = from_lane(curve, place);
                    #else
                    const float now_ratio = 0.0f, now_acting = 0.0f;  // they are in the weights
                    const Curve now_curve = {};
                    const int after = min(place + 1, RUN - 1);
                    ready = weights_at(from_lane(ratio, after), from_lane(chance_to_act, after), 1.0f, law, here, lane);
                    top = top_of(ready);
                    #endif
                    const float before_it = from_lane(held, place);
                    const Turn turning = {from_lane(t, place) + before_it, from_lane(chance, place), from_lane(given, place)};
                    float kinds[PADDED];
                    const Drawn found = step_of(turning, now_ratio, now_acting, now_curve, law, now, weights, now_top, lane, kinds);
                    const float step = (found.effect - before_it) * UNIT;
                    t -= (float)among[place][lane] * step;
                    if (lane == place) {
                        z = turning.z;
                        held = found.effect;
                        drawn = found;
                        ((float*)moved[warp])[place] = step;
                    }
                    const float sum = joined(kinds, lane);
                    if (lane % LANES_EACH == 0) left_over[warp][place][lane / LANES_EACH] = sum;
                }
                __syncwarp();
                if (lane < last) {
                    state[own] = make_float2(t, held);
                    nodes[own] = (unsigned char)drawn.node;
                    if (pass >= before) {
                        float added[SUMS];
                        laws_of(left_over[warp][lane], drawn, z, root, curve, added);
                        #pragma unroll
                        for (int which = 0; which < SUMS; ++which) law_at(which, own) = (pass > before ? law_at(which, own) : 0.0f) + added[which];
                    }
                } else ((float*)moved[warp])[lane] = 0.0f;
            }
            __syncthreads();
            for (int record = thread; record < count; record += 256) {
                if (record / RUN == run / RUN) continue;
                // The table is its own mirror image, so what the run's records have in common with this one lies side by side.
                const short4* const row = (const short4*)(own_correlation + (long long)record * WIDTH + run);
                float common[RUN];
                #pragma unroll
                for (int four = 0; four < RUN / 4; ++four) {
                    const short4 found = row[four];
                    common[4 * four] = (float)found.x;
                    common[4 * four + 1] = (float)found.y;
                    common[4 * four + 2] = (float)found.z;
                    common[4 * four + 3] = (float)found.w;
                }
                for (int seat = 0; seat < SEATS; ++seat) {
                    if (seats[blockIdx.x * SEATS + seat] < 0) continue;
                    float2* const theirs = (float2*)products + (long long)seats[blockIdx.x * SEATS + seat] * group + start + record;
                    float left = theirs->x;
                    #pragma unroll
                    for (int four = 0; four < RUN / 4; ++four) {
                        const float4 by = moved[seat][four];
                        left -= common[4 * four] * by.x;
                        left -= common[4 * four + 1] * by.y;
                        left -= common[4 * four + 2] * by.z;
                        left -= common[4 * four + 3] * by.w;
                    }
                    theirs->x = left;
                }
            }
        }
        const auto side_of = [&](const int record) {
            Side side;
            side.t = state[record].x;
            side.held = state[record].y;
            side.root = scale[record].x;
            side.ratio = scale[record].y;
            side.acting = chance_of(record);
            #if SIZES > 0
            side.curve = curve_at(terms, (long long)own_members[record] * traits + trait);
            #endif
            side.node = nodes[record];
            side.density = density_of(record);
            return side;
        };
        for (int first = 0; first < count; first += RUN) {
            const unsigned proposal = first + lane < count ? (unsigned)own_members[first + lane] | 0x80000000u : 0u;  // the highest bit tells these random numbers from the draws'
            __syncthreads();
            if (warp == 0) {
                int one = 0, other = 0;
                if (first + lane < count) {
                    unsigned words[4] = {proposal, count_of, ~0u, ~0u};  // no trait and no chain has these names
                    random_words(words, (unsigned)seed, (unsigned)(seed >> 32));
                    one = other = (int)__umulhi(words[0], (unsigned)count);
                    const unsigned* const linked = own_links + one * (WIDTH / 32);
                    int partners = 0;
                    for (int word = 0; word < WIDTH / 32; ++word) partners += __popc(linked[word]);
                    if (partners > 0) {
                        int left = (int)__umulhi(words[1], (unsigned)partners), at = 0;  // so many partners come before the one that is proposed
                        for (int here = __popc(linked[0]); left >= here; here = __popc(linked[++at])) left -= here;
                        unsigned bits = linked[at];
                        for (; left > 0; --left) bits &= bits - 1u;
                        other = at * 32 + __ffs(bits) - 1;
                    }
                }
                pairs[lane] = one;
                pairs[RUN + lane] = other;
            }
            __syncthreads();
            #pragma unroll
            for (int place = thread; place < 4 * RUN * RUN; place += 256)
                between[place / (2 * RUN)][place % (2 * RUN)] = own_correlation[(long long)pairs[place / (2 * RUN)] * WIDTH + pairs[place % (2 * RUN)]];
            __syncthreads();
            if (column >= 0) {
                const int one = pairs[lane], other = pairs[RUN + lane];
                const bool there = one != other;
                const float link = (float)between[lane][RUN + lane] * UNIT;
                float chance = 0.0f;
                Side its = {}, others = {};
                if (there) {
                    unsigned words[4] = {proposal, count_of, (unsigned)names[2 * column], (unsigned)names[2 * column + 1]};
                    random_words(words, (unsigned)seed, (unsigned)(seed >> 32));
                    chance = unit_of(words[2]);
                    its = side_of(one);
                    others = side_of(other);
                }
                traded[warp][lane] = traded[warp][RUN + lane] = 0.0f;
                for (int from = 0; from < RUN;) {
                    float step = 0.0f, other_step = 0.0f;
                    bool taken = false;
                    if (there && lane >= from) taken = chance <= expf(gain_of(its, others, link, lattice, own_acts, &step, &other_step));
                    const int taker = __ffs(__ballot_sync(EVERY_LANE, taken)) - 1;
                    if (taker < 0) break;
                    step = from_lane(step, taker);
                    other_step = from_lane(other_step, taker);
                    const int node = __shfl_sync(EVERY_LANE, its.node, taker), other_node = __shfl_sync(EVERY_LANE, others.node, taker);
                    if (lane == taker) {
                        traded[warp][lane] = step * UNIT;
                        traded[warp][RUN + lane] = other_step * UNIT;
                    }
                    // A record can be in several pairs, so every lane sees what the taken one has moved.
                    const auto follow = [&](Side& side, const int place) {
                        side.t -= (float)between[taker][place] * (step * UNIT) + (float)between[RUN + taker][place] * (other_step * UNIT);
                        if (pairs[place] == pairs[taker]) {
                            side.held += step;
                            side.node = other_node;
                        } else if (pairs[place] == pairs[RUN + taker]) {
                            side.held += other_step;
                            side.node = node;
                        }
                    };
                    follow(its, lane);
                    follow(others, RUN + lane);
                    from = taker + 1;
                }
                if (there) {
                    state[one].y = its.held;
                    state[other].y = others.held;
                    nodes[one] = (unsigned char)its.node;
                    nodes[other] = (unsigned char)others.node;
                }
            }
            __syncthreads();
            for (int record = thread; record < count; record += 256) {
                float common[2 * RUN];
                #pragma unroll
                for (int place = 0; place < 2 * RUN; ++place) common[place] = (float)own_correlation[(long long)pairs[place] * WIDTH + record];
                for (int seat = 0; seat < SEATS; ++seat) {
                    if (seats[blockIdx.x * SEATS + seat] < 0) continue;
                    float2* const theirs = (float2*)products + (long long)seats[blockIdx.x * SEATS + seat] * group + start + record;
                    float left = theirs->x;
                    #pragma unroll
                    for (int pair = 0; pair < RUN; ++pair) left -= common[pair] * traded[seat][pair] + common[RUN + pair] * traded[seat][RUN + pair];
                    theirs->x = left;
                }
            }
        }
    }
    if (column < 0) return;
    for (int record = lane; record < count; record += 32) steps[first_of_column + record] = (double)state[record].y / (double)scale[record].x;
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
