// One step of a chain in draw.cu: a record's effect drawn given all others, by a warp. And how a warp weighs trades of two linked records.
//
// Constants from the caller are those of draw.cu. ``LaneLaw`` is what each lane holds of a trait's law while it draws, some of the nodes and some of the points. A record waits for the step of the
// one before it, so all that doesn't depend on that step is done ahead: ``Ahead`` is fetched while the record before the last one steps, and ``Weights`` are made while the last one does. What
// a record adds to the sums is first left as its nodes' sums (``KINDS``), which each record's own lane makes into the laws once all of a run have stepped. A walk takes about 25 NODES operations.

#define EVERY_LANE 0xFFFFFFFFu
#define LANE_NODES ((NODES + 31) / 32)
#define LANE_SIZES (SIZES / 32)
#define ENTRIES (LANE_NODES + 2 * LANE_SIZES)  // a lane's nodes, and then each of its points with its negative
#define WIDE 255  // in place of a drawn node: a point, of all wide nodes together
#define LAWS 4  // what is summed of an effect's law given all others
#define SUMS (LAWS + NUMBERS)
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

// What the people say of a yes/no trait's record, in its own unit (yes_no.h).
struct Curve { float pull, bend, share, square; };

__device__ __forceinline__ Curve curve_at(const float* const terms, const long long at)
{
    const float4 own = ((const float4*)terms)[at];
    return {own.x, own.y, own.z, own.w};
}

__device__ __forceinline__ float from_lane(const float value, const int lane) { return __shfl_sync(EVERY_LANE, value, lane); }

__device__ __forceinline__ Curve from_lane(const Curve& own, const int lane)
{
    return {from_lane(own.pull, lane), from_lane(own.bend, lane), from_lane(own.share, lane), from_lane(own.square, lane)};
}

struct LaneLaw {
    float lattice[LANE_NODES];
    bool acts[LANE_NODES];
    #if NUMBERS > 0
    float rate[NUMBERS][LANE_NODES], stretch[NUMBERS][LANE_NODES];
    #endif
    #if SIZES > 0
    float points[LANE_SIZES];
    #endif
};

__device__ __forceinline__ LaneLaw law_of_trait(
    const float* const node_exp, const float* const acts, const float* const rates, const float* const stretches, const float* const far, const int trait, const int lane)
{
    LaneLaw law;
    #pragma unroll
    for (int own = 0; own < LANE_NODES; ++own) {
        const int node = own * 32 + lane;
        const bool there = node < NODES;
        law.lattice[own] = there ? node_exp[(long long)trait * NODES + node] : 0.0f;
        #if ACTING
        law.acts[own] = there && acts[(long long)trait * NODES + node] > 0.0f;
        #else
        law.acts[own] = false;
        #endif
        #if NUMBERS > 0
        #pragma unroll
        for (int number = 0; number < NUMBERS; ++number) {
            const long long at = ((long long)trait * NUMBERS + number) * NODES + node;
            law.rate[number][own] = there ? rates[at] : 0.0f;
            law.stretch[number][own] = there ? stretches[at] : 0.0f;
        }
        #endif
    }
    #if SIZES > 0
    #pragma unroll
    for (int own = 0; own < LANE_SIZES; ++own) law.points[own] = far[(long long)trait * SIZES + own * 32 + lane];
    #endif
    return law;
}

struct Ahead {
    float density[LANE_NODES];
    #if SIZES > 0
    float mass[LANE_SIZES][1 + NUMBERS];
    #endif
};

// ``density`` is the record's class's, and ``masses`` its first lane's.
__device__ __forceinline__ Ahead fetched(const float* const density, const float* const masses, const int lane)
{
    Ahead ahead;
    #pragma unroll
    for (int own = 0; own < LANE_NODES; ++own) ahead.density[own] = own * 32 + lane < NODES ? density[own * 32 + lane] : 0.0f;
    #if SIZES > 0
    #pragma unroll
    for (int own = 0; own < LANE_SIZES; ++own)
        #pragma unroll
        for (int which = 0; which <= NUMBERS; ++which) ahead.mass[own][which] = masses[(own * 32 + lane) * (1 + NUMBERS) + which];
    #endif
    return ahead;
}

// A lane's nodes for a record of the prior variance ``ratio``, over its own unit and but for the node's part: the share that each has of z, 1 less it, and the node's weight but for the
// exponential. ``bent`` is the curvature of the likelihood in that unit's terms.
struct Weights { float share[LANE_NODES], left[LANE_NODES], root[LANE_NODES]; };

__device__ __forceinline__ Weights weights_at(const float ratio, const float acting, const float bent, const LaneLaw& law, const Ahead& ahead, const int lane)
{
    Weights weights;
    #pragma unroll
    for (int own = 0; own < LANE_NODES; ++own) {
        weights.share[own] = weights.left[own] = weights.root[own] = 0.0f;
        if (own * 32 + lane < NODES) {
            const float by = ratio * law.lattice[own], loss = rsqrtf(1.0f + by * bent);
            weights.left[own] = loss * loss;
            weights.share[own] = by * weights.left[own];
            weights.root[own] = ahead.density[own] * loss;
            #if ACTING
            weights.root[own] *= law.acts[own] ? acting : 1.0f - acting;
            #endif
            #if SIZES > 0
            if (by > NARROW) weights.root[own] = 0.0f;  // it is in the points
            #endif
        }
    }
    return weights;
}

// The largest share of a node that has a weight, for one without could take all others below what a float holds.
__device__ __forceinline__ float top_of(const Weights& weights)
{
    float top = 0.0f;
    #pragma unroll
    for (int own = 0; own < LANE_NODES; ++own)
        if (weights.root[own] > 0.0f) top = fmaxf(top, weights.share[own]);
    #pragma unroll
    for (int apart = 16; apart > 0; apart /= 2) top = fmaxf(top, __shfl_xor_sync(EVERY_LANE, top, apart));
    return top;
}

// The sums over a record's nodes, by their weight: of the share, its square and the law's slopes, and of the points and their squares.
#define KINDS (2 + NUMBERS + (SIZES > 0 ? 2 : 0))
#define POINTS_AT (2 + NUMBERS)
#if KINDS <= 2
#define PADDED 2
#elif KINDS <= 4
#define PADDED 4
#elif KINDS <= 8
#define PADDED 8
#elif KINDS <= 16
#define PADDED 16
#else
#define PADDED 32
#endif
#define LANES_EACH (32 / PADDED)

// The sums of all lanes: lane LANES_EACH k returns kind k's. At each exchange a lane keeps half of the kinds and its partner the other half.
__device__ __forceinline__ float joined(float (&kinds)[PADDED], const int lane)
{
    int left = PADDED;
    #pragma unroll
    for (int apart = 16; apart > 0; apart /= 2)
        if (left > 1) {
            left /= 2;
            const bool upper = lane & apart;
            #pragma unroll
            for (int kind = 0; kind < left; ++kind) {
                const float kept = upper ? kinds[left + kind] : kinds[kind], given = upper ? kinds[kind] : kinds[left + kind];
                kinds[kind] = kept + __shfl_xor_sync(EVERY_LANE, given, apart);
            }
        } else
            kinds[0] += __shfl_xor_sync(EVERY_LANE, kinds[0], apart);
    return kinds[0];
}

// A record whose turn it is, for every lane: z, its x'r and its effect in units of its precision's root, a draw's uniform number and its normal one.
struct Turn { float z, chance, given; };

// The drawn effect and its node, and what the record's own lane needs later: the sum of all weights and, of the likelihood, its slope and its square.
struct Drawn { float effect, all, steep, square; int node; };

__device__ __forceinline__ Drawn step_of(
    const Turn& turn, const float ratio, const float acting, const Curve& curve, const LaneLaw& law, const Ahead& here, Weights weights, const float top, const int lane, float (&kinds)[PADDED])
{
    float upto[ENTRIES], whole = 0.0f;
    #if SIZES > 0
    const float pull = curve.pull, bend = curve.bend, lean = curve.share, square = curve.square;
    const float within = rsqrtf(square);
    const float shift = pull / square - turn.z * within;
    float heights[2 * LANE_SIZES], bent, peak = -INFINITY;
    const float steep = pull - leaning(shift, bend, lean, square, &bent), a = steep * steep, level = lost(shift, bend, lean, square);
    #pragma unroll
    for (int own = 0; own < LANE_SIZES; ++own)
        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            const float at = side ? -law.points[own] : law.points[own];
            // 0 is its own negative and counts once.
            const float height = side && own * 32 + lane == 0 ? -INFINITY : here.mass[own][0] + at * pull - (lost(at + shift, bend, lean, square) - level);
            heights[2 * own + side] = height;
            peak = fmaxf(peak, height);
        }
    weights = weights_at(ratio, acting, bent, law, here, lane);
    #pragma unroll
    for (int own = 0; own < LANE_NODES; ++own)
        if (weights.root[own] > 0.0f) peak = fmaxf(peak, 0.5f * a * weights.share[own]);
    #pragma unroll
    for (int apart = 16; apart > 0; apart /= 2) peak = fmaxf(peak, __shfl_xor_sync(EVERY_LANE, peak, apart));
    #else
    const float steep = turn.z, a = steep * steep, bent = 1.0f, peak = 0.5f * a * top;
    #endif
    #pragma unroll
    for (int kind = 0; kind < PADDED; ++kind) kinds[kind] = 0.0f;
    #pragma unroll
    for (int own = 0; own < LANE_NODES; ++own) {
        const float share = weights.share[own], weight = weights.root[own] > 0.0f ? weights.root[own] * expf(0.5f * a * share - peak) : 0.0f;
        whole += weight;
        kinds[0] += weight * share;
        kinds[1] += weight * share * share;
        upto[own] = whole;
        #if NUMBERS > 0
        #pragma unroll
        for (int number = 0; number < NUMBERS; ++number)
            kinds[2 + number] += weight * (law.rate[number][own] + 0.5f * law.stretch[number][own] * share * (weights.left[own] * a - bent));
        #endif
    }
    #if SIZES > 0
    #pragma unroll
    for (int entry = 0; entry < 2 * LANE_SIZES; ++entry) {
        const float weight = expf(heights[entry] - peak), at = entry % 2 ? -law.points[entry / 2] : law.points[entry / 2];
        whole += weight;
        kinds[POINTS_AT] += weight * at;
        kinds[POINTS_AT + 1] += weight * at * at;
        upto[LANE_NODES + entry] = whole;
        #if NUMBERS > 0
        #pragma unroll
        for (int number = 0; number < NUMBERS; ++number) kinds[2 + number] += weight * here.mass[entry / 2][1 + number];
        #endif
    }
    #endif
    // Lane after lane, each with its nodes in order: the running sum, in which the drawn node is the first to reach its chance. Each lane's is rounded in an order of its own, so one without a weight can
    // seem to reach further than the one before. A lane or a node whose weight rounding hides has none and is never drawn: it can be behind the law's own nodes, or the outermost point. The last of
    // the others takes what is left over.
    float reached = whole;
    #pragma unroll
    for (int apart = 1; apart < 32; apart *= 2) {
        const float lower = __shfl_up_sync(EVERY_LANE, reached, apart);
        if (lane >= apart) reached += lower;
    }
    const float all = from_lane(reached, 31), target = turn.chance * all, below = reached - whole;
    const unsigned weighed = __ballot_sync(EVERY_LANE, whole > all * HIDDEN), there = weighed & __ballot_sync(EVERY_LANE, reached >= target);
    const int chosen = there ? __ffs(there) - 1 : weighed ? 31 - __clz(weighed) : 0;
    Drawn drawn = {0.0f, all, steep, a, 0};
    if (lane == chosen) {
        int pick = -1;
        #pragma unroll
        for (int own = ENTRIES - 1; own >= 0; --own)
            if (upto[own] - (own ? upto[own - 1] : 0.0f) > whole * HIDDEN && (pick < 0 || below + upto[own] >= target)) pick = own;
        pick = max(pick, 0);
        #if SIZES > 0
        const int entry = pick - LANE_NODES;
        drawn.effect = (entry < 0 ? steep * weights.share[pick] + sqrtf(weights.share[pick]) * turn.given : entry % 2 ? -law.points[entry / 2] : law.points[entry / 2]) / within;
        drawn.node = entry < 0 ? pick * 32 + lane : WIDE;
        #else
        drawn.effect = steep * weights.share[pick] + sqrtf(weights.share[pick]) * turn.given;
        drawn.node = pick * 32 + lane;
        #endif
    }
    drawn.effect = from_lane(drawn.effect, chosen);
    drawn.node = __shfl_sync(EVERY_LANE, drawn.node, chosen);
    return drawn;
}

// What a record adds to the sums, from its nodes' sums [kind]: its law's mean, the mean's square, its variance, x'r / noise + P effect and the slopes. ``root`` is its precision's.
__device__ __forceinline__ void laws_of(const float* const kinds, const Drawn& drawn, const float z, const float root, const Curve& curve, float (&laws)[SUMS])
{
    const float part = kinds[0] / drawn.all;
    #if SIZES > 0
    const float per_effect = root * rsqrtf(curve.square), middle = drawn.steep * part + kinds[POINTS_AT] / drawn.all, mean = middle / per_effect;
    const float variance = (part + (drawn.square * kinds[1] + kinds[POINTS_AT + 1]) / drawn.all - middle * middle) / (per_effect * per_effect);
    #else
    const float mean = z * part / root, variance = (part + drawn.square * (kinds[1] / drawn.all - part * part)) / (root * root);
    #endif
    laws[0] = mean;
    laws[1] = mean * mean;
    laws[2] = variance;
    laws[3] = z * root;
    #pragma unroll
    for (int number = 0; number < NUMBERS; ++number) laws[LAWS + number] = kinds[2 + number] / drawn.all;
}

// One of two linked records in a trade: its place, the node it is at, and its class's density.
struct Side { float t, held, root, ratio, acting; Curve curve; int node; const float* density; };

#if SIZES > 0
// What the people say of one of two linked records: its terms, how many units a standard error has, and what the others but these two have moved.
struct Told { Curve curve; float within, shift; };

__device__ __forceinline__ float lost_by(const Told& own, const float far) { return lost(far, own.curve.bend, own.curve.share, own.curve.square); }

// The log likelihood of their two effects, in standard errors, but for what is the same at all: the mean of the two orders.
__device__ __forceinline__ float together(const Told& one, const Told& other, const float link, const float effect, const float other_effect)
{
    const float far = effect * one.within, other_far = other_effect * other.within;
    const float beside = one.shift + link * one.within * other_effect, other_beside = other.shift + link * other.within * effect;
    const float first = lost_by(one, one.shift + far) + lost_by(other, other_beside + other_far) - lost_by(other, other_beside);
    const float second = lost_by(other, other.shift + other_far) + lost_by(one, beside + far) - lost_by(one, beside);
    return far * one.curve.pull + other_far * other.curve.pull - 0.5f * (first + second);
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

// How much more likely two records that correlate by ``link`` are with their effects and nodes traded, as a logarithm. ``step`` and ``other_step`` are what their effects move by.
__device__ __forceinline__ float gain_of(
    const Side& one, const Side& other, const float link, const float* const lattice, const float* const acts, float* const step, float* const other_step)
{
    const float sign = link > 0.0f ? 1.0f : -1.0f;
    const float to = sign * other.held * (one.root / other.root), other_to = sign * one.held * (other.root / one.root);
    *step = to - one.held;
    *other_step = other_to - other.held;
    #if SIZES > 0
    const float within = rsqrtf(one.curve.square), other_within = rsqrtf(other.curve.square);
    const Told by_one = {one.curve, within, one.curve.pull / one.curve.square - within * (one.t + one.held + link * other.held)};
    const Told by_other = {other.curve, other_within, other.curve.pull / other.curve.square - other_within * (other.t + other.held + link * one.held)};
    if ((one.node != WIDE && other.ratio * lattice[one.node] > NARROW) || (other.node != WIDE && one.ratio * lattice[other.node] > NARROW)) return -INFINITY;
    float change = together(by_one, by_other, link, to, other_to) - together(by_one, by_other, link, one.held, other.held);
    change += log_law(to * within, other.node, one.ratio, lattice, one.density, acts, one.acting);
    change += log_law(other_to * other_within, one.node, other.ratio, lattice, other.density, acts, other.acting);
    change -= log_law(one.held * within, one.node, one.ratio, lattice, one.density, acts, one.acting);
    change -= log_law(other.held * other_within, other.node, other.ratio, lattice, other.density, acts, other.acting);
    #else
    float change = *step * one.t + *other_step * other.t - 0.5f * (*step * *step + *other_step * *other_step) - *step * *other_step * link;
    change -= 0.5f * (to * to / (one.ratio * lattice[other.node]) - other.held * other.held / (other.ratio * lattice[other.node]));
    change -= 0.5f * (other_to * other_to / (other.ratio * lattice[one.node]) - one.held * one.held / (one.ratio * lattice[one.node]));
    change += logf(one.density[other.node] / other.density[other.node]) + logf(other.density[one.node] / one.density[one.node]);
    #if ACTING
    const bool acting = acts[one.node] > 0.0f;
    if (acting != (acts[other.node] > 0.0f)) {  // else the chances leave the ratio
        const float active = acting ? one.acting : other.acting, still = acting ? other.acting : one.acting;
        change += logf(still / active) + logf((1.0f - active) / (1.0f - still));
    }
    #endif
    #endif
    return change;
}
