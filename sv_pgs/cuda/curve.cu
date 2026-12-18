// What the people say of records' effects on yes/no traits, from their genotypes to the numbers of yes_no.h: ``yes_no_terms.terms_of`` and ``in_units`` on a card, for up to LANES traits with the same
// covariates at once.
//
// A record's curve needs sums over all people of powers of y, its genotype beside the covariates. In the tile the usual genotype is 0, so whoever has it has y = s'a, with a = (1, the person's covariates) and
// s = -(the record's mean, its slopes on the covariates): what such people add is a polynomial in s, whose coefficients are sums over people that no record changes. ``forms`` makes them once a trait, as if
// nobody had another genotype, and ``carriers`` goes only over those who have one and adds what they change. This is exact for rare alleles and for common ones, and costs what a record has carriers.
//
// With u the genotype in the tile, p a person's chance to be a case and w = p (1 - p) the sums are, in the tile's units: of y^2 p^k for k below POWERS, of w (1 - 2 p) y^2 a, of w (1 - 6 w) y^4 and of the
// likelihood's slope times y; the third derivative, of w (1 - 2 p) y^3, follows from the second kind among those with the usual genotype.
//
// A record with at most FEW carriers has its curve from these themselves (carriers.h): ``carriers`` seats them by genotype and chance, ``terms`` has everybody else's sums, and ``fits`` the curve. The constant is
// among the covariates, so what these say of the genotype counted from the absence of the rarer allele is g = -(absent + s'a).
//
// Bytes a record, 32 traits and N people: 2 N of the tile; and 4 SIDES + 256 for each carrier, on their way to all 32 traits at once, for 4 SIDES + 50 operations a trait. For the forms 60,000 sums
// over people a trait at 20 covariates; ``terms`` reads half of them again for each record.
//
// COVARIATES is a constant of the caller, the most covariates that a trait has.
// Shapes: rows [person][SIDES]: a; chances, pulls [person][LANES]: p and the likelihood's slope, 0 for people who don't count and past the last trait; forms [lane][PAIRS][ENTRIES], pairs i <= j of a in
// their order; tile [record][person], float16; means, scales, absent [record]: in the tile's units, the last one the genotype without the rarer allele; regressions [record][trait][COVARIATES], of the
// record in its standard deviations; traits_of [lane]: its place among the ``traits``; sums [record][SUMS][LANES], of the carriers alone, for each chunk of people; many [record]: how many people have the
// rarer allele; room [record][3][ROOM][LANES]: empty but between ``carriers`` and ``fits``.

#include "yes_no.h"

#define CHUNK 8192  // the people whose terms are added together, as in genotypes.cu
#define LANES 32  // traits side by side, a thread of a warp each
#define INFINITY __int_as_float(0x7F800000)  // there is no <math.h> here, as in nodes.h
#define SIDES (1 + COVARIATES)
#define PAIRS (SIDES * (SIDES + 1) / 2)
#define POWERS 6
#define OF_POWERS 1  // a pair's entries: with the likelihood's slope, the powers of p, w (1 - 2 p) a, and w (1 - 6 w) times each pair from its own on
#define OF_LEAN (OF_POWERS + POWERS)
#define OF_PEAK (OF_LEAN + SIDES)
#define ENTRIES (OF_PEAK + PAIRS)
#define THIRD POWERS  // a record's sums after those of the powers: the third derivative, the fourth, the slope, w u, w u^2, w u^3, and w (1 - 2 p) y^2 times each covariate
#define FOURTH (POWERS + 1)
#define PULLED (POWERS + 2)
#define FIRST (POWERS + 3)
#define SECOND (POWERS + 4)
#define CUBED (POWERS + 5)
#define FALLS (POWERS + 6)  // u p and u (1 - p)
#define RISES (POWERS + 7)
#define ALONG (POWERS + 8)
#define SUMS (ALONG + COVARIATES)
#define SQUARED FIRST  // where a record's carriers are asked themselves: w g^2 and w (1 - 2 p) g^3
#define LEANED SECOND

#include "carriers.h"

// The people's rows: one after the other, so that a carrier's lies in one place.
extern "C" __global__ void stand(const float* const covariates, const int people, float* const rows)
{
    const int person = blockIdx.x * blockDim.x + threadIdx.x;
    if (person >= people) return;
    rows[(long long)person * SIDES] = 1.0f;
    for (int i = 0; i < COVARIATES; ++i) rows[(long long)person * SIDES + 1 + i] = covariates[(long long)i * people + person];
}

// ``values`` [trait][person] of the traits in the lanes, as ``chances`` and ``pulls`` are laid out.
extern "C" __global__ void turn_over(const float* const values, const int* const traits_of, const int count, const int people, float* const out)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)people * LANES) return;
    const int person = (int)(at / LANES), lane = (int)(at % LANES);
    out[at] = lane < count ? values[(long long)traits_of[lane] * people + person] : 0.0f;
}

// found [chunk][PAIRS][ENTRIES] of the trait in one ``lane``; of w (1 - 6 w) only the pairs from the row's own on, for the others are the same: they are 0.
extern "C" __global__ void forms(const float* const rows, const float* const chances, const float* const pulls, const int lane, const int people, double* const found)
{
    const int place = blockIdx.x * blockDim.x + threadIdx.x, chunk = blockIdx.y;
    if (place >= PAIRS * ENTRIES) return;
    const int pair = place / ENTRIES, entry = place % ENTRIES;
    int one = 0, other = pair, first = 0, second = entry - OF_PEAK;
    for (; other >= SIDES - one; ++one) other -= SIDES - one;
    for (; second >= SIDES - first; ++first) second -= SIDES - first;
    other += one;
    second += first;
    const bool asked = entry < OF_PEAK || entry >= OF_PEAK + pair;
    double sum = 0.0;
    for (int person = chunk * CHUNK; asked && person < min((chunk + 1) * CHUNK, people); ++person) {
        const double chance = chances[(long long)person * LANES + lane];
        if (!(chance > 0.0)) continue;
        const float* const row = rows + (long long)person * SIDES;
        const double both = (double)row[one] * (double)row[other], weight = chance * (1.0 - chance);
        double factor = 1.0;
        if (entry < OF_POWERS) factor = pulls[(long long)person * LANES + lane];
        else if (entry < OF_LEAN) for (int power = OF_POWERS; power < entry; ++power) factor *= chance;
        else if (entry < OF_PEAK) factor = weight * (1.0 - 2.0 * chance) * (double)row[entry - OF_LEAN];
        else factor = weight * (1.0 - 6.0 * weight) * ((double)row[first] * (double)row[second]);
        sum += both * factor;
    }
    found[(long long)chunk * PAIRS * ENTRIES + place] = sum;
}

// A number of the tile: 0, or a normal one of float16.
__device__ __forceinline__ float number_of(const unsigned half) { return half == 0u ? 0.0f : __uint_as_float((half & 0x8000u) << 16 | (((half & 0x7FFFu) << 13) + 0x38000000u)); }

// How many of the ``people`` have the rarer allele, for each chunk of them: found [chunk][record].
extern "C" __global__ void counted(const unsigned short* const tile, const float* const absent, const int records, const int laid, const int people, long long* const found)
{
    const int record = blockIdx.x * blockDim.x + threadIdx.x, chunk = blockIdx.y;
    if (record >= records) return;
    int with = 0;
    for (int person = chunk * CHUNK; person < min((chunk + 1) * CHUNK, people); ++person) with += number_of(tile[(long long)record * laid + person]) != absent[record];
    found[(long long)chunk * records + record] = with;
}

// One warp a record and CHUNK of people, one lane a trait: all of it go to the same carriers. What a carrier changes is the term with the genotype less the one without.
extern "C" __global__ void carriers(
    const unsigned short* const tile, const float* const __restrict__ rows, const float* const __restrict__ chances, const float* const __restrict__ pulls, const float* const means, const float* const scales,
    const float* const absent, const long long* const many, const float* const regressions, const int* const traits_of, const int count, const int traits, const int records, const int people,
    unsigned long long* const room, float* const sums)
{
    const int record = blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES, lane = threadIdx.x % LANES, chunk = blockIdx.y;
    if (record >= records) return;
    const float* const own_slopes = regressions + ((long long)record * traits + traits_of[min(lane, count - 1)]) * COVARIATES;
    float slope[SIDES], found[SUMS];
    slope[0] = -means[record];
    #pragma unroll
    for (int i = 0; i < COVARIATES; ++i) slope[1 + i] = -own_slopes[i] * scales[record];
    #pragma unroll
    for (int sum = 0; sum < SUMS; ++sum) found[sum] = 0.0f;
    const uint4* const eights = (const uint4*)(tile + (long long)record * people);
    const bool few = many[record] <= FEW;
    const float none = few ? absent[record] : 0.0f;  // the genotype that isn't asked
    unsigned long long* const places = room + (long long)record * 3 * ROOM * LANES + lane;
    for (int eight = chunk * (CHUNK / 8); eight < min((chunk + 1) * CHUNK, people) / 8; ++eight) {
        const uint4 held = eights[eight];
        if (none == 0.0f && (held.x | held.y | held.z | held.w) == 0u) continue;
        const unsigned words[4] = {held.x, held.y, held.z, held.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float u = number_of((words[i / 2] >> (16 * (i % 2))) & 0xFFFFu);
            if (u == 0.0f && none == 0.0f) continue;
            const long long person = 8LL * eight + i;
            const float *const row = rows + person * SIDES, p = chances[person * LANES + lane], w = p * (1.0f - p), lean = w * (1.0f - 2.0f * p), peak = w * (1.0f - 6.0f * w);
            float without = 0.0f;
            #pragma unroll
            for (int side = 0; side < SIDES; ++side) without = fmaf(slope[side], row[side], without);
            found[PULLED] += pulls[person * LANES + lane] * u;
            if (few) {
                if (u == none || !(p > 0.0f)) continue;
                const float g = -(none + without);
                found[SQUARED] += w * g * g;
                found[LEANED] += lean * g * g * g;
                seat(places, u - none, g, p);
                continue;
            }
            const float y = u + without, squares = u * (y + without), leaned = lean * squares, weighed = w * u;  // y^2 less its own without the allele, by the difference of the two
            float power = p > 0.0f ? squares : 0.0f;
            #pragma unroll
            for (int k = 0; k < POWERS; ++k) {
                found[k] += power;
                power *= p;
            }
            found[THIRD] += lean * (u * (y * y + without * (y + without)));
            found[FOURTH] += peak * (squares * (y * y + without * without));
            found[FIRST] += weighed;
            found[SECOND] += weighed * u;
            found[CUBED] += weighed * (u * u);
            found[FALLS] += p * u;
            found[RISES] += p > 0.0f ? (1.0f - p) * u : 0.0f;
            #pragma unroll
            for (int covariate = 0; covariate < COVARIATES; ++covariate) found[ALONG + covariate] = fmaf(leaned, row[1 + covariate], found[ALONG + covariate]);
        }
    }
    float* const out = sums + ((long long)chunk * records + record) * SUMS * LANES + lane;
    #pragma unroll
    for (int sum = 0; sum < SUMS; ++sum) out[sum * LANES] = found[sum];
}

#define FLATTEST 1e-3  // the least bend, per standard error, and the least share, as in yes_no_terms.py
#define ROUNDED 1e-6  // what a sum in single precision, and the solution of an equation in double, can be off by, as a part of it, as there
#define FOUND 1e-12
#define THIRD_OF_A_TURN 2.0943951023931957  // 2 pi / 3

// The nodes and the weights of the Gauss rule for the carriers' chances (``_groups``), of whom ``powers`` has the weighed number and the sums of the powers of their chances. In units of the mean
// chance and about it the nodes are the roots of the polynomial of the third degree that is orthogonal to all lower ones under these weights, all three real: by the cosine of a third of an angle. Where the
// chances are two, those of the second degree's.
__device__ void groups_of(const double* const powers, double* const chance, double* const size)
{
    const double people = powers[0], mean = powers[1] / people;
    for (int group = 0; group < GROUPS; ++group) chance[group] = size[group] = 0.0;
    chance[0] = mean;
    size[0] = people;
    double of[POWERS], unit = people * mean;
    for (int power = 2; power < POWERS; ++power) of[power] = powers[power] / (unit *= mean);
    const double two = of[2] - 1.0, three = of[3] - 3.0 * of[2] + 2.0, four = of[4] - 4.0 * of[3] + 6.0 * of[2] - 3.0, five = of[5] - 5.0 * of[4] + 10.0 * of[3] - 10.0 * of[2] + 4.0;
    if (!(two > ROUNDED * of[2])) return;
    const double lean = three / two, left = four - lean * three - two * two;
    const bool all = left > ROUNDED * of[4];
    double places[GROUPS];
    if (all) {
        const double last = (five - 2.0 * lean * four + (lean * lean - 2.0 * two) * three + 2.0 * lean * two * two) / left;
        const double whole = lean + last, middle = whole / 3.0, linear = lean * last - two - left / two, constant = last * two, wide = sqrt(fmax(middle * middle - linear / 3.0, 0.0));
        const double there = ((middle - whole) * middle + linear) * middle + constant;
        const double turn = acos(wide > 0.0 ? fmin(fmax(-there / (2.0 * wide * wide * wide), -1.0), 1.0) : 0.0) / 3.0;
        for (int group = 0; group < GROUPS; ++group) {
            double at = middle + 2.0 * wide * cos(turn + (group == 0 ? THIRD_OF_A_TURN : group == 1 ? -THIRD_OF_A_TURN : 0.0));
            for (int step = 0; step < 2; ++step) {  // what the angle's rounding leaves
                const double steep = (3.0 * at - 2.0 * whole) * at + linear;
                if (steep != 0.0) at -= (((at - whole) * at + linear) * at + constant) / steep;
            }
            places[group] = at;
        }
    } else {
        const double half = 0.5 * lean, wide = sqrt(half * half + two);
        places[0] = half - wide;
        places[1] = 0.0;
        places[2] = half + wide;
    }
    for (int group = 0; group < GROUPS; ++group) {
        const double at = places[group], second = at * at - lean * at - two;
        chance[group] = fmin(fmax(mean * (1.0 + at), 0.0), 1.0);
        size[group] = all || group != 1 ? people / (1.0 + at * at / two + (all ? second * second / left : 0.0)) : 0.0;
    }
}

// ``_curve_of``, in standard errors: the groups' chances, moved together, and the bend that give K the third derivative ``lean`` and the fourth ``peak``. ``usual``: the mean genotype of the carriers. ``falls`` and
// ``rises``: the steepest that K gets where their chances fall and where they rise.
__device__ void curve_of(
    const double pull, const double lean, const double peak, const double usual, const double falls, const double rises, const double* const powers, Curve<double>* const own)
{
    double chance[GROUPS], size[GROUPS], shares[GROUPS], levels[GROUPS], whole = 0.0, middle = 0.0, spread = 0.0, lowest = 0.0, highest = 0.0, end = 0.0;
    groups_of(powers, chance, size);
    for (int group = 0; group < GROUPS; ++group) {
        shares[group] = size[group] * chance[group] * (1.0 - chance[group]);
        levels[group] = 1.0 - 2.0 * chance[group];
        whole += shares[group];
    }
    for (int group = 0; group < GROUPS; ++group) {
        shares[group] /= whole;
        middle += shares[group] * levels[group];
    }
    for (int group = 0; group < GROUPS; ++group) spread += shares[group] * (levels[group] - middle) * (levels[group] - middle);
    for (int group = 0; group < GROUPS; ++group) {
        if (!(shares[group] > 0.0)) continue;
        lowest = fmin(lowest, levels[group] - middle);
        highest = fmax(highest, levels[group] - middle);
    }
    const double known = 1.0 - 3.0 * spread, towards = usual > 0.0 ? lean : -lean, both = 1.0 / falls + 1.0 / rises;
    double bend = sqrt(fmax(fmax((known * (3.0 * lean * lean - 2.0 * peak) + spread * usual * usual) / (known * known + spread), lean * lean), fmax(both * both, FLATTEST * FLATTEST)));
    if (towards > bend * (1.0 - highest) && 1.0 - highest > 0.0) bend = towards / (1.0 - highest);
    else if (-towards > bend * (1.0 + lowest) && 1.0 + lowest > 0.0) bend = -towards / (1.0 + lowest);
    const double moved = fmin(fmax(towards / bend, -1.0 - lowest), 1.0 - highest) - middle, least = 1.0 / (bend * rises), most = 1.0 - 1.0 / (bend * falls);
    for (int group = 0; group < GROUPS; ++group) {
        chance[group] = fmin(fmax(0.5 * (1.0 - levels[group] - moved), least), most);
        size[group] = shares[group] / (chance[group] * (1.0 - chance[group]));  // for a bend of 1
        end += size[group] * ((pull > 0.0) == (usual > 0.0) ? 1.0 - chance[group] : chance[group]);
    }
    if (fabs(pull) * bend > end) bend = end / fabs(pull);
    own->pull = pull;
    own->bend = usual > 0.0 ? bend : -bend;
    for (int group = 0; group < GROUPS; ++group) {
        own->share[group] = chance[group];
        own->size[group] = size[group] / (bend * bend);
    }
}

// Where K's slope is the pull (``_peak``): there as many cases are expected as there are. With cases or controls alone among the carriers that is nowhere: then where the likelihood gets flat, at one expected
// control or case.
__device__ double peak_of(const Curve<double>& own)
{
    double people = 0.0, cases = 0.0, low = INFINITY, high = -INFINITY;
    for (int group = 0; group < GROUPS; ++group) {
        people += own.size[group];
        cases += own.size[group] * own.share[group];
    }
    const double wanted = fmin(fmax(cases + own.pull / own.bend, fmin(1.0, cases)), people - fmin(1.0, people - cases));
    for (int group = 0; group < GROUPS; ++group) {
        if (!(own.size[group] > 0.0)) continue;
        const double along = log(wanted / (people - wanted)) - log(own.share[group] / (1.0 - own.share[group]));
        low = fmin(low, along);
        high = fmax(high, along);
    }
    double along = 0.5 * (low + high);
    while (high - low > FOUND * (1.0 + fabs(along))) {
        double found = 0.0, steep = 0.0;
        for (int group = 0; group < GROUPS; ++group) {
            const double now = own.share[group] / (own.share[group] + (1.0 - own.share[group]) * exp(-along));
            found += own.size[group] * now;
            steep += own.size[group] * now * (1.0 - now);
        }
        if (found < wanted) low = along;
        else high = along;
        const double step = along + (wanted - found) / steep;
        if (fabs(step - along) <= FOUND * (1.0 + fabs(along))) break;
        along = low < step && step < high ? step : 0.5 * (low + high);
    }
    return along / own.bend;
}

// A record's curve in its own unit, in which neither the bend nor the likelihood's curvature at its peak is above 1 (``in_units``). far: how far the likelihood's peak is from no effect and what it wins on the way,
// with the others where they are or without the record's own mean effect ``effect``: the farther and the larger of the two.
__device__ void written(Curve<double> own, const double square, const double effect, Curve<float>* const out, float* const farthest, float* const gain)
{
    double peak = peak_of(own), curvature;
    leaning(peak, own, &curvature);
    const double within = fmax(fmax(1.0, fabs(own.bend)), sqrt(curvature));
    peak *= within;
    own.pull /= within;
    own.bend /= within;
    own.square = 1.0 / (within * within);
    out->pull = (float)own.pull;
    out->bend = (float)own.bend;
    for (int group = 0; group < GROUPS; ++group) {
        out->share[group] = (float)own.share[group];
        out->size[group] = (float)own.size[group];
    }
    out->square = (float)own.square;
    const double away = -effect * sqrt(square) * within, top = lost(peak, own);
    *farthest = square > 0.0 ? (float)fmax(fabs(peak), fabs(peak - away)) : 0.0f;
    *gain = square > 0.0 ? (float)fmax(own.pull * peak - top, own.pull * (peak - away) - top + lost(away, own)) : 0.0f;
}

__device__ double mean_of(const float* const effects, const int chains)
{
    double effect = 0.0;
    for (int chain = 0; chain < chains; ++chain) effect += (double)effects[chain] / chains;
    return effect;
}

#define PARABOLA {0.0, FLATTEST, {0.5, 0.0, 0.0}, {4.0 / (FLATTEST * FLATTEST), 0.0, 0.0}, 1.0}

// What a record's people say, from both kinds of sums; where its carriers are asked themselves, only its pull and everybody else's sums of w g^2 and w (1 - 2 p) g^3: others [record][3][LANES], in standard
// errors. terms [number][trait]: the record's curve in its own unit, for the ``trait`` that ``first`` and its place among the ``traits`` name, ``all_traits`` from one
// record to the next. far [2][record][lane]: of ``written``. ``members`` [record]: its number among all; squares [number][trait]: x'Wx without the covariates' part; inverses [trait][COVARIATES][COVARIATES]: (C'WC)^+;
// effects [number][column], in the log odds, ``columns`` apart from one record to the next, so many ``chains`` of each trait, of which the mean counts.
extern "C" __global__ void terms(
    const float* const sums, const double* const forms, const double* const inverses, const float* const squares, const int* const members, const float* const means, const float* const scales,
    const float* const absent, const long long* const many, const float* const regressions, const int* const traits_of, const float* const effects, const long long columns, const int chains, Curve<float>* const terms,
    const int first, const int all_traits, float* const far, double* const others, const int records, const int count, const int traits)
{
    const int record = blockIdx.x * blockDim.x + threadIdx.x, lane = blockIdx.y, trait = traits_of[lane];
    if (record >= records) return;
    const long long number = members[record], place = (long long)record * count + lane;
    const double square = squares[number * traits + trait], scale = scales[record], root = sqrt(square) * scale, whole = root * root;
    const float *const slopes = regressions + ((long long)record * traits + trait) * COVARIATES, *const carried = sums + (long long)record * SUMS * LANES + lane;
    const double* const form = forms + (long long)lane * PAIRS * ENTRIES;
    double slope[SIDES];
    slope[0] = -(double)means[record];
    for (int i = 0; i < COVARIATES; ++i) slope[1 + i] = -(double)slopes[i] * scale;
    double pulled = carried[PULLED * LANES];
    for (int side = 0; side < SIDES; ++side) pulled += slope[side] * form[(long long)side * ENTRIES];  // the first pairs are those with the constant
    if (many[record] <= FEW) {
        double* const out = others + (long long)record * 3 * LANES + lane;
        double squared = -(double)carried[SQUARED * LANES], leaned = -(double)carried[LEANED * LANES];
        slope[0] += absent[record];  // of -g
        for (int one = 0, pair = 0; one < SIDES; ++one)
            for (int other = one; other < SIDES; ++other, ++pair) {
                const double* const line = form + (long long)pair * ENTRIES;
                const double both = (one == other ? 1.0 : 2.0) * slope[one] * slope[other];
                squared += both * (line[OF_POWERS + 1] - line[OF_POWERS + 2]);
                for (int side = 0; side < SIDES; ++side) leaned -= both * slope[side] * line[OF_LEAN + side];
            }
        out[0] = square > 0.0 ? pulled / root : 0.0;
        out[LANES] = square > 0.0 ? fmax(squared, 0.0) / whole : 0.0;
        out[2 * LANES] = square > 0.0 ? leaned / (whole * root) : 0.0;
        return;
    }
    Curve<double> own = PARABOLA;
    if (square > 0.0) {
        double along[SIDES], powers[POWERS], third = 0.0, fourth = 0.0;
        for (int side = 0; side < SIDES; ++side) along[side] = 0.0;
        for (int power = 0; power < POWERS; ++power) powers[power] = 0.0;
        // As if everybody had the usual genotype.
        for (int one = 0, pair = 0; one < SIDES; ++one)
            for (int other = one; other < SIDES; ++other, ++pair) {
                const double* const line = form + (long long)pair * ENTRIES;
                const double both = (one == other ? 1.0 : 2.0) * slope[one] * slope[other];
                for (int power = 0; power < POWERS; ++power) powers[power] += both * line[OF_POWERS + power];
                for (int side = 0; side < SIDES; ++side) along[side] += both * line[OF_LEAN + side];
                double beyond = 0.0;
                for (int next = one, at = pair; next < SIDES; ++next)
                    for (int last = next == one ? other : next; last < SIDES; ++last, ++at)
                        beyond += (at == pair ? 1.0 : 2.0) * (next == last ? 1.0 : 2.0) * line[OF_PEAK + at] * (slope[next] * slope[last]);
                fourth += both * beyond;
            }
        for (int side = 0; side < SIDES; ++side) third += slope[side] * along[side];
        for (int power = 0; power < POWERS; ++power) powers[power] += carried[power * LANES];
        third += carried[THIRD * LANES];
        fourth += carried[FOURTH * LANES];
        double follows = 0.0;
        for (int i = 0; i < COVARIATES; ++i) along[1 + i] += carried[(ALONG + i) * LANES];
        const double* const inverse = inverses + (long long)trait * COVARIATES * COVARIATES;
        for (int i = 0; i < COVARIATES; ++i)
            for (int j = 0; j < COVARIATES; ++j) follows += along[1 + i] * inverse[i * COVARIATES + j] * along[1 + j];
        // The genotypes counted from the absence of the rarer allele; everybody's w is among the first pair's entries.
        const double from = absent[record], one = carried[FIRST * LANES], two = carried[SECOND * LANES], three = carried[CUBED * LANES], everybody = form[OF_POWERS + 1] - form[OF_POWERS + 2];
        const double falls = fabs(carried[FALLS * LANES] - from * form[OF_POWERS + 1]), rises = fabs(carried[RISES * LANES] - from * (form[OF_POWERS] - form[OF_POWERS + 1]));
        const double risen = two - from * (2.0 * one - from * everybody), cubes = three - from * (3.0 * two - from * (3.0 * one - from * everybody));
        curve_of(pulled / root, third / (whole * root), (fourth - 3.0 * follows) / (whole * whole), cubes / risen / root, falls / root, rises / root, powers, &own);
    }
    written(own, square, mean_of(effects + number * columns + (long long)trait * chains, chains), terms + number * all_traits + first + trait, far + place, far + (long long)records * count + place);
}

// The curves of the records whose carriers are asked themselves. One warp a record, one lane a trait. Leaves the ``room`` empty.
extern "C" __global__ void fits(
    const double* const others, const float* const squares, const int* const members, const float* const scales, const long long* const many, const int* const traits_of, const float* const effects,
    const long long columns, const int chains, unsigned long long* const room, Curve<float>* const terms, const int first, const int all_traits, float* const far, const int records, const int count,
    const int traits)
{
    const int record = blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES, lane = threadIdx.x % LANES;
    if (record >= records || lane >= count || many[record] > FEW) return;
    const int trait = traits_of[lane];
    const long long number = members[record], place = (long long)record * count + lane;
    const double square = squares[number * traits + trait], root = square > 0.0 ? sqrt(square) * scales[record] : 1.0;
    const double* const said = others + (long long)record * 3 * LANES + lane;
    Carriers carriers = {room + (long long)record * 3 * ROOM * LANES + lane, 0, said[LANES], 0.0, 0.0};
    gather(&carriers, root);
    Curve<double> own = PARABOLA;
    if (square > 0.0 && carriers.count > 0) fit_of(said[0], carriers, said[2 * LANES], &own);
    leave(carriers);
    written(own, square, mean_of(effects + number * columns + (long long)trait * chains, chains), terms + number * all_traits + first + trait, far + place, far + (long long)records * count + place);
}
