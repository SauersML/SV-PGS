// The likelihood that a yes/no trait's records have by themselves, and what its law gives to the points that their effects are drawn from (yes_no_terms.py).
//
// ``terms``: a record's four numbers about new log odds, from its sums over the people, in double precision as there. ``far`` has how far its likelihood's peak is from no effect
// and what it wins on the way, with the others where they are or without the record's own mean effect: the farther and the larger of the two.
//
// ``masses``: for the records of a group before they are drawn.
// The wide nodes of a record's law are summed over points in its own unit: the mass at a point is their density there times the way to the next point. It is
// the same for a point and its negative, and for all chains that have the trait's law at the same size. Under a node of variance v the density's logarithm has the slope
// rate + stretch (far^2 / v - 1) / 2 in one of the law's numbers.
//
// One thread a law, record and point: 15 NODES operations. Bytes written: 4 (1 + NUMBERS).
//
// Constants from the caller: SIZES (the points from 0 on), NODES, ACTING (1 where records have a chance to act, else 0), NUMBERS.
// Shapes: members [record of the group]: its number among all; squares, log_scale, acting [number][trait]; terms [number][trait][4]: CURVE; classes [number]; density [trait][class][NODES];
// node_exp, acts [trait][NODES]; rates, stretches [trait][NUMBERS][NODES], as in draw.cu; far, apart [trait][SIZES]: the points and the way from each to the
// next, 0 past a trait's last; traits_of, sizes [law]: its trait, and what is added to all log variances;
// masses [law][record of the group][SIZES][1 + NUMBERS]: the mass's logarithm, -inf where there is none, and its slopes.
// sums [power - 1][KINDS][trait][record of the group]: over the people of a value in the tile to the power 1 to 4, times w, w (1 - 2 p), w (1 - 6 p (1 - p)) and the likelihood's
// slope; totals [KINDS][trait]: of these alone; means, scales [record of the group], in the tile's units; far [2][record of the group][trait].
// For ``terms`` alone: squares [number][trait]; effects [number][column], in the log odds, ``columns`` apart from one record to the next, so many ``chains`` of each trait, of which the mean counts;
// terms [number][law][4], ``laws`` apart, the same for ``each`` law of a trait.

#include "yes_no.h"

#define PER_DEVIATION 0.3989422804f  // 1 / sqrt(2 pi)
#define KINDS 4
#define FLATTEST 1e-3  // the least bend, per standard error, and the least share, as in yes_no_terms.py
#define RAREST 1e-6
#define LEAST_PULL 2.2250738585072014e-308  // the least normal number, for a pull of 0

extern "C" __global__ void terms(
    const double* const sums, const double* const totals, const float* const squares, const int* const members, const float* const means, const float* const scales,
    const float* const effects, const long long columns, const int chains, float* const terms, const long long laws, const int each, float* const far, const int group, const int traits)
{
    const long long place = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (place >= (long long)group * traits) return;
    const int record = (int)(place / traits), trait = (int)(place % traits);
    const long long at = (long long)members[record] * traits + trait, power = (long long)KINDS * traits * group, kind = (long long)traits * group;
    const double* const own = sums + (long long)trait * group + record;
    const double none = totals[trait], middle = own[0] / none, scale = scales[record], square = squares[at];
    const double leaning_total = totals[traits + trait], peaked_total = totals[2 * traits + trait];
    const double* const lean_sums = own + kind;
    const double* const peak_sums = own + 2 * kind;
    // The central sums: of w x^2, of w (1 - 2 p) x^2 and x^3, and of w (1 - 6 p (1 - p)) x^4.
    const double weighed = own[power] - middle * own[0], leaning_square = lean_sums[power] - middle * (2.0 * lean_sums[0] - middle * leaning_total);
    const double cube = lean_sums[2 * power] - middle * (3.0 * lean_sums[power] - middle * (3.0 * lean_sums[0] - middle * leaning_total));
    const double fourth = peak_sums[3 * power] - middle * (4.0 * peak_sums[2 * power] - middle * (6.0 * peak_sums[power] - middle * (4.0 * peak_sums[0] - middle * peaked_total)));
    const bool there = square > 0.0 && weighed > 0.0;
    double pull = 0.0, bend = FLATTEST, share = 0.5;
    if (square > 0.0) pull = (own[3 * kind] - means[record] * totals[3 * traits + trait]) / (scale * sqrt(square));
    if (there) {
        // Per standard error, with what the other covariates take of the curvature: ``_shaped`` says why.
        const double per = scale * sqrt(square) / weighed, lean = cube / weighed * per, peaked = (fourth - 3.0 * leaning_square * leaning_square / none) / weighed * per * per;
        const double size = fabs(lean), most = 1.0 / fmax(fabs(pull), LEAST_PULL);
        const bool towards = (pull < 0.0) == (lean < 0.0);
        double steep = sqrt(fmax(fmax(3.0 * lean * lean - 2.0 * peaked, lean * lean), FLATTEST * FLATTEST));
        share = 0.5 * (1.0 - size / steep);
        // Where the slope would end below the pull, the pull takes the place of the fourth derivative.
        if (steep * (towards ? share : 1.0 - share) > most) {
            steep = towards ? size + 2.0 * most : fmax(2.0 * most - size, most);
            share = towards ? most / steep : 1.0 - most / steep;
        }
        bend = lean < 0.0 ? -steep : steep;
        share = fmin(fmax(share, RAREST), 0.5);
    }
    // Where K's slope is the pull, in standard errors. With cases or controls alone among the carriers that is nowhere: then where the likelihood gets flat, at one expected control or case.
    const double left = 1.0 - share * bend * pull, even = (1.0 - share) / share, whole = 1.0 / (bend * bend * share * (1.0 - share));
    const double least = fmin(1.0, even / whole), most = fmax(1.0, even * whole), growth = left > 0.0 ? fmin(fmax(1.0 + bend * pull / left, least), most) : most;
    double peak = log(growth) / bend, curvature;
    leaning(peak, bend, share, 1.0, &curvature);
    const double within = fmax(fmax(1.0, fabs(bend)), sqrt(curvature));
    peak *= within;
    pull /= within;
    bend /= within;
    const float* const own_effects = effects + members[record] * columns + (long long)trait * chains;
    double effect = 0.0;
    for (int chain = 0; chain < chains; ++chain) effect += (double)own_effects[chain] / chains;
    const double curved = 1.0 / (within * within), away = -effect * sqrt(square) * within;
    float* const own_terms = terms + 4 * (members[record] * laws + (long long)trait * each);
    for (int law = 0; law < each; ++law) {
        float* const out = own_terms + 4 * law;
        out[0] = (float)pull;
        out[1] = (float)bend;
        out[2] = (float)share;
        out[3] = (float)curved;
    }
    const double top = lost(peak, bend, share, curved), there_and_back = pull * (peak - away) - top + lost(away, bend, share, curved);
    far[place] = square > 0.0 ? (float)fmax(fabs(peak), fabs(peak - away)) : 0.0f;
    far[(long long)group * traits + place] = square > 0.0 ? (float)fmax(pull * peak - top, there_and_back) : 0.0f;
}

extern "C" __global__ void masses(
    const int* const members, const float* const squares, const float* const log_scale, const float* const terms, const int* const classes, const float* const density, const float* const node_exp,
    const float* const acting, const float* const acts, const float* const rates, const float* const stretches, const float* const far, const float* const apart,
    const int* const traits_of, const double* const sizes, float* const masses, const int group, const int laws, const int traits, const int class_count)
{
    const long long place = (long long)blockIdx.x * blockDim.x + threadIdx.x, each = (long long)group * SIZES;
    if (place >= laws * each) return;
    const int law = (int)(place / each), record = (int)(place % each / SIZES), point = (int)(place % SIZES), trait = traits_of[law];
    const long long number = members[record], at = number * traits + trait;
    const float* const own_density = density + ((long long)trait * class_count + classes[number]) * NODES;
    const float ratio = (float)(exp((double)log_scale[at] + sizes[law]) * squares[at] / terms[4 * at + 3]), square = far[(long long)trait * SIZES + point] * far[(long long)trait * SIZES + point];
    float weights[NODES], widest = NARROW;
    for (int node = 0; node < NODES; ++node) {
        const float variance = ratio * node_exp[(long long)trait * NODES + node];
        weights[node] = 0.0f;
        if (variance > NARROW) {
            weights[node] = own_density[node];
            #if ACTING
            weights[node] *= acts[(long long)trait * NODES + node] > 0.0f ? acting[at] : 1.0f - acting[at];
            #endif
            if (weights[node] > 0.0f) widest = fmaxf(widest, variance);
        }
    }
    float* const own = masses + place * (1 + NUMBERS);
    float total = 0.0f;
    #if NUMBERS > 0
    float slope[NUMBERS] = {0.0f};
    #endif
    for (int node = 0; node < NODES; ++node) {
        if (!(weights[node] > 0.0f)) continue;
        const float inverse = 1.0f / (ratio * node_exp[(long long)trait * NODES + node]);
        const float weight = weights[node] * sqrtf(inverse) * expf(-0.5f * square * (inverse - 1.0f / widest));  // over the widest one's exponential, the largest
        total += weight;
        #if NUMBERS > 0
        #pragma unroll
        for (int which = 0; which < NUMBERS; ++which) {
            const long long there = ((long long)trait * NUMBERS + which) * NODES + node;
            slope[which] += weight * (rates[there] + 0.5f * stretches[there] * (square * inverse - 1.0f));
        }
        #endif
    }
    own[0] = logf(total * PER_DEVIATION * apart[(long long)trait * SIZES + point]) - 0.5f * square / widest;
    #if NUMBERS > 0
    #pragma unroll
    for (int which = 0; which < NUMBERS; ++which) own[1 + which] = total > 0.0f ? slope[which] / total : 0.0f;
    #endif
}
