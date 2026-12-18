// What a yes/no trait's law gives to the points that its records' effects are drawn from (yes_no_terms.py), for the records of a group before they are drawn.
//
// The wide nodes of a record's law are summed over points in its own unit: the mass at a point is their density there times the way to the next point. It is
// the same for a point and its negative, and for all chains that have the trait's law at the same size. Under a node of variance v the density's logarithm has the slope
// rate + stretch (far^2 / v - 1) / 2 in one of the law's numbers.
//
// One thread a law, record and point: 15 NODES operations. Bytes written: 4 (1 + NUMBERS).
//
// Constants from the caller: SIZES (the points from 0 on), NODES, ACTING (1 where records have a chance to act, else 0), NUMBERS.
// Shapes: members [record of the group]: its number among all; squares, log_scale, acting [number][trait]; terms [number][trait / each]: yes_no.h's, the same for ``each`` law of a trait; classes [number]; density [trait][class][NODES];
// node_exp, acts [trait][NODES]; rates, stretches [trait][NUMBERS][NODES], as in draw.cu; far, apart [trait][SIZES]: the points and the way from each to the
// next, 0 past a trait's last; traits_of, sizes [law]: its trait, and what is added to all log variances;
// masses [law][record of the group][SIZES][1 + NUMBERS]: the mass's logarithm, -inf where there is none, and its slopes.

#include "yes_no.h"

#define PER_DEVIATION 0.3989422804f  // 1 / sqrt(2 pi)

extern "C" __global__ void masses(
    const int* const members, const float* const squares, const float* const log_scale, const Curve<float>* const terms, const int* const classes, const float* const density, const float* const node_exp,
    const float* const acting, const float* const acts, const float* const rates, const float* const stretches, const float* const far, const float* const apart,
    const int* const traits_of, const double* const sizes, float* const masses, const int group, const int laws, const int traits, const int class_count, const int each)
{
    const long long place = (long long)blockIdx.x * blockDim.x + threadIdx.x, of_law = (long long)group * SIZES;
    if (place >= laws * of_law) return;
    const int law = (int)(place / of_law), record = (int)(place % of_law / SIZES), point = (int)(place % SIZES), trait = traits_of[law];
    const long long number = members[record], at = number * traits + trait;
    const float* const own_density = density + ((long long)trait * class_count + classes[number]) * NODES;
    const float ratio = (float)(exp((double)log_scale[at] + sizes[law]) * squares[at] / terms[number * (traits / each) + trait / each].square), square = far[(long long)trait * SIZES + point] * far[(long long)trait * SIZES + point];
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
