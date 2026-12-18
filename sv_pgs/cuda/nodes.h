// An effect's law as its shift moves, in single precision, for the chain of a sweep.
//
// With an effect's prior variance v = u e^t at a node, its cavity's precision P and shift h, q = v P, a = h^2 / P and the nodes' shares
// s = q / (1 + q), log Z = log sum_k pi_k (1 + q_k)^-1/2 exp(a s_k / 2). So the cumulants of s under
// the nodes' weights at one a are log Z's derivatives in a / 2 there, and give the law at any a near it:
//     E[s](a + d) = c1 + c2 (d / 2) + c3 (d / 2)^2 / 2 + c4 (d / 2)^3 / 6 + ...
//     mean = (h / P) E[s],    variance = E[s] / P + (h / P)^2 Var[s].
// Z has no zero where a's imaginary part is below 2 pi (``condensed_records``), so the series converges for |d| < 2 pi. Its first term left
// out is at most (d / 2)^4 / 24 times a fifth cumulant of numbers in (0, 1): 3e-6 at |d| = .3, 4e-4 at |d| = 1.
#define INFINITY __int_as_float(0x7F800000)  // there is no <math.h> where a kernel is compiled at run time

struct Law { float at, share, second, third, fourth, log_normalizer; };  // the law at a = ``at``: c1 to c4 and log Z

// The largest exponent of a node that has a weight, which is the highest such node's. One without could take all others below what a float holds.
__device__ __forceinline__ float peak_at(const float a, const float odds, const float* density, const float* node_exp, const int nodes)
{
    int highest = nodes - 1;
    while (highest > 0 && !(density[highest] > 0.0f)) --highest;
    const float top = odds * node_exp[highest];
    return 0.5f * a * (top / (1.0f + top));
}

// A walk over every ``apart``-th node from ``from`` on, about 25 operations each: the sums of the weights times the shares' powers 0 to 4. A node above the peak's has no
// weight, and its exponential may be infinite: their product would be no number.
__device__ __forceinline__ void walk(
    const float a, const float odds, const float peak, const float* density, const float* node_exp, const int nodes, const int from, const int apart, float* const sums)
{
    float total = 0.0f, one = 0.0f, two = 0.0f, three = 0.0f, four = 0.0f;
    for (int k = from; k < nodes; k += apart) {
        const float ratio = odds * node_exp[k], root = rsqrtf(1.0f + ratio), share = ratio * root * root;
        const float weight = density[k] > 0.0f ? density[k] * root * expf(0.5f * a * share - peak) : 0.0f;
        const float first = weight * share, second = first * share, third = second * share;
        total += weight; one += first; two += second; three += third; four += third * share;
    }
    sums[0] = total; sums[1] = one; sums[2] = two; sums[3] = three; sums[4] = four;
}

__device__ __forceinline__ Law law_of(const float a, const float peak, const float* const sums)
{
    const float inverse = 1.0f / sums[0], one = sums[1] * inverse, two = sums[2] * inverse, three = sums[3] * inverse, four = sums[4] * inverse;
    Law law;
    law.at = a;
    law.share = one;
    law.second = two - one * one;
    law.third = three - one * (3.0f * two - 2.0f * one * one);
    law.fourth = four - 4.0f * one * three - 3.0f * two * two + 12.0f * one * one * two - 6.0f * one * one * one * one;
    law.log_normalizer = logf(sums[0]) + peak;
    return law;
}

// The law at a by one thread. ``odds`` is u P > 0.
__device__ __forceinline__ Law law_at(const float a, const float odds, const float* density, const float* node_exp, const int nodes)
{
    const float peak = peak_at(a, odds, density, node_exp, nodes);
    float sums[5];
    walk(a, odds, peak, density, node_exp, nodes, 0, 1, sums);
    return law_of(a, peak, sums);
}

// The same by a whole warp, the same bits in each lane: the others would only wait for the one.
__device__ __forceinline__ Law law_by_warp(const float a, const float odds, const float* density, const float* node_exp, const int nodes)
{
    const float peak = peak_at(a, odds, density, node_exp, nodes);
    float sums[5];
    walk(a, odds, peak, density, node_exp, nodes, threadIdx.x % 32, 32, sums);
    #pragma unroll
    for (int apart = 16; apart > 0; apart /= 2)
        #pragma unroll
        for (int i = 0; i < 5; ++i) sums[i] += __shfl_xor_sync(0xFFFFFFFFu, sums[i], apart);
    return law_of(a, peak, sums);
}

// E[s] and Var[s] at an a near the law's own: ten operations.
__device__ __forceinline__ float share_near(const Law& law, const float a, float* spread)
{
    const float d = 0.5f * (a - law.at);
    *spread = law.second + d * (law.third + 0.5f * d * law.fourth);
    return law.share + d * (law.second + 0.5f * d * (law.third + d * law.fourth * (1.0f / 3.0f)));
}
