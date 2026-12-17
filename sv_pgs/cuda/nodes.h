// One effect at one node of the mixing lattice, for every kernel that walks it.
//
// With the effect's prior variance v = u e^t, its cavity's precision P and shift h, q = v P and r = 1 / (1 + q), the node's
// log weight is log pi - log(1 + q) / 2 + a / 2 with a = h^2 v r, its conditional variance v r, and the log weight's first two
// derivatives in log u are r (a - q) / 2 and r (a (2 r - 1) - q r) / 2.

struct Node {
    double retained;     // r
    double root;         // r^1/2
    double conditional;  // v r
    double signal;       // a
    double first, second;
};

// ``variance`` is normal and ``variance * precision`` finite and above -1: one reciprocal square root gives both r and its root.
__device__ __forceinline__ Node node_terms(const double variance, const double precision, const double shift_square)
{
    Node node;
    const double ratio = variance * precision;
    node.root = rsqrt(1.0 + ratio);
    node.retained = node.root * node.root;
    node.conditional = variance * node.retained;
    node.signal = shift_square * node.conditional;
    node.first = 0.5 * node.retained * (node.signal - ratio);
    node.second = 0.5 * node.retained * (node.signal * (2.0 * node.retained - 1.0) - ratio * node.retained);
    return node;
}

// The same at any log variance, with ``log_root`` = log r^1/2 in place of the root: an overflowing variance gives its limits, an
// underflowing one r = 1. Returns whether 1 + q > 0.
__device__ __forceinline__ bool node_terms_anywhere(
    const double log_variance, const double precision, const double shift_square, Node* node, double* log_root)
{
    const double variance = exp(log_variance), ratio = variance * precision;
    double ratio_retained;
    node->retained = 1.0 / (1.0 + ratio);
    if (fabs(ratio) < 1e300) {
        ratio_retained = ratio * node->retained;
        node->conditional = variance * node->retained;
    } else {
        ratio_retained = 1.0 / (1.0 + 1.0 / ratio);
        node->conditional = 1.0 / (1.0 / variance + precision);
    }
    node->signal = shift_square * node->conditional;
    node->first = 0.5 * (node->retained * node->signal - ratio_retained);
    node->second = 0.5 * node->signal * node->retained * (2.0 * node->retained - 1.0) - 0.5 * ratio_retained * node->retained;
    *log_root = isinf(variance) && precision > 0.0 ? -0.5 * (log_variance + log(precision)) : -0.5 * log1p(ratio);
    return ratio > -1.0;
}

// Whether every node's variance and ratio lie where ``node_terms`` holds: both are monotone over the lattice, so its ends decide.
__device__ __forceinline__ bool lattice_is_normal(const double low, const double top, const double precision)
{
    return low >= 2.3e-308 && top <= 1.7e308 && fabs(top * precision) <= 1.7e308 && 1.0 + low * precision > 0.0 && 1.0 + top * precision > 0.0;
}

// An effect's law as its shift moves, in single precision, for the chain of a sweep.
//
// With a = h^2 / P and the nodes' shares s = q / (1 + q), log Z = log sum_k pi_k (1 + q_k)^-1/2 exp(a s_k / 2). So the cumulants of s under
// the nodes' weights at one a are log Z's derivatives in a / 2 there, and give the law at any a near it:
//     E[s](a + d) = c1 + c2 (d / 2) + c3 (d / 2)^2 / 2 + c4 (d / 2)^3 / 6 + ...
//     mean = (h / P) E[s],    variance = E[s] / P + (h / P)^2 Var[s].
// Z has no zero where a's imaginary part is below 2 pi (``condensed_records``), so the series converges for |d| < 2 pi. Its first term left
// out is at most (d / 2)^4 / 24 times a fifth cumulant of numbers in (0, 1): 3e-6 at |d| = .3, 4e-4 at |d| = 1.
struct Law { float at, share, second, third, fourth, log_normalizer; };  // the law at a = ``at``: c1 to c4 and log Z

// One walk over the nodes, about 25 operations each. ``odds`` is u P > 0; the top node has the largest share.
__device__ __forceinline__ Law law_at(const float a, const float odds, const float* density, const float* node_exp, const int nodes)
{
    const float top = odds * node_exp[nodes - 1], peak = 0.5f * a * (top / (1.0f + top));
    float total = 0.0f, one = 0.0f, two = 0.0f, three = 0.0f, four = 0.0f;
    for (int k = 0; k < nodes; ++k) {
        const float ratio = odds * node_exp[k], root = rsqrtf(1.0f + ratio), share = ratio * root * root;
        const float weight = density[k] * root * expf(0.5f * a * share - peak);
        const float first = weight * share, second = first * share, third = second * share;
        total += weight; one += first; two += second; three += third; four += third * share;
    }
    const float inverse = 1.0f / total;
    one *= inverse; two *= inverse; three *= inverse; four *= inverse;
    Law law;
    law.at = a;
    law.share = one;
    law.second = two - one * one;
    law.third = three - one * (3.0f * two - 2.0f * one * one);
    law.fourth = four - 4.0f * one * three - 3.0f * two * two + 12.0f * one * one * two - 6.0f * one * one * one * one;
    law.log_normalizer = logf(total) + peak;
    return law;
}

// E[s] and Var[s] at an a near the law's own: ten operations.
__device__ __forceinline__ float share_near(const Law& law, const float a, float* spread)
{
    const float d = 0.5f * (a - law.at);
    *spread = law.second + d * (law.third + 0.5f * d * law.fourth);
    return law.share + d * (law.second + 0.5f * d * (law.third + d * law.fourth * (1.0f / 3.0f)));
}
