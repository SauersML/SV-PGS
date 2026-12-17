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
