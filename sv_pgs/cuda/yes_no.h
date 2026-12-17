// What the people say about one record's effect on a yes/no trait, in single precision and in the record's own unit: K of yes_no_terms.py, whose bend and share are
// bounded away from 0. Given all others an effect b has the log likelihood b pull - lost(b + shift). ``square`` is K's curvature at the reference, at most 1.
#define NARROW 0.04f  // the variance of a node, in squared units, up to which the likelihood is a parabola across it, as in yes_no_terms.py
#define WIDEST 80.0f  // e to this power is a number of single precision

__device__ __forceinline__ float growth_of(const float power) { return expm1f(power); }
__device__ __forceinline__ double growth_of(const double power) { return expm1(power); }
__device__ __forceinline__ float log_with_one(const float value) { return log1pf(value); }
__device__ __forceinline__ double log_with_one(const double value) { return log1p(value); }

// K at ``far`` from the reference: an exponential, a logarithm and ten operations.
template <typename Real> __device__ __forceinline__ Real lost(const Real far, const Real bend, const Real share, const Real square)
{
    const Real one = 1, along = bend * far, over = along > (Real)WIDEST ? along - (Real)WIDEST : (Real)0;
    return square / (bend * bend * share * (one - share)) * (log_with_one(share * growth_of(along - over)) + over - share * along);
}

// K's slope there, and its curvature.
template <typename Real> __device__ __forceinline__ Real leaning(const Real far, const Real bend, const Real share, const Real square, Real* curvature)
{
    const Real one = 1, along = bend * far, growth = growth_of(along > (Real)WIDEST ? (Real)WIDEST : along), whole = one + share * growth;
    *curvature = square * (one + growth) / whole / whole;
    return square * growth / (bend * whole);
}
