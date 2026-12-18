// What the people say about one record's effect on a yes/no trait, in the record's own unit: CURVE of yes_no_terms.py. Given all others an effect b has the log likelihood
// b pull - lost(b + shift), where lost, K there, is the sum over groups of n people with a chance q each of n (log(1 + q (e^(bend u) - 1)) - q bend u). ``square`` is its curvature at the
// reference, at most 1. A group that there isn't has a size of 0. Bend and shares are bounded away from 0, and the shares from 1.
#define GROUPS 3  // the most groups, as there
#define NARROW 0.04f  // the variance of a node, in squared units, up to which the likelihood is a parabola across it, as there
#define WIDEST 80.0f  // e to this power is a number of single precision

template <typename Real> struct Curve { Real pull, bend, share[GROUPS], size[GROUPS], square; };

__device__ __forceinline__ float growth_of(const float power) { return expm1f(power); }
__device__ __forceinline__ double growth_of(const double power) { return expm1(power); }
__device__ __forceinline__ float log_with_one(const float value) { return log1pf(value); }
__device__ __forceinline__ double log_with_one(const double value) { return log1p(value); }

// K at ``far`` from the reference: an exponential, and for each group a logarithm and five operations.
template <typename Real> __device__ __forceinline__ Real lost(const Real far, const Curve<Real>& own)
{
    const Real along = own.bend * far, over = along > (Real)WIDEST ? along - (Real)WIDEST : (Real)0, growth = growth_of(along - over);
    Real found = 0;
    #pragma unroll
    for (int group = 0; group < GROUPS; ++group) found += own.size[group] * ((log_with_one(own.share[group] * growth) + over) - own.share[group] * along);
    return found;
}

// K's slope there, and its curvature.
template <typename Real> __device__ __forceinline__ Real leaning(const Real far, const Curve<Real>& own, Real* const curvature)
{
    const Real one = 1, along = own.bend * far, growth = growth_of(along > (Real)WIDEST ? (Real)WIDEST : along);
    Real slope = 0, bent = 0;
    #pragma unroll
    for (int group = 0; group < GROUPS; ++group) {
        const Real inside = own.size[group] * own.share[group] * (one - own.share[group]), per = one / (one + own.share[group] * growth);
        slope += inside * growth * per;
        bent += inside * ((one + growth) * per) * per;
    }
    *curvature = own.bend * own.bend * bent;
    return own.bend * slope;
}
