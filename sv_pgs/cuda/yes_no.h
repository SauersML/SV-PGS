// What the people say about one record's effect on a yes/no trait, in single precision and in the record's own unit: K of yes_no_terms.py, whose bend and share are
// bounded away from 0. Given all others an effect b has the log likelihood b pull - lost(b + shift). ``square`` is K's curvature at the reference, at most 1.
#define NARROW 0.04f  // the variance of a node, in squared units, up to which the likelihood is a parabola across it, as in yes_no_terms.py
#define WIDEST 80.0f  // e to this power is a number of single precision

// K at ``far`` from the reference: an exponential, a logarithm and ten operations.
__device__ __forceinline__ float lost(const float far, const float bend, const float share, const float square)
{
    const float along = bend * far, over = fmaxf(along - WIDEST, 0.0f);
    return square / (bend * bend * share * (1.0f - share)) * (log1pf(share * expm1f(along - over)) + over - share * along);
}

// K's slope there, and its curvature.
__device__ __forceinline__ float leaning(const float far, const float bend, const float share, const float square, float* curvature)
{
    const float growth = expm1f(fminf(bend * far, WIDEST)), whole = 1.0f + share * growth;
    *curvature = square * (1.0f + growth) / whole / whole;
    return square * growth / (bend * whole);
}
