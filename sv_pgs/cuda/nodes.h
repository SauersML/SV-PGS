// An effect's law as its shift moves, in single precision, for the chain of a sweep.
//
// With an effect's prior variance v = u e^t at a node, its cavity's precision P and shift h, q = v P, a = h^2 / P and the nodes' shares
// s = q / (1 + q), log Z = log sum_k pi_k (1 + q_k)^-1/2 exp(a s_k / 2). So the cumulants of s under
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
