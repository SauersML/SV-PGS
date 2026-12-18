// Means over log odds that spread normally about a person's own, all people of a trait alike: how far its chains still move them (``yes_no_terms.about``). By the trapezoid rule of ``binary_likelihood``, whose nodes go
// by the spread: right to double precision, and at a spread of 0 what is said at the log odds themselves. 40 operations a node and person: 25 nodes at a variance of 0, 65 at 1, 107 at 3.
//
// ``deviation``: the root of the variance; ``step``: from one node to the next, in deviations; ``half``: the nodes on each side.
struct Spread { double deviation, step; int half; };

__device__ __forceinline__ double share_of(const Spread& own, const int node)
{
    const double from = node * own.step;
    return own.step * 0.3989422804014327 * exp(-0.5 * from * from);  // 1 / sqrt(2 pi)
}

// The mean chance and those of its powers up to ``COUNT``.
template <int COUNT> __device__ void powers_of(const double eta, const Spread& own, double* const powers)
{
    for (int power = 0; power < COUNT; ++power) powers[power] = 0.0;
    for (int node = -own.half; node <= own.half; ++node) {
        const double chance = 1.0 / (1.0 + exp(-(eta + own.deviation * (node * own.step))));
        double part = share_of(own, node);
        for (int power = 0; power < COUNT; ++power) powers[power] += part *= chance;
    }
}

// The mean of log(1 + e^eta).
__device__ double mean_loss(const double eta, const Spread& own)
{
    double sum = 0.0;
    for (int node = -own.half; node <= own.half; ++node) {
        const double at = eta + own.deviation * (node * own.step);
        sum += share_of(own, node) * (log1p(exp(-fabs(at))) + (at > 0.0 ? at : 0.0));
    }
    return sum;
}
