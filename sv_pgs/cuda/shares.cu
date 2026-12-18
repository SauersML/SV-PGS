// Sums over one chunk of people (card_shares.py), of which every card adds up its own.
//
// ``one`` [row][person] and ``other`` [row][person] are float64. A start reads each row once for every row of the other array and does one
// multiplication and one addition for each pair of rows and person.

// out [row of one][row of other]: the sum of the two rows' products. A thread a pair, which adds in the people's order: a matrix product
// may add in another order when there are more rows, and then a trait's sums would depend on the traits beside it.
extern "C" __global__ void products(const double* const one, const double* const other, const int people, const int ones, const int others, double* const out)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)ones * others) return;
    const double* const first = one + at / others * people;
    const double* const second = other + at % others * people;
    double sum = 0.0;
    for (int person = 0; person < people; ++person) sum += first[person] * second[person];
    out[at] = sum;
}
