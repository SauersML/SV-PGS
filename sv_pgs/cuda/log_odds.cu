// The log odds that yes/no traits' likelihoods are written about, for many traits at once: ``yes_no_terms.about`` on a card, and what the chains keep of them.
//
// A trait's likelihood is written about log odds eta0, where it has the weights w and the slope ``pull`` for each person: means over log odds that spread about eta0 as far as the chains still move them, one
// variance for all people (``variances`` [trait], with the ``steps`` and ``halves`` of its rule: averages.h). ``odds`` and ``moved`` say what it is. A chain with the log odds eta keeps r = w (eta0 - eta) + pull, less what the
// covariates explain of it. So eta = eta0 + (pull - r) / w. To write the likelihood anew ``odds`` turns every r into eta and gives each trait's mean of them. ``about`` and ``sums`` find the
// covariates' best coefficients beside that mean, by Newton's steps for all traits together; the caller solves for a step, of as many numbers as covariates. ``slopes``, ``covered`` and
// ``take_out`` then make the r about the new log odds.
//
// Shapes: score, signs, predictor, weights, pull, apart [trait][person]; residuals [trait x chain][person], a trait's chains one after the other; covariates [trait]: where its own are,
// [COVARIATES][person]; coefficients [trait][COVARIATES]; steps [trait x chain][COVARIATES]. signs: 1 for a case, -1 for a control, 0 for who doesn't count and past the last person, who gets 0 everywhere.
// Sums over people are made for each CHUNK of them, one after the other, so they have the same bits however the chunks are shared among cards.
//
// Operations for T traits of N people, with C covariates: ``about`` 2 C + 40 a node and person of each trait, ``sums`` 2 C^2 + 4 C, in double precision: 200 traits, 100,000 people and 20 covariates are 2e10.
// Bytes read by ``sums``: 6 C^2 a person and trait, most from the cache, since a block's threads go through the same people.
//
// COVARIATES is a constant of the caller.

#include "averages.h"

#define CHUNK 8192
#define ENTRIES (1 + COVARIATES + COVARIATES * (COVARIATES + 1) / 2)

__device__ __forceinline__ double line_of(const double* const coefficients, const float* const covariates, const int people, const int person)
{
    double line = 0.0;
    for (int i = 0; i < COVARIATES; ++i) line += coefficients[i] * (double)covariates[(long long)i * people + person];
    return line;
}

// The log odds score + C coefficients, and the weights and the slope there. ``weak`` is the precision of a weak prior of everybody's log odds around ``level``: it keeps them finite where
// the covariates separate the cases. The root of a weight is rounded to float16's 11 digits, and the weight is its square, exactly: the reads and residuals take the weight and the tables' products
// its root (``card_tables.py``), so all go by the same numbers. One block of threads for so many people of a trait.
extern "C" __global__ void about(
    const float* const score, const double* const coefficients, const float* const signs, const float* const* const covariates, const double* const levels, const double* const weaks,
    const double* const variances, const double* const steps, const int* const halves, const int people, float* const predictor, float* const weights, float* const pull)
{
    const int person = blockIdx.x * blockDim.x + threadIdx.x, trait = blockIdx.y;
    if (person >= people) return;
    const long long at = (long long)trait * people + person;
    const double sign = signs[at], weak = weaks[trait];
    if (sign == 0.0) {
        predictor[at] = weights[at] = pull[at] = 0.0f;
        return;
    }
    const double eta = (double)score[at] + line_of(coefficients + (long long)trait * COVARIATES, covariates[trait], people, person);
    double away[2];  // the chance of the label that this person doesn't have, and its square
    powers_of<2>(-sign * eta, {sqrt(variances[trait]), steps[trait], halves[trait]}, away);
    predictor[at] = (float)eta;
    const float root = __uint_as_float((__float_as_uint((float)sqrt(away[0] - away[1] + weak)) + 0x1000u) & 0xFFFFE000u);
    weights[at] = root * root;
    pull[at] = (float)(sign * away[0] - weak * (eta - levels[trait]));
}

// bends [2][trait][person]: the third and the fourth derivative of log(1 + e^eta), w (1 - 2 p) and w (1 - 6 w) with w = p - p^2, as means like the weights.
extern "C" __global__ void bends(
    const float* const predictor, const float* const signs, const double* const variances, const double* const steps, const int* const halves, const int people, const int traits, float* const bends)
{
    const int person = blockIdx.x * blockDim.x + threadIdx.x, trait = blockIdx.y;
    if (person >= people) return;
    const long long at = (long long)trait * people + person;
    double p[4] = {0.0, 0.0, 0.0, 0.0};
    if (signs[at] != 0.0f) powers_of<4>(predictor[at], {sqrt(variances[trait]), steps[trait], halves[trait]}, p);
    bends[at] = (float)(p[0] - 3.0 * p[1] + 2.0 * p[2]);
    bends[(long long)traits * people + at] = (float)(p[0] - 7.0 * p[1] + 12.0 * p[2] - 6.0 * p[3]);
}

// out [chunk][trait][ENTRIES]: the log likelihood at the same log odds, C'pull, and C'WC, of which the pairs i <= j row by row. A thread an entry.
extern "C" __global__ void sums(
    const float* const score, const double* const coefficients, const float* const signs, const float* const* const covariates, const double* const levels, const double* const weaks,
    const double* const variances, const double* const steps, const int* const halves, const float* const weights, const float* const pull, const int people, const int traits, double* const out)
{
    const int entry = blockIdx.x * blockDim.x + threadIdx.x, trait = blockIdx.y, chunk = blockIdx.z;
    if (entry >= ENTRIES) return;
    const float* const own = covariates[trait];
    const long long first = (long long)trait * people;
    int one = 0, other = entry - 1 - COVARIATES;
    while (other >= COVARIATES - one) other -= COVARIATES - one++;
    other += one;
    const int last = (chunk + 1) * CHUNK < people ? (chunk + 1) * CHUNK : people;
    const Spread spread = {sqrt(variances[trait]), steps[trait], halves[trait]};
    double sum = 0.0;
    for (int person = chunk * CHUNK; person < last; ++person) {
        const long long at = first + person;
        if (entry == 0) {
            const double sign = signs[at];
            if (sign == 0.0) continue;
            const double eta = (double)score[at] + line_of(coefficients + (long long)trait * COVARIATES, own, people, person), from = eta - levels[trait];
            sum -= mean_loss(-sign * eta, spread) + 0.5 * weaks[trait] * from * from;
        } else if (entry <= COVARIATES) sum += (double)pull[at] * (double)own[(long long)(entry - 1) * people + person];
        else sum += (double)weights[at] * (double)own[(long long)one * people + person] * (double)own[(long long)other * people + person];
    }
    out[((long long)chunk * traits + trait) * ENTRIES + entry] = sum;
}

// Every chain's r becomes its log odds, score their mean over each trait's chains, and ``apart`` their variance. Its squares are counted about the mean so far, so none is below 0: as a difference of sums they
// would be rounding where all chains stand at one place, and a variance below 0 has no root.
extern "C" __global__ void odds(
    const float* const predictor, const float* const weights, const float* const pull, const int people, const int chains, float* const residuals, float* const score,
    float* const apart)
{
    const int person = blockIdx.x * blockDim.x + threadIdx.x, trait = blockIdx.y;
    if (person >= people) return;
    const long long at = (long long)trait * people + person;
    const double weight = weights[at];
    double mean = 0.0, squares = 0.0;  // of how far each is from the old ones
    for (int chain = 0; chain < chains; ++chain) {
        float* const own = residuals + ((long long)trait * chains + chain) * people + person;
        const double from = weight > 0.0 ? ((double)pull[at] - (double)*own) / weight : 0.0, off = from - mean;
        *own = (float)((double)predictor[at] + from);
        mean += off / (chain + 1);
        squares += off * (from - mean);
    }
    score[at] = (float)((double)predictor[at] + mean);
    apart[at] = (float)(squares / (chains - 1));
}

// out [chunk][trait]: the sum of ``apart`` over people. A thread a trait.
extern "C" __global__ void moved(const float* const apart, const int people, const int traits, double* const out)
{
    const int trait = blockIdx.x * blockDim.x + threadIdx.x, chunk = blockIdx.y;
    if (trait >= traits) return;
    const int last = (chunk + 1) * CHUNK < people ? (chunk + 1) * CHUNK : people;
    double sum = 0.0;
    for (int person = chunk * CHUNK; person < last; ++person) sum += (double)apart[(long long)trait * people + person];
    out[(long long)chunk * traits + trait] = sum;
}

// The way back about the new log odds, with the covariates' part still in it.
extern "C" __global__ void slopes(const float* const predictor, const float* const weights, const float* const pull, const int people, const int chains, float* const residuals)
{
    const int person = blockIdx.x * blockDim.x + threadIdx.x, column = blockIdx.y;
    if (person >= people) return;
    const long long at = (long long)(column / chains) * people + person;
    float* const own = residuals + (long long)column * people + person;
    *own = (float)((double)weights[at] * ((double)predictor[at] - (double)*own) + (double)pull[at]);
}

// out [chunk][trait x chain][COVARIATES]: C'r. A thread a covariate.
extern "C" __global__ void covered(const float* const residuals, const float* const* const covariates, const int people, const int chains, const int columns, double* const out)
{
    const int covariate = blockIdx.x * blockDim.x + threadIdx.x, column = blockIdx.y, chunk = blockIdx.z;
    if (covariate >= COVARIATES) return;
    const float* const own = residuals + (long long)column * people;
    const float* const values = covariates[column / chains] + (long long)covariate * people;
    const int last = (chunk + 1) * CHUNK < people ? (chunk + 1) * CHUNK : people;
    double sum = 0.0;
    for (int person = chunk * CHUNK; person < last; ++person) sum += (double)values[person] * (double)own[person];
    out[((long long)chunk * columns + column) * COVARIATES + covariate] = sum;
}

// r = r - w C steps.
extern "C" __global__ void take_out(
    const double* const steps, const float* const* const covariates, const float* const weights, const int people, const int chains, float* const residuals)
{
    const int person = blockIdx.x * blockDim.x + threadIdx.x, column = blockIdx.y, trait = column / chains;
    if (person >= people) return;
    float* const own = residuals + (long long)column * people + person;
    *own = (float)((double)*own - (double)weights[(long long)trait * people + person] * line_of(steps + (long long)column * COVARIATES, covariates[trait], people, person));
}
