// Many traits' laws of the effects, from their numbers to every record and back: ``laws`` gives each record its chance to act and its log variance, ``slopes`` adds up the
// slopes of the log evidence in all numbers over stretches of the genome, from what draw.cu has summed for every record.
//
// A law has the NUMBERS numbers of its nodes, and for each of COLUMNS annotations one more in the log odds of acting and one more in the log variance. A record's
// slope in an annotation's number is the annotation times its slope in the log odds, or in the variances of the nodes that act and of those that don't together. The
// log odds' slope lacks the record's own chance to act until here. The effects themselves can stay unsummed: only these sums leave the card.
//
// A set is the chains that share a sum, one after the other. A stretch is cut into parts, whose sums tell how much the slopes vary along the genome. One thread adds up
// one number over one part in the records' order, in double precision, so the sums have the same bits every time.
//
// The first annotation is the frequency among a trait's own people, which has an address by trait. The others say the same of a record in every trait and are there once.
//
// ``laws``: one thread a record and law, 4 COLUMNS operations; bytes written: 8. ``slopes``: one block of TERMS threads a set and part. Bytes a group: 4 (NUMBERS + 1) for
// each record and column of the chains, read once into the card's cache, 4 a record and trait, and 4 (COLUMNS - 1) a record.
//
// Constants from the caller: LAWS (what draw sums before the slopes), NUMBERS (log odds of acting, log variance, log width, log small variance, and what comes after them), COLUMNS, PARTS.
// Shapes: frequencies [trait]: where its own are, [number]; others [number][COLUMNS - 1]; numbers [trait][TERMS]; bases [trait]: where its own are, [number], what of a
// log variance isn't learned, and for a record that isn't the trait's the log variance of no effect. Such a one leaves its chance to act as it was and no other slope, so its annotations are times 0. acting, log_scale [number][trait];
// laws [LAWS + NUMBERS][column][record of the group]; members [record of the group]: its number among all; borders [kind][piece][PARTS + 1]: the records of the
// group at which its parts begin and end, the same twice for a part that isn't there; kinds [trait]: whose borders are its own; stretches [piece]: its number among all; first [set + 1]: its first column;
// owner [column]: its trait; sums [set][stretch][PARTS][TERMS].

#define TERMS (NUMBERS + 2 * COLUMNS)
#if NUMBERS < 4
#error "the annotations' slopes are made of those in the log odds, the variance and the small variance"
#endif
#if COLUMNS < 1
#error "every trait has its frequency"
#endif

// A chance stays between 1e-12 and the last number below 1, as the sampler takes the logarithm of what is left of it.
extern "C" __global__ void laws(
    const float* const* const frequencies, const float* const others, const double* const numbers, const float* const* const bases,
    float* const acting, float* const log_scale, const long long records, const int traits)
{
    const long long place = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (place >= records * traits) return;
    const long long record = place / traits;
    const int trait = (int)(place % traits);
    const double* const own = numbers + (long long)trait * TERMS;
    double odds = own[0], scale = 0.0;
    for (int column = 0; column < COLUMNS; ++column) {
        const double value = (double)(column == 0 ? frequencies[trait][record] : others[record * (COLUMNS - 1) + column - 1]);
        odds += value * own[NUMBERS + column];
        scale += value * own[NUMBERS + COLUMNS + column];
    }
    acting[place] = fminf(fmaxf((float)(1.0 / (1.0 + exp(-odds))), 1e-12f), 0.99999994f);
    log_scale[place] = (float)((double)bases[trait][record] + scale);
}

extern "C" __global__ void slopes(
    const float* const laws, const int* const members, const int* const borders, const int* const stretches, const int* const first, const int* const owner,
    const int* const kinds, const float* const acting, const float* const* const frequencies, const float* const others,
    float* const sums, const int group, const int columns, const int traits, const int pieces, const int stretch_count, const int passes)
{
    const int set = blockIdx.x, piece = blockIdx.y / PARTS, part = blockIdx.y % PARTS, term = threadIdx.x;
    const int begin = first[set], end = first[set + 1], trait = owner[begin];
    const int* const border = borders + ((long long)kinds[trait] * pieces + piece) * (PARTS + 1) + part;
    const float* const frequency = frequencies[trait];
    // Which number's slopes this thread adds up, the second one that goes with it, and the annotation that they are times.
    const bool of_odds = term == 0 || (term >= NUMBERS && term < NUMBERS + COLUMNS), of_variance = term >= NUMBERS + COLUMNS;
    const int number = term < NUMBERS ? term : of_odds ? 0 : 1, column_of = term < NUMBERS ? -1 : (term - NUMBERS) % COLUMNS;
    const float *const own = laws + (long long)(LAWS + number) * columns * group, *const other = laws + (long long)(LAWS + 3) * columns * group;
    const double each = 1.0 / ((double)passes * (end - begin));
    double sum = 0.0;
    for (int record = border[0]; record < border[1]; ++record) {
        const long long at = members[record];
        const float value = column_of < 0 ? 1.0f : column_of == 0 ? frequency[at] : others[at * (COLUMNS - 1) + column_of - 1];
        if (value == 0.0f) continue;
        double slope = 0.0;
        for (int column = begin; column < end; ++column) {
            slope += (double)own[(long long)column * group + record];
            if (of_variance) slope += (double)other[(long long)column * group + record];
        }
        sum += (double)value * (slope * each - (of_odds ? (double)acting[at * traits + trait] : 0.0));
    }
    sums[(((long long)set * stretch_count + stretches[piece]) * PARTS + part) * TERMS + term] = (float)sum;
}
