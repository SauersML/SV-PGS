// A rare record's likelihood on a yes/no trait, summed over its own carriers and told in GROUPS groups of people: ``carriers.py`` on a card, for one record and trait in a thread. Its text has the reasons, for the
// numbers too.
//
// With p a carrier's chance, x the genotype and g the covariates' part of it, an effect of u loses K(u) = min over t of the sum over the carriers of f(p, u x - t g) + r(t), where
// f(p, v) = log(1 + p (e^v - 1)) - p v and r(t) = s (e^(a t) - 1 - a t) / a^2 is everybody else's.
//
// Operations a record and trait: 40 a cell each time that K is asked for, some 50 times, and 150 a knot and step of the fit. Bytes: 16 a cell each time.
#define FEW 10000  // up to so many carriers are asked themselves
#define RAREST 1e-6  // the least chance, and the least of its opposite
#define WIDTH 0.25f  // the cells of the log odds, from -16 to 16
#define SPAN 128
#define PARTS 16  // the cells of the genotypes from 0 to 2
#define ROOM (PARTS * SPAN)
#define CODES 128.0f  // a genotype in the tile times this is a whole number
#define ALONG_UNIT 68719476736.0f  // 2^36 and 2^40: in these units 10,000 carriers' sums are whole numbers of 64 bits, and don't depend on the order in which they are added
#define CHANCE_UNIT 1099511627776.0f
#define LEFT 1e-4  // the nats that the covariates' best place may still win where it counts as found
#define NATS 10.0  // a curve is fitted where the likelihood is at most this far below its best
#define FLAT 0.01  // so few carriers are left to become cases, or controls, where K counts as straight
#define KNOTS 24  // the effects at which K is asked for a fit
#define STEPS 60
#define WIDER 1.5  // how much longer each step is on the way to an end
#define HALVINGS 6
#define DAMPED 1e-3
#define EASED 4.0
#define STUCK 1e6
#define WON 1e-3
#define NEAR 0.003
#define STEEP 1.0
#define APART 0.3  // in log odds, how far apart two groups begin at least
#define FITTED (2 * GROUPS + 1)  // the logs of the groups' numbers of people, their log odds, and the log of the bend
#define TURNED 1.1920929e-7  // below this e^x - 1 - x is x^2 / 2 to single precision

// A record's room for one trait: ``places`` [3][ROOM][LANES] from the thread's own lane, empty (0) before and after. While carriers are added: how many, above 32 bits, with their sum of x; the sums of g; and
// those of p. Then the ``count`` occupied cells one after the other, from the lowest chance on, with the means, in two places each. s, a and the most that log K'' can change with t are everybody's.
struct Carriers { unsigned long long* places; int count; double square, turn, quick; };
struct Cell { float people, x, g, chance; };

struct Place { double value, slope, at, follows; };  // K at an effect, its slope, the best t and how fast it goes along

__device__ __forceinline__ Cell cell_of(const Carriers& own, const int cell)
{
    const float2 one = ((const float2*)own.places)[cell * LANES], other = ((const float2*)own.places)[(ROOM + cell) * LANES];
    return {one.x, one.y, other.x, other.y};
}

__device__ __forceinline__ void hold(const Carriers& own, const int cell, const Cell& held)
{
    ((float2*)own.places)[cell * LANES] = {held.people, held.x};
    ((float2*)own.places)[(ROOM + cell) * LANES] = {held.g, held.chance};
}

// One more carrier, of any card or chunk of people: genotype ``x`` from no allele and ``g``, both in the tile's units, and the ``chance``.
__device__ void seat(unsigned long long* const places, const float x, const float g, const float chance)
{
    const float p = fminf(fmaxf(chance, (float)RAREST), 1.0f - (float)RAREST), codes = x * CODES;
    const int bin = min(max((int)floorf(logf(p / (1.0f - p)) / WIDTH) + SPAN / 2, 0), SPAN - 1), part = min((int)((fabsf(codes) - 1.0f) * (PARTS / 254.0f)), PARTS - 1);
    unsigned long long* const own = places + (bin * PARTS + part) * LANES;
    atomicAdd(own, (1ULL << 32) + (unsigned long long)(long long)(int)codes);
    atomicAdd(own + ROOM * LANES, (unsigned long long)__float2ll_rn(g * ALONG_UNIT));
    atomicAdd(own + 2 * ROOM * LANES, (unsigned long long)__float2ll_rn(p * CHANCE_UNIT));
}

// The occupied cells one after the other, in standard errors of ``root`` units. A cell goes to its own place or an earlier one, which is empty by then.
__device__ void gather(Carriers* const own, const double root)
{
    own->count = 0;
    for (int at = 0, bin = -1, begins = 0; at < ROOM; ++at) {
        unsigned long long* const place = own->places + at * LANES;
        if (*place == 0ULL) continue;
        const int codes = (int)(unsigned)(*place & 0xFFFFFFFFULL), people = (int)((long long)(*place - (unsigned long long)(long long)codes) >> 32);
        const double along = (double)(long long)place[ROOM * LANES] / ALONG_UNIT, chance = (double)(long long)place[2 * ROOM * LANES] / CHANCE_UNIT;
        const Cell held = {(float)people, (float)(codes / (double)CODES / people / root), (float)(along / people / root), (float)(chance / people)};
        *place = place[ROOM * LANES] = place[2 * ROOM * LANES] = 0ULL;
        if (at / PARTS != bin) {
            bin = at / PARTS;
            begins = own->count;
        }
        int to = own->count++;
        for (; to > begins && cell_of(*own, to - 1).chance > held.chance; --to) hold(*own, to, cell_of(*own, to - 1));
        hold(*own, to, held);
    }
}

__device__ void leave(const Carriers& own)
{
    for (int cell = 0; cell < own.count; ++cell) own.places[cell * LANES] = own.places[(ROOM + cell) * LANES] = 0ULL;
}

// ``_lost``: from ``t`` on by Newton's steps, each shortened so that it goes down. They also end where something is no number.
__device__ Place lost_at(const double u, double t, const Carriers& own)
{
    while (true) {
        const float far = (float)u, back = (float)t;
        float sum = 0.0f, first = 0.0f, by_place = 0.0f, mixed = 0.0f, bent = 0.0f;
        for (int cell = 0; cell < own.count; ++cell) {
            const Cell at = cell_of(own, cell);
            const float v = far * at.x - back * at.g, within = v < WIDEST ? v : WIDEST, risen = expm1f(within), part = at.chance * risen;
            const float now = at.chance * (1.0f + risen) / (1.0f + part), moved = at.people * (now - at.chance), steep = at.people * now * (1.0f - now);
            sum += at.people * ((log1pf(part) + (v - within)) - at.chance * v);
            first += moved * at.x;
            by_place -= moved * at.g;
            mixed -= steep * at.x * at.g;
            bent += steep * at.g * at.g;
        }
        double value = sum, second = by_place, stiff = bent;
        if (own.square > 0.0) {
            const double turned = own.turn * t, rise = expm1(turned);
            value += own.square * (fabs(turned) > TURNED ? (rise - turned) / (own.turn * own.turn) : 0.5 * t * t);
            second += own.square * (turned != 0.0 ? rise / own.turn : t);
            stiff += own.square * (1.0 + rise);
        }
        if (!(stiff > 0.0)) return {value, first, t, 0.0};
        const double step = second / stiff;
        if (!(0.5 * step * second > LEFT)) return {value - 0.5 * step * second, first - step * mixed, t - step, -mixed / stiff};
        const double length = own.quick * fabs(step);
        t -= step * log1p(length) / length;
    }
}

// ``_end``: how far an effect goes this ``way`` until the likelihood is NATS below its best, or K straight.
__device__ double end_of(const double way, const double pull, const Carriers& own, const double usual, const double most)
{
    double u = 0.0, best = 0.0, low = 0.0, step = 0.5 / usual;
    Place there = {0.0, 0.0, 0.0, 0.0};
    while (true) {
        u += way * step;
        there = lost_at(u, there.at + way * step * there.follows, own);
        const double height = pull * u - there.value;
        best = fmax(best, height);
        if (!(height >= best - NATS)) break;
        if (most - way * there.slope < FLAT * usual) return fabs(u);
        low = fabs(u);
        step *= WIDER;
    }
    double high = fabs(u);
    for (int half = 0; half < HALVINGS; ++half) {
        const double middle = way * 0.5 * (low + high);
        there = lost_at(middle, there.at + (middle - u) * there.follows, own);
        u = middle;
        const double height = pull * middle - there.value;
        best = fmax(best, height);
        (height < best - NATS ? high : low) = fabs(middle);
    }
    return high;
}

__device__ __forceinline__ double chance_at(const double odds) { return 1.0 / (1.0 + exp(-odds)); }

// ``_told``: the squares of how far three groups are from the ``values`` at the ``places``, and of how much steeper they end than ``falls`` below zero and ``rises`` above; with J'J and J'left for the next step.
__device__ double told(const double* const theta, const float* const places, const float* const values, const double falls, const double rises, double* const squares, double* const lean)
{
    const float bend = (float)exp(theta[2 * GROUPS]);
    double total = 0.0, people[GROUPS], shares[GROUPS];
    for (int group = 0; group < GROUPS; ++group) {
        people[group] = exp(theta[group]);
        shares[group] = chance_at(theta[GROUPS + group]);
    }
    for (int at = 0; at < FITTED * FITTED; ++at) squares[at] = 0.0;
    for (int a = 0; a < FITTED; ++a) lean[a] = 0.0;
    for (int knot = 0; knot < KNOTS + 2; ++knot) {
        float rates[FITTED], left;
        if (knot < KNOTS) {
            const float v = bend * places[knot], within = v < WIDEST ? v : WIDEST, risen = expm1f(within);
            left = -values[knot];
            rates[2 * GROUPS] = 0.0f;
            #pragma unroll
            for (int group = 0; group < GROUPS; ++group) {
                const float size = (float)people[group], chance = (float)shares[group], inside = chance * (1.0f - chance), part = chance * risen;
                const float value = size * ((log1pf(part) + (v - within)) - chance * v), moved = size * inside * risen / (1.0f + part);
                left += value;
                rates[group] = value;
                rates[GROUPS + group] = moved - size * inside * v;
                rates[2 * GROUPS] += moved * v;
            }
        } else {
            const bool above = knot > KNOTS;
            const double most = above ? rises : falls;
            double steep = 0.0;
            for (int group = 0; group < GROUPS; ++group) steep += bend * people[group] * (above ? 1.0 - shares[group] : shares[group]);
            const double over = steep > most ? STEEP / steep : 0.0;
            for (int group = 0; group < GROUPS; ++group) {
                rates[group] = (float)(over * bend * people[group] * (above ? 1.0 - shares[group] : shares[group]));
                rates[GROUPS + group] = rates[group] * (float)(above ? -shares[group] : 1.0 - shares[group]);
            }
            left = (float)(STEEP * fmax(log(steep / most), 0.0));
            rates[2 * GROUPS] = (float)(over * steep);
        }
        total += (double)left * left;
        for (int a = 0; a < FITTED; ++a) {
            lean[a] += (double)rates[a] * left;
            for (int b = 0; b <= a; ++b) squares[a * FITTED + b] += (double)rates[a] * rates[b];
        }
    }
    return total;
}

// The step of the damped squares, by Cholesky's factor: with its damping the matrix is positive.
__device__ void solved(const double* const squares, const double* const lean, const double damped, double* const step)
{
    double lower[FITTED * FITTED];
    for (int a = 0; a < FITTED; ++a) {
        double own = lean[a];
        for (int b = 0; b <= a; ++b) {
            double left = squares[a * FITTED + b];
            if (a == b) left += damped * left + 1.1754944e-38;
            for (int c = 0; c < b; ++c) left -= lower[a * FITTED + c] * lower[b * FITTED + c];
            lower[a * FITTED + b] = a == b ? sqrt(left) : left / lower[b * FITTED + b];
            if (b < a) own -= lower[a * FITTED + b] * step[b];
        }
        step[a] = own / lower[a * FITTED + a];
    }
    for (int a = FITTED - 1; a >= 0; --a) {
        for (int c = a + 1; c < FITTED; ++c) step[a] -= lower[c * FITTED + a] * step[c];
        step[a] /= lower[a * FITTED + a];
    }
}

// ``_fitted``: the least squares of ``told`` by Levenberg's damped steps. A step that is no number lessens nothing, so it ends too.
__device__ void fitted(const float* const places, const float* const values, const double falls, const double rises, double* const theta)
{
    double both[2][FITTED * FITTED], leans[2][FITTED], damped = DAMPED;
    int held = 0;
    double total = told(theta, places, values, falls, rises, both[held], leans[held]);
    const double widest = log(1.0 / RAREST - 1.0);
    for (int turn = 0; turn < STEPS; ++turn) {
        double step[FITTED], tried[FITTED], longest = 0.0;
        solved(both[held], leans[held], damped, step);
        for (int a = 0; a < FITTED; ++a) longest = fmax(longest, fabs(step[a]));
        // No size or chance changes by more than e^2 at once.
        for (int a = 0; a < FITTED; ++a) tried[a] = theta[a] - step[a] * fmin(1.0, 2.0 / longest);
        for (int a = GROUPS; a < 2 * GROUPS; ++a) tried[a] = fmin(fmax(tried[a], -widest), widest);
        const double now = told(tried, places, values, falls, rises, both[1 - held], leans[1 - held]);
        if (now < total) {
            const double gained = total - now;
            total = now;
            damped /= EASED;
            for (int a = 0; a < FITTED; ++a) theta[a] = tried[a];
            held = 1 - held;
            if ((gained < WON * total && damped < DAMPED) || total < NEAR * NEAR * (KNOTS + 2)) return;
        } else if ((damped *= EASED) > STUCK) return;
    }
}

// ``_leant``: the groups' curvature for a bend of 1, their log odds ``moved`` together; ``leant`` is their third derivative over it.
__device__ double weight_of(const double* const theta, const double moved, double* const leant)
{
    double weight = 0.0, sum = 0.0;
    for (int group = 0; group < GROUPS; ++group) {
        const double chance = fmin(fmax(chance_at(theta[GROUPS + group] + moved), RAREST), 1.0 - RAREST), inside = exp(theta[group]) * chance * (1.0 - chance);
        weight += inside;
        sum += inside * (1.0 - 2.0 * chance);
    }
    *leant = sum / weight;
    return weight;
}

// ``_begun``: where a fit begins, groups by the carriers' own chances, moved together until K's second and third derivative are theirs.
__device__ void begun(const Carriers& own, double usual, const double curved, const double level, double* const theta)
{
    const double from[GROUPS][2] = {{0.17, 0.35}, {0.5, 0.5}, {0.95, 0.15}}, widest = log(1.0 / RAREST - 1.0);  // the part of the carriers with a lower chance, and the part that the group stands for
    double people = 0.0, before = 0.0, leant;
    for (int cell = 0; cell < own.count; ++cell) people += cell_of(own, cell).people;
    for (int cell = 0, group = 0; cell < own.count && group < GROUPS; ++cell) {
        before += cell_of(own, cell).people;
        for (; group < GROUPS && before >= from[group][0] * people; ++group) {
            const double chance = cell_of(own, cell).chance;
            theta[group] = log(from[group][1]);
            theta[GROUPS + group] = log(chance) - log1p(-chance);
            if (group > 0) theta[GROUPS + group] = fmax(theta[GROUPS + group], theta[GROUPS + group - 1] + APART);
        }
    }
    double weight = weight_of(theta, 0.0, &leant);
    if (level > leant && leant > 0.0) usual *= level / leant;  // people with two alleles lean more than the mean carrier
    else {
        double low = -2.0 * widest, high = 2.0 * widest;
        while (high - low > APART * APART) {
            const double middle = 0.5 * (low + high);
            weight_of(theta, middle, &leant);
            (leant > level ? low : high) = middle;
        }
        for (int group = 0; group < GROUPS; ++group) theta[GROUPS + group] = fmin(fmax(theta[GROUPS + group] + low, -widest), widest);
        weight = weight_of(theta, 0.0, &leant);
    }
    for (int group = 0; group < GROUPS; ++group) theta[group] += log(curved / (weight * usual * usual));
    theta[2 * GROUPS] = log(usual);
}

// ``curve_of`` there: the curve of a record with these carriers and this ``pull``, in standard errors. ``cube``: the sum of w (1 - 2 p) g^3 over everybody else.
__device__ void fit_of(const double pull, Carriers own, const double cube, Curve<double>* const curve)
{
    double weight = 0.0, usual = 0.0, rises = 0.0, falls = 0.0, curved = own.square, lean = -cube;
    own.quick = 0.0;
    for (int cell = 0; cell < own.count; ++cell) {
        const Cell at = cell_of(own, cell);
        const double people = at.people, chance = at.chance, x = fabs((double)at.x), beside = (double)at.x - (double)at.g, spread = people * chance * (1.0 - chance), inside = spread * x * x;
        const double part = spread * beside * beside;
        weight += inside;
        usual += inside * x;
        own.quick = fmax(own.quick, fabs((double)at.g));
        rises += people * x * (1.0 - chance);
        falls += people * x * chance;
        curved += part;
        lean += part * (1.0 - 2.0 * chance) * beside;
    }
    usual /= weight;
    own.turn = own.square > 0.0 ? -cube / own.square : 0.0;
    own.quick = fmax(own.quick, fabs(own.turn));
    const double sign = cell_of(own, 0).x > 0.0f ? 1.0 : -1.0, below = end_of(-1.0, pull, own, usual, sign > 0.0 ? falls : rises), above = end_of(1.0, pull, own, usual, sign > 0.0 ? rises : falls);
    float places[KNOTS], values[KNOTS];
    // From no effect outwards, on each side, so that the covariates' place is near the last one's.
    int first = 0;
    while (first < KNOTS && -below + (below + above) * first / (KNOTS - 1) < 0.0) ++first;
    for (int way = 1; way >= -1; way -= 2) {
        Place there = {0.0, 0.0, 0.0, 0.0};
        double before = 0.0;
        for (int knot = way > 0 ? first : first - 1; knot >= 0 && knot < KNOTS; knot += way) {
            const double u = -below + (below + above) * knot / (KNOTS - 1);
            there = lost_at(u, there.at + (u - before) * there.follows, own);
            places[knot] = (float)(sign * u);
            values[knot] = (float)there.value;
            before = u;
        }
    }
    double theta[FITTED], most = 0.0;
    begun(own, usual, curved, sign * lean / (curved * usual), theta);
    fitted(places, values, falls, rises, theta);
    const double bend = exp(theta[2 * GROUPS]);
    curve->pull = pull;
    curve->bend = sign * bend;
    for (int group = 0; group < GROUPS; ++group) {
        curve->share[group] = chance_at(theta[GROUPS + group]);
        curve->size[group] = exp(theta[group]);
        most += curve->size[group] * bend * ((pull > 0.0) == (sign > 0.0) ? 1.0 - curve->share[group] : curve->share[group]);
    }
    // Where all carriers are cases the likelihood is flat far out. Rounding must not let it rise for ever.
    if (fabs(pull) > most)
        for (int group = 0; group < GROUPS; ++group) curve->size[group] *= fabs(pull) / most;
}
