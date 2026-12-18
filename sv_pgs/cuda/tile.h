// What stands in the tile of genotypes.cu for a signed code: float16, exact but for a dosage's third and fourth powers.

__device__ __forceinline__ unsigned short half_of(const int value)  // exact for |value| <= 2048
{
    const unsigned bits = __float_as_uint((float)value);
    return value == 0 ? 0 : (unsigned short)(((bits >> 16) & 0x8000u) | (((bits & 0x7FFFFFFFu) >> 13) - 0x1C000u));
}

// ``value`` rounded to its own first 11 digits. ``upwards``, below 2^13, is added to the 13 digits that go: half of 2^13 rounds to the nearest.
#define NEAREST 0x1000u
__device__ __forceinline__ float first_digits(const float value, unsigned short* const place, const unsigned upwards = NEAREST)
{
    const unsigned bits = __float_as_uint(value) + upwards, size = bits & 0x7FFFFFFFu;
    const bool any = size >= 0x38800000u;  // float16's least normal number, 2^-14
    *place = any ? (unsigned short)(((bits >> 16) & 0x8000u) | ((size >> 13) - 0x1C000u)) : 0;
    return any ? __uint_as_float(bits & 0xFFFFE000u) : 0.0f;
}

// The values, their squares as the sum of two numbers that float16 holds exactly (of a whole genotype the first is all), or their third or fourth powers, those of a dosage rounded
// to float16.
#define VALUES 0
#define SQUARES 1
#define SQUARES_LOW 2
#define CUBES 3
#define FOURTHS 4

__device__ __forceinline__ unsigned short whole_of(const int value, const int what)
{
    const int square = value * value;
    return half_of(what == VALUES ? value : what == SQUARES ? square : what == CUBES ? square * value : what == FOURTHS ? square * square : 0);
}

__device__ __forceinline__ unsigned short dosage_of(const int code, const int what)
{
    if (what >= CUBES) {
        const float value = (float)code / 128.0f;
        unsigned short power;
        first_digits(what == CUBES ? value * value * value : value * value * value * value, &power);
        return power;
    }
    const int square = code * code, whole = what == VALUES ? code : what == SQUARES ? square >> 8 : square & 255;
    return whole == 0 ? 0 : half_of(whole) - ((what == VALUES ? 7u : what == SQUARES ? 6u : 14u) << 10);
}

// The value of a signed code in a record whose ``way`` is 4 (shift + 1), 2 more where it is negated and 1 more where one of its codes is no whole genotype.
__device__ __forceinline__ unsigned short value_of(const int code, const int way, const int what)
{
    const int sign = way & 2 ? -1 : 1, shift = (way >> 2) - 1;
    return way & 1 ? dosage_of(sign * code + 127 * shift, what) : whole_of(sign * (code / 127) + shift, what);
}
