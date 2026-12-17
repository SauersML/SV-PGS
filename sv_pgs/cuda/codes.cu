// Packed genotypes (packed.h) as signed codes [record][person], four to a word; places past the end of a record mean nothing.
//
// Bytes for B records of N people with F others: ``unpack`` reads N B / 4 + F and writes N B.

#include "packed.h"

extern "C" __global__ void unpack(
    const unsigned* const words, const unsigned* const ahead, const long long* const first, const signed char* const others, unsigned* const codes,
    const long long count, const int row_words, const int row_fours)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count) return;
    const long long record = at / row_words;
    const int place = (int)(at - record * row_words);
    const unsigned word = words[at];
    unsigned held = __popc(others_in(word));
    const signed char* from = others + first[record] + ahead[at / 32] + held_before(threadIdx.x & 31, &held);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned copies = (word >> (8 * k)) & 0xFFu;  // four people's, spread to a byte each
        copies = (copies | copies << 12) & 0x000F000Fu;
        copies = (copies | copies << 6) & 0x03030303u;
        const unsigned one = copies & 0x01010101u, two = (copies >> 1) & 0x01010101u;
        unsigned four = two * 127u + (0x01010101u & ~(one | two)) * 129u;  // 129 is -127 in a byte
        for (unsigned left = one & two; left; left &= left - 1) {
            const int bit = __ffs(left) - 1;
            four = (four & ~(0xFFu << bit)) | (unsigned)(unsigned char)*from++ << bit;
        }
        if (4 * place + k < row_fours) codes[record * row_fours + 4 * place + k] = four;
    }
}
