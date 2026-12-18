// Packed genotypes (packed.h) as signed codes [record][person], four to a word; places past the end of a record mean nothing. And the sum of each
// record's signed codes.
//
// Bytes for B records of N people with F others: ``unpack`` reads N B / 4 + F and writes N B, ``sums`` reads the same and writes 8 B.

#include "packed.h"

extern "C" __global__ void unpack(
    const unsigned* const words, const unsigned* const ahead, const long long* const first, const signed char* const others, const int* const rows, unsigned* const codes,
    const long long count, const int row_words, const int row_fours)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count) return;
    const long long record = at / row_words, row = rows[record];
    if (row < 0) return;  // the whole warp: its people are all of one record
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
        if (4 * place + k < row_fours) codes[row * row_fours + 4 * place + k] = four;
    }
}

// A block a record. Every code is added as its distance from no copy, which the places past the last person have.
extern "C" __global__ void sums(
    const unsigned* const words, const long long* const first, const signed char* const others, long long* const sums, const long long row_words,
    const long long people)
{
    __shared__ unsigned long long whole;
    const long long record = blockIdx.x;
    unsigned long long own = 0;
    for (long long at = threadIdx.x; at < row_words; at += blockDim.x) {
        const unsigned word = words[record * row_words + at], copies = word & ~(others_in(word) * 3u);
        own += 127 * __popc(copies & 0x55555555u) + 254 * __popc(copies & 0xAAAAAAAAu);
    }
    for (long long at = first[record] + threadIdx.x; at < first[record + 1]; at += blockDim.x) own += others[at] + 127;
    if (threadIdx.x == 0) whole = 0;
    __syncthreads();
    atomicAdd(&whole, own);
    __syncthreads();
    if (threadIdx.x == 0) sums[record] = (long long)whole - 127 * people;
}
