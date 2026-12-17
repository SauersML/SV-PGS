// Genotypes as the host sends them (``shared_codes.Places``): 2 bits a person, and a byte more for each code that is no whole genotype.
//
// A record is [group][32] words of 16 people: person 512 g + 16 w + i at bit 2 i of word [g][w], as 0, 1 or 2 copies, or 3 for any other code. Those
// others stand in a list, a record's from ``first[record]`` on in the order of its people; ``ahead[record][group]`` counts the ones of the record's
// groups before. A warp takes a group, each thread a word. The signed codes are [record][person], four to a word; places past the end of a
// record mean nothing.
//
// Bytes for B records of N people with F others: ``unpack`` reads N B / 4 + F and writes N B.

// Bit 2 i of a word is set where its person i has another code.
__device__ __forceinline__ unsigned others_in(const unsigned word) { return word & (word >> 1) & 0x55555555u; }

// How many others the warp's threads before this one hold; ``count``, this thread's own, becomes the warp's.
__device__ __forceinline__ unsigned held_before(const int lane, unsigned* const count)
{
    unsigned before = 0;
    #pragma unroll
    for (int apart = 1; apart < 32; apart *= 2) {
        const unsigned beside = __shfl_xor_sync(0xFFFFFFFFu, *count, apart);
        if (lane & apart) before += beside;
        *count += beside;
    }
    return before;
}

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
