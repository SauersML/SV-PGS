// Genotypes as the host sends them (``packed_codes.Places``): 2 bits a person, and a byte more for each code that is no whole genotype.
//
// A record is [group][32] words of 16 people: person 512 g + 16 w + i at bit 2 i of word [g][w], as 0, 1 or 2 copies, or 3 for any other code. Those
// others stand in a list, a record's from ``first[record]`` on in the order of its people; ``ahead[record][group]`` counts the ones of the record's
// groups before. A warp takes a group, each thread a word.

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
