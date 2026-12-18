// The host's own form of the genotypes (shared_codes.py), as it stands there, written into the tile of genotypes.cu [record][person], float16.
//
// A piece is a GROUP of records for whole blocks of PEOPLE. Most common records are in a run of up to RUN: a person has one of the block's few rows there, by a byte in ``near``, and a row is
// the places of its PARTS among the different rows of each part. Any other record has one code for everybody, or all codes as they are (``alone``). ``lists`` then says who has another code
// than that: a carrier of a rare record, or a dosage between two whole genotypes. So ``lists`` comes last.
//
// ``rows`` [record of the group] is the record's row in the tile, -1 where nobody asks for it, and ``ways`` how its codes become values (tile.h). A row is ``width`` people, whole words of
// 512; those past the ``counted`` ones get 0.
//
// Bytes for B records of N people: 2 B N out. In: N for each run of 32 records and 3 for each entry of the lists; the tables of rows are small and lie in a cache.

#include "tile.h"

#define PEOPLE 1024
#define GROUP 512
#define RUN 32
#define PART 8
#define PARTS (RUN / PART)
#define HEAD (2 + PARTS)  // of a run: where its rows and its tables begin, and each part's table from there on

// A block for each run and each block of people, a thread for four people.
extern "C" __global__ void runs(
    const unsigned char* const near, const unsigned short* const split, const unsigned short* const rows_of_block, const signed char* const table, const int* const heads,
    const int* const spot, const short* const slot, const short* const rows, const signed char* const ways, ushort4* const tile, const int blocks, const int width, const int counted, const int what)
{
    __shared__ unsigned long long parts_of[256];
    __shared__ unsigned short usual[RUN][3];
    __shared__ int target[RUN];
    const int block = blockIdx.x, run = blockIdx.y, thread = threadIdx.x, *const head = heads + run * HEAD, first = spot[run * (blocks + 1) + block];
    if (first + thread < spot[run * (blocks + 1) + block + 1]) parts_of[thread] = ((const unsigned long long*)split)[head[0] + rows_of_block[first + thread]];
    if (thread < RUN) {
        const int record = slot[run * RUN + thread];
        target[thread] = record < 0 ? -1 : rows[record];
        if (target[thread] >= 0)
            #pragma unroll
            for (int copies = 0; copies < 3; ++copies) usual[thread][copies] = value_of(127 * (copies - 1), ways[record], what);
    }
    __syncthreads();
    const int person = block * PEOPLE + 4 * thread, there = min(max(counted - person, 0), 4);
    if (person >= width) return;
    const unsigned four = ((const unsigned*)(near + (long long)run * width))[person / 4];
    unsigned long long parts[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) parts[i] = i < there ? parts_of[(four >> (8 * i)) & 0xFFu] : 0ull;
    #pragma unroll
    for (int part = 0; part < PARTS; ++part) {
        unsigned long long codes[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) codes[i] = ((const unsigned long long*)table)[head[1] + head[2 + part] + (int)((parts[i] >> (16 * part)) & 0xFFFFull)];
        #pragma unroll
        for (int at = 0; at < PART; ++at) {
            const int row = target[part * PART + at];
            if (row < 0) continue;
            unsigned short values[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int code = (int)(signed char)(codes[i] >> (8 * at));
                values[i] = i < there ? usual[part * PART + at][code < 0 ? 0 : code == 0 ? 1 : 2] : 0;
            }
            tile[((long long)row * width + person) / 4] = make_ushort4(values[0], values[1], values[2], values[3]);
        }
    }
}

// The records in no run: ``records`` [.][3] are each one's number in the group, its commonest code, and its line in ``plain`` or -1. A block for each and each 1,024 people.
extern "C" __global__ void alone(
    const int* const records, const signed char* const plain, const short* const rows, const signed char* const ways, ushort4* const tile, const int width, const int counted, const int what)
{
    const int *const own = records + 3 * blockIdx.y, row = rows[own[0]], way = ways[own[0]], person = blockIdx.x * PEOPLE + 4 * threadIdx.x;
    if (row < 0 || person >= width) return;
    const unsigned four = own[2] < 0 ? 0u : ((const unsigned*)(plain + (long long)own[2] * width))[person / 4];
    unsigned short values[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) values[i] = person + i < counted ? value_of(own[2] < 0 ? own[1] : (int)(signed char)(four >> (8 * i)), way, what) : 0;
    tile[((long long)row * width + person) / 4] = make_ushort4(values[0], values[1], values[2], values[3]);
}

// Who has another code: the entries (``people`` of the block, ``codes``) from ``begin`` [block] on, record after record, ``counts`` [block][record] of each. A block for each block of people.
extern "C" __global__ void lists(
    const unsigned short* const people, const signed char* const codes, const unsigned short* const counts, const int* const begin, const short* const rows, const signed char* const ways,
    unsigned short* const tile, const int width, const int what)
{
    __shared__ int ends[GROUP];
    const int block = blockIdx.x, thread = threadIdx.x, first = begin[block], count = begin[block + 1] - first;
    if (count == 0) return;
    int own[GROUP / 256];
    #pragma unroll
    for (int i = 0; i < GROUP / 256; ++i) ends[thread + 256 * i] = counts[(long long)block * GROUP + thread + 256 * i];
    __syncthreads();
    #pragma unroll
    for (int apart = 1; apart < GROUP; apart *= 2) {
        #pragma unroll
        for (int i = 0; i < GROUP / 256; ++i) {
            const int at = thread + 256 * i;
            own[i] = ends[at] + (at >= apart ? ends[at - apart] : 0);
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < GROUP / 256; ++i) ends[thread + 256 * i] = own[i];
        __syncthreads();
    }
    for (int entry = thread; entry < count; entry += 256) {
        int record = 0;  // the first whose end lies behind the entry
        #pragma unroll
        for (int step = GROUP / 2; step > 0; step /= 2)
            if (ends[record + step - 1] <= entry) record += step;
        if (rows[record] >= 0) tile[(long long)rows[record] * width + block * PEOPLE + people[first + entry]] = value_of((int)codes[first + entry], ways[record], what);
    }
}
