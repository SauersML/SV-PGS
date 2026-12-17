// What the kernels share that take a step's products X d off the residuals. COVARIATES comes from the caller.

// Of a column's new r, by runs of people: its largest |r|, its sum, the sum of w (X d)^2, and C'r.
#define PARTS (3 + COVARIATES)

// r = r - w ``line_of(person)`` for every ``apart``-th person from ``person`` on, up to ``last``, and those sums over them.
template <class Line>
__device__ __forceinline__ void take_off(
    const Line& line_of, int person, const int last, const int apart, const float* const weight, const float* const covariates, const int people,
    float* const residual, double* const part)
{
    #pragma unroll
    for (int i = 0; i < PARTS; ++i) part[i] = 0.0;
    for (; person < last; person += apart) {
        const float line = line_of(person), share = weight[person] * line;
        const float now = residual[person] - share;
        residual[person] = now;
        part[0] = fmax(part[0], fabs((double)now));
        part[1] += (double)now;
        part[2] += (double)share * (double)line;
        #pragma unroll
        for (int i = 0; i < COVARIATES; ++i) part[3 + i] += (double)covariates[(long long)i * people + person] * (double)now;
    }
}

// The sums of a block's 256 threads together, into ``kept``.
__device__ __forceinline__ void keep(double* const part, double (*const part_of)[PARTS], double* const kept)
{
    #pragma unroll
    for (int i = 0; i < PARTS; ++i) {
        #pragma unroll
        for (int apart = 16; apart > 0; apart /= 2) {
            const double other = __shfl_xor_sync(0xFFFFFFFFu, part[i], apart);
            part[i] = i ? part[i] + other : fmax(part[i], other);
        }
        if (threadIdx.x % 32 == 0) part_of[threadIdx.x / 32][i] = part[i];
    }
    __syncthreads();
    if (threadIdx.x < PARTS) {
        const int i = threadIdx.x;
        double sum = 0.0;
        for (int other = 0; other < 8; ++other) sum = i ? sum + part_of[other][i] : fmax(sum, part_of[other][i]);
        kept[i] = sum;
    }
    __syncthreads();
}

// The steps d of one column's records per code of theirs: the largest |d / scale|, and the centre, the sum of mean d / scale.
__device__ __forceinline__ float peak_of_steps(const double* const given, const float* const means, const float* const scales, const int records, double* const centre_of_all)
{
    __shared__ double centre_of[32];
    __shared__ float peak_of[32];
    double centre = 0.0;
    float peak = 0.0f;
    for (int record = threadIdx.x; record < records; record += blockDim.x) {
        const double share = given[record] / (double)scales[record];
        centre += share * (double)means[record];
        peak = fmaxf(peak, fabsf((float)share));
    }
    #pragma unroll
    for (int apart = 16; apart > 0; apart /= 2) {
        centre += __shfl_xor_sync(0xFFFFFFFFu, centre, apart);
        peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, apart));
    }
    if (threadIdx.x % 32 == 0) { centre_of[threadIdx.x / 32] = centre; peak_of[threadIdx.x / 32] = peak; }
    __syncthreads();
    centre = 0.0;
    for (int other = 0; other < blockDim.x / 32; ++other) { centre += centre_of[other]; peak = fmaxf(peak, peak_of[other]); }
    *centre_of_all = centre;
    return peak;
}
