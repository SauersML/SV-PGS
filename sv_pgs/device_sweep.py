"""The mean-field coordinate-ascent sweep of the streamed full-data route, on CUDA devices or on the host's cores
(``host_sweep.CpuPanelKernels``).

Coordinate ascent (``mean_field``) updates each q_j in order from c_j = x_j' r, then moves the residual r by x_j dm_j: two
passes over the n samples per coordinate. ``PanelSweeps`` runs these updates in the same order, a panel of ``PANEL`` columns
at a time. For a panel with projected columns Xp_P = (I - H) M X_P (M the root weights: the training
mask, or a binary model's sqrt(omega); H the covariate projector):

  c_P = X_P' M r          (r already lies in the projected space, so Xp_P' r = X_P' M r);
  within the panel, member j's update reads c_j and then c_i -= (Xp_P' Xp_P)_ij dm_j for the panel's members,
  which is exactly x_i' r after x_j dm_j has left it (``panel_chain``);
  r -= Xp_P dm_P.

The columns are never formed in float64: the products read the int8 codes where each block's device holds them. On a device one launch
per panel (``panel_step``) moves the residual by the previous panel's steps, forms this panel's c_P from the moved residual
in the same pass, and one of its blocks per model runs the panel's members, a lattice node on each thread. A sweep is a
chain, each member's update reading the members before it, so its time is that chain's latency, not the codes' bandwidth:
whatever does not feed the next member is formed outside it, over a whole piece at once (``node_terms`` before,
``node_moments`` after). The models of a round are independent problems, each with its own residual, mask, sites, noise
and prior, so batching them changes no model's arithmetic: one model's sweep is the same to the bit whichever others share
its launches.

A panel's correlation depends on neither the prior nor the noise, so it is formed once per fit, and for a binary model again where
its weights have left their proportions (``PanelGrams.lead``). The panel's Gram is that correlation scaled to the columns' present
norms. It leads the steps within the panel only, while the residual moves by the columns themselves, so the fixed point is the
weights' own. Every
quantity is float64 and the arithmetic is the host kernel's: the node terms with their overflow limits
(``scale_mixture_ep._kernel_terms``), Var = E_w[c] + Var_w(h c), the third and fourth central moments, and the KL pieces
the ELBO needs.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from sv_pgs.compute_budget import _cupy_device_context
from sv_pgs.device_plan import _current_device, moved
from sv_pgs.gpu_guard import traced
from sv_pgs.host_kernels import launch
from sv_pgs.mean_field import tilted_laws
from sv_pgs.memory_broker import device_pool, to_host

PANEL = 32
"""Columns per panel: the CUDA warp width. Each lane holds one member's c_j, and a member's reaches the others in a shuffle."""
PIECE_COLUMNS = 3
"""Per member: its KL term, ||x_j||^2 v_j, and the KL term's pieces' sizes (the ELBO and its rounding bound)."""
MOMENTS = ("mean", "variance", "shift", "third", "fourth")
"""A member's state a sweep moves."""
MAX_THREADS = 1024
"""CUDA's maximum threads per block."""

_SOURCE = r"""
#define FULL_MASK 0xffffffffu

// Each (member, model, node)'s terms that do not depend on the member's cavity shift h, for every member of a piece: the
// conditional variance c = 1 / (1 / v + omega) and the log weight's base log pi - log(1 + v omega) / 2, or their overflow
// limits. Rows ``first`` to ``first + width`` of the device's layout, written as [member][model][node].
extern "C" __global__ void node_terms(
    const double* __restrict__ log_scale, const double* __restrict__ squares, const long long* __restrict__ class_index,
    const double* __restrict__ log_density, const double* __restrict__ grid, const double* __restrict__ noise,
    const long long first, const int width, const int models, const int node_count, const int class_count,
    double* __restrict__ conditional, double* __restrict__ base)
{
    const long long total = (long long)width * models * node_count;
    for (long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x; index < total; index += (long long)gridDim.x * blockDim.x) {
        const int node = (int)(index % node_count);
        const long long rest = index / node_count;
        const int model = (int)(rest % models);
        const long long member = first + rest / models;
        const long long at = member * models + model;
        const double omega = squares[at] / noise[model];
        const long long of_density = ((long long)model * class_count + class_index[member]) * node_count + node;
        const double log_variance_node = log_scale[at] + grid[of_density];
        const double variance_node = exp(log_variance_node);
        const double ratio = variance_node * omega;
        const double density = log_density[of_density];
        if (isinf(ratio)) {
            conditional[index] = 1.0 / omega;
            base[index] = density - 0.5 * (log_variance_node + log(omega));
        } else {
            conditional[index] = variance_node > 0.0 ? 1.0 / (1.0 / variance_node + omega) : 0.0;
            base[index] = density - 0.5 * log1p(ratio);
        }
    }
}

// One (member, model)'s nodes lie one a thread over a team: the TEAM_WARPS warps from the block's first.
#define TEAM (PANEL * TEAM_WARPS)

struct Sum { __device__ __forceinline__ double operator()(const double a, const double b) const { return a + b; } };
struct Max { __device__ __forceinline__ double operator()(const double a, const double b) const { return fmax(a, b); } };

// Each of ``values`` reduced over the team, the same bits on every thread: by shuffles within a warp, then over the warps in
// order through ``slots`` (COUNT * TEAM_WARPS shared doubles, which no thread reads again after the team's next barrier).
template <int COUNT, class Reduce>
__device__ __forceinline__ void over_team(double (&values)[COUNT], double* slots, const Reduce reduce)
{
    for (int offset = PANEL / 2; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int i = 0; i < COUNT; ++i) values[i] = reduce(values[i], __shfl_xor_sync(FULL_MASK, values[i], offset));
    }
    if (TEAM_WARPS == 1) return;
    if (threadIdx.x % PANEL == 0)
        for (int i = 0; i < COUNT; ++i) slots[i * TEAM_WARPS + threadIdx.x / PANEL] = values[i];
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < COUNT; ++i) {
        values[i] = slots[i * TEAM_WARPS];
        #pragma unroll
        for (int warp = 1; warp < TEAM_WARPS; ++warp) values[i] = reduce(values[i], slots[i * TEAM_WARPS + warp]);
    }
}

// This thread's node's weight exp(base + h^2 c / 2 - peak), ``peak`` the largest exponent over the team (0 past the nodes).
__device__ __forceinline__ double tilted_weight(const double h, const double conditional, const double base, const bool node, double* slots, double* peak)
{
    double largest[1] = {node ? base + 0.5 * h * h * conditional : __longlong_as_double(0xfff0000000000000ULL)};  // -inf: NVRTC has no INFINITY
    const double exponent = largest[0];
    over_team(largest, slots, Max());
    *peak = largest[0];
    return node ? exp(exponent - largest[0]) : 0.0;
}

// One model's panel on a team, its members in order, c_j on lane j of every warp. Member arrays are [member][model], from the
// panel's first member and this model; the node terms [member][model][node] likewise. Each member's operands are loaded
// while the member before it runs, so the chain never waits on memory.
__device__ __forceinline__ void panel_chain(
    double c, const int width, const int models, const double noise, const double* __restrict__ gram, const int gram_lead,
    const double* __restrict__ conditional, const double* __restrict__ base, const int node_count,
    const double* __restrict__ squares, double* mean, double* shift, double* steps, double (*slots)[2 * TEAM_WARPS])
{
    const int lane = threadIdx.x % PANEL;
    const long long stride = (long long)models * node_count;
    const bool node = threadIdx.x < node_count;
    const double inverse_noise = 1.0 / noise;
    double next_conditional = 0.0, next_base = 0.0, next_square = 0.0, next_mean = 0.0, next_gram = 0.0;
    for (int member = -1; member < width; ++member) {
        const double held = next_conditional, log_weight = next_base, square = next_square, old_mean = next_mean, gram_entry = next_gram;
        if (member + 1 < width) {
            if (node) {
                next_conditional = conditional[(member + 1) * stride + threadIdx.x];
                next_base = base[(member + 1) * stride + threadIdx.x];
            }
            next_square = squares[(member + 1) * models];
            next_mean = mean[(member + 1) * models];
            if (lane < width) next_gram = gram[(long long)lane * gram_lead + member + 1];
        }
        if (member < 0) continue;
        const double h = (__shfl_sync(FULL_MASK, c, member) + square * old_mean) * inverse_noise;
        double peak;
        const double weight = tilted_weight(h, held, log_weight, node, slots[0], &peak);
        double sums[2] = {weight, weight * held};
        over_team(sums, slots[1], Sum());
        const double new_mean = h * (sums[1] / sums[0]);
        const double step = new_mean - old_mean;
        if (threadIdx.x == 0) {
            mean[member * models] = new_mean;
            shift[member * models] = h;
            steps[member] = step;
        }
        // x_i' r after x_member dm has left r, for the panel's other members
        if (lane < width) c -= gram_entry * step;
    }
}

// Each (member, model)'s variance, third and fourth central moments and ELBO pieces from the shift and mean its chain left, a
// block each, for every member of a piece.
extern "C" __global__ void node_moments(
    const double* __restrict__ conditional, const double* __restrict__ base, const double* __restrict__ squares, const double* __restrict__ noise,
    const long long first, const int models, const int node_count, const double* __restrict__ mean, const double* __restrict__ shift,
    double* __restrict__ variance, double* __restrict__ third, double* __restrict__ fourth, double* __restrict__ pieces)
{
    __shared__ double slots[2][4 * TEAM_WARPS];
    const bool node = threadIdx.x < node_count;
    const long long at = first * models + blockIdx.x, own = (long long)blockIdx.x * node_count + threadIdx.x;
    const double held = node ? conditional[own] : 0.0;
    const double h = shift[at], member_mean = mean[at];
    double peak;
    const double weight = tilted_weight(h, held, node ? base[own] : 0.0, node, slots[0], &peak);
    const double distance = h * held - member_mean;
    const double square = distance * distance;
    double sums[4] = {
        weight, weight * (held + square), weight * (square * distance + 3.0 * held * distance),
        weight * (square * square + 6.0 * held * square + 3.0 * held * held),
    };
    over_team(sums, slots[1], Sum());
    if (threadIdx.x) return;
    const double second = sums[1] / sums[0];
    variance[at] = second;
    third[at] = sums[2] / sums[0];
    fourth[at] = sums[3] / sums[0];
    const double log_normalizer = peak + log(sums[0]);
    const double pull = h * member_mean;
    const double shrink = 0.5 * (squares[at] / noise[blockIdx.x % models]) * (member_mean * member_mean + second);
    pieces[3 * at] = pull - shrink - log_normalizer;
    pieces[3 * at + 1] = squares[at] * second;
    pieces[3 * at + 2] = fabs(pull) + shrink + fabs(log_normalizer);
}

// One model's panel whose c_P and Gram (``gram_lead`` apart) are at hand (``gram_space``'s band).
extern "C" __global__ void given_panel(
    const double* __restrict__ projection, const double* __restrict__ gram, const int gram_lead, const int width, const double noise,
    const double* __restrict__ conditional, const double* __restrict__ base, const int node_count, const double* __restrict__ squares,
    double* mean, double* shift, double* steps)
{
    __shared__ double slots[2][2 * TEAM_WARPS];
    const int lane = threadIdx.x % PANEL;
    panel_chain(lane < width ? projection[lane] : 0.0, width, 1, noise, gram, gram_lead, conditional, base, node_count, squares, mean, shift, steps, slots);
}

// One panel of every model's sweep, one sample per thread:
//   1. the residual's move by the previous panel's steps s (``applied``, ``applied_width`` members, 0 for none):
//      r -= M X s - M C u, u = A s, each member's term a_j (c_ij - mu_j) with a_j = s_j dm_j / sigma_j
//      formed once per block (one division per member, not one per sample and member);
//   2. this panel's partial sums over the block's samples (``projected``, ``projected_width`` members, 0 for none):
//      lane j of each warp sums member j's codes against its warp's PANEL weighted residuals M r, the warps' sums
//      added in order, with the sum of the weights beside them; each warp first copies the panel's codes at its
//      samples to shared memory, one coalesced row per member, read there by every model (lane j reading member j's
//      row from the codes themselves touches 32 rows at once, 32 sectors per load, again for each model);
//   3. the last blocks to arrive with their partial sums, one a chain, wait until all have (``arrived`` since the counter
//      was zero); each completes its models' c_j = s_j (sum_i c_ji w_i - mu_j sum_i w_i) / sigma_j and runs the panel's
//      members (``panel_chain``), writing the steps and u = A s for the next launch. A waiting block keeps its place on
//      the device, so the chains are at most the ``multiprocessors``: each holds a block, and while a block has yet to
//      arrive fewer wait than there are places, so it gets one. That needs the device to run one such launch at a time:
//      a sweep makes all of them on one stream.
// Members are positions in the device's layout: ``rows`` their code rows in the tile, ``signs`` their tie signs;
// member arrays are [position][model] and sample arrays [model][sample].
extern "C" __global__ void panel_step(
    const signed char* __restrict__ codes, const long long stride, const double* __restrict__ code_means,
    const double* __restrict__ code_scales, const long long* __restrict__ rows, const double* __restrict__ signs,
    const long long applied, const int applied_width, const long long projected, const int projected_width,
    const double* __restrict__ covariates, const int covariate_count, const double* __restrict__ masks,
    double* residuals, const int models, const int sample_count, double* steps, double* covariate_steps,
    double* partials, double* partial_totals, unsigned int* counter, const unsigned int arrived,
    const double* __restrict__ conditional, const double* __restrict__ base, const long long node_first, const int node_count,
    const double* __restrict__ squares, const double* __restrict__ noise, const double* __restrict__ grams,
    const double* __restrict__ couplings, const long long panel, double* mean, double* shift, const int multiprocessors)
{
    extern __shared__ double shared[];
    __shared__ int turn;
    __shared__ double slots[2][2 * TEAM_WARPS];
    __shared__ long long applied_rows[PANEL];
    __shared__ long long projected_rows[PANEL];
    const int threads = blockDim.x;
    const int warps = threads / PANEL;
    double* weighted = shared;
    double* member_sums = shared + threads;
    double* weight_sums = member_sums + warps * PANEL;
    double* scaled_steps = weight_sums + warps;
    double* centers = scaled_steps + 2 * PANEL;
    const int lane = threadIdx.x % PANEL;
    const int warp = threadIdx.x / PANEL;
    // the warp's tile: member j's codes at the warp's samples in row j, PANEL + 1 bytes apart (lane j's reads along
    // its row then fall in 32 different banks)
    signed char* tile = (signed char*)(centers + 2 * PANEL) + warp * PANEL * (PANEL + 1);
    const int block_first = blockIdx.x * threads;
    const int sample = block_first + threadIdx.x;
    const int covered = min(threads, sample_count - block_first);
    for (int j = threadIdx.x; j < applied_width; j += threads) applied_rows[j] = rows[applied + j];
    for (int j = threadIdx.x; j < projected_width; j += threads) projected_rows[j] = rows[projected + j];
    __syncthreads();
    if (projected_width > 0) {
        for (int j = 0; j < PANEL; ++j)
            tile[j * (PANEL + 1) + lane] = j < projected_width && sample < sample_count ? codes[projected_rows[j] * stride + sample] : 0;
        __syncwarp();
    }
    for (int model = 0; model < models; ++model) {
        // this model's a_j and mu_j, in one of two buffers by its parity: every thread passes the barrier after them
        // only once it has read the buffer's previous model's, so a block's shared memory is the same whatever the models
        double* scaled_step = scaled_steps + (model % 2) * PANEL;
        double* center = centers + (model % 2) * PANEL;
        if (applied_width > 0) {
            if (threadIdx.x < PANEL) {
                const int j = threadIdx.x;
                if (j < applied_width) {
                    scaled_step[j] = signs[applied + j] * steps[(long long)model * PANEL + j] / code_scales[applied_rows[j]];
                    center[j] = code_means[applied_rows[j]];
                } else {
                    scaled_step[j] = 0.0;
                    center[j] = 0.0;
                }
            }
            __syncthreads();
        }
        double value = 0.0;
        if (sample < sample_count) {
            const long long at = (long long)model * sample_count + sample;
            const double mask = masks[at];
            double residual = residuals[at];
            if (applied_width > 0) {
                double moved = 0.0;
                for (int j = 0; j < applied_width; ++j) moved += scaled_step[j] * ((double)codes[applied_rows[j] * stride + sample] - center[j]);
                const double* covariate_step = covariate_steps + (long long)model * covariate_count;
                double covariate = 0.0;
                for (int c = 0; c < covariate_count; ++c) covariate += covariates[(long long)c * sample_count + sample] * covariate_step[c];
                residual -= moved * mask - covariate * mask;
                residuals[at] = residual;
            }
            value = mask * residual;
        }
        if (projected_width == 0) continue;
        weighted[threadIdx.x] = value;
        __syncthreads();
        const int warp_first = warp * PANEL;
        double product = 0.0, total = 0.0;
        if (lane < projected_width) {
            const signed char* code = tile + lane * (PANEL + 1);
            for (int offset = 0; offset < PANEL && warp_first + offset < covered; ++offset) product += (double)code[offset] * weighted[warp_first + offset];
        }
        for (int offset = 0; offset < PANEL && warp_first + offset < covered; ++offset) total += weighted[warp_first + offset];
        member_sums[warp * PANEL + lane] = product;
        if (lane == 0) weight_sums[warp] = total;
        __syncthreads();
        if (warp == 0) {
            double block_product = 0.0;
            for (int other = 0; other < warps; ++other) block_product += member_sums[other * PANEL + lane];
            partials[((long long)model * gridDim.x + blockIdx.x) * PANEL + lane] = block_product;
            if (lane == 0) {
                double block_total = 0.0;
                for (int other = 0; other < warps; ++other) block_total += weight_sums[other];
                partial_totals[(long long)model * gridDim.x + blockIdx.x] = block_total;
            }
        }
        __syncthreads();
    }
    if (projected_width == 0) return;
    __threadfence();
    __syncthreads();
    const int chains = min(models, min((int)gridDim.x, multiprocessors));
    if (threadIdx.x == 0) {
        turn = (int)(atomicAdd(counter, 1u) + chains - arrived);
        if (turn >= 0) while (atomicAdd(counter, 0u) != arrived) {}
    }
    __syncthreads();
    if (turn < 0 || threadIdx.x >= TEAM) return;
    __threadfence();
    for (int model = turn; model < models; model += chains) {
        double product = 0.0, total = 0.0;
        for (int block = 0; block < (int)gridDim.x; ++block) {
            const long long from = (long long)model * gridDim.x + block;
            product += __ldcg(partials + from * PANEL + lane);
            total += __ldcg(partial_totals + from);
        }
        double c = 0.0;
        if (lane < projected_width) c = signs[projected + lane] * (product - code_means[projected_rows[lane]] * total) / code_scales[projected_rows[lane]];
        const double* coupling = couplings + (panel * models + model) * (long long)covariate_count * PANEL;
        const long long at = projected * models + model, terms = (node_first * models + model) * (long long)node_count;
        double* step_out = steps + (long long)model * PANEL;
        panel_chain(c, projected_width, models, noise[model], grams + (panel * models + model) * (long long)(PANEL * PANEL), PANEL,
                    conditional + terms, base + terms, node_count, squares + at, mean + at, shift + at, step_out, slots);
        __syncthreads();
        // u = A s, the covariates' share of the panel's move, for the next launch
        for (int covariate = threadIdx.x; covariate < covariate_count; covariate += TEAM) {
            double moved = 0.0;
            for (int member = 0; member < projected_width; ++member) moved += coupling[(long long)covariate * PANEL + member] * step_out[member];
            covariate_steps[(long long)model * covariate_count + covariate] = moved;
        }
    }
}
"""


@functools.cache
def _kernels(cupy: Any, team_warps: int) -> dict[str, Any]:
    """The kernels for a team of ``team_warps`` warps, each compiled per device at its first use there."""
    options = ("--std=c++11", f"-DPANEL={PANEL}", f"-DTEAM_WARPS={team_warps}")
    return {name: cupy.RawKernel(_SOURCE, name, options=options) for name in ("node_terms", "panel_step", "node_moments", "given_panel")}


@functools.cache
def _multiprocessors(cupy: Any, device_id: int) -> int:
    return int(cupy.cuda.Device(device_id).attributes["MultiProcessorCount"])


def _block_threads(kernel: Any) -> int:
    """The most threads a block of ``kernel`` takes on the current device (its registers per thread against the
    multiprocessor's file), in whole warps."""
    return min(MAX_THREADS, int(kernel.max_threads_per_block)) // PANEL * PANEL


def _panel_step_shared_bytes(threads: int) -> int:
    """``panel_step``'s dynamic shared memory: a weighted residual per thread, a sum per (warp, lane), one per warp, the
    previous panel's scaled steps and code means of two models per lane, then each warp's tile of the panel's codes
    (PANEL rows of PANEL + 1 bytes). No share depends on the models, so neither does a block."""
    warps = threads // PANEL
    return (threads + warps * PANEL + warps + 2 * PANEL + 2 * PANEL) * np.dtype(np.float64).itemsize + warps * PANEL * (PANEL + 1)


class CudaPanelKernels:
    """The sweep's kernels (``_SOURCE``) on the current CUDA device, for a lattice of ``node_count`` nodes, one a thread."""

    checking = PANEL
    """How many of each block's first members the first sweep of every solve checks (``PanelSweeps``)."""

    def __init__(self, cupy: Any, node_count: int) -> None:
        self.cupy = cupy
        warps = -(-int(node_count) // PANEL)
        self._team = warps * PANEL
        self._kernels = _kernels(cupy, warps)

    def threads(self, sample_count: int) -> int:
        """A panel step's block: a share of the samples per multiprocessor (one block on each, every one busy, and as
        few partial sums for the chain to add as the device allows), in whole warps, at least a chain's team, within the
        kernel's own limit and the shared memory a block of it may take (48 KB less its static arrays unless raised:
        1,024 threads would need 50 KB). It depends on the samples and the nodes alone, so a model's partial sums are over
        the same blocks of samples whichever models share its launches."""
        step = self._kernels["panel_step"]
        share = -(-int(sample_count) // _multiprocessors(self.cupy, _current_device(self.cupy)))
        threads = min(_block_threads(step), max(self._team, -(-share // PANEL) * PANEL))
        while threads > PANEL and _panel_step_shared_bytes(threads) > int(step.max_dynamic_shared_size_bytes):
            threads -= PANEL
        if threads < self._team:
            raise ValueError(f"a lattice's {self._team} threads do not fit this device's blocks of {threads}")
        return threads

    def pool(self, device_id: int) -> str:
        """The memory pool a panel's Gram is charged to."""
        return device_pool(device_id)

    def codes(self, tile: Any) -> tuple[Any, Any, Any]:
        """A block's codes as ``panel_step`` takes them: with their rows' means and scales."""
        return tile.aligned_codes, self.cupy.ascontiguousarray(tile.means), self.cupy.ascontiguousarray(tile.scales)

    def piece_grams(self, *arguments: Any) -> list[tuple[Any, Any]]:
        return _piece_grams(self.cupy, *arguments)

    def node_terms(
        self, *, log_scale: Any, squares: Any, classes: Any, log_density: Any, grid: Any, noise: Any, first: int, width: int, conditional: Any, base: Any,
    ) -> None:
        """The node terms of ``width`` members from ``first``, one a thread in a grid-stride loop, which needs no more blocks
        than the device keeps resident at once."""
        kernel = self._kernels["node_terms"]
        threads, device = _block_threads(kernel), self.cupy.cuda.Device()
        resident = _multiprocessors(self.cupy, device.id) * (int(device.attributes["MaxThreadsPerMultiProcessor"]) // threads)
        models, nodes = noise.shape[0], grid.shape[-1]
        kernel((min(-(-width * models * nodes // threads), resident),), (threads,), (
            log_scale, squares, classes, log_density, grid, noise, np.int64(first), np.int32(width), np.int32(models), np.int32(nodes),
            np.int32(log_density.shape[-2]), conditional, base,
        ))

    def panel_step(
        self, device: _DeviceLayout, state: _DeviceState, codes: Any, residuals: Any, applied: tuple[int, int], projected: tuple[int, int],
        panel_first: int, grams: Any, couplings: Any,
    ) -> None:
        """One panel of every model's sweep: the residuals moved by the steps of the members ``applied`` and the members
        ``projected`` updated, each (its first position in the device's layout, its width; 0 for none). ``codes`` are the
        block's (``codes``); ``panel_first`` is the panel's first member in its piece, whose
        panels' Grams and couplings are ``grams`` and ``couplings``."""
        if projected[1]:
            state.arrived += state.blocks
        values, means, scales = codes
        models, samples = residuals.shape
        self._kernels["panel_step"]((state.blocks,), (state.threads,), (
            values, np.int64(values.shape[1]), means, scales, device.rows, device.signs, np.int64(applied[0]), np.int32(applied[1]),
            np.int64(projected[0]), np.int32(projected[1]), device.covariates_t, np.int32(device.covariates_t.shape[0]), state.masks, residuals,
            np.int32(models), np.int32(samples), state.steps, state.covariate_steps, state.partials, state.partial_totals, state.counter,
            np.uint32(state.arrived), state.conditional, state.base, np.int64(panel_first), np.int32(state.grid.shape[-1]), state.squares, state.noise,
            grams, couplings, np.int64(panel_first // PANEL), state.mean, state.shift,
            np.int32(_multiprocessors(self.cupy, _current_device(self.cupy))),
        ), shared_mem=_panel_step_shared_bytes(state.threads))

    def node_moments(
        self, *, conditional: Any, base: Any, squares: Any, noise: Any, first: int, width: int, mean: Any, shift: Any, variance: Any, third: Any,
        fourth: Any, pieces: Any,
    ) -> None:
        """The moments and ELBO pieces of ``width`` members from ``first``, a (member, model) a block."""
        models = noise.shape[0]
        self._kernels["node_moments"]((width * models,), (self._team,), (
            conditional, base, squares, noise, np.int64(first), np.int32(models), np.int32(conditional.shape[-1]), mean, shift, variance, third, fourth,
            pieces,
        ))

    def given_panel(
        self, *, projection: Any, gram: Any, noise: float, conditional: Any, base: Any, squares: Any, mean: Any, shift: Any, steps: Any,
    ) -> None:
        """One model's panel from its c_P and its Gram."""
        width = np.int32(projection.shape[0])
        self._kernels["given_panel"]((1,), (self._team,), (
            projection, gram, width, width, np.float64(noise), conditional, base, np.int32(conditional.shape[-1]), squares, mean, shift, steps,
        ))


class PanelGrams:
    """Each panel's correlation, its projected Gram Xp_P' Xp_P over the columns' norms (float64, PANEL x PANEL), formed on the device at
    its model's ``metric`` and kept for later sweeps as a cache of the shared ledger (``memory_broker``). A panel is admitted only
    from what the device's pool has left once the fit's mandatory buffers are reserved, and a later mandatory lease evicts it (the
    panel is then rebuilt when met), so the cache never takes what a mandatory buffer needs. A panel is named by its device's pool,
    its model and its members' own indices in sweep order, so a panel of another order or of other members never reads it, and is
    charged to the pool of the device that built it (``PanelSweeps`` builds each block's on its own device). Sweeps visit the panels
    in one cycle, where any eviction order misses every evicted panel once per sweep, so the cache keeps the panels it met first and
    rebuilds the rest. With no ``broker`` every panel is kept."""

    def __init__(self, broker: Any = None) -> None:
        self.metric: dict[int, tuple[np.ndarray, Any]] = {}
        self._held: dict[tuple, Any] = {}
        self._leases: dict[tuple, Any] = {}
        self._broker = broker

    def lead(self, model: int, mask: np.ndarray, factor: Any) -> bool:
        """Where the ``model``'s panels are formed for sweeps in the metric of ``mask`` M and ``factor`` F, F F' = (C'M^2 C)^+. They stay at
        the ``metric`` they have, of weights W, while lo W <= M^2 <= hi W with hi <= (1 + 1 / PANEL) lo. Else this one is theirs, and those held
        are released. Whether it is this one exactly.

        A projected Gram grows with its weights: as quadratic forms lo G_W <= G <= hi G_W. So a panel's correlations at the two differ by at
        most 1 / PANEL of W's, whose largest eigenvalue is at most PANEL, and what the members' steps get wrong about each other is at most
        half the sum of their squares, no more than a normal law's steps gain."""
        if model in self.metric:
            formed = self.metric[model][0]
            rows = (mask > 0.0) | (formed > 0.0)
            with np.errstate(divide="ignore"):
                ratio = np.square(mask[rows] / formed[rows])
            if ratio.max() <= (1.0 + 1.0 / PANEL) * ratio.min():
                return np.array_equal(mask, formed)
            for key in [key for key in self._held if key[1][0] == model]:
                lease = self._leases.pop(key, None)
                if lease is not None:
                    lease.release()
                self._held.pop(key, None)
        self.metric[model] = mask.copy(), factor
        return True

    def find(self, pool: str, name: tuple) -> Any | None:
        """The correlations of the piece ``name`` (its first entry its model) held in ``pool``."""
        return self._held.get((pool, name))

    def keep(self, pool: str, name: tuple, correlations: Any) -> None:
        """Holds the piece ``name`` in ``pool`` where the ledger has the room."""
        key = pool, name
        if self._broker is None:
            self._held[key] = correlations
        elif pool in self._broker.capacities:
            lease = self._broker.admit(pool, int(correlations.nbytes), "panels' correlations", lambda: self._evict(key), allocated=True)
            if lease is not None:
                self._held[key], self._leases[key] = correlations, lease

    def _evict(self, key: tuple) -> None:
        self._held.pop(key, None)
        self._leases.pop(key, None)

    def clear(self) -> None:
        for lease in self._leases.values():
            lease.release()
        self._held.clear()
        self._leases.clear()


@dataclass(frozen=True)
class _BlockLayout:
    """One LD block of a sweep: its device (a position in ``SweepLayout.devices``), the first position of its members
    in that device's layout, its first group column, its members in sweep order and its pieces (member ranges)."""

    device: int
    offset: int
    start: int
    members: np.ndarray
    pieces: tuple[tuple[int, int], ...]


@dataclass
class _DeviceLayout:
    """One device's members, its blocks' in block order (host), and on the device each one's code row in its block's
    tile, its tie sign and its prior class, and the covariates (n x k, and k x n for the residual's move)."""

    device_id: int
    members: np.ndarray
    rows: Any
    signs: Any
    classes: Any
    covariates: Any
    covariates_t: Any


class SweepLayout:
    """Where a sweep's members live: each block's device, its members in sweep order and its pieces, and each device's
    members laid out in the order it visits them, so that a panel is a run of consecutive positions there and its
    launch takes offsets, never a gather. Fixed for an oracle (its member order, the source's blocks and devices)."""

    def __init__(
        self, array_module: Any, devices: Sequence[int], member_blocks: Sequence[np.ndarray], bounds: Sequence[tuple[int, int]],
        group: np.ndarray, sign: np.ndarray, class_index: np.ndarray, pieces: Callable[[int], Iterator[tuple[int, int]]], covariates: Any,
    ) -> None:
        self.group, self.sign = np.asarray(group, dtype=np.int64), np.asarray(sign, dtype=np.float64)
        positions: dict[int, int] = {}
        counts: list[int] = []
        held: list[list[np.ndarray]] = []
        code_rows: list[list[np.ndarray]] = []
        self.blocks: list[_BlockLayout] = []
        for device_id, members, (start, _stop) in zip(devices, member_blocks, bounds, strict=True):
            position = positions.setdefault(int(device_id), len(counts))
            if position == len(counts):
                counts.append(0)
                held.append([])
                code_rows.append([])
            members = np.asarray(members, dtype=np.int64)
            self.blocks.append(_BlockLayout(position, counts[position], int(start), members, tuple(pieces(int(members.shape[0])))))
            counts[position] += int(members.shape[0])
            held[position].append(members)
            code_rows[position].append(self.group[members] - int(start))
        self.devices: list[_DeviceLayout] = []
        for device_id, position in positions.items():
            members = np.concatenate(held[position])
            with _cupy_device_context(array_module, device_id):
                own = moved(array_module, covariates, device_id)
                self.devices.append(_DeviceLayout(
                    device_id, members, array_module.asarray(np.concatenate(code_rows[position])),
                    array_module.asarray(self.sign[members]), array_module.asarray(np.asarray(class_index, dtype=np.int64)[members]),
                    own, array_module.ascontiguousarray(own.T),
                ))
        self.widest_piece = max((last - first for block in self.blocks for first, last in block.pieces), default=0)


@dataclass
class _DeviceState:
    """One device's arrays of M models' sweeps, its members in ``_DeviceLayout``'s order: the moments (members x M, those of
    ``MOMENTS``) and ELBO pieces a sweep writes, each member's prior scale, square and regressions on the covariates, the models'
    masks (M x n) and covariate factors, class densities, lattice and noise; a launch's block of ``threads`` samples and its ``blocks``; and what
    one launch leaves the next: the panel's steps, the covariates' steps, the blocks' partial sums, how many ``arrived`` by the ``counter``,
    and the piece's node terms."""

    mean: Any
    variance: Any
    shift: Any
    third: Any
    fourth: Any
    pieces: Any
    log_scale: Any
    squares: Any
    regressions: Any
    masks: Any
    factors: Any
    log_density: Any
    grid: Any
    noise: Any
    threads: int
    blocks: int
    steps: Any
    covariate_steps: Any
    partials: Any
    partial_totals: Any
    counter: Any
    conditional: Any
    base: Any
    arrived: int = 0


def _standardized(xp: Any, tile: Any, rows: Any, signs: Any, samples: int) -> Any:
    """The signed standardized codes of ``rows`` of ``tile``, a row each, zero rows after them up to whole panels."""
    count = int(rows.shape[0])
    members = xp.zeros((-(-count // PANEL) * PANEL, samples))
    xp.subtract(tile.codes_of(rows), tile.means[rows][:, None], out=members[:count])
    members[:count] *= (signs / tile.scales[rows])[:, None]
    return members


def _piece_grams(xp: Any, tile: Any, rows: Any, signs: Any, covariates: Any, metrics: Sequence[tuple[Any, Any]], columns: int) -> list[Any]:
    """The panel Grams Xp_P' Xp_P of a piece (members ``rows`` of ``tile``, signed) for each of ``metrics``, a model's (M, F) with
    F F' = (C'M^2 C)^+: (panels, PANEL, PANEL), the last panel zero beyond its members. The members' standardized codes, a row
    each, are formed once for all of ``metrics``, ``columns`` members at a time (a multiple of PANEL).

    With W = (X_P' M^2 C) F, Xp_P' Xp_P = (M X_P)'(M X_P) - W W'."""
    width, samples = int(rows.shape[0]), int(metrics[0][0].shape[0])
    built = [xp.empty((-(-width // PANEL), PANEL, PANEL)) for _metric in metrics]
    for first in range(0, width, columns):
        last = min(first + columns, width)
        part = slice(first // PANEL, -(-last // PANEL))
        shape = part.stop - part.start, PANEL, -1
        members = _standardized(xp, tile, rows[first:last], signs[first:last], samples)
        for (mask, factor), grams in zip(metrics, built):
            masked = members * mask
            whitened = (masked @ (covariates * mask[:, None]) @ factor).reshape(shape)
            masked = masked.reshape(shape)
            grams[part] = xp.matmul(masked, masked.transpose(0, 2, 1)) - xp.matmul(whitened, whitened.transpose(0, 2, 1))
    return built


def _by_panel(xp: Any, values: Any) -> Any:
    """A piece's ``values`` (members x M x ...) as (panels, M, ..., PANEL), zero past its members."""
    count, *rest = values.shape
    padded = xp.zeros((-(-count // PANEL) * PANEL, *rest))
    padded[:count] = values
    return xp.moveaxis(padded.reshape(-1, PANEL, *rest), 1, -1)


class PanelSweeps:
    """Sweeps of M models over every member, side by side, their moments on the devices from one sweep to the next: a solve
    reads only a sweep's sums, so its host reads the moments (``moments``) once, at its end.

    ``layout`` places the members. Per model: ``grams`` its panels' cache, ``names`` its number there, ``masks`` M (n),
    ``residuals`` r (n, in the projected space), ``log_density`` its classes' log pi (C x K) and ``grid`` their nodes (C x K),
    ``log_scale`` log u_j, ``squares`` ||xp_j||^2 and ``mean`` per member (members x M), ``covariate_factors`` F (k x k),
    F F' = (C'M^2 C)^+, on the caller's device, and with it ``regressions`` X'M^2 C F of the groups' columns (groups x k, on the host). F F' is
    never multiplied out: a residual moved by M C (F F') C'M^2 X would be off by the square of M C's condition number, and keep a part in
    the covariates' span. ``gram_columns()`` members of a piece (whole panels) are decoded at once to build its panel
    Grams, on its block's device and named by that device's pool.

    Every sum is a model's own, so whichever models share a sweep, each one's is the same but for rounding, and to the bit where the
    kernels run its sums in one order (a device's, and the host's for few models)."""

    def __init__(
        self, xp: Any, kernels: Any, layout: SweepLayout, *, grams: Sequence[PanelGrams], names: Sequence[int], masks: np.ndarray, residuals: np.ndarray,
        log_density: np.ndarray, grid: np.ndarray, log_scale: np.ndarray, squares: np.ndarray, mean: np.ndarray, covariate_factors: Sequence[Any],
        regressions: Sequence[np.ndarray], gram_columns: Callable[[], int], every_panel: bool = False,
    ) -> None:
        self._xp, self._kernels, self._layout, self._grams, self._names = xp, kernels, layout, grams, names
        self._gram_columns = gram_columns
        # Whether each model's panels are formed in its present metric, not at one of nearly its proportions.
        self._exact = [cache.lead(name, mask, factor) for cache, name, mask, factor in zip(grams, names, masks, covariate_factors, strict=True)]
        self._residual: Any = np.array(residuals, dtype=np.float64)
        # How many of each block's first members the next sweep checks (``_shift_errors``): all (None), a panel's, or 0.
        self._checking: int | None = None if every_panel else kernels.checking
        models, samples = masks.shape
        nodes, covariates = int(grid.shape[-1]), int(layout.devices[0].covariates.shape[1])

        def put(values: np.ndarray) -> Any:
            return xp.asarray(np.ascontiguousarray(values))

        self._states: list[_DeviceState] = []
        for device in layout.devices:
            with _cupy_device_context(xp, device.device_id):
                members = device.members
                shape = (members.shape[0], models)
                threads = kernels.threads(samples)
                blocks = -(-samples // threads)
                self._states.append(_DeviceState(
                    mean=put(mean[members]), variance=xp.empty(shape), shift=xp.empty(shape), third=xp.empty(shape), fourth=xp.empty(shape),
                    pieces=xp.empty((*shape, PIECE_COLUMNS)), log_scale=put(log_scale[members]), squares=put(squares[members]), masks=put(masks),
                    regressions=put(np.stack([own[layout.group[members]] * layout.sign[members, None] for own in regressions], axis=1)),
                    factors=xp.stack([moved(xp, factor, device.device_id) for factor in covariate_factors]),
                    log_density=put(log_density), grid=put(grid), noise=xp.empty(models), threads=threads, blocks=blocks, steps=xp.zeros((models, PANEL)),
                    covariate_steps=xp.zeros((models, covariates)), partials=xp.zeros((models, blocks, PANEL)), partial_totals=xp.zeros((models, blocks)),
                    counter=xp.zeros(1, dtype=xp.uint32), conditional=xp.empty((layout.widest_piece, models, nodes)),
                    base=xp.empty((layout.widest_piece, models, nodes)),
                ))

    @property
    def model_count(self) -> int:
        return len(self._names)

    @traced
    def sweep(self, tiles: Iterator[tuple[int, int, Any, int]], noise: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One sweep of each model at its ``noise`` sigma^2: (the residuals (M, n), the ELBO pieces' totals (M,
        PIECE_COLUMNS)), on the host. ``tiles`` yields (start, stop, tile, device) per block in order
        (``device_plan.native_blocks``), each tile a ``code_products.CodeBlockTile`` on its device. Each block's work runs
        on its device's current stream, the residuals handed from one block's device to the next (``moved``). The
        first sweep checks the kernels' products (``_shift_errors``) in ``every_panel``, and there the moments of each
        block's first (``_moment_errors``), or else the products of each block's first, which tells of kernels that are
        wrong at this number of models and were right at that of the fit's first sweep: RuntimeError where one is off by
        more than half the digits."""
        xp, layout = self._xp, self._layout
        most, self._checking = self._checking, 0
        errors: list[Any] = []
        for device, state in zip(layout.devices, self._states):
            with _cupy_device_context(xp, device.device_id):
                state.noise = xp.asarray(np.ascontiguousarray(noise))
                state.counter.fill(0)
                state.arrived = 0
        for block, (start, _stop, tile, device_id) in zip(layout.blocks, tiles, strict=True):
            device = layout.devices[block.device]
            if int(device_id) != device.device_id or int(start) != block.start:
                raise ValueError("a block's tile is not where the sweep's layout places it")
            with _cupy_device_context(xp, device.device_id):
                self._residual = moved(xp, self._residual, device.device_id)
                count = block.members[:most].shape[0]
                residuals, means = (self._residual.copy(), self._states[block.device].mean[block.offset:block.offset + count].copy()) if count else (None, None)
                self._sweep_block(block, tile)
                if count:
                    errors.append(self._shift_errors(block, tile, residuals, means))
        checks = [("products are not those of its codes", np.max([to_host(values) for values in errors], axis=0))] if errors else []
        if most is None:
            checks.append(("moments are not those of its shifts", self._moment_errors()))
        for wrong, worst in checks:
            for name, error in zip(self._names, worst):
                # False where means or residuals are not finite: the sweeps' own refusal.
                if error > np.sqrt(np.finfo(np.float64).eps):
                    raise RuntimeError(
                        f"model {name}: the device sweep's {wrong} (off by {error:.3g} of their size). "
                        "Its kernels or the card are at fault: run tests/test_sweep_models_cuda.py there"
                    )
        totals = np.zeros((noise.shape[0], PIECE_COLUMNS))
        for device, state in zip(layout.devices, self._states):
            with _cupy_device_context(xp, device.device_id):
                for model in range(totals.shape[0]):
                    # Each model's own column summed alone, in one order whichever models share the sweep.
                    totals[model] += to_host(xp.ascontiguousarray(state.pieces[:, model]).sum(axis=0))
        return self.residuals(), totals

    def _shift_errors(self, block: _BlockLayout, tile: Any, residuals: Any, means: Any) -> Any:
        """Each model's largest error among the shifts of a block's first members, as many as ``means``; both are from before the
        block's sweep, and ``residuals`` is moved. h_j sigma^2 = xp_j' r_(j) + ||xp_j||^2 m_j, r_(j) the residual after the moves
        of the members before j: here all from dense columns, on the same device and codes, in which no kernel and no Gram
        they read has a part. An error is relative to the norms of its terms' factors, as rounding is, so more passes in
        a variant the covariates nearly span: 1.5 % of its product at ||xp_j|| = 1e-6 ||M x_j||. The device's codes, means and
        scales are taken as given. The moments as functions of their shifts are ``_moment_errors``'. Panels formed at another metric lead their
        members by a Gram that is not quite the columns', so of a model with such panels only each panel's first member is
        checked, which no step within the panel precedes. Not seen is a fault beyond a block's first panel that begins after the
        model's first sweep in the fit."""
        xp, device, state = self._xp, self._layout.devices[block.device], self._states[block.device]
        (models, samples), count = residuals.shape, means.shape[0]
        worst, reach = xp.zeros(models), xp.sqrt(xp.sum(residuals * residuals, axis=1))
        # Half a Gram build's members: beside their columns stand the residuals before each of their panels.
        width = max(PANEL, self._gram_columns() // (2 * PANEL) * PANEL)
        for first in range(0, count, width):
            last = min(first + width, count)
            members = slice(block.offset + first, block.offset + last)
            columns = _standardized(xp, tile, device.rows[members], device.signs[members], samples)
            for model in range(models):
                mask = state.masks[model]
                masked, basis, steps = columns * mask, (device.covariates * mask[:, None]) @ state.factors[model], xp.zeros((columns.shape[0], 1))
                steps[: last - first, 0] = state.mean[members, model] - means[first:last, model]
                norms = xp.sqrt(xp.sum(masked * masked, axis=1))
                reach[model] += norms @ xp.abs(steps[:, 0])
                panels, spans, steps = (values.reshape(-1, PANEL, values.shape[1]) for values in (masked, masked @ basis, steps))
                moves = (steps.transpose(0, 2, 1) @ panels)[:, 0] - (steps.transpose(0, 2, 1) @ spans)[:, 0] @ basis.T
                before = residuals[model] - xp.cumsum(moves, axis=0) + moves
                grams = xp.tri(PANEL, k=-1) * (panels @ panels.transpose(0, 2, 1) - spans @ spans.transpose(0, 2, 1))
                products = (panels @ before[:, :, None] - grams @ steps).reshape(-1)[: last - first]
                own = state.squares[members, model] * means[first:last, model]
                size = norms[: last - first] * reach[model] + xp.abs(own) + np.finfo(np.float64).tiny
                off = xp.abs(state.shift[members, model] * state.noise[model] - own - products) / size
                worst[model] = xp.maximum(worst[model], xp.max(off if self._exact[model] else off[::PANEL]))
                residuals[model] = before[-1] - moves[-1]
        return worst

    def _moment_errors(self) -> np.ndarray:
        """Each model's largest error among the moments and ELBO pieces of every block's first panel after a sweep, against the
        host's law of each member at the shift the device reports (``mean_field.tilted_laws``). A wrong variance or divergence
        moves the evidence and no residual. An error is relative to the power of sqrt(m^2 + v) that has the moment's
        dimension, or to the size of the piece's terms. A value that is not finite where the law is has an infinite one;
        where the law is not, the shift is not, and the sweeps refuse."""
        worst = np.zeros(self._residual.shape[0])
        for position, (device, state) in enumerate(zip(self._layout.devices, self._states)):
            rows = np.concatenate([np.arange(block.offset, block.offset + block.members[:PANEL].shape[0]) for block in self._layout.blocks if block.device == position])
            with _cupy_device_context(self._xp, device.device_id):
                at = self._xp.asarray(rows)
                of_members = state.mean, state.variance, state.third, state.fourth, state.pieces, state.shift, state.squares, state.log_scale, device.classes
                *found, shifts, squares, log_scale, classes = (to_host(values[at]) for values in of_members)
                log_density, grid, noise = (to_host(values) for values in (state.log_density, state.grid, state.noise))
            for model in range(worst.shape[0]):
                shift, square, log_variance = shifts[:, model], squares[:, model], log_scale[:, model, None] + grid[model, classes]
                omega = square / noise[model]
                with np.errstate(over="ignore"):
                    node_variance = np.exp(log_variance)
                log_normalizer, mean, variance, third, fourth = launch(tilted_laws, shift, omega, classes, log_density[model], node_variance, log_variance).T
                pull, shrink, spread = shift * mean, 0.5 * omega * (mean * mean + variance), mean * mean + variance
                size = np.abs(pull) + shrink + np.abs(log_normalizer)
                expected = np.column_stack([mean, variance, third, fourth, pull - shrink - log_normalizer, square * variance, size])
                scale = np.column_stack([np.sqrt(spread), spread, spread * np.sqrt(spread), spread * spread, size, square * spread, size])
                off = np.abs(np.column_stack([values[:, model] for values in found]) - expected) / (scale + np.finfo(np.float64).tiny)
                worst[model] = np.maximum(worst[model], np.max(np.where(np.isfinite(expected), np.nan_to_num(off, nan=np.inf), 0.0)))
        return worst

    def _sweep_block(self, block: _BlockLayout, tile: Any) -> None:
        """The sweep's members of one block, on its device (the current one), which holds the residuals."""
        kernels, device, state = self._kernels, self._layout.devices[block.device], self._states[block.device]
        step = functools.partial(kernels.panel_step, device, state, kernels.codes(tile), self._residual)
        applied = (0, 0)
        for first, last in block.pieces:
            at, width = block.offset + first, last - first
            grams, couplings = self._grams_of(block, first, last, tile)
            kernels.node_terms(
                log_scale=state.log_scale, squares=state.squares, classes=device.classes, log_density=state.log_density, grid=state.grid, noise=state.noise,
                first=at, width=width, conditional=state.conditional, base=state.base,
            )
            for panel_first in range(0, width, PANEL):
                projected = at + panel_first, min(PANEL, width - panel_first)
                step(applied, projected, panel_first, grams, couplings)
                applied = projected
            kernels.node_moments(
                conditional=state.conditional, base=state.base, squares=state.squares, noise=state.noise, first=at, width=width, mean=state.mean,
                shift=state.shift, variance=state.variance, third=state.third, fourth=state.fourth, pieces=state.pieces,
            )
        if applied[1]:
            # The block's last panel's move: the next block's first launch reads other codes.
            step(applied, (0, 0), 0, grams, couplings)

    def _grams_of(self, block: _BlockLayout, first: int, last: int, tile: Any) -> tuple[Any, Any]:
        """The Grams (panels, M, PANEL, PANEL) and couplings A = F (X_P' M^2 C F)' (panels, M, k, PANEL) of a block's piece. The Grams are
        the panels' correlations, kept from an earlier sweep (``PanelGrams``) or built from the codes, for all models that lack theirs
        together, times the columns' norms in the model's metric. The couplings are the metric's own."""
        xp, device, state = self._xp, self._layout.devices[block.device], self._states[block.device]
        positions, pool = slice(block.offset + first, block.offset + last), self._kernels.pool(device.device_id)
        members = np.ascontiguousarray(block.members[first:last], dtype=np.int64).tobytes()
        found = [cache.find(pool, (name, members)) for cache, name in zip(self._grams, self._names)]
        missing = [row for row, correlations in enumerate(found) if correlations is None]
        if missing:
            metrics = [(xp.asarray(mask), moved(xp, factor, device.device_id)) for mask, factor in (self._grams[row].metric[self._names[row]] for row in missing)]
            built = self._kernels.piece_grams(tile, device.rows[positions], device.signs[positions], device.covariates, metrics, self._gram_columns())
            for row, grams in zip(missing, built, strict=True):
                lengths = xp.sqrt(xp.maximum(xp.diagonal(grams, axis1=1, axis2=2), 0.0))
                spread = lengths[:, :, None] * lengths[:, None, :]
                found[row] = xp.where(spread > 0.0, grams / xp.where(spread > 0.0, spread, 1.0), 0.0)
                self._grams[row].keep(pool, (self._names[row], members), found[row])
        norms = _by_panel(xp, xp.sqrt(state.squares[positions]))
        grams = xp.stack(found, axis=1) * (norms[:, :, :, None] * norms[:, :, None, :])
        return xp.ascontiguousarray(grams), xp.ascontiguousarray(xp.matmul(state.factors, _by_panel(xp, state.regressions[positions])))

    def residuals(self, models: slice = slice(None)) -> np.ndarray:
        """Each of ``models``' residual after the last sweep, (M, n) on the host."""
        return np.array(to_host(self._residual[models]))  # a host sweep goes on writing to its own

    def moments(self, models: slice = slice(None)) -> dict[str, np.ndarray]:
        """Each of ``MOMENTS`` of ``models`` after the last sweep, (members, M) on the host."""
        layout = self._layout
        count = sum(device.members.shape[0] for device in layout.devices)
        moments = {name: np.empty((count, self._residual[models].shape[0])) for name in MOMENTS}
        for device, state in zip(layout.devices, self._states):
            for name, values in moments.items():
                values[device.members] = to_host(getattr(state, name)[:, models])
        return moments
