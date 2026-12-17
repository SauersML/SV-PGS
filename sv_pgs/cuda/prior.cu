// The prior's value, gradient and curvature, summed over the records, for a list of tasks (a disease and a point x of its prior).
//
// Record j of class c has log Z_j = log sum_k pi_ck r_jk^1/2 exp(a_jk / 2) at the log scale o_j + d_j' theta. With responsibilities w_j,
// D_j = w_j - pi_c, f_j the nodes' first derivatives, m_j = w_j' f_j, G_j = w_j (f_j - m_j) and c_j = Var_w(f_j) + E_w[second], ``rows``
// gives, each summed with the records' weights (which may be negative),
//     log Z_j, |log Z_j|, D_j, m_j d_j, D_j D_j', G_j d_j', c_j d_j d_j'.
//
// A block takes one piece: at most PIECE records of one task and class, ROWS at a time. Their D, G and d lie in shared memory and every
// product is added up in registers, so nothing of size records x nodes ever reaches the card's memory. The sums over a piece go out once,
// and ``fold`` adds a class's pieces in order: a task has the same bits whatever runs beside it.
//
// Shapes: records [disease][record] in the order of their classes, design [record][SCALES], density [task][class][NODES].
// Per record and task: 24 bytes in, 8 more with weights and 8 SCALES for the design; about 95 NODES + NODES^2 + 2 NODES SCALES
// operations in double. At 135 nodes and 20 columns that is 180 bytes for 37,000 operations: the arithmetic is the limit.
//
// Constants from the caller: NODES, SCALES (0: no design), ROWS, THREADS, SIDE (odd, 4 SIDE >= NODES), STEPS (the pairs of node groups a
// thread adds up), COLUMNS (its design columns), SQUARES (its pairs of design columns).

#include "nodes.h"

#define GROUPS (THREADS / SIDE)
#define LANES (THREADS / ROWS)
#define DESIGN_SIDE (SCALES | 1)
#define TILE (16 * STEPS)
#define OUT (TILE + 1 + (SCALES ? 1 + 4 * COLUMNS + SQUARES : 0) + 1)
#define VALUE_THREADS 128
#define NOTHING __longlong_as_double(0xfff0000000000000ULL)
#define LOST_BELOW 1e-292  // below this subnormal terms could matter, and the sum is taken from its logarithms

struct Piece { int task, disease, class_position, start, count; };

// One record's weights W and first derivatives F from their logarithms, by one thread; returns the largest exponent.
__device__ __noinline__ double rows_from_logs(
    const double log_scale, const double precision, const double shift_square, const double* log_density, const double* nodes,
    double* W, double* F, double* total, double* first, double* second, int* improper)
{
    double peak = NOTHING, log_root;
    Node node;
    for (int k = 0; k < NODES; ++k) {
        if (!node_terms_anywhere(log_scale + nodes[k], precision, shift_square, &node, &log_root)) *improper = 1;
        W[k] = log_density[k] + 0.5 * node.signal + log_root;
        F[k] = node.first;
        if (isfinite(W[k]) && W[k] > peak) peak = W[k];
    }
    *total = *first = *second = 0.0;
    for (int k = 0; k < NODES; ++k) {
        W[k] = isfinite(W[k]) ? exp(W[k] - peak) : 0.0;
        node_terms_anywhere(log_scale + nodes[k], precision, shift_square, &node, &log_root);
        if (W[k] > 0.0) { *total += W[k]; *first += W[k] * F[k]; *second += W[k] * node.second; }
        else F[k] = 0.0;
    }
    return peak;
}

extern "C" __global__ void rows(
    const Piece* __restrict__ pieces, const int records,
    const double* __restrict__ log_scale, const double* __restrict__ precision, const double* __restrict__ shift_square,
    const double* __restrict__ record_weight, const double* __restrict__ design,
    const int classes, const double* __restrict__ density, const double* __restrict__ log_density, const double* __restrict__ theta,
    const double* __restrict__ nodes, const double* __restrict__ node_exp, double* __restrict__ out)
{
    __shared__ double W[ROWS][4 * SIDE];                  // weights, then D
    __shared__ double part[3][ROWS][LANES];               // a record's sums, by lane
    __shared__ double sum[4][ROWS];                       // total, first, second, then log Z, m, c
    __shared__ double scale[ROWS], share[ROWS], peak[ROWS];
    __shared__ int improper;
#if SCALES
    __shared__ double F[ROWS][4 * SIDE];                  // first derivatives, then G
    __shared__ double S[ROWS][DESIGN_SIDE];
#endif
    const Piece piece = pieces[blockIdx.x];
    const int me = threadIdx.x, row = me % ROWS, lane = me / ROWS, group = me / SIDE, own = me % SIDE;
    const long long base = (long long)piece.disease * records;
    const double* pi = density + ((long long)piece.task * classes + piece.class_position) * NODES;
    const double* log_pi = log_density + ((long long)piece.task * classes + piece.class_position) * NODES;

    double tile[TILE], value = 0.0, slope = 0.0;
    for (int i = 0; i < TILE; ++i) tile[i] = 0.0;
#if SCALES
    const double* coefficients = theta + (long long)piece.task * SCALES;
    double cross[4 * COLUMNS], squares[SQUARES], scale_slope = 0.0;
    for (int i = 0; i < 4 * COLUMNS; ++i) cross[i] = 0.0;
    for (int i = 0; i < SQUARES; ++i) squares[i] = 0.0;
#endif
    if (me < ROWS) for (int k = NODES; k < 4 * SIDE; ++k) {  // the padding of the last node group adds nothing
        W[me][k] = 0.0;
#if SCALES
        F[me][k] = 0.0;
#endif
    }
#if SCALES && !(SCALES & 1)
    if (me < ROWS) S[me][SCALES] = 0.0;
#endif
    if (me == 0) improper = 0;

    for (int start = 0; start < piece.count; start += ROWS) {
        const bool present = start + row < piece.count;
        const long long shared_record = piece.start + start + row, record = base + shared_record;
#if SCALES
        if (present) for (int l = lane; l < SCALES; l += LANES) S[row][l] = design[shared_record * SCALES + l];
        __syncthreads();
#endif
        if (lane == 0) {
            double at = present ? log_scale[record] : 0.0;
#if SCALES
            if (present) for (int l = 0; l < SCALES; ++l) at += S[row][l] * coefficients[l];
            else for (int l = 0; l < SCALES; ++l) S[row][l] = 0.0;
#endif
            scale[row] = at;
            share[row] = present ? (record_weight ? record_weight[record] : 1.0) : 0.0;
        }
        __syncthreads();

        // the weights in linear terms over their largest signal, which is the top node's: v r grows with v
        const double P = present ? precision[record] : 1.0, h2 = present ? shift_square[record] : 0.0;
        const double u = exp(scale[row]), low = u * node_exp[0], top = u * node_exp[NODES - 1];
        const bool normal = lattice_is_normal(low, top, P);
        double total = 0.0, first = 0.0, second = 0.0;
        if (normal) {
            const double most = 0.5 * h2 * (top / (1.0 + top * P));
            for (int k = lane; k < NODES; k += LANES) {
                const Node node = node_terms(u * node_exp[k], P, h2);
                const double weight = pi[k] * node.root * exp(0.5 * node.signal - most);
                W[row][k] = weight;
#if SCALES
                F[row][k] = node.first;
#endif
                total += weight; first += weight * node.first; second += weight * node.second;
            }
            if (lane == 0) peak[row] = most;
        }
        part[0][row][lane] = total; part[1][row][lane] = first; part[2][row][lane] = second;
        __syncthreads();
        if (lane < 3) {
            double added = 0.0;
            for (int i = 0; i < LANES; ++i) added += part[lane][row][i];
            sum[lane][row] = added;
        }
        __syncthreads();
        if (lane == 0 && !(normal && sum[0][row] >= LOST_BELOW && isfinite(sum[0][row]))) {
            double unused[SCALES ? 1 : NODES];
            peak[row] = rows_from_logs(scale[row], P, h2, log_pi, nodes, W[row],
#if SCALES
                                       F[row],
#else
                                       unused,
#endif
                                       &sum[0][row], &sum[1][row], &sum[2][row], &improper);
        }
        __syncthreads();

        const double inverse = 1.0 / sum[0][row], mean = sum[1][row] * inverse;
        double spread = 0.0;
        for (int k = lane; k < NODES; k += LANES) {
            const double w = W[row][k] * inverse;
            W[row][k] = w - pi[k];
#if SCALES
            const double away = F[row][k] - mean;
            F[row][k] = w * away;
            spread += w * away * away;
#endif
        }
        part[0][row][lane] = spread;
        __syncthreads();
        if (lane == 0) {
            double added = 0.0;
            for (int i = 0; i < LANES; ++i) added += part[0][row][i];
            sum[3][row] = added + sum[2][row] * inverse;
            sum[1][row] = mean;
            sum[0][row] = log(sum[0][row]) + peak[row];
        }
        __syncthreads();

        for (int j = 0; j < ROWS; ++j) {
            const double weight = share[j];
            if (me == 0) value += weight * sum[0][j];
            if (me == 1) value += fabs(weight * sum[0][j]);
            if (me < NODES) slope += weight * W[j][me];
            if (group < GROUPS) {
                double left[4];
                for (int a = 0; a < 4; ++a) left[a] = weight * W[j][own + a * SIDE];
                for (int s = 0; s < STEPS; ++s) {
                    int other = own + group * STEPS + s;
                    if (other >= SIDE) other -= SIDE;
                    for (int b = 0; b < 4; ++b) {
                        const double right = W[j][other + b * SIDE];
                        for (int a = 0; a < 4; ++a) tile[16 * s + 4 * a + b] += left[a] * right;
                    }
                }
#if SCALES
                for (int a = 0; a < 4; ++a) left[a] = weight * F[j][own + a * SIDE];
                for (int b = 0; b < COLUMNS; ++b) {
                    const int column = group + b * GROUPS;
                    const double right = column < SCALES ? S[j][column] : 0.0;
                    for (int a = 0; a < 4; ++a) cross[4 * b + a] += left[a] * right;
                }
#endif
            }
#if SCALES
            if (me < SCALES) scale_slope += weight * sum[1][j] * S[j][me];
            for (int i = 0; i < SQUARES; ++i) {
                const int pair = me + i * THREADS, one = pair % DESIGN_SIDE, step = pair / DESIGN_SIDE;
                if (step <= DESIGN_SIDE / 2) squares[i] += weight * sum[3][j] * S[j][one] * S[j][(one + step) % DESIGN_SIDE];
            }
#endif
        }
        __syncthreads();
    }

    // [OUT][THREADS] a piece, so that a warp's stores lie side by side
    double* mine = out + (long long)blockIdx.x * OUT * THREADS + me;
    int at = 0;
    for (int i = 0; i < TILE; ++i) mine[THREADS * at++] = tile[i];
    mine[THREADS * at++] = slope;
#if SCALES
    mine[THREADS * at++] = scale_slope;
    for (int i = 0; i < 4 * COLUMNS; ++i) mine[THREADS * at++] = cross[i];
    for (int i = 0; i < SQUARES; ++i) mine[THREADS * at++] = squares[i];
#endif
    mine[THREADS * at] = me < 2 ? value : (me == 2 ? (double)improper : 0.0);
}

// The weighted sum of log Z alone, for the trials of a climb and the points along a line: ``out`` has one number a piece, not a number
// where some 1 + v P is not positive. A thread holds one record and walks its nodes. Per record and task: 24 bytes in, 8 more with weights
// and 8 SCALES for the design; about 60 NODES operations.
extern "C" __global__ void values(
    const Piece* __restrict__ pieces, const int records,
    const double* __restrict__ log_scale, const double* __restrict__ precision, const double* __restrict__ shift_square,
    const double* __restrict__ record_weight, const double* __restrict__ design,
    const int classes, const double* __restrict__ density, const double* __restrict__ log_density, const double* __restrict__ theta,
    const double* __restrict__ nodes, const double* __restrict__ node_exp, double* __restrict__ out)
{
    __shared__ double part[VALUE_THREADS];
    const Piece piece = pieces[blockIdx.x];
    const int me = threadIdx.x;
    const double* pi = density + ((long long)piece.task * classes + piece.class_position) * NODES;
    const double* log_pi = log_density + ((long long)piece.task * classes + piece.class_position) * NODES;
    double added = 0.0;
    for (int at = piece.start + me; at < piece.start + piece.count; at += VALUE_THREADS) {
        const long long record = (long long)piece.disease * records + at;
        const double P = precision[record], h2 = shift_square[record];
        double scale = log_scale[record];
#if SCALES
        for (int l = 0; l < SCALES; ++l) scale += design[(long long)at * SCALES + l] * theta[(long long)piece.task * SCALES + l];
#endif
        const double u = exp(scale), low = u * node_exp[0], top = u * node_exp[NODES - 1];
        double total = 0.0, peak = 0.0;
        if (lattice_is_normal(low, top, P)) {
            peak = 0.5 * h2 * (top / (1.0 + top * P));
            for (int k = 0; k < NODES; ++k) {
                const double variance = u * node_exp[k], root = rsqrt(1.0 + variance * P);
                total += pi[k] * root * exp(0.5 * h2 * (variance * (root * root)) - peak);
            }
        }
        if (!(total >= LOST_BELOW && isfinite(total))) {
            peak = NOTHING;
            total = 0.0;
            for (int k = 0; k < NODES; ++k) {
                Node node;
                double log_root;
                if (!node_terms_anywhere(scale + nodes[k], P, h2, &node, &log_root)) added = -NOTHING * 0.0;
                const double exponent = log_pi[k] + 0.5 * node.signal + log_root;
                if (!isfinite(exponent)) continue;
                if (exponent > peak) { total = total * exp(peak - exponent) + 1.0; peak = exponent; }
                else total += exp(exponent - peak);
            }
        }
        added += (record_weight ? record_weight[record] : 1.0) * (log(total) + peak);
    }
    part[me] = added;
    __syncthreads();
    for (int width = VALUE_THREADS / 2; width; width /= 2) {
        if (me < width) part[me] += part[me + width];
        __syncthreads();
    }
    if (me == 0) out[blockIdx.x] = part[0];
}

// The records' part of -d tr(W H) / dz, H the Hessian that ``rows`` adds up, for a symmetric W given in z: for each piece the class's
// NODES numbers in eta, then SCALES in theta. With M = W's block of the class, R = M's columns in theta times d_j, s = d_j' W d_j and f, g, h the
// nodes' first three derivatives, all under the responsibilities w:
//     inner = diag M + 2 R f + s f^2 + s g - 2 (M w + R E[f] + f E[R] + s f E[f]),     in eta: w (inner - E[inner]),
//     in theta: (sum_k f_k w_k (inner_k - E[inner]) + 2 sum_k (R + s f)_k w_k (g_k - E[g]) + s E[h]) d_j.
// ``within`` is [task][class][NODES][NODES], ``between`` [task][class][NODES][SCALES], ``scales`` [task][SCALES][SCALES]. TRACE_ROWS records at a
// time; M w is the bulk, 2 NODES^2 operations a record of about 100 NODES + 2 NODES^2 + 4 NODES SCALES, in the type REAL; M is read once for
// each TRACE_ROWS records, 8 NODES^2 / TRACE_ROWS bytes a record, mostly from the card's cache, since neighbouring blocks share it.
#define TRACE_LANES (THREADS / TRACE_ROWS)
#define TRACE_NODES ((NODES + TRACE_LANES - 1) / TRACE_LANES)
#define TWOS ((NODES + 1) / 2)
#define TRACE_GROUPS (THREADS / TWOS)
#define EACH_NODE for (int i = 0, k = lane; i < TRACE_NODES; ++i, k += TRACE_LANES) if (k < NODES)
#define TRACE_EACH ((TRACE_ROWS + TRACE_GROUPS - 1) / TRACE_GROUPS)

// A node of a record whose lattice is ``normal`` or not, and its log r^1/2.
__device__ __forceinline__ Node node_of(
    const bool normal, const double u, const double log_scale, const double node, const double node_exp, const double precision, const double shift_square, double* log_root)
{
    if (normal) {
        const Node found = node_terms(u * node_exp, precision, shift_square);
        *log_root = log(found.root);
        return found;
    }
    Node found;
    node_terms_anywhere(log_scale + node, precision, shift_square, &found, log_root);
    return found;
}

extern "C" __global__ void trace(
    const Piece* __restrict__ pieces, const int records,
    const double* __restrict__ log_scale, const double* __restrict__ precision, const double* __restrict__ shift_square,
    const double* __restrict__ record_weight, const double* __restrict__ design,
    const int classes, const double* __restrict__ log_density, const double* __restrict__ theta,
    const double* __restrict__ nodes, const double* __restrict__ node_exp, const REAL* __restrict__ within, const double* __restrict__ between, const double* __restrict__ scales, double* __restrict__ out)
{
    __shared__ REAL W[TRACE_ROWS][2 * TWOS], A[TRACE_ROWS][2 * TWOS];
    __shared__ double part[6][TRACE_ROWS][TRACE_LANES], sum[6][TRACE_ROWS];
    __shared__ double scale[TRACE_ROWS], share[TRACE_ROWS];
#if SCALES
    __shared__ double S[TRACE_ROWS][SCALES], quadratic[TRACE_ROWS];
#endif
    const Piece piece = pieces[blockIdx.x];
    const int me = threadIdx.x, row = me % TRACE_ROWS, lane = me / TRACE_ROWS;
    const int two = me % TWOS, group = me / TWOS;
    const long long table = (long long)piece.task * classes + piece.class_position;
    const double* log_pi = log_density + table * NODES;
    const REAL* M = within + table * NODES * NODES;
#if SCALES
    const double* coefficients = theta + (long long)piece.task * SCALES;
    const double* crossed = between + table * NODES * SCALES;
    const double* squared = scales + (long long)piece.task * SCALES * SCALES;
    double in_theta = 0.0;
#endif
    double held[TRACE_NODES], in_eta[TRACE_NODES];  // this lane's w and its sums over its row's records
    for (int i = 0; i < TRACE_NODES; ++i) in_eta[i] = 0.0;
    if (me < TRACE_ROWS) W[me][2 * TWOS - 1] = 0;

    for (int start = 0; start < piece.count; start += TRACE_ROWS) {
        const bool present = start + row < piece.count;
        const long long shared_record = piece.start + start + row, record = (long long)piece.disease * records + shared_record;
#if SCALES
        for (int l = lane; l < SCALES; l += TRACE_LANES) S[row][l] = present ? design[shared_record * SCALES + l] : 0.0;
        __syncthreads();
        double of_square = 0.0;  // d' W d, by lanes
        for (int l = lane; l < SCALES; l += TRACE_LANES) {
            double applied = 0.0;
            for (int m = 0; m < SCALES; ++m) applied += squared[l * SCALES + m] * S[row][m];
            of_square += S[row][l] * applied;
        }
        part[0][row][lane] = of_square;
        __syncthreads();
#endif
        if (lane == 0) {
            double at = present ? log_scale[record] : 0.0;
#if SCALES
            double added = 0.0;
            for (int l = 0; l < SCALES; ++l) at += S[row][l] * coefficients[l];
            for (int i = 0; i < TRACE_LANES; ++i) added += part[0][row][i];
            quadratic[row] = added;
#endif
            scale[row] = at;
            share[row] = present ? (record_weight ? record_weight[record] : 1.0) : 0.0;
        }
        __syncthreads();

        const double P = present ? precision[record] : 1.0, h2 = present ? shift_square[record] : 0.0, u = exp(scale[row]);
        const bool normal = lattice_is_normal(u * node_exp[0], u * node_exp[NODES - 1], P);
        double log_root, most = NOTHING, total = 0.0;
        EACH_NODE {
            const Node node = node_of(normal, u, scale[row], nodes[k], node_exp[k], P, h2, &log_root);
            held[i] = log_pi[k] + 0.5 * node.signal + log_root;
            if (isfinite(held[i])) most = fmax(most, held[i]);
        }
        part[0][row][lane] = most;
        __syncthreads();
        if (lane == 0) {
            for (int i = 1; i < TRACE_LANES; ++i) most = fmax(most, part[0][row][i]);
            sum[0][row] = most;
        }
        __syncthreads();
        EACH_NODE {
            held[i] = isfinite(held[i]) ? exp(held[i] - sum[0][row]) : 0.0;
            total += held[i];
        }
        __syncthreads();
        part[0][row][lane] = total;
        __syncthreads();
        if (lane == 0) {
            double added = 0.0;
            for (int i = 0; i < TRACE_LANES; ++i) added += part[0][row][i];
            sum[0][row] = 1.0 / added;
        }
        __syncthreads();
        double mean_first = 0.0, mean_second = 0.0, mean_third = 0.0, mean_crossed = 0.0;
        EACH_NODE {
            held[i] *= sum[0][row];
            W[row][k] = (REAL)held[i];
#if SCALES
            const Node node = node_of(normal, u, scale[row], nodes[k], node_exp[k], P, h2, &log_root);
            const double r = node.retained, kept = 1.0 - r;  // q r
            double R = 0.0;
            for (int l = 0; l < SCALES; ++l) R += crossed[k * SCALES + l] * S[row][l];
            mean_first += held[i] * node.first;
            mean_second += held[i] * node.second;
            mean_third += held[i] * 0.5 * r * (node.signal * (6.0 * r * r - 6.0 * r + 1.0) - kept * (2.0 * r - 1.0));
            mean_crossed += held[i] * R;
#endif
        }
        part[1][row][lane] = mean_first; part[2][row][lane] = mean_second; part[3][row][lane] = mean_third; part[4][row][lane] = mean_crossed;
        __syncthreads();
        if (lane >= 1 && lane <= 4) {
            double added = 0.0;
            for (int i = 0; i < TRACE_LANES; ++i) added += part[lane][row][i];
            sum[lane][row] = added;
        }

        if (group < TRACE_GROUPS) {  // M w: two rows of M for this group's records
            REAL applied[2 * TRACE_EACH];
            for (int i = 0; i < 2 * TRACE_EACH; ++i) applied[i] = 0;
            const int one = 2 * two, other = one + 1 < NODES ? one + 1 : one;
            for (int k = 0; k < NODES; ++k) {
                const REAL first = M[one * NODES + k], second = M[other * NODES + k];
                for (int i = 0; i < TRACE_EACH; ++i) {
                    const int j = group * TRACE_EACH + i;
                    if (j < TRACE_ROWS) { const REAL w = W[j][k]; applied[2 * i] += first * w; applied[2 * i + 1] += second * w; }
                }
            }
            for (int i = 0; i < TRACE_EACH; ++i) {
                const int j = group * TRACE_EACH + i;
                if (j < TRACE_ROWS) { A[j][one] = applied[2 * i]; A[j][one + 1] = applied[2 * i + 1]; }
            }
        }
        __syncthreads();

        // ``inner`` twice: its mean first, then what it leaves
        double inner[TRACE_NODES], mean_inner = 0.0;
        EACH_NODE {
            double value = (double)M[k * NODES + k] - 2.0 * (double)A[row][k];
#if SCALES
            const Node node = node_of(normal, u, scale[row], nodes[k], node_exp[k], P, h2, &log_root);
            const double s = quadratic[row], f = node.first;
            double R = 0.0;
            for (int l = 0; l < SCALES; ++l) R += crossed[k * SCALES + l] * S[row][l];
            value += 2.0 * R * f + s * f * f + s * node.second - 2.0 * (R * sum[1][row] + f * sum[4][row] + s * f * sum[1][row]);
#endif
            inner[i] = value;
            mean_inner += held[i] * value;
        }
        part[5][row][lane] = mean_inner;
        __syncthreads();
        if (lane == 0) {
            double added = 0.0;
            for (int i = 0; i < TRACE_LANES; ++i) added += part[5][row][i];
            sum[5][row] = added;
        }
        __syncthreads();
        double slope = 0.0;
        EACH_NODE {
            const double left = held[i] * (inner[i] - sum[5][row]);
            in_eta[i] += share[row] * left;
#if SCALES
            const Node node = node_of(normal, u, scale[row], nodes[k], node_exp[k], P, h2, &log_root);
            double R = 0.0;
            for (int l = 0; l < SCALES; ++l) R += crossed[k * SCALES + l] * S[row][l];
            slope += node.first * left + 2.0 * (R + node.first * quadratic[row]) * held[i] * (node.second - sum[2][row]);
#endif
        }
#if SCALES
        part[0][row][lane] = slope;
        __syncthreads();
        if (lane == 0) {
            double added = quadratic[row] * sum[3][row];
            for (int i = 0; i < TRACE_LANES; ++i) added += part[0][row][i];
            sum[0][row] = share[row] * added;
        }
        __syncthreads();
        if (me < SCALES) for (int j = 0; j < TRACE_ROWS; ++j) in_theta += sum[0][j] * S[j][me];
#endif
        __syncthreads();
    }

    // each lane's nodes over the block's rows
    double* mine = out + (long long)blockIdx.x * (NODES + SCALES);
    for (int i = 0; i < TRACE_NODES; ++i) {
        part[0][row][lane] = in_eta[i];
        __syncthreads();
        const int k = lane + i * TRACE_LANES;
        if (row == 0 && k < NODES) {
            double added = 0.0;
            for (int j = 0; j < TRACE_ROWS; ++j) added += part[0][j][lane];
            mine[k] = added;
        }
        __syncthreads();
    }
#if SCALES
    if (me < SCALES) mine[NODES + me] = in_theta;
#endif
}

// Adds a run of pieces, each class's in their order, to the sums of their (task, class): ``parts`` is [piece][width], ``whole`` [task * class][width].
extern "C" __global__ void fold(
    const int runs, const int* __restrict__ target, const int* __restrict__ first, const int* __restrict__ end,
    const long long width, const double* __restrict__ parts, double* __restrict__ whole)
{
    const long long me = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (me >= runs * width) return;
    const int run = me / width;
    const long long entry = me % width;
    double added = whole[target[run] * width + entry];
    for (int piece = first[run]; piece < end[run]; ++piece) added += parts[piece * width + entry];
    whole[target[run] * width + entry] = added;
}

// Where ``rows`` left the sum of D_k D_l' of a class, from the class's start: the pair stands once, with its node groups in the order
// whose distance is at most SIDE / 2.
__device__ __forceinline__ int pair_at(int k, int l)
{
    int distance = l % SIDE - k % SIDE;
    if (distance < 0) distance += SIDE;
    if (distance > SIDE / 2 || (distance == 0 && k > l)) {
        const int kept = k; k = l; l = kept;
        distance = distance ? SIDE - distance : 0;
    }
    return THREADS * (16 * (distance % STEPS) + 4 * (k / SIDE) + l / SIDE) + k % SIDE + distance / STEPS * SIDE;
}

__device__ __forceinline__ int cross_at(const int k, const int column)
{
    return THREADS * (TILE + 2 + 4 * (column / GROUPS) + k / SIDE) + k % SIDE + column % GROUPS * SIDE;
}

// The gradient and Hessian in z = (eta_1, ..., eta_C, theta) from what ``rows`` summed up, one block a task: with g = sum D, a class's part in eta is
//     diag g - sum D D' - g pi' - pi g',
// where a shift of the whole log density changes nothing, so each row sums to zero, and so do the gradient and the columns with theta. The
// diagonal, and the entries of the class's ``heaviest`` node, are therefore the negative sums of the others: taken by themselves they would
// be differences of sums as large as the class.
// ``ends`` is [task][3]: the value, the sum of the terms' magnitudes, the records without a value. ``gradient`` is [task][classes NODES + SCALES], ``within``
// [task][class][NODES][NODES], ``between`` [task][class][NODES][SCALES], ``scales`` [task][SCALES][SCALES]. Per task 8 classes NODES (NODES +
// SCALES) bytes out and about as many in, 1 MB each way at 7 classes, 135 nodes and 20 columns: the memory is the limit.
extern "C" __global__ void curvature(
    const int classes, const double* __restrict__ whole, const double* __restrict__ density, const int* __restrict__ heaviest,
    double* __restrict__ ends, double* __restrict__ gradient, double* __restrict__ within, double* __restrict__ between, double* __restrict__ scales)
{
    const int task = blockIdx.x, me = threadIdx.x;
    double end = 0.0;
    double* slopes = gradient + (long long)task * (classes * NODES + SCALES);
#if SCALES
    double slope = 0.0, squares[SQUARES];
    for (int i = 0; i < SQUARES; ++i) squares[i] = 0.0;
#endif
    for (int c = 0; c < classes; ++c) {
        const long long place = (long long)task * classes + c;
        const double* sums = whole + place * OUT * THREADS;
        const double* pi = density + place * NODES;
        const double* g = sums + THREADS * TILE;
        const int heavy = heaviest[place];
        if (me < 3) end += sums[THREADS * (OUT - 1) + me];
        if (me < NODES) {
            double* line = within + (place * NODES + me) * NODES;
            const double mine = g[me], share = pi[me];
            double others = 0.0, slope_others = 0.0;
            for (int l = 0; l < NODES; ++l) if (l != me) {
                const double entry = -sums[pair_at(me, l)] - (mine * pi[l] + share * g[l]);
                line[l] = entry;
                others += entry;
                slope_others += g[l];
            }
            line[me] = -others;
            slopes[c * NODES + me] = me == heavy ? -slope_others : mine;
        }
#if SCALES
        double* border = between + place * NODES * SCALES;
        if (me < NODES && me != heavy) for (int l = 0; l < SCALES; ++l) border[me * SCALES + l] = sums[cross_at(me, l)];
        if (me < SCALES) {
            double others = 0.0;
            for (int k = 0; k < NODES; ++k) if (k != heavy) others += sums[cross_at(k, me)];
            border[heavy * SCALES + me] = -others;
            slope += sums[THREADS * (TILE + 1) + me];
        }
        for (int i = 0; i < SQUARES; ++i) squares[i] += sums[THREADS * (TILE + 2 + 4 * COLUMNS + i) + me];
#endif
    }
    if (me < 3) ends[3 * task + me] = end;
#if SCALES
    if (me < SCALES) slopes[classes * NODES + me] = slope;
    double* square = scales + (long long)task * SCALES * SCALES;
    for (int i = 0; i < SQUARES; ++i) {
        const int pair = me + i * THREADS, one = pair % DESIGN_SIDE, step = pair / DESIGN_SIDE, other = (one + step) % DESIGN_SIDE;
        if (step <= DESIGN_SIDE / 2 && one < SCALES && other < SCALES) square[one * SCALES + other] = square[other * SCALES + one] = squares[i];
    }
#endif
}
