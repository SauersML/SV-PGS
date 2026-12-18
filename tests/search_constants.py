"""Why each number of the search for the prior is this one. The search leaves the package, and this file goes in the same commit; everywhere else a number's reason
stands beside it (tests/test_no_arbitrary_constants.py)."""
REASONS: dict[str, set[float]] = {
    "band_solve.py": {
        # RANK: measured: so many independent directions had the 700 coefficients of a class density; it decides how many traits go side by side and nothing else
        150,
    },
    "card_sweep.py": {
        # _THREADS: a launch's threads: eight warps of 32, a power of two as the kernels' sums over a block need; no result depends on it
        256,
        # _DIRECTLY: where the two ways to multiply should take equally long on an A100: calculated from measured rates of memory and arithmetic, not measured itself. Both end at the same solution
        12,
        # CardSweeps.seat: a group's four sums, the three whole numbers kept of each disease, and the five numbers of a walked law
        4, 3, 5,
        # CardSweeps._step: the CUDA warp width (CUDA C++ Programming Guide, warpSize = 32)
        32,
    },
    "condensed_records.py": {
        # _fewest: Trefethen, Approximation Theory and Approximation Practice, Theorem 8.2: n Chebyshev points interpolate to 4 M rho^(1 - n) / (rho - 1)
        4.0,
        # _inside: the logarithm of the same theorem's 4 M / tolerance, its order at M = 1
        4.0,
        # _signal_order: log Z rises with a = h^2 / P at a rate in (0, 1/2), middle 1/4, and its phase at height beta is in (0, beta / 2), middle beta / 4 (the module docstring)
        0.25,
        # _scale_height: the phases of log Z at height y in s spread over atan T + a T / 4 with T = tan(y / 2) (the module docstring)
        0.25,
        # _scale_order: log Z moves with s = log(u P) at a rate in (-1/2, a / 8), half its width (1 + a / 4) / 4, and its phases at height y are in (-y / 2, a tan(y / 2) / 4) (the module docstring)
        0.25,
        # _cover: two points an axis are the fewest that keep a linear function, so no grid of a box with two widths has fewer than four
        4,
        # _MOMENT_PARTS: the most sums that one pass adds up side by side, enough to keep every worker busy; it changes the time and the last digits alone
        64,
        # _moments: another sum begins only for this many more records, so that few of them are not cut into sums shorter than their start; it changes the time and the last digits alone
        1024,
    },
    "device_sweep.py": {
        # PANEL: the CUDA warp width (CUDA C++ Programming Guide, warpSize = 32): one lane per panel member, and the shuffles reduce across it
        32,
        # GRAM_COLUMNS: panels whose columns are decoded together: a sixteenth of a decoding and a launch per panel, and three dense arrays of 512 columns, 1.2 GB at 100,000 people
        16,
        # PIECE_COLUMNS: the per-member ELBO pieces the host sweep returns: KL term, ||x||^2 v, and the KL pieces sizes
        3,
        # MAX_THREADS: CUDA's maximum threads per block (CUDA C++ Programming Guide, maxThreadsPerBlock = 1024 for every compute capability >= 2.0), a power of two as the tree reduction needs
        1024,
    },
    "engine_kernels.py": {
        # derivative_row_bytes: byte accounting of a derivative chunk's device row: its eight fields and three float64 inputs beside its two K outputs
        8, 3,
        # variant_derivatives: the eight per-row fields of prior_curvature._derivative_pieces (_DERIVATIVE_FIELDS)
        8,
        # _tilted_row_bytes: byte accounting of a chunk's device copies: its three float64 inputs (log u, P, h)
        3,
        # _objective_row_bytes: byte accounting of a chunk's device arrays: three float64 inputs, two outputs and the |log Z| temporary per row
        6,
    },
    "full_data_fit.py": {
        # _mode_mixture: merging two components moves their average by at most half their distance: (sqrt(4 / K) / 2)^2 = 1 / K, the draws' resolution
        4.0,
        # _over_variances: merging two components moves their average by at most half their distance: (sqrt(4 / K) / 2)^2 = 1 / K, the draws' resolution
        4.0,
        # _average_priors: merging two components moves their average by at most half their distance: (sqrt(4 / K) / 2)^2 = 1 / K, the draws' resolution
        4.0,
    },
    "line_integrals.py": {
        # _QUADPACK_RELATIVE_FLOOR: QUADPACK / scipy.integrate.quad: epsrel must exceed 50 x machine epsilon
        50.0,
        # _KRONROD_NODES: QUADPACK dqk15i (Piessens, de Doncker-Kapenga, Ueberhuber and Kahaner 1983): the 15-point Kronrod rule and its embedded 7-point Gauss rule
        0.9914553711208126, 0.9491079123427585, 0.8648644233597691, 0.7415311855993945, 0.5860872354676911, 0.4058451513773972, 0.20778495500789848,
        # _KRONROD_WEIGHTS: QUADPACK dqk15i (Piessens, de Doncker-Kapenga, Ueberhuber and Kahaner 1983): the 15-point Kronrod rule and its embedded 7-point Gauss rule
        0.022935322010529224, 0.06309209262997856, 0.10479001032225019, 0.14065325971552592, 0.1690047266392679, 0.19035057806478542, 0.20443294007529889, 0.20948214108472782,
        # _GAUSS_WEIGHTS: QUADPACK dqk15i (Piessens, de Doncker-Kapenga, Ueberhuber and Kahaner 1983): the 15-point Kronrod rule and its embedded 7-point Gauss rule
        0.1294849661688697, 0.27970539148927664, 0.3818300505051189, 0.4179591836734694,
        # _QUADPACK_ERROR_SCALE: QUADPACK's local error estimate: err = asc min(1, (200 |K - G| / asc)^1.5) (dqk15i)
        200.0,
        # _QUADPACK_ERROR_POWER: QUADPACK's local error estimate: err = asc min(1, (200 |K - G| / asc)^1.5) (dqk15i)
        1.5,
        # _moving_line_sum: byte accounting of a (row, step) pair on the device: its three float64 outputs (log Z, mean, variance) beside its inputs
        3,
        # _ARTANH_SERIES: log(m) = 2 artanh(f), f = (m - 1) / (m + 1): for |f| <= 0.172 the series' terms past f^21 / 21 are below 1e-17, under half an fp64 rounding of the sum
        11,
    },
    "looked_up_records.py": {
        # _TOGETHER: records of one cell multiplied together, eight vectors of eight; it orders the terms of a sum and changes nothing else
        64,
        # _NEAR: records sorted by their cell together, whose rows of 20 design columns are 320 KiB, in a second-level cache; it orders the terms of a sum and changes nothing else
        2048,
        # _PARTS: parts of the records summed apart, as many whatever the threads; it orders the terms of a sum and changes nothing else
        256,
        # _ROWS: rows that _point_sums and _point_forms name (a to h); it orders the terms of a sum and changes nothing else
        8,
        # _PLACES: the most places looked up in one pass over the records; it changes no result
        64,
        # _HELD: the numbers held for the points at least, 256 MiB; what is not held is made again, so it changes no result
        25,
        # _KEY_BITS: bits of one whole number for a cell, which leaves 23 for its stretch and width
        40,
        # _EXP_TAYLOR: Taylor terms of exp to r^13 / 13!, below 1e-17 of 1 from the next on where |r| <= log(2) / 2
        14,
        # _FRACTION_BITS: IEEE 754 binary64: 52 fraction bits
        52,
        # _EXPONENT_BIAS: IEEE 754 binary64: the exponent is stored plus 1023
        1023.0,
        # _ARTANH_TAYLOR: Taylor terms of 2 artanh f to f^20 / 21, below 1e-17 from the next on where f^2 <= 0.0295
        11,
        # _TRACE: the names of what a pass gives, which count the derivatives in s it takes
        3,
        # _stretch: the third derivative's 3! of Cauchy's estimate, and 5!! = 1 3 5 of Markov's inequality for a third derivative: the third derivative of p is at most n^2 (n^2 - 1) (n^2 - 4) / 5!! max |p| on [-1, 1] at degree n
        3, 15.0,
        # _polynomials: float64 values in a 64-byte cache line, to whose multiple a batch is filled with zeros
        7, 8,
        # _derive: three rows to work in
        3,
    },
    "mean_field.py": {
        # law_moments: central moments of a Gaussian mixture from its components: E[(d + sqrt(c) Z)^3] = d^3 + 3 d c, E[(d + sqrt(c) Z)^4] = d^4 + 6 d^2 c + 3 c^2
        3.0, 6.0,
        # tilted_laws: what tilted_law returns: the log normalizer, the mean, the variance, the third and fourth central moments
        5,
    },
    "own_process.py": {
        # _MOST_FILES: Linux's SCM_MAX_FD, the most open files of a message
        253,
    },
    "prior_curvature.py": {
        # _derivative_rows: d Var / dh of a normal mixture: E[(mu - m)^3] + 3 E[c (mu - m)] (third central moment of a Gaussian mixture)
        3.0,
        # _derivative_chunk: allocation rounding of a derivative chunk: three outputs (fields, mean-density, second-density), three gathered inputs (scale, precision, shift), and the improper flag, each at most one CuPy allocation quantum beyond the row-byte account
        7,
    },
    "prior_evidence.py": {
        # _correction_slopes: a central difference of values known to e: truncation h^2 s / 6 against e / h, least at h = (3 e / s)^(1/3)
        3.0, 6.0,
    },
    "prior_search.py": {
        # _stationarity.along: a central difference of slopes known to E: truncation h^2 s / 6 against E / h, least at h = (3 E / s)^(1/3)
        3.0, 6.0,
        # _stationarity: the quadratic formula for the slopes error scale t that meets the budget: gamma t^2 + beta t - room = 0, t = 2 room / (beta + sqrt(beta^2 + 4 gamma room))
        4.0,
        # _path_gain: the trapezoid rule's Euler-Maclaurin end correction: (g_start + g_end)'s / 2 + s'(B_end - B_start) s / 12, exact for a quartic along s
        12.0,
        # _halved_reach: the maximum of the quadratic model s f + c f^2 with c < 0 is s^2 / (4 |c|), at f = s / (2 |c|)
        4.0,
        # _cubic_maximum: the cubic a + b s + c s^2 + d s^3 through two values and slopes: c = (3 chord - 2 b - b1) / w, and its slope b + 2 c s + 3 d s^2
        3.0,
        # _Search._decide: a certificate adds four pieces, so each has a quarter of the tolerance where they are equal: no place is asked for more before a trial leaves it
        0.25,
        # _Search._segment_reach: the maximum of the quadratic model s f + c f^2 with c < 0 is s^2 / (4 |c|), at f = s / (2 |c|)
        4.0,
    },
    "scale_mixture.py": {
        # ROUGHNESS_ORDER: third-difference roughness: its null space is a normal log-density, the proper lambda = infinity limit
        3,
        # kernel_floor: |log L| <= v|h^2 - P|/2 + (vP)^2/4, the second-order bound; its root in the stable form 2c/(b + sqrt(b^2 + 4ac))
        0.25, 4.0,
        # _legendre_functionals: a quadratic (the Legendre P0..P2 span) needs three nodes
        3,
        # halved_lattice: halving midpoint cells of width h keeps the original boundaries: the first child midpoint is t0 - h/2 + (h/2)/2 = t0 - h/4
        0.25,
    },
    "tilted_laws.py": {
        # _ROW_INTERMEDIATES: byte accounting: the (rows x K) float64 arrays alive at once in a chunk
        20,
        # _KernelRows.derivatives: the recursion A_(n+1) = r A_n - r(1 - r) A_n', B_(n+1) = -r(1 - r) B_n' for d^n log Z_k / d eta^n (_components' docstring)
        6.0,
        # _KernelRows.components: log Z_j's rounding bound: each node's term x_k = log pi_k - log(1 + vP)/2 + h^2 c/2 is four rounded operations on its pieces (tests/test_engine_verification._objective_rounding, the harness's own bound)
        4.0,
        # _HELD_ARRAYS_PER_ROW_SET: the p x K arrays one held _KernelRows set keeps: its six forms and the three derivatives once formed
        9,
        # _LOOKED_UP: eps^(3/4) = 1.8e-12 nats a record, 2e-5 at ten million, under a hundredth of the tolerance a search is given
        0.75,
        # _ROWS_TOGETHER: the records whose products are written out as one sum: with a sum loaded and stored once for eight terms the arithmetic outweighs the memory; no result depends on it past its rounding
        8,
        # _RECORD_PARTS: the parts a pass over records sums apart, a multiple of the usual processor counts: 64 sums of nodes x nodes are 9 MB at 135 nodes; no result depends on it past its rounding
        64,
        # _responses: the recursion of _KernelRows.derivatives
        6.0,
        # _spend_pass: a log line at every tenth of a plan's passes; no fit reads it
        10,
        # _EXP_TAYLOR: the Taylor terms of exp(r) to r^13 / 13!: for |r| <= log(2) / 2 the rest is below 1e-17, under half an fp64 rounding of the sum
        14,
        # _FRACTION_BITS: IEEE 754 binary64: 52 fraction bits
        52,
        # _EXPONENT_BIAS: IEEE 754 binary64: the exponent field holds the exponent plus 1023
        1023.0,
    },
    "wide_sweeps.py": {
        # _BESIDE: blocks between two moves of the residuals: with 20,000 people, 20,000 records and eight yes/no traits four needed 11.5 passes to within .001 where one needed 10.6, and the people's arrays cross the card's memory a quarter as often (`wide_blocks` in benchmarks/ANSWERED.md)
        4,
        # WHOLE: the kernels' own cut, WHOLE in cuda/genotypes.cu: two pieces of eleven digits
        -21,
        # codes_bytes: the arrays with one entry a record: four of int32 and two of float32, and three of eight bytes
        6, 3,
    },
}

# Chosen by hand, each with what would replace it.
BY_HAND: dict[str, set[float]] = {
    "full_data_fit.py": {
        # EB_PASSES: a work allowance for an empirical Bayes that never certifies (chr22 T2D's walk spent 10,252 sweeps), sized from the round's 75 minutes of EB at ~1 s a sweep less the mode mixture: derive it from the run's own time budget and measured seconds per sweep, or replace the walk's cause in prior_search
        3000,
        # MODE_ORDERS: the random orders of a mode search, from one trait of 100,000 people: try orders until the average's own error, which the certificate reports, is below what the scorer needs
        16,
    },
    "place_weights.py": {
        # STRETCH: the records read at once before neighbours may share their weights, where r2 was flat from 256 to 2,048: let the places begin at single records
        512,
    },
    "prior_evidence.py": {
        # _maximize_coefficients: the trust-region gain-ratio thresholds and radius factors are the illustrative defaults of Algorithm 4.1 (any eta in [0, 1/4) converges): set the radius from the accuracy of the model itself (the cubic-term bound) instead
        0.75, 0.25,
        # _ascend_evidence: the trust-region gain-ratio thresholds and radius factors are the illustrative defaults of Algorithm 4.1 (any eta in [0, 1/4) converges): set the radius from the accuracy of the model itself (the cubic-term bound) instead
        0.25, 0.75,
    },
    "prior_search.py": {
        # EB_STALL_TRIALS: a no-progress budget for an empirical Bayes that walks outside every basin (the whole-genome arms reached plans 2-5 after 2-4 h of EB without a certified rise, about 45 minutes a trial), twice the longest run of trials without a certified rise in a CPU fixture fit that certified (4 [sim]): derive it from the run's time budget, or replace the walk's cause in prior_search
        8,
    },
    "tilted_laws.py": {
        # PLAN_PASSES: a work allowance for one plan of an empirical Bayes, whose loops end in exact arithmetic but after no known number of rounds, seven times the most that a traced plan which ended by itself has taken (7,275 [sim]): bound each loop's rounds by what its next round can gain instead
        50000,
    },
}
