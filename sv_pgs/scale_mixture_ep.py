"""The variant side of the one model's empirical Bayes fit.

Stage 2 approximates the posterior of the effects by a product q(beta) =
prod_j q_j and finds its fixed point on the exact full-data operator
(``full_data_fit``); everything that involves the prior is here.

Prior. Each effect is a continuous Gaussian scale mixture,

    beta_j ~ integral g_c(t) N(0, u_j e^t) dt,   log u_j = o_j + d_j' theta,

with no point mass at zero.
- g_c, class c's mixing density over t = log s, is a continuous function
  learned nonparametrically, held as its log values eta_ck at the nodes of a
  uniform lattice. On its finite working interval each node represents an
  equal-width midpoint cell, so node k carries pi_ck = softmax(eta_c)_k.
  Refinement bisects those cells without moving the integration boundaries.
- The classes share one density shape: eta_c = eta_bar + delta_c. Roughness,
  the integral of eta'''(t)^2 (``ROUGHNESS_ORDER``), is penalized in its
  lattice form lambda h^-5 ||D3 eta||^2, so lambda does not depend on the
  spacing h: one learned weight on eta_bar and one per class on delta_c. The
  penalty's null space is the quadratics, so as a weight grows log g tends to
  a concave quadratic, a log-normal mixing density proper on the real line;
  lower orders tend to an exponential in t, whose mass depends on where the
  lattice ends. Linear log-tails carry no penalty, so heavy tails stay free.
- A deviation's null-space part, its location and width offsets (the Legendre
  P1 and P2 coefficients over the kernel range), has a Gaussian pooling prior
  with mean zero and a learned precision: eta_bar carries the common location,
  so there is no separate class level, and a class's scale is its deviation's
  location. The kernel range [floor, top] comes from the data, so neither
  offset depends on the lattice's spacing or extent.
- eta_bar's own null space (the log-normal limit's location and width) is
  profiled (the Schur-complement form of the evidence below): integrating it
  under a flat prior diverges where the likelihood tends to a positive
  constant, and makes the evidence grid-dependent.
- Every weight lives in (0, infinity], with one exact edge: at infinity the
  block's penalized directions are zero. There is no lambda = 0 edge (lead
  ruling): dropping a block profiles its directions under a flat prior, a
  different and improper model whose value bounds every proper-prior V from
  above, while V itself falls without bound as lambda -> 0 (slope r_i / 2 in
  log lambda). The low end of a weight's range is its resolvable bound.
- The lattice is a quadrature rule: its floor, top, spacing and extent are
  derived from the data and a tolerance (``kernel_floor``, ``kernel_top``,
  ``spacing_bound``). Below the floor every kernel is flat to
  that tolerance (log Z's error there is bounded), but each node keeps its own
  variance v = u e^t in the kernel, so a density with its mass below the floor
  is a near-zero effect, never a point mass at zero.
- o_j is the unit offset, log Var(D_j) of the stored column D_j, a calibrated
  conditional mean of its genotype (``imputation_reliability``), with
  coefficient exactly 1 by derivation: the prior is on the raw effect per
  unit of the true genotype, and a standardized column carries sd(D_j) of it.
  To it a fit adds two numbers, each learned before anything else of the
  prior (``fit_shift``): the slope over log Var(G_j), where 0 is one variance
  per allele and -1 one per standardized genotype, and the structural
  variants' own log variance.
- d_j is the annotation row centred within its class; theta splits into
  groups, each with a penalty matrix and a learned weight.

Cavities. What the data and the other effects say about effect j is a Gaussian
likelihood N(beta; h_j / P_j, 1 / P_j), written through its precision P_j and
shift h_j; q_j is the prior times it, normalized by Z_j. At node k the
integrand integrates to

    Z_jk = (1 + v P)^(-1/2) exp(h^2 v / (2 (1 + v P))),   v = u_j e^t_k,

and given t_k it is Gaussian with mean h c_k and variance c_k = v / (1 + v P).

Empirical Bayes. At fixed cavities, the evidence's dependence on the prior is
sum_j log Z_j. The coefficients x (eta_bar, the deviations,
theta) maximize it minus the penalties, by Newton on the observed Hessian
where it is negative definite and on its spectrum's magnitudes elsewhere (the
objective is not concave in log g). The penalty weights lambda maximize the
Laplace marginal likelihood of x,

    V(rho) = F(x_rho) + 1/2 log|S_rho|_+ - 1/2 log|-H(x_rho)| + 1/2 log|N'(-H(x_rho))N|,

with rho = log lambda, x_rho the penalized maximizer, H its observed Hessian
and N a basis of any directions no block penalizes (an annotation smooth's
linear part), which are
profiled as fixed effects: integrating them under a flat prior diverges
where the likelihood tends to a positive constant. Its gradient is exact:
dx/drho through the observed Hessian, and the change of H with x through the
third derivatives of log Z. Across the outer loop the curvature is the one
with the fixed point re-solved; at fixed cavities it is H.

Outer loop (``fit_hyperparameters``). At a fixed point the evidence's
gradient in x is the fixed-cavity one, and its negative Hessian is the total
curvature B + S, with the cavities re-solved (``curvature_correction``). The loop
ascends one function, V(rho), with x its inner solve: the weights and x move
jointly to the maximum of V's local model (``hyper_step`` on the anchored
objective), accepted on V's realized gain above the tolerance, and x alone by
Newton on B + S at fixed weights, each step taken where E - P at the next fixed
point rises, or does not fall and the two gradients along it say it rises. It never moves by the fixed-cavity maximizer: that EM step solves
with A + S, and it overshoots where (A + S)^-1 (B + S) exceeds 2.

Every derivative is computed in z = (eta_1, ..., eta_C, theta), where each variant's log Z_j depends on its
class's eta_c and its own log u_j, and carried to x by the linear map M.

Noise. A quantitative trait's residual variance maximizes the evidence bound with q held:
sigma^2 = (|r|^2 + sum_j |x_j|^2 v_j) / (n - k), with r the residual at q's mean, v_j q's variances and the
covariates' flat prior removing k.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import hashlib
import weakref
from dataclasses import dataclass, field, replace
from decimal import Decimal
from types import ModuleType
from typing import Callable, Generator, Iterator, NamedTuple, Protocol, Sequence

import math
import time

import numba
import numpy as np
from scipy import sparse
from scipy.interpolate import make_interp_spline
from scipy.linalg import qr, solve_triangular
from scipy.optimize import brentq
from scipy.special import log_ndtr

from sv_pgs import engine_kernels, memory_broker
from sv_pgs._typing import F64Array, I64Array
from sv_pgs.compiled import compiled
from sv_pgs.condensed_records import condense
from sv_pgs.host_kernels import _block_side, _launch_blas, product as dense_product, row_kernel, workers_for
from sv_pgs.looked_up_records import LookedUpRecords
from sv_pgs.memory_broker import _CUPY_ALLOCATION_ALIGNMENT, HOST_PIECE_BYTES, current_broker, device_pool, grantable, piece_rows, to_host
from sv_pgs.phase_timer import part, timing
from sv_pgs.progress import log

_EPSILON = float(np.finfo(np.float64).eps)
# Half of double precision: the resolution of a quantity whose square is compared at eps.
_HALF_PRECISION = _EPSILON**0.5
# The mixing density's roughness penalty: the integral of its squared derivative of this order, with a learned
# weight. Third order is derived: its null space, the quadratics (a normal density in log s), is the only lambda =
# infinity limit that is proper on the real line and does not move with the range (<= 1e-4 nats when the range
# doubles or quadruples; the first- and second-order limits move by 4-100 nats).
ROUGHNESS_ORDER = 3
# At most this many (rows x K) float64 arrays are alive at once in a chunk: the nine of its ``_KernelRows``, the
# responsibilities, and what a pass forms from them.
_ROW_INTERMEDIATES = 20
# QUADPACK's relative accuracy is bounded below by 50 eps (scipy.integrate.quad raises under it).
_QUADPACK_RELATIVE_FLOOR = 50.0 * _EPSILON
# QUADPACK's QK15I (dqk15i, Piessens et al. 1983): the 15-point Kronrod nodes on [0, 1) and their weights, with the
# embedded 7-point Gauss rule's weights at the same nodes (zero where a node is Kronrod's alone), and its error
# estimate's scale and power: err = asc min(1, (200 |K - G| / asc)^1.5).
_KRONROD_NODES = np.array([
    0.991455371120812639206854697526329, 0.949107912342758524526189684047851, 0.864864423359769072789712788640926,
    0.741531185599394439863864773280788, 0.586087235467691130294144845693013, 0.405845151377397166906606412076961,
    0.207784955007898467600689403773245, 0.0,
])
_KRONROD_WEIGHTS = np.array([
    0.022935322010529224963732008058970, 0.063092092629978553290700663189204, 0.104790010322250183839876322541518,
    0.140653259715525918745189590510238, 0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
    0.204432940075298892414161999234649, 0.209482141084727828012999174891714,
])
_GAUSS_WEIGHTS = np.array([
    0.0, 0.129484966168869693270611432679082, 0.0, 0.279705391489276667901467771423780, 0.0,
    0.381830050505118944950369775488975, 0.0, 0.417959183673469387755102040816327,
])
_QUADPACK_ERROR_SCALE = 200.0
_QUADPACK_ERROR_POWER = 1.5
# The rule's first nodes on a half-line, t = (1 - u) / u falling towards 0, and the log of the unit normal's mass in the
# cell from each of them to the next, the last cell ending at 0.
_GAUSSIAN_INTEGRAL = float(np.sqrt(2.0 * np.pi))
_FIRST_STEPS = np.concatenate([1.0 + _KRONROD_NODES[:-1], 1.0 - _KRONROD_NODES[::-1]]) / np.concatenate([1.0 - _KRONROD_NODES[:-1], 1.0 + _KRONROD_NODES[::-1]])
_FIRST_LOG_MASSES = log_ndtr(-np.append(_FIRST_STEPS[1:], 0.0))
_FIRST_LOG_MASSES += np.log1p(-np.exp(log_ndtr(-_FIRST_STEPS) - _FIRST_LOG_MASSES))
_FIRST_WIDTHS = -np.diff(_FIRST_STEPS, append=0.0)
EB_STALL_TRIALS = 8
"""The trials (fixed points of a joint or inner step) a model's empirical Bayes may take in a row with no certified rise
of V (no step accepted into a certified state: ``fit_hyperparameters``) before it ends where it is, uncertified. The
loop's own endings do not bound a walk outside every basin: the whole-genome arms reached plans 2-5 after 2-4 h of
EB without one, at about 45 minutes a trial [real]. On the CPU fixtures the longest such run in a fit that certified
was 4 trials and the walks that never certified ran 35-38 [sim]; twice the first. A start far outside every basin can
take longer: the normal-means fixture from smoothing weights 2.0 walks 17 trials before its first certified rise [sim],
and its test raises the budget. It is also the number of polished places in a row that a search may plan from while V
stays within their errors of the place it last rose to."""
PLAN_PASSES = 50_000
"""The passes over the records, each the objective at one x, that a model may take between two fixed points. Every loop of a
plan ends in exact arithmetic, most of them because each round has to gain more than the tolerance or the rounding, but nothing
says after how many rounds: plans have run until their job ended. A plan that spends this ends the model's empirical Bayes where
it stands, uncertified (``PlanTooLong``)."""


@dataclass(frozen=True)
class AnnotationGroup:
    """Annotation columns that share one smoothing weight, their penalty matrix, and the annotation they come from."""

    columns: I64Array
    penalty: F64Array
    name: str = ""


@dataclass(frozen=True)
class SmoothingBlock:
    """One learned penalty weight: its coordinates in x and the square-root factor R of its matrix R'R there.

    Blocks with the same coordinates add up to one total penalty on them. Penalty
    values are ||R x||^2, never x'(R'R)x, which rounding can make negative when
    x is large in the null space.
    """

    name: str
    coordinates: I64Array
    factor: F64Array

    @property
    def matrix(self) -> F64Array:
        return self.factor.T @ self.factor


@dataclass(frozen=True)
class ScaleMixturePrior:
    """Everything about the prior except the fitted hyperparameters. Build it with ``scale_mixture_prior``.

    ``scale_design`` is the class-centred annotation design (p, F), over theta, followed by the uncentred level columns
    of ``offset_groups`` when there are any (see ``scale_mixture_prior``); ``coefficient_map`` is M, from x to z.
    """

    class_index: I64Array
    class_count: int
    class_rows: tuple[I64Array, ...]
    log_variance_offset: F64Array
    scale_design: F64Array
    annotation_groups: tuple[AnnotationGroup, ...]
    log_variance_grid: F64Array
    kernel_floor: float
    kernel_top: float
    coefficient_map: F64Array
    smoothing_blocks: tuple[SmoothingBlock, ...]
    pooled_size: int
    null_basis: F64Array
    offset_groups: I64Array | None = None
    # The evidence's local model about the fixed point whose cavities the objective uses (``_Anchor``); set only
    # inside ``hyper_step``, which searches that model.
    anchor: _Anchor | None = None

    @property
    def level_size(self) -> int:
        """The number of level coordinates (G - 1 for G offset groups), the last columns of ``scale_design``."""
        return 0 if self.offset_groups is None else int(np.unique(self.offset_groups).shape[0]) - 1

    @property
    def variant_count(self) -> int:
        return int(self.class_index.shape[0])

    @property
    def grid_size(self) -> int:
        return int(self.log_variance_grid.shape[0])

    @property
    def scale_size(self) -> int:
        return int(self.scale_design.shape[1])

    @property
    def density_size(self) -> int:
        return self.class_count * self.grid_size

    @property
    def coefficient_size(self) -> int:
        return int(self.coefficient_map.shape[1])

    @functools.cached_property
    def penalized_directions(self) -> F64Array:
        return _null_complement(self.null_basis)

    @functools.cached_property
    def stacked_factors(self) -> F64Array:
        """The blocks' factors R_i one below the other, over the ``penalized_directions``."""
        directions = self.penalized_directions
        return np.vstack([np.zeros((0, directions.shape[1])), *(block.factor @ directions[block.coordinates] for block in self.smoothing_blocks)])

    @functools.cached_property
    def stacked_log_determinant(self) -> float:
        """log|M'M| of square ``stacked_factors`` M, each row at unit length: the rows' own scales can be far apart."""
        lengths = np.linalg.norm(self.stacked_factors, axis=1)
        return 2.0 * float(np.linalg.slogdet(self.stacked_factors / lengths[:, None])[1] + np.sum(np.log(lengths)))


@dataclass(frozen=True)
class MixtureHyperparameters:
    """x, the packed coefficients, and rho, one log penalty weight per ``prior.smoothing_blocks``."""

    coefficients: F64Array
    log_smoothing: F64Array


@dataclass(frozen=True)
class Cavity:
    precision: F64Array
    shift: F64Array


@dataclass(frozen=True)
class TiltedMoments:
    log_normalizer: F64Array
    mean: F64Array
    variance: F64Array


@dataclass(frozen=True)
class HyperStep:
    """The result of one empirical-Bayes step at fixed cavities.

    ``evidence`` is V at the returned hyperparameters, and ``smoothing_gradient`` the largest |dV/drho| over
    weights not held at an edge or a bound of their range, from V's analytic
    gradient; ``stationarity_steps`` are the curvature's difference steps,
    ``stationarity_errors`` the gradient's error bounds, and ``stationarity_gain`` the weights' remaining gain
    (``_stationarity``: their Newton decrement, plus what a fold lets them climb; at most the tolerance when the
    step certified), with its parts ``stationarity_floor`` (the gain with exact correction slopes),
    ``stationarity_decrement`` (1/2 g'K^-1 g) and ``stationarity_fold`` (the folded weights'). ``tighten(budget)``
    re-checks the stationarity at the returned weights with the bound tightened to ``budget``, with no new search
    (None where that check finds a better side or no finite bound).
    """

    hyperparameters: MixtureHyperparameters
    evidence: float
    smoothing_gradient: float
    stationarity_steps: F64Array
    stationarity_errors: F64Array
    stationarity_gain: float
    stationarity_floor: float = np.inf
    stationarity_decrement: float = np.inf
    stationarity_fold: float = np.inf
    tighten: Callable[[float], "HyperStep | None"] | None = None
    # ``resolve(budget, C)``: this step with V at its returned weights certified to ``budget``, where a decision needs it.
    resolve: Callable[[float, "CurvatureCorrection"], "HyperStep | None"] | None = None
    # How the effects act together at this step's x, and this step with V at that (``hyper_step``).
    measured: Callable[[], "tuple[float, HyperStep] | None"] | None = None
    # Local numerical diagnostic for approximate evidence, not a joint log-normalizer error bound.
    evidence_error: float = 0.0
    # The weights for which V had a value at a finite place in this step's search (``_maximize_evidence``).
    tried: frozenset[int] = frozenset()


# ------------------------------------------------------------------ the lattice


def _sum_to_zero_rows(rows: I64Array, size: int) -> F64Array:
    """Rows ``rows`` of the orthonormal Helmert basis of the vectors of length ``size`` that sum to zero: the coordinates of the
    lattice and of the levels (offset groups, factor levels), whose count can reach tens of thousands. In closed form: entry (i, k)
    is 1 / sqrt(k (k + 1)) for i < k, -k / sqrt(k (k + 1)) for i = k and 0 beyond, with k = 1..size - 1. A decomposition would give
    another basis on another processor, and coefficients saved in one name no density in the other. Only the requested rows are formed."""
    index = np.asarray(rows, dtype=np.int64)
    order = np.arange(1, size, dtype=np.float64)
    norm = 1.0 / np.sqrt(order * (order + 1.0))
    column = np.arange(1, size)[None, :]
    position = index[:, None]
    return np.where(position < column, norm[None, :], np.where(position == column, -order[None, :] * norm[None, :], 0.0))


def roughness_factor(size: int, spacing: float, order: int) -> F64Array:
    """R with ||R eta||^2 = h^-(2 order - 1) ||D_order eta||^2, the lattice form of the integral of eta^(order)(t)^2."""
    return np.diff(np.eye(size), n=order, axis=0) / spacing ** (order - 0.5)


def kernel_floor(single_precision: F64Array, single_shift: F64Array, log_scale_values: F64Array, tolerance: float) -> float:
    """t_min: below it every kernel is flat, and replacing it by 1 moves sum_j log Z_j by at most ``tolerance``.

    |log L_j| <= v |h^2 - P| / 2 + (v P)^2 / 4 with v = u_j s, so sum_j of the bound is
    A1 s + A2 s^2; its root at ``tolerance`` is taken in the stable form.
    """
    scale = np.exp(log_scale_values)
    linear = 0.5 * float(np.sum(scale * np.abs(np.square(single_shift) - single_precision)))
    quadratic = 0.25 * float(np.sum(np.square(scale * single_precision)))
    return float(np.log(2.0 * tolerance / (linear + np.sqrt(linear * linear + 4.0 * quadratic * tolerance))))


def kernel_top(single_precision: F64Array, single_shift: F64Array, log_scale_values: F64Array, floor: float) -> float:
    """The largest kernel mode, log((h^2 - P) / (P^2 u)); every kernel decreases beyond it. The floor when none has a mode."""
    signal = np.square(single_shift) > single_precision
    if not np.any(signal):
        return floor
    precision = single_precision[signal]
    modes = np.log((np.square(single_shift[signal]) - precision) / np.square(precision)) - log_scale_values[signal]
    return float(max(floor, np.max(modes)))


def spacing_bound(majorant_ratio_sum: float, tolerance: float) -> float:
    """h <= pi^2 / ln(1 + 2 sum_j M_j / Z_j / tolerance): the trapezoid error on the strip |Im t| < pi/2."""
    return float(np.pi**2 / np.log1p(2.0 * majorant_ratio_sum / tolerance))


def derived_lattice(
    single_precision: F64Array, single_shift: F64Array, log_scale_values: F64Array, tolerance: float, highest: float = np.inf,
) -> tuple[F64Array, float, float]:
    """The start lattice (nodes, floor, top) from each effect's own likelihood exp(-P beta^2 / 2 + h beta).

    The floor and top are ``kernel_floor`` and ``kernel_top`` at ``tolerance``; the spacing is
    ``spacing_bound`` with every M_j / Z_j at its minimum of one (a fit refines it against the fitted
    density by ``halved_lattice``); the lattice reaches past the kernel range by the range's own width on
    each side, which the start density's tails (``initial_hyperparameters``) leave empty to double precision. It ends at ``highest``
    where that and the top lie below its upper end.
    """
    floor = kernel_floor(single_precision, single_shift, log_scale_values, tolerance)
    top = kernel_top(single_precision, single_shift, log_scale_values, floor)
    spacing = spacing_bound(float(np.asarray(single_precision).shape[0]), tolerance)
    # Where no effect clears the noise the kernel range is empty (floor = top), and the lattice still needs more
    # nodes than the roughness order to carry a density: half the order in spacings on each side gives order + 1.
    width = max(top - floor, 0.5 * ROUGHNESS_ORDER * spacing)
    return np.arange(floor - width, min(top + width, max(top, highest)) + spacing, spacing), floor, top


def _legendre_functionals(nodes: F64Array, floor: float, top: float, degree_count: int) -> F64Array:
    """(degree_count, K): node weights of a function's Legendre P1..P_degree_count coefficients over [floor, top].

    These are the polynomial parts a roughness penalty of order degree_count + 1 cannot see, beyond the
    constant that normalization removes. Trapezoid weights over the nodes inside the range (at least three
    nearest its centre when it is narrower) keep them independent of the spacing and of the lattice's extent.
    """
    distance = np.abs(nodes - 0.5 * (floor + top))
    inside = (nodes >= floor) & (nodes <= top)
    if int(inside.sum()) < 3:
        inside = distance <= np.sort(distance)[2]
    covered = nodes[inside]
    centre = 0.5 * (covered[0] + covered[-1])
    half = 0.5 * (covered[-1] - covered[0])
    standardized = (covered - centre) / half
    weights = np.full(covered.shape[0], covered[1] - covered[0])
    weights[[0, -1]] *= 0.5
    functionals = np.zeros((degree_count, nodes.shape[0]))
    for degree in range(1, degree_count + 1):
        polynomial = np.polynomial.legendre.Legendre.basis(degree)(standardized)
        functionals[degree - 1, inside] = (2 * degree + 1) / (2.0 * half) * weights * polynomial
    return functionals


def scale_mixture_prior(
    *,
    class_index: I64Array,
    log_variance_offset: F64Array,
    annotation_design: F64Array,
    annotation_groups: Sequence[AnnotationGroup],
    nodes: F64Array,
    floor: float,
    top: float,
    offset_groups: I64Array | None = None,
) -> ScaleMixturePrior:
    """Validate and centre the prior's inputs and lay out x; every class in 0..C-1 must have a member.

    ``offset_groups`` (one group index per variant, e.g. its gene) gives each group a learned level: a shift l_g of every
    one of its variants' log prior variance, the same whatever their class. The levels sum to zero over the groups,
    unweighted (the class densities' locations carry the common location, and each class's location absorbs its own
    composition-weighted mean level, which is identified: do not re-centre the levels by weight), and have a Gaussian
    prior with one learned precision (ridge I on sum-to-zero coordinates); they enter log u_j uncentred, as the last G - 1 scale coefficients. They are identified
    against the classes' locations when the groups and classes connect: a common shift of the levels is the only
    direction they share, and sum-to-zero removes it.

    ``nodes`` is the uniform lattice in t; below ``floor`` the kernel is flat to the lattice's tolerance (each node
    still takes its own variance), and [floor, top] is the kernel range. x is laid out as (eta_bar in
    sum-to-zero coordinates, each class's deviation delta_c in the same
    coordinates when there are several classes, theta).
    """
    classes = np.asarray(class_index, dtype=np.int64)
    class_count = int(classes.max()) + 1
    class_sizes = np.bincount(classes, minlength=class_count)
    if np.any(class_sizes == 0):
        raise ValueError("every class index below the largest must have a member")
    design = np.array(annotation_design, dtype=np.float64, copy=True)
    if design.shape[0] != classes.shape[0]:
        raise ValueError("the annotation design needs one row per variant")
    order = np.argsort(classes, kind="stable")
    class_rows = tuple(np.split(order, np.cumsum(class_sizes)[:-1]))
    for rows in class_rows:
        design[rows] -= design[rows].mean(axis=0)
    covered = np.concatenate([group.columns for group in annotation_groups]) if annotation_groups else np.zeros(0, np.int64)
    if not np.array_equal(np.sort(covered), np.arange(design.shape[1])):
        raise ValueError("annotation groups must cover every design column exactly once")
    if design.shape[1]:
        eigenvalues = np.linalg.eigvalsh(design.T @ design)
        if eigenvalues[0] <= _EPSILON * design.shape[0] * max(float(eigenvalues[-1]), 1.0):
            raise ValueError(
                "the class-centred annotation design must have full column rank: a smooth basis must "
                "drop its constant (the class densities carry it)"
            )
    annotation_size = design.shape[1]
    groups = None
    if offset_groups is not None:
        groups = np.asarray(offset_groups, dtype=np.int64)
        labels, group_of_row = np.unique(groups, return_inverse=True)
        if groups.shape != classes.shape or labels.shape[0] < 2:
            raise ValueError("offset_groups needs one group per variant and at least two groups")
        group_count = labels.shape[0]
        # The levels must reach no class location (which the class densities carry) and no annotation: full column
        # rank of [annotations | levels | class indicators], i.e. the groups connect the classes. Its Gram is formed
        # from grouped sums through the sparse incidences (group x variant, class x variant) and the Helmert basis
        # H, never from a variant x group indicator: with L = E H and C the class incidence,
        # A'L = (E'A)' H, L'L = H' diag(n_g) H, L'C = H' (E'C) and C'C = diag(n_c).
        variants = np.arange(classes.shape[0])
        group_incidence = sparse.csr_matrix((np.ones(classes.shape[0]), (group_of_row, variants)), shape=(group_count, classes.shape[0]))
        class_incidence = sparse.csr_matrix((np.ones(classes.shape[0]), (classes, variants)), shape=(class_count, classes.shape[0]))
        helmert = _sum_to_zero_rows(np.arange(group_count), group_count)
        group_sizes = np.asarray(group_incidence.sum(axis=1)).ravel()
        gram_blocks = [
            [design.T @ design, np.asarray(group_incidence @ design).T @ helmert, np.asarray(class_incidence @ design).T],
            [None, helmert.T @ (group_sizes[:, None] * helmert), helmert.T @ np.asarray((group_incidence @ class_incidence.T).todense())],
            [None, None, np.diag(class_sizes.astype(np.float64))],
        ]
        for row in range(len(gram_blocks)):
            for column in range(row):
                gram_blocks[row][column] = gram_blocks[column][row].T
        combined_gram = np.block(gram_blocks)
        eigenvalues = np.linalg.eigvalsh(combined_gram)
        if eigenvalues[0] <= _EPSILON * classes.shape[0] * max(float(eigenvalues[-1]), 1.0):
            raise ValueError("the offset groups' levels are not identified: the groups must connect the classes")
        # Uncentred: every variant of group g shifts by l_g exactly, whatever its class; its row of the level design is
        # its group's row of H, gathered. The prior's consumers read ``scale_design`` as one dense array, so the level
        # columns are stored dense there (variants x (G - 1)); nothing variant x G is formed on the way.
        design = np.column_stack([design, _sum_to_zero_rows(group_of_row, group_count)])
    lattice = np.asarray(nodes, dtype=np.float64)
    spacing = np.diff(lattice)
    if lattice.shape[0] <= ROUGHNESS_ORDER or spacing[0] <= 0.0 or not np.allclose(spacing, spacing[0], rtol=_HALF_PRECISION, atol=0.0):
        raise ValueError("the lattice must be evenly spaced increasing nodes, more than the roughness order")
    grid_size = lattice.shape[0]
    basis = _sum_to_zero_rows(np.arange(grid_size), grid_size)
    roughness = roughness_factor(grid_size, float(spacing[0]), ROUGHNESS_ORDER) @ basis
    null_functionals = _legendre_functionals(lattice, floor, top, ROUGHNESS_ORDER - 1) @ basis
    pooled_size = grid_size - 1
    deviation_count = class_count if class_count > 1 else 0
    deviation_size = deviation_count * pooled_size
    coefficient_size = pooled_size + deviation_size + design.shape[1]
    coefficient_map = np.zeros((class_count * grid_size + design.shape[1], coefficient_size))
    for class_position in range(class_count):
        rows = slice(class_position * grid_size, (class_position + 1) * grid_size)
        coefficient_map[rows, :pooled_size] = basis
        if deviation_count:
            start = pooled_size + class_position * pooled_size
            coefficient_map[rows, start : start + pooled_size] = basis
    coefficient_map[class_count * grid_size :, pooled_size + deviation_size :] = np.eye(design.shape[1])
    pooled = np.arange(pooled_size)
    blocks = [SmoothingBlock("pooled roughness", pooled, roughness)]
    for class_position in range(deviation_count):
        deviation = pooled_size + class_position * pooled_size + np.arange(pooled_size)
        blocks.append(SmoothingBlock(f"class {class_position} deviation roughness", deviation, roughness))
    if deviation_count:
        # A deviation's location and width (its part the penalty cannot see) have a Gaussian pooling prior with
        # mean zero and one learned precision: eta_bar carries the common location and width.
        blocks.append(SmoothingBlock(
            "deviation location and width", np.arange(pooled_size, pooled_size + deviation_size), np.kron(np.eye(deviation_count), null_functionals)
        ))
    annotation_start = pooled_size + deviation_size
    for position, group in enumerate(annotation_groups):
        eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(group.penalty, dtype=np.float64))
        kept = eigenvalues > _EPSILON * eigenvalues.shape[0] * max(float(eigenvalues[-1]), np.finfo(np.float64).tiny)
        name = f"annotation group {position}" + (f" ({group.name})" if group.name else "")
        coordinates = annotation_start + np.asarray(group.columns, dtype=np.int64)
        if kept.any():
            blocks.append(SmoothingBlock(name, coordinates, np.sqrt(eigenvalues[kept])[:, None] * eigenvectors[:, kept].T))
        if not kept.all():
            # The group's penalty null space (a smooth's linear term, a free missing state, a group the penalty leaves
            # whole) has a Gaussian prior with mean zero and its own learned precision, as the class deviations'
            # location and width do (the double penalty: Marra and Wood, "Practical variable selection for generalized
            # additive models", 2011). Under a flat prior there, a direction along which the evidence rises without
            # bound, such as a scale shrinking a group of signal-free variants' variance to zero (for each, log Z_j
            # climbs as its variance falls wherever its z^2 < 1), had no maximum: the empirical Bayes walked log
            # tss-distance's linear coefficient to 5e4 and its maximizations to 1e15, minutes per step.
            # With a proper prior the evidence's Occam term, (1/2) log lambda per
            # direction, falls without bound as the precision does, so the weight has a maximum or its lambda = infinity
            # edge, where the term is removed (the start, as for every block).
            blocks.append(SmoothingBlock(f"{name} null space", coordinates, eigenvectors[:, ~kept].T))
    level_size = design.shape[1] - annotation_size
    if level_size:
        blocks.append(SmoothingBlock("offset group levels", annotation_start + annotation_size + np.arange(level_size), np.eye(level_size)))
    # Only the pooled polynomial of degree < ROUGHNESS_ORDER is unpenalized: deviations have their location/width
    # penalty, annotation null spaces have their own ridge, and offset-group levels have a ridge. The constant was
    # removed by the sum-to-zero coordinates. Construct these known directions directly, instead of forming and
    # diagonalizing a dense matrix over every class and annotation. A global eigenvalue threshold can also mistake
    # a small proper annotation penalty for zero when fine-grid roughness scales as h^-5.
    coordinate = np.linspace(-1.0, 1.0, grid_size)
    polynomials = np.column_stack([coordinate ** degree for degree in range(1, ROUGHNESS_ORDER)])
    polynomials -= polynomials.mean(axis=0)
    pooled_null, _ = np.linalg.qr(basis.T @ polynomials, mode="reduced")
    null_basis = np.zeros((coefficient_size, ROUGHNESS_ORDER - 1))
    null_basis[:pooled_size] = pooled_null
    return ScaleMixturePrior(
        class_index=classes,
        class_count=class_count,
        class_rows=class_rows,
        log_variance_offset=np.asarray(log_variance_offset, dtype=np.float64),
        scale_design=design,
        annotation_groups=tuple(annotation_groups),
        log_variance_grid=lattice,
        kernel_floor=float(floor),
        kernel_top=float(top),
        coefficient_map=coefficient_map,
        smoothing_blocks=tuple(blocks),
        pooled_size=pooled_size,
        null_basis=null_basis,
        offset_groups=groups,
    )


def initial_hyperparameters(prior: ScaleMixturePrior, mean_variance: float | None = None) -> MixtureHyperparameters:
    """A start, not a prior: every class at one log-normal on the lattice, of the width whose density at the lattice's
    ends is eps of its peak when it is centred; no deviation or annotation effect; every penalty weight at its
    lambda = infinity edge, where that log-normal is the certified fit itself (the search releases a block inward
    where V rises; a unit weight was an arbitrary start, deep in the near-collapse regime on real genes).

    It is centred on the lattice unless ``mean_variance`` is given: the start's mean of e^t over the lattice, so that
    every prior variance E[beta_j^2] starts at mean_variance u_j (``moment_start``). The centre then moves along the
    lattice until the lattice mean equals it (the mean rises with the centre), or stops at the lattice's end nearer a
    target beyond its reach. The start only moves the fit's first iterate, never its certified answer.
    """
    nodes = prior.log_variance_grid
    width = 0.5 * (nodes[-1] - nodes[0]) / np.sqrt(2.0 * np.log(1.0 / _EPSILON))

    def log_mean(centre: float) -> float:
        quadratic = -0.5 * np.square((nodes - centre) / width)
        return float(_log_sum_exp(quadratic + nodes, axis=0) - _log_sum_exp(quadratic, axis=0))

    centre = 0.5 * (nodes[0] + nodes[-1])
    if mean_variance is not None:
        if not mean_variance > 0.0:
            raise ValueError("mean_variance must be positive")
        target = float(np.log(mean_variance))
        if log_mean(float(nodes[0])) >= target:
            centre = float(nodes[0])
        elif log_mean(float(nodes[-1])) <= target:
            centre = float(nodes[-1])
        else:
            centre = float(brentq(lambda value: log_mean(value) - target, float(nodes[0]), float(nodes[-1])))
    return log_normal_hyperparameters(prior, centre, width)


def log_normal_hyperparameters(prior: ScaleMixturePrior, centre: float, width: float) -> MixtureHyperparameters:
    """Every class at one log-normal on the lattice, no deviation or annotation effect, every penalty weight at infinity."""
    quadratic = -0.5 * np.square((prior.log_variance_grid - centre) / width)
    coefficients = np.zeros(prior.coefficient_size)
    coefficients[: prior.pooled_size] = prior.coefficient_map[: prior.grid_size, : prior.pooled_size].T @ (quadratic - quadratic.mean())
    return MixtureHyperparameters(coefficients=coefficients, log_smoothing=np.full(len(prior.smoothing_blocks), np.inf))


def _log_sum_exp(values: F64Array, axis: int) -> F64Array:
    """log sum exp over ``axis``, shifted by the largest term (-inf where every term is -inf). scipy's logsumexp
    computes the same, but its array-API dispatch costs ~0.2 ms a call, which the line integrals' ~10^5 evaluations
    of the data value per hyper step turned into most of its time [sim-only: 131 of 192 s]."""
    largest = np.max(values, axis=axis, keepdims=True)
    shift = np.where(np.isfinite(largest), largest, 0.0)
    shifted = values - shift
    np.exp(shifted, out=shifted)
    with np.errstate(divide="ignore"):
        return np.squeeze(np.log(np.sum(shifted, axis=axis, keepdims=True)) + shift, axis=axis)


def _log_normalized(log_weights: F64Array, axis: int) -> F64Array:
    """``log_weights`` less their log sum over ``axis``. The largest is taken out first: a log sum as large as
    the weights is rounded at that size, the density then misses one by as much, and the Hessian's diag(pi) - pi pi'
    reads that as curvature of either sign."""
    log_weights = log_weights - np.max(log_weights, axis=axis, keepdims=True)
    return log_weights - np.log(np.sum(np.exp(log_weights), axis=axis, keepdims=True))


@dataclass(frozen=True)
class MomentStart:
    """Where EB starts on a trait: its phenotypic variance split into genetic and noise parts.

    ``heritability`` is the share of y's residual variance (after the covariates) the start gives the genotypes,
    ``genetic_variance`` and ``noise`` its two parts per sample, and ``mean_variance`` the start's mean of e^t, so
    that every E[beta_j^2] starts at mean_variance u_j (``initial_hyperparameters``); ``resolution`` is the moment
    estimate's standard error under no signal.
    """

    heritability: float
    genetic_variance: float
    noise: float
    mean_variance: float
    resolution: float


def moment_start(
    *, target_square: float, residual_dimension: float, score_square: float, gram_trace: float, weighted_diagonal: float, weighted_square: float, gram_square: float
) -> MomentStart:
    """The EB start from Haseman-Elston moments: the genetic variance can never exceed the phenotypic.

    With y (after the covariates, in r = n - k dimensions) = X beta + e, beta_j independent with variance c u_j and
    e ~ N(0, sigma^2 I), and G = X'X, the two moments are exact for a fixed design:
        E[y'y]       = sigma^2 r      + c sum_j u_j G_jj           (``target_square``, ``weighted_diagonal``)
        E[||X'y||^2] = sigma^2 tr G   + c sum_j u_j ||G e_j||^2    (``score_square``, ``gram_trace``, ``weighted_square``).
    The first is held exactly, V_y = y'y / r = sigma^2 + c sum_j u_j G_jj / r, so the split always satisfies the
    variance bound; the second then gives the heritability h^2 = c sum_j u_j G_jj / y'y. Under no signal ||X'y||^2
    has variance 2 sigma^4 ||G||_F^2 (``gram_square``), which makes h^2's standard error the resolution s: the start
    stays inside [s, 1 - s], at one resolution from either end the data cannot tell apart from it. Where the moments
    cannot place h^2 at all (s >= 1/2, or no curvature between the two moments), it is 1/2: the minimax point of the
    feasible interval [0, 1], the start whose largest distance to any heritability the data allow is least.
    """
    total = target_square / residual_dimension
    denominator = target_square * weighted_square / weighted_diagonal - total * gram_trace
    if denominator > 0.0:
        resolution = float(np.sqrt(2.0 * gram_square) * total / denominator)
        estimate = (score_square - total * gram_trace) / denominator
    else:
        resolution, estimate = np.inf, 0.5
    heritability = 0.5 if resolution >= 0.5 else float(np.clip(estimate, resolution, 1.0 - resolution))
    return MomentStart(
        heritability=heritability,
        genetic_variance=heritability * total,
        noise=(1.0 - heritability) * total,
        mean_variance=heritability * target_square / weighted_diagonal,
        resolution=resolution,
    )


def _density_and_scale(prior: ScaleMixturePrior, coefficients: F64Array) -> tuple[F64Array, F64Array]:
    """z = M x split into the class log densities (C x K, unnormalized) and the scale coefficients (L,)."""
    values = prior.coefficient_map @ coefficients
    return values[: prior.density_size].reshape(prior.class_count, prior.grid_size), values[prior.density_size :]


def class_log_density(prior: ScaleMixturePrior, coefficients: F64Array) -> F64Array:
    """log pi_ck = eta_ck - log sum_m e^eta_cm: the lattice mass of node k (C x K); the uniform weight h cancels."""
    return _log_normalized(_density_and_scale(prior, coefficients)[0], axis=1)


def without_annotations(prior: ScaleMixturePrior) -> ScaleMixturePrior:
    """The same prior with no annotation group: its classes, offsets, lattice, kernel range and offset groups; the
    base of the nested empirical Bayes (``embed_hyperparameters``)."""
    return scale_mixture_prior(
        class_index=prior.class_index, log_variance_offset=prior.log_variance_offset,
        annotation_design=np.zeros((prior.variant_count, 0)), annotation_groups=(), nodes=prior.log_variance_grid,
        floor=prior.kernel_floor, top=prior.kernel_top, offset_groups=prior.offset_groups,
    )


def over_more_records(prior: ScaleMixturePrior, places: I64Array, kinds: I64Array, log_variance_offset: F64Array) -> ScaleMixturePrior:
    """``prior`` over the records of a group of traits, each with a class label (``kinds``), its own at ``places`` among them with these offsets. The data say
    nothing about the trait's effect of another record: its normalizer is 0 and its posterior the prior, whatever that is, so it has no part in what is learned.
    It has no offset and no annotation, and the class its label has here, or the first where none of the trait's own records has that label."""
    class_of = np.zeros(int(kinds.max()) + 1, dtype=np.int64)
    class_of[kinds[places]] = prior.class_index
    class_index, design = class_of[kinds], np.zeros((kinds.shape[0], prior.scale_design.shape[1]))
    offsets = np.zeros(kinds.shape[0])
    design[places], offsets[places] = prior.scale_design, log_variance_offset
    ends = np.cumsum(np.bincount(class_index, minlength=prior.class_count))[:-1]
    return replace(
        prior, class_index=class_index, class_rows=tuple(np.split(np.argsort(class_index, kind="stable"), ends)),
        log_variance_offset=offsets, scale_design=design,
    )


def over_own_records(prior: ScaleMixturePrior, own: ScaleMixturePrior) -> ScaleMixturePrior:
    """``over_more_records`` undone: ``prior``, on whatever lattice it is by now, over the records and with the offsets of ``own``."""
    return replace(
        prior, class_index=own.class_index, class_rows=own.class_rows, log_variance_offset=own.log_variance_offset, scale_design=own.scale_design,
    )


def embed_hyperparameters(base: ScaleMixturePrior, prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters) -> MixtureHyperparameters:
    """``base``'s hyperparameters in ``prior``, the same model with annotation groups added: the densities, the class
    deviations and the offset-group levels carried over, every annotation effect zero and every annotation group's
    penalty weight at its lambda = infinity edge. The nested prior's hyperparameters there define the same prior as
    ``base``'s (log u_j = o_j + d_j' theta with the annotation part of theta zero), so an empirical Bayes continued from
    them starts at ``base``'s fit and releases an annotation group only where its evidence rises."""
    if base.annotation_groups or base.scale_size != base.level_size:
        raise ValueError("the base prior must have no annotation groups")
    if (
        not np.array_equal(base.log_variance_grid, prior.log_variance_grid) or base.class_count != prior.class_count
        or not np.array_equal(base.log_variance_offset, prior.log_variance_offset) or base.level_size != prior.level_size
    ):
        raise ValueError("the priors must share their lattice, classes, offsets and offset groups")
    head = prior.coefficient_size - prior.scale_size
    base_head = base.coefficient_size - base.scale_size
    if head != base_head:
        raise ValueError("the priors' density coefficients must agree")
    source = np.asarray(hyperparameters.coefficients, dtype=np.float64)
    coefficients = np.zeros(prior.coefficient_size)
    coefficients[:head] = source[:head]
    if prior.level_size:
        coefficients[prior.coefficient_size - prior.level_size :] = source[base.coefficient_size - base.level_size :]
    weights = {block.name: float(value) for block, value in zip(base.smoothing_blocks, np.atleast_1d(hyperparameters.log_smoothing))}
    log_smoothing = np.array([weights.get(block.name, np.inf) for block in prior.smoothing_blocks], dtype=np.float64)
    return MixtureHyperparameters(coefficients=coefficients, log_smoothing=log_smoothing)


def log_scale(prior: ScaleMixturePrior, coefficients: F64Array) -> F64Array:
    """log u_j = o_j + d_j' theta."""
    _density, scale_coefficients = _density_and_scale(prior, coefficients)
    return prior.log_variance_offset + prior.scale_design @ scale_coefficients


def relattice(
    prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, nodes: F64Array, floor: float, top: float
) -> tuple[ScaleMixturePrior, MixtureHyperparameters]:
    """The same model on new nodes and a new kernel range.

    The model holds each lattice function (the pooled log g and every class deviation) by its nodal values, and its
    roughness is the integral of the m-th derivative squared (m = ``ROUGHNESS_ORDER``) in its finite-difference
    form (``roughness_factor``: h^-(2m-1) ||D_m eta||^2, the integral's discretization on the lattice). The
    continuous function of least integrated roughness through the nodes is the natural spline of degree 2m - 1,
    whose derivatives m to 2m - 2 vanish at both ends (Schoenberg; Wahba 1990, Section 1.3), and beyond the ends
    it continues as the polynomial of degree m - 1 its end derivatives set: the continuation of no roughness at
    all. The two roughnesses agree to the discretization's order in the spacing, not exactly (nine nodes over four
    units of sin t + 0.1 t^4: 14.1 by differences against 19.1 integrated), so a finer or wider
    lattice holds the same density to that order, and ``halved_lattice`` is what refines it.

    Each part moves on its own: the pooled shape and the deviations are one decomposition of the class densities
    (a common shift of every deviation is a pooled shift), and a least-squares fit of the class densities alone
    chose another (it split a shared quadratic two thirds pooled, one third per deviation, which the deviation
    functionals then penalized at 3 nats [sim-only, lead 2026-09-21]). A block at lambda = infinity keeps its
    constraint: the roughness blocks exactly (a polynomial of degree below m stays one), the deviation
    functionals to their quadrature, whose residual the least change in x removes here rather than silently in
    the edge view's projection.
    """
    new_nodes = np.asarray(nodes, dtype=np.float64)
    moved = scale_mixture_prior(
        class_index=prior.class_index,
        log_variance_offset=prior.log_variance_offset,
        annotation_design=prior.scale_design[:, : prior.scale_size - prior.level_size],
        annotation_groups=prior.annotation_groups,
        offset_groups=prior.offset_groups,
        nodes=new_nodes,
        floor=floor,
        top=top,
    )
    return moved, transfer_hyperparameters(prior, moved, hyperparameters)


def transfer_hyperparameters(
    prior: ScaleMixturePrior, moved: ScaleMixturePrior, hyperparameters: MixtureHyperparameters,
) -> MixtureHyperparameters:
    """A model's hyperparameters on ``moved``, the same schema as ``prior`` on another lattice, as ``relattice`` constructs it."""
    old_nodes, new_nodes = prior.log_variance_grid, moved.log_variance_grid
    old_basis = prior.coefficient_map[: prior.grid_size, : prior.pooled_size]
    new_basis = moved.coefficient_map[: moved.grid_size, : moved.pooled_size]
    coefficients = np.asarray(hyperparameters.coefficients, dtype=np.float64)
    deviation_count = prior.class_count if prior.class_count > 1 else 0
    part_count = 1 + deviation_count
    parts = coefficients[: part_count * prior.pooled_size].reshape(part_count, prior.pooled_size)
    functions = parts @ old_basis.T
    # One end condition per part: the spline is vector-valued over the parts.
    natural = [(order, np.zeros(part_count)) for order in range(ROUGHNESS_ORDER, 2 * ROUGHNESS_ORDER - 1)]
    spline = make_interp_spline(old_nodes, functions.T, k=2 * ROUGHNESS_ORDER - 1, bc_type=(natural, natural), axis=0)
    values = spline(np.clip(new_nodes, old_nodes[0], old_nodes[-1])).T
    for end, outside in ((old_nodes[0], new_nodes < old_nodes[0]), (old_nodes[-1], new_nodes > old_nodes[-1])):
        if np.any(outside):
            distance = new_nodes[outside] - end
            values[:, outside] = sum(
                spline(end, nu=order)[:, None] * distance[None, :] ** order / math.factorial(order) for order in range(ROUGHNESS_ORDER)
            )
    values -= values.mean(axis=1, keepdims=True)
    moved_coefficients = np.concatenate([(values @ new_basis).ravel(), coefficients[part_count * prior.pooled_size :]])
    infinite = [position for position in range(len(moved.smoothing_blocks)) if hyperparameters.log_smoothing[position] == np.inf]
    if len(infinite) == len(moved.smoothing_blocks):
        # Every penalty is active: the allowed coefficients are exactly the known pooled polynomial null space.
        # A dense stacked-constraint least-squares solve otherwise grows cubically on each refined lattice.
        moved_coefficients = moved.null_basis @ (moved.null_basis.T @ moved_coefficients)
    elif infinite:
        constraints = []
        for position in infinite:
            block = moved.smoothing_blocks[position]
            embedded = np.zeros((block.factor.shape[0], moved.coefficient_size))
            embedded[:, block.coordinates] = block.factor
            constraints.append(embedded)
        constraint = np.vstack(constraints)
        moved_coefficients -= np.linalg.lstsq(constraint, constraint @ moved_coefficients, rcond=None)[0]
    return MixtureHyperparameters(coefficients=moved_coefficients, log_smoothing=hyperparameters.log_smoothing.copy())


def halved_lattice(prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters) -> tuple[ScaleMixturePrior, MixtureHyperparameters]:
    """Bisect every equal-weight quadrature cell, preserving the finite integration interval and kernel range.

    Equal node weights are midpoint cells: at spacing h the interval is [t0 - h/2, t_last + h/2]. Keeping the end
    nodes fixed while halving h shrinks both ends by h/4, changing the truncated prior when its density is nonzero
    there. That introduces first-order boundary drift rather than testing quadrature of the same density. Two child
    midpoints per old cell keep the interval fixed; the natural continuation supplies the outer quarter-cell values.
    """
    nodes = prior.log_variance_grid
    spacing = float(nodes[1] - nodes[0])
    refined = nodes[0] - 0.25 * spacing + 0.5 * spacing * np.arange(2 * nodes.shape[0])
    return relattice(prior, hyperparameters, refined, prior.kernel_floor, prior.kernel_top)


def extended_lattice(prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters) -> tuple[ScaleMixturePrior, MixtureHyperparameters]:
    """The same model on the lattice of the same spacing reaching past its top by the old extent, each density
    continued past its old top by ``density_past_top``.

    Only the top is extended. Below the kernel floor every kernel is 1 to the lattice tolerance (``kernel_floor``, a
    bound, not a comparison), so where the mass below the floor sits changes no normalizer or moment the data can see;
    continuing a density whose mass rises toward the bottom end instead extrapolates an improper log density and moves
    mass off the nodes the data see (41 nats on a small simulated fit whose density held 94% of its mass at the bottom
    node [own-sim]), a different model rather than a finer quadrature of this one. Above the top no bound holds."""
    nodes = prior.log_variance_grid
    spacing = float(nodes[1] - nodes[0])
    wider = nodes[0] + spacing * np.arange(2 * nodes.shape[0] - 1)
    moved, _natural = relattice(prior, hyperparameters, wider, prior.kernel_floor, prior.kernel_top)
    return moved, density_past_top(prior, moved, hyperparameters)


def density_past_top(prior: ScaleMixturePrior, moved: ScaleMixturePrior, hyperparameters: MixtureHyperparameters) -> MixtureHyperparameters:
    """``hyperparameters`` on ``extended_lattice``'s ``moved``: past the old top each class's log density is ``relattice``'s
    polynomial, and where that still rises at the new top, the lowest value it has had since the old one.

    A log density that rises without end is no density on a longer range. A fitted one often continues to one: where the
    data leave no effect large, its log falls along a convex curve, and the parabola through its end rises again and puts
    nearly all of the mass at the largest variances, where no fit has it. Held at its lowest value, the density has past
    the top at each node what its own end has, so one that ends at the top with mass is still seen."""
    natural = transfer_hyperparameters(prior, moved, replace(hyperparameters, log_smoothing=np.zeros_like(hyperparameters.log_smoothing)))
    past = _density_and_scale(moved, natural.coefficients)[0][:, prior.grid_size - 1 :]
    change = np.where(past[:, -1:] > past[:, -2:-1], np.minimum.accumulate(past, axis=1) - past, 0.0)
    if prior.class_count > 1:
        pooled = change.mean(axis=0)
        change = np.vstack([pooled, change - pooled])
    coefficients = natural.coefficients.copy()
    coefficients[: change.shape[0] * moved.pooled_size] += (change @ moved.coefficient_map[prior.grid_size - 1 : moved.grid_size, : moved.pooled_size]).ravel()
    # The same lattice again: a block at lambda = infinity gets its constraint back.
    return transfer_hyperparameters(moved, moved, replace(hyperparameters, coefficients=coefficients))


@dataclass(frozen=True)
class LatticeCheck:
    """What the lattice may hide at a fitted state, in nats. The refined lattice (half the spacing) holds the same model:
    ``refined_log_normalizer`` is |sum_j log Z_j' - sum_j log Z_j|, the evidence's change, and ``refined_moments`` is
    1/2 sum_j |P_j| ((m_j' - m_j)^2 + |v_j' - v_j|), the moments' change in the metric of the data each effect sees (P_j its
    cavity precision): the expected data fit -P (beta - h / P)^2 / 2 moves by at most this much, so an effect the data cannot
    see counts for nothing. ``gain_past_top`` is what mass past the lattice's top could add (``_gain_past_top``).

    The start lattice's floor, top and spacing come from single-variant likelihoods at the start (``derived_lattice``); a
    fitted density sharper than those kernels, or effects larger than its top, are what they do not certify."""

    refined_log_normalizer: float
    refined_moments: float
    gain_past_top: float
    tolerance: float

    @property
    def refine(self) -> bool:
        return self.refined_log_normalizer > self.tolerance or self.refined_moments > self.tolerance

    @property
    def extend(self) -> bool:
        return self.gain_past_top > self.tolerance

    def record(self) -> dict[str, float | bool]:
        return {name: getattr(self, name) for name in ("refined_log_normalizer", "refined_moments", "gain_past_top", "tolerance", "refine", "extend")}


def lattice_check(
    prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, cavity: Cavity, working_bytes: int, draw_count: int, highest: float = np.inf,
) -> LatticeCheck:
    """``LatticeCheck`` of the fitted ``hyperparameters`` at the fitted state's ``cavity``, at the lattice tolerance
    1 / (2K) of ``derived_lattice``'s callers. Nothing is missing past a lattice that reaches ``highest``, where it was meant to end."""
    base = tilted_moments(prior, hyperparameters, cavity, working_bytes, np)
    refined = tilted_moments(*halved_lattice(prior, hyperparameters), cavity, working_bytes, np)
    moved = np.square(refined.mean - base.mean) + np.abs(refined.variance - base.variance)
    return LatticeCheck(
        refined_log_normalizer=abs(float(np.sum(refined.log_normalizer) - np.sum(base.log_normalizer))),
        refined_moments=0.5 * float(np.sum(np.abs(np.asarray(cavity.precision, dtype=np.float64)) * moved)),
        gain_past_top=0.0 if prior.log_variance_grid[-1] >= highest else _gain_past_top(prior, hyperparameters, cavity, base.log_normalizer, working_bytes),
        tolerance=0.5 / draw_count,
    )


def _gain_past_top(prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, cavity: Cavity, log_normalizer: F64Array, working_bytes: int) -> float:
    """The most that mass past the lattice's top can add to sum_j log Z_j at these cavities: sum_c max(0, max_t D_c(t)) over
    ``extended_lattice``'s new nodes, D_c(t) = sum_{j in c} (K_j(t) / Z_j - 1), K_j(t) the normalizer of effect j at the
    variance u_j e^t alone. Z_j is linear in the density, so sum_j log Z_j is concave in it and rises toward a mixture with
    any density past the top by no more than its slope that way."""
    nodes = prior.log_variance_grid
    past = nodes[-1] + float(nodes[1] - nodes[0]) * np.arange(1, nodes.shape[0])
    scales = log_scale(prior, hyperparameters.coefficients)
    gain = 0.0
    for class_rows in prior.class_rows:
        slope = np.zeros(past.shape[0])
        for rows in _row_chunks(class_rows, past.shape[0], working_bytes):
            alone = _kernel_terms(np.zeros(past.shape[0]), scales[rows], past, cavity.precision[rows], cavity.shift[rows])[3]
            with np.errstate(over="ignore"):  # an effect far past the top: a gain without bound
                slope += np.expm1(alone - log_normalizer[rows, None]).sum(axis=0)
        gain += max(float(slope.max()), 0.0)
    return gain


def prior_second_moment(prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters) -> F64Array:
    """E[beta_j^2] under the prior: u_j sum_k pi_ck e^t_k."""
    log_density = class_log_density(prior, hyperparameters.coefficients)
    log_mean_variance = _log_sum_exp(log_density + prior.log_variance_grid[None, :], axis=1)
    return np.exp(log_scale(prior, hyperparameters.coefficients) + log_mean_variance[prior.class_index])


def _row_chunks(rows: I64Array, grid_size: int, working_bytes: int) -> Iterator[I64Array]:
    """Pieces of ``rows`` whose (rows x K) float64 intermediates (``_ROW_INTERMEDIATES`` of them) are one piece of a sum
    (``memory_broker.piece_rows``)."""
    chunk = piece_rows(_DEVICE.get(), _ROW_INTERMEDIATES * np.dtype(np.float64).itemsize * max(grid_size, 1), rows.shape[0], working_bytes)
    for start in range(0, rows.shape[0], chunk):
        yield rows[start : start + chunk]


# ------------------------------------------------------------------ the tilted moments


class _Components:
    """Per variant and node: responsibilities w, conditional variances c and the derivatives of log Z_jk in eta = log u_j
    (``first`` to ``third``, formed by the kernel rows on first use: a pass without a scale design never asks for
    them); ``rounding`` bounds each log Z_j's rounding (``_KernelRows.components``)."""

    __slots__ = ("log_normalizer", "responsibility", "conditional_variance", "rounding", "_rows")

    def __init__(
        self, log_normalizer: F64Array, responsibility: F64Array, conditional_variance: F64Array, rounding: F64Array, rows: "_KernelRows"
    ) -> None:
        self.log_normalizer, self.responsibility, self.conditional_variance, self.rounding, self._rows = (
            log_normalizer, responsibility, conditional_variance, rounding, rows
        )

    @property
    def first(self) -> F64Array:
        return self._rows.derivatives()[0]

    @property
    def second(self) -> F64Array:
        return self._rows.derivatives()[1]

    @property
    def third(self) -> F64Array:
        return self._rows.derivatives()[2]


def _kernel_terms(
    log_density: F64Array, log_scale_rows: F64Array, grid: F64Array, precision: F64Array, shift: F64Array
) -> tuple[F64Array, F64Array, F64Array, F64Array, F64Array]:
    """(v r = v/(1 + vP), r = 1/(1 + vP), qr = vP/(1 + vP), log pi_k + log Z_jk, h^2 v r) at every node, with the
    node's own variance v = u e^t (below the kernel floor too: the floor only bounds log Z's error there, and a flat
    kernel's v = 0 would make those nodes a point mass at zero, which the model does not have).
    Written so that an overflowing v (a node far past every effect's scale, at a finite log v) gives its limits
    v r = 1/P, r = 0, qr = 1 and the log component's own limit, -1/2 (log v + log P) + h^2 / (2P): finite, as the
    mathematical value is (log v = 1000 at P = 1 and h = 0 is -500, not -inf), and never inf * 0;
    an underflowing v gives v r = 0 and r = 1 exactly."""
    with np.errstate(over="ignore", divide="ignore"):
        log_variance = log_scale_rows[:, None] + grid[None, :]
        variance = np.exp(log_variance)
        column_precision = precision[:, None]
        ratio = variance * column_precision
        if np.any(ratio <= -1.0):
            raise FloatingPointError("a cavity is improper on the lattice: 1 + v P <= 0")
        retained = 1.0 / (1.0 + ratio)
        ratio_retained = 1.0 / (1.0 + 1.0 / ratio)
        conditional = 1.0 / (1.0 / variance + column_precision)
        log_one_plus = np.log1p(ratio)
    overflowed = ~np.isfinite(variance) & (column_precision > 0.0)
    if np.any(overflowed):
        # log(1 + v P) = log v + log P to rounding where v P overflowed double precision.
        rows, nodes = np.nonzero(overflowed)
        log_one_plus[rows, nodes] = log_variance[rows, nodes] + np.log(precision[rows])
    signal = np.square(shift)[:, None] * conditional
    log_component = log_density - 0.5 * log_one_plus + 0.5 * signal
    return conditional, retained, ratio_retained, log_component, signal


class _KernelRows:
    """One chunk's kernel at a cavity and its log scales: every per-node quantity of ``_components`` except the class
    density's part, which enters log Z_jk = log pi_ck + L_jk additively (L the kernel's log with a flat density).

    So log Z_j = LSE_k(L_jk + log pi_ck) is one product of exp(L - max_k L) with exp(log pi - max log pi) over the
    nodes (a GEMV of positive terms: exact to K eps in relative terms), with a row whose product falls to where
    subnormal terms could matter taken exactly, as ``_lines`` takes its fixed rows. The derivatives in eta = log u are
    formed on first use."""

    def __init__(self, log_scale_rows: F64Array, grid: F64Array, precision: F64Array, shift: F64Array) -> None:
        # A flat density on the grid's own device (a device grid takes a device zero: no host array meets it).
        self.conditional, self.retained, self._ratio_retained, self.kernel, self._signal = _kernel_terms(
            np.zeros_like(grid), log_scale_rows, grid, precision, shift
        )
        # For the rounding bound of ``components``, per row: the largest size of a node term's kernel pieces,
        # log(1 + vP)/2 + h^2 c/2 (both non-negative), and the kernel's range over the nodes, both over the nodes
        # of weight above zero (a node past the overflow limit, retained 0, has an infinite piece and weight zero).
        with np.errstate(divide="ignore", invalid="ignore"):
            pieces = -0.5 * np.log(self.retained) + 0.5 * self._signal
            finite = np.isfinite(self.kernel)
            self._pieces_max = np.max(np.where(finite, pieces, -np.inf), axis=1)
            self._kernel_range = np.max(np.where(finite, self.kernel, -np.inf), axis=1) - np.min(np.where(finite, self.kernel, np.inf), axis=1)
        # Shifted by each row's largest term, as ``_log_sum_exp`` shifts (by 0 where that term is not finite).
        peak = np.max(self.kernel, axis=1)
        self.peak = np.where(np.isfinite(peak), peak, 0.0)
        with np.errstate(invalid="ignore"):
            self.exponentials = np.exp(self.kernel - self.peak[:, None])
        self._derivatives: tuple[F64Array, F64Array, F64Array] | None = None
        # Held from one pass to the next (``_kernel_chunks``): read-only, so no caller can change a later pass's rows.
        for held in (self.conditional, self.retained, self.kernel, self.exponentials, self._pieces_max, self._kernel_range):
            if hasattr(held, "setflags"):
                held.setflags(write=False)

    def derivatives(self) -> tuple[F64Array, F64Array, F64Array]:
        """(first, second, third): see ``_components``."""
        if self._derivatives is None:
            retained, ratio_retained, signal = self.retained, self._ratio_retained, self._signal
            self._derivatives = (
                0.5 * (retained * signal - ratio_retained),
                0.5 * signal * retained * (2.0 * retained - 1.0) - 0.5 * ratio_retained * retained,
                0.5 * signal * retained * (6.0 * retained * retained - 6.0 * retained + 1.0)
                - 0.5 * ratio_retained * retained * (2.0 * retained - 1.0),
            )
            for held in self._derivatives:
                if hasattr(held, "setflags"):
                    held.setflags(write=False)
        return self._derivatives

    def normalizers(self, log_density: F64Array) -> tuple[F64Array, F64Array, F64Array, F64Array]:
        """(log Z_j, exp(log pi - max log pi), the products, the rows taken exactly)."""
        if hasattr(self.kernel, "get") and not hasattr(log_density, "get"):
            log_density = _DEVICE.get().asarray(log_density)
        density_peak = float(np.max(log_density))
        scaled = np.exp(log_density - density_peak)
        products = self.exponentials @ scaled
        # Rows at subnormal level, and rows with a non-finite term (a kernel at its overflow limit), are taken exactly.
        lost = ~np.isfinite(products) | (products < np.finfo(np.float64).tiny / _EPSILON)
        with np.errstate(divide="ignore"):
            log_normalizer = np.log(products) + self.peak + density_peak
        if np.any(lost):
            log_normalizer[lost] = _log_sum_exp(self.kernel[lost] + log_density[None, :], axis=1)
        return log_normalizer, scaled, products, lost

    def components(self, log_density: F64Array) -> _Components:
        # On the device, as ``normalizers`` takes it: the lost rows' exact terms add it to the device kernel below.
        if hasattr(self.kernel, "get") and not hasattr(log_density, "get"):
            log_density = _DEVICE.get().asarray(log_density)
        log_normalizer, scaled, products, lost = self.normalizers(log_density)
        responsibility = self.exponentials * scaled[None, :] / np.where(lost, 1.0, products)[:, None]
        if np.any(lost):
            responsibility[lost] = np.exp(self.kernel[lost] + log_density[None, :] - log_normalizer[lost, None])
        # log Z_j's rounding (the verification harness's bound, tests/test_engine_verification._objective_rounding):
        # each node's term x_k = log pi_k - log(1 + vP)/2 + h^2 c/2 rounds by about four ulps of its pieces' sizes,
        # the log-sum-exp adds eps times sum_k w_k (1 + |x_k - max|) relative to its sum, and its maximum's own ulp.
        # |log Z_j| alone understates this wherever the terms are large and cancel. Each responsibility-weighted
        # mean is bounded by its largest term (the weights sum to one), which the kernel rows hold per row, so the
        # bound costs a pass over the rows, not the nodes: |x_k - max| <= the kernel's range plus the density's.
        finite_density = log_density[np.isfinite(log_density)]
        density_range = float(np.max(finite_density) - np.min(finite_density)) if finite_density.size else 0.0
        density_size = float(np.max(np.abs(finite_density))) if finite_density.size else 0.0
        rounding = _EPSILON * (np.abs(log_normalizer) + 1.0 + self._kernel_range + density_range + 4.0 * (density_size + self._pieces_max))
        return _Components(log_normalizer, responsibility, self.conditional, rounding, self)


def _components(
    log_density: F64Array, log_scale_rows: F64Array, grid: F64Array, precision: F64Array, shift: F64Array
) -> _Components:
    """With q = vP, r = 1/(1+q) and a = h^2 v r (so dr/deta = -r(1 - r) and da/deta = a r), each derivative of
    log Z_k in eta = log u is a A_n(r) - B_n(r): d1 = (a - q) r / 2, then A_(n+1) = r A_n - r(1 - r) A_n' and
    B_(n+1) = -r(1 - r) B_n', giving A_2 = r^2 - r/2, B_2 = r(1 - r)/2, A_3 = 3r^3 - 3r^2 + r/2
    and B_3 = r(1 - r)(2r - 1)/2.
    Every node takes its own variance v = u e^t (``_kernel_terms``)."""
    return _KernelRows(log_scale_rows, grid, precision, shift).components(log_density)


# One hyper step's caches, opened by ``hyper_step`` and ended with it (context-local, so no two calls share one): the
# kernel rows held between its passes (``_kernel_chunks``) and its exact repeats (``_repeated``). Outside a hyper step
# nothing is held.
_STEP_CACHE: contextvars.ContextVar[dict | None] = contextvars.ContextVar("scale_mixture_ep_step_cache", default=None)

# The array module every data objective and tilted-moment evaluation runs on (numpy, or CuPy for the fused device
# kernels of ``engine_kernels``), set for a fit's duration by ``device_scope``: the objective is the fit's most
# repeated call (3,337 of them on ENSG00000254709.8 [real, 37,106 members, 88 nodes]), at 196 ms on one core and
# 7 ms on the device for the same values (to 5e-13), so the route that chose the device sets it once here rather
# than threading it through every caller.
_DEVICE: contextvars.ContextVar[ModuleType] = contextvars.ContextVar("scale_mixture_ep_device", default=np)

# The passes a plan has left (``PLAN_PASSES``), as a list of one number; None outside a plan of the outer loop.
_PASSES_LEFT: contextvars.ContextVar[list[int] | None] = contextvars.ContextVar("scale_mixture_ep_passes_left", default=None)


def _device_room(working_bytes: int) -> int:
    """The bytes that may be held on the fit's device beside a pass's own without evicting a cache (``grantable``)."""
    return grantable(_DEVICE.get(), working_bytes, evicting=False)


@contextlib.contextmanager
def device_scope(array_module: ModuleType | None) -> Iterator[None]:
    """Every objective and moment evaluation inside runs on ``array_module`` (None: numpy)."""
    token = _DEVICE.set(np if array_module is None else array_module)
    try:
        yield
    finally:
        _DEVICE.reset(token)


def _device_inputs(prior: ScaleMixturePrior, scales: F64Array, cavity: Cavity) -> tuple[list, F64Array, F64Array, F64Array, F64Array]:
    """(class rows, log scales, cavity precision, cavity shift, scale design) on the fit's device for the fused
    kernels, held for the hyper step while they are the ones they were formed for: the kernels took a host copy of
    each per call, and on ENSG00000254709.8 [real] those uploads were 3.5 s of a 73 s device fit (69,643 of them).
    The scale design is the prior's own, uploaded once per prior (the objective gathered and uploaded its rows on
    every one of 2,055 calls)."""
    xp = _DEVICE.get()
    cache = _STEP_CACHE.get()
    held = None if cache is None else cache.get("device_inputs")
    if held is not None and held[0] is prior.class_rows and np.array_equal(held[1], scales) and held[2] is cavity:
        return held[3]
    if held is not None and held[0] is prior.class_rows:
        class_rows, design = held[3][0], held[3][4]
    else:
        class_rows, design = [xp.asarray(np.asarray(rows, dtype=np.int64)) for rows in prior.class_rows], xp.asarray(prior.scale_design)
    formed = (class_rows, xp.asarray(scales), xp.asarray(cavity.precision), xp.asarray(cavity.shift), design)
    if cache is not None:
        cache["device_inputs"] = (prior.class_rows, scales.copy(), cavity, formed)
    return formed


def _step_scoped(function: Callable) -> Callable:
    """``function`` with a ``_STEP_CACHE`` for the call's duration: its own where none is open, the open one otherwise
    (a hyper step inside the outer loop shares the loop's, so its exact repeats at an unchanged fixed point, the
    release trials of one polished state's successive hyper steps among them, are answered once)."""

    @functools.wraps(function)
    def scoped(*arguments, **keywords):
        if _STEP_CACHE.get() is not None:
            return function(*arguments, **keywords)
        token = _STEP_CACHE.set({})
        try:
            return function(*arguments, **keywords)
        finally:
            _STEP_CACHE.reset(token)

    return scoped


# Each held row set is nine p x K arrays: the six ``_KernelRows`` forms and the three derivatives once formed (its two
# rounding-bound rows are p-vectors). The outer
# loop holds its own cache across its iterations (``fit_hyperparameters`` is step-scoped too): every evaluation at one
# fixed point's cavity (its state, its Newton model, the gradient at a trial that becomes the next state, its hyper
# steps) shares the kernel rows and the exact repeats, which the cavity key keeps exact.
_HELD_ARRAYS_PER_ROW_SET = 9


def _kernel_chunks(
    prior: ScaleMixturePrior, scales: F64Array, cavity: Cavity, working_bytes: int
) -> Iterator[tuple[int, I64Array, _KernelRows]]:
    """(class, rows, kernel rows) over every chunk of every class. Within a hyper step, while the cavity, the log scales,
    the lattice and the chunks are the ones they were formed for (a hyper step holds its cavity, and without an
    annotation design the log scales too), later passes reuse the rows: held only where they fit in ``working_bytes``
    beside a pass's own (twice their size), so holding them stays inside the budget. Held or not, the chunks are the same."""
    cache = _STEP_CACHE.get()
    held = None if cache is None else cache.get("rows")
    if (
        held is not None and held[0] is prior.class_rows and held[1] is prior.log_variance_grid and held[2] == working_bytes
        and np.array_equal(held[3], scales) and np.array_equal(held[4], cavity.precision) and np.array_equal(held[5], cavity.shift)
    ):
        yield from held[6]
        return
    if cache is not None:
        cache.pop("rows", None)
    held = None
    # Without a scale design the records are few (``_condensed``), and every reader of their rows works on the host.
    budget, xp = (_device_room(working_bytes), _DEVICE.get()) if prior.scale_size else (working_bytes, np)
    chunks = [list(_row_chunks(class_rows, prior.grid_size, grantable(xp, working_bytes))) for class_rows in prior.class_rows]

    def form(rows: I64Array) -> _KernelRows:
        # On the fit's device (``device_scope``): the rows' kernel and every per-node quantity live there, and each
        # consumer takes host copies of its row-wise results at its own boundary (``to_host``).
        return _KernelRows(
            xp.asarray(scales[rows]), xp.asarray(prior.log_variance_grid), xp.asarray(cavity.precision[rows]), xp.asarray(cavity.shift[rows])
        )

    # Decided before allocating, with a second copy for the pass.
    held_bytes = _HELD_ARRAYS_PER_ROW_SET * prior.grid_size * scales.dtype.itemsize * sum(rows.size for rows in prior.class_rows)
    key_bytes = scales.nbytes + cavity.precision.nbytes + cavity.shift.nbytes
    if cache is not None and 2 * held_bytes + key_bytes <= budget:
        try:
            formed = [(class_position, rows, form(rows)) for class_position, pieces in enumerate(chunks) for rows in pieces]
        except MemoryError:
            # Refused though the budget held them (the room fell since): formed piecewise below, and not held.
            formed = None
            log("the step's held kernel rows were refused; formed piecewise and not held")
        if formed is not None:
            cache["rows"] = (
                prior.class_rows, prior.log_variance_grid, working_bytes, scales.copy(), cavity.precision.copy(), cavity.shift.copy(), formed,
            )
            yield from formed
            return
    for class_position, pieces in enumerate(chunks):
        for rows in pieces:
            yield class_position, rows, form(rows)


def _condensed(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity) -> tuple[ScaleMixturePrior, Cavity, F64Array]:
    """The records of a prior without a scale design as fewer, weighted ones (``condensed_records``): their prior, their cavity and
    their weights, whose weighted sum of log Z is the records' own at every x. Each record's log Z is kept to the rounding
    of a sum over the nodes, K + 1 eps. Held in the open cache while the records are the ones it was formed for."""
    scales = log_scale(prior, coefficients)
    cache = _STEP_CACHE.get()
    held = None if cache is None else cache.get("condensed")
    if (
        held is None or held[0] is not prior.class_rows or not np.array_equal(held[1], scales)
        or not np.array_equal(held[2], cavity.precision) or not np.array_equal(held[3], cavity.shift)
    ):
        classes = [condense(scales[rows], cavity.precision[rows], cavity.shift[rows], (prior.grid_size + 1) * _EPSILON) for rows in prior.class_rows]
        ends = np.cumsum([0] + [records.weight.shape[0] for records in classes])
        few = dict(
            class_index=np.repeat(np.arange(prior.class_count), np.diff(ends)), class_rows=tuple(np.arange(*ends[c : c + 2]) for c in range(prior.class_count)),
            log_variance_offset=np.concatenate([records.log_scale for records in classes]), scale_design=np.zeros((ends[-1], 0)), offset_groups=None,
        )
        few_cavity = Cavity(np.concatenate([records.precision for records in classes]), np.concatenate([records.shift for records in classes]))
        held = prior.class_rows, scales, cavity.precision.copy(), cavity.shift.copy(), few, few_cavity, np.concatenate([records.weight for records in classes])
        if cache is not None:
            cache["condensed"] = held
    return replace(prior, **held[4]), held[5], held[6]


# The most that a record's log Z may be off in the table, in nats: 2e-5 in all at ten million records, under a hundredth of what a search
# resolves.
_LOOKED_UP = _EPSILON**0.75


def _looked_up(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity) -> LookedUpRecords | None:
    """The records at ``cavity`` in a table (``looked_up_records``), each one's log Z within ``_LOOKED_UP`` nats at every x. None where every
    record is visited by itself: on a device, outside a plan, which alone asks often enough to pay for a table, and where the table has
    as many points as there are records, for a point costs what a record does. Settled once for a plan and held in the open cache: the views
    of one prior share their arrays, and every fixed point has a cavity of its own."""
    cache = _STEP_CACHE.get()
    if cache is None or (prior.scale_size and _DEVICE.get() is not np):
        return None
    given = cavity, prior.class_rows, prior.scale_design, prior.log_variance_offset, prior.log_variance_grid
    held = cache.get("looked up")
    if held is None or not all(ours is theirs for ours, theirs in zip(given, held[0], strict=True)):
        cache.pop("looked up", None)
        table, precision = None, cavity.precision
        if np.any(precision > 0.0) and np.all((precision > 0.0) | ((precision == 0.0) & (cavity.shift == 0.0))):
            theta = _density_and_scale(prior, coefficients)[1]
            table = LookedUpRecords(
                prior.class_rows, log_scale(prior, coefficients), prior.scale_design, theta, prior.log_variance_grid, precision, cavity.shift, _LOOKED_UP,
            )
            if table.points(theta) >= prior.variant_count:
                table = None
        held = cache["looked up"] = given, table
    return held[1]


def _class_terms(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int
) -> Iterator[tuple[int, I64Array, _Components]]:
    """(class, rows, components) over every chunk of every class."""
    log_density = class_log_density(prior, coefficients)
    scales = log_scale(prior, coefficients)
    for class_position, rows, kernel_rows in _kernel_chunks(prior, scales, cavity, working_bytes):
        yield class_position, rows, kernel_rows.components(log_density[class_position])


def tilted_moments(
    prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, cavity: Cavity, working_bytes: int,
    array_module: ModuleType | None = None,
) -> TiltedMoments:
    """log Z_j and the exact tilted mean and variance of every effect; with ``array_module`` CuPy, by the fused
    device kernel (``engine_kernels``) within ``working_bytes`` of device memory; None takes the fit's device."""
    if array_module is None:
        array_module = _DEVICE.get()
    if array_module is not np:
        on_device = engine_kernels.tilted_moments(
            array_module, prior.class_index, class_log_density(prior, hyperparameters.coefficients),
            log_scale(prior, hyperparameters.coefficients), prior.log_variance_grid, cavity.precision, cavity.shift, working_bytes,
        )
        log_normalizer, mean, variance = (array_module.asnumpy(values) for values in on_device[:3])
        return TiltedMoments(log_normalizer=log_normalizer, mean=mean, variance=variance)
    log_normalizer = np.empty(prior.variant_count)
    mean = np.empty(prior.variant_count)
    variance = np.empty(prior.variant_count)
    # The host's moments are the host's terms: the scope's device would otherwise form them (``_class_terms`` reads it).
    with device_scope(np):
        for _class, rows, terms in _class_terms(prior, hyperparameters.coefficients, cavity, working_bytes):
            shift = cavity.shift[rows]
            conditional = terms.conditional_variance
            first_moment = np.sum(terms.responsibility * conditional, axis=1)
            # Var = E_w[c] + h^2 Var_w(c): both terms are non-negative, so nothing cancels.
            spread = np.sum(terms.responsibility * np.square(conditional - first_moment[:, None]), axis=1)
            log_normalizer[rows] = terms.log_normalizer
            mean[rows] = shift * first_moment
            variance[rows] = first_moment + np.square(shift) * spread
    return TiltedMoments(log_normalizer=log_normalizer, mean=mean, variance=variance)


def noise_gain(new_noise: float, old_noise: float, sample_count: int, covariate_count: int) -> float:
    """The evidence gain of moving sigma^2 from ``old_noise`` to its stationary value ``new_noise`` with q held:
    1/2 (n - k) (r - 1 - log r), r = new / old. It is never negative, since r - 1 >= log r."""
    ratio = float(new_noise) / float(old_noise)
    return 0.5 * (sample_count - covariate_count) * (ratio - 1.0 - float(np.log(ratio)))


# ------------------------------------------------------------------ the hyper objective


@dataclass(frozen=True)
class _Objective:
    """sum_j log Z_j at fixed cavities, its gradient and Hessian in z, the sum of |log Z_j| (its scale), and ``rounding``,
    a bound on |value - sum_j log Z_j| in double precision: each term's own (``_Components.rounding``) plus the
    recursive summation's, at most (p - 1) eps of the terms' sizes (Higham, Accuracy and Stability of Numerical
    Algorithms, 2nd ed., Lemma 3.1)."""

    value: float
    gradient: F64Array
    hessian: F64Array
    magnitude: float
    rounding: float
    # What the records' table adds to the value at most (``_looked_up``), within ``rounding`` too: gradient and Hessian are the exact derivatives of
    # the table's own sum, but some values that a search compares with this one visit every record. V's error takes it once.
    looked_up: float = 0.0


@compiled(error_model="numpy", inline="always")
def _variance_terms(variance, precision, shift_square, tiny):
    """One effect's terms at a node of variance v, as ``engine_kernels``' node_terms computes them: (retained r,
    q r, v r, a = h^2 v r)."""
    ratio = variance * precision
    retained = 1.0 / (1.0 + ratio)
    if abs(ratio) * tiny < 0.5:
        ratio_retained = ratio * retained
        conditional = variance * retained
    else:
        ratio_retained = 1.0 / (1.0 + 1.0 / ratio)
        conditional = 1.0 / (1.0 / variance + precision)
    return retained, ratio_retained, conditional, shift_square * conditional


@compiled(error_model="numpy", inline="always")
def _node_terms(log_scale_value, node, precision, shift_square, tiny):
    """One effect's terms at one node, as ``engine_kernels``' node_terms computes them: (retained r, q r, v r,
    a = h^2 v r, log sqrt(r), improper)."""
    variance = np.exp(log_scale_value + node)
    ratio = variance * precision
    retained, ratio_retained, conditional, signal = _variance_terms(variance, precision, shift_square, tiny)
    if np.isinf(variance) and precision > 0.0:
        log_root = -0.5 * (log_scale_value + node + np.log(precision))
    else:
        log_root = -0.5 * np.log1p(ratio)
    return retained, ratio_retained, conditional, signal, log_root, ratio <= -1.0


# The records an annotated pass takes together, whose products are one sum of eight terms an entry, and the most parts it sums apart. Both only set
# the speed; the parts are as many whatever the threads, and so is the result.
_ROWS_TOGETHER = 8
_RECORD_PARTS = 64


@compiled(error_model="numpy")
def _responses(position, log_density, density, grid, exp_grid, log_scale_value, P, h2, terms, powers, firsts, seconds, thirds):
    """One record of class ``position``: its responsibilities r in ``terms``, the derivatives of its nodes' log terms in log u
    (``_components``), and (log Z, whether some 1 + v P <= 0). Summed in linear terms as ``_moving_line_rows`` sums a row, or by
    ``_moving_exact`` where that cannot."""
    base = np.exp(log_scale_value)
    low, top = base * exp_grid[0], base * exp_grid[-1]
    for k in range(exp_grid.shape[0]):
        # The limits where a variance leaves the normal range, as in ``_kernel_terms``.
        variance = base * exp_grid[k]
        ratio = variance * P
        retained, gone, signal = 1.0 / (1.0 + ratio), 1.0 / (1.0 + 1.0 / ratio), h2 / (1.0 / variance + P)
        firsts[k] = 0.5 * (retained * signal - gone)
        seconds[k] = 0.5 * signal * retained * (2.0 * retained - 1.0) - 0.5 * gone * retained
        thirds[k] = 0.5 * signal * retained * (6.0 * retained * retained - 6.0 * retained + 1.0) - 0.5 * gone * retained * (2.0 * retained - 1.0)
    if base > 0.0 and low > 0.0 and np.isfinite(top) and np.isfinite(top * P) and 1.0 + top * P > 0.0 and 1.0 + low * P > 0.0:
        m = 0.5 * h2 * (top / (1.0 + top * P))
        _moving_node_terms(density[position], exp_grid, base, P, h2, m, terms, powers)
        total = _moving_node_sum(terms, powers, powers.view(np.int64))
        if total >= _LOST_BELOW and np.isfinite(total):
            for k in range(terms.shape[0]):
                terms[k] *= powers[k] / total
            return np.log(total) + m, False
    value, _first, _second, improper = _moving_exact(log_density, position, log_scale_value, grid, P, h2, terms)
    for k in range(terms.shape[0]):
        terms[k] = np.exp(terms[k] - value)
    return value, improper


@compiled(error_model="numpy", fastmath={"reassoc", "contract"})
def _dot(left, right):
    total = 0.0
    for k in range(left.shape[0]):
        total += left[k] * right[k]
    return total


@compiled(error_model="numpy", fastmath={"contract"})
def _add_products(left, right, out, symmetric):
    """out += left' right over ``_ROWS_TOGETHER`` rows; its lower triangle alone where it is ``symmetric``."""
    a, b, c, d, e, f, g, h = right
    for i in range(left.shape[1]):
        q, r, s, t, u, v, w, x = left[:, i]
        into = out[i]
        for j in range(i + 1 if symmetric else right.shape[1]):
            into[j] += q * a[j] + r * b[j] + s * c[j] + t * d[j] + u * e[j] + v * f[j] + w * g[j] + x * h[j]


@compiled(error_model="numpy", fastmath={"contract"})
def _add_band(weight, rows, band, out):
    """The ``band``-th ``_ROWS_TOGETHER`` rows of ``_weighted_squares``."""
    first = _ROWS_TOGETHER * band
    last = min(rows.shape[1], first + _ROWS_TOGETHER)
    whole = rows.shape[0] - rows.shape[0] % _ROWS_TOGETHER
    for start in range(0, whole, _ROWS_TOGETHER):
        a, b, c, d, e, f, g, h = rows[start : start + _ROWS_TOGETHER]
        for i in range(first, last):
            q, r, s, t = weight[start] * a[i], weight[start + 1] * b[i], weight[start + 2] * c[i], weight[start + 3] * d[i]
            u, v, w, x = weight[start + 4] * e[i], weight[start + 5] * f[i], weight[start + 6] * g[i], weight[start + 7] * h[i]
            into = out[i]
            for j in range(i + 1):
                into[j] += q * a[j] + r * b[j] + s * c[j] + t * d[j] + u * e[j] + v * f[j] + w * g[j] + x * h[j]
    for row in range(whole, rows.shape[0]):
        one = rows[row]
        for i in range(first, last):
            into, factor = out[i], weight[row] * one[i]
            for j in range(i + 1):
                into[j] += factor * one[j]


@compiled(parallel=True, error_model="numpy")
def _weighted_squares(weight, rows):
    """rows' diag(weight) rows, its lower triangle. A task has bands of the result and no sum of its own: one from the top and one from the
    bottom, so all have the same work."""
    nodes = rows.shape[1]
    out = np.zeros((nodes, nodes))
    bands = (nodes + _ROWS_TOGETHER - 1) // _ROWS_TOGETHER
    for task in numba.prange((bands + 1) // 2):
        _add_band(weight, rows, task, out)
        if bands - 1 - task > task:
            _add_band(weight, rows, bands - 1 - task, out)
    return out


@compiled(parallel=True, error_model="numpy")
def _objective_sums(position, log_density, density, grid, rows, log_scales, precision, shift, design, hessian_too):
    """Over the records ``rows`` of class ``position``, with D = r - pi and G = r (d1 - mean d1) a record's rows over the nodes, S its design
    row and c = Var_r(d1) + E_r[d2]: the sums of log Z, of its size, of D, of D'D (the lower triangle), of G'S, of S mean d1 and of
    S'c S; and whether some 1 + v P <= 0. No array of records x nodes is formed: at 100,000 records and 135 nodes those were 220 MB a call,
    and their pages, not the arithmetic, took most of the time."""
    count, nodes, columns = rows.shape[0], grid.shape[0], design.shape[1]
    parts = min(_RECORD_PARTS, count // _ROWS_TOGETHER + 1)
    exp_grid = np.exp(grid)
    squares = nodes if hessian_too else 0
    values, summed, slope = np.zeros((parts, 2)), np.zeros((parts, nodes)), np.zeros((parts, columns))
    outer, cross, curve = np.zeros((parts, squares, nodes)), np.zeros((parts, squares, columns)), np.zeros((parts, columns, columns))
    bad = np.zeros(parts, dtype=np.bool_)
    for part in numba.prange(parts):
        terms, powers, firsts, seconds, thirds = np.empty(nodes), np.empty(nodes), np.empty(nodes), np.empty(nodes), np.empty(nodes)
        deviations, centred = np.zeros((_ROWS_TOGETHER, nodes)), np.zeros((_ROWS_TOGETHER, nodes))
        designs, curved = np.zeros((_ROWS_TOGETHER, columns)), np.zeros((_ROWS_TOGETHER, columns))
        start, stop = count * part // parts, count * (part + 1) // parts
        for first in range(start, stop, _ROWS_TOGETHER):
            here = min(_ROWS_TOGETHER, stop - first)
            for unused in range(here, _ROWS_TOGETHER):
                deviations[unused], centred[unused], designs[unused], curved[unused] = 0.0, 0.0, 0.0, 0.0
            for i in range(here):
                row = rows[first + i]
                value, improper = _responses(position, log_density, density, grid, exp_grid, log_scales[row], precision[row], shift[row] * shift[row], terms, powers, firsts, seconds, thirds)
                if improper:
                    bad[part] = True
                values[part, 0] += value
                values[part, 1] += abs(value)
                mean = _dot(terms, firsts)
                for k in range(nodes):
                    firsts[k] -= mean
                    deviations[i, k] = terms[k] - density[position, k]
                    centred[i, k] = terms[k] * firsts[k]
                    summed[part, k] += deviations[i, k]
                curvature = _dot(centred[i], firsts) + _dot(terms, seconds)
                for column in range(columns):
                    designs[i, column] = design[row, column]
                    curved[i, column] = curvature * designs[i, column]
                    slope[part, column] += mean * designs[i, column]
            if hessian_too:
                _add_products(deviations, deviations, outer[part], True)
                _add_products(centred, designs, cross[part], False)
                _add_products(designs, curved, curve[part], False)
    for part in range(1, parts):
        values[0] += values[part]
        summed[0] += summed[part]
        slope[0] += slope[part]
        outer[0] += outer[part]
        cross[0] += cross[part]
        curve[0] += curve[part]
        bad[0] = bad[0] or bad[part]
    return values[0, 0], values[0, 1], summed[0], outer[0], cross[0], slope[0], curve[0], bad[0]


def _host_objective(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, hessian_too: bool) -> _Objective:
    """``_data_objective`` on the host where the log scales move with x (an annotation scale design): one pass over the
    records of each class (``_objective_sums``). The held kernel rows (``_kernel_chunks``) are keyed by the scales, so
    every evaluation inside a maximization formed them afresh. So is the rounding bound the device kernel's."""
    grid_size = prior.grid_size
    dimension = prior.density_size + prior.scale_size
    scale_span = slice(prior.density_size, dimension)
    log_density = class_log_density(prior, coefficients)
    density = np.exp(log_density)
    scales = log_scale(prior, coefficients)
    gradient, hessian = np.zeros(dimension), np.zeros((dimension, dimension))
    value = magnitude = 0.0
    for class_position, rows in enumerate(prior.class_rows):
        total, size, summed, outer, cross, slope, curve, improper = row_kernel(
            _objective_sums, rows.shape[0] * grid_size, class_position, log_density, density, prior.log_variance_grid, rows, scales,
            cavity.precision, cavity.shift, prior.scale_design, hessian_too,
        )
        if improper:
            raise FloatingPointError("a cavity is improper on the lattice: 1 + v P <= 0")
        value, magnitude = value + float(total), magnitude + float(size)
        span, mass = slice(class_position * grid_size, (class_position + 1) * grid_size), density[class_position]
        gradient[span] = summed
        gradient[scale_span] += slope
        if hessian_too:
            hessian[span, span] = np.diag(summed) - np.tril(outer) - np.tril(outer, -1).T - np.outer(summed, mass) - np.outer(mass, summed)
            hessian[span, scale_span] = cross
            hessian[scale_span, span] = cross.T
            hessian[scale_span, scale_span] += curve
    return _Objective(
        value=value, gradient=gradient, hessian=hessian, magnitude=magnitude,
        rounding=(grid_size + 1 + prior.variant_count) * _EPSILON * magnitude,
    )


class PlanTooLong(Exception):
    """A model's plans took ``PLAN_PASSES`` passes with no new fixed point. No numerical error, so nothing in a plan that goes on
    after one of those, with another start or a shorter step, goes on after this."""


def _spend_pass() -> None:
    left = _PASSES_LEFT.get()
    if left is not None:
        left[0] -= 1
        if left[0] < 0:
            raise PlanTooLong(f"its plan took {PLAN_PASSES} passes over the records (``scale_mixture_ep.PLAN_PASSES``)")
        if left[0] % (PLAN_PASSES // 10) == 0:
            log(f"eb plan: {PLAN_PASSES - left[0]:,} of at most {PLAN_PASSES:,} passes over the records")


def _data_objective(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int, array_module: ModuleType | None = None, hessian_too: bool = True
) -> _Objective:
    """For variant j of class c, with responsibilities w_j, component derivatives g_jk and their mean gbar_j, in z:
    d/deta_c = w_j - pi_c and d/d(scale) = gbar_j d_j (d_j the variant's scale-design row);
    d2/deta_c2 = diag(w_j) - w_j w_j' - (diag pi_c - pi_c pi_c'), d2/deta_ck d(scale) = w_jk (g_jk - gbar_j) d_j,
    and d2/d(scale)2 = (Var_w(g_j) + E_w[dg_j/deta]) d_j d_j'. With ``array_module`` CuPy, by the fused device kernel.
    With ``hessian_too`` false the Hessian is left zero (a gradient's pass: the p x K^2 responsibility products are the
    pass's bulk), on the host path. ``array_module`` None takes the fit's device (``device_scope``), and the host for a prior
    without a scale design, whose records are few there (``_condensed``). On the host a plan's many records are read from their
    table (``_looked_up``)."""
    _spend_pass()
    if array_module is None:
        array_module = _DEVICE.get() if prior.scale_size else np
    if array_module is not np:
        class_rows, scales, precision, shift, scale_design = _device_inputs(prior, log_scale(prior, coefficients), cavity)
        value, gradient, hessian, magnitude = engine_kernels.objective_statistics(
            array_module, class_rows, class_log_density(prior, coefficients), scales, prior.log_variance_grid, precision, shift,
            scale_design,
        )
        # The device kernel returns the terms' sizes, not their pieces: the bound is the summation lemma's on K-term
        # log-sum-exps and p terms, (K + 1 + p) eps of the sizes.
        found = _Objective(
            value=value, gradient=gradient, hessian=hessian, magnitude=magnitude,
            rounding=(prior.grid_size + 1 + prior.variant_count) * _EPSILON * magnitude,
        )
    elif (table := _looked_up(prior, coefficients, cavity)) is not None:
        value, error, magnitude, gradient, hessian = table.objective(
            class_log_density(prior, coefficients), _density_and_scale(prior, coefficients)[1], hessian_too,
        )
        found = _Objective(
            value=value, gradient=gradient, hessian=hessian, magnitude=magnitude,
            rounding=(prior.grid_size + 1 + prior.variant_count) * _EPSILON * magnitude + error, looked_up=error,
        )
    elif prior.scale_size:
        found = _host_objective(prior, coefficients, cavity, hessian_too)
    else:
        found = _held_rows_objective(prior, coefficients, cavity, working_bytes, hessian_too)
    _balance(prior, coefficients, found)
    return found


def _balance(prior: ScaleMixturePrior, coefficients: F64Array, objective: _Objective) -> None:
    """Make ``objective``'s gradient and Hessian sum to zero over each class's nodes, as they do exactly, in place. A node that holds nearly all
    of its class has entries that are differences of large sums, whose rounding drowns the curvature V's determinant reads. So the diagonal
    is the negative sum of its row's other entries, and the heaviest node's gradient and scale entries are minus the sums over the others."""
    scales = slice(prior.density_size, prior.density_size + prior.scale_size)
    for class_position, node in enumerate(np.argmax(class_log_density(prior, coefficients), axis=1)):
        start = class_position * prior.grid_size
        span, own = slice(start, start + prior.grid_size), start + int(node)
        block = objective.hessian[span, span]
        np.fill_diagonal(block, 0.0)
        np.fill_diagonal(block, -np.sum(block, axis=1))
        objective.gradient[own] = 0.0
        objective.gradient[own] = -float(np.sum(objective.gradient[span]))
        objective.hessian[own, scales] = 0.0
        objective.hessian[own, scales] = objective.hessian[scales, own] = -np.sum(objective.hessian[span, scales], axis=0)


def _held_rows_objective(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int, hessian_too: bool) -> _Objective:
    """``_data_objective`` on the host without a scale design, from the condensed records' kernel rows (``_condensed``,
    ``_kernel_chunks``), held across a hyper step's passes."""
    grid_size = prior.grid_size
    gradient = np.zeros(prior.density_size)
    hessian = np.zeros((prior.density_size, prior.density_size))
    value = magnitude = 0.0
    rounding = prior.variant_count * (grid_size + 1) * _EPSILON
    density = np.exp(class_log_density(prior, coefficients))
    for class_position, class_rows in enumerate(prior.class_rows):
        mass, span = density[class_position], slice(class_position * grid_size, (class_position + 1) * grid_size)
        gradient[span] = -class_rows.shape[0] * mass
        if hessian_too:
            hessian[span, span] = class_rows.shape[0] * (np.outer(mass, mass) - np.diag(mass))
    records, few_cavity, weights = _condensed(prior, coefficients, cavity)
    for class_position, rows, terms in _class_terms(records, coefficients, few_cavity, working_bytes):
        weight, span = weights[rows], slice(class_position * grid_size, (class_position + 1) * grid_size)
        value += float(weight @ terms.log_normalizer)
        magnitude += float(np.abs(weight) @ np.abs(terms.log_normalizer))
        rounding += float(np.abs(weight) @ terms.rounding)
        summed = np.einsum("i,ij->j", weight, terms.responsibility)
        gradient[span] += summed
        if hessian_too:
            lower = row_kernel(_weighted_squares, terms.responsibility.size, weight, terms.responsibility)
            hessian[span, span] += np.diag(summed) - lower - np.tril(lower, -1).T
    return _Objective(
        value=value, gradient=gradient, hessian=hessian, magnitude=magnitude, rounding=rounding + max(weights.shape[0] - 1, 0) * _EPSILON * magnitude,
    )


def _data_value(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int, array_module: ModuleType | None = None
) -> float:
    """sum_j log Z_j alone: a trial point's evaluation; ``array_module`` as in ``_data_objective``."""
    _spend_pass()
    log_density = class_log_density(prior, coefficients)
    scales = log_scale(prior, coefficients)
    if array_module is None:
        array_module = _DEVICE.get() if prior.scale_size else np
    if array_module is not np:
        _rows, device_scales, precision, shift, _design = _device_inputs(prior, scales, cavity)
        log_normalizer, _mean, _variance, improper = engine_kernels.tilted_moments(
            array_module, prior.class_index, log_density, device_scales, prior.log_variance_grid, precision, shift, working_bytes, check=False,
        )
        # The value and the improper flag in one transfer (each read is a sync; this is a trial's evaluation).
        total, flag = to_host(array_module.stack([log_normalizer.sum(), improper[0].astype(array_module.float64)]))
        engine_kernels._raise_if_improper(np.array([flag]))
        return float(total)
    table = _looked_up(prior, coefficients, cavity)
    if table is not None:
        return float(table.values(log_density[None], _density_and_scale(prior, coefficients)[1][None])[0][0])
    if prior.scale_size:
        # The log scales move with x: one fused pass per row (``_moving_line_sum`` at a single step), not held rows.
        zero = np.zeros(1)
        return float(sum(
            _moving_line_sum(log_density[class_position][None, :], scales[rows], np.zeros(rows.shape[0]), zero, prior.log_variance_grid,
                             cavity.precision[rows], cavity.shift[rows], working_bytes, array_module=np)[0, 0]
            for class_position, rows in enumerate(prior.class_rows) if rows.shape[0]
        ))
    records, few_cavity, weights = _condensed(prior, coefficients, cavity)
    return sum(
        float(weights[rows] @ kernel_rows.normalizers(log_density[class_position])[0])
        for class_position, rows, kernel_rows in _kernel_chunks(records, records.log_variance_offset, few_cavity, working_bytes)
    )


def _penalty_matrix(prior: ScaleMixturePrior, log_smoothing: F64Array) -> F64Array:
    """S_rho over x: each block's matrix times its weight."""
    penalty = np.zeros((prior.coefficient_size, prior.coefficient_size))
    for block, log_weight in zip(prior.smoothing_blocks, log_smoothing):
        penalty[np.ix_(block.coordinates, block.coordinates)] += np.exp(log_weight) * block.matrix
    return penalty


def _penalty_value(prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array) -> tuple[float, F64Array]:
    """1/2 sum_i lambda_i ||R_i x_i||^2 and its gradient, from the square-root factors."""
    value = 0.0
    gradient = np.zeros_like(coefficients)
    for block, log_weight in zip(prior.smoothing_blocks, log_smoothing):
        residual = block.factor @ coefficients[block.coordinates]
        value += 0.5 * float(np.exp(log_weight)) * float(residual @ residual)
        gradient[block.coordinates] += np.exp(log_weight) * (block.factor.T @ residual)
    return value, gradient


def _penalized(
    prior: ScaleMixturePrior, objective: _Objective, log_smoothing: F64Array, penalty: F64Array, cavity: Cavity, working_bytes: int, coefficients: F64Array
) -> tuple[float, F64Array, F64Array, _Response]:
    """The penalized objective, its gradient and Hessian in x, less the local model's term where the prior has an
    anchor (``_response``; ``penalty`` stays S alone), and that term."""
    mapping = prior.coefficient_map
    penalty_value, penalty_gradient = _penalty_value(prior, log_smoothing, coefficients)
    response = _response(prior, coefficients, cavity, working_bytes)
    hessian = mapping.T @ objective.hessian @ mapping - penalty
    if prior.anchor is not None:
        hessian = hessian - response.curvature
    return objective.value - penalty_value - response.value, mapping.T @ objective.gradient - penalty_gradient - response.gradient, hessian, response


def _resolved_spectrum(spectrum: tuple[F64Array, F64Array]) -> tuple[F64Array, F64Array]:
    """The spectrum with every eigenvalue within the eigendecomposition's rounding of zero (eps times the dimension
    times the largest magnitude) raised to that floor: such a direction is flat to double precision, neither an
    ascent to follow nor a negative curvature to leave by (on a weak-data verification case the smallest eigenvalue
    of -H sat at +-1e-14 and flipped sign between iterates, and the trust-region step walked 2-10 units along it)."""
    eigenvalues, eigenvectors = spectrum
    floor = _EPSILON * eigenvalues.shape[0] * max(float(np.max(np.abs(eigenvalues))), np.finfo(np.float64).tiny)
    return np.where(np.abs(eigenvalues) <= floor, floor, eigenvalues), eigenvectors


def _spectrum(negative_hessian: F64Array) -> tuple[F64Array, F64Array]:
    """-H's eigendecomposition (of its symmetric part), shared by every step taken at one point."""
    return np.linalg.eigh(0.5 * (negative_hessian + negative_hessian.T))


def _ascent_direction(negative_hessian: F64Array, gradient: F64Array, spectrum: tuple[F64Array, F64Array] | None = None) -> F64Array:
    """The Newton direction on -H with every eigenvalue replaced by its magnitude (an ascent direction where -H is indefinite).

    Eigenvalues below eps times the largest are raised to that floor, the rounding level of the spectrum.
    """
    eigenvalues, eigenvectors = _spectrum(negative_hessian) if spectrum is None else spectrum
    magnitudes = np.maximum(np.abs(eigenvalues), _EPSILON * float(np.max(np.abs(eigenvalues))))
    return eigenvectors @ ((eigenvectors.T @ gradient) / magnitudes)


def _first_radius(gradient: F64Array, spectrum: tuple[F64Array, F64Array], resolution: float, rounding: float) -> float:
    """The first trust radius at gradient g and curvature ``spectrum``: the Cauchy step's length, ||g||^3 / g'|H|g, since Newton's has no bound
    where the data barely curve. What is left of g on a stiff direction can make it shorter than x's ``resolution``, and no step would move x:
    then it is Newton's length on the directions whose own gain, g_i^2 / (2 |h_i|), is above ``rounding``."""
    components = spectrum[1].T @ gradient
    magnitudes = np.abs(spectrum[0])
    curvature = float(np.sum(magnitudes * np.square(components)))
    if not curvature > 0.0:
        return 0.0
    cauchy = float(np.linalg.norm(gradient)) ** 3 / curvature
    if not cauchy <= resolution:
        return cauchy
    gains = magnitudes > 0.0
    gains[gains] = 0.5 * np.square(components[gains]) / magnitudes[gains] > rounding
    return float(np.linalg.norm(components[gains] / magnitudes[gains]))


def _trust_region_step(
    negative_hessian: F64Array, gradient: F64Array, radius: float, spectrum: tuple[F64Array, F64Array] | None = None
) -> F64Array:
    """The maximizer of g's - s'(-H)s/2 over ||s|| <= radius (More and Sorensen), from -H's eigendecomposition.

    s(mu) = (-H + mu I)^-1 g with mu >= max(0, -lambda_min) and ||s(mu)|| = radius unless the Newton
    step of a positive definite -H already fits; ||s(mu)|| falls monotonically in mu, so mu is bisected
    to double precision between its bounds.
    """
    if not radius > 0.0:
        raise FloatingPointError("the trust radius has no positive length")
    eigenvalues, eigenvectors = _spectrum(negative_hessian) if spectrum is None else spectrum
    components = eigenvectors.T @ gradient
    if eigenvalues[0] > 0.0:
        newton = components / eigenvalues
        if float(np.linalg.norm(newton)) <= radius:
            return eigenvectors @ newton
    lower = max(0.0, -float(eigenvalues[0]))
    upper = lower + float(np.linalg.norm(gradient)) / radius
    while upper - lower > _EPSILON * upper:
        middle = 0.5 * (lower + upper)
        if middle in (lower, upper):
            break
        if float(np.linalg.norm(components / (eigenvalues + middle))) > radius:
            lower = middle
        else:
            upper = middle
    shifted = eigenvalues + upper
    # More and Sorensen's hard case: -H is not positive definite, and no mu > -lambda_min reaches the boundary, because
    # g has no part on -H's lowest eigenspace (or one below mu's resolution, where mu = -lambda_min exactly and the
    # shifted eigenvalue there is 0) and the rest of the step at mu = -lambda_min lies inside the radius. The
    # maximizer then keeps the rest at mu = -lambda_min and reaches the boundary along the lowest eigenvector, on g's
    # side where g has a part there (either side ascends equally where it has none).
    at_lower = eigenvalues + lower
    lowest = ~(at_lower > 0.0)
    rest = np.where(lowest, 0.0, components / np.where(lowest, 1.0, at_lower))
    unresolved = not np.all(shifted > 0.0)
    orthogonal = not np.any(components[lowest] != 0.0) and float(rest @ rest) <= radius * radius
    if eigenvalues[0] > 0.0 or not (unresolved or orthogonal):
        return eigenvectors @ (components / shifted)
    reach = float(np.sqrt(max(radius * radius - float(rest @ rest), 0.0)))
    first = int(np.flatnonzero(lowest)[0])
    rest[first] = reach if components[first] >= 0.0 else -reach
    return eigenvectors @ rest


def _data_ceiling(cavity: Cavity) -> float:
    """An upper bound on the data objective sum_j log Z_j over every prior: Z_j = int l_j p_j <= sup_beta l_j(beta) =
    exp(h_j^2 / (2 P_j)) (P_j > 0; infinite where a cavity precision is not positive)."""
    if np.any(cavity.precision <= 0.0):
        return np.inf
    return float(np.sum(0.5 * np.square(cavity.shift) / cavity.precision))


def _objective_ceiling(prior: ScaleMixturePrior, penalty: F64Array, cavity: Cavity) -> float:
    """An upper bound on the penalized objective F - P - A over every x: Z_j = int l_j p_j <= sup_beta l_j(beta) =
    exp(h_j^2 / (2 P_j)) for every prior (P_j > 0; no bound where a cavity precision is not positive), and the
    quadratic P + A = 1/2 x'(S + C)x - b'x + c has a minimum c - 1/2 b'(S + C)^+ b where S + C is positive
    semidefinite with b in its range (none otherwise: the local model is then unbounded, and the maximizer's other
    stops end it). The local model's own term (``_response``) is a part of that quadratic where it is a gain, and no gain otherwise.
    Infinite where either part has no bound."""
    data_bound = _data_ceiling(cavity)
    if not np.isfinite(data_bound):
        return np.inf
    quadratic = penalty.copy()
    linear = np.zeros(penalty.shape[0])
    constant = 0.0
    if prior.anchor is not None:
        quadratic = quadratic + prior.anchor.matrix
        linear = prior.anchor.linear
        constant = 0.5 * prior.anchor.constant
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (quadratic + quadratic.T))
    floor = _EPSILON * eigenvalues.shape[0] * max(float(np.max(np.abs(eigenvalues))), np.finfo(np.float64).tiny)
    if eigenvalues.size and float(eigenvalues[0]) < -floor:
        return np.inf
    components = eigenvectors.T @ linear
    positive = eigenvalues > floor
    if np.any(np.abs(components[~positive]) > floor * max(float(np.max(np.abs(components), initial=0.0)), 1.0)):
        return np.inf
    minimum = constant - 0.5 * float(np.sum(np.square(components[positive]) / eigenvalues[positive]))
    return data_bound - min(minimum, 0.0)


def _left_out(left_out: F64Array, step: F64Array, before: _Response, after: _Response) -> F64Array:
    """What ``_Response.curvature`` leaves out of the term's second derivative, from its gradients at both ends of a step: the symmetric
    rank-one update (Nocedal and Wright, 6.24, skipped by 6.26)."""
    missed = after.gradient - before.gradient - (after.curvature + left_out) @ step
    along = float(missed @ step)
    if not abs(along) > _HALF_PRECISION * float(np.linalg.norm(missed)) * float(np.linalg.norm(step)):
        return left_out
    return left_out + np.outer(missed, missed) / along


def _maximize_coefficients(
    prior: ScaleMixturePrior, log_smoothing: F64Array, start: F64Array, cavity: Cavity, working_bytes: int, tolerance: float, refused: float = np.inf
) -> tuple[F64Array, _Objective]:
    """Trust-region Newton ascent of the penalized objective at fixed penalty weights.

    The objective is not concave in log g, so each step maximizes the quadratic model inside a radius
    (More-Sorensen); a trial costs one value-only pass, and the radius follows the ratio of actual to
    predicted gain (Nocedal and Wright, Algorithm 4.1). It stops at a strict maximum, where -H is positive
    definite and the Newton step's predicted gain is below ``tolerance`` nats (the resolution the caller
    certifies); a saddle's negative curvature is followed by the trust-region step instead. It also stops when no
    step longer than half of double precision raises the objective. Where the model predicts no gain above the
    objective's rounding inside the radius, a value-only trial would compare two values at their rounding (on
    gene 1's release trials, whose penalized directions carry a data curvature 1e-9 of the penalty's scale, the
    loop once accepted rounding-level gains and doubled its radius without end): such a step is judged on the
    gradient instead, taken where its decrement in the current metric falls, so x reaches a stationary point to the gradient's resolution when the tolerance asks for it (the
    engine's verification harness asks with tolerance 0: the value's rounding is not the gradient's).

    Away from its fixed point the local model's term has more curvature than ``_penalized`` gives; Newton's steps without it close only a fixed
    share of the way each. The climb learns it from the term's gradients on the way (``_left_out``).

    It ends too once the objective is above ``refused``, a level above which the caller takes no point: the ascent
    never comes back below it.
    """
    penalty = _penalty_matrix(prior, log_smoothing)
    ceiling = _objective_ceiling(prior, penalty, cavity)
    coefficients = np.array(start, dtype=np.float64, copy=True)
    objective = _data_objective(prior, coefficients, cavity, working_bytes)
    value, gradient, hessian, term = _penalized(prior, objective, log_smoothing, penalty, cavity, working_bytes, coefficients)
    left_out = np.zeros_like(hessian)
    # -H changes only when a step is accepted: its one eigendecomposition serves the test, the ascent direction and
    # every trust-region trial at that point; a direction flat to rounding counts as flat (``_resolved_spectrum``).
    spectrum = _resolved_spectrum(_spectrum(-hessian))
    ascent = _ascent_direction(-hessian, gradient, spectrum)
    radius = _first_radius(
        gradient, spectrum, _HALF_PRECISION * (1.0 + float(np.linalg.norm(coefficients))), objective.rounding + _EPSILON * abs(value)
    )
    last_contraction: float | None = None
    while True:
        # The objective's own rounding (its terms' and their summation's) plus the penalized value's arithmetic.
        rounding = objective.rounding + _EPSILON * abs(value)
        definite = float(spectrum[0][0]) > 0.0
        if value > refused or (definite and 0.5 * float(gradient @ ascent) <= tolerance):
            return coefficients, objective
        if ceiling - value <= tolerance:
            # No x gains the tolerance over this one: the objective's ceiling (``_objective_ceiling``) is within it.
            # On a gene the data do not see (ENSG00000100385.14 [real]: every |log Z_j| below 1e-9) the objective is
            # flat at its rounding, -H indefinite there at rounding, and the trust region followed that curvature
            # for over an hour at gains of 1e-8.
            return coefficients, objective
        # A NaN radius cannot contract to the limit either.
        if not radius > _HALF_PRECISION * (1.0 + float(np.linalg.norm(coefficients))):
            return coefficients, objective
        step = _trust_region_step(-hessian, gradient, radius, spectrum)
        predicted = float(gradient @ step) + 0.5 * float(step @ hessian @ step)
        if predicted <= rounding:
            # The value cannot resolve this step; the gradient can. The step is taken where the decrement in the
            # current metric falls (a strict maximum), or where the trapezoid
            # gain of the two gradients is positive (a saddle), and the maximization ends otherwise. A step below x's
            # own resolution cannot be told from the point it leaves (the decrements of both sit at their rounding),
            # so it ends the maximization too; and so does a decrement whose ratio to the last one does not fall:
            # Newton approaches a strict maximum quadratically (each ratio smaller than the last), while an objective
            # whose supremum lies at infinity along a direction gives one ratio for ever (the width -> 0 ray on the
            # bench-real genes: steps of one length with the decrement falling by a fixed factor, and a maximization
            # that ran for minutes per start at every release trial).
            if float(np.linalg.norm(step)) <= _HALF_PRECISION * (1.0 + float(np.linalg.norm(coefficients))):
                return coefficients, objective
            candidate = coefficients + step
            candidate_objective = _data_objective(prior, candidate, cavity, working_bytes)
            candidate_value, candidate_gradient, candidate_hessian, candidate_term = _penalized(prior, candidate_objective, log_smoothing, penalty, cavity, working_bytes, candidate)
            decrement = 0.5 * float(gradient @ ascent)
            if definite:
                candidate_decrement = 0.5 * float(candidate_gradient @ _ascent_direction(-hessian, candidate_gradient, spectrum))
                resolved = candidate_decrement < decrement
            else:
                candidate_decrement = np.nan
                resolved = 0.5 * float((gradient + candidate_gradient) @ step) > 0.0
            if not (resolved and np.isfinite(candidate_value)):
                return coefficients, objective
            # The radius follows the same rule as the value's branch, with the trapezoid gain of the two gradients
            # as the step's realized gain: a full-length step that realized three quarters of its model's gain
            # doubles it. Held fixed, a saddle's negative curvature was followed at one radius for ever (on
            # ENSG00000211673.2 [real] steps of 0.0012 along a curvature of -2e-3, each gaining 1e-7 nats, for an
            # hour: the model's gain was below the value's rounding, so the value's branch, whose radius grows,
            # never judged them).
            trapezoid = 0.5 * float((gradient + candidate_gradient) @ step)
            if float(np.linalg.norm(step)) >= radius * (1.0 - _HALF_PRECISION) and trapezoid > 0.75 * predicted:
                radius = 2.0 * radius
            coefficients, objective = candidate, candidate_objective
            if prior.anchor is not None:
                left_out = _left_out(left_out, step, term, candidate_term)
            value, gradient, hessian, term = candidate_value, candidate_gradient, candidate_hessian - left_out, candidate_term
            spectrum = _resolved_spectrum(_spectrum(-hessian))
            ascent = _ascent_direction(-hessian, gradient, spectrum)
            if definite and decrement > 0.0:
                contraction = candidate_decrement / decrement
                if last_contraction is not None and contraction >= last_contraction:
                    return coefficients, objective
                last_contraction = contraction
            continue
        candidate = coefficients + step
        candidate_value = _penalized_at(prior, log_smoothing, candidate, cavity, working_bytes)
        actual = candidate_value - value
        ratio = actual / predicted if predicted > 0.0 else -np.inf
        step_norm = float(np.linalg.norm(step))
        # A gain at the objective's rounding is not a gain: the step is refused, and a refused step shrinks the radius
        # whatever its ratio (a step refused at an unchanged radius would be proposed again without end).
        accepted = bool(np.isfinite(candidate_value)) and actual > rounding
        if not accepted or ratio < 0.25:
            radius = 0.25 * step_norm
        elif ratio > 0.75 and step_norm >= radius * (1.0 - _HALF_PRECISION):
            radius = 2.0 * radius
        if accepted:
            coefficients = candidate
            objective = _data_objective(prior, coefficients, cavity, working_bytes)
            if not np.any(np.abs(objective.gradient) > _EPSILON * objective.magnitude):
                # The data no longer see x: every tilted moment has saturated (the density is a point mass on the
                # lattice to rounding), and what is left moves only by rounding. The point certifies nothing (``_evidence_once``).
                return coefficients, objective
            before = term
            value, gradient, hessian, term = _penalized(prior, objective, log_smoothing, penalty, cavity, working_bytes, coefficients)
            if prior.anchor is not None:
                left_out = _left_out(left_out, step, before, term)
            hessian = hessian - left_out
            spectrum = _resolved_spectrum(_spectrum(-hessian))
            ascent = _ascent_direction(-hessian, gradient, spectrum)


class CavityMoves(Protocol):
    """What the variants' means and variances change by at fixed cavities along r directions E of the coefficients: Y = m_x E and W = v_x E. Held for all variants they would be the
    largest arrays of a fit, so what is wanted of them is formed in one pass over the variants."""

    def sums(self, weight: F64Array, by_mean: F64Array, by_variance: F64Array) -> tuple[F64Array, F64Array]:
        """Y' diag(weight) Y (r x r), and Y' by_mean + W' by_variance (r)."""

    def columns(self, combinations: F64Array, weight: F64Array, out: F64Array) -> None:
        """diag(weight) Y T for the ``combinations`` T (r x s), into the leading s columns of ``out``."""


CavityCurvature = Callable[[CavityMoves, int, float], tuple[F64Array, float]]
"""(those changes, r, e) -> E'(B - A)E (r x r) and the relative error of its solve, e or less where float64 has that: what the cavities' response to the prior adds to the fixed-cavity
curvature (``band_solve.mean_field_curvature``)."""
CavityCoupling = Callable[[F64Array | None], float]
"""q's means at another prior -> D'OD over sum_j P_j D_j^2 for their moves D from the fixed point's, O the precision of q's data off its diagonal: one read
of the genotypes. None -> the same for the fixed point's means themselves, D from zero, without a read."""


class NoCertifiedProgress(FloatingPointError):
    """The outer loop's step shrank to double precision with every trial refused, where no uncertified fit can be
    returned honestly (the weights have no evaluated step, or B + S is indefinite there)."""


class NoResponse(np.linalg.LinAlgError):
    """A fixed point whose responses cannot be solved: their linear system has no factor, or no room for one. The outer loop
    refuses a trial there; asked for at the place a model stands, it ends that model's walk."""


class CurvatureCorrection:
    """C = B - A at a fixed point: the part of the total curvature from the cavities' response, in the full prior's x coordinates.

    V evaluates B + S at the x_rho its search re-maximizes, where no fixed point has been solved; the correction is held
    at the fixed point x_k and A moves with x, so B + S is taken as A(x_rho) + S + C. At x_rho = x_k that is B + S
    exactly, which is where the certificate is taken; elsewhere it is B to first order in x_rho - x_k, as A is. A
    view's coordinates are x = K x_view with M_view = M K, so the correction there is K' C K. For independent effects
    (normal means) the cavities do not move with the prior, so C = 0.

    Either given whole (``coefficient_map`` and ``matrix``), or formed only where it is asked (``form``, from
    ``curvature_correction``): first on the free coefficients of the current edges, and once more, on all of them, when a
    view releases an edge. ``form(E, e)`` is E'B_z E with its response to relative error e, and the error it
    reached; ``tightened`` forms it again where that one stops a certificate.
    """

    def __init__(
        self,
        coefficient_map: F64Array | None = None,
        matrix: F64Array | None = None,
        *,
        mapping: F64Array | None = None,
        form: Callable[[F64Array, float], tuple[F64Array, float]] | None = None,
        fixed_curvature: F64Array | None = None,
        relative_tolerance: float = 0.0,
        start: functools._lru_cache_wrapper[_Start] | None = None,
        coupling: CavityCoupling | None = None,
    ) -> None:
        self.start = start
        self.coupling = coupling
        # o over sum_j P_j D_j^2 for the means' moves D (``_response``): the means' own at first, then what ``hyper_step`` measured.
        self.ratio = 0.0 if coupling is None else coupling(None)
        self.coefficient_map = coefficient_map
        self.matrix = matrix
        self._mapping = mapping
        self._form = form
        self._fixed = fixed_curvature
        # The relative error B's response is asked for; none for a given C.
        self._relative_tolerance = relative_tolerance
        # The directions Q it was formed on (x coordinates, orthonormal), Q'M'B_z M Q and the relative error that reached.
        self._solved: tuple[F64Array, F64Array, float] | None = None

    @property
    def resolution(self) -> float:
        """The relative error of B's response: none for a correction given whole."""
        return 0.0 if self._solved is None else self._solved[2]

    def coupled(self, ratio: float) -> CurvatureCorrection:
        """The same C with another coupling of the means' moves."""
        other = copy.copy(self)
        other.ratio = ratio
        return other

    def tightened(self, relative_tolerance: float) -> CurvatureCorrection:
        """C with B's response to ``relative_tolerance``, on the directions this one has. This correction itself where it is that
        accurate already, or where there is no finer answer: its solve missed what it was asked for, at float64's floor, or a finer
        one has no answer."""
        relative_tolerance = max(relative_tolerance, _EPSILON)
        if self._solved is None or self.resolution <= relative_tolerance or self.resolution > self._relative_tolerance:
            return self
        tightened = CurvatureCorrection(
            mapping=self._mapping, form=self._form, fixed_curvature=self._fixed, relative_tolerance=relative_tolerance, start=self.start, coupling=self.coupling
        )
        tightened.ratio = self.ratio
        try:
            tightened._solve(self._solved[0])
        except NoResponse:
            return self
        return tightened

    def _solve(self, directions: F64Array) -> None:
        assert self._mapping is not None and self._form is not None
        self._solved = directions, *self._form(self._mapping @ directions, self._relative_tolerance)

    def on(self, coefficient_map: F64Array) -> F64Array:
        size = int(coefficient_map.shape[1])
        if self._form is not None:
            return self._lazy(coefficient_map)
        if self.matrix is None or self.coefficient_map is None:
            return np.zeros((size, size))
        basis = np.linalg.lstsq(self.coefficient_map, coefficient_map, rcond=None)[0]
        return basis.T @ self.matrix @ basis

    def _lazy(self, coefficient_map: F64Array) -> F64Array:
        assert self._mapping is not None and self._fixed is not None
        view = np.linalg.lstsq(self._mapping, coefficient_map, rcond=None)[0]
        if view.shape[1] == 0:
            return np.zeros((0, 0))
        missing = view if self._solved is None else view - self._solved[0] @ (self._solved[0].T @ view)
        # A direction is new when the view has a part outside the solved span beyond the span's own rounding.
        values, vectors = np.linalg.eigh(missing.T @ missing)
        new = values > _EPSILON * view.shape[0] * max(float(np.max(np.linalg.eigvalsh(view.T @ view))), np.finfo(np.float64).tiny)
        if np.any(new):
            # Where an edge was released more follow: every direction at once costs about what the next few would, since the form's
            # solve takes the columns' few independent ones.
            self._solve(np.linalg.qr(missing @ vectors[:, new] / np.sqrt(values[new]))[0] if self._solved is None else np.eye(self._mapping.shape[1]))
        assert self._solved is not None
        directions, solved, _reached = self._solved
        weights = directions.T @ view
        total = weights.T @ solved @ weights
        return 0.5 * (total + total.T) - coefficient_map.T @ self._fixed @ coefficient_map


def _records(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity) -> tuple[ScaleMixturePrior, Cavity, F64Array]:
    """The records a sum over the variants runs over, with their weights: the condensed ones without a scale design, else the variants."""
    return (prior, cavity, np.ones(prior.variant_count)) if prior.scale_size else _condensed(prior, coefficients, cavity)


class _Start(NamedTuple):
    """The fixed point x_k of a local model, per record (``_records``): its weight, the tilted mean m_k and variance v_k there, and the mean's first-order moves J
    per node of the density and in log u; and Q = J' V_k^-1 J in z. ``size`` is sum_j m_kj^2 / v_kj, at whose size a sum of moves is rounded."""

    records: ScaleMixturePrior
    weights: F64Array
    mean: F64Array
    variance: F64Array
    by_density: F64Array
    by_log_scale: F64Array
    metric: F64Array
    size: float

    def first_moves(self, directions_z: F64Array) -> F64Array:
        """J times each direction, a column of records each."""
        out = self.by_log_scale[:, None] * (self.records.scale_design @ directions_z[self.records.density_size :])
        for position, class_rows in enumerate(self.records.class_rows):
            rows, span = _contiguous_rows(class_rows), slice(position * self.records.grid_size, (position + 1) * self.records.grid_size)
            out[rows] += dense_product(self.by_density[rows], directions_z[span])
        return out

    def pulled(self, pulls: F64Array) -> F64Array:
        """J' times a pull per record."""
        gradient = np.zeros(self.metric.shape[0])
        for position, class_rows in enumerate(self.records.class_rows):
            rows = _contiguous_rows(class_rows)
            gradient[position * self.records.grid_size : (position + 1) * self.records.grid_size] = pulls[rows] @ self.by_density[rows]
        gradient[self.records.density_size :] = (pulls * self.by_log_scale) @ self.records.scale_design
        return gradient


def _metric_piece(metric: F64Array, span: slice, scales: slice, by_mean: F64Array, by_scale: F64Array, pull: F64Array) -> None:
    """Adds J' diag(pull) J of one class's rows to the upper blocks of ``metric`` in z: J their means' moves per node ``by_mean`` and per scale column ``by_scale``."""
    pulled = (pull[:, None] * by_mean).T
    metric[span, span] += to_host(pulled @ by_mean)
    if by_scale.shape[1]:
        metric[span, scales] += to_host(pulled @ by_scale)
        metric[scales, scales] += to_host((pull[:, None] * by_scale).T @ by_scale)


def _whole_metric(metric: F64Array, density_size: int) -> F64Array:
    """``metric`` with its lower blocks, exactly symmetric."""
    metric[density_size:, :density_size] = metric[:density_size, density_size:].T
    return 0.5 * (metric + metric.T)


def _start_at(prior: ScaleMixturePrior, center: F64Array, cavity: Cavity, working_bytes: int) -> _Start:
    """``_Start`` at z_k = ``center``."""
    one = np.ones(1)
    records, few_cavity, weights = _records(replace(prior, coefficient_map=center[:, None], anchor=None), one, cavity)
    kept, by_density = np.empty((weights.shape[0], 3)), np.empty((weights.shape[0], prior.grid_size))
    metric, scales = np.zeros((center.shape[0], center.shape[0])), slice(prior.density_size, center.shape[0])
    with device_scope(_DEVICE.get() if prior.scale_size else np):
        for class_position, rows, fields, by_mean, _by_second in _derivative_pieces(records, one, few_cavity, working_bytes):
            xp = np if isinstance(fields, np.ndarray) else _DEVICE.get()
            pull = xp.asarray(weights[rows]) / xp.maximum(fields[:, 2], _TINY)
            span = slice(class_position * prior.grid_size, (class_position + 1) * prior.grid_size)
            _metric_piece(metric, span, scales, by_mean, fields[:, 6][:, None] * xp.asarray(records.scale_design[rows]), pull)
            kept[rows], by_density[rows] = to_host(fields[:, _KEPT_FIELDS]), to_host(by_mean)
    mean, variance, by_log_scale = kept.T.copy()
    size = float(np.sum(weights * np.square(mean) / np.maximum(variance, _TINY)))
    return _Start(records, weights, mean, variance, by_density, by_log_scale, _whole_metric(metric, prior.density_size), size)


class _Moves(NamedTuple):
    """What ``_response`` reads of the variants' moves from x_k to one x, or to each step of a line: c; D_1^2 and D^2 over v_k, D^2 over v_x, D D_1 over v_k; and D^2 times P."""

    response: F64Array | float
    first: F64Array | float
    against_start: F64Array | float
    against_own: F64Array | float
    along_first: F64Array | float
    alone: F64Array | float



_OF_LOST = [_Moves._fields.index(name) for name in ("against_own", "alone")]


def _move_sums(
    prior: ScaleMixturePrior, coefficients: F64Array, away_z: F64Array, cavity: Cavity, working_bytes: int, start: _Start
) -> tuple[F64Array, F64Array, F64Array]:
    """``_Moves``' last four at x, z_k and ``away_z`` apart, their gradients in z, a row each, and J' diag(1 / v) J and J' diag(P) J, J the means' first-order moves at x.

    A sum with pulls y on the moves D has the gradient J'y at x; over v_x the variances move too: 2 J'(D / v) - K'(D / v)^2,
    K = dv / dz = ds2 / dz - 2 m dm / dz; and in D D_1 the first-order moves do, by J_k'(D / v_k)."""
    records, few_cavity, weights = _records(prior, coefficients, cavity)
    size, scales = away_z.shape[0], slice(prior.density_size, away_z.shape[0])
    first, variances_k = start.first_moves(away_z[:, None])[:, 0], np.maximum(start.variance, _TINY)
    sums, metrics, pulls = np.zeros(len(_Moves._fields) - 2), np.zeros((2, size, size)), np.empty(weights.shape[0])
    gradients = np.zeros((sums.shape[0], size))
    with device_scope(_DEVICE.get() if prior.scale_size else np):
        for class_position, rows, fields, by_mean, by_second in _derivative_pieces(records, coefficients, few_cavity, working_bytes):
            xp = np if isinstance(fields, np.ndarray) else _DEVICE.get()
            weight, mean, own_first, alone = xp.asarray(weights[rows]), fields[:, 0], xp.asarray(first[rows]), xp.asarray(weights[rows] * few_cavity.precision[rows])
            moves, inverse, own_inverse = mean - xp.asarray(start.mean[rows]), 1.0 / xp.asarray(variances_k[rows]), 1.0 / xp.maximum(fields[:, 2], _TINY)
            by_start, by_own = weight * moves * inverse, moves * own_inverse
            pulls[rows] = to_host(by_start)
            sums += to_host(xp.stack([by_start @ moves, weight @ (by_own * moves), by_start @ own_first, alone @ xp.square(moves)]))
            squared = -weight * xp.square(by_own)
            of_mean = xp.stack([2.0 * by_start, 2.0 * weight * by_own - 2.0 * mean * squared, weight * own_first * inverse, 2.0 * alone * moves])
            by_node, by_scale = of_mean @ by_mean, of_mean * fields[:, 6]
            by_node[1] += squared @ by_second
            by_scale[1] += squared * fields[:, 7]
            span, design = slice(class_position * prior.grid_size, (class_position + 1) * prior.grid_size), xp.asarray(prior.scale_design[rows] if prior.scale_size else records.scale_design[rows])
            gradients[:, span] += to_host(by_node)
            gradients[:, scales] += to_host(by_scale @ design)
            for metric, pull in zip(metrics, (weight * own_inverse, alone), strict=True):
                _metric_piece(metric, span, scales, by_mean, fields[:, 6][:, None] * design, pull)
    gradients[2] += start.pulled(pulls)
    return sums, gradients, np.stack([_whole_metric(metric, prior.density_size) for metric in metrics])


class _Anchor:
    """The evidence's local model about the fixed point x_k where ``correction`` (C = B - A) was solved (``_response``). ``center`` is
    z_k = M x_k, the same in every view, and ``start`` gives what the variants do there; ``matrix``, ``linear`` and ``constant`` are this
    prior's K'CK, K'C x_k and x_k'C x_k (x = K x_view).

    They are formed on first use, from the correction's own lazy solve on this prior's directions: the hyper step
    anchors the full prior, whose local model only its views evaluate (each on its own directions, the free
    coefficients of its edges), so the full lattice's directions are solved only where a view asks for them all."""

    __slots__ = ("correction", "center", "start", "_coefficient_map", "_blocks")

    def __init__(self, correction: CurvatureCorrection, center: F64Array, start: Callable[[], _Start], coefficient_map: F64Array) -> None:
        self.correction, self.center, self.start, self._coefficient_map = correction, center, start, coefficient_map
        self._blocks: F64Array | None = None

    def viewed(self, coefficient_map: F64Array) -> _Anchor:
        """The same local model in another view's coordinates (x_k itself may lie outside the view)."""
        return _Anchor(self.correction, self.center, self.start, coefficient_map)

    def _solved(self) -> F64Array:
        if self._blocks is None:
            self._blocks = self.correction.on(np.column_stack([self._coefficient_map, self.center]))
        return self._blocks

    @property
    def matrix(self) -> F64Array:
        size = self._coefficient_map.shape[1]
        return self._solved()[:size, :size]

    @property
    def linear(self) -> F64Array:
        size = self._coefficient_map.shape[1]
        return self._solved()[:size, size]

    @property
    def constant(self) -> float:
        size = self._coefficient_map.shape[1]
        return float(self._solved()[size, size])

    def before(self, origin: F64Array, steps_z: F64Array) -> F64Array:
        """What lines from x read of a record's fixed point: m_k, v_k, and its first-order moves to x and along each direction in z."""
        start, away = self.start(), self._coefficient_map @ origin - self.center
        return np.column_stack([start.mean, np.maximum(start.variance, _TINY), start.first_moves(np.column_stack([away, steps_z]))])

    def quadratics(self, coefficients: F64Array) -> tuple[float, F64Array, float, F64Array, float]:
        """c = (x - x_k)'C(x - x_k) and its gradient, a_1 = (x - x_k)'Q(x - x_k) and its gradient, and the rounding a sum of moves is known to."""
        moved, away = self.matrix @ coefficients, self._coefficient_map @ coefficients - self.center
        size, pulled = float(coefficients @ moved), self.start().metric @ away
        return (
            size - 2.0 * float(self.linear @ coefficients) + self.constant, 2.0 * (moved - self.linear),
            float(away @ pulled), 2.0 * (self._coefficient_map.T @ pulled), _EPSILON * (self.start().size + abs(size) + abs(self.constant)),
        )


def _anchored(prior: ScaleMixturePrior, correction: CurvatureCorrection, center: F64Array, cavity: Cavity, working_bytes: int) -> ScaleMixturePrior:
    """``prior`` with the local model about z_k = ``center`` in its own coordinates (``_Anchor``), all of it formed when first used."""
    start = correction.start or functools.cache(lambda: _start_at(prior, center, cavity, working_bytes))
    return replace(prior, anchor=_Anchor(correction, center, start, prior.coefficient_map))


class _Loss(NamedTuple):
    """``_response``'s term and its slopes in ``_Moves``' fields; the share of C in its curvature and that share's slopes."""

    value: F64Array
    slopes: F64Array
    share: F64Array
    share_slopes: F64Array
    # The weights of J' diag(1 / v) J and J' diag(P) J in the curvature, and what the term could still be off by with another coupling.
    metrics: F64Array
    open: F64Array


def _loss(moves: _Moves, ratio: float, rounding: float) -> _Loss:
    """``_response``'s formula at one x, or at each step of a line."""
    c, first, against_start, against_own, along_first, alone = np.broadcast_arrays(*(np.asarray(value, dtype=np.float64) for value in moves))
    nothing = np.zeros_like(c)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # How much of D the first-order moves explain; where they are rounding, all of a D that is rounding too and nothing of any other.
        explained = np.where(first > rounding, np.maximum((2.0 * along_first - against_start) / first, 0.0), np.where(against_start > rounding, 0.0, 1.0))
        slope = np.where((first > rounding) & (explained > 0.0), 1.0 / first, 0.0)
        explained_slopes = np.stack([nothing, -explained * slope, -slope, nothing, 2.0 * slope, nothing])
        part = np.where(against_own > 0.0, against_start / against_own, 0.0)
        room = first - c > 0.0
        inverse = 1.0 / (np.maximum(first - c, 0.0) + c * part)
        cut = (c > 0.0) & (first > rounding) & (explained > 0.0) & np.isfinite(inverse)
        # A gain, and a loss without a bound of its own: C's response for as many moves as are made.
        share = np.where(cut, against_start * inverse, np.where(slope > 0.0, against_start * slope, 1.0))
        share_slopes = np.where(cut, np.stack([
            share * inverse * (room - part), -share * inverse * room, inverse * (1.0 - c * part * inverse), np.square(share) * c / np.square(against_own), nothing, nothing,
        ]), np.stack([nothing, -against_start * np.square(slope), slope, nothing, nothing, nothing]))
        # The moves' own coupling o, and what is lost to it where they give way.
        coupled = ratio * alone
        kept = np.where(coupled > 0.0, 1.0 / (1.0 + coupled / against_own), 1.0)
        lost = 0.5 * coupled * kept
        lost_slopes = np.stack([nothing, nothing, nothing, 0.5 * np.square(1.0 - kept), nothing, 0.5 * ratio * np.square(kept)])
    known, weight = 0.5 * c * share, np.square(explained)
    known_slopes = 0.5 * c * share_slopes
    known_slopes[0] += 0.5 * share
    return _Loss(
        value=weight * known + (1.0 - weight) * lost,
        slopes=weight * known_slopes + (1.0 - weight) * lost_slopes + 2.0 * explained * (known - lost) * explained_slopes,
        share=weight * share, share_slopes=weight * share_slopes + 2.0 * explained * share * explained_slopes,
        metrics=2.0 * (1.0 - weight) * lost_slopes[_OF_LOST], open=0.5 * (1.0 - weight) * against_own,
    )


class _Response(NamedTuple):
    """The local model's term at x with its gradient and curvature, the share of C in that with its own gradient, and what it is made of (``_response``)."""

    value: float
    gradient: F64Array
    curvature: F64Array | float
    share_gradient: F64Array
    moves: _Moves | None = None
    rounding: float = 0.0
    # The most another coupling could take away.
    open: float = 0.0

    def at_ratio(self, ratio: float) -> float:
        """The term at this x with another coupling of the moves."""
        assert self.moves is not None
        return float(_loss(self.moves, ratio, self.rounding).value)


def _response(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int) -> _Response:
    """What the cavities' response takes from the evidence at x: E(x) = F_k(x) - L(x), zero without an anchor.

    F_k holds the cavities of the fixed point x_k, whose stationarity makes E and F_k share their gradient there, with Hessians -B and -A.
    To second order L is 1/2 c with c = (x - x_k)'C(x - x_k), C = B - A: a quadratic form in the variants' first-order moves
    D_1 = J (x - x_k). But the means' moves D end where the density stops changing, and the quadratic does not; and where no effect moves
    to first order, C is 0 and F_k counts one signal once for every variant that carries it. Either made hills of hundreds of nats, or without end,
    where the fixed point solved again has none [sim-only].

    With a_1, a_k and a_1k the sums of D_1^2, D^2 and D D_1 over the tilted variances v_k at x_k, a_x that of D^2 over v_x, and o = D'OD, O the
    precision of q's data off its diagonal, L is w K + (1 - w) G:

        w = max(1 - |D - D_1|^2 / a_1, 0)^2 in the norm of 1 / v_k, how much of D the first-order moves explain: 1 to second order at x_k;
        K = 1/2 c a_k / a_1 where c <= 0, a gain, and 1/2 c a_k / (a_1 - c + c a_k / a_x) where it is a loss: C's coupling per move at the moves made. Where c
        is 0 both have one value, slope and share of C, so V has no jump there; w > 0 only where a_k < 4 a_1, so w a_k / a_1 is below 1.41;
        G = 1/2 o a_x / (a_x + o), or 1/2 o where o < 0: the ELBO at the moved means is F_k - 1/2 o, and where o > 0 the best share of the moves loses this. E
        is F_k - G at least.

    o is a number of the genotypes, not of the cavities: within one plan it is taken as ``CurvatureCorrection.ratio`` times sum_j P_j D_j^2, and
    ``hyper_step`` measures it where the plan ends. Away from x_k the curvature is C's share w K / (1/2 c) and G's at the moves held first order."""
    anchor = prior.anchor
    if anchor is None:
        return _Response(0.0, np.zeros_like(coefficients), 0.0, np.zeros_like(coefficients))
    mapping = prior.coefficient_map
    response, by_response, first, by_first, rounding = anchor.quadratics(coefficients)
    sums, gradients, metrics = _move_sums(prior, coefficients, mapping @ coefficients - anchor.center, cavity, working_bytes, anchor.start())
    moves, ratio = _Moves(response, first, *(float(value) for value in sums)), anchor.correction.ratio
    loss, slopes = _loss(moves, ratio, rounding), np.vstack([by_response, by_first, gradients @ mapping])
    return _Response(
        float(loss.value), loss.slopes @ slopes, float(loss.share) * anchor.matrix + mapping.T @ np.tensordot(loss.metrics, metrics, axes=1) @ mapping,
        loss.share_slopes @ slopes, moves, rounding, float(loss.open),
    )


@part("correction")
def curvature_correction(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, curvature: CavityCurvature, working_bytes: int, tolerance: float, coupling: CavityCoupling | None = None,
) -> CurvatureCorrection:
    """C = B - A at the fixed point whose cavities' response adds ``curvature``, solved lazily for the directions asked
    (``CurvatureCorrection``): one linear-response solve per outer step on the free coefficients, and one more where an
    edge is released.

    B is the evidence's negative curvature with the fixed point solved anew at every x, found without solving it. It is formed
    to the tolerance over the dimension (a relative error e in B moves log|B + S| by at most D e for well-scaled
    B + S), never past what double precision resolves."""
    relative_tolerance = max(tolerance / coefficients.shape[0], _EPSILON)
    fixed = -_data_objective(prior, coefficients, cavity, working_bytes).hessian

    def form(directions: F64Array, relative_tolerance: float) -> tuple[F64Array, float]:
        started = time.perf_counter()
        # Two numbers per variant and node, formed when the solve first asks and gone with it: they take a hundredth of its time, and kept
        # with every correction that a fit holds they were most of its memory.
        moves = _DensityMoves(lambda: _variant_derivatives(prior, coefficients, cavity, working_bytes), prior, directions)
        response, reached = curvature(moves, directions.shape[1], relative_tolerance)
        total = directions.T @ fixed @ directions + response
        log(
            f"eb curvature: {directions.shape[1]} directions over {prior.variant_count} variants, {prior.class_count} classes x "
            f"{prior.grid_size} nodes; {time.perf_counter() - started:.1f} s to {reached:.2g} of {relative_tolerance:.2g} asked"
        )
        return 0.5 * (total + total.T), reached

    return CurvatureCorrection(
        mapping=prior.coefficient_map, form=form, fixed_curvature=0.5 * (fixed + fixed.T), relative_tolerance=relative_tolerance,
        start=functools.cache(lambda: _start_at(prior, prior.coefficient_map @ coefficients, cavity, working_bytes)),
        coupling=coupling,
    )


@dataclass(frozen=True)
class _VariantDerivatives:
    """Per variant at its cavity: the tilted mean m, variance v and second moment s2, their derivatives in the
    cavity shift (v_h) and precision (m_P, v_P), and in z: per node of the class density (m_eta, s2_eta, p x K)
    and in log u (m_logu, s2_logu), which the scale-design row carries to the scale coefficients."""

    mean: F64Array
    variance: F64Array
    second: F64Array
    variance_by_shift: F64Array
    mean_by_precision: F64Array
    variance_by_precision: F64Array
    mean_by_density: F64Array
    second_by_density: F64Array
    mean_by_log_scale: F64Array
    second_by_log_scale: F64Array


class _DensityMoves:
    """``CavityMoves`` along the directions ``along`` (C K + L) x r in z. A variance changes by the second moment's change less 2 m times the mean's."""

    def __init__(self, derivatives: Callable[[], _VariantDerivatives], prior: ScaleMixturePrior, along: F64Array) -> None:
        self._derivatives, self._prior, self._along = functools.cache(derivatives), prior, along

    def _classes(self, directions: F64Array) -> Iterator[tuple[I64Array, F64Array, F64Array]]:
        """Each class's rows and the directions' part on its own nodes, and that on the scale coefficients."""
        prior = self._prior
        nodes = directions[: prior.density_size].reshape(prior.class_count, prior.grid_size, -1)
        for rows, density in zip(prior.class_rows, nodes):
            if rows.size:
                yield rows, np.ascontiguousarray(density), np.ascontiguousarray(directions[prior.density_size :])

    @part("moves")
    def sums(self, weight: F64Array, by_mean: F64Array, by_variance: F64Array) -> tuple[F64Array, F64Array]:
        held, count = self._derivatives(), self._along.shape[1]
        square, pull = np.zeros((count, count)), np.zeros(count)
        design, span = np.ascontiguousarray(self._prior.scale_design), _block_side()
        for rows, density, scale in self._classes(self._along):
            # Each task has a sum of its own: no more of them than are together as large as the derivatives.
            tasks = min(max(rows.size * density.shape[0] // max(count * count, 1), 1), -(-rows.size // span))
            squares, pulls = np.empty((tasks, count, count)), np.empty((tasks, count))
            with workers_for(rows.size * count * (density.shape[0] + count)):
                _launch_blas(
                    _moved_sums, rows, held.mean_by_density, held.second_by_density, held.mean_by_log_scale, held.second_by_log_scale, held.mean, design, density, scale,
                    weight, by_mean, by_variance, span, squares, pulls,
                )
            square += squares.sum(axis=0)
            pull += pulls.sum(axis=0)
        return square, pull

    @part("moves")
    def columns(self, combinations: F64Array, weight: F64Array, out: F64Array) -> None:
        if not combinations.shape[1]:  # BLAS takes no operand without columns
            return
        held, design, span = self._derivatives(), np.ascontiguousarray(self._prior.scale_design), _block_side()
        for rows, density, scale in self._classes(self._along @ combinations):
            with workers_for(rows.size * density.size):
                _launch_blas(_moved_columns, rows, held.mean_by_density, held.mean_by_log_scale, design, density, scale, weight, span, out)


@compiled(nogil=True)
def _moved(rows, by_density, by_log_scale, design, density, scale, nodes, records, along, out):
    """out = the change of a moment of the variants ``rows`` along each direction; ``nodes``, ``records`` and ``along`` are room for it."""
    for i in range(rows.shape[0]):
        for k in range(density.shape[0]):
            nodes[i, k] = by_density[rows[i], k]
    np.dot(nodes, density, out)
    if scale.shape[0]:
        for i in range(rows.shape[0]):
            for k in range(scale.shape[0]):
                records[i, k] = design[rows[i], k]
        np.dot(records, scale, along)
        for i in range(rows.shape[0]):
            for s in range(scale.shape[1]):
                out[i, s] += by_log_scale[rows[i]] * along[i, s]


@compiled(parallel=True, nogil=True)
def _moved_sums(
    rows, mean_by_density, second_by_density, mean_by_log_scale, second_by_log_scale, mean, design, density, scale, weight, by_mean, by_variance, span, squares, pulls,
):
    """For each task's variants Y' diag(weight) Y, and Y' by_mean + W' by_variance."""
    (nodes, count), width, tasks = density.shape, scale.shape[0], squares.shape[0]
    for task in numba.prange(tasks):
        squares[task] = 0.0
        pulls[task] = 0.0
        room, records, along = np.empty((span, nodes)), np.empty((span, width)), np.empty((span, count))
        means, seconds, square = np.empty((span, count)), np.empty((span, count)), np.empty((count, count))
        for start in range(rows.shape[0] * task // tasks, rows.shape[0] * (task + 1) // tasks, span):
            own = rows[start : min(start + span, rows.shape[0] * (task + 1) // tasks)]
            size = own.shape[0]
            _moved(own, mean_by_density, mean_by_log_scale, design, density, scale, room[:size], records[:size], along[:size], means[:size])
            _moved(own, second_by_density, second_by_log_scale, design, density, scale, room[:size], records[:size], along[:size], seconds[:size])
            for i in range(size):
                row = own[i]
                for s in range(count):
                    pulls[task, s] += by_mean[row] * means[i, s] + by_variance[row] * (seconds[i, s] - 2.0 * mean[row] * means[i, s])
                    seconds[i, s] = weight[row] * means[i, s]
            np.dot(means[:size].T, seconds[:size], square)
            squares[task] += square


@compiled(parallel=True, nogil=True)
def _moved_columns(rows, mean_by_density, mean_by_log_scale, design, density, scale, weight, span, out):
    """The leading columns of ``out`` = diag(weight) Y at the variants ``rows``."""
    (nodes, count), width = density.shape, scale.shape[0]
    for task in numba.prange(-(-rows.shape[0] // span)):
        own = rows[np.int64(task) * span : min((np.int64(task) + 1) * span, rows.shape[0])]
        size = own.shape[0]
        means = np.empty((size, count))
        _moved(own, mean_by_density, mean_by_log_scale, design, density, scale, np.empty((size, nodes)), np.empty((size, width)), np.empty((size, count)), means)
        for i in range(size):
            for s in range(count):
                out[own[i], s] = weight[own[i]] * means[i, s]


def _contiguous_rows(rows: I64Array) -> slice | I64Array:
    """A slice where the class's ordered rows are consecutive, their gather otherwise. Class rows are sorted by
    construction; slicing keeps a one-class p x K derivative as a view and lets a device download write straight
    into its host output. An interleaved class still gathers in its original row order."""
    if not rows.size:
        return slice(0, 0)
    if int(rows[-1]) - int(rows[0]) + 1 == rows.size:
        return slice(int(rows[0]), int(rows[-1]) + 1)
    return rows


@compiled(parallel=True, error_model="numpy")
def _derivative_rows(log_density, grid, log_scale_rows, precision, shift, with_scale, fields, by_mean, by_second):
    """The host twin of ``engine_kernels``' derivative_rows: per row, the node weights, then two passes over its nodes
    (the weighted means, the centred moments and the per-node outputs), no row's terms held past them. Returns whether
    some 1 + v P <= 0.

    The weights are ``_objective_rows``' linear terms, pi_k sqrt(r_k) exp(h^2 c_k / 2 - m) from one exponential per row
    for the node variances, held for the two passes, which then take each node's terms from its variance by arithmetic
    alone (``_variance_terms``): the log form recomputed exp and log1p in each of three passes. Where the row's scales
    leave the normal range or its sum falls below tiny / eps, the weights are the log form's (a running log-sum-exp)."""
    rows, nodes = log_scale_rows.shape[0], grid.shape[0]
    tiny = np.finfo(np.float64).tiny
    lost_below = tiny / np.finfo(np.float64).eps
    exp_grid = np.exp(grid)
    density = np.exp(log_density)
    bad = np.zeros(rows, dtype=np.bool_)
    for row in numba.prange(rows):
        scale_value, cavity_precision, h = log_scale_rows[row], precision[row], shift[row]
        shift_square = h * h
        weights = np.empty(nodes)
        base = np.exp(scale_value)
        low, top = base * exp_grid[0], base * exp_grid[nodes - 1]
        fast = base > 0.0 and low > 0.0 and np.isfinite(top) and np.isfinite(top * cavity_precision)
        fast = fast and 1.0 + low * cavity_precision > 0.0 and 1.0 + top * cavity_precision > 0.0
        if fast:
            m = 0.5 * shift_square * (top / (1.0 + top * cavity_precision))
            total = 0.0
            for node in range(nodes):
                retained, _qr, _c, signal = _variance_terms(base * exp_grid[node], cavity_precision, shift_square, tiny)
                weights[node] = density[node] * np.exp(0.5 * signal - m) * np.sqrt(retained)
                total += weights[node]
            fast = total >= lost_below and np.isfinite(total)
        if not fast:
            peak, total = -np.inf, 0.0
            for node in range(nodes):
                _r, _qr, _c, signal, log_root, improper = _node_terms(scale_value, grid[node], cavity_precision, shift_square, tiny)
                if improper:
                    bad[row] = True
                exponent = log_density[node] + 0.5 * signal + log_root
                weights[node] = exponent
                if np.isinf(exponent) or np.isnan(exponent):
                    continue
                if exponent > peak:
                    total = total * np.exp(peak - exponent) + 1.0
                    peak = exponent
                else:
                    total += np.exp(exponent - peak)
            for node in range(nodes):
                exponent = weights[node]
                weights[node] = 0.0 if (np.isinf(exponent) or np.isnan(exponent)) else np.exp(exponent - peak)
        inverse_total = 1.0 / total
        for node in range(nodes):
            weights[node] *= inverse_total
        m = s2 = mean_f = mu_c = c_terms = mu_r = raw_r = 0.0
        for node in range(nodes):
            w = weights[node]
            if w == 0.0:
                continue
            variance = base * exp_grid[node] if fast else np.exp(scale_value + grid[node])
            retained, ratio_retained, conditional, signal = _variance_terms(variance, cavity_precision, shift_square, tiny)
            mu = h * conditional
            raw = conditional + mu * mu
            m += w * mu
            s2 += w * raw
            mu_c += w * mu * conditional
            c_terms += w * (conditional * conditional + 2.0 * mu * mu * conditional)
            if with_scale:
                mean_f += w * 0.5 * (retained * signal - ratio_retained)
                mu_r += w * mu * retained
                raw_r += w * (conditional + 2.0 * mu * mu) * retained
        mean_ell = -0.5 * s2
        third = c_dev = ell_mu = ell_raw = f_mu = f_raw = 0.0
        for node in range(nodes):
            w = weights[node]
            variance = base * exp_grid[node] if fast else np.exp(scale_value + grid[node])
            retained, ratio_retained, conditional, signal = _variance_terms(variance, cavity_precision, shift_square, tiny)
            mu = h * conditional
            raw = conditional + mu * mu
            deviation = mu - m
            raw_deviation = raw - s2
            ell_deviation = -0.5 * raw - mean_ell
            by_mean[row, node] = w * deviation
            by_second[row, node] = w * raw_deviation
            if w == 0.0:
                continue
            third += w * deviation * deviation * deviation
            c_dev += w * conditional * deviation
            ell_mu += w * ell_deviation * deviation
            ell_raw += w * ell_deviation * raw_deviation
            if with_scale:
                f_deviation = 0.5 * (retained * signal - ratio_retained) - mean_f
                f_mu += w * f_deviation * deviation
                f_raw += w * f_deviation * raw_deviation
        mean_by_precision = ell_mu - mu_c
        fields[row, 0] = m
        fields[row, 1] = s2
        fields[row, 2] = s2 - m * m
        fields[row, 3] = third + 3.0 * c_dev
        fields[row, 4] = mean_by_precision
        fields[row, 5] = ell_raw - c_terms - 2.0 * m * mean_by_precision
        fields[row, 6] = f_mu + mu_r if with_scale else 0.0
        fields[row, 7] = f_raw + raw_r if with_scale else 0.0
    improper = False
    for row in range(rows):
        if bad[row]:
            improper = True
    return improper


_DERIVATIVE_FIELDS = ("mean", "second", "variance", "variance_by_shift", "mean_by_precision", "variance_by_precision", "mean_by_log_scale", "second_by_log_scale")


_KEPT_FIELDS = [_DERIVATIVE_FIELDS.index(name) for name in ("mean", "variance", "mean_by_log_scale")]


def _derivative_chunk(working_bytes: int, grid_size: int, largest_class: int) -> tuple[int, int]:
    """(rows, device bytes sized from) for a derivative pass. One device-wide wave of threads is the minimum
    useful chunk, bounded by the largest class and the caller's working budget. Beside the row bytes, allow one
    allocation quantum for each of the three outputs, the three gathered inputs and the improper flag (the flag
    fits in one quantum; each other allocation rounds up by less than one). The mandatory request evicts idle
    caches before admitting that floor, or refuses with the ledger's live holdings instead of running one kernel
    per variant. A truly full device cannot promise throughput by silently shrinking the computation.

    The row cache is only saved recomputation, but is not a broker cache lease: the caller drops it before sizing.
    Inputs shared with the objective have already been uploaded, so their live bytes are counted here too."""
    xp = _DEVICE.get()
    row_bytes = engine_kernels.derivative_row_bytes(grid_size)
    attributes = xp.cuda.Device().attributes
    wave = int(attributes["MultiProcessorCount"]) * int(attributes["MaxThreadsPerMultiProcessor"])
    overhead = 7 * _CUPY_ALLOCATION_ALIGNMENT
    floor = max(1, min(largest_class, wave, (int(working_bytes) - overhead) // row_bytes))
    broker = current_broker()
    pool = device_pool(int(xp.cuda.Device().id))
    budget = max(overhead + floor * row_bytes, grantable(xp, working_bytes))
    chunk = max(floor, min(largest_class, (budget - overhead) // row_bytes))
    if broker is not None and pool in broker.capacities:
        broker.make_room(pool, overhead + chunk * row_bytes, "EB derivative chunk")
    return chunk, budget


def _derivative_pieces(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int
) -> Iterator[tuple[int, I64Array, F64Array, F64Array, F64Array]]:
    """(class, rows, ``_DERIVATIVE_FIELDS``, m_eta, s2_eta) of ``_variant_derivatives`` for one piece of the records after the other, on the fit's device.

    Device chunks are sized from the ledger's reclaimable bytes with a mandatory device-wide floor (``_derivative_chunk``); a piece must be
    let go before the next is asked for. Shared inputs are uploaded once for the pass."""
    scales, log_density, with_scale = log_scale(prior, coefficients), class_log_density(prior, coefficients), bool(prior.scale_size)
    xp = _DEVICE.get()
    if xp is np:
        for class_position, class_rows in enumerate(prior.class_rows):
            for rows in _row_chunks(class_rows, prior.grid_size, working_bytes):
                fields, (by_mean, by_second) = np.empty((rows.shape[0], len(_DERIVATIVE_FIELDS))), np.empty((2, rows.shape[0], prior.grid_size))
                if row_kernel(_derivative_rows, rows.shape[0] * prior.grid_size, log_density[class_position], prior.log_variance_grid, scales[rows],
                              cavity.precision[rows], cavity.shift[rows], with_scale, fields, by_mean, by_second):
                    raise FloatingPointError("a cavity is improper on the lattice: 1 + v P <= 0")
                yield class_position, rows, fields, by_mean, by_second
        return
    # Kernel rows are an optional objective cache, not part of the derivative pass. Unlike leased caches they
    # cannot be evicted by the allocator, so release them before the mandatory chunk asks for its workspace.
    cache = _STEP_CACHE.get()
    if cache is not None:
        cache.pop("rows", None)
    device_rows, device_scales, precision, shift, _design = _device_inputs(prior, scales, cavity)
    density, grid = xp.asarray(log_density), xp.asarray(prior.log_variance_grid)
    node_variance = xp.exp(grid)
    chunk, budget = _derivative_chunk(working_bytes, prior.grid_size, max(rows.size for rows in prior.class_rows))
    chunks = sum((rows.size + chunk - 1) // chunk for rows in prior.class_rows)
    log(f"eb curvature chunks: {chunks} chunks, {chunk} rows per chunk, sized from {budget} device bytes")
    for class_position, class_rows in enumerate(prior.class_rows):
        for first in range(0, class_rows.shape[0], chunk):
            rows = class_rows[first : first + chunk]
            place = _contiguous_rows(rows)
            source = place if isinstance(place, slice) else device_rows[class_position][first : first + chunk]
            fields, by_mean, by_second, improper = engine_kernels.variant_derivatives(
                xp, density[class_position], device_scales[source], grid, precision[source], shift[source], with_scale, node_variance=node_variance,
            )
            yield class_position, rows, fields, by_mean, by_second
            engine_kernels._raise_if_improper(to_host(improper))
            del fields, by_mean, by_second, improper


def _variant_derivatives(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int) -> _VariantDerivatives:
    """Given node k the tilted law is N(mu_k, c_k) with mu_k = h c_k; with weights w and ell_k = -(c_k + mu_k^2)/2
    (d log Z_k / dP), f_k = d log Z_k / d eta and dc_k / d eta = c_k r_k (r_k = 1/(1 + v_k P)):
        v_h = E[(mu - m)^3] + 3 E[c (mu - m)],   m_P = Cov(ell, mu) - E[mu c],   s2_P = Cov(ell, c + mu^2) - E[c^2 + 2 mu^2 c],
        m_eta = w (mu - m),   s2_eta = w (c + mu^2 - s2),
        m_logu = Cov(f, mu) + E[mu r],   s2_logu = Cov(f, c + mu^2) + E[(c + 2 mu^2) r]
    (the eta derivatives are the same in normalized and unnormalized coordinates, since sum_k w_k (mu_k - m) = 0).

    One fused pass per row (``_derivative_rows`` on the host, ``engine_kernels.derivative_rows`` on the device):
    three passes over its nodes, the covariances centred, and no rows x K temporaries but the two outputs
    (``_derivative_pieces``)."""
    fields = np.empty((prior.variant_count, len(_DERIVATIVE_FIELDS)))
    mean_by_density, second_by_density = np.empty((prior.variant_count, prior.grid_size)), np.empty((prior.variant_count, prior.grid_size))
    for _class, rows, *piece in _derivative_pieces(prior, coefficients, cavity, working_bytes):
        place = _contiguous_rows(rows)
        for output, values in zip((fields, mean_by_density, second_by_density), piece, strict=True):
            if isinstance(place, slice) and not isinstance(values, np.ndarray):
                # These slices are C-contiguous, so the copies are queued on the kernel's stream; the improper flag's blocking read
                # completes them before the buffers die.
                values.get(out=output[place], blocking=False)
            else:
                output[place] = to_host(values)
        del piece, values
    return _VariantDerivatives(
        mean_by_density=mean_by_density, second_by_density=second_by_density,
        **{name: np.ascontiguousarray(fields[:, position]) for position, name in enumerate(_DERIVATIVE_FIELDS)},
    )


def _trace_gradient(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, weight: F64Array, response: _Response, working_bytes: int
) -> F64Array:
    """d tr(W (-H)) / dx of the penalized objective: the data's (``_curvature_trace_gradient``), and the response's through its share."""
    by_data = _curvature_trace_gradient(prior, coefficients, cavity, weight, working_bytes)
    return by_data if prior.anchor is None else by_data + float(np.sum(weight * prior.anchor.matrix)) * response.share_gradient


# ------------------------------------------------------- the Laplace evidence for the weights


@compiled(error_model="numpy", fastmath={"reassoc", "contract"})
def _apply_to_rows(matrix, weights, out):
    """out[k, i] = matrix[k] . weights[i] over ``_ROWS_TOGETHER`` rows."""
    a, b, c, d, e, f, g, h = weights
    for k in range(matrix.shape[0]):
        row = matrix[k]
        q = r = s = t = u = v = w = x = 0.0
        for j in range(row.shape[0]):
            q += row[j] * a[j]
            r += row[j] * b[j]
            s += row[j] * c[j]
            t += row[j] * d[j]
            u += row[j] * e[j]
            v += row[j] * f[j]
            w += row[j] * g[j]
            x += row[j] * h[j]
        out[k] = q, r, s, t, u, v, w, x


@compiled(parallel=True, error_model="numpy")
def _trace_sums(position, log_density, density, grid, rows, log_scales, precision, shift, design, density_density, density_scale, scale_scale):
    """The sums over class ``position``'s records in ``_curvature_trace_gradient``, for the density and for the scales, from Sigma_z's blocks."""
    count, nodes, columns = rows.shape[0], grid.shape[0], design.shape[1]
    parts = min(_RECORD_PARTS, count // _ROWS_TOGETHER + 1)
    exp_grid, diagonal = np.exp(grid), np.diag(density_density).copy()
    by_density, by_scale = np.zeros((parts, nodes)), np.zeros((parts, columns))
    for part in numba.prange(parts):
        powers, along, inner = np.empty(nodes), np.empty(nodes), np.empty(nodes)
        weights, applied = np.zeros((_ROWS_TOGETHER, nodes)), np.empty((nodes, _ROWS_TOGETHER))
        firsts, seconds, thirds = np.empty((_ROWS_TOGETHER, nodes)), np.empty((_ROWS_TOGETHER, nodes)), np.empty((_ROWS_TOGETHER, nodes))
        start, stop = count * part // parts, count * (part + 1) // parts
        for first in range(start, stop, _ROWS_TOGETHER):
            here = min(_ROWS_TOGETHER, stop - first)
            for i in range(here):
                row = rows[first + i]
                _responses(position, log_density, density, grid, exp_grid, log_scales[row], precision[row], shift[row] * shift[row], weights[i], powers, firsts[i], seconds[i], thirds[i])
            _apply_to_rows(density_density, weights, applied)
            for i in range(here):
                own, weight, one, two = design[rows[first + i]], weights[i], firsts[i], seconds[i]
                size = 0.0
                for column in range(columns):
                    size += own[column] * _dot(scale_scale[column], own)
                for k in range(nodes):
                    along[k] = _dot(density_scale[k], own)
                mean_one, mean_two, mean_along = _dot(weight, one), _dot(weight, two), _dot(weight, along)
                for k in range(nodes):
                    inner[k] = (
                        diagonal[k] + 2.0 * along[k] * one[k] + size * one[k] * one[k] + size * two[k]
                        - 2.0 * (applied[k, i] + along[k] * mean_one + one[k] * mean_along + size * one[k] * mean_one)
                    )
                mean_inner = _dot(weight, inner)
                scale = size * _dot(weight, thirds[i])
                for k in range(nodes):
                    moved = weight[k] * (inner[k] - mean_inner)
                    by_density[part, k] -= moved
                    scale += one[k] * moved + 2.0 * (along[k] + one[k] * size) * weight[k] * (two[k] - mean_two)
                for column in range(columns):
                    by_scale[part, column] -= scale * own[column]
    for part in range(1, parts):
        by_density[0] += by_density[part]
        by_scale[0] += by_scale[part]
    return by_density[0], by_scale[0]


def _curvature_trace_gradient(
    prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, weight: F64Array, working_bytes: int
) -> F64Array:
    """d tr(W (-H(x))) / dx for a fixed symmetric W: the third derivatives of sum_j log Z_j contracted with W.

    With W = (-H)^-1 it is d log|-H| / dx. Computed in z with Sigma_z = M W M' and carried back by M'. Variant j
    depends on z through a = (eta_c, e_j), e_j = log u_j, with
    log Z_j = LSE(eta_c + L_j(e)) - LSE(eta_c). With w = softmax(eta_c + L),
    Q = diag(w) - w w', M_j = J_j Sigma_z J_j' and N = [I, L'] M_j [I, L']', the
    gradient of tr(M_j Hess) is
        in eta:  Q [diag N - 2 N w + M_ee L'']
        in e:    L'.Q[...] + 2 (M_pe + L' M_ee).Q L'' + M_ee w.L'''.
    The -LSE(eta_c) term adds p_c Q_pi (diag M_pp - 2 M_pp pi) in eta (its Hessian enters -H with a plus sign).
    """
    mapping = prior.coefficient_map
    covariance_z = mapping @ weight @ mapping.T
    grid_size = prior.grid_size
    scale_span = slice(prior.density_size, prior.density_size + prior.scale_size)
    scale_covariance = covariance_z[scale_span, scale_span]
    gradient_z = np.zeros(covariance_z.shape[0])
    density_gradient = np.zeros((prior.class_count, grid_size))
    xp = _DEVICE.get()
    log_density = class_log_density(prior, coefficients)
    table = _looked_up(prior, coefficients, cavity)
    if table is not None:
        return -mapping.T @ table.trace_gradient(log_density, _density_and_scale(prior, coefficients)[1], covariance_z)
    density = np.exp(log_density)
    if prior.scale_size and xp is np:
        scales = log_scale(prior, coefficients)
        for class_position, rows in enumerate(prior.class_rows):
            span = slice(class_position * grid_size, (class_position + 1) * grid_size)
            blocks = (np.ascontiguousarray(block) for block in (covariance_z[span, span], covariance_z[span, scale_span], scale_covariance))
            density_gradient[class_position], by_scale = row_kernel(
                _trace_sums, rows.shape[0] * grid_size, class_position, log_density, density, prior.log_variance_grid, rows, scales,
                cavity.precision, cavity.shift, prior.scale_design, *blocks,
            )
            gradient_z[scale_span] += by_scale
    elif not prior.scale_size:
        # Without a scale design every scale term is zero: the eta gradient is Q [diag N - 2 N w] alone, with N = Sigma_eta.
        records, few_cavity, record_weights = _condensed(prior, coefficients, cavity)
        for class_position, rows, terms in _class_terms(records, coefficients, few_cavity, working_bytes):
            span = slice(class_position * grid_size, (class_position + 1) * grid_size)
            weights = terms.responsibility
            inner = np.diag(covariance_z[span, span])[None, :] - 2.0 * (weights @ covariance_z[span, span])
            inner -= np.sum(weights * inner, axis=1)[:, None]
            density_gradient[class_position] -= record_weights[rows] @ (weights * inner)
    else:
        for class_position, rows, terms in _class_terms(prior, coefficients, cavity, working_bytes):
            span = slice(class_position * grid_size, (class_position + 1) * grid_size)
            density_density = xp.asarray(covariance_z[span, span])
            weights = terms.responsibility
            density_scale = xp.asarray(covariance_z[span, scale_span])
            first, second, third = terms.first, terms.second, terms.third
            design = xp.asarray(prior.scale_design[rows])
            scale_scale = np.sum((design @ xp.asarray(scale_covariance)) * design, axis=1)
            density_row = design @ density_scale.T
            first_dot_weights = np.sum(first * weights, axis=1)
            density_row_dot_weights = np.sum(density_row * weights, axis=1)
            diagonal = np.diag(density_density)[None, :] + 2.0 * density_row * first + scale_scale[:, None] * np.square(first)
            applied = (
                weights @ density_density
                + density_row * first_dot_weights[:, None]
                + first * density_row_dot_weights[:, None]
                + scale_scale[:, None] * first * first_dot_weights[:, None]
            )
            inner = diagonal - 2.0 * applied + scale_scale[:, None] * second
            weighted_inner = weights * (inner - np.sum(weights * inner, axis=1)[:, None])
            weighted_second = weights * (second - np.sum(weights * second, axis=1)[:, None])
            scale_gradient = (
                np.sum(first * weighted_inner, axis=1)
                + 2.0 * np.sum((density_row + first * scale_scale[:, None]) * weighted_second, axis=1)
                + scale_scale * np.sum(weights * third, axis=1)
            )
            density_gradient[class_position] -= to_host(weighted_inner.sum(axis=0))
            gradient_z[scale_span] -= to_host(design.T @ scale_gradient)
    for class_position, class_rows in enumerate(prior.class_rows):
        span = slice(class_position * grid_size, (class_position + 1) * grid_size)
        density_density = covariance_z[span, span]
        class_density = density[class_position]
        prior_inner = np.diag(density_density) - 2.0 * density_density @ class_density
        gradient_z[span] = density_gradient[class_position] + class_rows.shape[0] * class_density * (prior_inner - float(class_density @ prior_inner))
    return mapping.T @ gradient_z


@dataclass(frozen=True)
class _Evidence:
    """V and dV/drho at x_rho; ``responses`` is dx_rho/drho (coefficients x weights), the first-order predictor of x.

    ``laplace_value`` is the Laplace form, whose exact rho-gradient ``gradient`` is; ``value`` is what every
    comparison uses: the Laplace form from ``_evidence``, and after ``_corrected`` V with its line integrals. ``error``
    sums its sources' numerical bounds: the inner maximizer, the determinant's rounding and B's linear response
    (``_evidence``), and after ``_corrected`` the line quadratures' errors. The mixed cumulants between directions are
    left out (``_line_corrections``), so ``error`` does not bound |value - log Z|.
    """

    value: float
    laplace_value: float
    error: float
    gradient: F64Array
    coefficients: F64Array
    responses: F64Array
    penalized_value: float
    newton_decrement: float
    magnitude: float
    # -H at x_rho and the inner maximizer's own decrement 1/2 g'(-H)^-1 g there: x_rho lies within sqrt(2 d) of the
    # maximum it approximates in that metric, which is how two starts are recognized as one basin.
    precision: F64Array
    inner_decrement: float
    # Per weight, the two rho-dependent parts of dV/drho_i: the effective degrees of freedom
    # lambda_i tr((B + S)^-1 S_i) and the penalty's size lambda_i ||R_i x||^2.
    effective_degrees: F64Array
    penalty_sizes: F64Array
    # newton_decrement is 1/2 g'(B + S)^-1 g: what the fit's certificate records (math-epeb: the fixed-cavity form
    # understates the remaining gain by up to 100x).


@compiled(error_model="numpy", inline="always")
def _moving_exact(log_density, step, eta, grid, P, h2, terms):
    """log Z at one (row, step) with each node term exactly ``_kernel_terms``'s (its overflow limit included); the nodes' mean
    conditional variance and mean squared one; and whether some 1 + v P <= 0."""
    nodes = grid.shape[0]
    bad = False
    peak = -np.inf
    for k in range(nodes):
        log_variance = eta + grid[k]
        variance = np.exp(log_variance)
        ratio = variance * P
        if ratio <= -1.0:
            bad = True
        conditional = 1.0 / (1.0 / variance + P)
        if not np.isfinite(variance) and P > 0.0:
            log_one_plus = log_variance + np.log(P)
        else:
            log_one_plus = np.log1p(ratio)
        terms[k] = log_density[step, k] - 0.5 * log_one_plus + 0.5 * (h2 * conditional)
        if terms[k] > peak:
            peak = terms[k]
    shift_peak = peak if np.isfinite(peak) else 0.0
    total, first, second = 0.0, 0.0, 0.0
    for k in range(nodes):
        term = np.exp(terms[k] - shift_peak)
        conditional = 1.0 / (1.0 / np.exp(eta + grid[k]) + P)
        total += term
        first += term * conditional
        second += term * conditional * conditional
    return np.log(total) + shift_peak, first / total, second / total, bad


# exp(x) = 2^n exp(r) with n the whole number nearest to x / log 2, so |r| <= log(2) / 2, where the Taylor terms past r^13 / 13! are below
# 1e-17. The high part of log 2 has 24 bits, so n times it is exact.
_LOG_2_HIGH = float(np.float32(math.log(2.0)))
_LOG_2_LOW = float(Decimal(2).ln() - Decimal(_LOG_2_HIGH))
_PER_LOG_2 = 1.0 / math.log(2.0)
_EXP_TAYLOR = np.array([1.0 / math.factorial(order) for order in range(14)])
# fp64 holds 52 bits below its leading one and, above them, the exponent plus 1023: n plus this has n + 1023 in its lowest bits.
_FRACTION_BITS = 52
_EXPONENT_BIAS = 1023.0
_TO_LOWEST_BITS = 2.0**_FRACTION_BITS + _EXPONENT_BIAS


@compiled(error_model="numpy", fastmath={"contract"})
def _moving_node_terms(weights, exp_grid, base, P, h2, m, terms, powers):
    """Each node's pi_k (1 + v_k P)^-1/2 exp(h^2 c_k / 2 - m) (``_moving_line_rows``) as terms[k] 2^n, with n added to
    ``_TO_LOWEST_BITS`` in powers[k]. n stops at -1023, which stands for 2^n = 0; r is larger there, and where its polynomial
    overflows the node is not finite and ``_moving_exact`` takes the row. No calls, no branches and no sum: it runs in vector
    instructions."""
    for k in range(exp_grid.shape[0]):
        variance = base * exp_grid[k]
        one_plus = 1.0 + variance * P
        x = 0.5 * h2 * (variance / one_plus) - m
        n = np.floor(x * _PER_LOG_2 + 0.5)
        n = n if n > -_EXPONENT_BIAS else -_EXPONENT_BIAS
        r = (x - n * _LOG_2_HIGH) - n * _LOG_2_LOW
        exp_r = _EXP_TAYLOR[-1]
        for order in range(_EXP_TAYLOR.shape[0] - 2, -1, -1):
            exp_r = exp_r * r + _EXP_TAYLOR[order]
        terms[k] = weights[k] * exp_r / np.sqrt(one_plus)
        powers[k] = n + _TO_LOWEST_BITS


@compiled(error_model="numpy", fastmath={"reassoc", "contract"})
def _moving_node_sum(terms, powers, power_bits):
    """sum_k terms[k] 2^n of ``_moving_node_terms``; ``power_bits`` is ``powers``' memory as integers, where the shift leaves 2^n."""
    for k in range(power_bits.shape[0]):
        power_bits[k] <<= _FRACTION_BITS
    total = 0.0
    for k in range(terms.shape[0]):
        total += terms[k] * powers[k]
    return total


@compiled(parallel=True, error_model="numpy")
def _moving_line_rows(log_density, log_scale_rows, slopes, steps, grid, precision, shift, lost_below, out, means, variances):
    """log Z_j at every step for rows whose log scale moves along the line: out[j, s] = LSE_k(log_density[s, k] +
    L(log u_j + slope_j t_s, k)), fused over (row, step, node) so no rows x steps x K array is formed; and in means[j, s] and
    variances[j, s] the tilted ones there, unless ``means`` is empty. Returns whether some 1 + v P <= 0.

    Each (row, step) is summed in linear terms, pi_k (1 + v_k P)^-1/2 exp(h^2 c_k / 2 - m) with pi_k the step's
    density over its largest node (shared by every row), v_k = u e^(g_k) from one exponential per (row, step), and m
    the largest h^2 c_k / 2 (c = v / (1 + v P) grows with v, so it is the top node's): one exponential and one square
    root a node in place of two exponentials and a log (``_moving_exact``'s), each term to a few roundings as before
    (``_moving_node_terms``). A term below the normal range counts as 0.
    Where a scale leaves the normal range, or the sum falls below ``lost_below`` (where such terms could matter),
    the (row, step) is taken by ``_moving_exact``."""
    rows, count, nodes = log_scale_rows.shape[0], steps.shape[0], grid.shape[0]
    density_peak = np.empty(count)
    weights = np.empty((count, nodes))
    for step in range(count):
        peak = -np.inf
        for k in range(nodes):
            if log_density[step, k] > peak:
                peak = log_density[step, k]
        density_peak[step] = peak if np.isfinite(peak) else 0.0
        for k in range(nodes):
            weights[step, k] = np.exp(log_density[step, k] - density_peak[step])
    exp_grid = np.exp(grid)
    bad, with_moments = np.zeros(rows, dtype=np.bool_), means.size > 0
    for row in numba.prange(rows):
        terms, powers = np.empty(nodes), np.empty(nodes)
        power_bits = powers.view(np.int64)
        P, h2 = precision[row], shift[row] * shift[row]
        for step in range(count):
            eta = log_scale_rows[row] + slopes[row] * steps[step]
            base = np.exp(eta)
            top = base * exp_grid[nodes - 1]
            fast = base > 0.0 and np.isfinite(top) and np.isfinite(top * P) and base * exp_grid[0] > 0.0 and 1.0 + top * P > 0.0 and 1.0 + base * exp_grid[0] * P > 0.0
            total, first, second = 0.0, 0.0, 0.0
            if fast:
                m = 0.5 * h2 * (top / (1.0 + top * P))
                _moving_node_terms(weights[step], exp_grid, base, P, h2, m, terms, powers)
                total = _moving_node_sum(terms, powers, power_bits)
                fast = total >= lost_below and np.isfinite(total)
            if fast:
                out[row, step] = np.log(total) + m + density_peak[step]
                if with_moments:
                    for k in range(nodes):
                        variance = base * exp_grid[k]
                        conditional = variance / (1.0 + variance * P)
                        first += terms[k] * powers[k] * conditional
                        second += terms[k] * powers[k] * conditional * conditional
                    first, second = first / total, second / total
            else:
                out[row, step], first, second, improper = _moving_exact(log_density, step, eta, grid, P, h2, terms)
                if improper:
                    bad[row] = True
            if with_moments:
                means[row, step] = shift[row] * first
                variances[row, step] = first + h2 * max(second - first * first, 0.0)
    improper = False
    for row in range(rows):
        if bad[row]:
            improper = True
    return improper


def _moving_line_sum(
    class_density: F64Array, log_scale_rows: F64Array, slopes: F64Array, steps: F64Array, grid: F64Array, precision: F64Array, shift: F64Array,
    working_bytes: int, start: F64Array | None = None, array_module: ModuleType | None = None,
) -> F64Array:
    """``_DataLines``' rows over records whose log scale moves along the line, per step (``_lines``): on the fit's device
    the fused tilted kernel (``engine_kernels.tilted_moments``) over (row, step) pairs, each step its own class
    density row; on the host ``_moving_line_rows``. ``start`` has their m_k, v_k and first-order moves to x and along the line. Records go
    in chunks whose rows x steps outputs are one piece (``memory_broker.piece_rows``)."""
    count = steps.shape[0]
    rows = log_scale_rows.shape[0]
    xp = _DEVICE.get() if array_module is None else array_module
    budget = grantable(xp, working_bytes)
    # Per row and step: the device's inputs, its copies of them (``engine_kernels.tilted_moments``) and three outputs.
    chunk = piece_rows(xp, max(count, 1) * (2 * engine_kernels._tilted_row_bytes() + 3 * np.dtype(np.float64).itemsize), rows, budget)
    total = np.zeros((_LINE_ROWS, count))
    for first in range(0, rows, chunk):
        piece = slice(first, min(first + chunk, rows))
        size = piece.stop - piece.start
        if xp is not np:
            device_steps = xp.asarray(steps)
            scales = (xp.asarray(log_scale_rows[piece])[:, None] + xp.asarray(slopes[piece])[:, None] * device_steps[None, :]).ravel()
            out, means, variances, _improper = engine_kernels.tilted_moments(
                xp, xp.tile(xp.arange(count, dtype=xp.int64), size), class_density, scales, grid,
                xp.repeat(xp.asarray(precision[piece]), count), xp.repeat(xp.asarray(shift[piece]), count), budget,
            )
            out, means, variances = (values.reshape(size, count) for values in (out, means, variances))
        else:
            out, (means, variances) = np.empty((size, count)), np.empty((2, 0 if start is None else size, count))
            if row_kernel(_moving_line_rows, size * count * grid.size, np.ascontiguousarray(class_density), log_scale_rows[piece], slopes[piece], steps, grid,
                          precision[piece], shift[piece], _LOST_BELOW, out, means, variances):
                raise FloatingPointError("a cavity is improper on the lattice: 1 + v P <= 0")
        total[0] += to_host(out.sum(axis=0))
        if start is not None:
            means_k, variances_k, to_x, along = (xp.asarray(values[piece])[:, None] for values in start)
            moves = means - means_k
            pulls = moves / variances_k
            for row, terms in enumerate((pulls * moves, xp.square(moves) / xp.maximum(variances, _TINY), pulls * to_x, pulls * along, xp.asarray(precision[piece])[:, None] * xp.square(moves)), start=1):
                total[row] += to_host(terms.sum(axis=0))
    return total


# A kernel product below tiny / eps is where its subnormal terms could matter at double precision (``_lines``).
_TINY = float(np.finfo(np.float64).tiny)
_LOST_BELOW = _TINY / _EPSILON


# log(x) = n log 2 + log(m) with m in [sqrt(1/2), sqrt(2)), and log(m) = 2 artanh(f), f = (m - 1) / (m + 1): |f| <= 0.172, where the series'
# terms past f^21 / 21 are below 1e-17. Taking n + 1023 out of the lowest bits of a float64 is ``_moving_node_terms``' way back.
_ROOT_HALF_BITS = int(np.array(math.sqrt(0.5)).view(np.int64)[()])
_ONE_BITS = int(np.array(1.0).view(np.int64)[()])
_LOWEST_BITS = int(np.array(2.0**_FRACTION_BITS).view(np.int64)[()])
_ARTANH_SERIES = np.array([2.0 / (2 * order + 1) for order in range(1, 11)])


@compiled(error_model="numpy", fastmath={"contract"})
def _add_logs(values, value_bits, weight, fractions, fraction_bits, exponents, exponent_bits, out):
    """out += weight log(values), for normal positive values; the ``_bits`` are the arrays' memory as integers."""
    for s in range(values.shape[0]):
        power = (value_bits[s] - _ROOT_HALF_BITS + _ONE_BITS) >> _FRACTION_BITS
        exponent_bits[s] = power + _LOWEST_BITS
        fraction_bits[s] = value_bits[s] - (power << _FRACTION_BITS) + _ONE_BITS
    for s in range(values.shape[0]):
        n = exponents[s] - _TO_LOWEST_BITS
        f = (fractions[s] - 1.0) / (fractions[s] + 1.0)
        square = f * f
        series = _ARTANH_SERIES[-1]
        for order in range(_ARTANH_SERIES.shape[0] - 2, -1, -1):
            series = series * square + _ARTANH_SERIES[order]
        out[s] += weight * (n * _LOG_2_HIGH + (n * _LOG_2_LOW + (2.0 * f + f * square * series)))


_LINE_FIELDS = ("log_normalizer", "against_start", "against_own", "to_x", "along", "alone")
_LINE_ROWS = len(_LINE_FIELDS)
_DataLines = Callable[[dict[int, F64Array]], dict[int, F64Array]]
"""Each line's steps t -> ``_LINE_FIELDS`` over them, a row each: the data's part sum_j log Z_j; and of the tilted means' moves D from the anchor's fixed
point (``_Moves``) D^2 over v_k and over v_x, D's products with the first-order moves to x and with those along the line, whose sum
with the second times t is a_1k, and D^2 times P. All but the first are 0 without an anchor."""


@compiled(parallel=True, error_model="numpy")
def _fixed_line_sums(kernel, peak, exponentials, conditional, precision, shift, weight, start, log_weights, directions, column, steps, lost_below, side, out):
    """``_DataLines``' rows in out[:, s], where the class's log weights are eta = log_weights + steps[s] directions[column[s]]:
    out[0, s] = sum_g weight_g log Z_g with log Z_g = log sum_k exp(kernel_gk + eta_k) - log sum_k exp(eta_k) and
    exponentials = exp(kernel - peak); the others, unless ``start`` is empty, from the nodes' mean ``conditional`` variance
    and mean squared one. ``start`` has a record's m_k, v_k and its first-order moves to x and along each direction. A sum below
    ``lost_below`` is taken again from its logarithms. ``side`` steps and rows go at a time, whatever the number of threads."""
    rows, nodes = kernel.shape
    with_moments = start.size > 0
    peaks = 0.0
    counts = 0.0
    for g in range(rows):
        peaks += weight[g] * peak[g]
        counts += weight[g]
    for task in numba.prange(-(-steps.shape[0] // side)):
        first_step = np.int64(task) * side
        width = min(side, steps.shape[0] - first_step)
        eta, scaled = np.empty((nodes, width)), np.empty((nodes, width))
        top, mass = np.full(width, -np.inf), np.zeros(width)
        for k in range(nodes):
            for s in range(width):
                eta[k, s] = log_weights[k] + steps[first_step + s] * directions[column[first_step + s], k]
                top[s] = max(top[s], eta[k, s])
        for k in range(nodes):
            for s in range(width):
                scaled[k, s] = np.exp(eta[k, s] - top[s])
                mass[s] += scaled[k, s]
        totals, fractions, exponents = np.zeros((_LINE_ROWS, width)), np.empty(width), np.empty(width)
        products, firsts, seconds, weighted = np.empty((side, width)), np.empty((side, width)), np.empty((side, width)), np.empty((side, nodes))
        for low in range(0, rows, side):
            size = min(side, rows - low)
            part, first, second = products[:size], firsts[:size], seconds[:size]
            np.dot(exponentials[low : low + size], scaled, part)
            if with_moments:
                for g in range(size):
                    for k in range(nodes):
                        weighted[g, k] = exponentials[low + g, k] * conditional[low + g, k]
                np.dot(weighted[:size], scaled, first)
                for g in range(size):
                    for k in range(nodes):
                        weighted[g, k] *= conditional[low + g, k]
                np.dot(weighted[:size], scaled, second)
            for g in range(size):
                row = low + g
                for s in range(width):
                    if not part[g, s] >= lost_below:
                        largest = -np.inf
                        for k in range(nodes):
                            largest = max(largest, kernel[row, k] + eta[k, s])
                        again, once, twice = 0.0, 0.0, 0.0
                        for k in range(nodes):
                            term = np.exp(kernel[row, k] + eta[k, s] - largest)
                            again += term
                            once += term * conditional[row, k]
                            twice += term * conditional[row, k] * conditional[row, k]
                        totals[0, s] += weight[row] * (np.log(again) + largest - peak[row] - top[s])
                        part[g, s], first[g, s], second[g, s] = 1.0, once / again, twice / again
                    if with_moments:
                        mean = first[g, s] / part[g, s]
                        variance = mean + shift[row] * shift[row] * max(second[g, s] / part[g, s] - mean * mean, 0.0)
                        move = shift[row] * mean - start[row, 0]
                        pull = weight[row] * move / start[row, 1]
                        totals[1, s] += pull * move
                        totals[2, s] += weight[row] * move * move / max(variance, _TINY)
                        totals[3, s] += pull * start[row, 2]
                        totals[4, s] += pull * start[row, 3 + column[first_step + s]]
                        totals[5, s] += weight[row] * precision[row] * move * move
                _add_logs(part[g], part[g].view(np.int64), weight[row], fractions, fractions.view(np.int64), exponents, exponents.view(np.int64), totals[0])
        for s in range(width):
            totals[0, s] += peaks - counts * np.log(mass[s])
            for part_row in range(_LINE_ROWS):
                out[part_row, first_step + s] = totals[part_row, s]


def _fixed_lines(prior: ScaleMixturePrior, origin: F64Array, directions: F64Array, cavity: Cavity, working_bytes: int) -> _DataLines:
    """``_DataLines`` for a prior without a scale design, over the condensed records.

    A record's kernel row L_gk does not move along a line, so its log Z(t) = LSE_k(L_gk + log pi_ck(t)) is one product of
    exp(L - max) with exp(log pi(t) - max) over the nodes for all steps of all lines (a GEMM of positive terms: exact to K eps in
    relative terms), with the rows whose product falls to where subnormal terms could matter taken exactly. The moments
    are two more, of the same terms times the nodes' conditional variances and their squares."""
    log_weights, _scale = _density_and_scale(prior, origin)
    steps_z = prior.coefficient_map @ directions
    steps_by_class = steps_z.T.reshape(directions.shape[1], prior.class_count, prior.grid_size)
    records, few_cavity, weights = _condensed(prior, origin, cavity)
    start = np.zeros((weights.shape[0], 0)) if prior.anchor is None else prior.anchor.before(origin, steps_z)

    def values(requests: dict[int, F64Array]) -> dict[int, F64Array]:
        ends = np.cumsum([0] + [steps.shape[0] for steps in requests.values()])
        column, steps = np.repeat(np.array(list(requests), dtype=np.int64), np.diff(ends)), np.concatenate(list(requests.values()), dtype=np.float64)
        out, part = np.zeros((_LINE_ROWS, steps.shape[0])), np.empty((_LINE_ROWS, steps.shape[0]))
        for class_position, rows, terms in _kernel_chunks(records, records.log_variance_offset, few_cavity, working_bytes):
            row_kernel(
                _fixed_line_sums, terms.kernel.size * steps.shape[0], terms.kernel, terms.peak, terms.exponentials, terms.conditional, few_cavity.precision[rows], few_cavity.shift[rows],
                weights[rows], start[rows], log_weights[class_position], np.ascontiguousarray(steps_by_class[:, class_position]), column, steps, _LOST_BELOW,
                _block_side() // 2, part, blas=True,
            )
            out += part
        return {position: out[:, ends[at] : ends[at + 1]] for at, position in enumerate(requests)}

    return values


def _moving_lines(prior: ScaleMixturePrior, origin: F64Array, directions: F64Array, cavity: Cavity, working_bytes: int) -> _DataLines:
    """``_DataLines`` for a prior with a scale design: every variant's log scale moves, so its kernel is evaluated per step, in one
    fused pass over (variant, step, node) (``_moving_line_sum``)."""
    density, _scale = _density_and_scale(prior, origin)
    scales = log_scale(prior, origin)
    moves = [(density_step, prior.scale_design @ scale_step) for density_step, scale_step in (_density_and_scale(prior, direction) for direction in directions.T)]
    start = None if prior.anchor is None else prior.anchor.before(origin, prior.coefficient_map @ directions)

    def values(requests: dict[int, F64Array]) -> dict[int, F64Array]:
        found = {}
        for column, steps in requests.items():
            density_step, slopes = moves[column]
            log_density = _log_normalized(density[None] + steps[:, None, None] * density_step[None], axis=2)
            found[column] = np.sum([
                _moving_line_sum(
                    log_density[:, class_position], scales[rows], slopes[rows], steps, prior.log_variance_grid, cavity.precision[rows], cavity.shift[rows],
                    working_bytes, None if start is None else start[np.ix_(rows, [0, 1, 2, 3 + column])].T,
                )
                for class_position, rows in enumerate(prior.class_rows)
            ], axis=0)
        return found

    return values


def _looked_up_lines(prior: ScaleMixturePrior, table: LookedUpRecords, origin: F64Array, directions: F64Array) -> _DataLines:
    """``_DataLines`` without an anchor, where the sums over the moves are zero: every step of every line is a place in the records' table."""
    density, scale_origin = _density_and_scale(prior, origin)
    along = [_density_and_scale(prior, direction) for direction in directions.T]

    def values(requests: dict[int, F64Array]) -> dict[int, F64Array]:
        ends = np.cumsum([0] + [steps.shape[0] for steps in requests.values()])
        out = np.zeros((_LINE_ROWS, ends[-1]))
        if ends[-1]:
            log_densities = [_log_normalized(density[None] + steps[:, None, None] * along[column][0][None], axis=2) for column, steps in requests.items()]
            thetas = [scale_origin[None] + steps[:, None] * along[column][1][None] for column, steps in requests.items()]
            out[0] = table.values(np.concatenate(log_densities), np.concatenate(thetas))[0]
        return {column: out[:, ends[at] : ends[at + 1]] for at, column in enumerate(requests)}

    return values


def _data_lines(prior: ScaleMixturePrior, origin: F64Array, directions: F64Array, cavity: Cavity, working_bytes: int) -> _DataLines:
    # an anchor's sums over the moves visit every record, and its log Z comes with them
    table = _looked_up(prior, origin, cavity) if prior.anchor is None else None
    if table is not None:
        return _looked_up_lines(prior, table, origin, directions)
    return (_moving_lines if prior.scale_size else _fixed_lines)(prior, origin, directions, cavity, working_bytes)


def _lines(
    prior: ScaleMixturePrior, log_smoothing: F64Array, origin: F64Array, directions: F64Array, cavity: Cavity, working_bytes: int,
) -> Callable[[dict[int, F64Array]], dict[int, F64Array]]:
    """The penalized objective along each direction b (a column), as a function of each one's steps t: every call one pass over
    the variants for all the directions' steps it is given. z = M x is affine in t, so every step's class log densities and
    log scales follow from those of x and b, and P, c and a_1 (``_response``) are exactly quadratic in t."""
    penalty, penalty_gradient = _penalty_value(prior, log_smoothing, origin)
    penalty_line = penalty, penalty_gradient @ directions, 0.5 * np.sum(directions * (_penalty_matrix(prior, log_smoothing) @ directions), axis=0)
    data = _data_lines(prior, origin, directions, cavity, working_bytes)
    anchor = prior.anchor
    if anchor is not None:
        response, by_response, first_moves, by_first_moves, rounding = anchor.quadratics(origin)
        response_line = response, by_response @ directions, np.sum(directions * (anchor.matrix @ directions), axis=0)
        steps_z = prior.coefficient_map @ directions
        first_line = first_moves, by_first_moves @ directions, np.sum(steps_z * (anchor.start().metric @ steps_z), axis=0)

    def values(requests: dict[int, F64Array]) -> dict[int, F64Array]:
        found = {}
        for column, (log_normalizers, against_start, against_own, to_x, on, alone) in data(requests).items():
            steps = requests[column]

            def along(line: tuple[float, F64Array, F64Array]) -> F64Array:
                return line[0] + steps * line[1][column] + np.square(steps) * line[2][column]

            found[column] = log_normalizers - along(penalty_line)
            if anchor is not None:
                moves = _Moves(along(response_line), along(first_line), against_start, against_own, to_x + steps * on, alone)
                found[column] -= _loss(moves, anchor.correction.ratio, rounding).value
        return found

    return values


def _line_log_integrals(
    prior: ScaleMixturePrior, log_smoothing: F64Array, origin: F64Array, directions: F64Array, value: float, cavity: Cavity, working_bytes: int, share: float
) -> tuple[F64Array, F64Array, list[tuple[F64Array, F64Array]]]:
    """For each standardized direction b (a column, unit curvature at the maximum x): the log of the line integral
    of exp(F - P - value) over its Laplace term sqrt(2 pi), each to ``share`` in its log,
    and the error it reached.

    Most of these lines are close to the unit Gaussian exp(-t^2 / 2), whose integral is known, so only the integrand's
    difference from it is integrated, and the error to settle is the difference's. Returned with them, per direction: the
    nodes t its integral settled on and, over them, Kronrod's weights and the embedded Gauss rule's (two rows). The first round is judged on both
    half-lines at once, whose nodes are the same. It assumes that the integrand at t plus that at -t, in which a line's
    skew cancels, is monotone between two nodes, and so is its ratio to the Gaussian: each bounds the integral over the
    cell between them, by the cell's width and by the Gaussian's mass in it, and the tighter bound counts (the ratio's is
    useless in the outermost cell, from 38 to 233, where a skew of .001 makes it exp(2000)). A cliff in a cell shows
    wherever in the cell it is, where the rule's own estimate can vanish by accident (at 30 nodes it missed .057 nats at
    two cliffs [sim-only]); so a first round that fails settles no interval by that estimate either. A second hill that
    lies wholly between two nodes breaks the assumption unseen: one of width .2 at 5.25, a sixth of the integral, is missed.

    QUADPACK's rule for a half-infinite range on each half-line, vectorized: QAGI maps t in [0, inf) onto u in (0, 1]
    by t = (1 - u) / u (and t in (-inf, 0] by its mirror), and each interval takes QK15I's 15-point Kronrod rule with
    its embedded 7-point Gauss rule and QUADPACK's own error estimate (Piessens et al. 1983). Every round evaluates the
    nodes of every open interval of every direction in one pass over the variants (``_lines``), subdivides the
    intervals whose error is over their share of the target by width, and stops a direction once its errors sum to
    ``share`` of its integral (or to half of double precision when rounding is what stops it). It raises when an
    interval can no longer be halved, as QUADPACK reports a failure. (QUADPACK's epsilon extrapolation is not used:
    the integrands are analytic, and subdivision alone meets the tolerance.)

    Along some directions the integrand falls off a cliff: the class density's mass switches between nodes
    within a small step, and V drops by up to 4.5e5 nats past it on one side [real, ENSG00000204859.13]. Inside an
    interval holding the cliff the rule cannot resolve it: QUADPACK's estimate saturates at the interval's absolute
    deviation, which only halves with the interval, so bisection zoomed in over 8-12 rounds per cliff while the
    integral was already within 1e-5 shares of its value. So an unsettled interval is cut at its midpoint and, where
    its estimate is saturated, also at the two adjacent nodes between which the integrand changes most (the rule's
    own bracket of the cliff, a fifteenth of the interval or less): every piece is at most half the interval, as in
    bisection, and the cliff's bracket shrinks by the node spacing per round. The half-lines are integrated apart
    (each QAGI's inf = 1 case), so zooming in on one side's cliff does not evaluate the other side's nodes.

    Fixed Gauss-Hermite rules cannot certify these integrals: at such a cliff consecutive rules agree to the share at
    values up to 560 shares from the integral, in over a tenth of the cases [sim-only].
    """
    count = directions.shape[1]
    if not count:
        return np.zeros(0), np.zeros(0), []
    lines = _lines(prior, log_smoothing, origin, directions, cavity, working_bytes)
    tolerance = max(share, _HALF_PRECISION)
    nodes = np.concatenate([-_KRONROD_NODES[:-1], _KRONROD_NODES[::-1]])
    kronrod = np.concatenate([_KRONROD_WEIGHTS[:-1], _KRONROD_WEIGHTS[::-1]])
    gauss = np.concatenate([_GAUSS_WEIGHTS[:-1], _GAUSS_WEIGHTS[::-1]])
    # Per direction: the open intervals' ends in u and the half-line each is on (+1: t >= 0, -1: t <= 0). The two
    # half-lines' u ranges have total width 2, which an interval's share of the target is taken of.
    intervals = [(np.zeros(2), np.ones(2), np.array([1.0, -1.0])) for _column in range(count)]
    done_value, done_error = np.full(count, _GAUSSIAN_INTEGRAL), np.zeros(count)
    logs, reached = np.full(count, np.nan), np.zeros(count)
    settled_rules: list[list[tuple[F64Array, F64Array]]] = [[] for _column in range(count)]
    open_, first_round = list(range(count)), True
    while open_:
        points_of, steps_of = {}, {}
        for column in open_:
            lows, highs, signs = intervals[column]
            centres, halves = 0.5 * (lows + highs), 0.5 * (highs - lows)
            points_of[column] = centres[:, None] + halves[:, None] * nodes[None, :]
            steps_of[column] = (signs[:, None] * (1.0 - points_of[column]) / points_of[column]).ravel()
        evaluated = lines({column: steps_of[column] for column in open_})
        still_open = []
        for column in open_:
            lows, highs, signs = intervals[column]
            halves = 0.5 * (highs - lows)
            points = points_of[column]
            with np.errstate(over="ignore", invalid="ignore"):
                whole = np.exp(evaluated[column] - value).reshape(points.shape) / np.square(points)
                folded = whole - np.exp(-0.5 * np.square(steps_of[column])).reshape(points.shape) / np.square(points)
                kronrod_value = folded @ kronrod
                gauss_value = folded @ gauss
                # QUADPACK's error estimate (dqk15i): |K - G| scaled against the integrand's mean absolute deviation.
                deviation = np.abs(folded - 0.5 * kronrod_value[:, None]) @ kronrod
                error = np.abs(kronrod_value - gauss_value) * halves
                scale = deviation * halves
                ratio = np.where(scale > 0.0, np.minimum(1.0, (_QUADPACK_ERROR_SCALE * error / np.where(scale > 0.0, scale, 1.0)) ** _QUADPACK_ERROR_POWER), 1.0)
                saturated = (scale > 0.0) & (ratio >= 1.0)
                error = np.where((scale > 0.0) & (error > 0.0), scale * ratio, error)
                error = np.maximum(error, _QUADPACK_RELATIVE_FLOOR * whole @ kronrod * halves)
                estimates = kronrod_value * halves
                total = done_value[column] + float(np.sum(estimates))
                total_error = done_error[column] + float(np.sum(error))
            if not np.isfinite(total + total_error):
                # The objective along this line rises past the maximum's value by more than double precision holds, at
                # a node or in the nodes' sum: x is not its maximum along it (an anchored model's indefinite C at a
                # freed weight), and subdivision would take a nan error for "unsettled" without end.
                raise FloatingPointError("the exact integral along a direction is not finite: the objective rises past its value at x")
            if first_round:
                with np.errstate(over="ignore", invalid="ignore"):
                    heights = (evaluated[column] - value).reshape(points.shape)
                    log_ratios = heights + 0.5 * np.square(_FIRST_STEPS)
                    far = np.exp(log_ratios + _FIRST_LOG_MASSES).sum(axis=0)
                    near = np.append(np.exp(log_ratios[:, 1:] + _FIRST_LOG_MASSES[:-1]).sum(axis=0), 2.0 * np.exp(_FIRST_LOG_MASSES[-1]))
                    sums = np.append(np.exp(heights).sum(axis=0), 2.0)
                    far_height, near_height = (_FIRST_WIDTHS * ends / _GAUSSIAN_INTEGRAL for ends in (sums[:-1], sums[1:]))
                    # Also where the ratio's bound is not a number.
                    by_height = ~(np.abs(far - near) <= np.abs(far_height - near_height))
                    far, near = np.where(by_height, far_height, far), np.where(by_height, near_height, near)
                    total_error = abs(total - 0.5 * _GAUSSIAN_INTEGRAL * float(np.sum(far + near))) + 0.5 * _GAUSSIAN_INTEGRAL * float(np.sum(np.abs(far - near)))
            target = tolerance * total
            node_weights = (halves[:, None] / np.square(points))[None] * np.stack([kronrod, gauss])[:, None, :]
            node_steps = steps_of[column].reshape(points.shape)
            if total_error <= target:
                settled_rules[column].append((node_steps.ravel(), node_weights.reshape(2, -1)))
                logs[column], reached[column] = float(np.log(total) - 0.5 * np.log(2.0 * np.pi)), total_error / total
                continue
            settled = (error <= 0.5 * target * (highs - lows)) & (not first_round)
            if np.all(settled):
                # Every open interval is within its share, yet the sum is over the target: the intervals settled in
                # earlier rounds were held to an earlier, larger total (resolving a cliff lowers it), and their errors
                # take more than the open intervals leave. Refining the open intervals is the only slack left, and
                # none is left where the settled errors alone reach the target [sim-only, grid-window common_sv
                # n10000 replicate 6, where nothing was left to subdivide].
                if done_error[column] >= target:
                    raise FloatingPointError("the exact integral along a direction did not converge: intervals settled against an earlier total exceed its target")
                settled[:] = False
            done_value[column] += float(np.sum(estimates[settled]))
            done_error[column] += float(np.sum(error[settled]))
            settled_rules[column].append((node_steps[settled].ravel(), node_weights[:, settled].reshape(2, -1)))
            if np.any((highs[~settled] - lows[~settled]) <= _EPSILON * np.maximum(highs[~settled], _EPSILON)):
                raise FloatingPointError("the exact integral along a direction did not converge: an interval cannot be halved further")
            pieces_low, pieces_high, pieces_sign = [], [], []
            for index in np.flatnonzero(~settled):
                cuts = [lows[index], 0.5 * (lows[index] + highs[index]), highs[index]]
                if saturated[index]:
                    jump = int(np.argmax(np.abs(np.diff(folded[index]))))
                    cuts += [points[index, jump], points[index, jump + 1]]
                cuts = np.unique(np.asarray(cuts))
                pieces_low.append(cuts[:-1])
                pieces_high.append(cuts[1:])
                pieces_sign.append(np.full(cuts.shape[0] - 1, signs[index]))
            intervals[column] = (np.concatenate(pieces_low), np.concatenate(pieces_high), np.concatenate(pieces_sign))
            if 2 * intervals[column][0].shape[0] * nodes.shape[0] * prior.density_size * np.dtype(np.float64).itemsize > HOST_PIECE_BYTES:
                # ``_lines`` holds every step's class log densities at once (C x K each, the raw and the normalized). The
                # next round's would be more than one piece, thousands of open intervals: subdivision alone would grow
                # them without end.
                raise FloatingPointError("the exact integral along a direction did not converge within the steps that one piece holds")
            still_open.append(column)
        open_, first_round = still_open, False
    return logs, reached, [(np.concatenate([steps for steps, _ in rule]), np.concatenate([rows for _, rows in rule], axis=1)) for rule in settled_rules]


# One hyper step's exact repeats are answered once: the structural starts of each basin search land in one basin, and
# the edge comparisons re-evaluate the models they came from (gene 1: 9 of 31 corrections repeated an earlier one bit
# for bit [real, tk-closedform]). Keyed by the bytes of every input; held in the step's ``_STEP_CACHE``, so they end
# with the step, and dropped when the cavity changes within it.


def _digest(*values: object) -> bytes:
    hasher = hashlib.blake2b()
    for value in values:
        if isinstance(value, np.ndarray):
            hasher.update(repr((value.dtype.str, value.shape)).encode())
            hasher.update(np.ascontiguousarray(value).tobytes())
        else:
            hasher.update(repr(value).encode())
    return hasher.digest()


def _prior_digest(prior: ScaleMixturePrior) -> tuple[object, ...]:
    """What a view's evidence depends on besides x and rho: its map, blocks, null space and lattice."""
    blocks = tuple(value for block in prior.smoothing_blocks for value in (block.coordinates, block.factor))
    return (
        prior.coefficient_map, prior.null_basis, prior.log_variance_grid, prior.kernel_floor, prior.class_index, prior.log_variance_offset, prior.scale_design,
        prior.pooled_size, prior.offset_groups, *blocks,
    )


def _repeated(name: str, cavity: Cavity, inputs: tuple[object, ...], compute: Callable[[], object], held: object | None = None) -> object:
    """compute() once per distinct ``inputs`` at this cavity within the open cache (a hyper step's, or the outer
    loop's; and, when given, this ``held`` object: compared by identity); outside one, compute() every time."""
    cache = _STEP_CACHE.get()
    if cache is None:
        return compute()
    # One memo per cavity: the outer loop's trials visit other fixed points between two hyper steps at one state (the
    # halved joint trials' own), and a single-cavity memo forgot the state's repeats each time (gene 1 [real]: the
    # certifying replan repeated the polished state's five release trials, 10 s of 40).
    repeats = cache.setdefault("repeats", {}).setdefault(_digest(cavity.precision, cavity.shift), {})
    holder = repeats.get(("held", name))
    if held is not None and (holder is None or holder() is not held):
        # Held by a weak reference: the memo neither keeps a correction's solved directions alive (p x K arrays)
        # nor can mistake a new object at a freed one's address for it.
        for key in [key for key in repeats if isinstance(key, tuple) and key[0] == name]:
            del repeats[key]
        repeats[("held", name)] = weakref.ref(held)
    key = (name, _digest(*inputs))
    if key not in repeats:
        repeats[key] = compute()
    return repeats[key]


def _laplace_corrections(
    prior: ScaleMixturePrior, log_smoothing: F64Array, evidence: _Evidence, cavity: Cavity, correction: CurvatureCorrection, working_bytes: int, tolerance: float
) -> tuple[F64Array, F64Array]:
    """``_line_corrections`` at an evidence's place to ``tolerance`` / 2 in their sum, each distinct input once per cavity
    (and per correction, held by identity). They depend on the evidence's -H and responses, which come from the
    correction, so those are keyed too: equal coefficients can come with a different -H once a lazy correction has grown."""
    share = 0.5 * tolerance / max(prior.coefficient_size - prior.null_basis.shape[1], 1)
    return _repeated(
        "corrections", cavity,
        (*_prior_digest(prior), log_smoothing, evidence.coefficients, evidence.precision, evidence.responses, working_bytes, tolerance),
        lambda: _line_corrections(prior, log_smoothing, evidence.coefficients, cavity, working_bytes, share), held=correction,
    )


def _line_corrections(
    prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array, cavity: Cavity, working_bytes: int, share: float
) -> tuple[F64Array, F64Array]:
    """Per standardized direction at x (``_standardized``), the log of its exact line integral over its Laplace term, to
    ``share``, and the error it reached; the limit covers a density collapsing to a point. Every direction is integrated
    whatever the share, so V is one function of the place. It raises where x is not inside a basin or an integral fails.

    What stays uncertified: the integrals are one-dimensional, so the mixed cumulants between directions are not
    represented (-x^2/2 - y^2 - x^2 y^2 has exact Gaussian slices and a joint correction of -0.24)."""
    standardized = _standardized(prior, log_smoothing, coefficients, cavity, working_bytes)
    if standardized is None:
        raise FloatingPointError("the Schur complement of -H is not positive definite at x")
    value, directions = standardized
    started, settled = time.monotonic(), False
    try:
        found = _line_log_integrals(prior, log_smoothing, coefficients, directions, value, cavity, working_bytes, share)[:2]
        settled = True
    finally:
        timing("line_integrals", time.monotonic() - started, lines=directions.shape[1], variants=prior.variant_count, settled=settled)
    return found


def _split_null(prior: ScaleMixturePrior, coefficients: F64Array, negative: F64Array) -> tuple[F64Array, F64Array]:
    """The unpenalized space at x in two orthonormal parts: where the objective still sees x, and where it is at its limit. A density that narrows
    has a limit and no maximum: once its mass sits on a node or two, that direction's whole row of ``negative`` (-H or B + S) is rounding, eps
    times the largest log density, and tells V's determinant nothing. Where that is over half of double precision, all of it counts as seen."""
    null_basis = prior.null_basis
    known = _EPSILON * max(negative.shape[0], float(np.max(np.abs(class_log_density(prior, coefficients)))))
    if not (null_basis.shape[1] and known <= _HALF_PRECISION and np.all(np.isfinite(negative))):
        return null_basis, null_basis[:, :0]
    turned = null_basis @ np.linalg.eigh(null_basis.T @ negative @ null_basis)[1]
    limit = np.linalg.norm(negative @ turned, axis=0) <= known * float(np.linalg.norm(negative))
    return (turned[:, ~limit], turned[:, limit]) if np.any(limit) else (null_basis, null_basis[:, :0])


def _penalized_at(prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array, cavity: Cavity, working_bytes: int) -> float:
    """The penalized objective's value at x alone, the local model's term with it where the prior has an anchor: one pass, as a line's step 0."""
    if prior.anchor is None:
        return _data_value(prior, coefficients, cavity, working_bytes) - _penalty_value(prior, log_smoothing, coefficients)[0]
    _spend_pass()
    return float(_lines(prior, log_smoothing, coefficients, np.zeros((coefficients.shape[0], 1)), cavity, working_bytes)({0: np.zeros(1)})[0][0])


def _narrowed(
    prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array, negative: F64Array, value: float, rounding: float,
    reached: float | F64Array, cavity: Cavity, working_bytes: int,
) -> tuple[F64Array, F64Array] | None:
    """x with its flattest part doubled, which squares the masses that are left, at no loss of the objective, and each class's largest log density
    there; or None. Shortly before its limit (``_split_null``) a direction's curvature is rounding and its row is not, and V would have no value.
    Each step takes some class's largest log density half again past every earlier one (``reached``), so x goes round in no circle."""
    moving = _split_null(prior, coefficients, negative)[0]
    if not (moving.shape[1] and np.all(np.isfinite(negative))):
        return None
    curvatures, axes = np.linalg.eigh(moving.T @ negative @ moving)
    order = np.argsort(np.abs(curvatures))
    flat = int(np.count_nonzero(np.abs(curvatures) <= _HALF_PRECISION * float(np.linalg.norm(negative))))
    flattest = moving @ axes[:, order[:flat]]
    largest = np.maximum(np.max(np.abs(class_log_density(prior, coefficients)), axis=1), reached)
    # With all of the mass on one node place and width are both flat, and only the two together narrow.
    for count in range(1, flat + 1):
        place = coefficients + flattest[:, :count] @ (flattest[:, :count].T @ coefficients)
        grown = np.max(np.abs(class_log_density(prior, place)), axis=1)
        if not (np.any(grown - largest >= 0.5 * largest) and _EPSILON * float(np.max(grown)) <= _HALF_PRECISION):
            continue
        if _penalized_at(prior, log_smoothing, place, cavity, working_bytes) >= value - rounding:
            return place, np.maximum(largest, grown)
    return None


def _gain_beyond(
    prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array, directions: F64Array, value: float, rounding: float, refused: float,
    cavity: Cavity, working_bytes: int,
) -> float:
    """The most the penalized objective still gains along ``directions``, where it is at its limit (``_split_null``): each is followed both ways,
    from x's own size and twice as far while it rises by more than ``rounding``. The Newton decrement gives half of that, since gradient and
    curvature fall alike. Infinite past ``refused``, which only the local model's quadratic can reach."""
    gain = 0.0
    for direction in directions.T:
        highest = value
        for side in (1.0, -1.0):
            length = side * (1.0 + float(np.linalg.norm(coefficients)))
            while True:
                place = coefficients + length * direction
                there = _penalized_at(prior, log_smoothing, place, cavity, working_bytes)
                if there > refused:
                    return np.inf
                if not there > highest + rounding:
                    break
                highest, length = there, 2.0 * length
        gain += highest - value
    return gain


def _standardized(
    prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array, cavity: Cavity, working_bytes: int
) -> tuple[float, F64Array] | None:
    """(penalized value, standardized directions) at x: the eigenvectors of -H's Schur complement on the complement of
    the profiled null space, each moved with the null coordinates' first-order response and scaled to unit curvature.
    None where the Schur complement is not positive definite (x is not inside a basin)."""
    penalty = _penalty_matrix(prior, log_smoothing)
    objective = _data_objective(prior, coefficients, cavity, working_bytes)
    value, _gradient, hessian, _term = _penalized(prior, objective, log_smoothing, penalty, cavity, working_bytes, coefficients)
    negative = -hessian
    null_basis = prior.null_basis
    complement = np.linalg.svd(np.eye(negative.shape[0]) - null_basis @ null_basis.T)[0][:, : negative.shape[0] - null_basis.shape[1]]
    response = np.eye(negative.shape[0])
    # A direction on which the objective is at its limit does not respond.
    moving = _split_null(prior, coefficients, negative)[0]
    if moving.shape[1]:
        response = response - moving @ np.linalg.solve(moving.T @ negative @ moving, moving.T @ negative)
    moved = response @ complement
    schur = moved.T @ negative @ moved
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (schur + schur.T))
    if eigenvalues.size and eigenvalues[0] <= 0.0:
        return None
    # An eigenvalue below eps times the largest is rounding, raised to that floor as in ``_ascent_direction``.
    if eigenvalues.size:
        eigenvalues = np.maximum(eigenvalues, _EPSILON * float(np.max(np.abs(eigenvalues))))
    return value, moved @ eigenvectors / np.sqrt(eigenvalues)[None, :]


def _coarse_targets(evidence: _Evidence, interior: F64Array, tolerance: float) -> F64Array:
    """The correction slopes' error per weight before the curvature is known: with s bounding |V''| and
    n interior weights, E^2 / (2 s) = tolerance / (4 n) leaves the error a quarter of the tolerance's gain at that
    curvature (``_stationarity`` tightens it once the difference curvature is in)."""
    count = max(int(np.count_nonzero(interior)), 1)
    scale = np.maximum(0.5 * (evidence.effective_degrees + evidence.penalty_sizes), _EPSILON * evidence.magnitude)
    return np.sqrt(0.5 * tolerance * scale / count)


def _correction_slopes(
    view: ScaleMixturePrior, weights: F64Array, evidence: _Evidence, interior: F64Array, cavity: Cavity, working_bytes: int, targets: F64Array
) -> tuple[F64Array, F64Array]:
    """The rho-slopes of V's corrections at a corrected evidence and their error estimates, per interior weight (zero elsewhere).

    The corrections are the sum of the directions' line-integral ratios to their Laplace terms, along the
    Schur complement's standardized eigenvectors, which rotate with rho: holding them fixed gave the slope's wrong
    sign where V was then climbing the other way [sim-only, e2e: +0.25 held against +0.04 V's own]. So the slope is
    V's corrections' own, by central differences in rho_i with x on its first-order path x + h dx/drho_i (the
    corrections are smooth there, and no inner maximum is re-solved, so no fold can intervene; x's second-order
    error cancels in the central difference).

    The lines are integrated once, at the evidence's own place; both sides keep the nodes those integrals settled on. The
    rule is then one smooth function of rho, so its error's slope is left and not its error over h: the sides are known to
    rounding, e (eps times the objective's magnitude a line), and the step h = (3 e / s)^(1/3) balances the truncation
    h^2 s / 6 against e / h (s the scale of V's derivatives). The slope the rule leaves is estimated by the embedded Gauss
    rule's at the same nodes, and the lines are integrated finer while that misses ``targets`` (the slope error the
    certificate can carry, ``_stationarity``) and falls. Where a side leaves the basin (the Schur complement is not
    positive definite there), a fold lies within the step, no s bounds V's derivatives, and the slope is unmeasured: a
    shorter step has no error to state. So is a slope whose error is above both what was asked and its own scale s.
    The error estimate is a posteriori; it is not a bound.
    """
    count_weights = weights.shape[0]
    slopes = np.zeros(count_weights)
    errors = np.where(interior, np.inf, 0.0)
    inside = np.flatnonzero(interior)
    count = view.coefficient_size - view.null_basis.shape[1]
    scale = np.maximum(0.5 * (evidence.effective_degrees + evidence.penalty_sizes), _EPSILON * evidence.magnitude)
    share = float(np.min((np.asarray(targets, dtype=np.float64) / scale)[inside], initial=np.inf)) / max(count, 1)
    if not np.isfinite(share):
        # Nothing to measure, or no finite error to measure it to: the slopes stay unmeasured, as outside a basin.
        return slopes, errors
    started = time.monotonic()
    # No integral is resolved past the rounding of the line values it integrates: each exponent is known to eps
    # times the objective's magnitude, and QUADPACK's own floor is 50 eps.
    floor = max(_QUADPACK_RELATIVE_FLOOR, _EPSILON * evidence.magnitude)
    limit = _HALF_PRECISION * (1.0 + float(np.max(np.abs(weights), initial=0.0)))
    base = _standardized(view, weights, evidence.coefficients, cavity, working_bytes)
    if base is None:
        return slopes, errors

    def total(position: int, length: float, rules: list[tuple[F64Array, F64Array]]) -> F64Array | None:
        """The corrections' sum a step ``length`` along one weight, by the base's nodes: Kronrod's, then Gauss's."""
        at, coefficients = weights.copy(), evidence.coefficients + length * evidence.responses[:, position]
        at[position] += length
        try:
            moved = _standardized(view, at, coefficients, cavity, working_bytes)
            if moved is None:
                return None
            # An eigenvector comes with either sign, and the two half-lines have their own nodes.
            directions = np.where(np.sum(moved[1] * (evidence.precision @ base[1]), axis=0) < 0.0, -moved[1], moved[1])
            heights = _lines(view, at, coefficients, directions, cavity, working_bytes)({column: steps for column, (steps, _rule) in enumerate(rules)})
        except FloatingPointError:
            return None
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            sums = sum(
                np.log1p(rule @ (np.exp(heights[column] - moved[0]) - np.exp(-0.5 * np.square(steps))) / _GAUSSIAN_INTEGRAL)
                for column, (steps, rule) in enumerate(rules)
            )
        return sums if np.all(np.isfinite(sums)) else None

    missed = np.inf
    while True:
        share = max(share, floor)
        try:
            rules = _line_log_integrals(view, weights, evidence.coefficients, base[1], base[0], cavity, working_bytes, share)[2]
        except FloatingPointError:
            break
        left = np.zeros(count_weights)
        for position in inside:
            step = max(float((3.0 * count * floor / scale[position]) ** (1.0 / 3.0)), limit)
            ends = [total(position, side * step, rules) for side in (1.0, -1.0)]
            if ends[0] is None or ends[1] is None:
                slopes[position], errors[position] = 0.0, np.inf
                continue
            slope, by_gauss = (ends[0] - ends[1]) / (2.0 * step)
            slopes[position], left[position] = slope, abs(slope - by_gauss)
            errors[position] = left[position] + step**2 * scale[position] / 6.0 + count * floor / step
        excess = float(np.max(left[inside] / np.asarray(targets)[inside]))
        if excess <= 1.0 or excess >= missed or share <= floor:
            break
        missed, share = excess, share / excess
    unmeasured = interior & ~(errors <= np.maximum(scale, targets))
    slopes[unmeasured], errors[unmeasured] = 0.0, np.inf
    log(
        f"eb slopes: {inside.shape[0]} weights x {count} lines over {view.variant_count} variants, {time.monotonic() - started:.1f} s "
        f"to {float(np.max(errors[inside])):.2g} of {float(np.min(np.asarray(targets)[inside])):.2g} asked"
    )
    return slopes, errors


def _corrected(
    prior: ScaleMixturePrior, log_smoothing: F64Array, evidence: _Evidence | None, cavity: Cavity, correction: CurvatureCorrection, working_bytes: int, tolerance: float
) -> _Evidence | None:
    """V: the Laplace evidence with each direction's Laplace term replaced by its line integral
    (``_line_corrections``).

    It matters most at a fold of the inner maximum, where the data's negative curvature nearly cancels the penalty:
    there -1/2 log|B + S| rises without bound while the integral stays finite, so the Laplace value draws the search
    to the fold [sim-only: a 10-nat correction where the neighbouring basin was 3.6 nats better].
    Its error takes what the integrals reached, usually far less than the ``tolerance`` / 2 they were asked for, which
    would leave a certificate half its tolerance. It is a local numerical diagnostic, no bound on the joint log normalizer.
    Mixed-direction cumulants are not bounded by these line integrals.
    None when the evidence is None or a line quadrature cannot meet its numerical tolerance.
    """
    if evidence is None:
        return None
    try:
        corrections, reached = _laplace_corrections(prior, log_smoothing, evidence, cavity, correction, working_bytes, tolerance)
    except FloatingPointError:
        return None
    return replace(
        evidence, value=evidence.laplace_value + float(np.sum(corrections)),
        error=evidence.error + float(np.sum(reached)),
    )


def _penalty_determinant(prior: ScaleMixturePrior, log_smoothing: F64Array) -> tuple[float, F64Array]:
    """log|S|_+ and its rho-gradient, lambda_i tr(S^+ S_i) per weight, on S's range, the ``penalized_directions``.

    S = M'LM there, with M the blocks' ``stacked_factors`` and L each row's weight. Where M is square, |S| = |M'M| prod L: a
    weight's slope is its number of rows, and only the product moves with the weights. That is so wherever no direction is
    penalized twice over: every prior ``scale_mixture_prior`` makes whose annotation groups share no column, and each of its views.

    Otherwise, with the stack L^1/2 M = Q T, S = T'T, and block i's rows of Q have the squared norm lambda_i tr(S^+ S_i). S itself
    loses a weight below eps times another on the same coordinates; the stack, its rows sorted by size and its columns
    pivoted, keeps each row's own relative accuracy (Cox and Higham 1998)."""
    blocks, stack = prior.smoothing_blocks, prior.stacked_factors
    counts = np.array([block.factor.shape[0] for block in blocks], dtype=np.int64)
    if not stack.shape[1]:
        return 0.0, np.zeros(len(blocks))
    if stack.shape[0] == stack.shape[1]:
        return prior.stacked_log_determinant + float(counts @ log_smoothing), counts.astype(np.float64)
    stack = np.repeat(np.exp(0.5 * np.asarray(log_smoothing)), counts)[:, None] * stack
    owner = np.repeat(np.arange(len(blocks)), counts)
    order = np.argsort(-np.max(np.abs(stack), axis=1), kind="stable")
    rows, triangle, _columns = qr(stack[order], mode="economic", pivoting=True)
    shares = np.bincount(owner[order], weights=np.sum(rows * rows, axis=1), minlength=len(blocks))
    return 2.0 * float(np.sum(np.log(np.abs(np.diag(triangle))))), shares


@dataclass(frozen=True)
class _Profiled:
    """A positive definite M with the null space N profiled, from one Cholesky factor in the basis [N, C]:
    ``schur_log_determinant`` = log|M| - log|N'MN|, ``weight`` W = M^-1 - N (N'MN)^-1 N', ``inverse`` M^-1, and
    ``rounding``, a bound on the Schur log-determinant's rounding error.

    With Q'MQ = L L' (Q = [N, C]), the Schur complement's factor is L's trailing block, and L^-1's trailing rows
    G give W = Q G'G Q': the N block cancels by structure, never by subtracting two inverses. So a direction of N
    that the data barely curve (the profiled location and width where the density's mass has no kernel to see it)
    costs nothing: rounding reaches the complement only through M_CN M_NN^-1 M_NC, at second order.
    The computed factor is exact for M + E with |E_ij| <= (n + 1) eps sqrt(M_ii M_jj) in the basis it is computed in
    (Demmel 1989, componentwise, since each row of L has norm sqrt(M_ii)), which moves the Schur log-determinant by
    |tr(W E)| <= (n + 1) eps sum_ij |W_ij| sqrt(M_ii M_jj): that is ``rounding``. It follows the scaled condition
    number, so penalties of disparate scale on different coordinates cost nothing.
    """

    schur_log_determinant: float
    weight: F64Array
    inverse: F64Array
    rounding: float


def _null_complement(null_basis: F64Array) -> F64Array:
    """An orthonormal basis of the complement of the orthonormal ``null_basis`` that keeps every coordinate N does
    not touch as its own unit vector, so the rotation mixes only N's support and the Cholesky factor keeps the
    coordinates' own scales (what the componentwise rounding bound needs)."""
    size = null_basis.shape[0]
    support = np.flatnonzero(np.any(null_basis != 0.0, axis=1))
    inside = null_basis[support]
    local = np.linalg.svd(np.eye(support.shape[0]) - inside @ inside.T)[0][:, : support.shape[0] - null_basis.shape[1]]
    outside = np.setdiff1d(np.arange(size), support)
    complement = np.zeros((size, size - null_basis.shape[1]))
    complement[support, : local.shape[1]] = local
    complement[outside, local.shape[1] + np.arange(outside.shape[0])] = 1.0
    return complement


def _profiled_factor(matrix: F64Array, null_basis: F64Array, complement: F64Array) -> _Profiled:
    """``_Profiled`` for M; raises LinAlgError when M is not resolvably positive definite: an eigenvalue within the
    eigendecomposition's rounding of zero (eps times the dimension times the largest magnitude) is a direction flat
    to double precision, whose sign the factorization cannot resolve (on a weak-data verification case it sat at
    +-1e-14 and V came out as a value or None by its coin toss), and a point with one is not a strict maximum."""
    basis = np.hstack([null_basis, complement])
    rotated = basis.T @ matrix @ basis
    symmetric = 0.5 * (rotated + rotated.T)
    if not np.all(np.isfinite(symmetric)):
        # eigvalsh and cholesky pass a nan through without raising, and the test below is False for a nan eigenvalue
        # [sim-only, grid-window low_heritability n10000 replicate 1, sample-route refit]
        raise np.linalg.LinAlgError("the profiled curvature is not finite")
    eigenvalues = np.linalg.eigvalsh(symmetric)
    if float(eigenvalues[0]) <= _EPSILON * eigenvalues.shape[0] * max(float(np.max(np.abs(eigenvalues))), np.finfo(np.float64).tiny):
        raise np.linalg.LinAlgError("the profiled curvature is not resolvably positive definite: a direction is flat to rounding")
    factor = np.linalg.cholesky(symmetric)
    inverse_factor = solve_triangular(factor, np.eye(factor.shape[0]), lower=True)
    profiled = null_basis.shape[1]
    trailing = inverse_factor[profiled:]
    rotated_weight = trailing.T @ trailing
    weight = basis @ rotated_weight @ basis.T
    root = np.sqrt(np.diag(rotated))
    return _Profiled(
        schur_log_determinant=2.0 * float(np.sum(np.log(np.diag(factor)[profiled:]))),
        weight=weight,
        inverse=basis @ (inverse_factor.T @ inverse_factor) @ basis.T,
        rounding=_EPSILON * (matrix.shape[0] + 1) * float(np.sum(np.abs(rotated_weight) * np.outer(root, root))),
    )


def _evidence(
    prior: ScaleMixturePrior,
    log_smoothing: F64Array,
    start: F64Array,
    cavity: Cavity,
    correction: CurvatureCorrection,
    working_bytes: int,
    tolerance: float,
    maximize: bool = True,
    screen: float | None = None,
) -> _Evidence | float | None:
    """``_evidence_once``, each distinct input once per cavity (and per correction, held by identity: one per hyper step)."""
    return _repeated(
        "evidence", cavity, (*_prior_digest(prior), log_smoothing, start, working_bytes, tolerance, maximize, screen),
        lambda: _evidence_once(prior, log_smoothing, start, cavity, correction, working_bytes, tolerance, maximize, screen), held=correction,
    )


def _evidence_once(
    prior: ScaleMixturePrior, log_smoothing: F64Array, start: F64Array, cavity: Cavity, correction: CurvatureCorrection, working_bytes: int, tolerance: float, maximize: bool = True,
    screen: float | None = None,
) -> _Evidence | float | None:
    """V(rho) with the total curvature B, and its exact rho-gradient; x_rho re-maximized from ``start``. None when x_rho is not a strict maximum of the objective V integrates, i.e. B + S is not
    positive definite there (such a point is never accepted, and its V never reported).

    With ``maximize`` false, V's formula is taken at ``start`` itself (an outer state's own x, ``_outer_state``): its
    error then carries x's own decrement there, as the inner maximizer's share does.

    With ``screen`` (a release trial's, ``_best_certified``), the Laplace V at x_rho alone where it is at or below the screen,
    before its rho-gradient is formed (a failing trial never reads it). The screen is read at x_rho itself, never
    at an earlier iterate through the inner error bound: that bound is first order in x's remaining move, and on
    ENSG00000274602.5 [real] the tightened iterate's V lay 0.45 nats above a first iterate's V plus its bound (the
    determinant's change along a near-flat direction is not first order), which would have discarded the basin.

    V = F + 1/2 log|S|_+ - 1/2 log|B + S| + 1/2 log|N'(B + S)N|: B = -d2 E / dx2 with the fixed point re-solved, taken as A + s C (``CurvatureCorrection``, ``_response``);
    the null space N is profiled. The gradient is V's own (C held, as V holds it): its determinant terms move with
    rho through S and through x_rho, dx/drho_i = -(-H)^-1 lambda_i S_i x, by the third derivatives of log Z
    contracted with W_B (``_curvature_trace_gradient``) and s's; x_rho itself maximizes F - P (less the response's term
    where the prior has an anchor, ``_response``, which makes -H = B + S), so F moves only through the penalty (the
    envelope). Every step is still accepted on V itself.
    """
    penalty = _penalty_matrix(prior, log_smoothing)
    complement = prior.penalized_directions
    # F - P is at most the data objective's ceiling (Z_j <= sup l_j for every prior), so an objective above it owes the
    # rest to the anchor's quadratic alone. Where S + C is indefinite the quadratic has no upper bound, and the ascent
    # from such a point runs outwards without end: it is left there. The point is refused below either way, so this only
    # saves steps: 25 fits of 300 people and 200 or 400 variants [sim-only] gave the same results bit for bit without
    # it, but their ascents took 160,425 steps instead of 49,567. The counts hold for one processor: on another, the
    # rounding of a long ascent differs, and one of these fits took 9,346 steps instead of 7,686.
    refused = np.inf if prior.anchor is None else _data_ceiling(cavity) + tolerance
    # V's determinant terms move with x at first order: an inexact x-hat with decrement d moves V by up to
    # sqrt(c'(-H)^-1 c) sqrt(2 d) / 2, c their x-gradient. The inner tolerance tightens until that is below ``tolerance``.
    inner_tolerance = tolerance
    coefficients = np.array(start, dtype=np.float64, copy=True)
    previous: F64Array | None = None
    reached: float | F64Array = 0.0
    while True:
        if maximize:
            coefficients, objective = _maximize_coefficients(prior, log_smoothing, coefficients, cavity, working_bytes, inner_tolerance, refused)
        else:
            objective = _data_objective(prior, coefficients, cavity, working_bytes)
        value, gradient, hessian, response = _penalized(prior, objective, log_smoothing, penalty, cavity, working_bytes, coefficients)
        # The log Z_j have a ceiling and E is below it too: above it the model has left its range.
        if max(value, objective.value - response.value) > refused:
            return None
        rounding = objective.rounding + _EPSILON * abs(value)
        # Towards the limit a direction leaves V's determinants: its row of B + S falls as its own curvature does, so its part of the
        # Schur complement, the row's square over that curvature, goes to zero. V is taken without it, and what is left along it
        # is charged.
        null_basis, narrowing = _split_null(prior, coefficients, -hessian)
        beyond = _gain_beyond(prior, log_smoothing, coefficients, narrowing, value, rounding, refused, cavity, working_bytes)
        if not np.isfinite(beyond):
            return None
        try:
            fixed = _profiled_factor(-hessian, null_basis, complement)
        except np.linalg.LinAlgError:
            narrowed = _narrowed(prior, log_smoothing, coefficients, -hessian, value, rounding, reached, cavity, working_bytes) if maximize else None
            if narrowed is None:
                return None
            (coefficients, reached), previous = narrowed, None
            continue
        covariance, weight = fixed.inverse, fixed.weight
        newton_decrement = 0.5 * float(gradient @ covariance @ gradient)
        curvature_gradient = _trace_gradient(prior, coefficients, cavity, weight, response, working_bytes)
        sensitivity = max(float(curvature_gradient @ covariance @ curvature_gradient), np.finfo(np.float64).tiny)
        # x-hat's error moves the determinant terms by this much at first order, and F itself by the decrement (the
        # quadratic model's own gain); together, the inner maximizer's share of V's error. Both are the local
        # quadratic model's estimates, not bounds: they hold to the order the model holds, and the certificate's
        # reader knows them as that (``OuterFit.fixed_point_term_measured``).
        inner_error = 0.5 * float(np.sqrt(sensitivity * 2.0 * newton_decrement)) + newton_decrement + beyond
        if not maximize or 0.5 * np.sqrt(sensitivity * 2.0 * newton_decrement) <= tolerance or newton_decrement <= rounding:
            break
        if previous is not None and np.array_equal(coefficients, previous):
            # The maximizer resolves x no further (its own rounding stop): V is as accurate as double precision gives.
            break
        previous = coefficients
        # Never below the objective's rounding: a decrement under it is unresolvable, and the maximizer asked for one
        # ran 425 iterations to a tolerance of 4e-14 on ENSG00000274602.5 [real] (6.7 s a start) before its own stops.
        inner_tolerance = max(2.0 * tolerance * tolerance / sensitivity, rounding)
    penalty_log_determinant, penalty_shares = _penalty_determinant(prior, log_smoothing)
    # B + S at x_rho: the fixed-cavity A + S there plus the cavities' response held at the fixed point; a relative residual
    # e of that response moves 1/2 log|B + S| by about D e / 2, charged below at the residual the solve reached
    # (``CurvatureCorrection.resolution``: 0 for a correction given whole).
    # That charge is first order in e and blind to conditioning: near a singular B + S the log-determinant moves
    # more than D e / 2 for the same residual (a whitened bound, d (-log(1 - eta)) for eta the whitened
    # perturbation's norm, is not formed here).
    if prior.anchor is not None:
        # With the local model's anchor, -H is already A + s C + S (``_response``): C enters once, and x_rho's own factor
        # is the determinant's.
        profiled_total = fixed
    else:
        try:
            profiled_total = _profiled_factor(-hessian + correction.on(prior.coefficient_map), null_basis, complement)
        except np.linalg.LinAlgError:
            return None
    # V is certified to ``tolerance`` only where its determinant is resolved (``_Profiled.rounding``); where that
    # bound exceeds the tolerance (B + S near-singular off the profiled space), the point is not a certified maximum.
    if tolerance > 0.0 and 0.5 * profiled_total.rounding > tolerance:
        return None
    total_covariance = profiled_total.inverse
    evidence_value = value + 0.5 * penalty_log_determinant - 0.5 * profiled_total.schur_log_determinant
    if screen is not None and evidence_value <= screen:
        return float(evidence_value)
    # V's own rho-gradient: W_B = (B + S)^-1 - N (N'(B + S)N)^-1 N' carries both determinants' dependence on rho,
    # through S directly and through x_rho in A(x_rho) (C is held), with dx/drho_i = -(-H)^-1 lambda_i S_i x.
    total_weight = profiled_total.weight
    # The gradient's trace term is one pass over the sites' third derivatives; a view with no finite weight (every
    # block at its edge) has no rho-gradient to take.
    total_curvature_gradient = (
        _trace_gradient(prior, coefficients, cavity, total_weight, response, working_bytes) if prior.smoothing_blocks else np.zeros(coefficients.shape[0])
    )
    evidence_gradient = np.empty(len(prior.smoothing_blocks))
    effective_degrees = np.empty(len(prior.smoothing_blocks))
    penalty_sizes = np.empty(len(prior.smoothing_blocks))
    responses = np.empty((coefficients.shape[0], len(prior.smoothing_blocks)))
    for position, (block, log_weight) in enumerate(zip(prior.smoothing_blocks, log_smoothing)):
        lambda_weight = float(np.exp(log_weight))
        coordinates = block.coordinates
        residual = block.factor @ coefficients[coordinates]
        pull = np.zeros_like(coefficients)
        pull[coordinates] = lambda_weight * (block.factor.T @ residual)
        # dx/drho_i = -(-H)^-1 pull, so -1/2 d tr through x is +1/2 grad . (-H)^-1 pull; N' S_i N = 0.
        responses[:, position] = -(covariance @ pull)
        # N' S_i = 0, so tr((B + S)^-1 S_i) = tr(W_B S_i), which the profiled factor resolves.
        effective_degrees[position] = lambda_weight * float(np.sum(profiled_total.weight[np.ix_(coordinates, coordinates)] * block.matrix))
        penalty_sizes[position] = lambda_weight * float(residual @ residual)
        evidence_gradient[position] = (
            -0.5 * lambda_weight * float(residual @ residual)
            + 0.5 * penalty_shares[position]
            - 0.5 * lambda_weight * float(np.sum(total_weight[np.ix_(coordinates, coordinates)] * block.matrix))
            + 0.5 * float(total_curvature_gradient @ (covariance @ pull))
        )
    return _Evidence(
        value=evidence_value,
        laplace_value=evidence_value,
        # The inner maximizer, the records' table, the determinant's rounding, and B's response at the residual its solve reached.
        error=inner_error + objective.looked_up + 0.5 * profiled_total.rounding + 0.5 * coefficients.shape[0] * correction.resolution,
        gradient=evidence_gradient,
        coefficients=coefficients,
        responses=responses,
        effective_degrees=effective_degrees,
        penalty_sizes=penalty_sizes,
        penalized_value=value,
        newton_decrement=0.5 * float(gradient @ total_covariance @ gradient) + beyond,
        magnitude=objective.magnitude + abs(evidence_value),
        precision=-hessian,
        inner_decrement=newton_decrement + beyond,
    )


def _smoothing_bounds(prior: ScaleMixturePrior, objective: _Objective) -> list[tuple[float, float]]:
    """The range of rho over which a fit at that weight is resolved in double precision, per weight.

    With D the data curvature of the weight's block and s_min, s_max the extreme nonzero eigenvalues of S_i:
    below lambda s_min = sqrt(eps) ||D|| the weakest penalized direction of -H has a condition number past
    1/sqrt(eps), and above lambda s_max = ||D|| / sqrt(eps) the penalty swamps the data's curvature past
    1/sqrt(eps), so a fit there loses half of double precision. Beyond the upper end the lambda = infinity edge is
    evaluated exactly; below the lower end V only falls (with slope r_i / 2 in rho), so the lower end is the range's
    end, and there is no lambda = 0 edge.
    """
    data = -(prior.coefficient_map.T @ objective.hessian @ prior.coefficient_map)
    bounds = []
    for block in prior.smoothing_blocks:
        block_data = data[np.ix_(block.coordinates, block.coordinates)]
        data_norm = max(float(np.max(np.abs(np.linalg.eigvalsh(0.5 * (block_data + block_data.T))))), np.finfo(np.float64).tiny)
        penalty_eigenvalues = np.linalg.eigvalsh(block.matrix)
        penalty_eigenvalues = penalty_eigenvalues[penalty_eigenvalues > _EPSILON * penalty_eigenvalues.shape[0] * penalty_eigenvalues[-1]]
        bounds.append((
            float(np.log(_HALF_PRECISION * data_norm / penalty_eigenvalues[0])),
            float(np.log(data_norm / (_HALF_PRECISION * penalty_eigenvalues[-1]))),
        ))
    return bounds


def _restricted_prior(prior: ScaleMixturePrior, infinite: frozenset[int]) -> tuple[ScaleMixturePrior, F64Array]:
    """The prior with the weights in ``infinite`` at lambda = infinity, and the basis K of the allowed x.

    At lambda_i = infinity block i's penalized directions are exactly zero, so x = K z with K an orthonormal
    basis of every such block's null space. The other blocks act on z
    through their factors times K, and any direction none of them penalizes is profiled.
    """
    if infinite == frozenset(range(len(prior.smoothing_blocks))):
        # The intersection of every penalty null space is already known. This also avoids the scale-dependent
        # numerical rank decision of a large SVD mistaking a weak proper annotation penalty for a free direction.
        allowed = prior.null_basis
    else:
        constraints = [np.zeros((0, prior.coefficient_size))]
        for position in sorted(infinite):
            block = prior.smoothing_blocks[position]
            embedded = np.zeros((block.factor.shape[0], prior.coefficient_size))
            embedded[:, block.coordinates] = block.factor
            constraints.append(embedded)
        constraint = np.vstack(constraints)
        if constraint.shape[0]:
            _left, singular, right = np.linalg.svd(constraint)
            rank = int(np.sum(singular > _EPSILON * max(constraint.shape) * float(singular[0])))
            allowed = right[rank:].T
        else:
            allowed = np.eye(prior.coefficient_size)
    blocks = []
    for position, block in enumerate(prior.smoothing_blocks):
        if position in infinite:
            continue
        embedded = np.zeros((block.factor.shape[0], prior.coefficient_size))
        embedded[:, block.coordinates] = block.factor
        blocks.append(SmoothingBlock(block.name, np.arange(allowed.shape[1]), embedded @ allowed))
    total = sum((block.matrix for block in blocks), np.zeros((allowed.shape[1], allowed.shape[1])))
    null_eigenvalues, null_vectors = np.linalg.eigh(total)
    scale = max(float(null_eigenvalues[-1]) if null_eigenvalues.size else 0.0, np.finfo(np.float64).tiny)
    null_basis = null_vectors[:, null_eigenvalues <= _EPSILON * allowed.shape[1] * scale]
    view = replace(prior, coefficient_map=prior.coefficient_map @ allowed, smoothing_blocks=tuple(blocks), null_basis=null_basis, anchor=None)
    if prior.anchor is not None:
        view = replace(view, anchor=prior.anchor.viewed(view.coefficient_map))
    return view, allowed


def _ascend_evidence(
    prior: ScaleMixturePrior,
    start_weights: F64Array,
    start: _Evidence,
    cavity: Cavity, correction: CurvatureCorrection,
    working_bytes: int,
    lower: F64Array,
    upper: F64Array,
    tolerance: float,
    flat_start: F64Array,
) -> tuple[F64Array, _Evidence]:
    """Trust-region quasi-Newton ascent of V(rho) inside [lower, upper], from a certified evidence ``start``.

    The model is the Laplace V's gradient with a BFGS approximation of -V's Hessian; each trial maximizes it inside a
    radius, projected onto the bounds, and the radius follows the ratio of actual to predicted gain
    (Nocedal and Wright, Algorithm 4.1). A trial's x starts from the first-order predictor
    x_rho + (dx/drho) delta; a trial whose inner answer is not a certified maximum counts as V = -infinity.
    It stops when the model's predicted gain falls to ``tolerance`` nats, or the radius to half of double
    precision.
    """
    weights = np.clip(start_weights, lower, upper)
    current = start
    # The Laplace gradient proposes the steps; every acceptance is on the certified V, and the final
    # stationarity check takes V's own gradient, corrections included (``_stationarity``).
    gradient = current.gradient
    hessian = np.eye(weights.shape[0])
    radius = float(np.linalg.norm(gradient))
    while True:
        free = ~(((weights <= lower) & (gradient < 0.0)) | ((weights >= upper) & (gradient > 0.0)))
        if not np.any(free):
            return weights, current
        free_hessian = hessian[np.ix_(free, free)]
        if 0.5 * float(gradient[free] @ np.linalg.solve(free_hessian, gradient[free])) <= max(tolerance, _EPSILON * current.magnitude):
            return weights, current
        # A NaN radius cannot contract to the limit either.
        if not radius > _HALF_PRECISION * (1.0 + float(np.max(np.abs(weights)))):
            return weights, current
        step = np.zeros_like(weights)
        step[free] = _trust_region_step(free_hessian, gradient[free], radius)
        trial_weights = np.clip(weights + step, lower, upper)
        step = trial_weights - weights
        predicted = float(gradient @ step) - 0.5 * float(step @ hessian @ step)
        trial = _certified_evidence(prior, trial_weights, current.coefficients + current.responses @ step, cavity, correction, working_bytes, tolerance, flat_start)
        actual = -np.inf if trial is None else trial.value - current.value
        ratio = actual / predicted if predicted > 0.0 else -np.inf
        step_norm = float(np.linalg.norm(step))
        if not np.isfinite(ratio) or ratio < 0.25:
            radius = 0.25 * step_norm
        elif ratio > 0.75 and step_norm >= radius * (1.0 - _HALF_PRECISION):
            radius = 2.0 * radius
        # A NaN realized change is no rise (``actual <= 0`` is False on NaN, which accepted it).
        if trial is None or not actual > 0.0:
            continue
        trial_gradient = trial.gradient
        gradient_change = gradient - trial_gradient
        curvature = float(step @ gradient_change)
        if curvature > 0.0:
            image = hessian @ step
            hessian = hessian - np.outer(image, image) / float(step @ image) + np.outer(gradient_change, gradient_change) / curvature
        weights, current, gradient = trial_weights, trial, trial_gradient


def _certified_evidence(
    prior: ScaleMixturePrior, log_smoothing: F64Array, start: F64Array, cavity: Cavity, correction: CurvatureCorrection, working_bytes: int, tolerance: float, flat_start: F64Array
) -> _Evidence | None:
    """V at the certified inner maximum from ``start``, or from the flat start when that is not a certified
    maximum (the two structural starts); None when neither is."""
    warm = _evidence(prior, log_smoothing, start, cavity, correction, working_bytes, tolerance)
    chosen = warm if warm is not None else _evidence(prior, log_smoothing, flat_start, cavity, correction, working_bytes, tolerance)
    return _corrected(prior, log_smoothing, chosen, cavity, correction, working_bytes, tolerance)


def _same_basin(first: _Evidence, second: _Evidence) -> bool:
    """Whether two certified inner maxima are one: each point lies within sqrt(2 d) of its maximum in the -H metric
    (d its inner decrement), so one maximum is within the sum of the radii of both points; their V must then agree
    to within their certified errors."""
    step = first.coefficients - second.coefficients
    radius = np.sqrt(2.0 * first.inner_decrement) + np.sqrt(2.0 * second.inner_decrement)
    distance = np.sqrt(max(float(step @ first.precision @ step), 0.0))
    return distance <= radius and abs(first.laplace_value - second.laplace_value) <= first.error + second.error


def _best_certified(
    prior: ScaleMixturePrior, log_smoothing: F64Array, starts: Sequence[F64Array], cavity: Cavity, correction: CurvatureCorrection, working_bytes: int, tolerance: float,
    screen: float | None = None,
) -> _Evidence | float | None:
    """The certified inner maximum with the highest corrected V over the given starts; distinct basins are compared
    by their certified V (``_corrected``), and a start that lands in an already-found basin adds nothing.

    Two starts found one basin when their points are within the inner maximizer's own radii of each other,
    sqrt(2 d_a) + sqrt(2 d_b) in the -H metric, and their V agree to within their certified errors; the first
    start's candidate stands for the basin, which is then corrected once.

    With ``screen``, the corrections are taken only where some basin's Laplace V is above it, and otherwise the highest Laplace V is
    returned, a number: a release trial (``_maximize_evidence``) that lost, as against None, no value from any start.
    A start whose Laplace V is at or below the screen is left before its rho-gradient is formed (``_evidence_once``)."""
    certified: list[_Evidence] = []
    below: list[float] = []
    for start in starts:
        candidate = _evidence(prior, log_smoothing, start, cavity, correction, working_bytes, tolerance, screen=screen)
        if candidate is None:
            continue
        if isinstance(candidate, float):
            below.append(candidate)
            continue
        for other in certified:
            if _same_basin(candidate, other):
                # The first start's candidate stands for the basin: the starts are ordered warm, flat, log-normal,
                # and the warm one is the closest to the state the outer loop moves from (on gene 1 [real] a
                # profile approaching its supremum along a ray, the log-normal start's candidate lay far along it,
                # and the joint trial to it had no certified state at its own fixed point).
                break
        else:
            certified.append(candidate)
    if not certified:
        return max(below, default=None)
    corrected = [
        evidence
        for evidence in (_corrected(prior, log_smoothing, candidate, cavity, correction, working_bytes, tolerance) for candidate in certified)
        if evidence is not None
    ]
    return max(corrected, key=lambda evidence: evidence.value) if corrected else None


def _log_normal_start(prior: ScaleMixturePrior, coefficients: F64Array, cavity: Cavity, working_bytes: int) -> F64Array:
    """The best log-normal shared density over a grid, with no class deviation and theta kept: the global start for
    the density's null model (lambda = infinity), whose objective is not concave in its location and log width.

    Widths run from the spacing, doubling, up to the kernel range's width; a width's locations are spaced by that
    width across the range, which a bump of that width resolves. The lattice mass of a quadratic eta carries no
    roughness penalty, so the grid compares data values alone; the trust-region refit then polishes the winner.
    """
    nodes = prior.log_variance_grid
    spacing = float(nodes[1] - nodes[0])
    extent = max(prior.kernel_top - prior.kernel_floor, spacing)
    basis = prior.coefficient_map[: prior.grid_size, : prior.pooled_size]
    base = np.array(coefficients, dtype=np.float64, copy=True)
    base[: prior.coefficient_size - prior.scale_size] = 0.0
    best, best_value = base, -np.inf
    width = spacing
    while width <= extent * (1.0 + _HALF_PRECISION):
        for centre in np.arange(prior.kernel_floor, prior.kernel_top + width, width):
            log_density = -0.5 * np.square((nodes - centre) / width)
            candidate = base.copy()
            candidate[: prior.pooled_size] = basis.T @ (log_density - log_density.mean())
            value = _data_value(prior, candidate, cavity, working_bytes)
            if value > best_value:
                best, best_value = candidate, value
        width *= 2.0
    return best


def _edge_evidence(
    prior: ScaleMixturePrior,
    weights: F64Array,
    infinite: frozenset[int],
    starts: Sequence[F64Array],
    cavity: Cavity, correction: CurvatureCorrection,
    working_bytes: int,
    tolerance: float,
    screen: float | None = None,
) -> tuple[F64Array, _Evidence] | float | None:
    """The best certified evidence of the model with ``infinite`` at lambda = infinity, the other weights at
    ``weights``; with its restriction basis. ``screen``, and the number returned with it, as in ``_best_certified``."""
    view, allowed = _restricted_prior(prior, infinite)
    finite = [position for position in range(weights.shape[0]) if position not in infinite]
    evidence = _best_certified(view, weights[finite], [allowed.T @ start for start in starts], cavity, correction, working_bytes, tolerance, screen)
    return (allowed, evidence) if isinstance(evidence, _Evidence) else evidence


def _weight_trial(
    position: int, base: float, evidence: Callable[[], tuple[F64Array, _Evidence] | float | None]
) -> tuple[F64Array, _Evidence] | float | None:
    """``evidence``, V at one weight moved to or from its edge, with a line in the log: a search has two for each weight, and each can take
    minutes. ``gain`` is V less ``base``, the V it has to pass; none where no start has a value."""
    began, left = time.perf_counter(), _PASSES_LEFT.get()
    before = 0 if left is None else left[0]
    trial = evidence()
    value = trial[1].value if isinstance(trial, tuple) else trial
    timing(
        "weight_trial", time.perf_counter() - began, weight=position, passes=0 if left is None else before - left[0],
        gain="none" if value is None else f"{value - base:.4g}",
    )
    return trial


def _maximize_evidence(
    prior: ScaleMixturePrior,
    start_weights: F64Array,
    start_coefficients: F64Array,
    cavity: Cavity, correction: CurvatureCorrection,
    working_bytes: int,
    bounds: list[tuple[float, float]],
    tolerance: float,
    held_edges: frozenset[int] = frozenset(),
    held_finite: frozenset[int] = frozenset(),
) -> tuple[F64Array, F64Array, _Evidence, frozenset[int]]:
    """Maximize V over every weight in (0, infinity]: the interior by the trust-region ascent inside the resolvable
    range, and the lambda = infinity edge evaluated exactly (x confined to the block's null space), never by fitting
    at an extreme weight. Once the interior ascent converges, every finite weight is compared with its infinity edge,
    and the best edge that raises V past the tolerance is taken; an edge weight is released to the
    centre of its resolvable range when the certified V is higher there. That is one probe of the interior per
    block, not a proof over its range: a V below the edge at the centre and above it elsewhere in the range keeps
    the block at its edge, and what the fit then certifies is the stationarity it reached, as
    ``OuterFit`` says. There is no lambda = 0 edge (see the module
    docstring), so a start weight of -inf means its range's lower end, and one past its upper end the edge. Every V is the best certified maximum over the warm, flat and
    global log-normal starts. Returns the log weights (+inf at an edge), x in full coordinates, V there, and the weights
    for which V had a value at a finite place: of any other the search knows nothing.
    """
    answered: set[int] = set()
    lower = np.array([bound[0] for bound in bounds])
    upper = np.array([bound[1] for bound in bounds])
    # A finite start weight past its range's resolvable end (the range moves with the data curvature at x: on
    # ENSG00000274602.5 [real] a block's weight of 2.27, found by an earlier search, lay past the range's upper end
    # at a later state) is clipped to the range, never remapped to the lambda = infinity edge: the edge's view
    # projects x onto the block's null space, where the outer state's certified maximum (with the block finite) is
    # no maximum, so every start failed and the search fell back to releasing every block at once, whose
    # maximizations collapsed; at the range's end V is the edge's to the tolerance by construction, with x kept.
    infinite = frozenset(int(position) for position in np.flatnonzero(start_weights == np.inf))
    weights = np.where(np.isin(np.arange(start_weights.shape[0]), list(infinite)), upper, np.clip(start_weights, lower, upper))
    flat = initial_hyperparameters(prior).coefficients
    log_normal = _log_normal_start(prior, start_coefficients, cavity, working_bytes)
    coefficients = np.array(start_coefficients, dtype=np.float64, copy=True)
    first = _edge_evidence(prior, weights, infinite, [coefficients, flat, log_normal], cavity, correction, working_bytes, tolerance)
    if first is None:
        # The warm weights (a fit on another lattice, or at a fold of their basin) can have no certified maximum:
        # the search then starts from the canonical start's weights, every edge released except the held ones (the
        # outer loop's refused releases; releasing them here tripped its invariant on the mean-field test problem,
        # seed 23 [sim-only]).
        log(f"eb plan: no certified maximum at the weights it came with, searched again from the middle of {len(bounds) - len(held_edges)} ranges")
        infinite = frozenset(held_edges)
        weights = np.where(np.isin(np.arange(start_weights.shape[0]), list(infinite)), upper, 0.5 * (lower + upper))
        first = _edge_evidence(prior, weights, infinite, [coefficients, flat, log_normal], cavity, correction, working_bytes, tolerance)
    if first is None:
        raise FloatingPointError("no structural start reaches a certified maximum at the starting penalty weights")
    best_corrected = -np.inf
    # Blocks released from their edge below, once each per search: a block the ascent then returns to its edge is
    # not tried again; ``held_edges`` (``hyper_step``) are never released.
    released_once: set[int] = set(held_edges)
    while True:
        edges = infinite
        finite = np.array([position for position in range(len(bounds)) if position not in edges], dtype=np.int64)
        answered.update(finite.tolist())
        view, allowed = _restricted_prior(prior, infinite)
        entry = _edge_evidence(prior, weights, infinite, [coefficients, flat, log_normal], cavity, correction, working_bytes, tolerance)
        if entry is None:
            raise FloatingPointError("no structural start reaches a certified maximum at the current penalty weights")
        finite_weights, evidence = _ascend_evidence(
            view, weights[finite], entry[1], cavity, correction, working_bytes, lower[finite], upper[finite], tolerance, allowed.T @ flat
        )
        refit = _best_certified(view, finite_weights, [evidence.coefficients, allowed.T @ flat, allowed.T @ log_normal], cavity, correction, working_bytes, tolerance)
        if refit is not None and float(np.max(np.abs(refit.coefficients - evidence.coefficients))) > _HALF_PRECISION * (
            1.0 + float(np.max(np.abs(evidence.coefficients)))
        ):
            # Another basin wins at these weights: its weights are not optimized yet, so ascend again from it, as long
            # as each switch raises the best corrected V seen (so switches cannot cycle).
            if refit.value > best_corrected + tolerance:
                best_corrected = refit.value
                weights[finite] = finite_weights
                coefficients = allowed @ refit.coefficients
                continue
        weights[finite] = finite_weights
        coefficients = allowed @ evidence.coefficients
        current_value = evidence.value
        moved = False
        # Every finite weight is compared with its infinity edge, not only one the gradient points to: the certified V
        # can prefer an edge the Laplace gradient does not see. The best edge that raises V past the tolerance is taken.
        best_edge = None
        for position in (int(index) for index in finite):
            if position in held_finite:
                # The outer loop measured this block's move to its edge at its own fixed point and it lost.
                continue
            trial_infinite = infinite | {position}
            trial = _weight_trial(position, current_value, functools.partial(
                _edge_evidence, prior, weights, trial_infinite, [coefficients, flat, log_normal], cavity, correction, working_bytes, tolerance,
            ))
            if trial is not None and trial[1].value > current_value + tolerance and (best_edge is None or trial[1].value > best_edge[1][1].value):
                best_edge = (trial_infinite, trial)
        if best_edge is not None:
            infinite, moved = frozenset(best_edge[0]), True
            coefficients = best_edge[1][0] @ best_edge[1][1].coefficients
        if not moved:
            # An edge weight is released where the certified V at the centre of its resolvable range is above the
            # edge's by more than the tolerance. The centre is the weight at which the penalty's geometric-mean
            # eigenvalue matches the data's curvature (the log-midpoint of the two half-precision ends): the one
            # scale-free point where the two are commensurate. The range's upper end cannot release anything: the
            # penalty swamps the data there past half precision, so V is the edge's to the tolerance by
            # construction and its slope is O(e^-rho) (on the mean-field test problem V's interior maximum sits
            # mid-range, 2.7 nats above the edge on one class, with a slope of -0.0004 +- 0.06 at the upper end).
            # The Laplace form screens the centre (``_best_certified``): the corrections are taken only where the
            # Laplace V is itself above the edge, and the ascent from the centre then searches the interior. The
            # screen is a heuristic on the search, not a certificate: a correction can be positive (measured on
            # bench-real chr22 [real]: 2 of 89 on ENSG00000254709.8, the larger +0.55 nats, against 1-66 nats of
            # lowering elsewhere), so a trial whose Laplace V sits within such a correction below
            # the edge is missed, and the fit ends at the edge with its certificate as a local one. What the screen
            # buys: on ENSG00000274602.5 [real] the corrections are 59% of a 412 s fit.
            for position in sorted(edges):
                if position in released_once:
                    continue
                trial_infinite = infinite - {position}
                trial_weights = weights.copy()
                trial_weights[position] = 0.5 * (lower[position] + upper[position])
                trial = _weight_trial(position, current_value, functools.partial(
                    _edge_evidence, prior, trial_weights, trial_infinite, [coefficients, flat, log_normal], cavity, correction, working_bytes, tolerance,
                    screen=current_value + tolerance,
                ))
                if trial is None:
                    continue
                answered.add(position)
                if not isinstance(trial, float) and trial[1].value > current_value + tolerance:
                    released_once.add(position)
                    infinite, weights, moved = frozenset(trial_infinite), trial_weights, True
                    coefficients = trial[0] @ trial[1].coefficients
                    break
        if not moved:
            log_smoothing = weights.copy()
            log_smoothing[sorted(infinite)] = np.inf
            return log_smoothing, coefficients, evidence, frozenset(answered)


@dataclass(frozen=True)
class _Stationarity:
    """The B-evidence's stationarity in the weights at a certified maximum x_rho (``_stationarity``).

    ``gradient`` is V's rho-gradient (the Laplace part's, exact, and the corrections' own slopes,
    ``_correction_slopes``) with its error ``error``; ``curvature`` the matrix -d2V/drho2 (differences of that
    gradient, off the diagonal of its Laplace part only, less what its errors leave open), of steps ``steps``;
    ``folds`` is, per weight, the distance within which its basin ends on the side its gradient climbs to (zero where
    it does not end); ``gain`` the remaining gain; ``better`` a side whose certified V is above the base's
    by more than the tolerance, both at their certified bounds (weights and evidence), when one was found.
    """

    gradient: F64Array
    error: F64Array
    curvature: F64Array
    steps: F64Array
    folds: F64Array
    gain: float
    better: tuple[F64Array, _Evidence] | None
    # The gain's parts: ``floor`` with exact correction slopes (E at its fixed part), ``decrement``
    # 1/2 g'K^-1 g on the open weights, ``fold`` the folded weights' (|g| + E) h; the rest of ``gain`` is E's.
    floor: float = np.inf
    decrement: float = np.inf
    fold: float = np.inf


def _full_gradient(
    view: ScaleMixturePrior, weights: F64Array, evidence: _Evidence, interior: F64Array, cavity: Cavity, working_bytes: int, targets: F64Array
) -> tuple[F64Array, F64Array]:
    """The certified V's rho-gradient and its error: the Laplace part's gradient (exact at x_rho) plus the
    corrections' own slopes to ``targets`` (``_correction_slopes``), each distinct input once per cavity, as ``_laplace_corrections``."""
    correction_slopes, correction_errors = _repeated(
        "slopes", cavity,
        (*_prior_digest(view), weights, evidence.coefficients, evidence.precision, evidence.responses, interior, targets, working_bytes),
        lambda: _correction_slopes(view, weights, evidence, interior, cavity, working_bytes, targets), held=None if view.anchor is None else view.anchor.correction,
    )
    return evidence.gradient + correction_slopes, correction_errors + _laplace_gradient_error(evidence)


def _laplace_gradient_error(evidence: _Evidence) -> F64Array:
    """The Laplace gradient's error per weight, which no slope target lowers: x_rho's own error moves it by its x-slope
    over x's error, sqrt(2 d) in the -H metric, bounded by the gradient's scale s_i times that radius (the same
    logistic bound as V's derivatives), plus the rounding of the objective."""
    radius = float(np.sqrt(2.0 * max(evidence.inner_decrement, 0.0)))
    return 0.5 * (evidence.effective_degrees + evidence.penalty_sizes) * radius + _EPSILON * evidence.magnitude


def _stationarity(
    view: ScaleMixturePrior,
    weights: F64Array,
    evidence: _Evidence,
    interior: F64Array,
    cavity: Cavity,
    correction: CurvatureCorrection,
    working_bytes: int,
    tolerance: float,
    budget: float = np.inf,
    certifying: bool = True,
) -> _Stationarity:
    """The weights' Newton decrement at a certified maximum, from V's analytic gradient (in place of
    central differences of V, which cannot certify where the base's inner basin ends within their step).

    ``budget`` is the gain the certificate leaves the weights (``HyperStep.tighten``): where the bound exceeds it only
    through the correction slopes' error, the slopes are resolved again to the error that meets it, for
    as long as every slope's error falls. Where it exceeds it even with exact slopes (``floor``), the slopes are not
    what stops the certificate. Infinite, the bound is reported as measured.

    Not ``certifying``, the curvature is the Laplace part's alone and the gain infinite: enough for a step, which V itself judges, and no
    certificate. The corrections' slopes at two more places per weight are most of what a check costs.

    The gradient is the Laplace part's (exact) plus the corrections' own slopes (``_correction_slopes``). The curvature
    is -dg/drho by a central difference per interior weight, x at its maximum on both sides (the corrections' mixed
    differences are left out of the local model). It is V's own gradient that is differenced: near V's maximum the
    Laplace part's slope and the corrections' cancel, and a second difference of the corrections, x moved to first
    order over 1e-4, was rounding (where V has curvature .13 it read -4 to 5). With the gradient's error E and V's
    derivatives in rho_i bounded by s_i = (edf_i + lambda_i ||R_i x||^2) / 2 (the logistic bound), a step h errs by
    h^2 s / 6 + E / h, least at h = (3 E / s)^(1/3); what the errors at the two places leave open, (E + E') / (2 h),
    and the truncation h^2 s / 6 come off the diagonal (E + E' over h and h s / 2 where only one side has a value). Where the side the gradient climbs has no certified maximum within h, the basin ends
    there: the difference is taken from the other side to the base, and the gain along that weight is at most
    (|g| + E) h, the most V can climb before the fold. Elsewhere the gain is the most the Newton decrement
    1/2 (g + d)'K^-1 (g + d)
    reaches over the gradient's error box |d| <= E on the other interior weights, 1/2 g'K^-1 g + |K^-1 g|'E +
    1/2 E'|K^-1|E, with K the symmetrized difference matrix; an indefinite K has no decrement (infinite gain),
    as an indefinite B + S has none for x. A side whose certified V beats the base's by the tolerance, both at their
    certified bounds, is returned as ``better`` at once: the base is then not the maximum, and the search resumes
    from it.

    This is a Newton decrement on the local model (K is a difference estimate), with an indefinite model refused: the
    same standard as the x-certificate, not a global curvature bound over the step.
    """
    count = weights.shape[0]
    # The gradient is taken at x_rho resolved to double precision, so x's own error barely enters it.
    refined = _corrected(view, weights, _evidence(view, weights, evidence.coefficients, cavity, correction, working_bytes, 0.0), cavity, correction, working_bytes, tolerance)
    base = evidence if refined is None else refined
    # Where no x is resolved to double precision (a ray along which the objective only approaches its supremum: the
    # density there is its limit's, and V is smooth in rho), the sides are asked for V to the tolerance, as the
    # base was. They start at the base's x, moved to first order, and so end with its decrement, whose error the step is chosen for.
    # Asked for more, they fail at every step down to the least.
    resolved = 0.0 if refined is not None else tolerance
    # The corrections' slopes first to the error the curvature bound s allows (cheap), for the gradient's sign; once
    # the difference curvature K is in, again where K asks for less: E^2 / (2 K) = tolerance / (4 n).
    coarse = _coarse_targets(base, interior, tolerance)
    gradient, error = _full_gradient(view, weights, base, interior, cavity, working_bytes, coarse)
    scale = np.maximum(0.5 * (base.effective_degrees + base.penalty_sizes), _EPSILON * base.magnitude)
    laplace_error = _laplace_gradient_error(base)
    limit = _HALF_PRECISION * (1.0 + float(np.max(np.abs(weights), initial=0.0)))

    def along(position: int, slope: F64Array, known: float, targets: F64Array) -> tuple[F64Array, float, float, float, tuple[F64Array, _Evidence] | None]:
        """K's column for one weight from V's gradients at two places along it, the lines' part in its own row only; what the errors of those
        slopes and the difference itself leave open of K (infinite where a slope is unmeasured); the step; the distance to a fold; and a better side."""
        own = np.arange(count) == position
        climb = 1.0 if slope[position] >= 0.0 else -1.0
        measured = bool(np.isfinite(known))
        lines = measured and certifying
        step = max(float(np.cbrt(3.0 * (known if measured else laplace_error[position]) / scale[position])), limit)
        if not np.isfinite(step):
            raise FloatingPointError("the B-evidence stationarity step is not finite")
        # A weight's penalty grows e-fold over a unit of rho, and its bound s with it: no step is longer.
        step = min(step, 1.0)
        while True:
            fold, places = 0.0, {0.0: (np.where(own & lines, slope, base.gradient), known)}
            for side in (climb, -climb):
                trial_weights = weights + side * step * own
                trial = _corrected(
                    view, trial_weights,
                    _evidence(view, trial_weights, base.coefficients + side * step * base.responses[:, position], cavity, correction, working_bytes, resolved),
                    cavity, correction, working_bytes, tolerance,
                )
                if trial is None:
                    fold = step if side == climb else fold
                    continue
                if trial.value - trial.error > evidence.value + evidence.error + tolerance:
                    return np.zeros(count), np.inf, step, fold, (trial_weights, trial)
                if not lines:
                    places[side * step] = trial.gradient, np.inf
                    continue
                beside, errors = _full_gradient(view, trial_weights, trial, own, cavity, working_bytes, targets)
                if not np.isfinite(errors[position]):
                    # A slope unmeasured at a side leaves the weight as open as one unmeasured at the base.
                    return along(position, base.gradient, np.inf, targets)
                places[side * step] = beside, float(errors[position])
            if len(places) > 1:
                break
            if not step > limit:
                raise FloatingPointError("the B-evidence has no certified maximum in one basin on either side of a fitted penalty weight")
            step = max(0.5 * step, limit)
        low, high = min(places), max(places)
        truncation = scale[position] * (step**2 / 6.0 if len(places) > 2 else 0.5 * step)
        return (places[low][0] - places[high][0]) / (high - low), (places[low][1] + places[high][1]) / (high - low) + truncation, step, fold, None

    curvature = np.zeros((count, count))
    steps, folds = np.zeros(count), np.zeros(count)
    inside = np.flatnonzero(interior)
    for position in inside:
        column, doubt, steps[position], folds[position], better = along(position, gradient, float(error[position]), coarse)
        if better is None and np.isfinite(doubt) and doubt > 0.5 * abs(column[position]):
            # The slopes' errors leave K open: they are taken as accurately as x's own error lets them be, past which they add nothing.
            finest = np.minimum(coarse, laplace_error)
            finer, finer_error = _full_gradient(view, weights, base, np.arange(count) == position, cavity, working_bytes, finest)
            if finer_error[position] < error[position]:
                gradient[position], error[position] = finer[position], finer_error[position]
                column, doubt, steps[position], folds[position], better = along(position, gradient, float(error[position]), finest)
        if better is not None:
            return _Stationarity(gradient, error, curvature, steps, folds, np.inf, better)
        curvature[:, position] = column
        if np.isfinite(doubt):
            # The certificate is held to the least curvature the slopes' errors allow.
            curvature[position, position] -= doubt
        else:
            error[position] = np.inf
    interior_count = max(inside.shape[0], 1)
    fine = np.sqrt(0.5 * tolerance * np.maximum(np.abs(np.diag(curvature)), _EPSILON * scale) / interior_count)
    tighter = interior & np.isfinite(error) & (fine < np.minimum(coarse, error))
    if np.any(tighter):
        refined_gradient, refined_error = _full_gradient(view, weights, base, tighter, cavity, working_bytes, np.minimum(coarse, fine))
        gradient = np.where(tighter, refined_gradient, gradient)
        error = np.where(tighter, refined_error, error)
    curvature[np.ix_(inside, inside)] = 0.5 * (curvature[np.ix_(inside, inside)] + curvature[np.ix_(inside, inside)].T)
    folded = interior & (folds > 0.0)
    open_ = np.flatnonzero(interior & ~folded)

    def terms(gradient: F64Array, fixed: F64Array, slopes: F64Array, curvature: F64Array) -> tuple[float, float, float, float, float]:
        """(alpha, beta, gamma, decrement, fold): the gain bound alpha + beta t + gamma t^2 for the gradient's error
        E = F + t E_c, 1/2 g'K^-1 g, and the folded weights' part at t = 1. On the open weights the bound
        is the most 1/2 (g + d)'K^-1 (g + d) reaches over the box |d| <= E, with the signed g:
        1/2 g'K^-1 g + |K^-1 g|'E + 1/2 E'|K^-1|E (|.| elementwise; K^-1's off-diagonals can be negative, where
        1/2 (|g| + E)'K^-1 (|g| + E) would understate it). On the folded weights it is (|g| + E) h. Infinite where a
        slope is unresolved or K is not positive definite (an indefinite model has no decrement, as an indefinite
        B + S has none for x)."""
        if not all(np.all(np.isfinite(values[interior])) for values in (gradient, fixed, slopes)):
            return np.inf, 0.0, 0.0, np.inf, np.inf
        alpha = float(np.sum((np.abs(gradient) + fixed)[folded] * folds[folded]))
        beta = float(np.sum(slopes[folded] * folds[folded]))
        fold = alpha + beta
        gamma = decrement = 0.0
        if open_.shape[0]:
            try:
                factor = np.linalg.cholesky(curvature[np.ix_(open_, open_)])
            except np.linalg.LinAlgError:
                return np.inf, 0.0, 0.0, np.inf, fold
            root = solve_triangular(factor, np.eye(open_.shape[0]), lower=True)
            inverse = root.T @ root
            absolute = np.abs(inverse)
            reach = np.abs(inverse @ gradient[open_])
            floor, error = fixed[open_], slopes[open_]
            decrement = 0.5 * float(gradient[open_] @ inverse @ gradient[open_])
            alpha += decrement + float(reach @ floor) + 0.5 * float(floor @ absolute @ floor)
            beta += float(reach @ error) + float(floor @ absolute @ error)
            gamma = 0.5 * float(error @ absolute @ error)
        return alpha, beta, gamma, decrement, fold

    # E's part no slope target lowers (x_rho's own error and the rounding), and the slopes' part above it.
    fixed = np.where(interior, _laplace_gradient_error(base), 0.0)
    alpha, beta, gamma, decrement, fold = terms(gradient, fixed, np.maximum(error - fixed, 0.0), curvature)
    gain = alpha + beta + gamma
    while np.isfinite(gain) and alpha <= budget < gain:
        # gain(t) rises in the slopes' error scale t (alpha, beta, gamma >= 0), from at most the budget at t = 0 to
        # above it at t = 1: its one root in [0, 1) is the error that meets the budget.
        room = budget - alpha
        scale_down = 2.0 * room / (beta + float(np.sqrt(beta * beta + 4.0 * gamma * room)))
        slopes = np.maximum(error - fixed, 0.0)
        tighter = interior & (slopes > 0.0)
        resolved = _full_gradient(view, weights, base, tighter, cavity, working_bytes, scale_down * slopes)
        new_gradient, new_error = (np.where(tighter, new, old) for new, old in zip(resolved, (gradient, error)))
        if not np.all(new_error[tighter] < error[tighter]):
            # A slope resolves no finer (its rounding floor, or its differences no longer agree): the bound stands.
            break
        gradient, error = new_gradient, new_error
        alpha, beta, gamma, decrement, fold = terms(gradient, fixed, np.maximum(error - fixed, 0.0), curvature)
        gain = alpha + beta + gamma
    return _Stationarity(gradient, error, curvature, steps, folds, gain, None, floor=alpha, decrement=decrement, fold=fold)


@part("weights")
@_step_scoped
def _searched_step(
    prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, cavity: Cavity, correction: CurvatureCorrection, working_bytes: int, tolerance: float,
    held_edges: frozenset[int] = frozenset(),
    held_finite: frozenset[int] = frozenset(),
    release_provisional: bool = False,
) -> HyperStep:
    """``hyper_step`` with the moves' coupling as ``correction`` has it."""
    prior = _anchored(prior, correction, prior.coefficient_map @ hyperparameters.coefficients, cavity, working_bytes)
    start_objective = _data_objective(prior, hyperparameters.coefficients, cavity, working_bytes)
    bounds = _smoothing_bounds(prior, start_objective)
    # There is no lambda = 0 edge: a -inf start weight means its range's lower end.
    lowest = np.array([bound[0] for bound in bounds])
    hyperparameters = replace(
        hyperparameters, log_smoothing=np.where(hyperparameters.log_smoothing == -np.inf, lowest, hyperparameters.log_smoothing)
    )
    log_smoothing, coefficients, evidence, tried = _maximize_evidence(
        prior, hyperparameters.log_smoothing, hyperparameters.coefficients, cavity, correction, working_bytes, bounds, tolerance, held_edges, held_finite
    )
    final_infinite = frozenset(int(position) for position in np.flatnonzero(log_smoothing == np.inf))
    final_view, final_allowed = _restricted_prior(prior, final_infinite)
    finite_final = np.isfinite(log_smoothing)
    weights = log_smoothing[finite_final]
    lower = np.array([bound[0] for bound in bounds])[finite_final]
    upper = np.array([bound[1] for bound in bounds])[finite_final]
    evidence = replace(evidence, coefficients=final_allowed.T @ coefficients)
    interior = (weights > lower) & (weights < upper)
    # A search that released a block from its edge is provisional: the outer loop takes it at its own fixed point,
    # polishes x there, and its next hyper step at that state searches the weights afresh, so the released
    # weights' polish and stationarity certificate here would be discarded (on ENSG00000254709.8 [real] a release's
    # hyper step spent 67 s, most of it in the weights' certified moves and difference slopes, before the release
    # was refused at its fixed point). The step returns with an infinite stationarity gain, as a release's certificate
    # is never read.
    released = release_provisional and bool(np.any(finite_final & ~np.isfinite(hyperparameters.log_smoothing)))
    # The weights, evidence and check before a band move (below), until the check after it has judged it.
    band: tuple[F64Array, _Evidence, _Stationarity] | None = None
    recheck_structure = False
    # The curvature is measured once a step by the Laplace part's finds nothing more.
    certifying = False
    # The highest V the search was certified to have reached. V is read again at a place it moved to, and a second reading can
    # lie below the first by more than their errors: judged from the last reading alone, moves can then all rise while the
    # search goes round. A move has to rise above this too, and V is bounded, so the search ends. Two readings that agree
    # within their errors never come to this: the second one's upper bound is above it.
    reached = -np.inf
    while not released:
        interior = (weights > lower) & (weights < upper)
        check = _stationarity(final_view, weights, evidence, interior, cavity, correction, working_bytes, tolerance, certifying=certifying)
        if band is not None:
            if check.better is None and not check.gain < band[2].gain:
                # The band move did not lower the weights' Newton decrement (natural monotonicity): it is undone, and
                # the search ends at the weights before it, with their own interior (the moved weights' mask leaves out
                # a weight the move clipped to its range's end, whose stationarity the certificate then never reads).
                weights, evidence, check = band
                interior = (weights > lower) & (weights < upper)
                break
            band = None
        moved = check.better
        if moved is not None and not moved[1].value - moved[1].error > reached + tolerance:
            break
        structural_retry = False
        if moved is None and check.gain <= tolerance:
            if not recheck_structure:
                break
            # Polishing a finite weight can make an infinity edge worth releasing. Revisit those edges after
            # the finite weights settle; otherwise another identical call finds a better solution.
            moved = (weights, evidence)
            structural_retry = True
            recheck_structure = False
        if moved is None:
            # The stationarity calculation uses a resolved inner solution. Use that same accuracy for move
            # comparisons when a finite weight still needs to move; an obsolete error allowance can hide its gain.
            refined = _corrected(
                final_view, weights, _evidence(final_view, weights, evidence.coefficients, cavity, correction, working_bytes, 0.0),
                cavity, correction, working_bytes, tolerance,
            )
            if refined is not None:
                evidence = refined
            # Newton on the difference curvature over the weights whose basin does not end on their climbing side
            # (on its magnitude where it is indefinite), accepted only when the certified V rises by more than the tolerance.
            open_ = interior & ~(check.folds > 0.0)
            direction = np.zeros_like(weights)
            if np.any(open_):
                eigenvalues, eigenvectors = np.linalg.eigh(check.curvature[np.ix_(open_, open_)])
                magnitudes = np.maximum(np.abs(eigenvalues), _EPSILON * float(np.max(np.abs(eigenvalues))))
                direction[open_] = eigenvectors @ ((eigenvectors.T @ check.gradient[open_]) / magnitudes)
            step_length, rise = 1.0, float(check.gradient[open_] @ direction[open_])
            # On the way, a step whose slope promises no more than the tolerance is left to the measured curvature.
            while step_length * float(np.max(np.abs(direction), initial=0.0)) > _HALF_PRECISION * (1.0 + float(np.max(np.abs(weights)))) and (
                certifying or step_length * rise > tolerance
            ):
                trial_weights = np.clip(weights + step_length * direction, lower, upper)
                # The first-order predictor can carry x into a worse inner basin than the base's own: the trial is the
                # best certified maximum over the predictor, the base's x and the flat start.
                trial = _best_certified(
                    final_view, trial_weights,
                    [evidence.coefficients + evidence.responses @ (trial_weights - weights), evidence.coefficients,
                     final_allowed.T @ initial_hyperparameters(prior).coefficients],
                    cavity, correction, working_bytes, tolerance,
                )
                # The gain's lower bound (both values at their certified bounds, as ``_stationarity``'s better side) must
                # exceed the tolerance: a rise within the certificate's resolution is not resolved, and only a resolved
                # gain per move bounds the number of moves by V's range, so the search ends.
                least = -np.inf if trial is None else trial.value - trial.error
                before = max(evidence.value + evidence.error, reached)
                if least > before + tolerance:
                    moved = (trial_weights, trial)
                    break
                # The band: where the remaining gain is real but within the tolerance, no move resolves it.
                # The full Newton step is then taken on a certified rise, and kept only when the next check's decrement
                # falls (natural monotonicity): Newton's local convergence ends it, not the tolerance's count.
                if certifying and step_length == 1.0 and least > before:
                    moved = (trial_weights, trial)
                    band = (weights, evidence, check)
                    break
                step_length *= 0.5
        if moved is None:
            if certifying:
                break
            certifying = True
            continue
        # The check after a band move is compared with the one before it, so it is measured too.
        certifying = band is not None
        weights, evidence = moved
        reached = max(reached, evidence.value - evidence.error)
        if check.better is None and not structural_retry:
            recheck_structure = True
            continue
        # Revisit edges and structural starts after a better side or a settled finite-weight polish.
        # It keeps the move when the resumed search ends lower (a basin chosen by its corrected V), so V rises at every
        # pass and the loop ends.
        resumed_smoothing = log_smoothing.copy()
        resumed_smoothing[finite_final] = weights
        resumed_bounds = _smoothing_bounds(
            prior, _data_objective(prior, final_allowed @ evidence.coefficients, cavity, working_bytes)
        ) if structural_retry else bounds
        resumed = _maximize_evidence(
            prior, resumed_smoothing, final_allowed @ evidence.coefficients, cavity, correction, working_bytes, resumed_bounds, tolerance, held_edges, held_finite
        )
        tried = tried | resumed[3]
        if resumed[2].value > evidence.value:
            bounds = resumed_bounds
            log_smoothing, coefficients, evidence = resumed[0], resumed[1], resumed[2]
            final_infinite = frozenset(int(position) for position in np.flatnonzero(log_smoothing == np.inf))
            final_view, final_allowed = _restricted_prior(prior, final_infinite)
            finite_final = np.isfinite(log_smoothing)
            weights = log_smoothing[finite_final]
            lower = np.array([bound[0] for bound in bounds])[finite_final]
            upper = np.array([bound[1] for bound in bounds])[finite_final]
            evidence = replace(evidence, coefficients=final_allowed.T @ coefficients)
    log_smoothing = log_smoothing.copy()
    log_smoothing[finite_final] = weights
    if released:
        count = weights.shape[0]
        check = _Stationarity(
            gradient=np.zeros(count), error=np.zeros(count), curvature=np.zeros((count, count)), steps=np.zeros(count), folds=np.zeros(count),
            gain=np.inf, better=None,
        )

    return _checked_hyper_step(
        check, evidence, final_view, weights, interior, cavity, correction, working_bytes, tolerance, final_allowed, log_smoothing, tried,
    )


def hyper_step(
    prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, cavity: Cavity, correction: CurvatureCorrection, working_bytes: int, tolerance: float,
    held_edges: frozenset[int] = frozenset(),
    held_finite: frozenset[int] = frozenset(),
    release_provisional: bool = False,
) -> HyperStep:
    """Maximize the B-evidence over every penalty weight in [0, infinity], with x at the penalized maximum for each, to
    ``tolerance`` nats: the resolution the fit certifies (1/(2K) for a scorer with K posterior draws).

    The search steers by V's own Laplace gradient and accepts on the certified V (with B). At the end, V's
    stationarity is checked from its analytic gradient, corrections included, and a difference of that
    gradient per interior weight (``_stationarity``): while the weights' Newton decrement exceeds ``tolerance``, the
    search takes the Newton step, accepting steps whose gain's certified lower bound exceeds ``tolerance`` (so every
    such move gains a resolved amount: V is bounded above), and, where none does (the band: a real gain within the
    tolerance), the full Newton step on a certified rise, kept only when the next check's decrement falls (natural
    monotonicity, so Newton's local convergence ends it); a weight whose basin ends on its climbing side
    within the difference's step contributes the most V can climb before the fold.

    On the way the step is taken by the curvature of V's Laplace part. V's own, whose slopes cost most of a check, is measured
    where no such step gains more than ``tolerance``, and the search ends by it alone.

    The returned step's ``tighten`` re-checks its stationarity at the final weights with the bound tightened to a
    budget (``_stationarity``), with no new search.

    ``held_edges`` are blocks the search leaves at their lambda = infinity edge: those the outer loop released on
    this model's proposal and returned (``fit_hyperparameters``: x polished at the freed weights certified below
    the state it left), so the local model's account of that interior was measured and refuted at its own fixed
    point, which stands above what the model predicts here. ``held_finite`` are blocks the search never moves to
    their edge: those whose edge the outer loop took on this model's proposal and refused at its own fixed point
    (the same measurement, the other way: on the mean-field test problem the model put a block back at its edge
    from the interior state whose E stood 2.9 nats above the edge's, and the edge lost there by 0.14). With
    ``release_provisional`` (the outer loop's call), a search that released a block returns at once with an infinite
    stationarity gain: the outer loop takes the release at its own fixed point and its next hyper step there searches
    the weights afresh, so the released weights' polish and certificate here would be discarded; a standalone call
    keeps the full certificate.

    The search is over the evidence's local model about the fixed point at ``hyperparameters.coefficients``, where
    ``correction`` was solved (``_Anchor``): x_rho maximizes F - P less the response's term (``_response``), whose curvature
    A + s C + S is the one V's determinant takes, so V is the Laplace evidence of one integrand.

    How the effects act together is measured where the search ends (``HyperStep.measured``). Where that lowers V there, the search starts again
    from x_k with it. The term only grows with that coupling and is 0 at x_k whatever it is, so the step is a place where the measured V is no
    lower than the search had it, and so no lower than where the search began, to ``tolerance``.
    """
    try:
        while True:
            step = _searched_step(prior, hyperparameters, cavity, correction, working_bytes, tolerance, held_edges, held_finite, release_provisional)
            assert step.measured is not None
            found = step.measured()
            if found is None:
                return step
            ratio, judged = found
            if not judged.evidence < step.evidence - tolerance:
                return judged
            log(f"eb hyper step: the moves' coupling is {ratio:.4g}, not {correction.ratio:.4g}: V {judged.evidence:.6g}, not {step.evidence:.6g}; searched again with it")
            correction = correction.coupled(ratio)
    finally:
        # A number per variant and node, formed anew where the step is asked for more.
        if correction.start is not None:
            correction.start.cache_clear()


def _checked_hyper_step(
    check: _Stationarity, evidence: _Evidence, final_view: ScaleMixturePrior, weights: F64Array, interior: F64Array,
    cavity: Cavity, correction: CurvatureCorrection, working_bytes: int, tolerance: float, final_allowed: F64Array,
    log_smoothing: F64Array, tried: frozenset[int],
) -> HyperStep:
    """The step at ``evidence`` (V at the returned weights, as resolved so far) with the stationarity ``check``;
    its ``tighten`` and ``resolve`` compose, each keeping what the other resolved. The factory is a module function:
    a local recursive ``checked`` captured itself, its anchored view and correction, keeping the derivatives and
    posterior's device arrays alive until cyclic GC even after the outer loop replaced the step."""

    def tighten(budget: float) -> HyperStep | None:
        """This step with its stationarity bound tightened to ``budget`` at its final weights; None where the
        check then finds a better side or no finite bound (the search, not the bound, is what is left there)."""
        tightened = _stationarity(final_view, weights, evidence, interior, cavity, correction, working_bytes, tolerance, budget)
        if tightened.better is not None or not np.isfinite(tightened.gain):
            return None
        return _checked_hyper_step(
            tightened, evidence, final_view, weights, interior, cavity, correction, working_bytes, tolerance, final_allowed, log_smoothing, tried,
        )

    def measured() -> tuple[float, HyperStep] | None:
        """The coupling of the means' moves to this step's x, by one genotype product, and this step with V there at it. None where V doesn't depend on
        it to the tolerance."""
        response = _response(final_view, evidence.coefficients, cavity, working_bytes)
        if correction.coupling is None or response.open <= tolerance:
            return None
        ratio = correction.coupling(tilted_moments(final_view, MixtureHyperparameters(evidence.coefficients, weights), cavity, working_bytes).mean)
        moved = response.value - response.at_ratio(ratio)
        known = replace(evidence, value=evidence.value + moved, laplace_value=evidence.laplace_value + moved)
        assert final_view.anchor is not None
        coupled = correction.coupled(ratio)
        return ratio, _checked_hyper_step(
            check, known, _anchored(final_view, coupled, final_view.anchor.center, cavity, working_bytes), weights, interior, cavity, coupled, working_bytes, tolerance,
            final_allowed, log_smoothing, tried,
        )

    def resolve(budget: float, tightened: CurvatureCorrection) -> HyperStep | None:
        """This step with V at its returned weights certified to ``budget`` with C from ``tightened``: x
        re-maximized to the inner tolerance that budget asks (the determinant's first-order move under x's remaining
        decrement), then the line integrals resolved to it; the stationarity check as it stands. None where V has no
        certified value there."""
        assert final_view.anchor is not None
        finer = tightened.coupled(correction.ratio)
        view = _anchored(final_view, finer, final_view.anchor.center, cavity, working_bytes)
        refined = _evidence(view, weights, evidence.coefficients, cavity, finer, working_bytes, budget)
        resolved = _corrected(view, weights, refined, cavity, finer, working_bytes, budget)
        if resolved is None:
            return None
        return _checked_hyper_step(
            check, resolved, view, weights, interior, cavity, finer, working_bytes, tolerance, final_allowed, log_smoothing, tried,
        )

    return HyperStep(
        hyperparameters=MixtureHyperparameters(coefficients=final_allowed @ evidence.coefficients, log_smoothing=log_smoothing),
        evidence=evidence.value,
        smoothing_gradient=float(np.max(np.abs(check.gradient[interior]), initial=0.0)),
        stationarity_steps=check.steps,
        stationarity_errors=check.error,
        stationarity_gain=check.gain,
        stationarity_floor=check.floor,
        stationarity_decrement=check.decrement,
        stationarity_fold=check.fold,
        tighten=tighten,
        resolve=resolve,
        measured=measured,
        evidence_error=evidence.error,
        tried=tried,
    )


# ------------------------------------------------------------------ the outer loop


@dataclass(frozen=True)
class FixedPoint:
    """A model's certified fixed point at a prior's hyperparameters: each variant's cavity, what the cavities' linear response
    there adds to the curvature (valid until the next fixed point is solved), q's mean, ``precision_norm(d)`` = d' Sigma^-1 d in
    q's posterior metric, and the effective number of effects p_eff = sum_j P_j Var_q(beta_j).

    Where one fixed point holds several independently scored models sharing x (the pooled arm's genes),
    ``precision_norm`` returns one move per model and ``effective_effects`` their p_eff: the prediction check then
    holds each model to its own budget, so no model uses another's (fit-api P1)."""

    cavity: Cavity
    curvature: CavityCurvature
    mean: F64Array
    precision_norm: Callable[[F64Array], float | F64Array]
    effective_effects: float | F64Array
    # Puts the oracle back at this fixed point, where it offers that: the outer loop restores its state's point before
    # every trial, so a trial's fixed point is a function of its hyperparameters and the state, warm from the state,
    # never of the refused trials before it (a mean-field solve warm from a refused trial's q reached another fixed
    # point at the state's own hyperparameters on ENSG00000274602.5 [real]: V 867.7 against the state's 819.7, which
    # the path gain along x cannot see, so the trial was refused and the fit ended uncertified).
    restore: Callable[[], None] | None = None
    # The evidence's part this fixed point carries beyond the fixed-cavity F = sum_j log Z_j, where the oracle knows
    # it: at a mean-field fixed point q_j is the tilted law of its pseudo-likelihood, so ELBO = F + G with G the
    # pseudo-likelihoods' Gaussian part (-n/2 log 2 pi sigma^2 - (|r|^2 + sum_j |x_j|^2 v_j) / 2 sigma^2 - sum_j
    # E_q log l_j), whose x-gradient at fixed q is zero: E = F + G has the fixed-cavity gradient and is one function
    # across fixed points, so two states' E differ exactly by their values plus offsets (``_path_gain``), with no
    # path integral, and a release polished at its own fixed point is judged on a comparable value
    # (``settle_release``; V alone moved by 48 nats between two fixed points 2.4 nats of ELBO apart on
    # ENSG00000274602.5 [real]). NaN where the oracle gives none: the path integral then.
    evidence_offset: float = np.nan
    # How far E is expected to stand at other hyperparameters above its value here, before their fixed point is solved
    # (``_expected_rise``). None where the oracle can't tell.
    rise: Callable[[MixtureHyperparameters], float] | None = None
    # How the effects' moves act together (``CavityCoupling``). None where they don't: independent effects.
    coupling: CavityCoupling | None = None


FixedPoints = Callable[[Sequence[MixtureHyperparameters]], Sequence["FixedPoint | None"]]
"""Each model's certified fixed point at its hyperparameters, warm from the previous call (from the state's point
where the points offer ``restore``); None for a model where none is reached."""


@dataclass
class Course:
    """What one model's fit has been through, over every stage and every fit it was continued from: ``open``, which stages
    ended without meeting their criterion, and why; by their names, the penalty weights for which a plan had a value of V
    at a finite place (``tried``) and those whose planned release was taken back (``refused``), which the outer loop writes as it goes, so
    a loop that raises leaves them; and ``fell``, the most a stage ended below an earlier place of its own
    (``OuterFit.fell``). A plan tries a weight at infinity at the middle of its range only (``_maximize_evidence``), so a
    weight tried in vain can still have an optimum. On another lattice a weight is another weight, not tried yet."""

    open: list[str] = field(default_factory=list)
    tried: set[str] = field(default_factory=set)
    refused: set[str] = field(default_factory=set)
    fell: float = 0.0


@dataclass(frozen=True)
class OuterFit:
    """One model's certified empirical Bayes.

    ``remaining_gain`` is what the last check still found, in nats: the gain V's local model predicts from the last
    state to the weights' maximum, the weights' remaining stationarity gain beyond it, and that prediction's measured
    error (``fit_hyperparameters``); it is at most the tolerance. ``newton_decrement`` is x's own decrement at the
    last state, 1/2 g'(B + S)^-1 g. ``prediction_move`` is the posterior-mean move of the certifying step in q's
    posterior metric, against ``prediction_tolerance`` = 1 / K = 2 tolerance, i.e. KL(q || q') = move / 2 <= 1 / (2K)
    nats (K = 1 / (2 tolerance) draws; in evidence units, as every other certificate, so it stays defined where p_eff
    collapses). A certified fit's ``hyperparameters`` are that step's, from the last state: its own V and curvature
    are not formed (they would cost another curvature solve), so the terms above are the state's, V at the step is its
    local model's to within the model's measured error, and q there is within that KL of the state's. ``iterations``
    counts accepted steps, ``halvings`` the trials refused (by the test, or for having no fixed point), and
    ``unresolved`` those of them that had no fixed point at all, so a loop that keeps refusing near its answer is
    visible in the certificate.

    ``fixed_point_term_measured`` is False while the decisions charge the fixed points' own error along the steps as
    zero (the oracles' perturbation probes are not wired yet); callers treat such a fit as uncertified
    even where ``certified`` holds.
    """

    hyperparameters: MixtureHyperparameters
    step: HyperStep
    newton_decrement: float
    remaining_gain: float
    prediction_move: float
    prediction_tolerance: float
    iterations: int
    halvings: int
    unresolved: int
    # The remaining gain at every outer evaluation, in order: the outer rate.
    history: tuple[float, ...]
    # False when the loop stopped at double precision without certifying (``remaining_gain`` over the tolerance, or the
    # prediction move unchecked): an honest fit, which callers count and report as uncertified, never as certified.
    certified: bool = True
    fixed_point_term_measured: bool = False
    # Why an uncertified fit ended where its own record does not say (the no-progress budget, ``EB_STALL_TRIALS``):
    # a line for its certificate's refusals; empty otherwise.
    refusal: str = ""
    # How far, in nats, the loop's last certified state lies below an earlier one, both on this prior: that one's V less its
    # error, less this one's V and its error. 0 where the errors cover the difference, or no V can be compared (none at the
    # end, or fixed points without ``FixedPoint.evidence_offset``).
    fell: float = 0.0
    # V at the loop's last state and that value's error, in the units that compare fixed points; NaN where it has none.
    evidence: float = np.nan
    evidence_error: float = np.nan


@dataclass(frozen=True)
class _NewtonB:
    """The evidence's quadratic model at x with fixed weights, in the weights' restricted coordinates: the
    fixed-cavity gradient g (the evidence's own at a fixed point) and B + S's spectrum."""

    view: ScaleMixturePrior
    allowed: F64Array
    log_smoothing: F64Array
    origin: F64Array
    gradient: F64Array
    total: F64Array
    eigenvectors: F64Array
    eigenvalues: F64Array
    definite: bool
    decrement: float
    # The rounding of the penalized objective at x with the cavities held.
    rounding: float = 0.0


def _penalized_gradient(prior: ScaleMixturePrior, weights: F64Array, coefficients: F64Array, cavity: Cavity, working_bytes: int) -> F64Array:
    """The fixed-cavity gradient of the penalized objective in x: at a fixed point, the evidence's."""
    objective = _data_objective(prior, coefficients, cavity, working_bytes, hessian_too=False)
    return _penalized(prior, objective, weights, _penalty_matrix(prior, weights), cavity, working_bytes, coefficients)[1]


@part("inner")
def _newton_b(
    prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array, point: FixedPoint, correction: CurvatureCorrection, working_bytes: int
) -> _NewtonB:
    """The quadratic model of the evidence at x with the weights ``log_smoothing`` (edges included): g, and the
    total curvature B + S, never the fixed-cavity one. ``decrement`` is 1/2 g'(B + S)^-1 g where B + S is positive
    definite (a strict maximum's certificate), and infinite elsewhere (a point that is not a maximum certifies
    nothing, however small g is)."""
    infinite = frozenset(int(position) for position in np.flatnonzero(log_smoothing == np.inf))
    view, allowed = _restricted_prior(prior, infinite)
    weights = log_smoothing[np.isfinite(log_smoothing)]
    origin = allowed.T @ coefficients
    objective = _data_objective(view, origin, point.cavity, working_bytes)
    value, gradient, hessian, _term = _penalized(view, objective, weights, _penalty_matrix(view, weights), point.cavity, working_bytes, origin)
    # At the fixed point the correction makes A + S exactly B + S.
    total = -hessian + correction.on(view.coefficient_map)
    total = 0.5 * (total + total.T)
    rounding = objective.rounding + _EPSILON * abs(value)
    narrowing = _split_null(view, origin, total)[1]
    beyond = _gain_beyond(view, weights, origin, narrowing, value, rounding, np.inf, point.cavity, working_bytes)
    if narrowing.shape[1]:
        # No step goes along a direction on which the evidence is at its limit: it has no gradient there and the largest curvature. What
        # is left along it is counted whole.
        others = np.eye(total.shape[0]) - narrowing @ narrowing.T
        gradient = others @ gradient
        total = others @ total @ others + float(np.linalg.norm(total)) * (narrowing @ narrowing.T)
    eigenvalues, eigenvectors = np.linalg.eigh(total)
    definite = bool(eigenvalues[0] > 0.0)
    components = eigenvectors.T @ gradient
    return _NewtonB(
        view=view, allowed=allowed, log_smoothing=log_smoothing, origin=origin, gradient=gradient, total=total, eigenvectors=eigenvectors,
        eigenvalues=eigenvalues, definite=definite, rounding=rounding,
        decrement=0.5 * float(np.sum(components * components / eigenvalues)) + beyond if definite else np.inf,
    )


def _same_point(first: MixtureHyperparameters, second: MixtureHyperparameters) -> bool:
    """Whether two outer states are one to double precision's resolution: the same edges, and x and the finite weights
    within half precision of their size (the resolution every step test of the outer loop reads x at)."""
    first_weights, second_weights = np.asarray(first.log_smoothing, dtype=np.float64), np.asarray(second.log_smoothing, dtype=np.float64)
    if not np.array_equal(np.isfinite(first_weights), np.isfinite(second_weights)) or not np.array_equal(
        first_weights[~np.isfinite(first_weights)], second_weights[~np.isfinite(second_weights)]
    ):
        return False
    finite = np.isfinite(first_weights)
    for one, other in ((first.coefficients, second.coefficients), (first_weights[finite], second_weights[finite])):
        if one.size and float(np.max(np.abs(one - other))) > _HALF_PRECISION * (1.0 + float(np.max(np.abs(one)))):
            return False
    return True


def _trial(newton: _NewtonB, step: F64Array) -> MixtureHyperparameters:
    return MixtureHyperparameters(coefficients=newton.allowed @ (newton.origin + step), log_smoothing=newton.log_smoothing)


def _proposal(newton: _NewtonB, radius: float) -> F64Array:
    """The step: the maximizer of the quadratic model inside ``radius`` (More and Sorensen): Newton's (B + S)^-1 g
    where B + S is positive definite and that step fits, the boundary maximizer otherwise, which follows B + S's
    negative curvature out of a saddle. The radius binds the definite case too: Newton's step divides each
    direction's gradient by its own curvature, and on a direction the data barely curve (the log-normal family at
    the lambda = infinity edge, curvature 3e-5 against a gradient of 0.02 on the mean-field test problem) it is
    hundreds of units long, which the acceptance test cannot refuse: it lands where the density has collapsed onto
    one lattice node, every derivative is at rounding, and the vanished gradient reads as a maximum."""
    return _trust_region_step(newton.total, newton.gradient, radius, spectrum=(newton.eigenvalues, newton.eigenvectors))


@part("inner")
def _inner_step(newton: _NewtonB, radius: float, rises: Callable[[F64Array], bool]) -> tuple[float, F64Array]:
    """The step inside ``radius``, halved until E - P is expected to rise along it (``rises``), and its radius. The quadratic reaches too far where
    the data barely curve, and a fixed point at an absurd prior takes minutes. What is expected has the gradient at x, so a short enough step rises."""
    resolution = _HALF_PRECISION * (1.0 + float(np.max(np.abs(newton.origin))))
    while True:
        proposal = _proposal(newton, radius)
        length = float(np.linalg.norm(proposal))
        if not (np.isfinite(length) and length > resolution) or rises(proposal):
            return radius, proposal
        radius = 0.5 * length


def _predicted_gain(newton: _NewtonB, proposal: F64Array) -> float:
    """The quadratic model's gain along ``proposal``, g's - s'(B + S)s / 2: the trust-region ratio's denominator. It is
    finite where B + S is indefinite, as the Newton decrement there is not (a trust step on |B + S| predicts a positive
    gain wherever g is not zero)."""
    return float(newton.gradient @ proposal) - 0.5 * float(proposal @ newton.total @ proposal)


def _ratio_defined(realized: float, predicted: float) -> bool:
    """Whether the trust-region ratio of the ``realized`` gain to the ``predicted`` one is defined and positive: both
    gains finite and positive, and their quotient finite. Two finite gains can still give an infinite ratio, as a
    prediction of 1e-320 against a realized 1e-3 does."""
    return bool(np.isfinite(realized) and realized > 0.0 and np.isfinite(predicted) and predicted > 0.0 and np.isfinite(realized / predicted))


def _next_radius(newton: _NewtonB, proposal: F64Array, radius: float, length: float, realized: float, resolution: float) -> float:
    """The trust radius after an accepted inner step of ``length`` inside ``radius``, from the model's measured
    agreement along it (the trust-region update; Nocedal and Wright, Numerical Optimization, 2nd ed., Section 4.1, its
    thresholds replaced by the measured error). A step that stopped short of the radius (Newton's, fitting) keeps it.
    One that reached it: the model predicted m = g's - s'(B + S)s / 2 and the gain realized was G, so the model's
    relative error there is e = |1 - G / m|, known no better than the realized gain's own resolution (e >= resolution
    / m). The model is the quadratic Taylor model, whose remainder is cubic in the length, so its relative error grows
    linearly with the length, e L' / L at L'; the realized gain m(L') (1 - e L' / L), with m(L') growing linearly in
    L' on the boundary of the trust region, is largest at L' = L / (2 e). So the radius goes to L / (2 e) where that is
    past doubling (the polish on bench-sim chr22 [sim] spent four fixed points doubling from the Cauchy radius 4 to 32
    before Newton's step fitted), and doubles otherwise, as an accepted step always did: shrinking the radius after an
    accepted step left three certificate tests uncertified. A measured error of one half or more (the model
    mispredicted the step by half, or the realized gain fell) supports no longer step, L / (2 e) <= L, so the radius
    holds. Where the ratio of the realized gain to the predicted one is undefined (either gain not finite, or a
    prediction of no gain) the radius holds too: it grows only after a step whose ratio is finite and good (the caller
    refuses such a step before it gets here, and keeps the radius after a step that measured no gain of V,
    ``fit_hyperparameters``). Doubling there let a walk with no certified value at either end take its radius from
    0.332 to 130 in six accepted steps of "decrement inf indefinite, gain nan", and the next trial's dual solve needed
    25,018 columns, which no device held [real, aou-m3f-y1 hyperlipidemia]. The extrapolation needs the error measured:
    where the model's deviation from the realized gain is within the gain's resolution, the cubic term is unseen and
    L / (2 e) at e = resolution / m is no bound (the mode objective's gain is resolved to rounding, so that radius was
    some 1e13 L, and the next Newton step on the weak directions ran thousands of units and the fit never
    ended), so the radius doubles."""
    if length < radius * (1.0 - _HALF_PRECISION):
        return radius
    predicted = _predicted_gain(newton, proposal)
    if not (np.isfinite(realized) and np.isfinite(resolution) and np.isfinite(predicted) and predicted > 0.0):
        return radius
    deviation = abs(1.0 - realized / predicted)
    error = max(deviation, resolution / predicted)
    if not error < 0.5:
        return radius
    return max(2.0 * radius, radius / (2.0 * deviation)) if deviation * predicted > resolution else 2.0 * radius


def _penalized_evidence(view: ScaleMixturePrior, weights: F64Array, coefficients: F64Array, point: FixedPoint, working_bytes: int) -> float:
    """E - P at ``coefficients`` (in ``view``, at log ``weights`` below infinity) and their fixed point; NaN where the oracle
    gives E no value."""
    if not np.isfinite(point.evidence_offset):
        return np.nan
    value = _data_value(view, coefficients, point.cavity, working_bytes) + float(point.evidence_offset)
    return value - _penalty_value(view, weights, coefficients)[0]


def _entering_weights(start: MixtureHyperparameters, trial: MixtureHyperparameters) -> F64Array:
    """The log weights at which a trial from a place without V is compared with that place: the trial's, the start's own where the trial's
    is infinite (x has no roughness left there), and none where both are."""
    own = np.where(start.log_smoothing < np.inf, start.log_smoothing, -np.inf)
    return np.where(trial.log_smoothing < np.inf, trial.log_smoothing, own)


def _entering_gain(
    prior: ScaleMixturePrior, start: MixtureHyperparameters, trial: MixtureHyperparameters, cavity: Cavity, correction: CurvatureCorrection, working_bytes: int,
) -> tuple[float, float]:
    """What the plan's model expects of such a trial, the start's cavities held: the rise of F - P, and -1/2 s'Cs for the cavities'
    response. The second is a quadratic and grows with the distance, whether the response does or not."""
    weights = _entering_weights(start, trial)
    before, after = (
        _data_value(prior, end.coefficients, cavity, working_bytes) - _penalty_value(prior, weights, end.coefficients)[0] for end in (start, trial)
    )
    along = (prior.coefficient_map @ (trial.coefficients - start.coefficients))[:, None]
    return after - before, -0.5 * float(correction.on(along)[0, 0])


def _expected_rise(prior: ScaleMixturePrior, start: MixtureHyperparameters, point: FixedPoint, trial: MixtureHyperparameters) -> float:
    """How far E - P is expected to rise from ``start``, solved as ``point``, to ``trial`` before that is solved, with the same weights in P
    (``_entering_weights``). Without bound where the oracle can't tell."""
    if point.rise is None:
        return np.inf
    weights = _entering_weights(start, trial)
    before, after = (_penalty_value(prior, weights, end.coefficients)[0] for end in (start, trial))
    return point.rise(trial) - (after - before)


def _enters_lower(
    prior: ScaleMixturePrior, start: MixtureHyperparameters, start_point: FixedPoint, trial: MixtureHyperparameters, trial_point: FixedPoint,
    working_bytes: int, tolerance: float,
) -> bool:
    """Whether the start stands above the trial in E - P with the same weights in P (``_entering_weights``). False where E has no value.
    A trial at finite weights was placed as the maximum there, so its basin is then the worse one. A right step to infinity can be
    refused too, since V's determinants are not compared: x then climbs from the start, and V judges the next one."""
    weights = _entering_weights(start, trial)
    before, after = (
        _penalized_evidence(prior, weights, end.coefficients, point, working_bytes) for end, point in ((start, start_point), (trial, trial_point))
    )
    return after < before - tolerance


def _inner_step_agreement(start_gradient: F64Array, end_gradient: F64Array, proposal: F64Array) -> tuple[float, float]:
    """Local trapezoid gain for the objective whose gradient defines the inner Newton step.

    This is a trust-region diagnostic, not an evidence-error bound. Inner mode polishing
    optimizes the penalized profile objective; its gradient omits the Laplace determinant
    and directional corrections. Comparing that quadratic prediction with corrected V
    mixes objectives. V's absolute error can also dwarf a valid local step indefinitely.
    Endpoint gradients give the exact gain for a quadratic and a local approximation
    otherwise; final acceptance continues to use the separate corrected objective.
    """
    terms = (np.asarray(start_gradient) + np.asarray(end_gradient)) * np.asarray(proposal) / 2.0
    gain = float(np.sum(terms))
    operations = terms.size + 2
    rounding = operations * np.finfo(np.float64).eps
    scale = float(np.sum((np.abs(start_gradient) + np.abs(end_gradient)) * np.abs(proposal) / 2.0))
    return gain, rounding / (1.0 - rounding) * scale


def _cauchy_radius(newton: _NewtonB) -> float:
    """The outer loop's first trust radius on B + S (``_first_radius``), a step counting as one from half of double precision of x."""
    resolution = _HALF_PRECISION * (1.0 + float(np.max(np.abs(newton.origin))))
    return _first_radius(newton.gradient, (newton.eigenvalues, newton.eigenvectors), resolution, newton.rounding)


@dataclass(frozen=True)
class _State:
    """V's formula at an outer state (x_j, rho_j) and its fixed point, with x_j itself, not re-maximized:
    W_j = E(x_j) - P(x_j) + 1/2 log|S|_+ - 1/2 log|B_j + S|_N + T_j, which V(rho_j) is within ``error`` of
    (x_j's own decrement and its first-order move of the determinant and the corrections, and their rounding:
    ``_evidence``'s and ``_corrected``'s error at x_j). E's value is not needed: ``value`` is W_j with the
    fixed-cavity F_j(x_j) in E's place (the units ``hyper_step``'s V takes at this fixed point), ``rest`` is
    W_j - F_j(x_j), and E's change between two states is the path integral of ``gradient`` (the evidence's
    x-gradient, the fixed-cavity one at a fixed point), corrected by B's change along the step (``fixed_curvature``
    A_j and ``correction`` C_j, in full x). ``decrement`` is x's own Newton decrement delta_j; ``polished`` marks a
    state whose x inner steps have taken to its maximum at rho_j to the certificate's resolution; ``tail`` is the
    remaining gain the inner steps' own geometric contraction bounds where they end (``fit_hyperparameters``:
    a profile that approaches its supremum along a ray, E_inf - c e^{-t/tau}, gives Newton steps of one length
    with gains falling by a fixed ratio r, and its remaining gain is the last gain times r / (1 - r), twice the
    Newton decrement there; zero where the decrement is the bound)."""

    value: float
    rest: float
    gradient: F64Array
    fixed_curvature: F64Array
    correction: CurvatureCorrection
    error: float
    decrement: float
    polished: bool = False
    tail: float = 0.0
    # The fixed point's ``FixedPoint.evidence_offset``: ``value`` + ``offset`` is E's units across fixed points.
    offset: float = np.nan
    # Whether an inner step below x's resolution ended the polish here: no further polish lowers the decrement.
    at_resolution: bool = False


@part("evidence")
def _outer_state(
    prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, point: FixedPoint, correction: CurvatureCorrection, working_bytes: int, tolerance: float
) -> _State | None:
    """``_State`` at ``hyperparameters`` = (x_j, rho_j) and its fixed point, where ``correction`` was solved; None where
    B_j + S has no certified determinant at x_j (x_j is not inside a basin of V's integrand)."""
    data = _data_objective(prior, hyperparameters.coefficients, point.cavity, working_bytes)
    # As in ``hyper_step``: a -inf weight means its range's lower end.
    lowest = np.array([bound[0] for bound in _smoothing_bounds(prior, data)])
    log_smoothing = np.where(hyperparameters.log_smoothing == -np.inf, lowest, hyperparameters.log_smoothing)
    infinite = frozenset(int(position) for position in np.flatnonzero(log_smoothing == np.inf))
    # Restricted first, anchored second: the anchor asks C on the view's own directions (at an all-edge state two per
    # class, not the lattice's K per class), and the correction's lazy solve keeps them for the hyper step's full
    # anchor. The order is exact: z_k is the same in every view, and ``_restricted_prior`` re-anchors a restricted
    # view with the same correction and center.
    view, allowed = _restricted_prior(prior, infinite)
    view = _anchored(view, correction, prior.coefficient_map @ hyperparameters.coefficients, point.cavity, working_bytes)
    weights = log_smoothing[np.isfinite(log_smoothing)]
    place = allowed.T @ hyperparameters.coefficients
    evidence = _evidence(view, weights, place, point.cavity, correction, working_bytes, tolerance, maximize=False)
    corrected = None if evidence is None else _corrected(view, weights, evidence, point.cavity, correction, working_bytes, tolerance)
    if corrected is None:
        # Which test failed: B + S is not finite, or has a direction that is not down, or neither and another term is not resolved.
        total = -_penalized(view, _data_objective(view, place, point.cavity, working_bytes), weights, _penalty_matrix(view, weights), point.cavity, working_bytes, place)[2]
        if np.all(np.isfinite(total)):
            eigenvalues = np.linalg.eigvalsh(total)
            reason = f"B + S has eigenvalues {eigenvalues[0]:.3g} to {eigenvalues[-1]:.3g}, " + (
                "the determinant or the anchor's term is not certified" if evidence is None else "a line integral misses its tolerance"
            )
        else:
            reason = "B + S is not finite"
        log(f"eb state: no certified value at |x| {np.linalg.norm(place):.4g}: {reason}")
        return None
    mapping = prior.coefficient_map
    fixed = -(mapping.T @ data.hessian @ mapping)
    return _State(
        value=corrected.value, rest=corrected.value - data.value, gradient=mapping.T @ data.gradient, fixed_curvature=0.5 * (fixed + fixed.T),
        correction=correction, error=corrected.error, decrement=evidence.inner_decrement, offset=float(point.evidence_offset),
    )


@part("gain")
def _path_gain(prior: ScaleMixturePrior, start: _State, end: _State, move: F64Array) -> tuple[float, float]:
    """(G, eps): V's realized gain from ``start`` to ``end`` over the step ``move`` = x_end - x_start, and its
    resolution. Where a fixed point carries no value of E, E's change is estimated by the trapezoid rule of its path
    integral with its Euler-Maclaurin end correction, (g_start + g_end)'s / 2 + s'(B_end - B_start)s / 12 (exact where E is
    quartic along s), and the end correction's size |s'(B_end - B_start)s| / 12 is charged as the rule's resolution.
    That charge is the next term's size, not a bound on the omitted ones: an E whose end derivatives vanish to
    second order while it rises along s (10t^3 - 15t^4 + 6t^5 on [0, 1]) has estimate 0 and
    charge 0 against a gain of 1. The penalty and the determinant terms change in closed form (the states'
    ``rest``), and eps adds both states' own errors. The fixed points' gradient error along s (their perturbation
    probes) is not charged yet (``OuterFit.fixed_point_term_measured``).

    Where both fixed points carry E's offset (``FixedPoint.evidence_offset``), as the full-data fit's do, the gain is
    exact, (value + offset)_end - (value + offset)_start, with both states' errors as its resolution: no path
    integral, no end correction, and the same E across fixed points."""
    if np.isfinite(start.offset) and np.isfinite(end.offset):
        return (end.value + end.offset) - (start.value + start.offset), start.error + end.error
    if not np.any(move):
        return end.rest - start.rest, start.error + end.error
    along = (prior.coefficient_map @ move)[:, None]

    def curvature(state: _State) -> float:
        return float(move @ state.fixed_curvature @ move) + float(state.correction.on(along)[0, 0])

    end_correction = (curvature(end) - curvature(start)) / 12.0
    gain = 0.5 * float((start.gradient + end.gradient) @ move) + end_correction + end.rest - start.rest
    return gain, abs(end_correction) + start.error + end.error


def _remaining_gain(predicted: float, model_error: float, state: _State, step: HyperStep, tolerance: float) -> float:
    """The gain that may be left at ``state``: ``predicted``, from V there to the end of the weights' search, the model's
    measured error on such a prediction, and what more work can lower. Infinite where that end lies below the state for
    certain: the search began at the state, so it did not end at the maximum of V's model, and a fall bounds no gain."""
    if predicted + state.error + step.evidence_error < -tolerance:
        return np.inf
    return predicted + model_error + state.tail + state.error + step.evidence_error + step.stationarity_gain


def _rises(gain: float, resolution: float, end: _State, tolerance: float) -> bool:
    """Whether a move whose realized gain is ``gain`` with ``resolution`` (``_path_gain``: both states' errors) raises
    V(rho) by more than ``tolerance`` at its lower bound.

    A state's error is two-sided, and its share x's own decrement delta is not: V(rho_end) is the evidence at the
    maximizer of E - P at rho_end, where E - P is at least its value at x_end, so x_end short of that maximizer
    leaves V(rho_end) above W_end by about delta_end, never below. Only the rest of the end's error
    (the determinant's and the corrections' first-order move with x, and the rounding) can put V(rho_end) below
    W_end; the start's whole error bounds how far V(rho_start) lies above W_start. So the lower bound of V's rise is
    the gain less its resolution plus the end's decrement. A joint trial ends at the x the model placed, short of
    its maximum at the trial's own fixed point by a decrement that is most of the trial state's error (up to 0.5 nats
    on the repository's mean-field fixtures): charged as a fall, it refused rises the trial had resolved (3 of the 80
    refused joint trials there), and x was then polished and the step planned and solved again."""
    return gain - resolution + end.decrement > tolerance


def _halved_reach(slope: float, predicted: float, fraction: float) -> float:
    """The largest gain the halvings of a refused joint step (half of ``fraction`` and shorter: the next is tried at
    half, each shorter one only after it) reach under the quadratic q(f) = s f + c f^2 along the segment through the
    state's slope s and the model's gain ``predicted`` for the whole step (c = predicted - s): q at half the fraction,
    or the quadratic's peak where it falls before that, and never below zero. With s twice x's decrement delta (a
    Newton step in x alone) and a prediction delta + g (x's polish and the step's own gain g), the half step reaches
    3 delta / 4 + g / 4, so from an unpolished state, whose error is at least delta, no halving clears that error
    unless g exceeds delta."""
    curvature = predicted - slope
    half = 0.5 * fraction
    reach = max(0.0, slope * half + curvature * half * half)
    if curvature < 0.0 and 0.0 < slope / (2.0 * -curvature) < half:
        reach = max(reach, slope * slope / (4.0 * -curvature))
    return reach


@dataclass(frozen=True)
class _OuterTrial:
    """A pending outer trial: the joint step to ``hyperparameters`` at ``fraction`` of its segment (``newton`` None;
    ``predicted`` the model's gain pi_k for the whole step, ``realized`` the previous, longer halving's realized
    gain), or an inner x step at the state's weights (``newton``, its ``proposal`` and trust ``radius``, and whether
    it ``polishes`` x after a refused joint trial or leaves a saddle). ``remaining`` and ``certifying`` are the
    state's certificate."""

    hyperparameters: MixtureHyperparameters
    step: HyperStep | None
    remaining: float
    certifying: bool
    fraction: float = 1.0
    predicted: float = np.nan
    realized: float = -np.inf
    newton: _NewtonB | None = None
    proposal: F64Array | None = None
    radius: float = np.nan
    polishes: bool = False
    # A joint trial from a state where V's formula has no certified value (x_k outside every basin of its integrand at
    # rho_k): it enters one, accepted where the trial's state is certified and not below x_k (``_enters_lower``).
    enters: bool = False
    # The tolerance the weights were searched to when this trial was planned (``weight_tolerances``).
    weights_tolerance: float = np.nan
    # A halving that moves the step's finite weights by its fraction as well, from rho_k, not at rho-hat: taken once
    # a halving at rho-hat had no certified value (``fit_hyperparameters``).
    blended: bool = False


def _cubic_maximum(low: tuple[float, float, float], high: tuple[float, float, float]) -> tuple[float, float]:
    """Where the cubic through two places' values and slopes, up at ``low`` and down at ``high``, is highest between them, and its value there."""
    width = high[0] - low[0]
    chord = (high[1] - low[1]) / width
    second = (3.0 * chord - 2.0 * low[2] - high[2]) / width
    third = (low[2] + high[2] - 2.0 * chord) / (width * width)
    along = min(low[2] / (np.sqrt(second * second - 3.0 * third * low[2]) - second), width)
    return low[0] + along, low[1] + along * (low[2] + along * (second + along * third))


def _uphill(place: float, lowest: float, highest: float, step: float, tolerance: float) -> Generator[float, tuple[float, float], None]:
    """Search uphill from ``place`` for the maximum of a smooth function on [lowest, highest]: yields each place it asks for and is sent the
    value and the slope there. The caller keeps the highest.

    It goes uphill by ``step``, doubling, until the slope turns, or ends where the range does. Between the last two places it then
    asks for the maximum of the cubic through their values and slopes, or for the middle where the last ask left more than half
    of what was between them. It ends where that cubic promises at most ``tolerance`` and the last ask came out as its own
    cubic said (to ``tolerance`` in either value), or where the slopes leave at most ``tolerance`` between the places. The cubic's
    promise counts only between places less than two of the first ``step`` apart: over more, the whole rise and fall of the evidence
    can lie between two asks beside its flat end. A slope alone ends nothing for the same reason."""
    near, promised = (place, *(yield place)), 2.0 * step
    while True:
        ahead = min(max(near[0] + float(np.copysign(step, near[2])), lowest), highest)
        if near[2] == 0.0 or ahead == near[0]:
            return
        far = (ahead, *(yield ahead))
        if far[2] * near[2] <= 0.0:
            break
        near, step = far, 2.0 * step
    low, high = sorted((near, far))
    as_expected = halve = False
    while low[2] > 0.0 > high[2]:
        width = high[0] - low[0]
        ask, expected = _cubic_maximum(low, high)
        if (as_expected and width < promised and expected - max(low[1], high[1]) <= tolerance) or width * max(low[2], -high[2]) <= tolerance:
            return
        if halve:
            ask, expected = 0.5 * (low[0] + high[0]), np.nan
        asked = (ask, *(yield ask))
        as_expected = abs(asked[1] - expected) <= 2.0 * tolerance
        low, high = (asked, high) if asked[2] > 0.0 else (low, asked)
        # The middle leaves half, to its last digit: that digit doesn't ask for another middle.
        halve = not halve and high[0] - low[0] > 0.5 * width


@dataclass(frozen=True)
class _Highest:
    """Where one model's search of one number found the most: the number, the value there, its hyperparameters and fixed point."""

    place: float
    value: float
    hyperparameters: MixtureHyperparameters
    point: FixedPoint


def _highest(
    prior: ScaleMixturePrior, searches: Sequence[Generator[float, tuple[float, float], None]], trial: Callable[[int, float], MixtureHyperparameters],
    gain: Callable[[int, float, F64Array], tuple[float, float]], fixed_points: FixedPoints, working_bytes: int, label: str,
) -> list[_Highest]:
    """Each model's evidence at its fixed point, searched along one number by its ``_uphill`` of ``searches``: ``trial`` gives a model's
    hyperparameters at a number, and ``gain`` what is added to the evidence there and the sum's slope, from the evidence's fixed-cavity gradient
    (the envelope theorem, as in ``fit_hyperparameters``). The highest value asked for is returned and the oracle left at its fixed point."""
    asked = [next(search) for search in searches]
    highest: list[_Highest | None] = [None] * len(searches)
    solves = [0] * len(searches)
    running = list(range(len(searches)))
    while running:
        trials = [kept.hyperparameters if kept is not None and model not in running else trial(model, asked[model]) for model, kept in enumerate(highest)]
        points = fixed_points(trials)
        for model in list(running):
            point = points[model]
            solves[model] += 1
            if point is not None:
                objective = _data_objective(prior, trials[model].coefficients, point.cavity, working_bytes, hessian_too=False)
                added, slope = gain(model, asked[model], objective.gradient)
                value = objective.value + float(point.evidence_offset) + added
                kept = highest[model]
                if kept is None or value > kept.value:
                    highest[model] = _Highest(asked[model], value, trials[model], point)
                try:
                    asked[model] = searches[model].send((value, slope))
                    continue
                except StopIteration:
                    pass
            kept = highest[model]
            if kept is None:
                raise FloatingPointError("a starting point has no certified fixed point")
            running.remove(model)
            if kept.point.restore is not None:
                kept.point.restore()
            log(f"eb {label}: model {model}: {kept.place:.4g}, evidence {kept.value:.6f}, {solves[model]} fixed points" + (", the last refused" if point is None else ""))
    return [kept for kept in highest if kept is not None]


def _place_moves(prior: ScaleMixturePrior) -> F64Array:
    """d z / d place of a log-normal one spacing of the lattice wide: d eta / d place = t / spacing^2."""
    lattice = prior.log_variance_grid
    pooled = prior.coefficient_map[:, : prior.pooled_size]
    return pooled @ (pooled[: prior.grid_size].T @ (lattice - lattice.mean())) / (lattice[1] - lattice[0]) ** 2


def fit_place(
    prior: ScaleMixturePrior, mean_variances: Sequence[float], fixed_points: FixedPoints, working_bytes: int, tolerance: float
) -> list[MixtureHyperparameters]:
    """Each model's empirical Bayes over one number: the place of a log-normal one lattice spacing wide, which every class has, from
    the place whose mean of e^t is ``mean_variances``' (``initial_hyperparameters``). The oracle is left at the fixed points of what is returned.

    That is one Gaussian prior for every effect as nearly as the lattice holds it: at this width a sum over the nodes doesn't
    depend on where between them the centre lies (to 2 exp(-2 pi^2) of itself), and a narrower one snaps to a node. Every penalty
    weight is at infinity, where nothing is penalized, so V is the evidence at the fixed point. A place at the
    lattice's lower end is no effect. The highest place asked for is returned; it lies within ``tolerance`` of the maximum next to
    the start (``_uphill``), and another maximum is not looked for."""
    return [found.hyperparameters for found in _places(prior, mean_variances, fixed_points, working_bytes, tolerance)]


def _places(
    prior: ScaleMixturePrior, mean_variances: Sequence[float], fixed_points: FixedPoints, working_bytes: int, tolerance: float
) -> list[_Highest]:
    """``fit_place``'s search."""
    lattice, move = prior.log_variance_grid, _place_moves(prior)
    spacing = float(lattice[1] - lattice[0])
    # A log-normal's mean is exp(centre + width^2 / 2).
    centres = np.clip(np.log(mean_variances) - 0.5 * spacing * spacing, lattice[0], lattice[-1])
    return _highest(
        prior, [_uphill(float(centre), float(lattice[0]), float(lattice[-1]), spacing, tolerance) for centre in centres],
        lambda _model, place: log_normal_hyperparameters(prior, place, spacing), lambda _model, _place, gradient: (0.0, float(gradient @ move)),
        fixed_points, working_bytes, "place",
    )


FREQUENCY_SLOPE = (-0.5, 0.15)
"""The Gaussian prior, mean and standard deviation, of the slope of an effect's log prior variance per allele over log Var(genotype). Published
means are -0.38 over 25 traits (Schoech et al. 2019, Nat Commun 10:790) and -0.58 over 44 (Zeng et al. 2021, Nat Commun 12:1164), with .08
between traits, and none of these traits lies near 0: the width holds the methods' difference and the traits'."""
STRUCTURAL_SPREAD = 1.5
"""The standard deviation of the Gaussian prior, centred on 0, of the log ratio of a structural variant's prior effect variance to another
record's. Published ratios lie at 9 in the median of 105 traits and from 6.6 to 61.5 in the 31 where they are significant (Nguyen et al.
2026, a preprint), so 1.5 and up to 2.7 standard deviations from 0; centred on them, traits in which structural variants are nothing special lose accuracy."""


def fit_shift(
    prior: ScaleMixturePrior, mean_variances: Sequence[float], fixed_points: FixedPoints, working_bytes: int, tolerance: float, spread: float
) -> list[float]:
    """Each model's coefficient of the log prior variance on the one annotation of the one-class ``prior``: the maximum of the evidence of one
    variance for every effect and the coefficient's own prior, N(0, ``spread``^2).

    The place is found first, at 0 (``fit_place``). The coefficient is then searched along the line on which the effects' summed variance
    e^place sum_j u_j stays: the data say how large that sum is apart from how it is shared out, so the place is not searched again
    for each coefficient. With d_j the annotation, d place / d coefficient = -sum_j u_j d_j / sum_j u_j there. As with the place, it is the
    maximum next to the start, and another one is not looked for."""
    places = [found.place for found in _places(prior, mean_variances, fixed_points, working_bytes, tolerance)]
    lattice, move, annotation = prior.log_variance_grid, _place_moves(prior), prior.scale_design[:, 0]
    total = float(_log_sum_exp(prior.log_variance_offset, axis=0))

    def shared_out(model: int, shift: float) -> tuple[float, float]:
        """The place at ``shift`` on the line, and its derivative: none where the line leaves the lattice, whose end the place then keeps."""
        log_variances = prior.log_variance_offset + shift * annotation
        summed = float(_log_sum_exp(log_variances, axis=0))
        place = places[model] + (total - summed)
        held = float(np.clip(place, lattice[0], lattice[-1]))
        return held, -float(np.exp(log_variances - summed) @ annotation) if held == place else 0.0

    def trial(model: int, shift: float) -> MixtureHyperparameters:
        started = log_normal_hyperparameters(prior, shared_out(model, shift)[0], float(lattice[1] - lattice[0]))
        started.coefficients[-1] = shift
        return started

    def gain(model: int, shift: float, gradient: F64Array) -> tuple[float, float]:
        along = float(gradient[-1]) + shared_out(model, shift)[1] * float(gradient @ move)
        return -0.5 * (shift / spread) ** 2, along - shift / spread**2

    searches = [_uphill(0.0, -np.inf, np.inf, spread, tolerance) for _place in places]
    return [found.place for found in _highest(prior, searches, trial, gain, fixed_points, working_bytes, "shift")]


@_step_scoped
def fit_hyperparameters(
    prior: ScaleMixturePrior, starts: Sequence[MixtureHyperparameters], fixed_points: FixedPoints, working_bytes: int, tolerance: float,
    courses: Sequence[Course] = (),
) -> list[OuterFit]:
    """Every model's empirical Bayes at its fixed point, run until its remaining gain on the computed V is within
    ``tolerance`` nats (Newton-B, never plain EM), as the ascent of one function: V(rho), the
    Laplace evidence of the weights with its line-integral corrections, with x its inner solve.
    The tolerance is a numerical convergence criterion on that computed V, not a bound on its error
    against the exact evidence (``_line_corrections``).

    At a fixed point x_k the evidence's x-gradient is the fixed-cavity g and its negative Hessian the total
    curvature B = A + C, so its local model there is F_k - 1/2 (x - x_k)'C(x - x_k), which ``hyper_step`` searches
    (``_Anchor``): its V is V's own model at x_k. The fixed-cavity maximizer (the EM step) solves with A + S instead:
    to first order it maps the error e to (I - (A + S)^-1 (B + S)) e, which diverges wherever that pencil has an
    eigenvalue above 2, and where A + S is indefinite the fixed-cavity objective has no maximum near x at all.

    Each outer iteration, at the state (x_k, rho_k) and its fixed point:
    - ``hyper_step`` maximizes the model over the weights, to rho-hat and the model's own maximizer x there; the model
      predicts V to gain pi_k = V_k(rho-hat) - W_k, with W_k V's formula at the state itself (``_outer_state``).
    - The joint trial (rho-hat, x) is solved for its fixed point and its own B, and V's realized gain along the step
      measured (``_path_gain``). It is accepted when that gain less its resolution, with the trial's own decrement
      credited (``_rises``: x short of its maximum leaves V above W, never below), exceeds ``tolerance``: V(rho) then
      rises by more than the fit's resolution at every accepted joint step, so there are at most
      (V* - V(rho_0)) / tolerance of them. A refused joint trial is halved along its segment at rho-hat (where that
      keeps the edges) while each halving raises the realized gain; once a halving at rho-hat has no certified value,
      the later halvings move the finite weights by the same fraction, so they tend to the certified state, not to
      (x_k, rho-hat), and halve while a trial has no certified value or its gain is positive and rising. From a state
      where V's formula has no certified value (x_k outside every basin of its integrand at rho_k, as at an arbitrary
      start) the joint trial enters one: it is accepted where the trial's own state is certified and not below x_k, and
      every accepted joint step lands in a certified state, so only an inner step can leave one (and one from a state
      whose error is mostly x's decrement is refused where it would).
    - Otherwise x takes inner steps at rho_k. An inner step ascends L_rho, not V (a function of the weights alone),
      so L_rho's own values at the fixed points decide wherever they differ by more than ``tolerance``, which each is
      solved to: a rise above the step's start is accepted, a fall below the walk's highest value is refused. Between
      them, and where the oracle gives no value, the trapezoid rule of the gradient's path integral decides. The
      step maximizes the model inside a radius (More and Sorensen), starting at the Cauchy step's length on |B + S|,
      ``_cauchy_radius``; a refused one halves, and one along which the evidence isn't expected to rise is halved before its
      fixed point is solved (``_inner_step``).
      After a refused joint trial they polish x at rho_k until a step halves to double precision, and the state is
      planned once more; where ``hyper_step`` finds no certified maximum (a saddle), one accepted inner step leads to
      a new plan.
    A model is certified when its state is inside a basin, the predicted gain plus the weights' remaining stationarity
    gain and the prediction's measured error (the model's realized remainder at its last whole joint trial and both
    values' own errors) is at most ``tolerance``, and the joint trial then moves q's mean by at most 1 / K in q's
    posterior metric, KL(q || q') <= 1 / (2K) nats (the certificate includes the prediction change; in
    evidence units), at the trial's own fixed point. With K = 1 / (2 tolerance)
    posterior draws that is the scorer's own Monte Carlo resolution. A trial that fails
    the check is taken as an ordinary joint trial. Where the weights' stationarity bound is what stops the
    certificate, it is tightened to the share the rest leaves it (``HyperStep.tighten``). A polished state whose
    joint trial is refused again, or an inner step that halves to double precision at a saddle's weights with an
    evaluated step, is returned uncertified with its measured remaining gain.

    On return the oracle's state is each model's returned fixed point (it is solved there once more where the last
    trial was elsewhere). ``courses`` (one per model) take what the plans tried and what was taken back.
    """
    count = len(starts)
    courses = courses or [Course() for _model in range(count)]
    names = [block.name for block in prior.smoothing_blocks]
    # The highest V each model has certified, less its error, in units that compare fixed points.
    heights = [-np.inf] * count
    hyperparameters = list(starts)
    points = list(fixed_points(hyperparameters))
    if any(point is None for point in points):
        raise FloatingPointError("a starting point has no certified fixed point")

    def solve_state(trial: MixtureHyperparameters, point: FixedPoint) -> tuple[CurvatureCorrection, _State | None]:
        correction = curvature_correction(prior, trial.coefficients, point.cavity, point.curvature, working_bytes, tolerance, point.coupling)
        state = _outer_state(prior, trial, point, correction, working_bytes, tolerance)
        if state is not None and not (np.isfinite(state.value) and np.isfinite(state.error)):
            state = None
        return correction, state

    try:
        solved = [solve_state(start, point) for start, point in zip(hyperparameters, points)]
    except NoResponse as error:
        raise FloatingPointError(f"a starting point's fixed point has no response: {error}") from error
    corrections = [correction for correction, _state in solved]
    states = [state for _correction, state in solved]
    # The lists own the current states; the construction temporary must not keep the first corrections and their
    # posteriors alive for the entire fit after those lists move to later fixed points.
    del solved
    fits: list[OuterFit | None] = [None] * count
    pending: list[_OuterTrial | None] = [None] * count
    radii: list[float | None] = [None] * count
    # The last accepted inner step's state and the highest E - P its walk reached: it holds only while the state stands.
    peaks: list[tuple[MixtureHyperparameters | None, float]] = [(None, np.nan)] * count
    iterations, halvings, unresolved = [0] * count, [0] * count, [0] * count
    # |G - pi| at the model's last whole joint trial: the local model's measured error (unknown before the first).
    remainders = [np.inf] * count
    # A release (the step frees an edge weight) is taken as its weights' move first, at x_k and its fixed point
    # (the fixed point does not depend on the weights), and x then follows by inner steps at the freed weights; the
    # joint step stands where x's certified V at the freed weights, once polished, is above the state's it left by
    # more than the tolerance and both errors (``_rises``). ``anchors`` holds that state (and the step's predicted gain) until
    # then, and ``refused_releases`` the blocks a model was returned from, which its next hyper steps hold at their
    # edge (``hyper_step``'s ``held_edges``): the interior there was measured at its own fixed point and lost.
    anchors: list[tuple[MixtureHyperparameters, FixedPoint, CurvatureCorrection, _State, float] | None] = [None] * count
    # What each model's last plan was made from (``plan``: a plan made twice from one state ends the fit).
    planned_at: list[tuple[F64Array, F64Array, bool, frozenset[int], frozenset[int]] | None] = [None] * count
    refused_releases: list[set[frozenset[int]]] = [set() for _model in range(count)]
    # The blocks a model's hyper step moved to their edge and the joint trial refused at its own fixed point: its
    # next hyper steps keep them finite (``hyper_step``'s ``held_finite``).
    refused_edges: list[set[int]] = [set() for _model in range(count)]
    # The gain promised by refused moves of a weight from or to its edge that had no certified value to judge them by.
    # Later plans hold those blocks, so their gain no longer contains it, and nothing has shown that it is not there.
    # A promise is for all its step moved, and a later plan may still gain a part of it elsewhere: the sum can then count
    # that part twice, which can only refuse a certificate.
    unjudged = [0.0] * count
    # Each model's last evaluated hyper step: the certificate an uncertified return at the family's boundary reports.
    last_steps: list[HyperStep | None] = [None] * count
    # The realized gains of each model's consecutive accepted inner steps at its current weights (``_State.tail``).
    inner_gains: list[list[float]] = [[] for _model in range(count)]
    # A provisional release has its own polish; a refused release restores the anchor's gain history.
    anchor_gains: list[list[float]] = [[] for _model in range(count)]
    # Whether the model's last whole joint trial had no certified state: no fixed point, or none certified at it.
    whole_uncertifiable: list[bool] = [False] * count

    def tail_of(model: int) -> float:
        """The remaining gain the last two inner gains' contraction bounds: g r / (1 - r) with r their ratio, where
        two gains are measured and the ratio is below one (the geometric tail of a profile approaching its
        supremum along a ray); infinite where the gains do not contract, zero where none is measured yet."""
        gains = inner_gains[model]
        if len(gains) < 2:
            return 0.0
        previous, last = gains[-2], gains[-1]
        if last <= 0.0:
            return 0.0
        if previous <= 0.0:
            return np.inf
        rate = last / previous
        return last * rate / (1.0 - rate) if rate < 1.0 else np.inf
    # The tolerance each model's weights are searched to: the fit's, until a decision finds their remaining gain is what
    # stops the certificate and their bound cannot be tightened to the share the rest leaves (``decide``).
    weight_tolerances = [tolerance] * count
    # The decrement each model's x is polished to: the fit's tolerance, until a decision finds the state's own error
    # (whose floor is x's decrement there) is what stops the certificate and no re-certification lowers it to the
    # share the rest leaves (``decide``): x then polishes further, to that share.
    polish_tolerances = [tolerance] * count
    # Whether the oracle's last solve for the model was elsewhere than the point it returns.
    displaced = [False] * count
    histories: list[list[float]] = [[] for _model in range(count)]
    # The trials each model has taken since its last certified rise of V (a step accepted into a certified state): its
    # no-progress budget (``EB_STALL_TRIALS``).
    stalled = [0] * count
    # V at the polished place it last rose to for certain, that value's error, and the polished places planned from since.
    # An accepted step only shows that x's objective rose: V can fall again on the way to the next polished place, or
    # not move at all, and a search that takes such a step after every refused trial would never use up its trials.
    risen: list[tuple[float, float, int]] = [(-np.inf, 0.0, 0)] * count
    # The certified state a polish left where x's decrement was within half its error. A walk that finds no basin
    # again ends there, as a stalled release ends at its anchor, rather than returning the uncertified departure.
    departures: list[tuple | None] = [None] * count

    def progressed(model: int) -> None:
        stalled[model] = 0
        departures[model] = None

    def segment_reach(model: int, segment: F64Array, fraction: float, gain: float) -> float:
        """The largest gain any shorter fraction of a refused joint step can reach, under the quadratic model of the
        gain along the segment through the state's slope (the B-model's gradient at rho_k along it) and the realized
        gain at ``fraction``: infinite where the realized gain is unmeasured, the measured gain where the segment is
        no ascent at the state or the model still rises at ``fraction``, and s^2 / (4 |c|) where the model has
        peaked before it. A halving sequence whose gains are negative and rising toward zero as the fraction shrinks
        halved thirty-one times from an unpolished state on ENSG00000285707.1 [real] (a fixed point and an outer
        state each, 31 of its 75 s) before the fraction fell below x's resolution, and x polished only then. The
        caller compares the reach less the state's own error with the tolerance: a trial's resolution is at least
        that error, so below it no halving can be accepted."""
        if not np.isfinite(gain):
            return np.inf
        newton = _newton_b(prior, hyperparameters[model].log_smoothing, hyperparameters[model].coefficients, points[model], corrections[model], working_bytes)
        slope = float(newton.gradient @ (newton.allowed.T @ segment))
        if slope <= 0.0:
            # No ascent at the state along the segment: a positive gain here is past what the model reads, so the
            # bound is that gain itself (a shorter fraction climbs no higher on a segment that starts downhill).
            return max(gain, 0.0)
        # gain = slope f + c f^2. With c >= 0 the model rises with f (a longer fraction was refused for another
        # reason): the bound is the gain measured. With c < 0 it peaks at f* = slope / (2 |c|): a shorter fraction
        # reaches at most the gain at f where f <= f*, else slope^2 / (4 |c|) (on ENSG00000254709.8's chunk of the
        # 500-gene run [real] eight fits halved for two hours each with positive gains of 0.002 against a resolution
        # of 0.014, which no fraction can exceed).
        curvature = (gain - slope * fraction) / (fraction * fraction)
        if curvature >= 0.0 or fraction <= slope / (2.0 * -curvature):
            return max(gain, 0.0)
        return slope * slope / (4.0 * -curvature)

    def unmeasured_reach(model: int, segment: F64Array, fraction: float, predicted: float) -> float:
        """``_halved_reach`` at the state's slope along the segment (``segment_reach``'s): where a refused joint trial
        from an unpolished state has no measured gain (no fixed point, or no certified value at its end), the largest
        gain its halvings can reach under the model's own quadratic, through that slope and the gain the model
        predicted for the whole step. ``segment_reach`` reads an unmeasured gain as unbounded, so every such trial
        halved; from an unpolished state a halving is refused unless its gain clears the state's error, x's decrement
        there, of which a half step recovers only part. On LDL's whole-genome fit [real, aou-wl1 snv_indel] the whole
        step from a state of error 3.75 (its decrement) predicted 4.964 and had no certified value; its half step
        realized 3.684 and was refused on that error, 31 of the fit's minutes in one fixed point and its curvature,
        after which x polished as it does here at once."""
        newton = _newton_b(prior, hyperparameters[model].log_smoothing, hyperparameters[model].coefficients, points[model], corrections[model], working_bytes)
        return _halved_reach(float(newton.gradient @ (newton.allowed.T @ segment)), predicted, fraction)

    def refuse_release(model: int, freed: MixtureHyperparameters, promised: float) -> None:
        """The model returns to the state its release left, and these blocks are not freed again; ``promised`` is the
        gain that nothing judged (``unjudged``)."""
        anchor = anchors[model]
        assert anchor is not None
        blocks = frozenset(int(position) for position in np.flatnonzero(np.isfinite(freed.log_smoothing) & ~np.isfinite(anchor[0].log_smoothing)))
        refused_releases[model].add(blocks)
        courses[model].refused.update(names[position] for position in blocks)
        unjudged[model] += max(promised, 0.0)
        hyperparameters[model], points[model], corrections[model], states[model] = anchor[:4]
        anchors[model], radii[model], displaced[model] = None, None, True
        inner_gains[model] = anchor_gains[model]

    def settle_release(model: int) -> None:
        """x polished at the freed weights: the release stands where its certified V is above the state's it left by
        more than the tolerance and both errors (``_rises``; its realized gain measured against the step's prediction);
        otherwise the model returns to that state and this release is not planned again."""
        anchor = anchors[model]
        assert anchor is not None
        departures[model] = None
        anchor_state, predicted = anchor[3:]
        polished_state = states[model]
        if polished_state is None:
            realized, resolution = -np.inf, np.inf
        elif np.isfinite(polished_state.offset) and np.isfinite(anchor_state.offset):
            # E across the two fixed points (``FixedPoint.evidence_offset``).
            realized = (polished_state.value + polished_state.offset) - (anchor_state.value + anchor_state.offset)
            resolution = polished_state.error + anchor_state.error
        else:
            realized = polished_state.value - anchor_state.value
            resolution = polished_state.error + anchor_state.error
        remainders[model] = abs(realized - predicted) if np.isfinite(realized) else np.inf
        if polished_state is not None and _rises(realized, resolution, polished_state, tolerance):
            anchors[model], states[model] = None, replace(polished_state, polished=True)
            progressed(model)
            return
        refuse_release(model, hyperparameters[model], predicted if polished_state is None else 0.0)

    def end_walk(model: int, step: HyperStep | None, newton_decrement: float, reason: str) -> None:
        """The model ends uncertified with its refusal, at the state a provisional walk left where it has one.
        The oracle is restored there on return, as at the no-progress budget's ending."""
        departure = departures[model]
        if departure is not None:
            hyperparameters[model], points[model], corrections[model], states[model], inner_gains[model] = departure
            departures[model], displaced[model] = None, True
        anchor = anchors[model]
        if anchor is not None:
            hyperparameters[model], points[model], corrections[model], states[model] = anchor[:4]
            anchors[model], displaced[model] = None, True
        reported = step if step is not None else last_steps[model]
        if reported is None:
            reported = HyperStep(
                hyperparameters=hyperparameters[model], evidence=np.nan, smoothing_gradient=np.inf, stationarity_steps=np.zeros(0),
                stationarity_errors=np.zeros(0), stationarity_gain=np.inf,
            )
        uncertified(model, _OuterTrial(hyperparameters[model], reported, np.inf, False), reported, newton_decrement, reason)

    def rises_along(model: int, newton: _NewtonB) -> Callable[[F64Array], bool]:
        # A fall that two solved points could not tell apart is none: the last steps before a maximum gain less than that.
        least = -max(tolerance, newton.rounding)
        return lambda proposal: _expected_rise(prior, hyperparameters[model], points[model], _trial(newton, proposal)) >= least

    def placed(model: int, entry: _OuterTrial) -> _OuterTrial:
        """A plan's trial, its x moved from the one it leaves only as far as E - P is expected to rise at the trial's weights, each time half as far.
        The weights stay: their maximum over x stands no lower than the x left, and x climbs to it."""
        start, target = hyperparameters[model], entry.hyperparameters
        allowed = _restricted_prior(prior, frozenset(np.flatnonzero(target.log_smoothing == np.inf).tolist()))[1]
        left = allowed @ (allowed.T @ start.coefficients)
        move, share, trial = target.coefficients - left, 1.0, target
        resolution = _HALF_PRECISION * (1.0 + float(np.max(np.abs(left))))
        while share * float(np.linalg.norm(move)) > resolution and not _expected_rise(prior, start, points[model], trial) >= -tolerance:
            share *= 0.5
            trial = replace(target, coefficients=left + share * move)
        if share == 1.0:
            return entry
        log(f"eb outer: model {model} trial's x moved {share:.3g} of its way, where the evidence is expected to rise")
        return replace(entry, hyperparameters=trial, fraction=share * entry.fraction, certifying=False)

    def inner(model: int, step: HyperStep | None, remaining: float, polishes: bool) -> _OuterTrial | None:
        try:
            newton = _newton_b(prior, hyperparameters[model].log_smoothing, hyperparameters[model].coefficients, points[model], corrections[model], working_bytes)
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            end_walk(model, step, np.inf, f"no quadratic model of the evidence at x: {error}")
            return None
        if not all(np.all(np.isfinite(value)) for value in (newton.gradient, newton.eigenvalues, newton.eigenvectors)):
            end_walk(model, step, np.inf, "the quadratic model of the evidence at x is not finite")
            return None
        tail = tail_of(model)
        if polishes and newton.definite and max(newton.decrement, tail) <= polish_tolerances[model] and states[model] is not None:
            # x is at its maximum at rho_k to the certificate's resolution: the model predicts less gain than the
            # tolerance, and so does the inner steps' own contraction (``_State.tail``), so the state is planned
            # once more (a release in flight is settled here). A polish that only ends on a step below x's own
            # resolution walks a flat ray to the family's boundary: on gene 1 [real] the width -> 0 ray, 2.8 units
            # a step with 1e-4 to 1e-7 nats each, until the density collapsed.
            states[model] = replace(states[model], tail=tail)
            if anchors[model] is not None:
                settle_release(model)
            else:
                states[model] = replace(states[model], polished=True)
            return None
        radius = radii[model]
        if radius is None:
            radius = _cauchy_radius(newton)
            radii[model] = radius
        if not radius > 0.0:
            # The Cauchy radius can vanish before the trust step divides by it [real, aou-wt6: ZeroDivisionError].
            end_walk(model, step, newton.decrement, f"trust radius {radius:.3g}, no inner step to take")
            return None
        radius, proposal = _inner_step(newton, radius, rises_along(model, newton))
        radii[model] = radius
        trial = _trial(newton, proposal)
        if not (np.all(np.isfinite(proposal)) and np.all(np.isfinite(trial.coefficients))):
            end_walk(model, step, newton.decrement, f"the inner step at radius {radius:.3g} is not finite")
            return None
        return _OuterTrial(trial, step, remaining, False, newton=newton, proposal=proposal, radius=radius, polishes=polishes)

    def decide(model: int, state: _State, step: HyperStep) -> tuple[_State, HyperStep, float, float]:
        """The certificate at the state and its step: (state, step, predicted, remaining), each resolvable piece
        tightened where they, not the decision's fixed part, stop it.

        remaining = predicted + fixed + S, with fixed the model's measured remainder at its last whole joint trial
        and the gain nothing judged (``unjudged``), and S the resolvable pieces: the polish's remaining tail, the state's
        certified V error, the step's, and the weights' remaining gain. The tail can fall through more inner steps, so it is never treated as fixed. Where
        predicted + fixed < tolerance < remaining, every piece is scaled by theta = M / S, M = tolerance - predicted -
        fixed (no fixed shares): each V is re-certified to theta times its
        error (``_outer_state`` and ``HyperStep.resolve``: more directions integrated exactly) and the weights' bound
        is tightened to theta times their gain (``HyperStep.tighten``), and the certificate is read again. A piece
        that cannot reach its share stays as measured, so a decision fails only on what no resolution removes.

        Both values are taken with one C, solved to tolerance / D in relative error and charged d / D of half the
        tolerance in each, d the free coefficients (``curvature_correction``). Held so, it alone took the whole
        tolerance once every weight was free, and no such fit could certify. So it is solved to the smaller of the
        two shares in the same way (``CurvatureCorrection.tightened``: nothing where it is that accurate already),
        except where x's own decrement is over its share: x polishes first there, and a finer C changes nothing."""
        fixed = remainders[model] + unjudged[model]
        predicted = step.evidence - state.value
        pieces = (state.tail, state.error, step.evidence_error, step.stationarity_gain)
        resolvable = float(sum(pieces))
        remaining = _remaining_gain(predicted, fixed, state, step, tolerance)
        if not (predicted + fixed < tolerance < remaining < np.inf) or not 0.0 < resolvable < np.inf:
            return state, step, predicted, remaining
        theta = (tolerance - predicted - fixed) / resolvable
        if state.tail > 0.0:
            polish_tolerances[model] = min(polish_tolerances[model], theta * state.tail)
        if state.decrement <= theta * state.error:
            corrections[model] = corrections[model].tightened(theta * min(state.error, step.evidence_error) / prior.coefficient_size)
        if state.error > 0.0:
            share = theta * state.error
            resolved_state = _outer_state(prior, hyperparameters[model], points[model], corrections[model], working_bytes, share)
            if resolved_state is not None:
                # Re-certified at the same x: x's polish, its contraction and whether it ended below x's resolution
                # stand (a state that dropped ``at_resolution`` here re-opened its polish at the radius that had just
                # ended below resolution, and plan, re-certification and refusal cycled without end: bench-sim's
                # derived refstate arm, 177 cycles a minute for over an hour).
                state = replace(resolved_state, polished=state.polished, tail=state.tail, at_resolution=state.at_resolution)
            if state.error > share and state.decrement > share:
                # The state's error cannot reach its share by re-certification alone: its floor is x's own decrement
                # there (on ENSG00000254709.8 [real] a polished state's error 0.0029 was its decrement, and the
                # certificate, needing it twice with the step's, stood at 0.0096 against the tolerance 0.0078).
                # x polishes further, to the share (the refused-trial chain below re-opens the polish).
                polish_tolerances[model] = min(polish_tolerances[model], share)
        if step.evidence_error > 0.0 and step.resolve is not None:
            resolved_step = step.resolve(theta * step.evidence_error, corrections[model])
            if resolved_step is not None:
                step = resolved_step
        if step.stationarity_gain > 0.0 and step.tighten is not None:
            share = theta * step.stationarity_gain
            tightened = step.tighten(share)
            if tightened is not None:
                step = tightened
            if step.stationarity_gain > share:
                # The weights' bound cannot be tightened to their share at these weights: the next search moves them
                # further, to the resolution their share asks (a continued search, warm from these weights).
                weight_tolerances[model] = min(weight_tolerances[model], share)
        predicted = step.evidence - state.value
        return state, step, predicted, _remaining_gain(predicted, fixed, state, step, tolerance)

    def plan(model: int) -> _OuterTrial | None:
        state = states[model]
        planned = weight_tolerances[model]
        # Keep the polish's contraction history when planning again at the same state. A new
        # accepted joint state or a provisional release starts a new history below.
        # A release is judged from a polished state (below), so every other state's hyper step holds every edge: its
        # release trials (three maximizations per block at the range's centre) would be discarded. That includes a
        # state with no certified value yet (the fit's first plans, and every plan after a joint trial left the
        # basin): on ENSG00000254709.8 [real] three such plans spent 60 of the fit's 206 s on trials whose one
        # release was undone two states later.
        held = frozenset().union(*refused_releases[model])
        if state is None or not state.polished:
            held = held | frozenset(int(position) for position in np.flatnonzero(hyperparameters[model].log_smoothing == np.inf))
        try:
            step = hyper_step(
                prior, hyperparameters[model], points[model].cavity, corrections[model], working_bytes, planned, held_edges=held,
                held_finite=frozenset(refused_edges[model]), release_provisional=True,
            )
        except np.linalg.LinAlgError as error:
            end_walk(model, None, np.inf, f"no quadratic model of the evidence at the weights: {error}")
            return None
        except FloatingPointError as error:
            # V's model has no certified maximum here (an indefinite iterate): the weights wait, and x leaves the saddle.
            log(f"eb outer: model {model} plan without new weights: {error}")
            step = None
        if step is None:
            histories[model].append(np.inf)
            return inner(model, step, np.inf, False)
        last_steps[model] = step
        courses[model].tried.update(names[position] for position in step.tried)
        if state is None:
            histories[model].append(np.inf)
            start, trial = hyperparameters[model], step.hyperparameters
            rise, response = _entering_gain(prior, start, trial, points[model].cavity, corrections[model], working_bytes)
            log(
                f"eb outer: model {model} trial from a place without V: |x| {np.linalg.norm(start.coefficients):.4g} to {np.linalg.norm(trial.coefficients):.4g}, "
                f"largest log scale {np.max(log_scale(prior, trial.coefficients)):.4g}, expected of F - P {rise:+.4g} and of the cavities' response {response:+.4g}"
            )
            return _OuterTrial(trial, step, np.inf, False, enters=True)
        current = hyperparameters[model]
        if not np.isfinite(remainders[model]) and _same_point(step.hyperparameters, current):
            # A zero-length step: its joint trial would be the state itself, whose realized gain is 0 by definition, so
            # the model's remainder there is |0 - predicted| exactly, with no trial. Waiting for a trial to measure it
            # left an annotated search started at its optimum with no measured remainder, and it returned uncertified
            # ("planned twice from one state") where it had nothing left to gain (bench-sim chr22 000 [sim]). Zero to
            # double precision's resolution of x and the weights, not bit for bit: the hyper step's x comes back
            # through its view's basis (x = K K'x), which moves its last bits, so a search at its optimum never
            # matched and paid a trial, a refusal and a polish for its remainder (bench-real, 8 h genes [real]).
            remainders[model] = abs(step.evidence - state.value)
        state, step, predicted, remaining = decide(model, state, step)
        states[model] = state
        if (
            remaining > tolerance and state.polished and not state.at_resolution
            and max(state.decrement, state.tail) > polish_tolerances[model]
        ):
            # Tightening can ask for more inner work at the same coefficients. Do that before
            # the repeated-plan guard declares the state stuck; keep the convergence target unchanged.
            reopened = inner(model, step, remaining, True)
            if reopened is not None:
                states[model] = replace(states[model], polished=False)
                return reopened
        previous = planned_at[model]
        # With whether x was polished there: a polish before the trial (below) that finds x already at its maximum
        # takes no step and marks the state polished, and the state is planned again with no trial between. That plan
        # is a new one (a polished state's hyper step may free the edges an unpolished one holds, and no trial from it
        # has been refused), not the repeated plan the guard below stops. So is one that holds other blocks, after a
        # release or an edge was refused from here.
        planned_at[model] = (
            hyperparameters[model].coefficients.copy(), np.array(hyperparameters[model].log_smoothing, dtype=np.float64, copy=True), state.polished,
            held, frozenset(refused_edges[model]),
        )
        if (
            remaining > tolerance and previous is not None
            and np.array_equal(previous[0], planned_at[model][0]) and np.array_equal(previous[1], planned_at[model][1])
            and previous[2:] == planned_at[model][2:]
        ):
            # The plan is made from the very state its predecessor was made from: the trial it led to was refused
            # and nothing moved, its pieces cannot be tightened further (``decide``: a piece that cannot reach its
            # share stays as measured), and the next plan would be this one again. On ENSG00000113441.16 snv [real]
            # the state's certified error stood at 0.015 against the tolerance 0.0078 whatever share it was
            # re-certified to, each joint trial from it was refused, and the cycle of plan, trial and refusal
            # (thirty seconds of line integrals each) ran for two hours in the 500-gene run. The fit returns
            # uncertified with the remainder as measured.
            histories[model].append(float(remaining))
            uncertified(model, _OuterTrial(step.hyperparameters, step, remaining, False, predicted=predicted, weights_tolerance=planned), step, state.decrement,
                        "planned twice from one state")
            return None
        if state.polished and np.isfinite(state.offset):
            level, (highest, known, rounds) = state.value + state.offset, risen[model]
            risen[model] = (level, state.error, 0) if level - highest > state.error + known else (highest, known, rounds + 1)
            if remaining > tolerance and risen[model][2] >= EB_STALL_TRIALS:
                histories[model].append(float(remaining))
                uncertified(model, _OuterTrial(step.hyperparameters, step, remaining, False, predicted=predicted, weights_tolerance=planned), step, state.decrement,
                            f"no certain rise of V over {EB_STALL_TRIALS} polished places")
                return None
        histories[model].append(float(remaining))
        released = frozenset(
            int(position) for position in np.flatnonzero(np.isfinite(step.hyperparameters.log_smoothing) & ~np.isfinite(hyperparameters[model].log_smoothing))
        )
        # The weights' gain is read by its parts: a release's is never computed (``hyper_step``), and otherwise an
        # infinite decrement is an indefinite difference curvature, as against a fold or the slopes' error.
        weights = (
            f"weights {step.stationarity_gain:.3g} (a release of blocks {sorted(released)})" if released else
            f"weights {step.stationarity_gain:.3g} (decrement {step.stationarity_decrement:.3g}, fold {step.stationarity_fold:.3g}, "
            f"exact-slope floor {step.stationarity_floor:.3g})"
        )
        log(
            f"eb outer: model {model} plan {len(histories[model])}: predicted gain {predicted:.4g}, remaining {remaining:.4g} "
            f"(state error {state.error:.3g}, step error {step.evidence_error:.3g}, curvature's response {corrections[model].resolution:.2g}, {weights}), "
            f"{iterations[model]} accepted steps, {halvings[model]} halvings so far"
        )
        bounded = np.isfinite(remainders[model]) and predicted + remainders[model] <= state.error + tolerance
        if remaining > tolerance and not state.polished and (bounded or (predicted <= state.error and not state.at_resolution)):
            # The joint trial cannot be accepted from here: its realized gain is at most the prediction plus the model's
            # measured remainder, and acceptance needs it above the state's error and the tolerance (``_rises``), of
            # which this state's error alone takes it all. x is polished first, which lowers that error, and the state is
            # planned again from there (on bench-sim chr22 001 [sim] a trial predicted 2.25 realized 2.28 and was
            # refused on its start's error, 4.28, its two fixed points spent). Where the model's prediction alone is
            # within the state's error, x polishes first too, whatever the remainder: the trial is accepted then only
            # where the model under-predicts the step by more than the tolerance, and a refused trial from an
            # unpolished state polishes x anyway, after a fixed point at the trial and any halvings. An unmeasured
            # remainder (the first plans of a fit) or one measured at an early, longer step could not tell such a
            # trial from one that rises; on the repository's empirical-Bayes test problems (at their own tolerances and
            # at 1/128) 51 of 60 such trials were refused, against 6 of 64 from unpolished states whose prediction
            # cleared the state's error. A state whose polish already ended below x's resolution is not asked again.
            log(f"eb outer: model {model} polishes before its trial: predicted {predicted:.4g} + remainder {remainders[model]:.3g} within the state's error {state.error:.3g}")
            return inner(model, step, remaining, True)
        entry = _OuterTrial(step.hyperparameters, step, remaining, remaining <= tolerance, predicted=predicted, weights_tolerance=planned)
        if not released or entry.certifying:
            return entry
        assert not (released & frozenset().union(*refused_releases[model]))
        if not state.polished:
            # A release is judged against a polished state (x at its maximum at these weights, the model's own
            # account of them reliable there), so x polishes here first; the hyper step from the polished state
            # proposes the release again where it still holds.
            return inner(model, step, remaining, True)
        # The joint step to a freed edge cannot be tested as one move: its x-part is the whole distance from the
        # edge's density to the interior's (|move| 43 on the mean-field test problem), where the path integral's
        # end correction alone is 10 nats, and a halving cannot keep the weights at their edge. So the trial is
        # taken at its own fixed point without a gain test, x is polished there by inner steps (accepted on the
        # model as always), and the polished certified V against the state's here decides the release (``anchors``).
        anchor_gains[model] = inner_gains[model].copy()
        anchors[model] = (hyperparameters[model], points[model], corrections[model], state, predicted)
        return entry

    def uncertified(model: int, entry: _OuterTrial, step: HyperStep, newton_decrement: float, reason: str) -> None:
        if fits[model] is not None:
            pending[model] = None
            return
        tail = ", ".join(f"{value:.4g}" for value in histories[model][-8:])
        log(
            f"eb outer: model {model} returns uncertified ({reason}) after {iterations[model]} accepted steps, {halvings[model]} halvings, "
            f"{unresolved[model]} unresolved; remaining gain {entry.remaining:.4g}, decrement {newton_decrement:.4g}; plans' remaining gains [{tail}]"
        )
        fits[model] = OuterFit(
            hyperparameters=hyperparameters[model], step=step, newton_decrement=newton_decrement, remaining_gain=entry.remaining,
            prediction_move=np.inf, prediction_tolerance=2.0 * tolerance, iterations=iterations[model], halvings=halvings[model],
            unresolved=unresolved[model], history=tuple(histories[model]), certified=False,
            refusal=f"model {model}: its empirical Bayes ended ({reason}); it returns where it stood, uncertified",
        )
        pending[model] = None

    def stall(model: int) -> None:
        """The model's empirical Bayes ends at its last certified state (where a release is in flight, the one it
        left), uncertified, with its remaining gain unmeasured: its no-progress budget is spent."""
        departure = departures[model]
        if departure is not None:
            hyperparameters[model], points[model], corrections[model], states[model], inner_gains[model] = departure
            departures[model], displaced[model] = None, True
        anchor = anchors[model]
        if anchor is not None:
            hyperparameters[model], points[model], corrections[model], states[model] = anchor[:4]
            anchors[model], displaced[model] = None, True
        state = states[model]
        entry = pending[model]
        step = entry.step if entry is not None and entry.step is not None else last_steps[model]
        if step is None:
            step = HyperStep(
                hyperparameters=hyperparameters[model], evidence=np.nan, smoothing_gradient=np.inf, stationarity_steps=np.zeros(0),
                stationarity_errors=np.zeros(0), stationarity_gain=np.inf,
            )
        reason = (
            f"no certified rise of V in {stalled[model]} trials, its no-progress budget (``scale_mixture_ep.EB_STALL_TRIALS``)"
        )
        log(
            f"eb outer: model {model} returns uncertified ({reason}) after {iterations[model]} accepted steps, {halvings[model]} halvings, "
            f"{unresolved[model]} unresolved"
        )
        fits[model] = OuterFit(
            hyperparameters=hyperparameters[model], step=step, newton_decrement=state.decrement if state is not None else np.inf,
            remaining_gain=np.inf, prediction_move=np.inf, prediction_tolerance=2.0 * tolerance, iterations=iterations[model],
            halvings=halvings[model], unresolved=unresolved[model], history=tuple(histories[model]), certified=False,
            refusal=f"model {model}: its empirical Bayes made {reason}; it returns where it stood, uncertified",
        )
        pending[model] = None

    def reached(model: int, trial: MixtureHyperparameters, point: FixedPoint | None) -> tuple:
        """The trial's fixed point with ``solve_state``'s two; no point where it has none, or one without responses, from
        which no step could be planned: either way the trial is refused."""
        if point is not None:
            try:
                return point, *solve_state(trial, point)
            except NoResponse:
                pass
        unresolved[model] += 1
        return None, None, None

    def fell(model: int) -> float:
        state = states[model]
        return 0.0 if state is None or not np.isfinite(state.offset) else max(heights[model] - (state.value + state.offset + state.error), 0.0)

    def warm_from_states() -> None:
        """The oracle back at the states' points (``FixedPoint.restore``), so the next solve is warm from them."""
        for point in points:
            if point is not None and point.restore is not None:
                point.restore()

    while True:
        for model, state in enumerate(states):
            if state is not None and np.isfinite(state.offset):
                heights[model] = max(heights[model], state.value + state.offset - state.error)
        for model in range(count):
            if fits[model] is None and stalled[model] >= EB_STALL_TRIALS:
                stall(model)
        for model in range(count):
            # A plan that only settled its state (x polished where it stood, a release judged) is made again at once: a fixed
            # point solved again there moves the cavity, and the state's V and curvature would be another cavity's.
            allowance = _PASSES_LEFT.set([PLAN_PASSES])
            try:
                while fits[model] is None and pending[model] is None:
                    pending[model] = plan(model)
            except PlanTooLong as error:
                end_walk(model, None, np.inf, str(error))
            finally:
                _PASSES_LEFT.reset(allowance)
            if fits[model] is not None:
                pending[model] = None
        if all(fit is not None for fit in fits):
            if any(displaced):
                warm_from_states()
                points = list(fixed_points(hyperparameters))
            return [
                replace(
                    fit, fell=fell(model), evidence=np.nan if state is None else state.value + state.offset,
                    evidence_error=np.nan if state is None else state.error,
                )
                for model, (fit, state) in enumerate(zip(fits, states)) if fit is not None
            ]
        for model, entry in enumerate(pending):
            if entry is not None and entry.newton is None:
                pending[model] = placed(model, entry)
        trials = [hyperparameters[model] if entry is None else entry.hyperparameters for model, entry in enumerate(pending)]
        warm_from_states()
        trial_points = list(fixed_points(trials))
        for model, entry in enumerate(pending):
            if entry is None:
                # A model that has ended; an oracle that refuses refuses every model at once, and it keeps its point then.
                if trial_points[model] is not None:
                    points[model] = trial_points[model]
                displaced[model] = False
                continue
            trial, trial_point = trials[model], trial_points[model]
            displaced[model] = True
            stalled[model] += 1
            if entry.newton is None and entry.enters:
                # The joint trial from a state outside every basin: accepted where the trial's state is certified and no lower.
                assert entry.step is not None
                trial_state = None
                if trial_point is not None and _enters_lower(
                    prior, hyperparameters[model], points[model], trial, trial_point, working_bytes, tolerance,
                ):
                    log(f"eb outer: model {model} first step refused: the start stands higher at the trial's weights")
                else:
                    trial_point, trial_correction, trial_state = reached(model, trial, trial_point)
                if trial_state is not None:
                    # A new state: its polish starts from its own Cauchy radius, not one grown at the state it left.
                    hyperparameters[model], points[model], corrections[model], states[model] = trial, trial_point, trial_correction, trial_state
                    displaced[model], pending[model], radii[model] = False, None, None
                    inner_gains[model] = []
                    iterations[model] += 1
                    progressed(model)
                    continue
                halvings[model] += 1
                pending[model] = inner(model, entry.step, entry.remaining, False)
                continue
            if entry.newton is None and anchors[model] is not None:
                # A release in flight: the trial stands provisionally at its own fixed point, and x polishes there.
                assert entry.step is not None
                trial_point, trial_correction, trial_state = reached(model, trial, trial_point)
                if trial_point is None:
                    refuse_release(model, trial, entry.predicted)
                    pending[model] = None
                    continue
                hyperparameters[model], points[model], corrections[model], states[model] = trial, trial_point, trial_correction, trial_state
                displaced[model], radii[model] = False, None
                inner_gains[model] = []
                iterations[model] += 1
                pending[model] = inner(model, entry.step, entry.remaining, True)
                continue
            if entry.newton is None:
                # The joint trial.
                state = states[model]
                assert state is not None and entry.step is not None
                if trial_point is not None and entry.certifying and entry.fraction == 1.0:
                    current = points[model]
                    moves = np.atleast_1d(np.asarray(current.precision_norm(trial_point.mean - current.mean), dtype=np.float64))
                    allowed = np.full(moves.shape[0], 2.0 * tolerance)
                    # Reported as the most-used share of a block's budget, in that block's units.
                    with np.errstate(divide="ignore", invalid="ignore"):
                        shares = np.where(allowed > 0.0, moves / allowed, np.where(moves > 0.0, np.inf, 0.0))
                    worst = int(np.argmax(shares))
                    if bool(np.all(moves <= allowed)):
                        # The oracle's state is the trial's certified fixed point: the fit returns the trial, so its
                        # hyperparameters and its fixed point are one model. The certificate covers
                        # the move: V's remaining gain at the state, and q's mean moved by at most 1 / K in its metric.
                        hyperparameters[model], points[model], displaced[model] = trial, trial_point, False
                        fits[model] = OuterFit(
                            hyperparameters=trial, step=entry.step, newton_decrement=state.decrement, remaining_gain=entry.remaining,
                            prediction_move=float(moves[worst]), prediction_tolerance=float(allowed[worst]), iterations=iterations[model],
                            halvings=halvings[model], unresolved=unresolved[model], history=tuple(histories[model]),
                        )
                        pending[model] = None
                        continue
                gain, no_value = -np.inf, False
                previous_remainder = remainders[model]

                def report(outcome: str, trial_state: _State | None = None, resolution: float = np.nan) -> None:
                    log(
                        f"eb outer: model {model} joint trial at fraction {entry.fraction:.4g} of a step{' (x and weights)' if entry.blended else ''} "
                        f"predicted {entry.predicted:.4g}: realized {gain:.4g} "
                        f"(resolution {resolution:.3g}), trial state error {trial_state.error if trial_state is not None else np.inf:.3g}, "
                        f"decrement {trial_state.decrement if trial_state is not None else np.inf:.3g}: {outcome}"
                    )

                trial_point, trial_correction, trial_state = reached(model, trial, trial_point)
                if trial_point is None:
                    # No fixed point at the trial: refused, like a trial the test rejects, and counted. A whole step
                    # without one has no certified value at its end either.
                    if entry.fraction == 1.0:
                        whole_uncertifiable[model] = True
                    report("no fixed point")
                else:
                    if entry.fraction == 1.0:
                        whole_uncertifiable[model] = trial_state is None
                    if trial_state is None:
                        no_value = True
                        report("no certified value")
                    if trial_state is not None:
                        gain, resolution = _path_gain(prior, state, trial_state, trial.coefficients - hyperparameters[model].coefficients)
                        if entry.fraction == 1.0:
                            remainders[model] = abs(gain - entry.predicted)
                        rises = _rises(gain, resolution, trial_state, tolerance)
                        report("accepted" if rises else "refused", trial_state, resolution)
                        if rises:
                            # A new state: its polish starts from its own Cauchy radius (as at an entered trial).
                            hyperparameters[model], points[model], corrections[model], states[model] = trial, trial_point, trial_correction, trial_state
                            displaced[model], pending[model], radii[model] = False, None, None
                            inner_gains[model] = []
                            iterations[model] += 1
                            progressed(model)
                            continue
                        measured = _remaining_gain(entry.predicted, remainders[model] + unjudged[model], state, entry.step, tolerance)
                        if entry.fraction == 1.0 and not entry.certifying and measured <= tolerance:
                            # The plan could not certify only because the model's remainder was unmeasured, and this whole
                            # trial measured it: with it the certificate holds at the state (the predicted gain, the
                            # remainder and every error within the tolerance), and this trial is the one a certifying
                            # plan would take. It is read here, at the trial's own fixed point, in place of a refusal
                            # followed by a polish: from a state whose step predicted no gain, bench-real's refused
                            # trials (realized 1e-7 against a resolution of 0.004) polished x along B + S's negative
                            # curvature for hours [real, bench-finish loso runs, c4d92b29].
                            current = points[model]
                            moves = np.atleast_1d(np.asarray(current.precision_norm(trial_point.mean - current.mean), dtype=np.float64))
                            allowed = np.full(moves.shape[0], 2.0 * tolerance)
                            if bool(np.all(moves <= allowed)):
                                worst = int(np.argmax(np.where(allowed > 0.0, moves / allowed, np.where(moves > 0.0, np.inf, 0.0))))
                                histories[model].append(float(measured))
                                hyperparameters[model], points[model], displaced[model] = trial, trial_point, False
                                fits[model] = OuterFit(
                                    hyperparameters=trial, step=entry.step, newton_decrement=state.decrement, remaining_gain=float(measured),
                                    prediction_move=float(moves[worst]), prediction_tolerance=float(allowed[worst]), iterations=iterations[model],
                                    halvings=halvings[model], unresolved=unresolved[model], history=tuple(histories[model]),
                                )
                                pending[model] = None
                                continue
                        # The remaining gain along the step: the most any fraction up to this one reaches
                        # (``segment_reach``: the quadratic through the state's slope and this fraction's gain peaks before it
                        # where the gain fell, and a measured fall never certifies by itself) or what the plan promises beyond,
                        # which nothing has measured, with the fraction's resolution, the polish's tail, and the step's own
                        # stationarity gain and evidence error (the whole-trial certificate's terms).
                        fraction_remaining = (
                            max(segment_reach(model, entry.step.hyperparameters.coefficients - hyperparameters[model].coefficients, entry.fraction, gain), entry.predicted, 0.0)
                            + unjudged[model] + resolution + state.tail + entry.step.evidence_error + entry.step.stationarity_gain
                        )
                        # (Not from a blended halving: its trial is off the segment at rho-hat that this bound reads.)
                        if state.polished and whole_uncertifiable[model] and not entry.blended and fraction_remaining <= tolerance:
                            # The whole step's end has no certified value (on gene 1 [real] it lies along the width
                            # -> 0 ray where the curvature has saturated), so the plan's remainder cannot be measured. The
                            # fit certifies where the plan promises nothing there either, this fraction reaches nothing, and
                            # its trial moves q's mean within the certificate's budget. A promise beyond stays open: from a
                            # place without effects, where V is flat, a plan promised 88 nats, half its step gained nothing,
                            # and a fit certified there missed a record that explains a fifth of the trait.
                            current = points[model]
                            moves = np.atleast_1d(np.asarray(current.precision_norm(trial_point.mean - current.mean), dtype=np.float64))
                            allowed = np.full(moves.shape[0], 2.0 * tolerance)
                            if bool(np.all(moves <= allowed)):
                                worst = int(np.argmax(np.where(allowed > 0.0, moves / allowed, 0.0)))
                                fits[model] = OuterFit(
                                    hyperparameters=hyperparameters[model], step=entry.step, newton_decrement=state.decrement,
                                    remaining_gain=fraction_remaining, prediction_move=float(moves[worst]),
                                    prediction_tolerance=float(allowed[worst]), iterations=iterations[model], halvings=halvings[model],
                                    unresolved=unresolved[model], history=tuple(histories[model]),
                                )
                                pending[model] = None
                                continue
                halvings[model] += 1
                target = entry.step.hyperparameters
                segment = target.coefficients - hyperparameters[model].coefficients
                fraction = 0.5 * entry.fraction
                same_edges = np.array_equal(target.log_smoothing == np.inf, hyperparameters[model].log_smoothing == np.inf)
                # A block the step moved to its edge: the move lost at its own fixed point, so the next hyper step
                # keeps it finite (``refused_edges``); a first such refusal replans from the state.
                edged = {
                    int(position) for position in np.flatnonzero(np.isfinite(hyperparameters[model].log_smoothing) & ~np.isfinite(target.log_smoothing))
                }
                newly_refused_edge = bool(edged - refused_edges[model])
                refused_edges[model] |= edged
                if newly_refused_edge and np.isneginf(gain):
                    unjudged[model] += max(entry.predicted, 0.0)
                longer = fraction * float(np.linalg.norm(segment)) > _HALF_PRECISION * (1.0 + float(np.max(np.abs(hyperparameters[model].coefficients))))
                # A halving at rho-hat tends to (x_k, rho-hat) as the fraction falls, not to the certified state, so where
                # one has no certified value no shorter one need have any: on the whole-genome fits [real, aou-ws6
                # snv_indel and 9 more of 19 arms] a polished state's step predicting 764.5 had none at fractions 1 to
                # 0.0625, 45 minutes a trial, and halved on until x's resolution. From there this step's halvings move
                # its finite weights by the fraction too (``blended``), and tend to (x_k, rho_k).
                weights = hyperparameters[model].log_smoothing
                finite = np.isfinite(weights) & np.isfinite(target.log_smoothing)
                blended = entry.blended or (
                    no_value and entry.fraction < 1.0 and bool(np.any(weights[finite] != target.log_smoothing[finite]))
                )
                if state.polished and remainders[model] < previous_remainder:
                    # This whole trial re-measured the model's remainder below the one the plan's certificate carried
                    # (on the mean-field test problem the first whole trial, from the uncertified start, left 0.106
                    # nats of remainder that the polished state's own zero-length trial measured at 1e-6; on gene 1
                    # a 0.0247 the certifying trial measured at 2e-7): the certificate is read again with the fresh
                    # remainder, before any halving. A remainder that did not fall leaves the certificate as it was,
                    # so this replans at most once per measured decrease.
                    pending[model] = None
                elif same_edges and longer and (
                    # A blended halving searches for a certified value (from an unpolished state only where the model's
                    # own reach clears the state's error, as at rho-hat), then for a positive gain while it rises: its
                    # trials tend to the state itself, where the gain is 0, so the rise ends.
                    (np.isneginf(gain) or gain > max(entry.realized, 0.0)) and (
                        state.polished or np.isfinite(gain)
                        or unmeasured_reach(model, segment, entry.fraction, entry.predicted) - state.error > tolerance
                    ) if blended
                    else (np.isneginf(gain) or gain > entry.realized) and (
                        # A polished state whose whole step has no certified end halves toward the fraction-certified
                        # close above (the trial's error falls with the fraction); elsewhere the halving searches a gain,
                        # and ends where the segment's quadratic model reaches none (an unmeasured gain from an unpolished
                        # state: where the model's own reaches none, ``unmeasured_reach``).
                        (state.polished and whole_uncertifiable[model]) or (
                            segment_reach(model, segment, entry.fraction, gain) if state.polished or np.isfinite(gain)
                            else unmeasured_reach(model, segment, entry.fraction, entry.predicted)
                        ) - state.error > tolerance
                    )
                ):
                    log_smoothing = np.array(target.log_smoothing, copy=True)
                    if blended:
                        log_smoothing[finite] = weights[finite] + fraction * (target.log_smoothing[finite] - weights[finite])
                    halved = MixtureHyperparameters(coefficients=hyperparameters[model].coefficients + fraction * segment, log_smoothing=log_smoothing)
                    # A blended halving's gains are along its own path: the first is compared with none.
                    pending[model] = replace(
                        entry, hyperparameters=halved, certifying=False, fraction=fraction, blended=blended,
                        realized=max(gain, entry.realized) if blended == entry.blended else -np.inf,
                    )
                elif state.polished and weight_tolerances[model] < entry.weights_tolerance:
                    # The decision tightened the weights' tolerance since this plan: the polished state is planned once
                    # more, with the weights searched to what their share asks.
                    pending[model] = None
                elif newly_refused_edge:
                    pending[model] = None
                elif (
                    state.polished and not state.at_resolution and max(state.decrement, state.tail) > polish_tolerances[model]
                    and (reopened := inner(model, entry.step, entry.remaining, True)) is not None
                ):
                    # The decision asked a smaller decrement of x than the polish reached (``polish_tolerances``): the
                    # polish continues to it, and the state is planned again from there (where the B-model's decrement
                    # is already within it, ``inner`` proposes nothing and the state stands as measured).
                    states[model] = replace(states[model], polished=False)
                    pending[model] = reopened
                elif state.polished:
                    # x is at its maximum at rho_k to double precision and the joint step still resolves no gain.
                    uncertified(model, entry, entry.step, state.decrement, "polished state's joint trial refused")
                else:
                    pending[model] = inner(model, entry.step, entry.remaining, True)
                continue
            # An inner step at the state's weights. A proposal below double precision's resolution of x cannot be told
            # from the point it leaves: the decrements of both sit at their rounding, where the monotonicity test is a
            # coin toss (a polish that accepted 3,000 such steps on the mean-field test problem), so it is never
            # accepted, and x counts as at its maximum to double precision.
            newton, proposal = entry.newton, entry.proposal
            assert proposal is not None
            length = float(np.linalg.norm(proposal))
            resolved = length > _HALF_PRECISION * (1.0 + float(np.max(np.abs(newton.origin))))
            rise = there = peak = np.nan
            if trial_point is None:
                accepted = False
                unresolved[model] += 1
            elif not resolved:
                accepted = False
            else:
                gradient = _penalized_gradient(
                    newton.view, newton.log_smoothing[np.isfinite(newton.log_smoothing)], newton.origin + proposal, trial_point.cavity, working_bytes,
                )
                if not np.all(np.isfinite(gradient)):
                    end_walk(model, entry.step, newton.decrement, "the inner trial's gradient is not finite")
                    continue
                weights = newton.log_smoothing[np.isfinite(newton.log_smoothing)]
                here = _penalized_evidence(newton.view, weights, newton.origin, points[model], working_bytes)
                there = _penalized_evidence(newton.view, weights, newton.origin + proposal, trial_point, working_bytes)
                walked, highest = peaks[model]
                rise, peak = there - here, max(here, highest) if walked is hyperparameters[model] else here
                falls = there < peak - tolerance
                if not np.any(gradient) and not falls:
                    # The data no longer see x at the trial: every derivative is at rounding, the density has collapsed
                    # onto a lattice node (the mixing density's width -> 0 boundary: on gene 1 [real] with the
                    # mean-field fixed point solved to its Newton decrement, V's supremum lies there, Newton's steps
                    # along the ray being 2.8 units each with the gradient and the curvature falling by the same
                    # factor). x is at its maximum to double precision from here on, and V has no Laplace value there
                    # (the fixed-cavity curvature is singular), so the trial is the fit's state and the fit returns
                    # uncertified with its last evaluated step; the boundary model is the open work.
                    if anchors[model] is not None:
                        # A release's polish that walked to the boundary: the release is judged against the certified
                        # state it left (``settle_release``), never returned as the fit's answer in its place.
                        settle_release(model)
                        pending[model] = None
                        continue
                    hyperparameters[model], points[model], states[model] = trial, trial_point, None
                    displaced[model] = False
                    iterations[model] += 1
                    last_step = last_steps[model]
                    if last_step is None:
                        end_walk(model, entry.step, newton.decrement, "density collapsed to the family's boundary before any hyper step certified a value")
                        continue
                    uncertified(model, replace(entry, remaining=np.inf), last_step, newton.decrement, "density collapsed to the family's boundary")
                    continue
                # Where the values leave it open, the step is an ascent if the trapezoid rule of the two fixed points'
                # gradients along it is positive (the path integral of E's gradient to first order; past a maximum it
                # can be positive over a fall, and a walk that trusts it goes round in circles). A decrement test in
                # the origin's metric refused every step inside the radius on the mean-field test problem: with B +
                # S's eigenvalues 2e-5 and 1e-2 the decrement is the weak direction's g^2 / lambda, which no step
                # shorter than Newton's thousand units lowers, so the loop halved to x's resolution and read a maximum
                # where the state's own error was 9.6 nats.
                mode_gain = 0.5 * float((newton.gradient + gradient) @ proposal)
                # The trust-region test (Nocedal and Wright, Algorithm 4.1): a step whose ratio of realized to predicted
                # gain is undefined (either gain not finite, a prediction of no gain, or a quotient past double
                # precision's range) is refused and shortened.
                accepted = rise > tolerance or (not falls and _ratio_defined(mode_gain, _predicted_gain(newton, proposal)))
            left = False
            # A walk from a state with no certified value and none to return to (no release in flight, no departed
            # state): the model has never held a certified state, and the walk is the search for a first one.
            searching = states[model] is None and anchors[model] is None and departures[model] is None
            if accepted:
                trial_point, trial_correction, trial_state = reached(model, trial, trial_point)
                accepted = trial_point is not None
            if accepted:
                previous_state = states[model]
                inner_gain = np.nan
                if previous_state is not None and trial_state is not None:
                    inner_gain, _resolution = _path_gain(prior, previous_state, trial_state, trial.coefficients - hyperparameters[model].coefficients)
                # A step from a certified state to one outside every basin (no certified V at the trial), or to one
                # whose path gain has no value, is refused and shortened as a descent is: V at the trial has no value
                # to rise by, and the walk out there is blind. On the repository's grouped Gram fixture a polish from a
                # state of error 1.36 (all of it x's decrement) took two such steps (101 and 217 units) and came back
                # to a certified state of error 15.1 five fixed points later, sixteen in all to its maximum; shortened,
                # its third step reached 0.056 and its fourth 0.0007. On LDL's whole-genome fit [real, aou-wl1
                # snv_indel] a polish's first step (5.87 units from a state of error 3.75, all of it the decrement)
                # left every basin, about 7.5 minutes a fixed point; whole-genome steps outside every basin were also
                # accepted with gain nan and state error inf, then overflowed [real, aou-wh6 and aou-wh5]. A polish
                # may still leave where its finite decrement is within half the state's finite error: where the
                # decrement is a sliver of the error no step of x moves the certificate, and the refusals only halve
                # (a release's polish on dbg_eb7 with six sparse records, decrement 0.002 of 7.94 nats, halved a
                # 155-unit step eighteen times to a basin 6e-4 wide, 47 fixed points in the stage where 9 do without
                # the refusal). A step that leaves a saddle may leave the same way. The state it left is kept (``departures``): a walk that ends uncertified from out
                # there (its no-progress budget, an unmoved fixed point or a numeric fault) returns that state.
                departs = bool(
                    trial_state is None and previous_state is not None
                    and np.isfinite(newton.decrement) and np.isfinite(previous_state.decrement) and np.isfinite(previous_state.error)
                    and previous_state.decrement <= 0.5 * previous_state.error
                )
                left = not departs and previous_state is not None and (trial_state is None or not np.isfinite(inner_gain))
                accepted = not left
            if accepted:
                if previous_state is None and trial_state is None and last_steps[model] is not None:
                    current = points[model]
                    moves = np.atleast_1d(np.asarray(current.precision_norm(trial_point.mean - current.mean), dtype=np.float64))
                    if bool(np.all(moves <= 2.0 * tolerance)):
                        # Outside every basin at both ends (no certified V at x or at the trial) with the fixed point
                        # unmoved at the certificate's own resolution: the data do not see this move of x, and nothing
                        # the fit could certify changes along the walk. On ENSG00000135100.19 snv_sv [real] 782 such
                        # steps were accepted on the gradients' trapezoid at |x| 1.3e5 with the ELBO fixed at
                        # -611.7085 (a released block's weight at its range's lower end let the density collapse), until
                        # the run was killed. x stands as its maximum to the data's resolution and the fit returns
                        # uncertified with its last evaluated step, as at the boundary below; a walk that left a
                        # certified state ends at that state.
                        if anchors[model] is not None:
                            # As at the boundary: a release's polish is judged against the state it left.
                            settle_release(model)
                            pending[model] = None
                            continue
                        if departures[model] is not None:
                            end_walk(model, entry.step, newton.decrement, "fixed point unmoved outside every basin")
                            continue
                        hyperparameters[model], points[model] = trial, trial_point
                        displaced[model] = False
                        iterations[model] += 1
                        uncertified(model, replace(entry, remaining=np.inf), last_steps[model], newton.decrement, "fixed point unmoved outside every basin")
                        continue
                if previous_state is None and trial_state is None and anchors[model] is not None:
                    # A release's polish judges the release by x's certified V at the freed weights (``settle_release``),
                    # and a step with no certified value at either end measures none: it is refused and shortened, as
                    # a step that leaves a basin is, so the polish reaches a basin by shorter steps or the release is
                    # settled against the state it left. On hyperlipidemia's whole-genome fit [real, aou-m3f-y1] a
                    # release of blocks [4, 5, 7] stood at a fixed point with no certified value (x moved 472 units),
                    # and its polish accepted six steps of "decrement inf indefinite, gain nan, state error inf" on the
                    # mode objective's own ratio while the radius grew from 0.332 to 130, until a trial's dual solve
                    # did not fit. A walk from a departed state, or the search for a first certified state, has no
                    # release to judge: its steps stand on the mode objective's ratio (refused, the mean-field test
                    # problem's walk from weights 2.0 departed a state of error 282 and ended outside every basin).
                    accepted, left = False, True
            if accepted:
                if departs:
                    departures[model] = (
                        hyperparameters[model], points[model], corrections[model], previous_state, list(inner_gains[model]),
                    )
                if previous_state is not None and trial_state is not None:
                    inner_gains[model].append(float(inner_gain))
                else:
                    inner_gains[model] = []
                log(
                    f"eb outer: model {model} inner step accepted: length {length:.3g} (radius {entry.radius:.3g}), decrement {newton.decrement:.3g} "
                    f"{'definite' if newton.definite else 'indefinite'}, evidence rose by {rise:.3g}, gain {inner_gain:.4g}, state error "
                    f"{trial_state.error if trial_state is not None else np.inf:.3g} (decrement {trial_state.decrement if trial_state is not None else np.inf:.3g})"
                )
                hyperparameters[model], points[model], corrections[model], states[model] = trial, trial_point, trial_correction, trial_state
                peaks[model] = (trial, max(peak, there))
                displaced[model] = False
                iterations[model] += 1
                if trial_state is not None:
                    # An ascent of x into a certified state: a certified rise of V's integrand at these weights.
                    progressed(model)
                # The radius grows only after a step whose ratio is finite and good, and that measured a finite gain of
                # V (a certified value at both ends) or searched for a first certified state (where the mode objective's
                # is the only gain to measure: held there, the walk from weights 2.0 on the mean-field test problem
                # moved its fixed point too little to tell from unmoved, and ended outside every basin). Every other
                # step without a measured gain of V (a departure, a walk from one, a step into a basin) keeps it.
                mode_gain, mode_rounding = _inner_step_agreement(newton.gradient, gradient, proposal)
                grows = np.isfinite(inner_gain) or searching
                radii[model] = _next_radius(newton, proposal, entry.radius, length, mode_gain, mode_rounding) if grows else entry.radius
                # A polishing step continues at the same weights; one that left a saddle leads to a new plan.
                pending[model] = inner(model, entry.step, entry.remaining, True) if entry.polishes else None
                continue
            halvings[model] += 1
            inner_gains[model] = []
            log(
                f"eb outer: model {model} inner step refused: length {length:.3g} (radius {entry.radius:.3g}), decrement {newton.decrement:.3g}, "
                f"evidence rose by {rise:.3g}, {'unresolved trial' if trial_point is None else 'below resolution' if not resolved else 'no certified value' if left else 'no ascent'}"
            )
            if not resolved:
                if departures[model] is not None:
                    end_walk(model, entry.step, newton.decrement, "the inner step is below resolution outside every basin")
                    continue
                if entry.polishes and anchors[model] is not None:
                    settle_release(model)
                    pending[model] = None
                    continue
                if entry.polishes and states[model] is not None:
                    # x is at its maximum at rho_k to double precision: the state is planned once more, and no
                    # tighter polish is asked of it (``polish_tolerances``: the share the certificate wanted).
                    states[model] = replace(states[model], polished=True, at_resolution=True)
                    pending[model] = None
                    continue
                if newton.definite and entry.step is not None:
                    # x is at its maximum to double precision (no trial can lower a decrement at its rounding) and what
                    # stops the certificate is not x: the fit is returned uncertified with its measured remaining gain.
                    uncertified(model, entry, entry.step, newton.decrement, "x at its maximum to double precision")
                    continue
                if newton.definite and last_steps[model] is not None:
                    # The same, at a state whose own plan had no certified hyper step (a saddle of V's model): the
                    # last evaluated step is the fit's, and the remaining gain is unmeasured. Raising here threw
                    # away a 945 s fit whose x was at its maximum (ENSG00000124596.17 [real], snv_sv).
                    uncertified(model, replace(entry, remaining=np.inf), last_steps[model], newton.decrement,
                                "x at its maximum at a saddle of V's model, no certified hyper step")
                    continue
                end_walk(
                    model, entry.step, newton.decrement, "the Newton-B step makes no certified progress at the fixed point "
                    + ("(B + S is indefinite there)" if not newton.definite else "(the weights have no evaluated step)"),
                )
                continue
            radius, shorter = _inner_step(newton, 0.5 * length, rises_along(model, newton))
            radii[model] = radius
            pending[model] = replace(entry, hyperparameters=_trial(newton, shorter), proposal=shorter, radius=radius, fraction=0.5 * entry.fraction)
