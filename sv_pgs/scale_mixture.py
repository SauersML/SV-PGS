"""The scale-mixture prior of the effects: its lattice, classes, annotations and penalties, where a fit starts on it, and how a fit moves to another lattice.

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
  prior (``fit_shift``): the slope over log Var(G_j) among common variants, where 0 is one variance
  per allele and -1 one per standardized genotype, and the structural
  variants' own log variance.
- d_j is the annotation row centred within its class; theta splits into
  groups, each with a penalty matrix and a learned weight.
"""

from __future__ import annotations

import functools
import hashlib
import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Sequence

import numpy as np
from scipy import sparse
from scipy.interpolate import make_interp_spline
from scipy.optimize import brentq

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.shared_arrays import in_shared, shared

if TYPE_CHECKING:
    from sv_pgs.looked_up_moves import LookedUpMoves
    from sv_pgs.prior_curvature import CurvatureCorrection, _Start

_EPSILON = float(np.finfo(np.float64).eps)
# Half of double precision: the resolution of a quantity whose square is compared at eps.
_HALF_PRECISION = _EPSILON**0.5
# The mixing density's roughness penalty: the integral of its squared derivative of this order, with a learned
# weight. Third order is derived: its null space, the quadratics (a normal density in log s), is the only lambda =
# infinity limit that is proper on the real line and does not move with the range (<= 1e-4 nats when the range
# doubles or quadruples; the first- and second-order limits move by 4-100 nats).
ROUGHNESS_ORDER = 3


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
    kinds: I64Array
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


class PriorRecords(NamedTuple):
    """The records' classes, the rows of each, and their annotation design less its class's mean: every prior over the same records shares them, also with the
    process that searches it (``shared_arrays``). ``kinds`` are the classes as all traits of a group number them, among them those that none of this trait's
    own records has."""

    class_index: I64Array
    class_rows: tuple[I64Array, ...]
    design: F64Array
    kinds: I64Array


class OwnPlaces(NamedTuple):
    """A trait's own records among those of a group of traits: their ``places`` there, and the ``offsets`` of its prior at them in its own scale."""

    places: I64Array
    offsets: F64Array


def prior_records(class_index: I64Array, annotation_design: F64Array) -> PriorRecords:
    """Validated and centred; every class in 0..C-1 must have a member."""
    classes = np.asarray(class_index, dtype=np.int64)
    class_sizes = np.bincount(classes)
    if np.any(class_sizes == 0):
        raise ValueError("every class index below the largest must have a member")
    design = in_shared(np.asarray(annotation_design, dtype=np.float64))
    if design.shape[0] != classes.shape[0]:
        raise ValueError("the annotation design needs one row per variant")
    order = in_shared(np.argsort(classes, kind="stable"))
    class_rows = tuple(np.split(order, np.cumsum(class_sizes)[:-1]))
    for rows in class_rows:
        design[rows] -= design[rows].mean(axis=0)
    if design.shape[1]:
        eigenvalues = np.linalg.eigvalsh(design.T @ design)
        if eigenvalues[0] <= _EPSILON * design.shape[0] * max(float(eigenvalues[-1]), 1.0):
            raise ValueError(
                "the class-centred annotation design must have full column rank: a smooth basis must "
                "drop its constant (the class densities carry it)"
            )
    classes = in_shared(classes)
    return PriorRecords(classes, class_rows, design, classes)


def scale_mixture_prior(*, class_index: I64Array, annotation_design: F64Array, **given: Any) -> ScaleMixturePrior:
    """``prior_over`` records that no other prior shares."""
    return prior_over(prior_records(class_index, annotation_design), **given)


def prior_over(
    records: PriorRecords,
    *,
    log_variance_offset: F64Array,
    annotation_groups: Sequence[AnnotationGroup],
    nodes: F64Array,
    floor: float,
    top: float,
    offset_groups: I64Array | None = None,
) -> ScaleMixturePrior:
    """The prior over ``records``, with x laid out.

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
    classes, class_rows, design, kinds = records
    class_count, class_sizes = len(class_rows), np.array([rows.size for rows in class_rows])
    covered = np.concatenate([group.columns for group in annotation_groups]) if annotation_groups else np.zeros(0, np.int64)
    if not np.array_equal(np.sort(covered), np.arange(design.shape[1])):
        raise ValueError("annotation groups must cover every design column exactly once")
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
        kinds=kinds,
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


def kind_log_density(prior: ScaleMixturePrior, coefficients: F64Array) -> F64Array:
    """``class_log_density`` of each of the group's ``kinds``: the first class's for a kind that none of the trait's own records is of, where nothing reads it."""
    class_of = np.zeros(int(prior.kinds.max()) + 1, dtype=np.int64)
    class_of[prior.kinds] = prior.class_index
    return class_log_density(prior, coefficients)[class_of]


def without_annotations(prior: ScaleMixturePrior) -> ScaleMixturePrior:
    """The same prior with no annotation group: its classes, offsets, lattice, kernel range and offset groups; the
    base of the nested empirical Bayes (``embed_hyperparameters``)."""
    return prior_over(
        PriorRecords(prior.class_index, prior.class_rows, np.zeros((prior.variant_count, 0)), prior.kinds),
        log_variance_offset=prior.log_variance_offset, annotation_groups=(), nodes=prior.log_variance_grid,
        floor=prior.kernel_floor, top=prior.kernel_top, offset_groups=prior.offset_groups,
    )


def over_more_records(records: PriorRecords, places: I64Array, kinds: I64Array) -> PriorRecords:
    """A trait's ``records`` among those of a group of traits, at ``places`` of the group's, whose classes there are ``kinds``. The data say nothing about the
    trait's effect of another record: its normalizer is 0 and its posterior the prior, whatever that is, so it has no part in what is learned. It has no
    annotation, and the class its kind has here, or the first where none of the trait's own records is of that kind."""
    if places.shape[0] == kinds.shape[0]:
        return records._replace(kinds=kinds)
    class_of = np.zeros(int(kinds.max()) + 1, dtype=np.int64)
    class_of[kinds[places]] = records.class_index
    class_index, design = in_shared(class_of[kinds]), shared((kinds.shape[0], records.design.shape[1]))
    design[places] = records.design
    ends = np.cumsum(np.bincount(class_index, minlength=len(records.class_rows)))[:-1]
    return PriorRecords(class_index, tuple(np.split(in_shared(np.argsort(class_index, kind="stable")), ends)), design, kinds)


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
    moved = prior_over(
        PriorRecords(prior.class_index, prior.class_rows, prior.scale_design[:, : prior.scale_size - prior.level_size], prior.kinds),
        log_variance_offset=prior.log_variance_offset,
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


def prior_second_moment(prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters) -> F64Array:
    """E[beta_j^2] under the prior: u_j sum_k pi_ck e^t_k."""
    log_density = class_log_density(prior, hyperparameters.coefficients)
    log_mean_variance = _log_sum_exp(log_density + prior.log_variance_grid[None, :], axis=1)
    return np.exp(log_scale(prior, hyperparameters.coefficients) + log_mean_variance[prior.class_index])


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


class _Anchor:
    """The evidence's local model about the fixed point x_k where ``correction`` (C = B - A) was solved (``_response``). ``center`` is
    z_k = M x_k, the same in every view, and ``start`` gives what the variants do there; ``matrix``, ``linear`` and ``constant`` are this
    prior's K'CK, K'C x_k and x_k'C x_k (x = K x_view).

    They are formed on first use, from the correction's own lazy solve on this prior's directions: the hyper step
    anchors the full prior, whose local model only its views evaluate (each on its own directions, the free
    coefficients of its edges), so the full lattice's directions are solved only where a view asks for them all."""

    __slots__ = ("correction", "center", "start", "_coefficient_map", "_blocks")

    def __init__(self, correction: CurvatureCorrection, center: F64Array, start: Callable[[], _Start | LookedUpMoves], coefficient_map: F64Array) -> None:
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


# A kernel product below tiny / eps is where its subnormal terms could matter at double precision (``_lines``).
_TINY = float(np.finfo(np.float64).tiny)
_LOST_BELOW = _TINY / _EPSILON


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
