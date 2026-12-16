"""The prior's annotation design from a variant table's annotation columns.

Each annotation becomes one named ``AnnotationGroup`` of the scale-mixture prior (``scale_mixture_ep.scale_mixture_prior``):
columns of the class-centred design d_j that enter the raw-unit log prior variance a_j = d_j' theta (added to the
unit offset, ``imputation_reliability``), and a penalty whose weight the empirical Bayes learns with
the rest of the hyperparameters. Nothing here is chosen by hand:

- A continuous annotation f(x) is a cubic spline over its observed range, with knots at the quartiles of its distinct
  values, penalized by its roughness, the integral of f''(x)^2 (the O'Sullivan penalty; Wand and Ormerod, "On
  semiparametric regression with O'Sullivan penalized splines", 2008). The penalty's null space is the linear
  functions: the constant belongs to the class densities (class centring removes it), and the linear term is its own
  column, unpenalized here (the prior gives a group's penalty null space a ridge of its own learned weight). The rest
  is the B-spline basis rotated onto the penalty's eigenvectors, where the penalty is diagonal.
- A factor (a legend-coded annotation, or a numeric one whose observed values are all 0 or 1) is a level per distinct
  value, exchangeable about their mean: the level indicators times the orthonormal sum-to-zero (Helmert) basis,
  penalty identity, so the prior does not depend on which level comes first.
- A missing value is its own state: a continuous annotation's numeric columns are 0 there and it gets a missing-state
  column, and a factor gets a missing level.

The design is class-centred and rank-screened in the order its columns are built, at the bound the prior itself tests
(``scale_mixture_prior``): a column enters where it adds something resolvable to the ones before it, and a dropped
column of a penalized group restricts that group's quadratic form.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.scale_mixture_ep import AnnotationGroup, _sum_to_zero_rows

_EPSILON = float(np.finfo(np.float64).eps)
# A cubic spline: f'' continuous and piecewise linear, the lowest degree whose roughness integral f''^2 is finite and
# whose penalty null space is exactly the linear functions.
_SPLINE_DEGREE = 3

LOG_SCALE_ANNOTATIONS = ("sv_length",)
"""Annotations that enter the prior on their log scale: a record's length spans 1 bp to megabases, and on raw base
pairs a smooth is one cubic over [1, the longest SV], effectively linear across every SV a cohort has."""
FREQUENCY = "log_genotype_variance"
"""The frequency function's annotation: each member's log true-genotype variance log Var(G_j)
(``imputation_reliability.standardized_terms``)."""


def frequency_annotation(log_genotype_variance: np.ndarray) -> dict[str, np.ndarray]:
    """{FREQUENCY: log Var(G_j)}: the frequency function, a learned smooth of the raw-unit log prior variance. Its linear
    coefficient c spans the alpha models of frequency-dependent architecture, Var(b_j) proportional to Var(G_j)^c: c = 0
    is one prior variance per raw unit (per allele), c = -1 one per standardized true genotype. Any constant unit
    cancels in the class centring."""
    return {FREQUENCY: np.asarray(log_genotype_variance, dtype=np.float64)}


@dataclass(frozen=True)
class AnnotationDesign:
    """The prior's annotation inputs: the design [variants, columns], its groups and a name per column."""

    design: F64Array
    groups: tuple[AnnotationGroup, ...]
    names: tuple[str, ...]


@dataclass
class _Candidate:
    """One annotation's candidate columns [variants, columns], their names and the group's penalty."""

    name: str
    columns: F64Array
    names: list[str]
    penalty: F64Array


def _is_indicator(values: np.ndarray) -> bool:
    finite = values[np.isfinite(values)]
    return finite.shape[0] > 0 and bool(np.all((finite == 0.0) | (finite == 1.0)))


def _factor_candidate(name: str, level_of_row: I64Array, labels: Sequence[str]) -> _Candidate:
    """Level contrasts of a factor: row j's level indicator times the orthonormal sum-to-zero basis, gathered by level.

    With levels l ~ N(0, (I - 11'/L) / lambda) (exchangeable about their mean, which the class densities carry), the
    coordinates c = H' l of the Helmert basis H are N(0, I / lambda) and row j's contribution is H[level_j] c."""
    present, level = np.unique(level_of_row, return_inverse=True)
    # One level alone has no contrast: no column.
    names = [f"{name}:contrast({labels[int(code)]})" for code in present[1:]]
    return _Candidate(name, _sum_to_zero_rows(level, present.shape[0]), names, np.eye(len(names)))


def spline_basis(standardized: F64Array) -> tuple[F64Array, F64Array, F64Array]:
    """(knots, B, S) of a cubic B-spline on ``standardized``'s range with interior knots at the quartiles of its
    distinct values: the basis at those points (n x K, local support: at most 4 nonzero per row) and the exact roughness
    penalty S_ik = integral of B_i''(x) B_k''(x) dx (K x K). The knots follow the distinct values, not the rows: a point mass (the millions of SNVs at length 1) put every row quartile at the range's
    minimum and left the spline with no interior knot at all."""
    distinct = np.unique(standardized)
    interior = np.quantile(distinct, [0.25, 0.5, 0.75])
    knots = np.concatenate([np.full(_SPLINE_DEGREE + 1, distinct[0]), interior, np.full(_SPLINE_DEGREE + 1, distinct[-1])])
    basis = BSpline.design_matrix(standardized, knots, _SPLINE_DEGREE).toarray()
    # B'' is linear between knots, so the two-point Gauss rule on each interval integrates the products exactly.
    nodes, weights = np.polynomial.legendre.leggauss(2)
    breaks = np.unique(knots)
    half = 0.5 * np.diff(breaks)[:, None]
    points = breaks[:-1, None] + half * (1.0 + nodes)
    curvature = BSpline(knots, np.eye(basis.shape[1]), _SPLINE_DEGREE).derivative(2)(points.ravel())
    return knots, basis, curvature.T @ ((half * weights).ravel()[:, None] * curvature)


def _continuous_candidate(name: str, values: F64Array) -> _Candidate:
    """A continuous annotation's linear term, its penalized spline directions (the basis on the penalty's range
    space, penalty diagonal there) and, where it has missing values, a missing-state column; every numeric column
    is 0 on a missing row, and the missing state is built whatever the observed values are."""
    observed = np.isfinite(values)
    finite = values[observed]
    numeric = np.zeros((finite.shape[0], 0))
    names: list[str] = []
    penalty = np.zeros(0)
    if np.unique(finite).shape[0] >= 2:
        standardized = (finite - finite.mean()) / finite.std()
        _knots, basis, roughness = spline_basis(standardized)
        eigenvalues, eigenvectors = np.linalg.eigh(roughness)
        # The penalty's null space is the linear functions (rank K - 2); its range directions carry the roughness.
        rough = eigenvalues > _EPSILON * eigenvalues.shape[0] * eigenvalues[-1]
        numeric = np.column_stack([standardized, basis @ eigenvectors[:, rough]])
        names = [f"{name}:linear", *(f"{name}:spline{position + 1}" for position in range(numeric.shape[1] - 1))]
        penalty = np.concatenate([[0.0], eigenvalues[rough]])
    if observed.all():
        return _Candidate(name, numeric, names, np.diag(penalty))
    columns = np.zeros((values.shape[0], numeric.shape[1] + 1))
    columns[observed, :-1] = numeric
    columns[~observed, -1] = 1.0
    return _Candidate(name, columns, [*names, f"{name}:missing"], np.diag(np.append(penalty, 0.0)))


def _candidate(name: str, raw: np.ndarray, legend: Sequence[str] | None, variant_count: int) -> _Candidate:
    if legend is not None:
        codes = np.asarray(raw).astype(np.int64)
        if codes.shape != (variant_count,):
            raise ValueError(f"annotation {name!r} needs one value per variant")
        missing = (codes < 0) | (codes >= len(legend))
        # The missing state is one more level, after every legend level.
        return _factor_candidate(name, np.where(missing, len(legend), codes), [*legend, "missing"])
    values = np.asarray(raw, dtype=np.float64)
    if values.shape != (variant_count,):
        raise ValueError(f"annotation {name!r} needs one value per variant")
    if _is_indicator(values):
        missing = ~np.isfinite(values)
        return _factor_candidate(name, np.where(missing, 2, np.nan_to_num(values)).astype(np.int64), ["0", "1", "missing"])
    return _continuous_candidate(name, values)


def _class_centred(columns: F64Array, classes: I64Array) -> F64Array:
    """``columns`` less each class's column means."""
    sizes = np.bincount(classes)
    incidence = sparse.csr_matrix((np.ones(classes.shape[0]), (classes, np.arange(classes.shape[0]))))
    return columns - (np.asarray(incidence @ columns) / np.maximum(sizes, 1)[:, None])[classes]


def _on_its_scale(name: str, values: np.ndarray) -> np.ndarray:
    """An annotation's values on the scale its smooth is learned on: log for LOG_SCALE_ANNOTATIONS, as stored otherwise."""
    if name not in LOG_SCALE_ANNOTATIONS:
        return values
    lengths = np.asarray(values, dtype=np.float64)
    observed = np.isfinite(lengths)
    if np.any(lengths[observed] <= 0.0):
        raise ValueError(f"annotation {name!r} is a length, so every observed value must be positive")
    return np.where(observed, np.log(np.where(observed, lengths, 1.0)), np.nan)


def annotation_design(
    annotations: Mapping[str, np.ndarray],
    annotation_legends: Mapping[str, Sequence[str]],
    *,
    class_index: I64Array,
    exclude: Sequence[str] = (),
) -> AnnotationDesign:
    """The prior's annotation design over the rows of ``annotations`` (already restricted to the prior's members),
    one named group per annotation in name order, rank-screened after class centring; ``exclude`` names the columns
    that are not annotations (a reliability column is the unit contract's)."""
    classes = np.asarray(class_index, dtype=np.int64)
    variant_count = classes.shape[0]
    candidates = [
        _candidate(name, _on_its_scale(name, annotations[name]), annotation_legends.get(name), variant_count)
        for name in sorted(annotations) if name not in exclude
    ]
    design = np.column_stack([np.zeros((variant_count, 0)), *(candidate.columns for candidate in candidates)])
    kept = _screened(_class_centred(design, classes))
    groups = []
    stop = 0
    for candidate in candidates:
        start, stop = stop, stop + len(candidate.names)
        columns = np.flatnonzero((kept >= start) & (kept < stop))
        if columns.shape[0]:
            local = kept[columns] - start
            groups.append(AnnotationGroup(columns=columns, penalty=candidate.penalty[np.ix_(local, local)], name=candidate.name))
    names = [name for candidate in candidates for name in candidate.names]
    return AnnotationDesign(design=design[:, kept], groups=tuple(groups), names=tuple(names[column] for column in kept))


def smooth_shift_record(
    scale_design: F64Array, groups: Sequence[AnnotationGroup], theta: F64Array, name: str, class_index: I64Array, lengths: F64Array,
    class_labels: Sequence[str],
) -> str:
    """For a fit's log, the learned shift of each class's log prior variance by an annotation's smooth (the group ``name``),
    averaged over the class's members in each decade [10^k, 10^(k+1)) of ``lengths`` (bp), for the classes that reach
    two decades. A class's shift has mean zero over its members, since its density carries the level. Empty where the
    group is not in the prior."""
    columns = next((group.columns for group in groups if group.name == name), None)
    if columns is None:
        return ""
    shift = scale_design[:, columns] @ np.asarray(theta, dtype=np.float64)[columns]
    values = np.asarray(lengths, dtype=np.float64)
    observed = np.isfinite(values)
    decade = np.zeros(values.shape[0], dtype=np.int64)
    decade[observed] = np.floor(np.log10(values[observed])).astype(np.int64)
    parts = []
    for position, label in enumerate(class_labels):
        rows = (np.asarray(class_index) == position) & observed
        present = np.unique(decade[rows])
        if present.shape[0] < 2:
            continue
        means = ", ".join(f"1e{int(value)}: {float(shift[rows & (decade == value)].mean()):+.3g}" for value in present)
        parts.append(f"{label} [{means}]")
    return "; ".join(parts)


def _screened(centred: F64Array) -> I64Array:
    """The columns of the class-centred design kept, in order: a column enters when the Gram of the kept columns with it
    has its least eigenvalue above the prior's bound, eps p max(largest, 1) (``scale_mixture_prior``), the largest taken
    over the whole candidate Gram, which is at least every subset's. So a column is dropped only for what it adds to the
    ones before it."""
    count, size = centred.shape
    gram = centred.T @ centred
    largest = float(np.linalg.eigvalsh(gram)[-1]) if size else 0.0
    bound = _EPSILON * count * max(largest, 1.0)
    kept: list[int] = []
    for column in range(size):
        trial = [*kept, column]
        if float(np.linalg.eigvalsh(gram[np.ix_(trial, trial)])[0]) > bound:
            kept.append(column)
    return np.asarray(kept, dtype=np.int64)
