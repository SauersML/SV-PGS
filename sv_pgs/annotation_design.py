"""The prior's annotation design: each annotation of the variant table becomes one group of columns of the log prior variance.

Record j's raw-unit log prior variance has the term d_j' theta, d_j its row of the class-centred design (the class densities carry
the level). A group's penalty has a weight that empirical Bayes learns with the rest.

- A continuous annotation is a cubic spline f with knots at the quartiles of its distinct values, penalized by the integral of
  f''(x)^2 (Wand and Ormerod 2008): one linear column, which that penalty doesn't see, and one per direction it acts on. The linear
  column has a ridge penalty with a weight of its own, which starts at infinity as every weight does. Until the search opens it, the
  annotation has no effect at all: with allele frequency, the variance per allele is the same at every frequency.
- A factor (coded by a legend, or with no other values than 0 and 1) has one exchangeable level per distinct value.
- A missing value is a state of its own: one more column, or one more level.

A column is left out where it adds nothing resolvable to those before it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.scale_mixture_ep import AnnotationGroup, _sum_to_zero_rows

_EPSILON = float(np.finfo(np.float64).eps)
# A cubic spline: f'' continuous and piecewise linear, the lowest degree whose roughness integral f''^2 is finite and
# whose penalty null space is exactly the linear functions.
_SPLINE_DEGREE = 3

LOG_SCALE_ANNOTATIONS = ("sv_length",)
"""Annotations that enter on their log scale: lengths reach from 1 bp to megabases, and a smooth of the raw length would be
nearly linear over all structural variants."""
FREQUENCY = "log_genotype_variance"
"""The annotation of the frequency function: log Var(G_j), G_j the record's true genotype."""


def frequency_annotation(log_genotype_variance: np.ndarray) -> dict[str, np.ndarray]:
    """The frequency function as an annotation. With s the number a fit starts from (``first_columns``), its linear coefficient c spans the alpha
    models, Var(b_j) proportional to Var(G_j)^(s + c): a power of 0 is one prior variance per allele, -1 one per standardized true genotype."""
    return {FREQUENCY: np.asarray(log_genotype_variance, dtype=np.float64)}


@dataclass(frozen=True)
class AnnotationDesign:
    """The prior's annotation inputs: the design [variants, columns], its groups and a name per column."""

    design: F64Array
    groups: tuple[AnnotationGroup, ...]
    names: tuple[str, ...]


FREQUENCY_SLOPE = (-0.38, 0.5)
"""The normal prior, mean and standard deviation, of the slope of an effect's log prior variance per allele over log Var(genotype). The
mean is the average over 25 traits of Schoech et al. 2019 (Nat Commun 10:790). Their spread between traits, .08, would rule out what the
people themselves can show: the width leaves both conventions, 0 (one variance per allele) and -1 (one per standardized genotype), within 1.3
standard deviations, so it decides only where the data say little."""
STRUCTURAL = (0.0, 1.5)
"""The same of the log of a structural variant's prior variance over another record's of its frequency."""
ANNOTATION = (0.0, 1.0)
"""The same of an annotation's number: the log variance per standard deviation of a continuous one, or a level's distance from the levels' mean."""


@dataclass(frozen=True)
class FirstColumns:
    """The columns of the log prior variance whose numbers a fit learns before anything else of its prior (``full_data_fit.first_numbers``):
    [variants, columns], with the mean and standard deviation of each number's normal prior."""

    design: F64Array
    centres: F64Array
    widths: F64Array
    names: tuple[str, ...]


def first_columns(annotations: AnnotationDesign, log_genotype_variance: F64Array, structural: BoolArray) -> FirstColumns:
    """Frequency, being a structural variant, and of every other annotation what its roughness penalty doesn't see: a continuous one's
    straight line, a factor's levels, a missing state. The numbers of a column that adds nothing resolvable would stay at their prior: it is left out."""
    rest = [column for column, name in enumerate(annotations.names) if not name.startswith(f"{FREQUENCY}:") and ":spline" not in name]
    design = np.column_stack([log_genotype_variance, structural.astype(np.float64), annotations.design[:, rest]])
    kept = _screened(design - design.mean(axis=0))
    priors = np.array([FREQUENCY_SLOPE, STRUCTURAL, *[ANNOTATION] * len(rest)])[kept]
    names = (FREQUENCY, "structural", *(annotations.names[column] for column in rest))
    return FirstColumns(design=design[:, kept], centres=priors[:, 0], widths=priors[:, 1], names=tuple(names[column] for column in kept))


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
    """A factor's columns: row j is H[level_j], H the orthonormal sum-to-zero (Helmert) basis. Levels exchangeable about
    their mean, l ~ N(0, (I - 11'/L) / lambda), have coordinates H'l ~ N(0, I / lambda), whichever level comes first."""
    present, level = np.unique(level_of_row, return_inverse=True)
    # One level alone has no contrast: no column.
    names = [f"{name}:contrast({labels[int(code)]})" for code in present[1:]]
    return _Candidate(name, _sum_to_zero_rows(level, present.shape[0]), names, np.eye(len(names)))


def spline_basis(standardized: F64Array) -> tuple[F64Array, F64Array, F64Array]:
    """(knots, B, S) of a cubic B-spline on the range of ``standardized``: B [n, K] at those points, and the exact
    roughness penalty S_ik = integral of B_i''(x) B_k''(x) dx. The interior knots are quartiles of the distinct values:
    of the rows' lengths nearly all are 1, and so would be their quartiles."""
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
    """The linear column, the spline basis on the eigenvectors that the penalty acts on (where it is diagonal), and, where
    values are missing, an indicator of the missing rows, on which the other columns are 0."""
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
    """The design over the rows of ``annotations`` (the prior's members), one named group per annotation in name order;
    ``exclude`` names the columns that are not annotations."""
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
    """For the fit's log: how the smooth of group ``name`` shifts each class's log prior variance, averaged over its members
    in each decade [10^k, 10^(k+1)) of ``lengths`` (bp), for the classes that reach two decades. Empty where the prior has
    no such group. A class's shifts average to zero, since its density carries the level."""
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
    """The columns kept, in order: one enters when the Gram of the kept columns with it has its least eigenvalue above
    eps p max(largest, 1), the bound ``scale_mixture_prior`` tests, ``largest`` of the whole design's Gram."""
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
