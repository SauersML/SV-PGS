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
from functools import cached_property
from typing import Callable, Mapping, NamedTuple, Sequence

import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline

from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray
from sv_pgs.config import VariantClass
from sv_pgs.effect_law import CODING, FREQUENCY_SLOPE, TRAIT, OwnColumns
from sv_pgs.gene_changes import CODING_BASE, OTHER_PROTEIN, OUTSIDE, SAME_PROTEIN
from sv_pgs.finished import named_digest
from sv_pgs.memory_broker import HOST_PIECE_BYTES
from sv_pgs.scale_mixture import AnnotationGroup, _sum_to_zero_rows
from sv_pgs.variant_typing import COMMUNITY_SV_MINIMUM_LENGTH

_EPSILON = float(np.finfo(np.float64).eps)
# A cubic spline: f'' continuous and piecewise linear, the lowest degree whose roughness integral f''^2 is finite and
# whose penalty null space is exactly the linear functions.
_SPLINE_DEGREE = 3
# Chosen by hand, until this replaces it: a rich basis with a learned roughness penalty instead of quartile knots.
_INTERIOR_KNOTS = (0.25, 0.5, 0.75)

LOG_SCALE_ANNOTATIONS = ("sv_length",)
"""Annotations that enter on their log scale: lengths reach from 1 bp to megabases, and a smooth of the raw length would be
nearly linear over all structural variants."""
FREQUENCY = "log_genotype_variance"
"""The annotation of the frequency function: log Var(G_j), G_j the record's true genotype."""
RARE_VARIANCE = 0.012
"""The variance of a genotype whose rarer allele has a frequency of .6 %, below which an effect's size hardly depends on frequency in the simulations
of selection of Schoech et al. 2019. Neither paper of ``FREQUENCY_SLOPE`` has a measurement in people for rare variants alone."""


def structural_records(labels: Sequence[str], class_index: I64Array, lengths: F64Array) -> BoolArray:
    """The records that are structural variants: of ``COMMUNITY_SV_MINIMUM_LENGTH`` bases or more, or of a length that isn't known, which only a
    symbolic record's is, and neither single bases nor tandem repeats."""
    never = np.isin(labels, (VariantClass.SNV.value, VariantClass.STR_VNTR_REPEAT.value))
    return ~never[class_index] & ~(np.asarray(lengths, dtype=np.float64) < COMMUNITY_SV_MINIMUM_LENGTH)


_KINDS = ("repeat", "indel")


def small_kinds(labels: Sequence[str], class_index: I64Array, lengths: F64Array) -> dict[str, BoolArray]:
    """Which records are of ``_KINDS``: a tandem repeat of any length, or a change of less than ``COMMUNITY_SV_MINIMUM_LENGTH`` bases that is neither
    a single base nor a repeat nor a copy number. What is neither and no structural variant counts as a single base."""
    repeat = np.isin(labels, (VariantClass.STR_VNTR_REPEAT.value,))
    never = repeat | np.isin(labels, (VariantClass.SNV.value, VariantClass.COPY_NUMBER.value))
    return dict(zip(_KINDS, (repeat[class_index], ~never[class_index] & (np.asarray(lengths, dtype=np.float64) < COMMUNITY_SV_MINIMUM_LENGTH))))


def frequency_annotation(log_genotype_variance: np.ndarray) -> dict[str, np.ndarray]:
    """The frequency function as an annotation. With s the slope a fit starts from (``effect_law.FREQUENCY_SLOPE``), its linear coefficient c
    spans the alpha models among common variants, Var(b_j) proportional to Var(G_j)^(s + c): s + c = 0 is one prior variance per allele, -1 one
    per standardized true genotype. Among rare ones the start is flat (``RARE_VARIANCE``)."""
    return {FREQUENCY: np.asarray(log_genotype_variance, dtype=np.float64)}


def checked_log_reliability(values: NDArray, source: str) -> F64Array:
    """The records' log r^2, each at most 0: -inf where the stored column says nothing about the genotype, and the fit leaves the
    record out. Anything else is refused. The fit selects by finiteness, so a NaN would pass for such a record."""
    offsets = np.asarray(values, dtype=np.float64)
    invalid = ~(offsets <= 0.0)
    if invalid.any():
        first = int(np.flatnonzero(invalid)[0])
        raise ValueError(
            f"{source}: every record's log reliability must be <= 0, a log r^2 with r^2 in [0, 1]; "
            f"record {first} has {offsets[first]} ({int(invalid.sum())} of {offsets.size} records)"
        )
    return offsets


def standardized_terms(code_scales: NDArray, codes_per_unit: NDArray, log_reliability: NDArray) -> tuple[F64Array, F64Array]:
    """(offset, log Var(G)) of the prior's columns from their training code SDs, codes per raw unit and log r^2: how a measured genotype
    column enters the prior, its unit and its reliability, once.

    The effect b_j of one unit of the true genotype G_j, an ALT allele or a copy, has the prior variance tau_j^2. The fit sees the
    stored column D_j standardized, and D_j is taken as a calibrated mean of G_j (``measurement_model``). So the standardized
    column's coefficient is beta_j = sd(D_j) b_j, with

        Var(beta_j) = Var(D_j) tau_j^2 = r_j^2 Var(G_j) tau_j^2,   r_j^2 = Corr(G_j, D_j)^2 = Var(D_j) / Var(G_j).

    Var(D_j) already carries the lost information: a further log r_j^2 in the prior would shrink a poorly measured column twice.
    r_j^2 enters only through Var(G_j) = Var(D_j) / r_j^2, the argument of the prior's frequency function.

    The offset is log Var(D_j) less its largest over the columns: a constant shift of every column's log prior variance,
    which the class densities' common location carries, so every offset stays at or below 0."""
    scales = np.asarray(code_scales, dtype=np.float64) / codes_per_unit
    if not np.all(scales > 0.0):
        raise ValueError("every member needs a positive training spread")
    log_variance = 2.0 * np.log(scales)
    return log_variance - np.max(log_variance, initial=-np.inf), log_variance - log_reliability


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
    interior = np.quantile(distinct, _INTERIOR_KNOTS)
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


def most_columns(annotations: Mapping[str, np.ndarray], annotation_legends: Mapping[str, Sequence[str]], exclude: Sequence[str] = ()) -> int:
    """The most columns that ``annotation_design`` can make of these annotations and the frequency function: a contrast for each level of a factor but
    one, the missing values a level of their own, or a line, a spline's rough directions and the missing values."""
    # The spline has a function more than its knots and its degree, and two of them are lines.
    smooth = 1 + (len(_INTERIOR_KNOTS) + _SPLINE_DEGREE - 1) + 1
    return smooth + sum(len(annotation_legends[name]) if name in annotation_legends else smooth for name in annotations if name not in exclude)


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
    centred = _class_centred(design, classes)
    kept = _screened(centred.T @ centred, variant_count)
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


_ALWAYS = ("frequency", "SV", "SV length")
"""The columns that every learned law has, in this order."""


class _LawColumn(NamedTuple):
    name: str
    at: Callable[[I64Array | slice], np.ndarray]
    """The values at some of all records."""
    mean: float
    spread: float = 1.0
    """What they are divided by."""
    known: tuple[float, float] = (np.nan, np.nan)
    """The mean and the standard deviation of the published prior of the log of its factor, NaN where none is."""


def _law_annotation(name: str, values: np.ndarray, legend: Sequence[str] | None) -> list[_LawColumn]:
    """An annotation's columns for a learned law but those that are constant: of a factor one for each level but the most common, a missing value being a
    level; of a quantity its values, the mean of the known ones where it is missing, and then a second column that says where. One with other values than 0 and 1
    is divided by the standard deviation of the known ones, so that the prior of its number doesn't depend on the unit."""
    if legend is not None:
        codes = np.asarray(values).astype(np.int64)
        level = np.where((codes < 0) | (codes >= len(legend)), len(legend), codes).astype(np.min_scalar_type(len(legend)))
        counts = np.bincount(level, minlength=len(legend) + 1)
        # What is published compares with a variant outside exons, so it holds where the levels do.
        published = dict.fromkeys((SAME_PROTEIN, CODING_BASE, OTHER_PROTEIN), CODING) if name == "gene_change" and [*legend, "missing"][np.argmax(counts)] == OUTSIDE else {}
        return [
            _LawColumn(f"{name} {label}", lambda rows, code=code: level[rows] == code, counts[code] / len(level), known=published.get(label, (np.nan, np.nan)))
            for code, label in enumerate([*legend, "missing"]) if counts[code] and code != np.argmax(counts)
        ]
    known = np.isfinite(values)
    if not known.any():
        return []
    of_known = values if known.all() else values[known]
    middle, found = float(of_known.mean(dtype=np.float64)), []
    spread = 1.0 if np.all((of_known == 0) | (of_known == 1)) else float(of_known.std(dtype=np.float64))
    if of_known.min() < of_known.max() and 0.0 < spread < np.inf:
        found.append(_LawColumn(name, values.__getitem__ if known.all() else lambda rows: np.where(known[rows], values[rows], middle), middle, spread))
    if not known.all():
        found.append(_LawColumn(f"{name} missing", lambda rows: ~known[rows], np.count_nonzero(~known) / len(known)))
    return found


def _unsaid(always: Sequence[_LawColumn], later: Sequence[_LawColumn], count: int) -> list[_LawColumn]:
    """Those of the ``later`` columns, over ``count`` records, that the ones before them don't already say, in order."""
    if not later:
        return []
    found = [*always, *later]
    means, gram = np.array([column.mean for column in found]), np.zeros((len(found), len(found)))
    step = max(HOST_PIECE_BYTES // (means.itemsize * len(found)), 1)
    for first in range(0, count, step):
        piece = np.stack([column.at(slice(first, first + step)) for column in found], axis=1) - means
        gram += piece.T @ piece
    # Each column at length 1, so that a level of a few records isn't rounding beside a quantity in large units.
    size = np.sqrt(np.where(np.diagonal(gram) > 0.0, np.diagonal(gram), 1.0))
    return [found[column] for column in _screened(gram / np.outer(size, size), count) if column >= len(always)]


@dataclass(frozen=True)
class LawColumns:
    """The columns over which the laws of the effects are learned from samples, made of all records that the traits have between them. Every trait has the same
    ones in the same order, less the same means, and the same record is the average one: so a number of a law means the same in every trait.

    "frequency" is log Var(G). An effect of one unit of G has a variance that goes with Var(G) to the published power, so its number is how far a trait is from
    that. "SV" is the step to a structural variant. "SV length" is the log of its length, and the mean of theirs for every other record
    and where the length isn't known, so that the step keeps its own number. "repeat" and "indel" are the steps to a tandem repeat and to a short insertion or
    deletion (``small_kinds``), so every step is from a single base. Then come the columns of the annotations, a factor's by its legend, a quantity in units of
    its standard deviation, and a yes or no as 0 or 1. Of all but the first three there is none that is constant or that those before it already say.

    A law's numbers go with the ``means``, ``spreads`` and ``level``: whoever keeps the numbers has to keep these too."""

    names: tuple[str, ...]
    means: F64Array
    spreads: F64Array
    """What every column is divided by once its mean is taken off."""
    level: float
    """The log of the scale's mean."""
    known: F64Array
    """What is known of a law's numbers before any trait, as ``effect_law.Update`` takes it [2, numbers]. Half of a published factor is in how often a variant acts and half in how much, each on its own."""
    others: F64Array
    """Those after the frequency, of all records [records, columns - 1]: every trait has these, less their means and over their spreads."""
    _log_reliability: F64Array

    @classmethod
    def of(
        cls, variance: F64Array, people: int, log_reliability: F64Array, structural: BoolArray, lengths: np.ndarray, kinds: Mapping[str, BoolArray],
        annotations: Mapping[str, np.ndarray], legends: Mapping[str, Sequence[str]],
    ) -> LawColumns:
        """``variance`` is Var(D), the stored dosage's among the ``people`` in units of an allele or a copy, and Var(G) = Var(D) / r^2 the true genotype's
        (``standardized_terms``)."""
        length, known = np.log(np.maximum(np.asarray(lengths, dtype=np.float64), 1.0)), structural & np.isfinite(lengths)
        middle = float(length[known].sum() / max(np.count_nonzero(known), 1))
        fixed = ((structural, float(structural.mean())), (np.where(known, length, middle), middle))
        always = [_LawColumn(name, values.__getitem__, mean) for name, (values, mean) in zip(_ALWAYS[1:], fixed)]
        later = [column for name, values in kinds.items() for column in _law_annotation(name, values, None)]
        later += [column for name, values in annotations.items() if name not in LOG_SCALE_ANNOTATIONS for column in _law_annotation(name, values, legends.get(name))]
        columns = (*always, *_unsaid(always, later, len(variance)))
        others = np.empty((len(variance), len(columns)))
        for place, column in enumerate(columns):
            others[:, place] = column.at(slice(None))
        means, spreads = (np.array([getattr(column, what) for column in columns]) for what in ("mean", "spread"))
        others -= means
        others /= spreads
        frequency, scale = _frequency_and_scale(variance, people, log_reliability)
        middle, width = np.array([(np.nan, np.nan), *(column.known for column in columns)]).T
        half = np.stack([0.5 * middle, np.sqrt(0.5) * width])
        return cls(
            names=(_ALWAYS[0], *(column.name for column in columns)), means=np.append(frequency.mean(), means), spreads=np.append(1.0, spreads),
            level=float(np.log(np.exp(scale).mean())), known=np.hstack([np.full((2, len(TRAIT)), np.nan), half, half]), others=others, _log_reliability=log_reliability,
        )

    @cached_property
    def digest(self) -> str:
        """Names what all traits have in common."""
        return named_digest({"names": np.array(self.names), "others": self.others})

    def at(self, rows: I64Array | slice, variance: F64Array, people: int) -> tuple[OwnColumns, F64Array]:
        """A trait's columns and every record's log scale where all their numbers are 0. ``rows``: the places of its records among all, for another one has 0 as its frequency and its scale;
        ``variance``: Var(D) of each among its own ``people``.

        The scale is that of the standardized dosage's effect and so has Var(D): with r^2 in it as well an imputed record would be shrunk twice. A column that is
        the same in all of a trait's records only adds to the numbers that every record has, and the trait tells no more than their sum."""
        (frequency, scale), found = _frequency_and_scale(variance, people, self._log_reliability[rows]), np.zeros((2, len(self.others)))
        found[0, rows], found[1, rows] = frequency - self.means[0], scale - self.level
        return OwnColumns(found[0], self.others), found[1]


def _frequency_and_scale(variance: F64Array, people: int, log_reliability: F64Array) -> tuple[F64Array, F64Array]:
    """No record counts as rarer than with one allele among the ``people``, for they can't say how much rarer it is. A faint dosage in one of them would lie so far outside on the straight line in
    the logarithms that a law a little steeper than the true one gives it any effect at all."""
    stored = np.log(variance)
    frequency = np.maximum(stored - log_reliability, np.log1p(-1.0 / people) - np.log(people))
    return frequency, stored + FREQUENCY_SLOPE[0] * frequency


def most_law_columns(annotations: Mapping[str, np.ndarray], legends: Mapping[str, Sequence[str]]) -> int:
    """The most columns that ``LawColumns`` can have with these annotations: of a factor one for each level but one, the missing values being a level, and of a quantity one and where
    it is missing."""
    return len(_ALWAYS) + len(_KINDS) + sum(len(legends[name]) if name in legends else 2 for name in annotations if name not in LOG_SCALE_ANNOTATIONS)


def smooth_shift_record(
    scale_design: F64Array, groups: Sequence[AnnotationGroup], theta: F64Array, name: str, class_index: I64Array, lengths: F64Array,
    class_labels: Sequence[str], places: I64Array | slice = slice(None),
) -> str:
    """For the fit's log, over the records at ``places`` of the design's: how the smooth of group ``name`` shifts each class's log prior variance, averaged over its members
    in each decade [10^k, 10^(k+1)) of ``lengths`` (bp), for the classes that reach two decades. Empty where the prior has
    no such group. A class's shifts average to zero, since its density carries the level."""
    columns = next((group.columns for group in groups if group.name == name), None)
    if columns is None:
        return ""
    shift = (scale_design[:, columns] @ np.asarray(theta, dtype=np.float64)[columns])[places]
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


def _screened(gram: F64Array, count: int) -> I64Array:
    """The columns kept, in order, from the Gram of all over ``count`` rows: one enters when the Gram of the kept columns with it has its least eigenvalue
    above eps p max(largest, 1), the bound ``scale_mixture_prior`` tests, ``largest`` of the whole Gram."""
    size = gram.shape[0]
    largest = float(np.linalg.eigvalsh(gram)[-1]) if size else 0.0
    bound = _EPSILON * count * max(largest, 1.0)
    kept: list[int] = []
    for column in range(size):
        trial = [*kept, column]
        if float(np.linalg.eigvalsh(gram[np.ix_(trial, trial)])[0]) > bound:
            kept.append(column)
    return np.asarray(kept, dtype=np.int64)
