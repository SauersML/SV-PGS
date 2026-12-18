"""The columns over which a law of effects is learned (``LawColumns``): each record's frequency, whether it is a structural variant and how long, its kind, and the annotations of the variant table.

A missing value is a state of its own: one more level of a factor, one more column of a quantity. A column is left out where those before it already say it."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Callable, Mapping, NamedTuple, Sequence

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray
from sv_pgs.config import VariantClass
from sv_pgs.effect_law import CODING, FREQUENCY_SLOPE, TRAIT, OwnColumns
from sv_pgs.gene_changes import CODING_BASE, OTHER_PROTEIN, OUTSIDE, SAME_PROTEIN
from sv_pgs.finished import named_digest
from sv_pgs.memory_broker import HOST_PIECE_BYTES
from sv_pgs.variant_typing import COMMUNITY_SV_MINIMUM_LENGTH

_EPSILON = float(np.finfo(np.float64).eps)

LOG_SCALE_ANNOTATIONS = ("sv_length",)
"""Annotations that every law has already, on their log scale: lengths reach from 1 bp to megabases."""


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
        """``variance`` is Var(D), the stored dosage's among the ``people`` in units of an allele or a copy, and Var(G) = Var(D) / r^2 the true genotype's."""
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


def _screened(gram: F64Array, count: int) -> I64Array:
    """The columns kept, in order, from the Gram of all over ``count`` rows: one enters when the Gram of the kept columns with it has its least eigenvalue
    above eps p max(largest, 1), ``largest`` of the whole Gram."""
    size = gram.shape[0]
    largest = float(np.linalg.eigvalsh(gram)[-1]) if size else 0.0
    bound = _EPSILON * count * max(largest, 1.0)
    kept: list[int] = []
    for column in range(size):
        trial = [*kept, column]
        if float(np.linalg.eigvalsh(gram[np.ix_(trial, trial)])[0]) > bound:
            kept.append(column)
    return np.asarray(kept, dtype=np.int64)
