"""The people who carry one of the structural variants with the largest effects: how much better the arm that has those variants predicts them.

A rare variant with a large effect changes the prediction of few people, so an r^2 over everybody hardly shows it."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence

import numpy as np

from all_of_us.held_out import evaluated_counts, held_out_cells, partition_hidden, scored_folds
from all_of_us.held_out_comparison import mean_of, residualized, with_interval
from all_of_us.output_tables import SV_CARRIERS, Rows, shown_counts
from all_of_us.probability_calibration import proper_scores
from all_of_us.small_counts import reportable_count
from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray, U8Array

CARRIER_SHARE = 0.01
"""By hand, and set before any real outcome was read: variants are chosen until this share of the people in training carries one of them. Of 20,000
held-out people that is about 200, enough for a mean and few enough that everybody's r^2 can't show what they gain."""
RECORDS_AT_ONCE = 256
"""How many records are read together. The chosen ones are the same for any number."""


def chosen_carriers(records: Iterable[tuple[U8Array, float]], training: BoolArray) -> tuple[BoolArray, int]:
    """Who carries [people] one of the chosen records, and how many those are. ``records`` are each one's codes and codes per copy, from the largest
    effect down. A record is chosen if somebody in ``training`` carries it and no more than CARRIER_SHARE of them do, until that share carries a
    chosen one. Nearly every record chosen adds a carrier, so few are read. Whoever's rounded number of copies isn't the most common one in training
    carries the record, which holds for copy numbers too."""
    carriers, chosen, enough = np.zeros(training.size, dtype=bool), 0, CARRIER_SHARE * np.count_nonzero(training)
    for codes, unit in records:
        copies = np.rint(codes / unit).astype(np.int64)
        carried = copies != np.argmax(np.bincount(copies[training]))
        if 0 < np.count_nonzero(carried[training]) <= enough:
            carriers, chosen = carriers | carried, chosen + 1
            if np.count_nonzero(carriers[training]) >= enough:
                break
    return carriers, chosen


def from_the_largest_effect(
    rows: I64Array, effects: F64Array, structural: BoolArray, codes_per_unit: NDArray, read: Callable[[I64Array], U8Array],
) -> Iterator[tuple[U8Array, float]]:
    """The codes and codes per copy of the ``structural`` ones among a model's store ``rows``, from the largest of their ``effects`` of one allele or
    copy down. ``read`` gives the codes of ascending rows."""
    candidates = np.flatnonzero(structural[rows])
    ordered = rows[candidates[np.argsort(-np.abs(effects[candidates]), kind="stable")]]
    for start in range(0, ordered.size, RECORDS_AT_ONCE):
        block = ordered[start : start + RECORDS_AT_ONCE]
        ascending = np.argsort(block)
        codes = read(block[ascending])
        yield from ((codes[place], float(codes_per_unit[row])) for place, row in zip(np.argsort(ascending), block))


def own_fold_carriers(
    models: Iterable[tuple[I64Array, F64Array, BoolArray, BoolArray]], people: int, structural: BoolArray, codes_per_unit: NDArray,
    read: Callable[[I64Array], U8Array],
) -> tuple[BoolArray, I64Array]:
    """Whether each of the ``people`` carries a record that the model which held them out has among the chosen ones, and each model's number of these. A model is
    its fitted store rows, their effects of one allele or copy, and the people it was trained on and held out."""
    carriers, numbers = np.zeros(people, dtype=bool), []
    for rows, effects, training, held_out in models:
        own, chosen = chosen_carriers(from_the_largest_effect(rows, effects, structural, codes_per_unit, read), training)
        carriers[held_out] = own[held_out]
        numbers.append(chosen)
    return carriers, np.array(numbers, dtype=np.int64)


def person_gains(targets: F64Array, covariates: F64Array, predicted: F64Array, binary: bool) -> F64Array:
    """How much better the second of two rows of ``predicted`` [2, people] is for each person of a fold: how much smaller its squared error is, over
    the variance that the covariates leave of the outcome, whose mean is about the gain in r^2; of a disease, whose predictions are logits, the
    gain in log likelihood. NaN where a prediction isn't there."""
    if not np.all(np.isfinite(predicted)):
        return np.full(targets.size, np.nan)
    if binary:
        without, with_them = (proper_scores(targets, logits)["log_loss"] for logits in predicted)
        return without - with_them
    without, with_them = (targets - predicted) ** 2
    return (without - with_them) / np.mean(residualized(targets, covariates) ** 2)


def carrier_rows(
    trait: str, targets: F64Array, covariates: F64Array, families: I64Array, folds: I64Array, evaluated: Sequence[int], predicted: F64Array, binary: bool,
    carriers: BoolArray, numbers: Sequence[int],
) -> Rows:
    """One trait's rows of SV_CARRIERS over the held-out people, whose ``targets`` are finite, in the folds that its accuracy is read on."""
    _cell, _level, everybody = held_out_cells(np.isfinite(targets), folds, evaluated, {})[0]
    observed, gains = np.zeros(targets.size, dtype=bool), np.full(targets.size, np.nan)
    for rows in scored_folds(everybody, targets, binary):
        observed[rows] = True
        gains[rows] = person_gains(targets[rows], covariates[rows], predicted[:, rows], binary)
    cells = [cell for cell in held_out_cells(observed, folds, evaluated, {"carriers": np.where(carriers, "yes", "no").tolist()}) if cell[0] != "fold"]
    hidden, lines = partition_hidden(cells, targets, binary), []
    for cell, level, held in cells:
        counts, shown = shown_counts(*evaluated_counts(held.folds, targets, binary), hidden.get((cell, level)))
        values: tuple[float, ...] = ()
        if shown:
            rows = np.concatenate(held.folds)
            mean = mean_of(gains[rows], families[rows])
            values = with_interval(mean.estimate, mean.standard_error)
        metric = "log_likelihood_gain" if binary else "squared_error_reduction"
        lines.append(SV_CARRIERS.row(trait, cell, level, *counts, metric, ";".join(map(reportable_count, numbers)), *values))
    return lines
