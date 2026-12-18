"""``sv_carriers``: which structural variants are chosen, who carries one, and what their carriers gain."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from all_of_us.output_tables import SV_CARRIERS, write_tables
from all_of_us.sv_carriers import CARRIER_SHARE, RECORDS_AT_ONCE, carrier_rows, chosen_carriers, from_the_largest_effect, own_fold_carriers


def _alleles(people: int, *carriers: Sequence[int]) -> list[tuple[np.ndarray, float]]:
    """Records of which each one's ``carriers`` have one allele and nobody else any."""
    return [(np.where(np.isin(np.arange(people), list(who)), 127, 0).astype(np.uint8), 127.0) for who in carriers]


def test_variants_are_chosen_from_the_largest_effect_down_until_one_percent_carry_one() -> None:
    training = np.arange(1200) < 1000  # so 10 people in training are enough
    records = _alleles(1200, range(0, 11), range(1100, 1110), range(0, 4), range(2, 6), range(500, 507), range(700, 701))
    carriers, chosen = chosen_carriers(iter(records), training)
    # 11 carriers are too many for one variant, and nobody in training carries the second. The next two share 2 of their 6 carriers; the fifth takes
    # the set to 13, so the last isn't looked at.
    assert chosen == 3 and np.flatnonzero(carriers).tolist() == [*range(6), *range(500, 507)]
    # A list that ends before is what it is, and a person held out can carry a chosen variant.
    carriers, chosen = chosen_carriers(iter(_alleles(1200, [3, 1150])), training)
    assert chosen == 1 and np.flatnonzero(carriers).tolist() == [3, 1150]
    assert CARRIER_SHARE == 0.01


def test_who_carries_a_copy_number_or_an_imputed_allele_has_not_the_usual_number_of_copies() -> None:
    training = np.ones(1000, dtype=bool)
    copies = np.full(1000, 2)
    copies[:3], copies[3:5] = 3, 0
    carriers, chosen = chosen_carriers([((copies * 84).astype(np.uint8), 84.0)], training)
    assert chosen == 1 and np.flatnonzero(carriers).tolist() == [0, 1, 2, 3, 4]
    # An allele nearly everybody has twice: its carriers are those without two copies, and 1.6 round to two.
    dosage = np.full(1000, 2.0)
    dosage[:4] = [1.0, 0.0, 1.6, 1.4]
    carriers, _chosen = chosen_carriers([(np.rint(dosage * 127).astype(np.uint8), 127.0)], training)
    assert np.flatnonzero(carriers).tolist() == [0, 1, 3]


def test_records_come_by_the_size_of_their_effect_whatever_the_order_of_the_store() -> None:
    generator = np.random.default_rng(3)
    store = generator.integers(0, 255, size=(1000, 7), dtype=np.uint8)
    rows, effects = np.sort(generator.choice(1000, 700, replace=False)), generator.normal(size=700)
    structural, units, asked = generator.random(1000) < 0.8, generator.integers(1, 128, 1000), []

    def read(ascending: np.ndarray) -> np.ndarray:
        assert np.all(np.diff(ascending) > 0) and ascending.size <= RECORDS_AT_ONCE
        asked.append(ascending.size)
        return store[ascending]

    found = list(from_the_largest_effect(rows, effects, structural, units, read))
    expected = [row for _size, row in sorted((-abs(effect), row) for row, effect in zip(rows, effects) if structural[row])]
    np.testing.assert_array_equal([codes for codes, _unit in found], store[expected])
    assert [unit for _codes, unit in found] == units[expected].tolist() and sum(asked) == len(expected) and len(asked) > 1


def test_each_person_is_judged_by_the_model_that_held_them_out() -> None:
    people, store = 1000, np.zeros((2, 1000), dtype=np.uint8)
    store[0, [1, 501]], store[1, [2, 502]] = 127, 127
    first = np.arange(people) < 500
    models = [(np.array([0]), np.array([1.0]), ~first, first), (np.array([1]), np.array([1.0]), first, ~first)]
    carriers, numbers = own_fold_carriers(models, people, np.ones(2, dtype=bool), np.full(2, 127), lambda rows: store[rows])
    assert np.flatnonzero(carriers).tolist() == [1, 502] and numbers.tolist() == [1, 1]


@pytest.mark.parametrize("binary", [False, True])
def test_the_carriers_gain_stands_beside_everybody_s(tmp_path: Path, binary: bool) -> None:
    """The variants change the outcome of 200 carriers among 4,000 held-out people, and only the second arm knows it."""
    generator, people = np.random.default_rng(8), 8000
    folds, carriers = np.arange(people) % 2, np.arange(people) < 400
    covariates = np.column_stack([np.ones(people), generator.normal(size=people)])
    effect = np.where(carriers, 1.5, 0.0)
    if binary:
        targets = (generator.random(people) < 1.0 / (1.0 + np.exp(1.0 - effect))).astype(np.float64)
        predicted = np.vstack([np.full(people, -1.0), effect - 1.0])
    else:
        targets = covariates[:, 1] + effect + generator.normal(size=people)
        predicted = np.vstack([covariates[:, 1], covariates[:, 1] + effect])
    targets[folds == 1] = np.nan  # in training
    predicted[:, folds == 1] = np.nan

    def rows(who: np.ndarray, predicted: np.ndarray = predicted) -> dict[tuple[str, str], dict[str, str]]:
        lines = carrier_rows("trait", targets, covariates, np.arange(people) // 4, folds, (0,), predicted, binary, who, [37])
        assert not write_tables(tmp_path, {"sv_carriers.tsv": lines})["not_exportable"]
        return {line[1:3]: dict(zip(SV_CARRIERS.columns, line, strict=True)) for line in lines}

    found = rows(carriers)
    assert {key: row["n"] for key, row in found.items()} == {("all", "all"): "4000", ("carriers", "yes"): "200", ("carriers", "no"): "3800"}
    held = np.flatnonzero(carriers & (folds == 0))
    if binary:
        losses = [np.logaddexp(0.0, logits[held]) - targets[held] * logits[held] for logits in predicted]
        gain = np.mean(losses[0] - losses[1])
    else:
        read = folds == 0
        residual = targets[read] - np.polyval(np.polyfit(covariates[read, 1], targets[read], 1), covariates[read, 1])
        gain = np.mean((targets[held] - predicted[0, held]) ** 2 - (targets[held] - predicted[1, held]) ** 2) / np.mean(residual**2)
    yes, no, everybody = (found[key] for key in (("carriers", "yes"), ("carriers", "no"), ("all", "all")))
    assert float(yes["estimate"]) == pytest.approx(gain, rel=1e-5) and float(yes["ci_low"]) > 0.0 and float(no["estimate"]) == 0.0
    # Everybody's gain is the carriers', shared by all: 200 of 4,000.
    assert float(everybody["estimate"]) == pytest.approx(gain / 20.0, rel=1e-5)
    assert {row["chosen_variants"] for row in found.values()} == {"37"} and yes["metric"] == ("log_likelihood_gain" if binary else "squared_error_reduction")
    # 15 carriers are too few to be shown, and beside the total so is the number of the others.
    few = rows(np.arange(people) < 30)
    assert few["carriers", "yes"]["n"] == "1-20 (suppressed)" and few["carriers", "no"]["n"] == "suppressed" and few["all", "all"]["n"] == "4000"
    assert few["carriers", "yes"]["estimate"] == few["carriers", "no"]["estimate"] == "" and few["all", "all"]["estimate"] == everybody["estimate"]
    # Without frozen probabilities, or a prediction of an arm, there are counts and no gain.
    assert {row["estimate"] for row in rows(carriers, np.where(np.arange(2)[:, None] == 1, np.nan, predicted)).values()} == {""}
