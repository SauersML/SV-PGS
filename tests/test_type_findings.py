"""``benchmarks.averages.type_findings``: what the types of records give the people, from products alone; and ``type_coverage``, how often its intervals hold."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from benchmarks.averages.type_coverage import coverage, moves
from benchmarks.averages.type_findings import between, said
from sv_pgs.effects_by_type import covariances


def test_the_products_give_the_covariances_that_the_people_have() -> None:
    rng = np.random.default_rng(3)
    records, people, draws, types = 1_100, 400, 6, 3
    codes, index = rng.integers(0, 9, (records, people)).astype(np.float64), rng.integers(0, types, records)
    codes -= codes.mean(axis=1, keepdims=True)
    effects = rng.normal(size=(draws, records)) * (rng.random(records) < 0.1)
    values = np.stack([codes[index == kind].T @ effects[:, index == kind].T for kind in range(types)])
    with ThreadPoolExecutor(3) as pool:
        found = between((codes @ codes.T).astype(np.float32), effects.astype(np.float32), index, types, people, pool)
    np.testing.assert_allclose(found, covariances(values), rtol=1e-4, atol=1e-4 * np.abs(found).max())


def test_a_law_says_what_its_columns_do_to_an_effects_expected_square() -> None:
    names, rare = ("frequency", "SV", "other"), -30.0
    draws = np.array([[rare, 0.0, 0.0, 0.0, 0.1, 1.0, 5.0, 0.2, 2.0, 7.0], [0.0, 0.0, 0.0, 0.0, 0.1, 1.0, 5.0, 0.2, 2.0, 7.0]])
    found = said(draws, names)
    np.testing.assert_allclose(found["frequency_power"], [-0.2, -0.25])
    np.testing.assert_allclose(found["structural_factor"], np.exp([3.0, 2.5]))


def row(trait: str, rounds: int, quantity: str, truth: float, mean: float, half: float, acting: int = 1, group: str = "deletion") -> dict[str, str]:
    """A row whose interval is ``half`` to each side of its mean at 90 %, twice that at 95 %."""
    points = {"at_0.025": mean - 2 * half, "at_0.05": mean - half, "at_0.5": mean, "at_0.95": mean + half, "at_0.975": mean + 2 * half}
    values = {"rounds": rounds, "share": 1, "truth": truth, "acting": acting, "mean": mean, "sd": half, "mean_1": mean, "mean_2": mean, **points}
    return {"trait": trait, "start": "few", "type": group, "quantity": quantity} | {name: str(value) for name, value in values.items()}


def test_coverage_counts_the_traits_whose_interval_holds_the_truth() -> None:
    rows = [row(trait, 60, "genetic_variance", 1.0, 1.0, 0.1, group="all") for trait in "abc"]
    rows += [row("a", 60, "share", 0.3, 0.25, 0.1), row("b", 60, "share", 0.3, 0.15, 0.1), row("c", 60, "share", 0.0, 0.0105, 0.01, acting=0)]
    found = {line[1:3]: line[3:] for line in coverage(rows)}
    np.testing.assert_allclose(found["acting: deletion", "share"], (2, 0.5, 1.0, 0.5, 0.0, 0.4 / 0.6, 0.4 / 0.6, 0.2 / 0.02**0.5))
    np.testing.assert_allclose(found["deletion", "share"], (3, 2 / 3, 1.0, 1 / 3, 0.0, 0.4105 / 0.6, 0.4105 / 0.6, 0.1895 / 0.0201**0.5))
    assert found["nothing: deletion", "share"][:5] == (1, 1.0, 1.0, 0.0, 0.0)


def test_moves_are_counted_in_standard_deviations_of_the_draws() -> None:
    (line,) = moves([row("a", 9, "share", 0.3, 0.2, 0.1), row("a", 60, "share", 0.3, 0.25, 0.1)])
    assert line[:5] == ("few", "9/1", "deletion", "share", 1)
    np.testing.assert_allclose(line[5:], (0.5, 0.5, 0.0), atol=1e-12)
