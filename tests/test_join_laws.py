"""What many traits' laws say about the law of each (``benchmarks.averages.join_laws``)."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from benchmarks.averages import join_laws, learn_law
from benchmarks.averages.join_laws import Alone, Traits, _under, crowd, named, told
from benchmarks.averages.learn_law import known_of
from sv_pgs.effect_law import PRIOR_SPREAD

COLUMNS = 2


def _traits(numbers: np.ndarray, precision: np.ndarray, rng: np.random.Generator) -> Traits:
    """Traits whose own evidence is normal around their ``numbers`` with some error, more exact by ``precision``, and not the same in all directions."""
    size = numbers.shape[1]
    turned = rng.standard_normal((len(numbers), size, 4 * size)) / np.sqrt(4 * size)
    matrix = turned @ turned.transpose(0, 2, 1) * precision[:, None, None]
    return Traits(matrix, np.einsum("tij,tj->ti", matrix, numbers) + np.einsum("tij,tj->ti", np.linalg.cholesky(matrix), rng.standard_normal(numbers.shape)))


def test_the_evidence_is_the_integral_over_the_numbers() -> None:
    rng = np.random.default_rng(1)
    traits = _traits(rng.standard_normal((3, 2)), np.array([1.0, 5.0, 20.0]), rng)
    middle, spread = np.array([[0.3, -0.5], [0.0, 1.0]]), np.array([[0.7, 1.2], [0.3, 0.5]])
    steps = np.linspace(-9.0, 9.0, 1201)
    grid = np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1).reshape(-1, 2)
    found, means, _back = _under(traits, middle, spread)
    for t in range(3):
        own = -0.5 * np.einsum("gi,ij,gj->g", grid, traits.matrix[t], grid) + grid @ traits.linear[t]
        for p in range(2):
            density = np.exp(own - 0.5 * np.square((grid - middle[p]) / spread[p]).sum(axis=1) - np.log(spread[p]).sum() - np.log(2.0 * np.pi)) * (steps[1] - steps[0]) ** 2
            assert found[t, p] == pytest.approx(np.log(density.sum()), abs=1e-6)
            assert means[t, p] == pytest.approx(density @ grid / density.sum(), abs=1e-6)


def test_a_slope_with_a_sampling_error_says_less_and_a_traits_own_numbers_are_integrated_out() -> None:
    rng = np.random.default_rng(4)
    exact = _traits(rng.standard_normal((2, 6)), np.array([4.0, 9.0]), rng)
    root = rng.standard_normal((2, 6, 6))
    error, numbers = root @ root.transpose(0, 2, 1), rng.standard_normal((2, 6))
    found = Traits.of(exact.matrix, exact.linear, error, numbers)
    own, shared, wide = [1, 3], [0, 2, 4, 5], PRIOR_SPREAD[[1, 3]] ** -2.0
    for t in range(2):
        inverse = np.linalg.inv(exact.matrix[t])
        precision = np.linalg.inv(inverse + inverse @ error[t] @ inverse)
        linear = precision @ inverse @ exact.linear[t]
        precision[own, own] += wide
        linear[own] += wide * numbers[t, own]
        covariance = np.linalg.inv(precision)
        np.testing.assert_allclose(np.linalg.inv(found.matrix[t]), covariance[np.ix_(shared, shared)], rtol=1e-8)
        np.testing.assert_allclose(np.linalg.solve(found.matrix[t], found.linear[t]), (covariance @ linear)[shared], rtol=1e-8)


def test_laws_whose_numbers_mean_different_things_are_not_joined(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With laws as ``learn_law`` saves them."""
    rng, count = np.random.default_rng(6), 30
    records = {"annotation_names": np.array([], dtype=str), "kind": np.arange(count) % 5, "sv_length": 50 + np.arange(count)}
    design, columns, base = learn_law.columns_of(records, rng.uniform(0.01, 0.5, count), 0.012)
    size = 4 + 2 * len(design.names)
    whole = _traits(rng.standard_normal((2, size)), np.array([5.0, 9.0]), rng)

    def join(**other: object) -> dict[str, object]:
        files = [tmp_path / f"{name}.few.npz" for name in ("a_0", "b_0")]
        for at, file in enumerate(files):
            found = {"numbers": np.zeros(size), "draws": rng.standard_normal((50, size)), "matters": np.ones(len(design.names)), "seconds": 0.0, "matrix": whole.matrix[at], "linear": whole.linear[at],
                     "linear_error": 0.1 * np.eye(size)}
            learn_law.write(file, found, replace(design, **other) if at else design, columns, base, 1000, np.full(count, 900.0), "samples", 0.5)
        monkeypatch.setattr("sys.argv", ["join_laws", str(tmp_path / "known.json"), *map(str, files)])
        join_laws.main()
        return json.loads((tmp_path / "known.json").read_text())

    monkeypatch.setattr(join_laws, "crowd", lambda traits, alone, odd, seed: crowd(traits, alone, odd, seed, 40, 10))
    assert {name: set(prior) for name, prior in join().items()} == dict.fromkeys(("a_0", "b_0"), {"log odds of acting", "log width", *design.names})
    for what, other in {"names": design.names[::-1], "means": design.means + 0.1, "spreads": 2.0 * design.spreads, "level": design.level + 0.1, "middle_length": design.middle_length + 1.0}.items():
        with pytest.raises(ValueError, match=f"b_0 .*: other {what}$"):
            join(**{what: other})


def test_a_trait_is_told_what_the_others_share_and_an_odd_one_keeps_its_wide_prior(tmp_path: Path) -> None:
    rng, alone = np.random.default_rng(2), Alone.of(COLUMNS)
    size = alone.middle.size
    middle, spread = alone.middle + np.array([1.0, 0.3, 1.5, 0.0, 0.8, 0.0]), np.full(size, 0.2)
    numbers = middle + spread * rng.standard_normal((40, size))
    numbers[0, 0] -= 7.0  # few acting records, ordinary columns
    traits = _traits(numbers, np.full(40, 30.0), rng)
    everybody = crowd(traits, alone, True, 3, 600, 100)
    error = np.hypot(everybody.middles.std(axis=0), 1e-3)
    assert np.all(np.abs(everybody.middles.mean(axis=0) - middle) < 4.0 * error)
    assert np.all(everybody.spreads.mean(axis=0) < 0.45)
    of_first, of_second = (crowd(Traits(np.delete(traits.matrix, at, axis=0), np.delete(traits.linear, at, axis=0)), alone, True, 3, 600, 100) for at in (0, 1))
    odd, ordinary = told(traits, 0, of_first, alone, True), told(traits, 1, of_second, alone, True)
    assert odd[2][0] > 0.95 and odd[2][1] < 0.3 and ordinary[2].max() < 0.3
    assert odd[1][0] > 2.0 and ordinary[1][0] < 1.5
    assert odd[1][2:].max() < 0.7
    # In the normal form nothing of a trait's own evidence is in what it is told.
    moved = Traits(traits.matrix, traits.linear + np.where(np.arange(40)[:, None] == 1, 50.0, 0.0))
    for one, other in zip(told(traits, 1, of_second, alone, False), told(moved, 1, of_second, alone, False)):
        np.testing.assert_array_equal(one, other)
    file, columns = tmp_path / "known.json", ["SV", "conserved"]
    file.write_text(json.dumps({"a_0": named(ordinary[0], ordinary[1], columns)}))
    known = known_of(file, "a_0", columns)
    assert known is not None
    assert np.isnan(known[:, [1, 3]]).all()
    np.testing.assert_allclose(known[:, [0, 2, 4, 5, 6, 7]], ordinary[:2], atol=1e-5)


def test_without_other_traits_a_trait_has_its_wide_prior() -> None:
    alone = Alone.of(COLUMNS)
    size = alone.middle.size
    nobody = crowd(Traits(np.zeros((0, size, size)), np.zeros((0, size))), alone, False, 5, 4000, 100)
    middle, spread, _apart = told(Traits(np.eye(size)[None], np.zeros((1, size))), 0, nobody, alone, False)
    assert np.all(np.abs(middle - alone.middle) < 0.1 * alone.spread)
    # The middle's and the spread's prior are both as wide as that of a trait on its own.
    assert spread == pytest.approx(np.sqrt(2.0) * alone.spread, rel=0.1)
