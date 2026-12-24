"""The effects of variants as they were typed (``benchmarks.as_typed``)."""
import numpy as np
import pytest

from benchmarks import drivers, variant_effects
from benchmarks.as_typed import Linked, best_effects, explained, linked, shares, taper
from tests.test_drivers import haplotypes  # noqa: F401  a fixture


def typed(alleles: np.ndarray, frequency: np.ndarray, quality: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Dosages as ``benchmarks.simulate.imputed`` makes them, not rounded."""
    known = np.where(rng.random(alleles.shape) < quality[:, None], alleles, frequency[:, None])
    return known[:, 0::2] + known[:, 1::2]


def test_they_are_what_a_regression_on_very_many_people_finds() -> None:
    rng = np.random.default_rng(1)
    people, variants = 200_000, 6
    shared = rng.normal(size=(variants, 2 * people))
    shared = np.cumsum(shared, axis=0) / np.sqrt(np.arange(1, variants + 1))[:, None]  # neighbours are alike
    alleles = (shared > np.array([0.3, 0.8, 1.2, 0.0, 1.6, 0.5])[:, None]).astype(float)
    frequency, quality = alleles.mean(axis=1), np.array([0.98, 0.5, 0.99, 0.97, 0.7, 1.0])
    genotypes, dosages = alleles[:, 0::2] + alleles[:, 1::2], typed(alleles, frequency, quality, rng)
    effects = np.array([[0.0, 1.0, 0.0, 0.2, 0.0, -0.3], [0.5, 0.0, 0.1, 0.0, 1.0, 0.0]]).T

    of_all = linked(genotypes, quality, frequency, np.empty((people, 0)))
    best = best_effects(of_all, quality, effects)
    centred = dosages - dosages.mean(axis=1, keepdims=True)
    genetic = effects.T @ genotypes
    found = np.linalg.solve(centred @ centred.T, centred @ (genetic - genetic.mean(axis=1, keepdims=True)).T)
    np.testing.assert_allclose(best, found, atol=0.01)

    predicted = found.T @ centred
    np.testing.assert_allclose(explained(of_all, quality, effects, best), predicted.var(axis=1) / genetic.var(axis=1), atol=0.01)
    own = found[1:3].T @ centred[1:3]
    np.testing.assert_allclose(shares(of_all, quality, best, np.array([False, True, True, False, False, False])), np.mean(own * predicted, axis=1) / predicted.var(axis=1), atol=0.01)


@pytest.mark.parametrize("neighbours", [1, 40])
@pytest.mark.parametrize("typed_r2", [0.98, 0.9, 0.5])
def test_neighbours_take_over_what_the_closed_form_for_one_variant_says(typed_r2: float, neighbours: int) -> None:
    """A variant whose typing has an r2 of q and whose neighbours, typed without error, tell R of it together keeps a = (1 - R) / (1 / q - R), and they get (1 - a) R (``results/sv_neighbours``)."""
    mixed = np.random.default_rng(neighbours).normal(size=(neighbours + 1, 2 * neighbours + 5))
    covariance = mixed @ mixed.T
    variance, told = covariance[0, 0], covariance[0, 1:] @ np.linalg.solve(covariance[1:, 1:], covariance[1:, 0]) / covariance[0, 0]
    alone = np.eye(neighbours + 1)[:, :1]
    quality = 1 - (1 - typed_r2) * alone[:, 0]
    people = Linked(covariance, quality * (1 - quality) * variance)
    best = best_effects(people, quality, alone)

    given = best[:, 0] * quality * covariance[:, 0] / variance
    kept = (1 - told) / (1 / typed_r2 - told)
    assert given[0] == pytest.approx(kept, abs=1e-4)
    assert given[1:].sum() == pytest.approx((1 - kept) * told, abs=1e-4)
    assert explained(people, quality, alone, best)[0] == pytest.approx(kept + (1 - kept) * told, abs=1e-4)
    assert shares(people, quality, best, alone[:, 0] == 1)[0] == pytest.approx(kept / (kept + (1 - kept) * told), abs=1e-4)


def test_a_taper_leaves_a_covariance_a_covariance() -> None:
    rng = np.random.default_rng(2)
    place, few = np.sort(rng.random(300)) * 20, rng.normal(size=(300, 40))
    kept = taper(place, 1.5)
    assert np.all(kept[np.abs(place[:, None] - place) >= 3] == 0) and np.allclose(np.diag(kept), 1)
    assert np.linalg.eigvalsh(kept * (few @ few.T))[0] > -1e-9


def test_covariates_are_taken_out_even_if_they_repeat_each_other() -> None:
    rng = np.random.default_rng(3)
    group = rng.integers(0, 2, 5_000)
    genotypes = rng.binomial(2, np.where(group, 0.6, 0.1), size=(2, 5_000))
    both = np.column_stack([group, 1 - group])
    frequency, quality = genotypes.mean(axis=1) / 2, np.ones(2)
    apart, together = linked(genotypes, quality, frequency, both).covariance, linked(genotypes, quality, frequency, np.empty((5_000, 0))).covariance
    assert abs(apart[0, 1]) < 0.02 < 0.2 < together[0, 1]


def test_a_row_has_the_truth_about_the_variants_as_they_were_typed(haplotypes, tmp_path) -> None:  # noqa: F811
    found = {}
    for error in (0.0, 0.6):
        knobs = drivers.setting(0) | {"records": 300, "people": 1_000, "traits": 1, "cases": 0.0, "heritability": 0.5, "causal": 1.0, "sv_variance": 0.5, "sv_error": error}
        study = drivers.simulate(knobs, 1)
        draws = np.repeat(study.effects.reshape(1, -1), 20, axis=0)
        np.savez(tmp_path / "kept.npz", effects=study.effects, trait0_effects=draws)
        line = {"knobs": knobs, "seed": 1, "point": 0, "moved": [], "best": [{"apart": 1.0}]}
        rows, _ = variant_effects.studied(tmp_path / "kept.npz", line, "best", None)
        assert all(np.isfinite(row.typed) == row.quantity.startswith(variant_effects.OVER_PEOPLE) for row in rows if np.isfinite(row.truth))
        found[error] = [(row.truth, row.typed) for row in rows if row.quantity.startswith(variant_effects.OVER_PEOPLE) and row.truth > 0.01]
    assert found[0.0] and found[0.6]
    # The usual difference: also at no error a few small variants are typed badly by chance, and what they carry may differ by any factor. Of 15 studies the first was .15 at most and the second .34 at least.
    well, badly = (np.median([abs(typed / truth - 1) for truth, typed in found[error]]) for error in (0.0, 0.6))
    assert well < 0.2 < badly
