"""``sv_pgs.related_traits``: yes/no traits of the same people learn from each other after their fits, and those that share nothing lose nothing."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import related_traits
from sv_pgs.binary_likelihood import logistic_expectations
from sv_pgs.config import TraitType
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.related_traits import Pairs, combined, odds_per_liability, with_relatives
from sv_pgs.saved_fit import FittedPeople
from tests.oracles import normal_law

DRAWS = 64


def _fitted(traits: int, people: int, records: int, relatives: float, rng: np.random.Generator, missing: float = 0.0) -> SimpleNamespace:
    """Ridge fits of yes/no traits, the even ones with 4 % cases and the others with 40 %. Traits 0 and 1 have effects of correlation ``relatives``, and every even trait has most of the rest of its
    liability in common with the next. A part of the people, ``missing``, has no label for trait 1."""
    genotypes = rng.standard_normal((2 * people, records))
    genotypes = (genotypes - genotypes[:people].mean(axis=0)) / genotypes[:people].std(axis=0)
    effects = rng.standard_normal((records, traits))
    effects[:, 1] = relatives * effects[:, 0] + np.sqrt(1.0 - relatives**2) * effects[:, 1]
    genetic = genotypes @ effects * np.sqrt(0.4 / records)
    common = np.repeat(rng.standard_normal((2 * people, traits // 2)), 2, axis=1)
    liability = genetic + np.sqrt(0.6) * (np.sqrt(0.8) * common + np.sqrt(0.2) * rng.standard_normal(genetic.shape))
    share = np.where(np.arange(traits) % 2 == 0, 0.04, 0.4)
    targets = (liability > np.quantile(liability, 1.0 - share, axis=0).diagonal())[:people].astype(np.float64)
    targets[rng.random(people) < missing, 1] = np.nan
    slope, scoring, fits, training = odds_per_liability(share), [], [], genotypes[:people]
    for trait in range(traits):
        counts = np.isfinite(targets[:, trait])
        cases = targets[counts, trait].mean()
        weight, spread = cases * (1.0 - cases), 0.4 / records * slope[trait] ** 2
        own = training[counts]
        inverse = np.linalg.inv(spread * own @ own.T + np.eye(len(own)) / weight)
        effect = spread * own.T @ (inverse @ ((targets[counts, trait] - cases) / weight))
        mixed = training @ own.T
        variance = np.maximum(spread * np.square(training).sum(axis=1) - spread**2 * np.einsum("pq,qr,pr->p", mixed, inverse, mixed, optimize=True), 0.0)
        alpha, error = np.array([np.log(cases / (1.0 - cases))]), 1.0 / np.sqrt(weight * len(own))
        scoring.append(ScoringModel(
            store_rows=np.arange(records), signed_means=np.zeros(records), signed_scales=np.ones(records), coefficients=effect, posterior_draws=normal_law(effect, np.full(records, np.sqrt(spread)), DRAWS),
            alpha=alpha, trait_type=TraitType.BINARY, predictive_intercept_shift=0.0, genetic_variance=float(variance[counts].mean()), covariate_draws=np.repeat(alpha[:, None], DRAWS, axis=1), covariate_spread=np.full((1, 1), error),
        ))
        fits.append(FittedPeople(training @ effect, training @ effect + alpha, np.where(counts, variance + error**2, 0.0), np.where(counts, weight, 0.0)))
    return SimpleNamespace(scoring=scoring, people=tuple(fits), groups=((np.arange(traits), np.arange(people)),), targets=targets, new=genotypes[people:], truth=genetic[people:], training=training)


def _better(fitted: SimpleNamespace, folder: Path) -> tuple[list[ScoringModel], np.ndarray]:
    """The new models, and each trait's change of r2 with the genetic values of new people."""
    models = with_relatives(fitted, np.ones((len(fitted.targets), 1)), np.zeros((len(fitted.scoring), 0), dtype=bool), fitted.targets, folder)

    def r2(scoring: list[ScoringModel]) -> np.ndarray:
        return np.array([np.corrcoef(fitted.new @ model.coefficients, truth)[0, 1] ** 2 for model, truth in zip(scoring, fitted.truth.T)])

    return models, r2(models) - r2(fitted.scoring)


@pytest.mark.parametrize("missing", (0.0, 0.3))
def test_a_rare_trait_learns_from_its_relative(tmp_path: Path, missing: float) -> None:
    fitted = _fitted(30, 2_000, 400, 0.9, np.random.default_rng(1), missing)
    models, change = _better(fitted, tmp_path)
    assert change[0] > 0.1
    assert change[1:].min() > -0.01
    # What the relative explains is no longer uncertain: of the part of the genetic variance that was open, the gain in r2 in new people. Nothing else changed for a trait without one.
    alone, before = np.sqrt(DRAWS / (DRAWS - 1)), np.corrcoef(fitted.new @ fitted.scoring[0].coefficients, fitted.truth[:, 0])[0, 1] ** 2
    gained = change[0] / (1.0 - before)
    assert 0.5 * gained < 1.0 - (models[0].draw_spread / alone) ** 2 < 1.5 * gained
    assert np.array([model.draw_spread for model in models[2:]]) == pytest.approx(np.full(28, alone), rel=0.05)
    for trait, (model, before, people) in enumerate(zip(models, fitted.scoring, fitted.people)):
        # The covariates' part takes up what the scores moved on average, at the likelihood's weights.
        moved = fitted.training @ (model.coefficients - before.coefficients) + model.alpha[0] - before.alpha[0]
        assert abs(np.sum(people.weights * moved)) < 1e-6 * np.sum(people.weights), trait


def test_traits_that_share_nothing_lose_nothing(tmp_path: Path) -> None:
    changes = np.concatenate([_better(_fitted(20, 2_000, 400, 0.0, np.random.default_rng(seed)), tmp_path)[1] for seed in range(3)])
    assert changes.mean() > -0.002
    assert changes.min() > -0.01


def test_the_predictive_keeps_the_share_of_cases(tmp_path: Path) -> None:
    fitted = _fitted(10, 1_000, 300, 0.9, np.random.default_rng(2))
    models, _change = _better(fitted, tmp_path)
    for trait, (model, people) in enumerate(zip(models, fitted.people)):
        left = (model.draw_spread**2 * (DRAWS - 1) / DRAWS) if model.draw_spread is not None else 1.0
        of_covariates = float(model.covariate_spread[0, 0] ** 2)
        assert model.genetic_variance == pytest.approx(left * (people.variance.mean() - of_covariates))
        predictor = fitted.training @ model.coefficients + model.alpha[0] + model.predictive_intercept_shift
        chance = logistic_expectations(predictor, np.full(predictor.shape, of_covariates + model.genetic_variance))[0]
        assert chance.mean() == pytest.approx(fitted.targets[:, trait].mean(), rel=1e-6)


def test_one_trait_alone_stays_as_it_is(tmp_path: Path) -> None:
    fitted = _fitted(2, 500, 100, 0.9, np.random.default_rng(3))
    fitted.people = (fitted.people[0], None)
    models = with_relatives(fitted, np.ones((500, 1)), np.zeros((2, 0), dtype=bool), fitted.targets, tmp_path)
    assert all(model is before for model, before in zip(models, fitted.scoring))


@pytest.mark.parametrize("fails", (False, True))
def test_the_finished_fits_stay_as_they_are(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: bool) -> None:
    """Whether the step succeeds or stops in the middle: its input is read-only, as ``saved_values.read`` gives it, and the same afterwards."""
    fitted = _fitted(4, 500, 100, 0.9, np.random.default_rng(4))
    arrays = [array for model in fitted.scoring for array in (model.coefficients, model.alpha, model.covariate_draws, model.covariate_spread)]
    arrays += [array for people in fitted.people for array in (people.predictor, people.variance, people.weights)]
    before, models = [array.copy() for array in arrays], list(fitted.scoring)
    for array in arrays:
        array.flags.writeable = False
    if fails:
        def stopped(*_arguments: object) -> None:
            raise FloatingPointError("stopped")

        monkeypatch.setattr(related_traits._Group, "_moved", stopped)
        with pytest.raises(FloatingPointError, match="stopped"):
            _better(fitted, tmp_path)
    else:
        better, _change = _better(fitted, tmp_path)
        assert all(model is not old for model, old in zip(better, models))
        del better  # a network disk keeps the deleted file of the new effects under another name for as long as they are mapped
    assert all(model is old for model, old in zip(fitted.scoring, models))
    for array, old in zip(arrays, before):
        np.testing.assert_array_equal(array, old)
    assert list(tmp_path.iterdir()) == []


def test_each_trait_is_freed_from_its_own_covariates_among_its_own_people() -> None:
    """Against the direct calculation, where every trait has copies of the covariates that are 0 for the people who don't count for it."""
    rng, people, traits = np.random.default_rng(5), 300, 4
    shared, counts = rng.standard_normal((people, 3)), rng.random((people, traits)) < 0.7
    covariates = np.column_stack([np.ones(people), *(shared * counts[:, [trait]] for trait in range(traits))])
    adjusted = np.column_stack([np.ones(traits, dtype=bool), np.repeat(np.eye(traits, dtype=bool), 3, axis=1)])
    genetic, residual = (shared @ rng.standard_normal((3, traits)) + rng.standard_normal((people, traits)) for _values in range(2))
    residual[~counts] = 0.0
    covariance, left = related_traits.beyond_covariates(genetic, residual, covariates, adjusted, counts)
    expected = np.zeros((traits, traits))
    for trait in range(traits):
        rows = np.flatnonzero(counts[:, trait])
        design = np.column_stack([np.ones(rows.size), shared[rows]])
        away = np.eye(rows.size) - design @ np.linalg.pinv(design)
        expected += genetic[rows].T @ away @ genetic[rows]
        np.testing.assert_allclose(left[rows, trait], away @ residual[rows, trait], atol=1e-10)
        assert not left[~counts[:, trait], trait].any()
    np.testing.assert_allclose(covariance, expected * people / counts.sum(), atol=1e-8)


def test_the_same_covariates_and_people_for_all_are_one_least_squares() -> None:
    rng, people, traits = np.random.default_rng(6), 300, 4
    design = np.column_stack([np.ones(people), rng.standard_normal((people, 3))])
    genetic, residual = (design @ rng.standard_normal((4, traits)) + rng.standard_normal((people, traits)) for _values in range(2))
    covariance, left = related_traits.beyond_covariates(genetic, residual, design, np.ones((traits, 4), dtype=bool), np.ones((people, traits), dtype=bool))
    beyond, expected = (values - design @ np.linalg.lstsq(design, values, rcond=None)[0] for values in (genetic, residual))
    np.testing.assert_allclose(covariance, beyond.T @ beyond, atol=1e-8)
    np.testing.assert_allclose(left, expected, atol=1e-10)


def test_the_same_trait_twice_has_bounded_weights() -> None:
    """Two traits with the very same score, each a perfect relative of the other, beside eight that share nothing."""
    own = np.full(10, 100.0)
    covariance, met = np.diag(own), np.diag(own)
    covariance[0, 1] = covariance[1, 0] = met[0, 1] = met[1, 0] = 100.0
    weights, chances = combined(Pairs(covariance, met, np.full(10, 10.0)))
    assert np.all(np.isfinite(weights)) and np.all(np.abs(weights) <= 1.0 + 1e-9)
    assert chances[0, 1] > 0.9 and weights[0, 0] + weights[0, 1] == pytest.approx(1.0, abs=0.15)
    assert np.diag(weights)[2:] == pytest.approx(np.ones(8), abs=0.05)


def test_the_law_s_own_mean() -> None:
    mean = np.array([0.3, -0.1, 0.0])
    assert normal_law(mean, np.array([0.2, 0.4, 0.1]), 8).means(0, 3) == pytest.approx(mean, abs=1e-12)


def test_each_trait_keeps_its_own_records_and_covariates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Trait 1's people say nothing about some of the records, and each of two traits adjusts for a column of its own."""
    rng = np.random.default_rng(4)
    fitted, says = _fitted(6, 1_000, 300, 0.9, rng), np.ones(300, dtype=bool)
    says[[0, *range(60, 70), 299]] = False
    model = fitted.scoring[1]
    arrays = {name: getattr(model, name)[says] for name in ("store_rows", "signed_means", "signed_scales", "coefficients")}
    fitted.scoring[1] = replace(model, posterior_draws=model.posterior_draws.subset(says), **arrays)
    genetic = fitted.training[:, says] @ arrays["coefficients"]
    fitted.people = (fitted.people[0], replace(fitted.people[1], genetic=genetic, predictor=genetic + model.alpha[0]), *fitted.people[2:])
    fitted.scoring = [replace(own, alpha=np.append(own.alpha, np.zeros(2)), covariate_draws=np.vstack([own.covariate_draws, np.zeros((2, DRAWS))]),
                              covariate_spread=np.vstack([own.covariate_spread, np.zeros((2, 1))])) for own in fitted.scoring]
    covariates, columns = np.column_stack([np.ones(1_000), rng.standard_normal((1_000, 2))]), np.zeros((6, 2), dtype=bool)
    columns[0, 0] = columns[1, 1] = True
    group = related_traits._Group.of(fitted.scoring, fitted.people, covariates, np.insert(columns, 0, True, axis=1), fitted.targets)
    dense = np.zeros((6, 300))
    for row, own in zip(dense, fitted.scoring):
        row[own.store_rows] = own.coefficients
    expected = group.weights() @ dense
    monkeypatch.setattr(related_traits, "_ROWS", 64)
    for trait, (found, own) in enumerate(zip(with_relatives(fitted, covariates, columns, fitted.targets, tmp_path), fitted.scoring)):
        np.testing.assert_array_equal(found.store_rows, own.store_rows)
        np.testing.assert_allclose(found.coefficients, expected[trait, own.store_rows], atol=1e-12, err_msg=str(trait))
