"""The empirical Bayes side of a warm start (``stage2_wiring._fit_group``'s seeds, ``full_data_fit.MixtureStart``): a fit
from its own saved model is the same fit in a handful of sweeps, its mode search standing on the saved components, and
a seeded fit with no certified start is fitted from the prior. The arms and their saved cold fits are
``test_warm_seeds``'s."""

from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from sv_pgs import fit_model, full_data_fit, stage2_wiring
from sv_pgs.warm_seeds import component_noises, main_means, read_seeds
from tests.test_warm_seeds import _WORKING_BYTES, _held_out_scores, _request_arguments, arms  # noqa: F401 (``arms`` is the module's fixture)


class _Sweeps(full_data_fit._FullDataMeanField):
    """The sample route's oracle, each one kept: the empirical Bayes' (those with an allowance) and the mode mixture's."""

    made: ClassVar[list] = []

    def __init__(self, *arguments, **keywords) -> None:
        super().__init__(*arguments, **keywords)
        _Sweeps.made.append(self)


class _Orders(full_data_fit._OrderSearch):
    """The mode mixture's orders from zero, each batch kept."""

    made: ClassVar[list] = []

    def __init__(self, *arguments) -> None:
        super().__init__(*arguments)
        _Orders.made.append(self)


def _fit(request: fit_model.FitRequest, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """``request``'s fit on the sample route and its sweeps: the empirical Bayes' and the mode mixture's."""
    monkeypatch.setattr(stage2_wiring, "pass_costs", lambda band, source, xp: (0.0, np.inf))
    monkeypatch.setattr(full_data_fit, "_FullDataMeanField", _Sweeps)
    monkeypatch.setattr(full_data_fit, "_OrderSearch", _Orders)
    _Sweeps.made, _Orders.made = [], []
    model = fit_model.fit(request)
    eb = sum(int(oracle.model_passes.sum()) for oracle in _Sweeps.made if oracle.pass_allowance is not None)
    mixture = sum(int(oracle.model_passes.sum()) for oracle in (*_Sweeps.made, *_Orders.made) if oracle.pass_allowance is None)
    return model, eb, mixture, sum(orders.model_count for orders in _Orders.made)


def test_a_refit_from_its_own_saved_model_is_the_same_fit_in_a_few_sweeps(arms: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """The acceptance test of the warm start's empirical Bayes: from a converged fit's saved model (its hyperparameters,
    noise, main fixed point and mode mixture, each component at its own noise), the fit reaches the same fixed point
    within the draws' resolution in at most 10 sweeps of its empirical Bayes, and its mode search stands on the saved
    components (each solved once from its earlier state: no order from zero), where the cold fit searched. Each
    component goes on to its fixed point here, one the cold search stopped on a plateau into its mode, so the mixture's
    mean (the scorer's coefficients) moves: the refit scores the held-out samples as the cold fit does to 0.999."""
    cold_request = fit_model.FitRequest(**_request_arguments(arms.store, arms.covariate, arms.targets, arms.offsets["with_sv"], arms.root / "work" / "with_sv_counted"))
    cold, cold_eb, cold_mixture, cold_orders = _fit(cold_request, monkeypatch)
    seeds = tuple(read_seeds(arms.root / "models" / "with_sv" / "trait", _WORKING_BYTES).values())
    (seed,) = seeds
    request = fit_model.FitRequest(
        **_request_arguments(arms.store, arms.covariate, arms.targets, arms.offsets["with_sv"], arms.root / "work" / "with_sv_eb_warm"), seeds=seeds,
    )
    warm, eb, mixture, orders = _fit(request, monkeypatch)
    components = seed.components.shape[0]
    print(
        f"warm start: with_sv cold {cold_eb} empirical Bayes and {cold_mixture} mode mixture sweeps ({cold_orders} orders); from its own saved "
        f"model ({components} components, settled {seed.settled}) {eb} and {mixture} sweeps ({orders} orders)"
    )
    assert seed.settled and cold_orders >= fit_model.DRAW_COUNT and cold_orders % fit_model.DRAW_COUNT == 0
    # Each saved component solved once from its earlier state, in fewer sweeps than the cold search's orders from zero
    # took on average (a solve stopped on a plateau goes on into its mode: 5-11 sweeps against 3 when written).
    assert eb <= 10 and orders == 0 and mixture * cold_orders < cold_mixture * (components - 1)
    assert bool(warm.certificate["outer_criterion_met"][0]) == bool(cold.certificate["outer_criterion_met"][0])
    main_noises = [component_noises(fit.scoring[0].posterior_draws, fit.noise_variance[0])[0] for fit in (warm, cold)]
    np.testing.assert_allclose(*main_noises, rtol=1e-3)
    np.testing.assert_allclose(warm.noise_variance, cold.noise_variance, rtol=1.0 / fit_model.DRAW_COUNT)
    # The same main fixed point. The mixture holds the saved modes at their fixed points here, no more of them: 4 of the
    # 18 components (22% of the cold weight) went on 5-216 resolutions into held modes, which moved the mixture's mean
    # 12 resolutions and its coefficients to correlation 0.997 with the cold fit's when written [sim].
    mains = [main_means(fit.scoring[0].posterior_draws, _WORKING_BYTES) for fit in (warm, cold)]
    assert np.corrcoef(*mains)[0, 1] > 0.9999
    assert int(warm.certificate["mixture_components"][0]) <= components
    assert np.corrcoef(_held_out_scores(arms, warm), _held_out_scores(arms, cold))[0, 1] > 0.999


def test_a_seeded_fit_with_no_certified_start_is_fitted_from_the_prior(arms: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """A seed moves where the fit starts, never whether it is fitted: where the seeded start has no certified fixed
    point the group is fitted from the prior, as without its seed, and the certificate says so."""
    seeds = tuple(read_seeds(arms.root / "models" / "with_sv" / "trait", _WORKING_BYTES).values())
    fit_empirical_bayes = stage2_wiring.fit_empirical_bayes
    calls: list[set[str]] = []

    def refused_once(**keywords):
        calls.append(set(keywords))
        if len(calls) == 1:
            raise FloatingPointError("no certified fixed point from this start (the test's)")
        return fit_empirical_bayes(**keywords)

    monkeypatch.setattr(stage2_wiring, "fit_empirical_bayes", refused_once)
    request = fit_model.FitRequest(
        **_request_arguments(arms.store, arms.covariate, arms.targets, arms.offsets["with_sv"], arms.root / "work" / "with_sv_refused"), seeds=seeds,
    )
    fallen, _eb, _mixture, _orders = _fit(request, monkeypatch)
    # The seeded start (its continuation and mode mixture), then the fit from the prior.
    assert {"starts", "start_noise", "start_mean", "mixture_start"} <= calls[0] and "starts" not in calls[1]
    assert any("so it was fitted from the prior: no certified fixed point from this start (the test's)" in refusal for refusal in fallen.refusals)
    cold = arms.fits["with_sv"]
    assert np.corrcoef(_held_out_scores(arms, fallen), _held_out_scores(arms, cold))[0, 1] > 0.99
    np.testing.assert_allclose(fallen.noise_variance, cold.noise_variance, rtol=0.05)


def test_a_seeded_fit_whose_fit_from_the_prior_makes_no_certified_progress_is_scored_uncertified(arms: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Where neither the seeded start's empirical Bayes nor the fit from the prior makes certified progress (each outer
    loop raises ``NoCertifiedProgress``), the model is still fitted, scored and flagged: the fit from the prior returns
    its best-ELBO state, uncertified, and its certificate names both endings (``full_data_fit.fit_empirical_bayes``)."""
    from sv_pgs.scale_mixture_ep import NoCertifiedProgress

    seeds = tuple(read_seeds(arms.root / "models" / "with_sv" / "trait", _WORKING_BYTES).values())
    fit_empirical_bayes = stage2_wiring.fit_empirical_bayes
    continued: list[bool] = []

    def recorded(**keywords):
        continued.append("starts" in keywords)
        return fit_empirical_bayes(**keywords)

    def walking(prior, starts, oracle, working_bytes, tolerance, courses):
        # The start's solve, then the loop's error.
        assert all(point is not None for point in oracle(list(starts)))
        raise NoCertifiedProgress("the Newton-B step makes no certified progress at the fixed point (the test's)")

    monkeypatch.setattr(stage2_wiring, "fit_empirical_bayes", recorded)
    monkeypatch.setattr(full_data_fit, "fit_hyperparameters", walking)
    request = fit_model.FitRequest(
        **_request_arguments(arms.store, arms.covariate, arms.targets, arms.offsets["with_sv"], arms.root / "work" / "with_sv_walking"), seeds=seeds,
    )
    walked, _eb, _mixture, _orders = _fit(request, monkeypatch)
    # The seeded start, then the fit from the prior (a lattice check's refit, if any, raises too and leaves it standing).
    assert continued[:2] == [True, False]
    assert not bool(walked.certificate["outer_criterion_met"][0])
    assert any(
        "so it was fitted from the prior: the Newton-B step makes no certified progress at the fixed point (the test's)" in refusal
        for refusal in walked.refusals
    )
    assert any("the outer loop made no certified progress, and every model returns its best-ELBO state, uncertified" in refusal for refusal in walked.refusals)
    scores = _held_out_scores(arms, walked)
    assert np.all(np.isfinite(scores)) and float(np.std(scores)) > 0.0


def test_a_seed_keys_the_completed_models(arms: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """The seeds name the fit's checkpoints (a completed model is the fit from its start); a request whose every seed is
    None keeps the cold fit's identity."""
    seeds = tuple(read_seeds(arms.root / "models" / "with_sv" / "trait", _WORKING_BYTES).values())
    keys: list[str] = []

    class _Keyed(Exception):
        pass

    def keyed(**keywords):
        keys.append(keywords["checkpoint_key"])
        raise _Keyed

    monkeypatch.setattr(fit_model, "fit_models", keyed)
    for chosen in (None, seeds):
        with pytest.raises(_Keyed):
            fit_model.fit(fit_model.FitRequest(
                **_request_arguments(arms.store, arms.covariate, arms.targets, arms.offsets["with_sv"], arms.root / "work" / "with_sv_keys"), seeds=chosen,
            ))
    cold, seeded = keys
    assert seeded != cold
    unseeded = fit_model.FitRequest(
        **_request_arguments(arms.store, arms.covariate, arms.targets, arms.offsets["with_sv"], arms.root / "work" / "with_sv_keys"), seeds=(None,),
    )
    assert "seeds" not in fit_model.fit_identity(unseeded, "store")
