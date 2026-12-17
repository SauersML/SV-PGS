"""A preempted job must preserve completed folds without changing their inference."""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import stage2_wiring
from sv_pgs.config import TraitType
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.saved_fit import load_fit, save_fit
from sv_pgs.scale_mixture_ep import MixtureHyperparameters
from tests.budgets import cpu_budget
from tests.test_draw_laws import _law
from tests.test_fit_model import _certificate


def _fit(seed):
    rng = np.random.default_rng(seed)
    scoring = ScoringModel(
        np.arange(3), np.zeros(3), np.ones(3), rng.normal(size=3), _law(rng, rows=3, draws=8),
        np.zeros(1), TraitType.BINARY, 0.3, np.zeros((1, 8)), np.zeros((1, 1)),
    )
    return stage2_wiring._ModelFit(
        scoring, 1.0, MixtureHyperparameters(np.zeros(2), np.zeros(1)), _certificate(1, rng), "prior",
    )


def _equal(left, right):
    for field in dataclasses.fields(left.scoring):
        if field.name != "posterior_draws":
            np.testing.assert_array_equal(getattr(left.scoring, field.name), getattr(right.scoring, field.name))
    np.testing.assert_array_equal(left.scoring.posterior_draws.tile(0, 3), right.scoring.posterior_draws.tile(0, 3))
    assert type(right.scoring.trait_type) is TraitType
    for field in dataclasses.fields(left.certificate):
        a, b = getattr(left.certificate, field.name), getattr(right.certificate, field.name)
        if isinstance(a, tuple):
            assert isinstance(b, tuple) and len(a) == len(b)
            for first, second in zip(a, b):
                np.testing.assert_array_equal(first, second)
        else:
            np.testing.assert_array_equal(a, b)


def test_a_saved_model_keeps_its_certificate_and_draw_law(tmp_path):
    fit = _fit(42)
    save_fit(tmp_path, fit)
    loaded = load_fit(tmp_path)
    _equal(fit, loaded)


def test_a_loaded_models_arrays_are_one_map_of_its_file(tmp_path):
    fit = _fit(7)
    save_fit(tmp_path, fit)
    loaded = load_fit(tmp_path)
    maps = {}
    for values in (loaded.scoring.coefficients, loaded.scoring.store_rows, loaded.scoring.posterior_draws.shift, loaded.hyperparameters.coefficients):
        maps[id(values.base)] = values.base
        assert values.flags.aligned and values.flags.writeable
    (held,) = maps.values()
    assert isinstance(held, np.memmap)
    loaded.scoring.coefficients[:] = 0.0
    _equal(fit, load_fit(tmp_path))


def test_preemption_resumes_completed_folds(tmp_path, monkeypatch):
    monkeypatch.setattr(stage2_wiring, "store_log_reliability", lambda *args: None)
    calls = []
    def engine(*args):
        assert args[8] == 91
        model = int(args[10][0])
        calls.append(model)
        if len(calls) == 2:
            (args[7] / "partial-scratch").write_text("incomplete")
            raise RuntimeError("preempted")
        return [_fit(model)]
    monkeypatch.setattr(stage2_wiring, "_fit_group", engine)
    arguments = dict(
        store=SimpleNamespace(), store_columns=np.arange(6), covariates=np.ones((6, 1)),
        covariate_columns=np.ones((3, 1), dtype=bool), targets=np.zeros((6, 3)),
        training=~np.eye(6, 3, dtype=bool), trait_types=(TraitType.BINARY,) * 3,
        log_variance_offset=None, budget=cpu_budget(), work_dir=tmp_path, seed=91,
        draw_count=8, identity={"store": "store", "problem": "problem"},
    )
    with pytest.raises(RuntimeError, match="preempted"):
        stage2_wiring.fit_models(**arguments)
    resumed = stage2_wiring.fit_models(**arguments)
    assert calls == [0, 1, 1, 2]
    assert not (tmp_path / "model1").exists()
    for index, scoring in enumerate(resumed.scoring):
        np.testing.assert_array_equal(scoring.coefficients, _fit(index).scoring.coefficients)
    monkeypatch.setattr(stage2_wiring, "_fit_group", lambda *args: pytest.fail("recomputed a completed fold"))
    repeated = stage2_wiring.fit_models(**arguments)
    for a, b in zip(resumed.scoring, repeated.scoring):
        np.testing.assert_array_equal(a.posterior_draws.tile(0, 3), b.posterior_draws.tile(0, 3))


def test_a_group_whose_fit_raises_is_failed_and_the_other_groups_are_fitted(tmp_path, monkeypatch):
    # Three quantitative models on different training rows: three groups. The middle group's fit has no certified
    # fixed point; its model comes back empty, with the failure as its refusal and its outer criterion unmet, and the
    # request still returns every model.
    monkeypatch.setattr(stage2_wiring, "store_log_reliability", lambda *args: None)

    def engine(*args):
        if int(args[10][0]) == 1:
            raise FloatingPointError("a starting point has no certified fixed point")
        fit = _fit(args[8])
        # A fit's state digest is its 32 bytes per model, as the null model's (the stub certificate's is per model).
        certificate = dataclasses.replace(fit.certificate, state_digest=np.zeros((1, 32), dtype=np.uint8))
        return [dataclasses.replace(fit, scoring=dataclasses.replace(fit.scoring, trait_type=TraitType.QUANTITATIVE), certificate=certificate)]

    monkeypatch.setattr(stage2_wiring, "_fit_group", engine)
    rng = np.random.default_rng(5)
    training = np.ones((12, 3), dtype=bool)
    training[np.arange(3), np.arange(3)] = False
    fitted = stage2_wiring.fit_models(
        store=SimpleNamespace(), store_columns=np.arange(12), covariates=np.column_stack([np.ones(12), rng.normal(size=12)]),
        covariate_columns=np.ones((3, 2), dtype=bool), targets=rng.normal(size=(12, 3)), training=training,
        trait_types=(TraitType.QUANTITATIVE,) * 3, log_variance_offset=None, budget=cpu_budget(), work_dir=tmp_path, seed=91,
        draw_count=8, identity={"store": "store", "problem": "problem"},
    )
    assert len(fitted.scoring) == 3 and np.asarray(fitted.certificate.outer_criterion_met).tolist() == [True, False, True]
    assert fitted.scoring[1].store_rows.shape[0] == 0
    assert any(reason.startswith("model 1: the fit failed: a starting point has no certified fixed point") for reason in fitted.certificate.refusals)
    # The failure is kept like a finished fit, so a rerun does not fit the group again.
    monkeypatch.setattr(stage2_wiring, "_fit_group", lambda *args: pytest.fail("refitted a finished group"))
    repeated = stage2_wiring.fit_models(
        store=SimpleNamespace(), store_columns=np.arange(12), covariates=np.column_stack([np.ones(12), rng.normal(size=12)]),
        covariate_columns=np.ones((3, 2), dtype=bool), targets=rng.normal(size=(12, 3)), training=training,
        trait_types=(TraitType.QUANTITATIVE,) * 3, log_variance_offset=None, budget=cpu_budget(), work_dir=tmp_path, seed=91,
        draw_count=8, identity={"store": "store", "problem": "problem"},
    )
    assert np.asarray(repeated.certificate.outer_criterion_met).tolist() == [True, False, True]
