"""The effects step reads the law each fit learned."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from all_of_us import effects as effects_step
from all_of_us import output_tables, phenotypes
from all_of_us.config import ARMS, WorkspaceConfig
from all_of_us.effects import variant_effects
from all_of_us.pipeline import run_pipeline
from sv_pgs import artifact, fit_model, stage2_wiring
from sv_pgs.config import TraitType
from sv_pgs.scale_mixture import prior_second_moment
from tests.oracles import normal_law
from tests.workspace import BUDGET, _bindings, _Recorder, before_the_fit, fitting  # noqa: F401  (fixtures)


def test_the_effects_step_reads_what_a_full_data_fit_learned(fitting, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The real fitter (``fit_model.fit``: ``fit_full_data``'s empirical Bayes at its default, mean-field inference),
    saved and read back by ``artifact``: what each model's prior expects of a record is what the fit's own prior expects at
    its fitted hyperparameters, times one number for all records of a measured trait, and the effects step has rows from every model. A single split, as the All of Us
    runs are: each trait's one model is the one read. The export rule's threshold is 1, so every value shows."""
    for module in (effects_step, output_tables, phenotypes):
        monkeypatch.setattr(module, "MINIMUM_REPORTED_PARTICIPANTS", 1)
    # What each model's prior expects of each record, keyed by its posterior means.
    learned: list[tuple[np.ndarray, np.ndarray]] = []
    scoring_models = stage2_wiring.scoring_models

    def recorded(fit, statistics, trait_types, seed, records, folder):
        models = scoring_models(fit, statistics, trait_types, seed, records, folder)
        learned.extend((np.asarray(model.coefficients), prior_second_moment(fit.prior, fit.hyperparameters[index])[records]) for index, model in enumerate(models))
        return models

    monkeypatch.setattr(stage2_wiring, "scoring_models", recorded)
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "cross_fit": False, "panel": None})
    bindings = dataclasses.replace(
        _bindings(_Recorder(), client), fit=fit_model.fit, save_model=artifact.save_model,
        load_model=artifact.load_model, predict=artifact.predict_models,
    )
    summaries = run_pipeline(config, bindings, BUDGET, through="effects")
    run = config.run_directory
    reported = [name for name in (*config.diseases, *config.traits) if name not in summaries["score"]["quarantined"]]
    assert reported
    folders = [run / "fit" / "models" / arm / trait for arm in ARMS for trait in reported]

    for folder in folders:
        fitted = artifact.load_model(folder)
        for scoring in fitted.scoring:
            (expected,) = [expected for means, expected in learned if np.array_equal(means, scoring.coefficients)]
            size = scoring.posterior_draws.prior_variance / expected
            assert np.all(np.isfinite(size) & (size > 0.0))
            if scoring.trait_type is TraitType.QUANTITATIVE:
                np.testing.assert_allclose(size, size[0], rtol=1e-12)

    lines = output_tables.read_table(run / "effects" / output_tables.POSTERIOR_ENRICHMENT.name)
    assert {(line["arm"], line["trait"]) for line in lines} == {(arm, trait) for arm in ARMS for trait in reported}
    structural = [line for line in lines if line["arm"] == "with_sv" and line["variant_class"] == "all_structural"]
    assert len(structural) == len(reported) and all(float(line["posterior_enrichment"]) > 0.0 for line in structural)
    assert all(float(line["posterior_enrichment_ci_low"]) <= float(line["posterior_enrichment"]) <= float(line["posterior_enrichment_ci_high"]) for line in structural)


def test_a_record_s_effect_is_what_the_trait_s_own_data_say():
    """What related traits add moves the score's coefficients, not the effects that are told."""
    model = SimpleNamespace(store_rows=np.array([0]), signed_scales=np.array([127.]), coefficients=np.array([1.]), posterior_draws=normal_law(np.array([1.02]), np.array([.01]), 64))
    effects = variant_effects(model, np.array([127]))
    np.testing.assert_allclose([effects.mean[0], effects.standard_deviation[0]], [1.02, .01])
    np.testing.assert_allclose(effects.probability_positive + effects.probability_negative, 1.0)
