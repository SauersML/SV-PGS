"""The effects step's prior tables are of the prior each fit learned."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from all_of_us import effects as effects_step
from all_of_us import output_tables, phenotypes
from all_of_us.config import ARMS, WorkspaceConfig
from all_of_us.effects import prior_moments, variant_effects
from all_of_us.pipeline import run_pipeline
from sv_pgs import artifact, fit_model, stage2_wiring
from sv_pgs.dosage_store import DosageStore
from sv_pgs.scale_mixture_ep import prior_second_moment
from tests.oracles import normal_law
from tests.test_workspace_pipeline import BUDGET, _bindings, _Recorder, before_the_fit, fitting  # noqa: F401  (fixtures)


def test_the_effects_step_reads_the_prior_a_full_data_fit_learned(fitting, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The real fitter (``fit_model.fit``: ``fit_full_data``'s empirical Bayes at its default, mean-field inference),
    saved and read back by ``artifact``: each model's prior at each record is the fit's own prior second
    moment at its fitted hyperparameters, and the effects step reads it from every model. A single split, as the All of Us
    runs are: each trait's one model is the one read. The export rule's threshold is 1, so every value shows."""
    for module in (effects_step, output_tables, phenotypes):
        monkeypatch.setattr(module, "MINIMUM_REPORTED_PARTICIPANTS", 1)
    # Each model's prior second moment per record, from the fitted prior and hyperparameters, keyed by its posterior means.
    learned: list[tuple[np.ndarray, np.ndarray]] = []
    scoring_models = stage2_wiring.scoring_models

    def recorded(fit, priors, statistics, trait_types, draw_count, seed):
        models = scoring_models(fit, priors, statistics, trait_types, draw_count, seed)
        learned.extend((np.asarray(model.coefficients), prior_second_moment(priors[index], fit.hyperparameters[index])) for index, model in enumerate(models))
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

    with DosageStore.open(run / summaries["direct_sv"]["store"]) as store:
        codes_per_unit = np.asarray(store.variant_table.codes_per_unit, dtype=np.float64)
    for folder in folders:
        fitted = artifact.load_model(folder)
        for scoring in fitted.scoring:
            (variance,) = [variance for means, variance in learned if np.array_equal(means, scoring.coefficients)]
            unit = codes_per_unit[scoring.store_rows] / np.asarray(scoring.signed_scales, dtype=np.float64)
            np.testing.assert_allclose(prior_moments(scoring, unit).variance, variance, rtol=1e-12)

    lines = output_tables.read_table(run / "effects" / output_tables.PRIOR_ENRICHMENT.name)
    assert {(line["arm"], line["trait"]) for line in lines} == {(arm, trait) for arm in ARMS for trait in reported}
    structural = [line for line in lines if line["arm"] == "with_sv" and line["variant_class"] == "all_structural"]
    assert len(structural) == len(reported) and all(float(line["prior_enrichment"]) > 0.0 for line in structural)
    assert all(float(line["posterior_enrichment_ci_low"]) <= float(line["posterior_enrichment"]) <= float(line["posterior_enrichment_ci_high"]) for line in structural)


def test_effect_uncertainty_is_centered_on_the_known_mean():
    model = SimpleNamespace(store_rows=np.array([0]), signed_scales=np.array([127.]),
                            coefficients=np.array([1.]), posterior_draws=normal_law(np.array([1.02]), np.array([.01]), 64))
    effects = variant_effects(model, np.array([127]), 1 << 20)
    np.testing.assert_allclose(effects.standard_deviation, [np.hypot(.01, .02)])
