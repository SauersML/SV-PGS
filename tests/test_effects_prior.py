"""The effects step's prior tables are of the prior each fit learned."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from sv_pgs import all_of_us, artifact, fit_model, output_tables, stage2_wiring, workspace_pipeline
from sv_pgs.dosage_store import DosageStore
from sv_pgs.scale_mixture_ep import prior_second_moment
from sv_pgs.workspace_pipeline import ARMS, WorkspaceConfig, run_pipeline
from tests.test_workspace_pipeline import BUDGET, _bindings, _Recorder, before_the_fit, fitting  # noqa: F401  (fixtures)


def test_the_effects_step_reads_the_prior_a_full_data_fit_learned(fitting, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The real fitter (``fit_model.fit``: ``fit_full_data``'s empirical Bayes at its default, mean-field inference),
    saved and read back by ``artifact``: every saved law is the mean-field one, its prior at each record is the fit's
    own prior second moment at its fitted hyperparameters, and the effects step reads it from every model. A single split,
    as the All of Us runs are: each trait's one model is the one read. The export rule's threshold is 1, so every value
    shows."""
    for module in (workspace_pipeline, output_tables, all_of_us):
        monkeypatch.setattr(module, "MINIMUM_REPORTED_PARTICIPANTS", 1)
    # Each model's prior second moment per record, from the fitted prior and hyperparameters, keyed by its posterior means.
    learned: list[tuple[np.ndarray, np.ndarray]] = []
    scoring_models = stage2_wiring.scoring_models

    def recorded(fit, prior, statistics, trait_types, draw_count, seed):
        models = scoring_models(fit, prior, statistics, trait_types, draw_count, seed)
        learned.extend((np.asarray(model.coefficients), prior_second_moment(prior, fit.hyperparameters[index])) for index, model in enumerate(models))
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
    assert all(json.loads((folder / "model.json").read_text())["draw_laws"] == ["product_mixture"] for folder in folders)
    assert summaries["effects"]["prior"].startswith(f"the learned prior read from {len(folders)} of {len(folders)} ")

    with DosageStore.open(run / summaries["direct_sv"]["store"]) as store:
        codes_per_unit = np.asarray(store.variant_table.codes_per_unit, dtype=np.float64)
    for folder in folders:
        fitted = artifact.load_model(folder)
        for scoring in fitted.scoring:
            (variance,) = [variance for means, variance in learned if np.array_equal(means, scoring.coefficients)]
            unit = codes_per_unit[scoring.store_rows] / np.asarray(scoring.signed_scales, dtype=np.float64)
            np.testing.assert_allclose(workspace_pipeline.prior_moments(scoring, unit).variance, variance, rtol=1e-12)

    lines = output_tables.read_table(run / "effects" / output_tables.PRIOR_ENRICHMENT.name)
    structural = [line for line in lines if line["arm"] == "with_sv" and line["variant_class"] == "all_structural"]
    assert len(structural) == len(reported) and all(float(line["prior_enrichment"]) > 0.0 for line in structural)
    assert all(float(line["posterior_enrichment_ci_low"]) <= float(line["posterior_enrichment"]) <= float(line["posterior_enrichment_ci_high"]) for line in structural)
