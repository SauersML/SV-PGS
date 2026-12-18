"""The effects step reads the law each fit learned."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from all_of_us import effects as effects_step
from all_of_us import output_tables, small_counts
from all_of_us.config import ARMS, WorkspaceConfig
from all_of_us.direct_sv import final_store
from all_of_us.effects import variant_effects
from all_of_us.people import read_cohort
from all_of_us.pipeline import run_pipeline
from all_of_us.run import Run
from sv_pgs import artifact, fit_model, stage2_wiring
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore
from sv_pgs.effects_by_type import ALL_SMALL, ALL_STRUCTURAL, effect_report
from sv_pgs.scale_mixture import prior_second_moment
from tests.oracles import normal_law
from tests.workspace import BUDGET, _bindings, _Recorder, before_the_fit, fitting  # noqa: F401  (fixtures)


def test_the_effects_step_reads_what_a_full_data_fit_learned(fitting, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The real fitter (``fit_model.fit``: ``fit_empirical_bayes`` at its default, mean-field inference),
    saved and read back by ``artifact``: what a yes/no model's prior expects of a record goes with what the fit's own prior expects at
    its fitted hyperparameters, a measured trait's law expects something of every record, and the effects step has rows from every model. A single split, as the All of Us
    runs are: each trait's one model is the one read. The export rule's threshold is 1, so every value shows."""
    for module in (effects_step, output_tables, small_counts):
        monkeypatch.setattr(module, "MINIMUM_REPORTED_PARTICIPANTS", 1)
    # What each model's prior expects of each record, keyed by its posterior means.
    learned: list[tuple[np.ndarray, np.ndarray]] = []
    scoring_models = stage2_wiring.scoring_models

    def recorded(fit, statistics, trait_types, seed, records, folder):
        models = scoring_models(fit, statistics, trait_types, seed, records, folder)
        if fit.prior is not None:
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
            (expected,) = [expected for means, expected in learned if np.array_equal(means, scoring.coefficients)] if scoring.trait_type is TraitType.BINARY else [1.0]
            size = scoring.posterior_draws.prior_variance / expected
            assert np.all(np.isfinite(size) & (size > 0.0))

    lines = output_tables.read_table(run / "effects" / output_tables.EFFECTS_BY_TYPE.name)
    assert {(line["arm"], line["trait"]) for line in lines} == {(arm, trait) for arm in ARMS for trait in reported}
    # Each line is what the package says of that model alone, over the people the step draws for all of them.
    whole = Run(config, bindings, BUDGET, {})
    cohort = read_cohort(whole)
    with DosageStore.open(final_store(whole)) as store:
        for arm, trait in ((arm, trait) for arm in ARMS for trait in reported):
            model = artifact.load_model(run / "fit" / "models" / arm / trait)
            (alone,) = effect_report([model], store, np.sort(cohort.store_columns), {}, BUDGET.host_bytes // 2, 1)
            own = [line for line in lines if (line["arm"], line["trait"]) == (arm, trait)]
            assert [(line["variant_type"], int(line["variants"]), line["quantity"], line["note"]) for line in own] == [(row[2], row[3], row[4], row[-1]) for row in alone]
            for line, row in zip(own, alone):
                np.testing.assert_allclose(float(line["estimate"] or "nan"), float(row[5]), rtol=1e-4)
            # Every type is in one of the three sums, and the shares of all add up to 1.
            shares = {line["variant_type"]: float(line["estimate"]) for line in own if line["quantity"] == "share" and line["variant_type"] not in (ALL_SMALL, ALL_STRUCTURAL)}
            assert not shares or sum(shares.values()) == pytest.approx(1.0, abs=1e-4)


def test_a_record_s_effect_is_what_the_trait_s_own_data_say():
    """What related traits add moves the score's coefficients, not the effects that are told."""
    model = SimpleNamespace(store_rows=np.array([0]), signed_scales=np.array([127.]), coefficients=np.array([1.]), posterior_draws=normal_law(np.array([1.02]), np.array([.01]), 64))
    effects = variant_effects(model, np.array([127]))
    np.testing.assert_allclose([effects.mean[0], effects.standard_deviation[0]], [1.02, .01])
    np.testing.assert_allclose(effects.probability_positive + effects.probability_negative, 1.0)
