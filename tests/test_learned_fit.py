"""A measured trait's fit whose law of effects is learned from samples, or given."""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import law_learning, posterior_chains
from sv_pgs.annotation_design import LawColumns
from sv_pgs.artifact import FittedModel, load_model, model_subset, save_model
from sv_pgs.dosage_store import CODES_PER_DOSAGE, VARIANT_CLASS_LEGEND
from sv_pgs.effect_law import FREQUENCY_SLOPE, SavedLaw, nodes_of
from sv_pgs.fit_model import fit
from sv_pgs.learned_fit import GivenLaw
from sv_pgs.stage2_wiring import _dosage_variance, _law_columns, _LawRecords
from sv_pgs.store_block_source import compute_product_statistics
from tests.budgets import cpu_budget
from tests.stores import all_codes, trait_request, trait_store
from tests.test_stage2_wiring import _fit


def _r2(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.corrcoef(first, second)[0, 1] ** 2)


def _scores(store, scoring) -> np.ndarray:
    """Everybody's score, from the store's codes."""
    codes = np.stack([store.read_codes(int(row), int(row) + 1)[0] for row in scoring.store_rows]).astype(np.float64)
    return ((codes - scoring.signed_means[:, None]) / scoring.signed_scales[:, None]).T @ scoring.coefficients


def _half_acting(variance: float) -> GivenLaw:
    """Half of the records act, with this variance per standard deviation, and the others' is a thousandth of it."""
    numbers = np.log([1.0, variance, 0.5, variance / 1e3])
    return lambda rows, _scales, _left: nodes_of(numbers, np.zeros((rows.size, 0)), np.zeros(rows.size))


def test_a_measured_trait_s_law_is_learned_from_two_starts_and_saved_with_its_verdict(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    store, covariate, trait, genetic = trait_store(tmp_path / "store", 7)
    training = np.arange(store.n_samples) < store.n_samples * 4 // 5
    fitted = fit(trait_request(store, covariate, trait, training, tmp_path / "work"))
    said = "".join(capfd.readouterr())
    learning, sampling = (int(re.search(rf"timing: {phase} .* reads=(\d+)", said)[1]) for phase in ("law_learning", "posterior_chains"))
    assert learning >= law_learning.ROUNDS and sampling >= posterior_chains.BURN + posterior_chains.READS
    law, terms = fitted.hyperparameters[0], fitted.certificate
    assert isinstance(law, SavedLaw) and law.starts.tolist() == list(law_learning.STARTS) and law.columns[:3].tolist() == ["frequency", "SV", "SV length"]
    assert law.numbers.shape == (2, 4 + 2 * law.columns.size) and law.factors.shape == (2, law.columns.size, 3) and np.isfinite(law.numbers).all()
    assert np.all((law.factors[:, :, 1] <= law.factors[:, :, 0]) & (law.factors[:, :, 0] <= law.factors[:, :, 2]))
    # From the start's own law on, a step a round.
    assert law.by_round.shape == (2, law_learning.ROUNDS, law.numbers.shape[1])
    np.testing.assert_allclose(law.by_round[:, 0, 0], np.log([0.003 / 0.997, 0.2 / 0.8]))
    assert 0.0 < np.abs(np.diff(law.by_round, axis=1)).max() < 1.0 + 1e-9
    assert law.prior.shape == (law.columns.size, 3) and np.all((law.prior[:, 1] < 0.0) & (law.prior[:, 2] > 0.0))
    assert all(np.isfinite(terms[name][0]) for name in ("law_apart", "law_apart_error", "law_evidence", "law_chance", "law_change", "law_change_error", "law_alike", "law_drift", "chains_error")) and terms["sampled"][0]
    # A trait that hasn't settled says why, and only such a one isn't called converged.
    assert fitted.converged[0] == terms["prior_settled"][0] and (fitted.converged[0] or fitted.refusals)
    assert _r2(_scores(store, fitted.scoring[0])[~training], genetic[~training]) > 0.2
    save_model(tmp_path / "model", fitted)
    loaded = load_model(tmp_path / "model")
    for name in ("starts", "columns", "means", "spreads", "level", "numbers", "matters", "factors", "prior", "by_round"):
        np.testing.assert_array_equal(getattr(loaded.hyperparameters[0], name), getattr(law, name))
    assert isinstance(model_subset(loaded, loaded.model_names), FittedModel)


def test_a_given_law_is_sampled_and_nothing_is_learned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(law_learning, "learn", lambda *_arguments, **_options: pytest.fail("a law that was given was learned"))
    store, covariate, trait, genetic = trait_store(tmp_path / "store", 7)
    training = np.arange(store.n_samples) < store.n_samples * 4 // 5
    fitted = _fit(store, covariate, trait[:, None], training[:, None], tmp_path / "work", 3, laws=[_half_acting(2.0 * np.var(genetic) / store.n_variants)])
    law, scoring = fitted.hyperparameters[0], fitted.scoring[0]
    assert law.starts.size == 0 and fitted.certificate.outer_criterion_met[0] and np.isnan(fitted.certificate.law_apart[0])
    # The law's variances are per standard deviation that the covariates leave, the score's per standard deviation of the codes.
    codes = (np.asarray(store.read_codes(0, store.n_variants))[scoring.store_rows][:, training] - scoring.signed_means[:, None]) / scoring.signed_scales[:, None]
    design = np.column_stack([np.ones(np.count_nonzero(training)), covariate[training]])
    left = np.mean(np.square(codes.T - design @ np.linalg.lstsq(design, codes.T, rcond=None)[0]), axis=0)
    size = scoring.posterior_draws.prior_variance * left
    assert np.min(left) < 0.99
    np.testing.assert_allclose(size, size[0], rtol=1e-5)
    assert _r2(_scores(store, scoring)[~training], genetic[~training]) > 0.2


def test_a_law_s_variance_per_allele_goes_by_the_trait_s_own_people_whatever_the_covariates_explain(tmp_path: Path) -> None:
    """Where all numbers of a law are 0 an effect per allele has the published variance at its record's frequency among the trait's own people: neither the group's other people nor a covariate that is
    nearly the record itself changes that. A record that varies only among the others isn't the trait's."""
    store, _covariate, trait, _genetic = trait_store(tmp_path / "store", 7, tied=True)
    codes, everybody = np.asarray(store.read_codes(0, store.n_variants)).astype(np.float64), np.ones((store.n_samples, 1))
    carried = (codes > 0).sum(axis=1)
    rarest = int(np.argmin(np.where(carried > 0, carried, np.iinfo(np.int64).max)))
    own = (codes[rarest] == 0) & (np.arange(store.n_samples) % 3 > 0)
    common = int(np.argmax(codes[:, own].var(axis=1)))
    nearly = codes[common] + 0.1 * codes[common].std() * np.random.default_rng(5).standard_normal(store.n_samples)
    covariates = np.column_stack([everybody, nearly])
    group, its_own = (
        compute_product_statistics(store, all_codes(store), design, trait[:, None], 1, cpu_budget(), 1 << 28, counted) for design, counted in ((everybody, None), (covariates, own))
    )
    members, units = np.asarray(group.active_rows), store.variant_table.codes_per_unit
    none = np.zeros(members.size)
    law = LawColumns.of(_dosage_variance(group, units), group.sample_count, none, none.astype(bool), np.full(members.size, np.nan), {}, {}, {})
    records = _LawRecords.of(its_own, members, units, law)
    assert rarest in members and rarest not in members[records.places] and records.scale[np.searchsorted(members, rarest)] == 0.0
    varies = codes[members[records.places]][:, own]
    left = np.mean(np.square(varies.T - covariates[own] @ np.linalg.lstsq(covariates[own], varies.T, rcond=None)[0]), axis=0)
    assert np.min(left / varies.var(axis=1)) < 0.05
    # None counts as rarer than with one allele among these people; the stored dosages of some vary less than that.
    alleles, people = varies.var(axis=1) / np.square(CODES_PER_DOSAGE * units[members[records.places]]), np.count_nonzero(own)
    one = (1.0 - 1.0 / people) / people
    assert 0 < np.count_nonzero(alleles < one) < alleles.size // 2
    per_code = records.scale[records.places] - np.log(left) - FREQUENCY_SLOPE[0] * np.log(np.maximum(alleles, one))
    np.testing.assert_allclose(per_code, per_code[0], atol=1e-6)


def test_a_trait_with_missing_people_gets_a_score_and_no_effect_where_its_people_don_t_vary(tmp_path: Path) -> None:
    store, covariate, trait, genetic = trait_store(tmp_path / "store", 7)
    fitted_people = np.arange(store.n_samples) < store.n_samples * 4 // 5
    codes = np.asarray(store.read_codes(0, store.n_variants))
    # The second trait is known of those people alone who carry none of the rarest record that the group has.
    carried = (codes[:, fitted_people] > 0).sum(axis=1)
    rarest = int(np.argmin(np.where(carried > 0, carried, np.iinfo(np.int64).max)))
    own = fitted_people & (codes[rarest] == 0)
    assert 0 < np.count_nonzero(own) < np.count_nonzero(fitted_people)
    targets = np.column_stack([trait, np.where(own | ~fitted_people, trait, np.nan)])
    fitted = _fit(store, covariate, targets, np.column_stack([fitted_people, own]), tmp_path / "work", 3)
    for scoring, people in zip(fitted.scoring, (fitted_people, own)):
        assert _r2(_scores(store, scoring)[~fitted_people], genetic[~fitted_people]) > 0.1
        assert np.isfinite(scoring.coefficients).all()
    assert rarest in fitted.scoring[0].store_rows and rarest not in fitted.scoring[1].store_rows


@pytest.mark.parametrize("stated", [False, True])
def test_a_long_deletion_is_structural_whether_or_not_the_store_states_its_length(stated: bool) -> None:
    kinds = np.array([VARIANT_CLASS_LEGEND.index(name) for name in ("snv", "deletion", "deletion", "insertion")], dtype=np.uint8)
    table = SimpleNamespace(
        variant_class=kinds, ref_length=np.array([1, 1000, 4, 1]), alt_length=np.array([1, 1, 1, 301]), codes_per_unit=np.full(4, 127.0), annotation_legends={},
        annotations={"sv_length": np.array([1.0, 999.0, 3.0, 300.0])} if stated else {},
    )
    group = SimpleNamespace(active_rows=np.arange(4), scales=np.array([40.0, 50.0, 60.0, 70.0]), sample_count=1000)
    law = _law_columns(SimpleNamespace(variant_table=table), group, np.zeros(4), True)
    step, length = (law.others[:, law.names.index(name) - 1] for name in ("SV", "SV length"))
    np.testing.assert_allclose(step - step[0], [0.0, 1.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(law.others[:, law.names.index("indel") - 1], [-0.25, -0.25, 0.75, -0.25], atol=1e-12)
    assert length[1] - length[3] == pytest.approx(np.log(999.0 / 300.0) / law.spreads[law.names.index("SV length")])
