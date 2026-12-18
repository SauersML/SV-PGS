"""Published scores in a fit: covariates while it learns, and part of the variants' effects in what is handed out."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import learned_fit, results
from sv_pgs.artifact import FittedModel, predict, save_model
from sv_pgs.config import InputError
from sv_pgs.dosage_store import CODES_PER_DOSAGE, DosageStore
from sv_pgs.fit_model import FitRequest, fit, request_problem
from sv_pgs.genotype_files import import_genotypes
from sv_pgs.model_acceptance import PUBLISHED_ERROR, PUBLISHED_WEIGHT, ending_notes
from sv_pgs.published_parts import PublishedPart, explained, parts_of, with_published
from sv_pgs.results import MODEL, SUMMARY, fit_people
from sv_pgs.score_files import PublishedScore
from tests.budgets import cpu_budget
from tests.oracles import normal_law
from tests.stores import trait_request, trait_store, write_store
from tests.test_artifact import _model
from tests.test_share import _result

PEOPLE, RECORDS = 40, 30


def _score(rows: np.ndarray, effects: np.ndarray, name: str = "PGS000001") -> PublishedScore:
    return PublishedScore(name=name, digest=name, rows=rows.astype(np.int64), effects=effects, listed=rows.size, not_per_copy=0, without_other=0, carried=1.0)


def _store(folder: Path) -> Path:
    write_store(folder / "store", [{"chr22": np.random.default_rng(5).integers(0, 2001, size=(RECORDS, PEOPLE))}])
    return folder / "store"


def test_the_covariate_is_everybody_s_score_in_standard_deviations(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    people, rows = rng.permutation(PEOPLE)[:25], np.sort(rng.permutation(RECORDS)[:9])
    score = _score(rows, rng.normal(size=rows.size))
    with DosageStore.open(_store(tmp_path)) as store:
        part, = parts_of([score], store, people, cpu_budget())
        expected = score.effects @ (store.read_codes(0, store.n_variants)[rows][:, people].astype(np.float64) / CODES_PER_DOSAGE)
    np.testing.assert_allclose(part.values, (expected - expected.mean()) / expected.std(), atol=1e-9)


def _with_covariate(model: FittedModel, rng: np.random.Generator, draws: int, spread: float, stretch: float | None) -> FittedModel:
    """``model`` with its second covariate in both traits, ``draws`` draws, and coefficients that are unknown by ``spread`` given the effects."""
    scoring = []
    for own in model.scoring:
        alpha, moves = rng.normal(size=3), 0.3 * rng.normal(size=(3, draws))
        scoring.append(replace(
            own, alpha=alpha, covariate_draws=alpha[:, None] + moves - moves.mean(axis=1, keepdims=True), covariate_spread=spread * rng.normal(size=(3, 3)), draw_spread=stretch,
            posterior_draws=normal_law(np.asarray(own.coefficients), np.full(own.store_rows.size, 0.1), draws),
        ))
    return replace(model, covariate_columns=np.ones((2, 2), dtype=bool), scoring=tuple(scoring))


@pytest.mark.parametrize("stretch", [None, 0.7])
@pytest.mark.parametrize(("draws", "spread", "near"), [(5, 0.0, 1e-4), (4_000, 0.5, 0.15)])  # 4,000 draws tell a variance to 2.2%, and 0.15 is more than six times that
def test_a_model_predicts_the_same_with_the_score_in_its_effects(tmp_path: Path, draws: int, spread: float, near: float, stretch: float | None) -> None:
    rng, root = np.random.default_rng(2), _store(tmp_path)
    # Some of the score's records are the models' own, some are not.
    rows, people, age = np.sort(rng.permutation(RECORDS)[:15]), np.arange(PEOPLE), rng.normal(size=PEOPLE)
    model = _with_covariate(_model(rng, root), rng, draws, spread, stretch)
    with DosageStore.open(root) as store:
        part, = parts_of([_score(rows, rng.normal(size=rows.size))], store, people, cpu_budget())
        scoring, terms = with_published(model.scoring, [part], model.certificate, tmp_path)
        out = replace(model, covariate_names=("age",), covariate_columns=np.ones((2, 1), dtype=bool), scoring=scoring, certificate=terms)
        before = predict(model, store, people, np.column_stack([age, part.values]), cpu_budget())
        after = predict(out, store, people, age[:, None], cpu_budget())
    np.testing.assert_allclose(after.linear_predictor, before.linear_predictor, atol=1e-8)
    np.testing.assert_allclose(after.predictive_variance[:, 0], before.predictive_variance[:, 0], rtol=near)
    weight = np.array([own.alpha[-1] for own in model.scoring])
    np.testing.assert_allclose(terms[PUBLISHED_WEIGHT][:, 0], weight)
    # The published part is in the genetic score, but for a constant.
    np.testing.assert_allclose(np.ptp(after.genetic.means - before.genetic.means - part.values[:, None] * weight, axis=0), 0.0, atol=1e-8)
    for own, whole in zip(model.scoring, scoring, strict=True):
        np.testing.assert_array_equal(whole.store_rows, np.union1d(own.store_rows, rows))
        assert np.unique(whole.posterior_draws.row_ids).size == whole.store_rows.size
    if not spread:
        np.testing.assert_allclose(after.predictive_mean[:, 1], before.predictive_mean[:, 1], atol=1e-8)


def test_a_trait_that_adds_nothing_to_a_published_score_has_scores_and_no_range(tmp_path: Path) -> None:
    """The error of the score's weight alone would be a range that is too narrow."""
    rng, root = np.random.default_rng(6), _store(tmp_path)
    model, people, rows = _with_covariate(_model(rng, root), rng, 5, 0.0, None), np.arange(PEOPLE), np.arange(9)
    with DosageStore.open(root) as store:
        part, = parts_of([_score(rows, rng.normal(size=rows.size))], store, people, cpu_budget())
        scoring, terms = with_published(model.scoring, [part], {**model.certificate, "effective_effects": np.array([5.0, 0.0])}, tmp_path)
        out = replace(model, covariate_names=("age",), covariate_columns=np.ones((2, 1), dtype=bool), scoring=scoring, certificate=terms)
        found = predict(out, store, people, rng.normal(size=(PEOPLE, 1)), cpu_budget())
    assert np.isfinite(found.genetic.means).all() and np.isfinite(found.predictive_mean).all()
    assert np.isfinite(found.genetic_range[:, :, 0]).all() and np.isnan(found.genetic_range[:, :, 1]).all()
    assert any("beyond the published scores it found no genetic variance" in note for note in ending_notes(terms, 1))


def test_a_trait_without_a_fit_gets_no_effects(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    model = _with_covariate(_model(rng, _store(tmp_path)), rng, 5, 0.0, None)
    own = model.scoring[0]
    nothing = replace(own, alpha=np.zeros(3), covariate_draws=np.zeros((3, 5)), covariate_spread=np.zeros((3, 0)))
    part = PublishedPart(name="PGS000001", rows=np.arange(RECORDS), effects=np.ones(RECORDS), means=np.zeros(RECORDS), scales=np.ones(RECORDS), above=0.0, values=rng.normal(size=PEOPLE))
    (left,), _terms = with_published([nothing], [part], {"effective_effects": np.zeros(1)}, tmp_path)
    np.testing.assert_array_equal(left.store_rows, own.store_rows)
    assert left.alpha.size == 2


def test_what_scores_explain_is_what_the_other_covariates_leave_to_them() -> None:
    """Each trait among its own people and with its own covariates, as least squares with and without the scores have it."""
    rng, people = np.random.default_rng(8), 500
    age, sex = rng.normal(size=people), (rng.random(people) < 0.5).astype(np.float64)
    first = rng.normal(size=people) + 0.8 * age  # a score that goes along with a covariate
    covariates = np.column_stack([np.ones(people), age, sex, first, rng.normal(size=people)])
    columns = np.array([[True, True, True, True], [False, True, True, True]])
    training = np.column_stack([rng.random(people) < 0.8, sex > 0.0])  # the second one's people are all of one sex
    targets = np.where(training, 1e3 + (2.0 * age + first)[:, None] + rng.normal(size=(people, 2)), np.nan)
    found = explained(2, covariates, columns, targets, training)
    for model, variance in enumerate(found):
        rows, own = training[:, model], np.flatnonzero(np.concatenate([[True], columns[model]]))
        left = [np.linalg.lstsq(covariates[np.ix_(rows, some)], targets[rows, model], rcond=None)[0] for some in (own, own[:-2])]
        squares = [np.mean(np.square(targets[rows, model] - covariates[np.ix_(rows, some)] @ alpha)) for some, alpha in zip((own, own[:-2]), left)]
        assert variance == pytest.approx(squares[1] - squares[0], rel=1e-6)


def test_a_fit_takes_what_a_published_score_says_and_leaves_one_that_says_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, covariate, trait, genetic = trait_store(tmp_path / "store", 7)
    rng, records = np.random.default_rng(4), np.arange(store.n_variants)
    dosage = store.read_codes(0, store.n_variants).astype(np.float64).T / CODES_PER_DOSAGE
    true = np.linalg.lstsq(dosage - dosage.mean(axis=0), genetic, rcond=None)[0]
    outside = np.arange(store.n_samples) >= store.n_samples * 4 // 5
    scores = _score(records, true), _score(records, rng.permutation(true), "PGS000002")
    known, sample_further = [], learned_fit.sample_further

    def watched(starts, *arguments, **named):
        known.append(starts.trait.known)
        return sample_further(starts, *arguments, **named)

    monkeypatch.setattr(learned_fit, "sample_further", watched)
    model = fit(trait_request(store, covariate, trait, ~outside, tmp_path / "work", published=scores))
    assert model is not None and model.covariate_names == ("covariate",)
    weight, error = model.certificate[PUBLISHED_WEIGHT][0], model.certificate[PUBLISHED_ERROR][0]
    assert np.all(np.abs(weight - [genetic.std(), 0.0]) < 5.0 * error)
    # The trait's heritability counts what the scores explain of it: all that is genetic here.
    assert known == [pytest.approx(genetic[~outside].var(), rel=0.3)]
    new = np.flatnonzero(outside)
    found = predict(model, store, new, covariate[new, None], cpu_budget()).genetic.means[:, 0]
    assert np.corrcoef(found, genetic[new])[0, 1] ** 2 > 0.9


def test_a_request_with_another_score_is_another_problem(tmp_path: Path) -> None:
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    everybody, rows = np.ones(store.n_samples, dtype=bool), np.arange(3)

    def asked(*scores: PublishedScore, **changes: object) -> FitRequest:
        return trait_request(store, covariate, trait, everybody, tmp_path / "work", published=scores, **changes)

    one = _score(rows, np.ones(3))
    assert len({request_problem(asked()), request_problem(asked(one)), request_problem(asked(replace(one, digest="another")))}) == 3
    with pytest.raises(InputError, match="two of the published scores are called PGS000001"):
        asked(one, one)
    with pytest.raises(InputError, match="can't go on from an earlier one"):
        asked(one, begun=tmp_path / "earlier")


def test_a_finished_result_is_not_taken_for_that_of_another_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The fit is a stand-in that saves a made-up model."""
    _records, _store_there, _finished, table = _result(tmp_path)
    store, file = tmp_path / "stated", tmp_path / "PGS000001.txt"
    import_genotypes([tmp_path / "own.vcf"], store, None, 1, 1 << 30, build="GRCh38")
    model = _model(np.random.default_rng(1), store)
    model = replace(model, certificate={**model.certificate, "effective_effects": np.array([5.0, 0.0]), PUBLISHED_WEIGHT: np.array([[0.5], [0.25]]), PUBLISHED_ERROR: np.array([[0.1], [0.05]])})

    def written(weight: float) -> None:
        rows = "".join(f"1\t{1_000 + 100 * number}\tG\tA\t{weight}\n" for number in range(5))
        file.write_text(f"#pgs_id=PGS000001\n#genome_build=GRCh38\nchr_name\tchr_position\teffect_allele\tother_allele\teffect_weight\n{rows}")

    def save(request: FitRequest, target: Path) -> None:
        assert [score.rows.tolist() for score in request.published] == [[0, 1, 2, 3, 4]]
        save_model(target, replace(model, provenance=replace(model.provenance, problem_digest=request_problem(request))))

    monkeypatch.setattr(results, "save_fit", save)
    monkeypatch.setattr(results, "effect_report", lambda *_given: ([],))
    asked = store, table, tmp_path / "result_with_score", model.model_names, model.covariate_names, "0", (f"{model.model_names[1]}=0.1",), cpu_budget(), (file,)
    written(0.1)
    fit_people(*asked)
    said = (tmp_path / "result_with_score" / SUMMARY).read_text()
    assert f"{model.model_names[0]}: PGS000001 0.5 (0.1)" in said and f"{model.model_names[1]}: PGS000001 0.25 (0.05)" in said
    assert said.count("beyond the published scores the fit found no genetic variance it can measure") == 1
    assert "in the store are 5 of its 5 variants" in said and "only if nobody here was in the study behind PGS000001" in said
    fit_people(*asked)
    written(0.2)
    with pytest.raises(InputError, match="other genotypes, people, traits, covariates or published scores"):
        fit_people(*asked)
    assert (tmp_path / "result_with_score" / MODEL).exists()
