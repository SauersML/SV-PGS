"""`sv-pgs fit` learns twice: from all but the people held out, whom it measures the score on, and then from everybody."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import results
from sv_pgs.artifact import save_model
from sv_pgs.config import InputError
from sv_pgs.fit_model import FitRequest, request_problem
from sv_pgs.results import ACCURACY, FIRST_MODEL, MODEL, PEOPLE, SCORES, SUMMARY, fit_people, score_people
from sv_pgs.tables import read_table
from tests.budgets import cpu_budget
from tests.test_artifact import _model
from tests.test_share import _result


def test_a_stop_in_the_second_fit_costs_neither_the_first_nor_what_it_measured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The fits are stand-ins that save a made-up model; the second one stops when it is first asked for."""
    _records, store, _finished, table = _result(tmp_path)
    fits: list[tuple[str, np.ndarray]] = []
    measured, scored = [], results.scored

    def save(request: FitRequest, target: Path) -> None:
        fits.append((target.name, request.training.copy()))
        if len(fits) == 2:
            raise KeyboardInterrupt
        model = _model(np.random.default_rng(len(fits)), store)
        save_model(target, replace(model, provenance=replace(model.provenance, problem_digest=request_problem(request))))

    monkeypatch.setattr(results, "save_fit", save)
    monkeypatch.setattr(results, "scored", lambda *given: measured.append(1) or scored(*given))
    monkeypatch.setattr(results, "effect_report", lambda *_given: ([],))
    folder, model = tmp_path / "twice", _model(np.random.default_rng(0), store)
    asked = store, table, folder, model.model_names, model.covariate_names, "0.3", (), cpu_budget()
    with pytest.raises(KeyboardInterrupt):
        fit_people(*asked)
    before = (folder / ACCURACY).read_text(), (folder / SCORES).read_text()
    assert not (folder / PEOPLE).exists() and not (folder / SUMMARY).exists()

    assert fit_people(*asked) == {} and [name for name, _training in fits] == [FIRST_MODEL, MODEL, MODEL] and len(measured) == 1
    assert ((folder / ACCURACY).read_text(), (folder / SCORES).read_text()) == before
    first, everybody = fits[0][1], fits[2][1]
    assert everybody.all() and (first.sum(axis=0) < len(first)).all() and np.array_equal(fits[1][1], everybody)
    roles, accuracy, said = read_table(folder / PEOPLE), read_table(folder / ACCURACY), (folder / SUMMARY).read_text()
    for trait, trained in zip(model.model_names, first.T):
        assert roles[trait] == np.where(trained, "training", "held out first").tolist()
    assert set(accuracy["learned_from"]) == {str(first[:, 0].sum())} and f"a first model, which learned from {first[:, 0].sum()} others" in said and "The final model learned from everybody" in said

    # The model that is handed out has seen all of them, so nothing it says of them is an accuracy.
    score_people(folder, store, table, tmp_path / "scores.tsv", cpu_budget())
    assert set(read_table(tmp_path / "scores.tsv")["used_as"]) == {"training"} and not (tmp_path / "scores.accuracy.tsv").exists()

    # What another version of the package fitted isn't taken over in silence.
    (folder / SUMMARY).unlink()
    monkeypatch.setattr(results, "code_digest", lambda: "another")
    with pytest.raises(InputError, match="another version of this package"):
        fit_people(*asked)


def test_with_nobody_held_out_there_is_one_fit_and_a_prevalence_needs_no_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _records, store, _finished, table = _result(tmp_path)
    model, fits = _model(np.random.default_rng(1), store), []

    def save(request: FitRequest, target: Path) -> None:
        fits.append((target.name, bool(request.training.all())))
        save_model(target, replace(model, provenance=replace(model.provenance, problem_digest=request_problem(request))))

    monkeypatch.setattr(results, "save_fit", save)
    prevalences = []
    monkeypatch.setattr(results, "effect_report", lambda *given: prevalences.append(given[3]) or ([],))
    measured, yes_no = model.model_names
    asked = store, table, tmp_path / "once", model.model_names, model.covariate_names, "0"
    fit_people(*asked, (), cpu_budget())
    assert fits == [(MODEL, True)] and not (tmp_path / "once" / ACCURACY).exists() and not (tmp_path / "once" / FIRST_MODEL).exists()
    said = (tmp_path / "once" / SUMMARY).read_text()
    assert "nothing here says how good the score is" in said and f"--prevalence {yes_no}=SHARE" in said

    # A finished result takes it up, with the models that it has.
    with pytest.raises(FileExistsError):
        fit_people(*asked, (), cpu_budget())
    fit_people(*asked, (f"{yes_no}=0.1",), cpu_budget())
    assert len(fits) == 1 and prevalences == [{}, {yes_no: 0.1}] and "--prevalence" not in (tmp_path / "once" / SUMMARY).read_text()
    for wrong, why in ((f"{measured}=0.1", "is a measured trait"), ("height=0.1", "is none of the traits"), ("0.1", "it takes TRAIT=SHARE"), (f"{yes_no}=10", "between 0 and 1"), (f"{yes_no}=10%", "between 0 and 1")):
        with pytest.raises(InputError, match=why):
            fit_people(*asked, (wrong,), cpu_budget())


def test_a_trait_that_is_the_same_for_everybody_is_left_out_and_the_others_are_fitted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _records, store, _finished, table = _result(tmp_path)
    lines, model, fits = table.read_text().splitlines(), _model(np.random.default_rng(1), store), []
    table.write_text("\n".join([f"{lines[0]}\tshoes\thats", *(f"{line}\t2\tNA" for line in lines[1:])]) + "\n")
    with pytest.raises(InputError, match="shoes: it is 2 for everybody who counts, so nothing can be learned about it; hats: nobody with genotypes"):
        fit_people(store, table, tmp_path / "alike", ["shoes", "hats"], (), "0.3", (), cpu_budget())

    def save(request: FitRequest, target: Path) -> None:
        fits.append(request.model_names)
        save_model(target, replace(model, provenance=replace(model.provenance, problem_digest=request_problem(request))))

    monkeypatch.setattr(results, "save_fit", save)
    monkeypatch.setattr(results, "effect_report", lambda *_given: ([],))
    failed = fit_people(store, table, tmp_path / "beside", ["shoes", *model.model_names, "hats"], model.covariate_names, "0", ("shoes=0.1",), cpu_budget())
    assert fits == [model.model_names] and list(failed) == ["shoes", "hats"] and failed["shoes"].startswith("it is 2 for everybody")
    assert "shoes: NO FIT" in (tmp_path / "beside" / SUMMARY).read_text() and "shoes" not in read_table(tmp_path / "beside" / PEOPLE)


def test_somebody_hears_of_a_value_that_outweighs_all_others_and_of_a_trait_that_is_nearly_always_the_same() -> None:
    heights = np.random.default_rng(2).normal(170.0, 10.0, 500)
    assert results.said_of_values("height", heights, [str(value) for value in heights]) == []
    heights[7] = 1_750_000.0
    (line,) = results.said_of_values("height", heights, [str(value) for value in heights])
    assert line.startswith("height: one person's value, 1750000.0, makes up 99.8% of its variance") and line.endswith("write NA there")
    drinks = np.concatenate([np.zeros(470), np.arange(1.0, 31.0)])
    (line,) = results.said_of_values("drinks", drinks, [str(value) for value in drinks])
    assert line.startswith("drinks is 0 for 94.0% of the people. Once yes/no fits are released, a yes/no trait")


def test_a_result_is_not_written_into_the_store(tmp_path: Path) -> None:
    _records, store, _finished, table = _result(tmp_path)
    before = sorted(store.rglob("*"))
    with pytest.raises(InputError, match="is there already, and isn't a result"):
        fit_people(store, table, store, ["shoes"], (), "0.3", (), cpu_budget())
    assert sorted(store.rglob("*")) == before


@pytest.mark.parametrize("settled, said", [
    ((True, True), "everybody. It should be a little better than that,"), ((True, False), "everybody. For height it should be a little better than that,"), ((False, False), "everybody. Nobody is left to measure it."),
])
def test_only_a_fit_that_settled_is_said_to_be_better_than_the_first_one(settled: tuple[bool, bool], said: str) -> None:
    measured = [(trait, "measured", 400, "NA", "score", "r2", 0.3, 0.2, 0.4, 1_600, "") for trait in ("height", "ldl")]
    model = SimpleNamespace(model_names=("height", "ldl"), converged=settled, covariate_names=())
    assert said in "\n".join(results._said_of_accuracy(measured, model, first=True))
