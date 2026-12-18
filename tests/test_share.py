"""The version of a model to give away: it keeps what enough people carry, scores by that alone, and leaves the fit's own model as it is."""
from __future__ import annotations

import gzip
import shutil
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.artifact import load_model, save_model
from sv_pgs.config import InputError
from sv_pgs.dosage_store import DosageStore
from sv_pgs.genotype_files import SITES_FILE
from sv_pgs.results import ACCURACY, COLUMNS, FIRST_MODEL, MODEL, PEOPLE, SUMMARY, score_people
from sv_pgs.share import carriers_of, share_model
from sv_pgs.tables import Reading, read_table
from tests.budgets import cpu_budget
from tests.test_other_records import PEOPLE as COUNT
from tests.test_other_records import Record, _fitted

TRAINED = 16


def _carriers(records: list[Record], people: np.ndarray) -> np.ndarray:
    """How many of the ``people`` carry the rarer allele of each record, or another copy number than most of the store have."""
    counted = []
    for record in records:
        copies = record[-1] if record[-1].ndim == 1 else record[-1].sum(axis=1)
        one, other = (copies != np.bincount(copies).argmax(), copies == np.bincount(copies).argmax()) if record[-1].ndim == 1 else (copies > 0, copies < 2)
        counted.append(min(one[people].sum(), other[people].sum()))
    return np.array(counted)


def _result(tmp_path: Path) -> tuple[list[Record], Path, Path, Path]:
    """A finished result of a made-up model that all people trained, seven of them cases. Those after the first ``TRAINED`` were held out from the first model, which is the same here."""
    records, store, model = _fitted(tmp_path)
    result, table = tmp_path / "result", tmp_path / "people.tsv"
    save_model(result / MODEL, model)
    save_model(result / FIRST_MODEL, model)
    shutil.copyfile(store / SITES_FILE, result / SITES_FILE)
    (result / SUMMARY).write_text("finished\n")
    Reading({}, frozenset()).write(result / COLUMNS, dict(zip(model.model_names, model.trait_types)), model.covariate_names)
    rng, traits = np.random.default_rng(7), "\t".join(model.model_names)
    used = ["training" if person < TRAINED else "held out first" for person in range(COUNT)]
    (result / PEOPLE).write_text(f"id\t{traits}\n" + "".join(f"P{person}\t{role}\t{role}\n" for person, role in enumerate(used)))
    table.write_text(
        "\t".join(["id", *model.covariate_names, *model.model_names]) + "\n"
        + "".join(f"P{person}\t{rng.normal():.3f}\t{person % 2}\t{rng.normal():.3f}\t{int(person < 6 or person == TRAINED)}\n" for person in range(COUNT))
    )
    return records, store, result, table


def test_carriers_are_counted_among_those_who_trained_each_trait(tmp_path: Path) -> None:
    records, store, _model = _fitted(tmp_path)
    columns, training = np.random.default_rng(8).permutation(COUNT)[:20], np.random.default_rng(9).random((20, 3)) < 0.6
    rows = np.array([0, 3, 21, 22, 24, 26, 27, 28, 29])
    with DosageStore.open(store) as opened:
        found = carriers_of(opened, columns, training, rows)
    np.testing.assert_array_equal(found, np.stack([_carriers(records, columns[own])[rows] for own in training.T], axis=1))


def test_the_version_to_give_away_scores_by_what_enough_people_carry(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    records, store, result, table = _result(tmp_path)
    before = {path: path.read_bytes() for path in result.rglob("*") if path.is_file()}
    counted, whole = _carriers(records, np.arange(COUNT)), load_model(result / MODEL)
    carriers = int(np.sort(counted[whole.scoring[0].store_rows])[8])  # some of the first trait's variants go, and most stay
    left_out = share_model(result, store, table, tmp_path / "shared", carriers, cpu_budget())
    assert {path: path.read_bytes() for path in result.rglob("*") if path.is_file()} == before
    assert set(left_out) == ({whole.model_names[1]} if carriers > 7 else set())
    shared, scoring = load_model(tmp_path / "shared" / MODEL), whole.scoring[0]
    kept = counted[scoring.store_rows] >= carriers
    assert 0 < kept.sum() < kept.size and shared.scoring[0].store_rows.size == kept.sum() and shared.scoring[0].missing_variance > 0.0
    with gzip.open(tmp_path / "shared" / SITES_FILE, "rt") as lines:
        names = [line.split("\t")[2] for line in lines if not line.startswith("#")]
    assert [names[row] for row in shared.scoring[0].store_rows] == [records[row][2] for row in scoring.store_rows[kept]]
    assert all(counted[[record[2] for record in records].index(name)] >= carriers for name in names)
    assert not (tmp_path / "shared" / PEOPLE).exists()

    # The same people from the same store: the sum over what is kept, in a wider range, and who trained it isn't told.
    for name in ("shared", "result"):
        score_people(tmp_path / name, store, table, tmp_path / f"{name}.tsv", cpu_budget())
    ours, full = ({key: values[:COUNT] for key, values in read_table(tmp_path / f"{name}.tsv").items()} for name in ("shared", "result"))  # the first trait's
    with DosageStore.open(store) as opened:
        codes = np.array(opened.read_codes(0, opened.n_variants)).astype(float) - 127.0
    standard = (codes[scoring.store_rows] - scoring.signed_means[:, None]) / scoring.signed_scales[:, None]
    np.testing.assert_allclose([float(value) for value in ours["score"]], np.where(kept, scoring.coefficients, 0.0) @ standard, rtol=1e-4, atol=1e-4)
    wide, narrow = (np.array(of["score_high"], dtype=float) - np.array(of["score_low"], dtype=float) for of in (ours, full))
    assert wide.mean() > narrow.mean() and set(ours["used_as"]) == {"not told"} and set(full["used_as"]) == {"training"}

    # They have the trait and trained the model, so nothing they show is an accuracy. Only somebody who knows that they are new can say so, and a result that knows better doesn't believe it.
    assert not list(tmp_path.glob("*.accuracy.tsv")) and "can't be told apart from new ones here" in capsys.readouterr().out
    score_people(tmp_path / "shared", store, table, tmp_path / "new.tsv", cpu_budget(), new=True)
    assert set(read_table(tmp_path / "new.tsv")["used_as"]) == {"new"} and (tmp_path / "new.accuracy.tsv").exists()
    with pytest.raises(InputError, match=f"{COUNT} of the people in .* were in the fit, such as P0"):
        score_people(tmp_path / "result", store, table, tmp_path / "wrong.tsv", cpu_budget(), new=True)


def test_what_rests_on_few_people_is_left_out_or_refused(tmp_path: Path) -> None:
    _records, store, result, table = _result(tmp_path)
    measured, yes_no = load_model(result / MODEL).model_names
    assert share_model(result, store, table, tmp_path / "eight", 8, cpu_budget()) == {yes_no: "fewer than 8 of the people who trained it are cases"}
    assert load_model(tmp_path / "eight" / MODEL).model_names == (measured,) and read_table(tmp_path / "eight" / ACCURACY)["trait"] == [measured] * 3
    assert "in 8 people held out from the first model, that one's genetic score has an r2 of" in (tmp_path / "eight" / SUMMARY).read_text()
    with pytest.raises(InputError, match="fewer than 25 people trained it"):
        share_model(result, store, table, tmp_path / "none", 25, cpu_budget())
    lines = table.read_text().splitlines(keepends=True)
    table.write_text("".join(lines[:5] + lines[6:]))
    with pytest.raises(InputError, match="lacks 1 people of the fit, such as P4"):
        share_model(result, store, table, tmp_path / "none", 2, cpu_budget())
    assert not (tmp_path / "none").exists()
