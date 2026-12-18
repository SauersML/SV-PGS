"""What a table of people says, and what is told to somebody whose table says something else than they think."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs.config import InputError, TraitType
from sv_pgs.results import accuracy
from sv_pgs.tables import People, Reading, read_table

STORE = ["007", "p2", "p3", "p4", "p5"]


def _people(folder: Path, text: str) -> People:
    (folder / "people.tsv").write_text(text)
    return People.read(folder / "people.tsv", STORE, folder / "store")


def test_people_are_found_by_their_ids_as_they_are_written(tmp_path: Path) -> None:
    people = _people(tmp_path, "#IID\theight\tsex\np3\t1.5\tmale\n007\tNA\tfemale\nstranger\t2\tmale\np2\t-3\t\n")
    assert people.names == ["p3", "007", "p2"] and people.store_columns.tolist() == [2, 0, 1]
    height, kind = people.trait("height")
    np.testing.assert_array_equal(height, [1.5, np.nan, -3.0])
    assert kind == TraitType.QUANTITATIVE


@pytest.mark.parametrize("separator", ["\t", ";", ",", " "])
def test_columns_may_be_apart_by_tabs_commas_or_spaces(tmp_path: Path, separator: str) -> None:
    (tmp_path / "table").write_text(f"id{separator}x\na{separator}1\nb{separator}NA\n")
    assert read_table(tmp_path / "table") == {"id": ["a", "b"], "x": ["1", ""]}


@pytest.mark.parametrize("written", ["1 0 NA 1", "2 1 NA 2", "yes no NA yes", "Case control . case", "TRUE FALSE nan TRUE"])
def test_a_yes_no_trait_is_known_however_it_is_written(tmp_path: Path, written: str) -> None:
    people = _people(tmp_path, "id\till\n" + "".join(f"{name}\t{value}\n" for name, value in zip(STORE, written.split())))
    values, kind = people.trait("ill")
    np.testing.assert_array_equal(values, [1.0, 0.0, np.nan, 1.0])
    assert kind == TraitType.BINARY


def test_a_measured_minus_nine_is_a_value(tmp_path: Path) -> None:
    for number, text in enumerate(("-9 -3 4", "-9.0 1 4")):
        (tmp_path / str(number)).mkdir()
        values, kind = _people(tmp_path / str(number), "id\tx\n" + "".join(f"{name}\t{value}\n" for name, value in zip(STORE, text.split()))).trait("x")
        assert values[0] == -9.0 and kind == TraitType.QUANTITATIVE


@pytest.mark.parametrize("written, values, kind", [
    ("-9 -9 3.5 1", [np.nan, np.nan, 3.5, 1.0], TraitType.QUANTITATIVE), ("1 2 -9 1", [0.0, 1.0, np.nan, 0.0], TraitType.BINARY), ("4 inf 3 -inf", [4.0, np.nan, 3.0, np.nan], TraitType.QUANTITATIVE),
])
def test_what_is_not_known_is_told_and_counts_as_missing(tmp_path: Path, capsys: pytest.CaptureFixture[str], written: str, values: list[float], kind: TraitType) -> None:
    people = _people(tmp_path, "id\tx\n" + "".join(f"{name}\t{value}\n" for name, value in zip(STORE, written.split())))
    found, its = people.trait("x")
    np.testing.assert_array_equal(found, values)
    assert its == kind and "taken as not known" in "".join(capsys.readouterr())


def test_a_person_with_several_lines_counts_once(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    people = _people(tmp_path, "id\tx\till\tsex\tage\np2\t1.5\t0\tmale\t40\np3\t7\t1\tmale\t50\np2\t2.5\t1\tmale\t\np4\t3\t0\tfemale\t61\np4\t3\t0\tmale\t61\n")
    assert people.names == ["p2", "p3", "p4"] and people.table == {"id": ["p2", "p3", "p4"], "x": ["2.0", "7", "3"], "ill": ["", "1", "0"], "sex": ["male", "male", ""], "age": ["40", "50", "61"]}
    said = "".join(capsys.readouterr())
    assert "2 people, such as p2, have several lines" in said and "different things" not in said
    for name, told in (("x", "x: 1 people have lines that say different things, and the mean"), ("ill", "ill: 1 people have lines that say different things, and count as not known")):
        people.trait(name)
        assert told in "".join(capsys.readouterr())


def test_nobody_gets_the_mean_of_a_yes_and_a_no_or_of_two_families(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A mean of 1.5 made a number of a trait written PLINK's way, and a value of each 0 that stands for a missing one."""
    people = _people(tmp_path, "id\till\tFID\ttest\np2\t1\t12\t1\np2\t2\t14\t0\np3\t1\t12\t0\np4\t0\t14\t0\n007\t2\t16\t1\n")
    assert people.table["ill"] == ["", "1", "0", "2"] and people.table["FID"] == ["", "12", "14", "16"]
    with pytest.raises(InputError, match="write NA instead of 0"):
        people.trait("ill")
    capsys.readouterr()
    people.held_out("0.5")
    assert "FID: 1 people have lines that say different things, and count as not known" in "".join(capsys.readouterr())
    assert people.held_out("test").tolist() == [False, False, False, True]
    assert "test: 1 people have lines that say different things, and count as not known" in "".join(capsys.readouterr())


def test_numbers_with_a_decimal_comma_are_read_between_semicolons(tmp_path: Path) -> None:
    (tmp_path / "table").write_text("id;x;y;words\r\na;1,5;-2;1,2\r\nb;NA;3,25;c,d\r\n")
    assert read_table(tmp_path / "table") == {"id": ["a", "b"], "x": ["1.5", ""], "y": ["-2", "3.25"], "words": ["1,2", "c,d"]}


def test_a_comma_that_may_set_thousands_apart_is_no_decimal_comma(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """1,750 would be a thousand times too small beside 950. Another number of the table can say what its commas are."""
    for others, height, said in ((("2", "3"), "1,750", "aren't read as numbers"), (("2", "1,5"), "1.750", "read as a decimal one"), (("0,125", "3"), "1.750", "read as a decimal one")):
        (tmp_path / "table").write_text(f"id;x;y\na;950;{others[0]}\nb;1,750;{others[1]}\n")
        assert read_table(tmp_path / "table")["x"] == ["950", height] and said in "".join(capsys.readouterr())


def test_groups_become_columns_that_new_people_get_too(tmp_path: Path) -> None:
    people = _people(tmp_path, "id\tcentre\tage\n007\tnorth\t40\np2\tsouth\t50\np3\tnorth\t60\np4\teast\t\np5\t\t70\n")
    names, values, groups = people.covariates(["centre", "age"])
    assert names == ["centre=south", "centre=east", "age"]
    np.testing.assert_array_equal(values, [[0, 0, 40], [1, 0, 50], [0, 0, 60], [0, 1, np.nan], [np.nan, np.nan, 70]])
    np.testing.assert_array_equal(people.as_fitted(names, groups), values)
    Reading(groups, frozenset({"ill"})).write(tmp_path / "columns.tsv", {"height": TraitType.QUANTITATIVE, "ill": TraitType.BINARY, "tall": TraitType.BINARY}, ["centre", "age"])
    assert Reading.read(tmp_path / "columns.tsv") == Reading({"centre": ["north", "south", "east"]}, frozenset({"ill"}))


@pytest.mark.parametrize("written, said", [
    ("male female male", "the covariate sex is female, male here, and M, F in the table of the fit, which doesn't have 'male', the value of 2 of 3 here"),
    ("m f NA", "doesn't have 'm', the value of 1 of 3"),
    ("1 2 1", "doesn't have '1', the value of 2 of 3"),
    ("M F X", "doesn't have 'X', the value of 1 of 3"),
])
def test_a_group_that_the_fit_does_not_know_is_refused(tmp_path: Path, written: str, said: str) -> None:
    """It would count as the group that the others are compared with."""
    people = _people(tmp_path, "id\tsex\n" + "".join(f"{name}\t{value}\n" for name, value in zip(STORE, written.split())))
    with pytest.raises(InputError, match=said):
        people.as_fitted(["sex=F"], {"sex": ["M", "F"]})


@pytest.mark.parametrize("written, said", [("0 1 1", "is 0, 1 here, and 1, 2 in the table of the fit, which doesn't have '0', the value of 1 of 3"), ("3 3 1", "doesn't have '3', the value of 2 of 3"), ("M F M", "doesn't have 'M', the value of 2 of 3"), ("2.0 1 NA", None), ("2 2 2", None)])
def test_a_covariate_of_two_numbers_has_the_same_two_for_new_people(tmp_path: Path, written: str, said: str | None) -> None:
    """A sex that is 1 or 2 in the one table and 0 or 1 in the other would move everybody's prediction."""
    (tmp_path / "fit").mkdir()
    fitted = _people(tmp_path / "fit", "id\tsex\tage\tsame\n" + "".join(f"{name}\t{sex}\t{age}\t5\n" for name, sex, age in zip(STORE, "1212", (40, 50, 60, 70))))
    names, _values, groups = fitted.covariates(["sex", "age", "same"])
    Reading(groups, frozenset()).write(tmp_path / "columns.tsv", {}, ["sex", "age", "same"])
    assert names == ["sex", "age", "same"] and Reading.read(tmp_path / "columns.tsv").groups == groups == {"sex": ["1", "2"], "same": ["5"]}
    people = _people(tmp_path, "id\tsex\tage\n" + "".join(f"{name}\t{value}\t33\n" for name, value in zip(STORE, written.split())))
    if said is None:
        np.testing.assert_array_equal(people.as_fitted(["sex", "age"], groups)[:, 0], [float(value) if value != "NA" else np.nan for value in written.split()])
    else:
        with pytest.raises(InputError, match=said):
            people.as_fitted(["sex", "age"], groups)


@pytest.mark.parametrize("written, one_is_no, values", [
    ("1 1 NA", True, [0, 0, np.nan]), ("1 1 NA", False, [1, 1, np.nan]), ("2 2 NA", True, [1, 1, np.nan]), ("2 1 NA", False, [1, 0, np.nan]), ("yes no NA", True, [1, 0, np.nan]),
    ("0 1 NA", True, None), ("0 1 2", False, None), ("3 1 0", False, None), ("tall 1 0", False, None),
])
def test_a_yes_no_trait_of_new_people_means_what_it_meant_in_the_fit(tmp_path: Path, written: str, one_is_no: bool, values: list[float] | None) -> None:
    people = _people(tmp_path, "id\till\n" + "".join(f"{name}\t{value}\n" for name, value in zip(STORE, written.split())))
    if values is None:
        with pytest.raises(InputError, match="ill has"):
            people.trait_as_fitted("ill", TraitType.BINARY, one_is_no)
    else:
        np.testing.assert_array_equal(people.trait_as_fitted("ill", TraitType.BINARY, one_is_no), values)


def test_the_same_people_are_held_out_in_every_run_and_families_stay_together(tmp_path: Path) -> None:
    names = [f"n{number}" for number in range(4_000)]
    (tmp_path / "all.tsv").write_text("id\tfamily\n" + "".join(f"{name}\t{number // 2}\n" for number, name in enumerate(names)))
    (tmp_path / "some.tsv").write_text("id\tfamily\n" + "".join(f"{name}\t{number // 2}\n" for number, name in reversed(list(enumerate(names))) if number % 3))
    every, some = (People.read(tmp_path / file, names, tmp_path / "store") for file in ("all.tsv", "some.tsv"))
    held = dict(zip(every.names, every.held_out("0.25").tolist()))
    assert abs(sum(held.values()) / len(names) - 0.25) < 0.04 and all(held[names[row]] == held[names[row + 1]] for row in range(0, len(names), 2))
    assert dict(zip(some.names, some.held_out("0.25").tolist())) == {name: held[name] for name in some.names}
    assert not every.held_out("0").any()


@pytest.mark.parametrize("text, ask, said", [
    ("name\tx\np2\t1\n", None, "no column named id"),
    ("id\tx\nP2\t1\nP3\t1\n", None, "the table has people such as P2, P3, the genotypes such as 007, p2, p3"),
    ("id\tx\np2\t1\t5\n", None, "line 2: 3 values, but the first line names 2 columns"),
    ("id\tx\np2\t1\n", lambda people: people.trait("y"), "no column named 'y'; its columns are id, x"),
    ("id\tx\np2\ttall\n", lambda people: people.trait("x"), "has the value 'tall'"),
    ("id\tx\np2\t0\np3\t1\np4\t2\n", lambda people: people.trait("x"), "write NA instead of 0"),
    ("id\tx\np2\t40\np3\t?\n", lambda people: people.covariates(["x"]), "has numbers, such as 40, and texts, such as '?'"),
    ("id\tx\np2\ta\np3\tb\np4\tc\n", lambda people: people.covariates(["x"]), "most people have a text that nobody else has"),
    ("id\tx\np2\t1\n", lambda people: people.held_out("half"), "'half' is neither"),
    ("id\tx\np2\t1\n", lambda people: people.held_out("20"), "a share lies between 0 and 1"),
])
def test_a_table_that_cannot_be_used_is_refused_with_what_is_wrong(tmp_path: Path, text: str, ask, said: str) -> None:
    with pytest.raises(InputError) as refused:
        people = _people(tmp_path, text)
        ask(people)
    assert said in str(refused.value)


def test_people_of_the_same_group_are_equal_where_the_covariates_are_measured_alone() -> None:
    """Beside a group of two the AUC is a half and half of how much more often the cases are in the group with the larger chance, to the last digit, whatever the score is."""
    rng = np.random.default_rng(3)
    for _trait in range(20):
        group, score, ill = rng.integers(0, 2, 2_000).astype(float), rng.normal(0.0, 0.5, 2_000), np.zeros(2_000)
        ill[rng.choice(2_000, 20, replace=False)] = 1.0
        rows = {row[4]: row for row in accuracy("y", TraitType.BINARY, ill, score, -2.3 + 0.7 * group, 1)}
        assert rows["covariates"][6] == pytest.approx(0.5 + 0.5 * (group[ill == 1.0].mean() - group[ill == 0.0].mean()), abs=1e-12)


def test_the_accuracy_s_ranges_hold_the_truth_as_often_as_they_say() -> None:
    """A score that explains a quarter of what the covariates leave, and an AUC of the same score, in 2,000 samples of 300 people."""
    rng, held = np.random.default_rng(1), np.zeros(2)
    truth = 0.75  # of a case's score, which is higher by this many standard deviations: AUC Phi(d / sqrt 2)
    shift = 0.9538725524
    for _sample in range(2_000):
        score, noise, age = rng.normal(size=(3, 300))
        measured = {row[4]: row for row in accuracy("x", TraitType.QUANTITATIVE, 0.5 * score + age + np.sqrt(0.75) * noise, 0.5 * score, age, 1)}
        held[0] += measured["score"][7] <= 0.25 <= measured["score"][8]
        ill = np.arange(300) < 90
        case, = accuracy("y", TraitType.BINARY, ill.astype(float), score + shift * ill, np.zeros(300), 1)
        held[1] += case[7] <= truth <= case[8]
    assert np.all(np.abs(held / 2_000 - 0.95) < 0.02)
