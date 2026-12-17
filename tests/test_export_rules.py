"""What may leave the workspace: no table shows or gives back a count of 1 to 20 people."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from all_of_us import output_tables, phenotypes
from all_of_us.held_out import HeldOutCell, held_out_cells, partition_hidden
from all_of_us.output_tables import check_exportable
from all_of_us.pipeline import _export_step


def test_export_refuses_a_count_of_one_to_twenty(tmp_path: Path) -> None:
    table = tmp_path / "accuracy.tsv"
    table.write_text("trait\tcell\tlevel\tn\tmetric\tvalue\nldl\tfold\t0\t25\tr2\t0.1\nldl\thalf\tlong_read\t1-20 (suppressed)\t\t\n")
    check_exportable(table)
    table.write_text("trait\tcell\tlevel\tn\tmetric\tvalue\nldl\thalf\tlong_read\t7\tr2\t0.3\n")
    with pytest.raises(ValueError, match="below 21"):
        check_exportable(table)
    # A disease cell's case count is a participant count too.
    table.write_text("trait\tarm\tcell\tlevel\tn\tcases\tmetric\tvalue\naf\twith_sv\tall\tall\t400\t12\tauc\t0.7\n")
    with pytest.raises(ValueError, match="below 21"):
        check_exportable(table)


def test_a_case_count_is_shown_only_where_neither_it_nor_the_controls_it_implies_is_one_to_twenty() -> None:
    assert output_tables.cases_text(400, 30) == "30" and output_tables.cases_text(400, 0) == "0"
    # 25 cases of 30 imply 5 controls; 400 rows with 390 cases imply 10.
    assert output_tables.cases_text(30, 25) == "suppressed" and output_tables.cases_text(400, 390) == "suppressed"
    assert output_tables.cases_text(400, 12) == "suppressed" and output_tables.cases_text(50, None) == ""
    assert not output_tables.values_shown(30, 25) and output_tables.values_shown(60, 30) and output_tables.values_shown(21, None)


def test_report_cells_hide_the_levels_from_which_a_small_count_would_follow() -> None:
    """Each family of cells partitions the held-out rows, so a level's small count is hidden with the smallest others
    until the hidden ones hold at least MINIMUM_REPORTED_PARTICIPANTS rows, cases and controls."""
    # (ancestry, rows, cases) and (half, rows): every level's rows and cases are its first ones.
    ancestry = (("eur", 300, 40), ("afr", 100, 25), ("amr", 30, 10), ("eas", 25, 0))
    total = sum(rows for _level, rows, _cases in ancestry)
    targets = np.zeros(total)
    starts = np.cumsum([0] + [rows for _level, rows, _cases in ancestry])
    members = {}
    for (level, rows, cases), start in zip(ancestry, starts):
        targets[start : start + cases] = 1.0
        members[level] = np.arange(start, start + rows)
    cells = [("all", "all", HeldOutCell((np.arange(total),)))]
    cells += [("ancestry", level, HeldOutCell((rows,))) for level, rows in members.items()]
    cells += [("half", "A", HeldOutCell((np.arange(440),))), ("half", "B", HeldOutCell((np.arange(440, total),)))]
    # Cases: amr's 10 hides afr's 25 (the smallest other) with it; controls: amr's 20 hides eas's 25; rows: half B's 15
    # hides half A's.
    assert partition_hidden(cells, targets, True) == {
        ("ancestry", "amr"): "cases", ("ancestry", "afr"): "cases", ("ancestry", "eas"): "cases", ("half", "A"): "rows", ("half", "B"): "rows",
    }
    assert partition_hidden(cells, targets, False) == {("half", "A"): "rows", ("half", "B"): "rows"}
    # A total itself suppressed hides every level that is not empty.
    small = [("all", "all", HeldOutCell((np.arange(15),))), ("ancestry", "eur", HeldOutCell((np.arange(15),))), ("ancestry", "afr", HeldOutCell((np.arange(0),)))]
    assert partition_hidden(small, np.zeros(15), False) == {("ancestry", "eur"): "rows"}
    # So does a disease's total of 5 cases, also where a level has none: its 0 would say among whom the 5 are.
    few = [("all", "all", HeldOutCell((np.arange(400),))), ("ancestry", "eur", HeldOutCell((np.arange(300),))), ("ancestry", "afr", HeldOutCell((np.arange(300, 400),)))]
    assert partition_hidden(few, (np.arange(400) < 5).astype(np.float64), True) == {("ancestry", "eur"): "cases", ("ancestry", "afr"): "cases"}


def test_a_grouping_hides_the_levels_the_all_cell_would_give_back() -> None:
    # A level of 15 is hidden, and the next smallest with it, so the total less the shown levels is 0 or at least 21.
    assert phenotypes.suppressed_levels({"eur": (1000,), "amr": (15,), "afr": (385,)}) == {"amr", "afr"}
    assert phenotypes.suppressed_levels({"eur": (1000,), "amr": (0,), "afr": (385,)}) == set()
    # A disease's cases are a partition of their own: 10 cases hide a level of 100 people.
    assert phenotypes.suppressed_levels({"eur": (500, 200, 300), "afr": (100, 10, 90), "sas": (400, 150, 250)}) == {"afr", "sas"}
    observed = np.ones(1000, dtype=bool)
    ancestry = np.array(["eur"] * 600 + ["afr"] * 385 + ["amr"] * 15)
    cells = held_out_cells(observed, np.zeros(1000, dtype=np.int64), (0,), {"ancestry": ancestry})
    assert [(cell, level, held.count) for cell, level, held in cells] == [("all", "all", 1000), ("fold", "0", 1000), ("ancestry", "afr", 385), ("ancestry", "amr", 15), ("ancestry", "eur", 600)]
    targets = np.zeros(1000)
    assert partition_hidden(cells, targets, False) == {("ancestry", "amr"): "rows", ("ancestry", "afr"): "rows"}
    # Without the small level, a disease's 5 cases among the afr group hide its cases and the other group's with them.
    ancestry[-15:] = "eur"
    targets[600:605], targets[:300] = 1.0, 1.0
    cells = held_out_cells(observed, np.zeros(1000, dtype=np.int64), (0,), {"ancestry": ancestry})
    assert partition_hidden(cells, targets, True) == {("ancestry", "afr"): "cases", ("ancestry", "eur"): "cases"}
    assert partition_hidden(cells, targets, False) == {}
    assert output_tables.hidden_counts(385, True, "cases") == ("385", "suppressed") and output_tables.hidden_counts(385, True) == ("suppressed", "suppressed")


def test_export_refuses_a_table_without_a_rule_and_counts_the_shown_ones_would_give_back(tmp_path: Path) -> None:
    unknown = tmp_path / "per_person.tsv"
    unknown.write_text("trait\tvalue\nldl\t0.1\n")
    with pytest.raises(ValueError, match="no export rule"):
        check_exportable(unknown)
    table = tmp_path / "accuracy.tsv"
    header = "trait\tarm\tcell\tlevel\tn\tcases\tmetric\tvalue\n"
    rows = ["ldl\twith_sv\tall\tall\t1000\t\tr2\t0.1", "ldl\twith_sv\tancestry\teur\t600\t\tr2\t0.1", "ldl\twith_sv\tancestry\tafr\t385\t\tr2\t0.1"]
    # The all cell less the shown levels is the hidden level's 15 people.
    table.write_text(header + "\n".join([*rows, "ldl\twith_sv\tancestry\tamr\t1-20 (suppressed)\t\tr2\t"]) + "\n")
    with pytest.raises(ValueError, match="all cell less the ancestry levels"):
        check_exportable(table)
    hidden = ["ldl\twith_sv\tancestry\tafr\tsuppressed\t\tr2\t", "ldl\twith_sv\tancestry\tamr\t1-20 (suppressed)\t\tr2\t"]
    table.write_text(header + "\n".join([*rows[:2], *hidden]) + "\n")
    check_exportable(table)
    # The arms are read apart: the snv_indel rows do not count against with_sv's.
    table.write_text(header + "\n".join([*rows[:2], *hidden, *(row.replace("with_sv", "snv_indel") for row in (rows[0], rows[1], *hidden))]) + "\n")
    check_exportable(table)
    # A disease's cases: 300 in all, 290 shown in the levels, leave 10.
    cases = [
        "af\twith_sv\tall\tall\t1000\t300\tauc\t0.7", "af\twith_sv\tancestry\teur\t600\t200\tauc\t0.7",
        "af\twith_sv\tancestry\tafr\t400\t90\tauc\t0.7",
    ]
    table.write_text(header + "\n".join(cases) + "\n")
    with pytest.raises(ValueError, match="all cell less"):
        check_exportable(table)
    # A row's cases leave 1 to 20 controls, or exceed its rows.
    for count, cases_shown in ((100, 81), (100, 99), (100, 101)):
        table.write_text(header + f"af\twith_sv\tall\tall\t{count}\t{cases_shown}\tauc\t0.7\n")
        with pytest.raises(ValueError, match="control count"):
            check_exportable(table)
    table.write_text(header + "af\twith_sv\tall\tall\t100\t100\tauc\t\n")
    check_exportable(table)
    # A value beside a suppressed count, or beside a count of 0.
    for count in ("suppressed", "0"):
        table.write_text(header + f"ldl\twith_sv\tancestry\tafr\t{count}\t\tr2\t0.1\n")
        with pytest.raises(ValueError, match="suppressed cell shows a value"):
            check_exportable(table)
    # A record count's shown parts leave a rest of 1 to 20 (the bin's records with a mean of exactly 0).
    effects = tmp_path / "effects_by_class.tsv"
    columns = "\t".join(output_tables.EFFECTS_BY_CLASS.columns)
    effects.write_text(f"{columns}\nldl\twith_sv\tdeletion\t50-499\t100\t50\t35\t50\t35\t0.1\t0.1\t0.1\n")
    with pytest.raises(ValueError, match="parts of variants"):
        check_exportable(effects)
    effects.write_text(f"{columns}\nldl\twith_sv\tdeletion\t50-499\t100\tsuppressed\tsuppressed\t50\t35\t0.1\t0.1\t0.1\n")
    check_exportable(effects)


def _counts_table(path: Path, rows: list[tuple[object, ...]]) -> Path:
    """An exported table with the columns the export check reads, from rows of its cell and level (where its rows name
    one), people and cases (where it counts them)."""
    names = [("trait", "cell", "level", "n", "cases"), ("trait", "n", "cases"), ("trait", "n")]
    header = next(columns for columns in names if len(columns) == 1 + len(rows[0]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join("\t".join(map(str, line)) for line in [header, *(("t2d", *row) for row in rows)]) + "\n")
    return path


_CELLS: list[tuple[object, ...]] = [
    ("all", "all", 1368, 400), ("fold", "0", 500, 150), ("fold", "1", 428, 125), ("fold", "2", 440, 125),
    ("ancestry", "eur", 1000, 300), ("ancestry", "mid", 120, 40), ("ancestry", "sas", 200, 60),
]
"""A disease's counts as accuracy.tsv shows them: the mid and sas people of folds without a case of theirs, 8 and 40, are
left out."""


def test_export_refuses_a_table_whose_counts_beside_another_s_give_back_one_to_twenty(tmp_path: Path) -> None:
    accuracy = _counts_table(tmp_path / "accuracy.tsv", _CELLS)
    check_exportable(accuracy)

    def paired(*changed: tuple[object, ...]) -> Path:
        return _counts_table(tmp_path / "partial_r2.tsv", [next((row for row in changed if row[:2] == cell[:2]), cell) for cell in _CELLS if cell[0] != "fold"])

    check_exportable(paired(), [accuracy])
    # All 128 mid people beside the 120 the metric is read on; 5 cases, and 3 controls, more than the other table's.
    for changed in (("ancestry", "mid", 128, 40), ("ancestry", "eur", 1026, 305), ("ancestry", "eur", 1024, 321)):
        table = paired(changed)
        check_exportable(table)
        with pytest.raises(ValueError, match="two counts shown for one cell"):
            check_exportable(table, [accuracy])
    # Tables whose rows name no cell count the all cell's people.
    for name, more in (("genetic_variance.tsv", ()), ("compare.tsv", (400,))):
        check_exportable(_counts_table(tmp_path / name, [(1389, *more)]), [accuracy])
        table = _counts_table(tmp_path / name, [(1388, *more)])
        check_exportable(table)
        with pytest.raises(ValueError, match="two counts shown for one cell"):
            check_exportable(table, [accuracy])
    # Two metrics of one table.
    with pytest.raises(ValueError, match="two counts shown for one cell"):
        check_exportable(_counts_table(tmp_path / "comparison.tsv", [*_CELLS, ("ancestry", "mid", 128, 40)]))


def test_export_refuses_a_table_that_shows_a_level_another_hides_for_a_small_one(tmp_path: Path) -> None:
    hidden = ("suppressed", "suppressed")
    # 15 amr people: each table hides another level with them, and the two tables together leave the 15.
    whole, small, eur = ("all", "all", 1335, 400), ("ancestry", "amr", "1-20 (suppressed)", "suppressed"), ("ancestry", "eur", 1000, 300)
    accuracy = _counts_table(tmp_path / "accuracy.tsv", [whole, small, eur, ("ancestry", "mid", *hidden), ("ancestry", "sas", 200, 60)])
    partial = _counts_table(tmp_path / "partial_r2.tsv", [whole, small, eur, ("ancestry", "mid", 120, 40), ("ancestry", "sas", *hidden)])
    for table in (accuracy, partial):
        check_exportable(table)
    with pytest.raises(ValueError, match="all cell less the ancestry levels"):
        check_exportable(partial, [accuracy])
    # The panel's fold is not named: one of the folds shown, or the one hidden with a fold of 12.
    folds = [("all", "all", 1452, 400), ("fold", "0", 500, 150), ("fold", "1", 500, 150), ("fold", "2", *hidden), ("fold", "3", "1-20 (suppressed)", "suppressed")]
    accuracy = _counts_table(tmp_path / "accuracy.tsv", folds)
    check_exportable(_counts_table(tmp_path / "panel.tsv", [(500, 150)]), [accuracy])
    panel = _counts_table(tmp_path / "panel.tsv", [(440, 100)])
    check_exportable(panel)
    with pytest.raises(ValueError, match="all cell less the fold levels"):
        check_exportable(panel, [accuracy])
    # 5 people fewer than a fold shown: the panel's fold is that one, so the 5 follow.
    with pytest.raises(ValueError, match="two counts shown for one cell"):
        check_exportable(_counts_table(tmp_path / "panel.tsv", [(495, 150)]), [accuracy])


def test_export_refuses_a_level_one_arm_hides_where_that_arm_s_other_levels_give_it_back(tmp_path: Path) -> None:
    """The other arm, read on more people, shows the level, so the largest counts of the two together leave nothing small."""
    arms = {"with_sv": [("all", "all", 1240, 400), ("ancestry", "mid", 40, 0)], "snv_indel": [("all", "all", 1215, 400), ("ancestry", "mid", "1-20 (suppressed)", "suppressed")]}

    def accuracy(*names: str) -> Path:
        rows = [("t2d", arm, *row) for arm in names for row in [*arms[arm], ("ancestry", "eur", 1000, 330), ("ancestry", "sas", 200, 70)]]
        path = tmp_path / "accuracy.tsv"
        path.write_text("\n".join("\t".join(map(str, row)) for row in [("trait", "arm", "cell", "level", "n", "cases"), *rows]) + "\n")
        return path

    check_exportable(accuracy("with_sv"))
    for names in (("snv_indel",), ("with_sv", "snv_indel")):
        with pytest.raises(ValueError, match="all cell less the ancestry levels"):
            check_exportable(accuracy(*names))


def test_the_export_step_checks_a_table_beside_those_it_does_not_stage(tmp_path: Path) -> None:
    listed = {"report": {"accuracy.tsv": _CELLS}, "effects": {"genetic_variance.tsv": [(1388,)]}}
    for step, tables in listed.items():
        for name, rows in tables.items():
            _counts_table(tmp_path / step / name, rows)
        (tmp_path / step / output_tables.EXPORTABLE_FILE).write_text(json.dumps(list(tables)))
    out = tmp_path / "export"
    out.mkdir()

    def export(*names: str) -> dict[str, object]:
        return _export_step(SimpleNamespace(output=lambda step: tmp_path / step, config=SimpleNamespace(export=names)), out)

    assert export("accuracy.tsv")["staged"] == ["accuracy.tsv"]
    with pytest.raises(ValueError, match="genetic_variance.tsv: two counts shown for one cell"):
        export("genetic_variance.tsv")
    assert [path.name for path in out.iterdir()] == ["accuracy.tsv"]
    with pytest.raises(ValueError, match="is not a report output"):
        export("per_person.tsv")
    # Its own step's check sees no table of the report, and so lists it.
    passed, refused = output_tables.exportable_tables([tmp_path / "effects" / "genetic_variance.tsv"])
    assert [path.name for path in passed] == ["genetic_variance.tsv"] and refused == {}
