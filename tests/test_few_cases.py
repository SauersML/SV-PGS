"""The table for diseases with few cases (``benchmarks/few_cases.py``), on rows whose means are known."""
from __future__ import annotations

import csv
import io

from benchmarks import few_cases
from benchmarks.drivers_map import FITS
from benchmarks.summarize import table_text


def study(cases: float, best: float, package: float | None, saved: float, **others: object) -> dict[str, object]:
    return {
        "cases": cases, "best_expected": best, "best_apart": 0.001, "expected": package, "ridge_expected": 0.1, "expected_without_svs": 0.2, "log_loss_saved": saved,
        "found_nothing": "no", "converged": "yes", "seconds": 10.0,
    } | others


def test_each_share_of_cases_is_summed_up_by_itself_and_a_fit_without_a_score_is_counted(tmp_path):
    rows = [
        study(0.01, 0.4, 0.3, 0.001), study(0.01, 0.6, 0.4, -0.001, converged="no"), study(0.01, 0.01, 0.0, 0.0, found_nothing="yes"),
        study(0.01, 0.5, None, 0.0), study(0.001, 0.3, 0.2, 0.0, best_apart=0.2),
    ]
    (tmp_path / "moved.tsv").write_text(table_text(FITS, rows))
    made = list(csv.DictReader(io.StringIO(few_cases.tables(tmp_path)["summary.tsv"]), delimiter="\t"))
    found = {(row["cases"], row["studies_with"]): row for row in made}
    assert set(found) == {("0.01", "all with a sure best score"), ("0.01", "a best r2 of 0.02 or more"), ("0.01", "less to find"), ("0.001", "no sure best score")}
    strong, everything = found["0.01", "a best r2 of 0.02 or more"], found["0.01", "all with a sure best score"]
    assert (strong["studies"], strong["no_score"], strong["compared"], strong["settled"], strong["worse_than_covariates"]) == ("3", "1", "2", "1", "1")
    assert (float(strong["best"]), float(strong["package"]), float(strong["less_than_best"]), float(strong["ahead_of_ridge"])) == (0.5, 0.35, 0.15, 0.25)
    assert (everything["studies"], everything["no_score"], everything["found_nothing"]) == ("4", "1", "1")


def test_a_plan_without_studies_has_no_table(tmp_path):
    assert few_cases.tables(tmp_path) == {}
