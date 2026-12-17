"""The bar of ``results/contest_sizes`` on made-up fits whose answer is known."""
import csv
import io

import pytest

from benchmarks import sizes

COLUMNS = ["people", "heritability", "scenario", "seed", "method", "r2", "slope", "expected_slope", "log_loss_saved", "score_size", "true_slope", "in_interval", "converged", "seconds", "peak_gb", "commit"]
KINDS = "sparse", "sparse_binary_5"


def fits(tmp_path, change=lambda row: row):
    rows = []
    for kind in KINDS:
        for seed in range(330, 336):
            for method, r2, seconds in (("svpgs", 0.30, 50), ("bayesr", 0.28, 60), ("ridge", 0.10, 5), ("logistic_ridge", 0.12, 5)):
                if method == "logistic_ridge" and kind == "sparse":
                    continue
                noise = 0.001 * (seed % 3) * (method == "svpgs")
                rows.append(change({"people": 10000, "heritability": "0.05", "scenario": kind, "seed": seed, "method": method, "r2": r2 + noise, "slope": 1.02, "expected_slope": 0.98,
                                    "log_loss_saved": 0.01 if "binary" in kind else "", "score_size": 0.5, "true_slope": 1.3 if kind == "sparse" else "", "in_interval": 0.8 + 0.02 * (seed % 3) if method == "svpgs" and seed != 330 else "", "converged": "yes", "seconds": seconds, "peak_gb": 1.0, "commit": "a" * 40}))
    (tmp_path / "named.tsv").write_text("scenario\theritability\tmethod\nsparse\t0.05\tridge\nsparse_binary_5\t0.05\tlogistic_ridge\n")
    with (tmp_path / "fits.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(row for row in rows if row)
    return {name: list(csv.DictReader(io.StringIO(text), delimiter="\t")) for name, text in sizes.tables(tmp_path).items()}


def verdicts(made):
    return {row["condition"][0]: row["verdict"] for row in made["bar.tsv"]}


def test_the_share_inside_the_interval_is_the_mean_of_the_fits_that_have_one(tmp_path):
    found = {row["method"].split()[0]: (row["in_interval"], row["intervals"]) for row in fits(tmp_path)["summary.tsv"] if row["scenario"] == "sparse"}
    assert found == {"svpgs": ("0.824", "5"), "bayesr": ("", "0"), "ridge": ("", "0")}  # 331 to 335: .82, .84, .80, .82, .84


def test_the_true_slope_stands_beside_the_one_of_the_bar(tmp_path):
    found = {(row["scenario"], row["slope"], row["true_slope"]) for row in fits(tmp_path)["summary.tsv"]}
    assert found == {("sparse", "1.020", "1.300"), ("sparse_binary_5", "0.980", "0.980")}


def test_a_version_that_is_better_everywhere_meets_the_bar(tmp_path):
    made = fits(tmp_path)
    assert verdicts(made) == dict.fromkeys("12345", "met")
    over_all = {row["other"]: row for row in made["gaps.tsv"] if row["scenario"].startswith("all")}
    assert over_all["bayesr"]["svpgs_less_other"] == "+0.0210" and over_all["bayesr"]["pairs"] == "6" and over_all["logistic_ridge"]["scenario"] == "all 1"


@pytest.mark.parametrize("method, missed", [("svpgs", "14"), ("bayesr", "1")])  # one lost fit widens the interval, also where the other tool lost it
def test_a_fit_without_a_result_counts_as_nothing_for_everybody(tmp_path, method, missed):
    made = fits(tmp_path, lambda row: row | {"r2": "", "seconds": ""} if (row["method"], row["scenario"], row["seed"]) == (method, "sparse", 331) else row)
    assert {number for number, verdict in verdicts(made).items() if verdict == "missed"} == set(missed)
    line, = (row for row in made["summary.tsv"] if (row["method"].split()[0], row["scenario"]) == (method, "sparse"))
    assert line["lost"] == "1" and float(line["r2"]) == pytest.approx(5 / 6 * (0.301 if method == "svpgs" else 0.28), abs=1e-3)


@pytest.mark.parametrize("column, value, condition", [("expected_slope", 1.2, "3"), ("r2", 0.0, "4"), ("score_size", 1e-6, "4"), ("seconds", 80, "5"), ("peak_gb", 1.5, "5"), ("r2", 0.27, "2")])
def test_each_condition_is_missed_by_itself(tmp_path, column, value, condition):
    made = fits(tmp_path, lambda row: row | {column: value + 1e-4 * (row["seed"] % 3) * (value == 0.27)} if row["method"] == "svpgs" and row["scenario"] == "sparse_binary_5" else row)
    assert verdicts(made)[condition] == "missed"


def test_the_tool_named_beforehand_and_the_best_picked_afterwards_have_rows_of_their_own(tmp_path):
    made = fits(tmp_path, lambda row: row | {"r2": 0.4} if (row["method"], row["scenario"], row["seed"]) == ("ridge", "sparse", 330) else row)
    gaps = {(row["scenario"], row["other"]): float(row["svpgs_less_other"]) for row in made["gaps.tsv"]}
    assert gaps["sparse", sizes.NAMED] == gaps["sparse", "ridge"] and gaps["sparse_binary_5", sizes.NAMED] == gaps["sparse_binary_5", "logistic_ridge"]
    assert gaps["sparse", sizes.AFTERWARDS] == pytest.approx(0.301 - (0.4 + 5 * 0.28) / 6, abs=1e-3) and gaps["sparse", sizes.AFTERWARDS] < gaps["sparse", "bayesr"]


def test_a_size_whose_fits_are_not_all_there_has_no_verdict(tmp_path):
    made = fits(tmp_path, lambda row: None if (row["method"], row["seed"]) == ("ridge", 333) else row)
    assert set(verdicts(made).values()) == {"not all fits are there"}


def test_several_runs_of_one_fit_count_as_their_mean():
    row = dict.fromkeys(COLUMNS, "") | {"people": "10000", "heritability": "0.05", "scenario": "sparse", "seed": "330", "method": "megaprs", "peak_gb": "1", "slope": "1"}
    once = row | {"seed": "331", "r2": "0.7", "seconds": "9"}
    runs = [row | {"r2": "0.6", "seconds": "10"}, row | {"r2": "0.3", "seconds": "20"}, row | {"r2": "", "seconds": ""}]
    together, alone, failed = sizes.one_of_several([*runs, once, row | {"seed": "332", "r2": ""}, row | {"seed": "332", "r2": ""}])
    assert float(together["r2"]) == pytest.approx(0.3) and float(together["seconds"]) == 15 and together["seed"] == "330"
    assert alone == once and failed["r2"] == ""
