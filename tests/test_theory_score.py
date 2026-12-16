"""benchmarks/theory_score.py: the rule on made-up numbers, and the summary in the repository from its own two inputs."""
import pytest

from benchmarks.theory_score import FOLDER, WITH, WITHOUT, judge_gain, judge_range, summarize, tables


def test_one_gain_is_right_within_two_errors_and_not_decided_if_they_are_wide():
    assert judge_gain(0.30, 0.01, 0.34) == "right"
    assert judge_gain(0.30, 0.01, 0.36) == "wrong"
    assert judge_gain(0.33, 0.07, 0.20) == "right"
    assert judge_gain(0.33, 0.08, 0.33) == "not decided"
    assert judge_gain(0.33, float("nan"), 0.33) == "not decided"


@pytest.mark.parametrize("measured, verdicts", [
    ((1.0, 1.5), ("right", "wrong")), ((1.7, 2.2), ("wrong", "right")), ((1.2, 2.0), ("not decided", "not decided")),
    ((0.2, 1.1), ("not decided", "wrong")), ((0.2, 0.8), ("wrong", "wrong")), ((2.0, 3.0), ("wrong", "not decided")),
])
def test_a_ratio_is_judged_by_its_whole_range(measured, verdicts):
    assert tuple(judge_range(*measured, {"hand": (0.9, 1.6), "trees": (1.6, 2.4)}).values()) == verdicts


def made_up(converged: str) -> list[dict]:
    rows = []
    for seed in range(6):
        for scored, gain in (("all", 0.1), ("EUR", 0.1), ("AFR_admixed", 0.2 + 0.001 * seed)):
            for method in ("full", "one_density"):
                for variants in (WITHOUT, WITH):
                    settled = "yes" if method == "one_density" or seed < 2 else converged
                    rows.append({"scenario": "sv_10_often", "heritability": "0.05", "people": "10000", "seed": str(seed), "scored": scored, "method": method, "variants": variants,
                                 "r2": str(0.4 + gain * (variants == WITH)), "sv_share": "0.5", "converged": settled})
    return rows


@pytest.mark.parametrize("converged, verdict", [("yes", "right"), ("no", "not decided")])
def test_the_default_prior_needs_half_of_the_traits_converged(converged, verdict):
    setting = {"people": "10000", "heritability": "0.05", "svs_causal": "0.1", "times": "10", "seen": "no fit", "seed": "", "method": ""}
    predicted = [{**setting, "prediction": "trees", "scored": "EUR", "quantity": "gain_per_share", "value": "0.22"},
                 {**setting, "prediction": "trees", "scored": "AFR_admixed", "quantity": "gain_over_europeans", "value": "1.9", "low": "1.6", "high": "2.4"}]
    rows = summarize(made_up(converged), predicted)
    final = [row for row in rows if row["traits"] == "verdict" and row["method"] == "full"]
    assert [row["verdict"] for row in final] == [verdict] * 2
    first = next(row for row in rows if row["quantity"] == "gain_over_europeans")
    assert first["measured"] == pytest.approx(2.025) and first["verdict"] == "right"


def test_the_summary_in_the_repository_comes_from_its_inputs():
    for name, contents in tables(FOLDER).items():
        assert (FOLDER / name).read_text() == contents
