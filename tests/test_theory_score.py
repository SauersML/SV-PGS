"""benchmarks/theory_score.py: the rule on made-up numbers."""
import pytest

from benchmarks.theory_score import BACKGROUND, HAND, LESS, NO_FIT, PER_SHARE, RATIO, THESE, TREES, WITH, WITHOUT, gain_of, judge_gain, judge_range, summarized, trait_rows, written_down

CELL = {"scenario": "sv_10_often", "heritability": "0.05", "trained": "EUR", "people": "10000"}


def test_one_gain_is_right_within_two_errors_and_not_decided_if_they_are_wide():
    assert judge_gain(-0.04, 0.01) == "right"
    assert judge_gain(-0.06, 0.01) == "wrong"
    assert judge_gain(0.13, 0.07) == "right"
    assert judge_gain(0.0, 0.08) == "not decided"
    assert judge_gain(0.0, float("nan")) == "not decided"


@pytest.mark.parametrize("measured, verdicts", [
    ((1.0, 1.5), ("right", "wrong")), ((1.7, 2.2), ("wrong", "right")), ((1.2, 2.0), ("not decided", "not decided")),
    ((0.2, 1.1), ("not decided", "wrong")), ((0.2, 0.8), ("wrong", "wrong")), ((2.0, 3.0), ("wrong", "not decided")),
])
def test_a_ratio_is_judged_by_its_whole_range(measured, verdicts):
    assert tuple(judge_range(*measured, {"hand": (0.9, 1.6), "trees": (1.6, 2.4)}).values()) == verdicts


def made_up(converged: str, seeds: range) -> list[dict[str, str]]:
    return [{**CELL, "seed": str(seed), "scored": scored, "method": method, "variants": variants, "r2": str(0.4 + gain * (variants == WITH)), "sv_share": "0.5",
             "converged": "yes" if method == "one_density" or seed < 2 else converged}
            for seed in seeds for scored, gain in (("EUR", 0.1), ("AFR_admixed", 0.2 + 0.001 * seed)) for method in ("full", "one_density") for variants in (WITHOUT, WITH)]


def prediction(**others: str) -> dict[str, str]:
    return {**CELL, "records": "10000", "what": gain_of("full"), "seen": NO_FIT, "seed": "", "low": "", "high": "", **others}


@pytest.mark.parametrize("converged, verdict", [("yes", "right"), ("no", "not decided")])
def test_the_default_prior_needs_half_of_the_traits_converged(converged, verdict):
    predicted = [prediction(prediction=TREES, scored="EUR", measure=PER_SHARE, predicted="0.22"),
                 prediction(prediction=TREES, scored="AFR_admixed", measure=RATIO, predicted="1.9", low="1.6", high="2.4"),
                 prediction(prediction=HAND, scored="AFR_admixed", measure=RATIO, predicted="1.2", low="0.9", high="1.6"),
                 prediction(prediction=TREES, scored="EUR", measure=PER_SHARE, predicted="0.9", records="72508")]
    rows = list(summarized(made_up(converged, range(6)), predicted))
    final = {(row["scored"], row["prediction"]): row["verdict"] for row in rows if row["method"] == "full" and row["traits"] == ("all" if converged == "yes" else "both") and row.get("verdict")}
    assert final == {("EUR", TREES): verdict, ("AFR_admixed", TREES): verdict, ("AFR_admixed", HAND): "wrong" if converged == "yes" else "not decided"}
    assert all(row["verdict"] == "right" for row in rows if row["method"] == "one_density" and row.get("prediction") == TREES)
    ratio, less = (next(row for row in rows if row["measure"] == measure) for measure in (RATIO, LESS))
    assert ratio["mean"] == pytest.approx(2.025) and less["mean"] == pytest.approx(0.205)


def test_a_prediction_by_trait_is_compared_in_pairs_and_judged_only_if_it_was_blind(tmp_path):
    columns = ("trained", "people", "records", "heritability", "svs_causal", "times", "prediction", "seed", "scored", "method", "quantity", "value")
    lines = []
    for seed in (*range(14), *range(1000, 1004)):
        for scored, gain in (("EUR", 0.1), ("AFR_admixed", 0.2 + 0.001 * seed)):
            for method, quantity, value in (("", "sv_share", 0.5), ("", "r2_without_svs", 0.4), ("full", "gain", gain + 0.01), ("one_density", "gain", gain)):
                lines.append(("EUR", 10000, 72508 if seed >= 1000 else 10000, 0.05, 0.1, 10.0, "all neighbours, other weights counted", seed, scored, method, quantity, value))
    (tmp_path / "predicted.tsv").write_text("".join("\t".join(map(str, line)) + "\n" for line in (columns, *lines)))
    made = [{name: str(value) for name, value in row.items()} for row in trait_rows(tmp_path)]
    assert {row["seen"] for row in made if row.get("seed") and int(row["seed"]) < 9} == {THESE}
    own = [row for row in made if "seed" not in row]
    assert {row["records"] for row in own} == {"72508"} and len(own) == 8
    rows = list(summarized(made_up("yes", range(14)), [{"seed": "", **row} for row in made]))
    paired = [row for row in rows if row["measure"] == PER_SHARE and row["method"] == "full" and row["scored"] == "EUR"]
    assert [row["seeds"] for row in paired] == ["0 to 8", "9 to 13"] and [row["verdict"] for row in paired] == ["", "right"]
    assert all(row["difference"] == pytest.approx(-0.02) and row["difference_se"] == pytest.approx(0.0, abs=1e-9) for row in paired)


def test_a_version_made_after_the_second_set_was_seen_is_blind_only_for_the_realistic_traits():
    other = "all neighbours, other weights counted"
    assert [written_down(seed, other)["seen"] for seed in (8, 9, 200)] == [THESE, NO_FIT, NO_FIT]
    assert [written_down(seed, BACKGROUND)["seen"] for seed in (8, 13, 200, 1000)] == [THESE, THESE, NO_FIT, NO_FIT]
