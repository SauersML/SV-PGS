"""benchmarks/sv_pays.py: what misread SVs should leave of the gain, and the tables of predictions."""
import numpy as np
import pytest

from benchmarks.summarize import table_text
from benchmarks.sv_pays import PER_SHARE, case_predictions, gain_kept, learned, left, mix_predictions, named, pooled, tag_predictions, variants_of, verdicts


@pytest.mark.parametrize("calls, neighbours", [(0.8, 0.0), (0.8, 0.5), (0.5, 0.9)])
def test_what_errors_leave_is_the_regression_on_calls_and_neighbours(calls, neighbours):
    # The true genotype, its calls and its neighbours' prediction, whose errors have nothing to do with each other.
    covariance = np.array([[1.0, np.sqrt(calls), np.sqrt(neighbours)], [0.0, 1.0, np.sqrt(calls * neighbours)], [0.0, 0.0, 1.0]])
    covariance = np.triu(covariance, 1) + np.triu(covariance, 1).T + np.eye(3)
    both = covariance[0, 1:] @ np.linalg.solve(covariance[1:, 1:], covariance[0, 1:])
    assert left(calls, np.array([neighbours]))[0] == pytest.approx((both - neighbours) / (1.0 - neighbours))


def test_errors_cost_more_where_neighbours_are_good_and_where_the_signal_is_weak():
    def one(strength: float, neighbours: float) -> list[dict[str, str]]:
        return [{"strength": str(strength), "share": "0.1", "r2_trained": str(neighbours)}]

    assert gain_kept(one(1e6, 0.0), 0.8) == pytest.approx(0.8, abs=1e-3)
    assert gain_kept(one(1e6, 0.9), 0.8) < gain_kept(one(1e6, 0.5), 0.8) < 0.8
    assert gain_kept(one(5.0, 0.0), 0.8) < gain_kept(one(50.0, 0.0), 0.8)
    assert gain_kept(one(5.0, -0.3), 1.0) == 1.0 and learned(np.array([15.0]))[0] == 0.5


def test_tags_and_mixes_are_read_from_the_calculation(tmp_path):
    columns = ("trained", "people", "records", "heritability", "svs_causal", "times", "cases", "prediction", "seed", "scored", "method", "quantity", "value")
    names = [f"tagged_{number}" for number in ("0", "0.5", "0.8", "0.9", "0.95", "0.99", "1")]
    for step, name in enumerate(names):
        lines = [dict(zip(columns, ("EUR+AFR_admixed:300", 10000, 10000, 0.05, 0.1, 10.0, None, "all neighbours, other weights counted", seed, scored, method, quantity, value)))
                 for seed in (0, 1) for scored in ("EUR", "AFR_admixed")
                 for method, quantity, value in (("", "sv_share", 0.5), ("", "r2_without_svs", 0.3), ("full", "gain", 0.9), ("one_density", "gain", 0.2 - 0.01 * step * (scored != "EUR")))]
        (tmp_path / name).mkdir()
        (tmp_path / name / "predicted.tsv").write_text(table_text(columns, lines))
    found = {(row["scored"], row["what"]): row["predicted"] for row in tag_predictions([tmp_path / name for name in names])}
    assert len(found) == 12 and found["AFR_admixed", f"{named('tagged_1')} - {named('tagged_0')}"] == pytest.approx(-0.06)
    assert found["EUR", "one_density, each SV with a tag of r2 0.9 - one_density, each SV with a tag of r2 0"] == pytest.approx(0.0)
    home, abroad = mix_predictions([tmp_path / "tagged_1"])
    assert home["measure"] == PER_SHARE and home["trained"] == "EUR+AFR_admixed:300" and home["predicted"] == pytest.approx(0.4) and abroad["predicted"] == pytest.approx(0.28)


def test_a_yes_no_traits_numbers_go_to_its_own_scenario(tmp_path):
    columns = ("trained", "people", "heritability", "cases", "prediction", "seed", "scored", "method", "quantity", "value")
    lines = [dict(zip(columns, ("all", 10000, 0.2, 0.02, "all neighbours, other weights counted", seed, "all", method, quantity, value)))
             for seed in (0, 1) for method, quantity, value in (("", "sv_share", 0.5), ("", "r2_without_svs", 0.1 + 0.1 * seed), ("full", "gain", 0.2), ("one_density", "gain", 0.1))]
    (tmp_path / "predicted.tsv").write_text(table_text(columns, lines))
    found = {(row["scenario"], row["measure"], row["what"]): row["predicted"] for row in case_predictions([tmp_path])}
    assert found == pytest.approx({
        ("sv_10_often_binary_2", PER_SHARE, "one_density - one_density, without SVs"): 0.2, ("sv_10_often_binary_2", "r2", "one_density, without SVs"): 0.15,
        ("sv_10_often_binary_2", PER_SHARE, "oracle - oracle, without SVs"): 0.4, ("sv_10_often_binary_2", "r2", "oracle, without SVs"): 0.15,
    })


def test_each_expectation_gets_the_verdict_of_the_rule_on_the_page():
    seeds, wobble = range(8), (0.01, -0.01, 0.0, 0.02, -0.02, 0.01, -0.01, 0.0)

    def fits(scenario: str, heritability: str, trained: str, scored: str, method: str, change: str, r2: float) -> list[dict[str, str]]:
        return [{"scenario": scenario, "heritability": heritability, "trained": trained, "scored": scored, "method": method, "variants": variants_of(change), "seed": str(seed), "converged": "no" if seed == 0 else "yes",
                 "r2": str(r2 + wobble[seed]), "sv_share": "0.5"} for seed in seeds]

    study, few, abroad, plain = "sv_10_often", "sv_10_often_binary_2", "AFR_admixed", "one_density"
    rows = [row for values in (
        (study, "0.05", "all", "all", plain, "truth", 0.5), (study, "0.05", "all", "all", plain, "without_svs", 0.4), (study, "0.05", "all", "all", plain, "misread_0.8", 0.45),
        (study, "0.05", "all", "all", plain, "missed_0.8", 0.41), (study, "0.2", "all", "all", plain, "truth", 0.7), (study, "0.2", "all", "all", plain, "without_svs", 0.6),
        (study, "0.05", "EUR", abroad, plain, "tagged_0", 0.3), (study, "0.05", "EUR", abroad, plain, "tagged_1", 0.2), (study, "0.05", "EUR", abroad, plain, "tagged_0.9", 0.3),
        (study, "0.05", "EUR", abroad, plain, "truth", 0.25), (study, "0.05", "EUR", abroad, plain, "without_svs", 0.2),
        (study, "0.05", "EUR+AFR_admixed:300", abroad, plain, "truth", 0.3), (study, "0.05", "EUR+AFR_admixed:300", abroad, plain, "without_svs", 0.2),
        (study, "0.2", "all", "all", "oracle", "truth", 0.5), (study, "0.2", "all", "all", "oracle", "without_svs", 0.4),
        (few, "0.2", "all", "all", "oracle", "truth", 0.3), (few, "0.2", "all", "all", "oracle", "without_svs", 0.2), (few, "0.2", "all", "all", plain, "truth", 0.15), (few, "0.2", "all", "all", plain, "without_svs", 0.14),
    ) for row in fits(*values)]

    def awaited(scenario: str, heritability: str, trained: str, scored: str, measure: str, first: str, second: str, value: float) -> dict[str, str]:
        return {"scenario": scenario, "heritability": heritability, "trained": trained, "scored": scored, "measure": measure, "what": f"{first} - {second}", "predicted": str(value)}

    bare = named("without_svs")
    predicted = [
        awaited(study, "0.05", "all", "all", PER_SHARE, plain, bare, 0.3), *(awaited(study, "0.05", "all", "all", PER_SHARE, named(change), bare, 0.15) for change in ("misread_0.8", "missed_0.8")),
        awaited(study, "0.05", "EUR", abroad, "r2", named("tagged_1"), named("tagged_0"), -0.1), awaited(study, "0.05", "EUR", abroad, "r2", named("tagged_0.9"), named("tagged_0"), -0.03),
        awaited(study, "0.05", "EUR+AFR_admixed:300", abroad, PER_SHARE, plain, bare, 0.18), awaited(study, "0.05", "EUR", abroad, PER_SHARE, plain, bare, 0.11),
        *(awaited(scenario, "0.2", "all", "all", PER_SHARE, "oracle", named("without_svs", "oracle"), 0.3) for scenario in (study, few)),
        awaited(study, "0.2", "all", "all", PER_SHARE, plain, bare, 0.25), awaited(few, "0.2", "all", "all", PER_SHARE, plain, bare, 0.1),
    ]
    made = {(row["question"], row["scenario"], row["what"]): row for row in verdicts(rows, predicted)}
    assert {key: row.get("verdict", "") for key, row in made.items()} == {
        (1, study, "part of the gain left, " + variants_of("misread_0.8")): "right", (1, study, "part of the gain left, " + variants_of("missed_0.8")): "wrong",
        (1, study, "gain per share, misread less missed to r2 0.8"): "wrong",
        (2, study, "change in r2, " + variants_of("tagged_1")): "right", (2, study, "change in r2, " + variants_of("tagged_0.9")): "wrong",
        (3, study, "gain per share"): "right", (3, study, "gain per share, less that without others in training"): "",
        (4, study, "gain per share, oracle"): "wrong", (4, study, "gain per share, one_density"): "", (4, study, "gain per share, learned less true prior"): "",
        (4, few, "gain per share, oracle"): "wrong", (4, few, "gain per share, one_density"): "", (4, few, "gain per share, learned less true prior"): "shown",
    }
    assert made[4, study, "gain per share, one_density"]["expected"] == 0.25 and made[4, study, "gain per share, one_density"]["measured"] == pytest.approx(0.2)
    joined = made[3, study, "gain per share, less that without others in training"]
    assert joined["measured"] == pytest.approx(0.1) and joined["expected"] == pytest.approx(0.07) and joined["trained"] == "EUR+AFR_admixed:300"
    left_over = made[1, study, "part of the gain left, " + variants_of("misread_0.8")]
    assert left_over["measured"] == pytest.approx(0.5) and left_over["se"] == pytest.approx(0.0, abs=1e-9) and left_over["traits"] == 8 and left_over["converged"] == "21 of 24"


def test_an_sv_weighs_as_much_as_its_part_of_the_trait():
    cell = {"scenario": "sv_10_often", "heritability": "0.05", "trained": "EUR", "people": 10000, "variants": "all", "method": "one_density", "scored": "EUR"}
    svs = [{**cell, "seed": seed, "strength": strength, "share": share, "recovered": held / 2, "held": held} for seed, strength, share, held in ((0, 40.0, 0.3, 1.0), (1, 90.0, 0.1, 0.2), (1, 30.0, 0.1, 0.2), (1, 2.0, 0.5, 0.0))]
    weak, strong, other = pooled([*svs, {**svs[0], "scenario": "sv_10_often_binary_2"}])
    assert other["scenario"] == "sv_10_often_binary_2" and other["svs"] == 1
    assert (weak["strength"], weak["svs"], weak["held"]) == ("0 to 5", 1, 0.0)
    assert (strong["strength"], strong["traits"], strong["svs"]) == ("above 30", 2, 3) and strong["held"] == pytest.approx(0.68) and strong["recovered"] == pytest.approx(0.34)
