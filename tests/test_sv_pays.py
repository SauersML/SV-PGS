"""benchmarks/sv_pays.py: what misread SVs should leave of the gain, and the tables of predictions."""
import numpy as np
import pytest

from benchmarks.summarize import table_text
from benchmarks.sv_pays import PER_SHARE, case_predictions, gain_kept, learned, left, mix_predictions, named, tag_predictions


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
