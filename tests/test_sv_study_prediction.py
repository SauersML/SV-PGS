"""benchmarks/sv_study_prediction.py on stand-ins for which the answer is known, and the posterior mean it adds."""
import numpy as np
import pytest

from benchmarks.sv_abroad import explained, mixture_mean, posterior
from benchmarks.sv_study_prediction import CAUSAL, SCORED, SMALL, SVS, arms, beside


def test_one_normal_part_is_the_posterior_of_one_record_and_two_equal_parts_are_one():
    estimate = np.array([-6.0, -1.0, 0.0, 2.0, 9.0])
    single = posterior(estimate[:, None], np.array([[8.0]]), np.array([0.05]), np.array([0.3]))[:, 0]
    np.testing.assert_allclose(mixture_mean(estimate, 8.0, (0.05,), (0.3,)), single, rtol=1e-12)
    np.testing.assert_allclose(mixture_mean(estimate, 8.0, (0.02, 0.03), (0.3, 0.3)), single, rtol=1e-12)


def test_two_different_parts_equal_a_sum_over_a_grid():
    grid = np.linspace(-9.0, 9.0, 18_001)
    chances, scales, precision, estimate = (0.1, 0.2), (0.25, 2.0), 4.0, 5.0
    density = sum(chance * np.exp(-0.5 * grid**2 / scale) / np.sqrt(2.0 * np.pi * scale) for chance, scale in zip(chances, scales)) * (grid[1] - grid[0])
    density[grid.size // 2] += 1.0 - sum(chances)
    weight = density * np.exp(estimate * grid - 0.5 * precision * grid**2)
    assert mixture_mean(np.array([estimate]), precision, chances, scales)[0] == pytest.approx((weight * grid).sum() / weight.sum(), rel=1e-4)


def stand_ins(slope_abroad: float) -> list[dict]:
    row: dict[str, float] = {"recombination": 1e-8, "frequency_taught": 0.3}
    for group in SCORED:
        slope = 0.5 if group == "EUR" else slope_abroad
        row |= {f"frequency_{group}": 0.3, f"slope_{group}": slope, f"r2_{group}": 2.0 * slope - 0.5}
    return [row | {"seed": seed} for seed in (0, 0, 1, 1)]


@pytest.mark.parametrize("slope", [0.5, 0.4])
def test_with_ever_more_people_the_gain_is_the_part_of_the_svs_that_the_tags_miss(slope):
    _parts, found = arms(stand_ins(slope), 10**9, 0.05, 0.1, 10.0)
    small, svs = SMALL * CAUSAL, SVS * 0.1 * 10.0
    for group in SCORED:
        held = 0.5 if group == "EUR" else slope
        without = (small + held * svs) ** 2 / ((small + 0.5 * svs) * (small + svs))
        assert found[group]["share"] == pytest.approx(svs / (small + svs))
        assert found[group]["without"] == pytest.approx(without, abs=0.01)
        assert found[group]["gain"] == pytest.approx(1.0 - without, abs=0.01)
        assert found[group]["absent"] == 0.0


def test_no_people_teach_nothing_and_a_tag_known_to_stand_for_an_sv_teaches_most():
    assert abs(explained(0.01, 0.5, 1.0, 0.1, True)) < 0.01
    _parts, found = arms(stand_ins(0.5), 10_000, 0.05, 0.1, 10.0)
    assert 0.0 < found["EUR"]["over_guess"] < found["EUR"]["per_share"]


def test_the_comparison_reads_the_studys_table(tmp_path):
    groups = (*SCORED, "SAS", "AMR_admixed")
    names = ["frequency", *(f"frequency_{group}" for group in groups), *(f"cohort_european_{group}" for group in groups), "svtype"]
    lines = [["0.3", *["0.3"] * 5, "0.9", *["0.4"] * 4, "DEL"]] * 3 + [["0.1", "0.0", *["0.3"] * 4, *["nan"] * 5, ""]]
    table = tmp_path / "tagging.tsv"
    table.write_text("\n".join("\t".join(line) for line in [names, *lines]) + "\n")
    text = beside(stand_ins(0.4), table)
    assert "| 5 to 50% | 0.50 (0.00), 4; 0.00; 0.00 | 0.90 (0.00), 3; 1.00; 0.00 |" in text
    assert "| 0.8 to 1 | AFR_admixed | none | 0.60 (0.00), 3; 0.60 |" in text
    assert "EUR: calculated 0.00, measured 0.00" in text
