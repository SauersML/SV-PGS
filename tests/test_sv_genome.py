"""benchmarks/sv_genome.py against its limits."""
import pytest

from benchmarks.sv_genome import Group, genome, limit, own_part

PERFECT = (Group("well", 0.5, 0.9, 1.0), Group("badly", 0.5, 0.2, 1.0))


def test_with_ever_more_people_svs_add_the_part_that_snps_do_not_predict():
    assert limit(0.1, PERFECT) == pytest.approx(0.1 * (0.5 * 0.1 + 0.5 * 0.8))
    known, added = genome(0.1, PERFECT, 1e10, 10_000, 1.0)
    assert added == pytest.approx(limit(0.1, PERFECT), rel=0.03)
    assert known + added == pytest.approx(1.0, abs=0.01)


def test_errors_in_the_genotype_cost_most_where_snps_already_predict_the_sv():
    assert own_part(0.5, 1.0) == 1.0
    assert own_part(0.0, 0.8) == pytest.approx(0.8)
    assert own_part(0.9, 0.8) == pytest.approx(0.1 * 0.8 / 0.28)


def test_parts_that_do_not_add_up_are_refused():
    with pytest.raises(ValueError):
        genome(0.1, PERFECT[:1], 1e5, 10_000, 1.0)
