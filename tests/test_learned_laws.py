"""Learned laws beside the true ones (``benchmarks/learned_laws.py``): the law that is given, and the table."""
import csv
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import drivers, hunt, learned_laws
from sv_pgs.effect_law import second_moment
from tests.test_drivers import haplotypes  # noqa: F401  a fixture

SMALL = hunt.MIDDLE | {"people": 1_000, "records": 200, "causal": 0.05, "sv_variance": 0.4, "traits": 1, "heritability": 0.5}


def test_the_law_that_is_given_drew_the_effects(haplotypes):  # noqa: F811
    study = hunt.simulate(SMALL, 3)
    rows, scales, left = np.arange(200)[::-1], np.full(200, 127.0), np.ones(200)
    assert np.unique(study.causal).size == 2  # an SV acts more often
    law = drivers.drawn_law(study, False)(rows, scales, left)
    np.testing.assert_allclose(law.acting, study.causal[rows])
    np.testing.assert_allclose(second_moment(law), (study.causal * study.variance)[rows], rtol=1e-6)
    # A code is 1/127 of an allele, and the covariates' part doesn't count.
    np.testing.assert_allclose(second_moment(drivers.drawn_law(study, False)(rows, scales / 2, left / 3)), (study.causal * study.variance)[rows] / 12, rtol=1e-6)
    flat = second_moment(drivers.drawn_law(study, True)(np.arange(200), np.full(200, 127.0), np.ones(200)))
    ratio = np.log(study.causal * study.variance / flat)
    np.testing.assert_allclose(ratio - ratio.mean(), study.annotated - study.annotated.mean(), atol=1e-6)
    assert np.sum(flat * study.spread) == pytest.approx(np.sum(study.causal * study.variance * study.spread))


@pytest.mark.parametrize("law", drivers.LAWS)
def test_a_fit_under_each_law_scores_and_tells_what_it_learned(haplotypes, law):  # noqa: F811
    found, = drivers.package(hunt.simulate(SMALL, 3), False, law=law)
    assert found["r2"] > 0.1
    if law in ("true", "flat"):
        assert found["law"] is None
    else:
        assert (learned_laws.DISTANCE in found["law"]["columns"]) == (law == "learned")
        assert 0 < learned_laws.learned(found["law"], 0.5)["acts"] < 1
        assert 0.05 < found["law"]["expected"][0] < 5


def test_a_learned_law_is_summed_over_the_traits_own_records(monkeypatch):
    numbers = np.array([0.0, np.log(2.0), -20.0, np.log(0.1), np.log(3.0), np.log(5.0)])  # a unit of the column makes acting three times as likely, in odds, and an effect's variance five times as large
    found = SimpleNamespace(laws=[{"numbers": numbers, "matrix": np.eye(6), "linear": numbers, "linear_error": np.eye(6)}], chains=SimpleNamespace(trait=SimpleNamespace(own=np.array([True, True, False]))))
    monkeypatch.setattr(drivers.law_learning, "learn", lambda *_given, **_options: found)
    with drivers.laws_at_records() as seen:
        assert drivers.law_learning.learn(None, None, np.array([[0.0], [1.0], [7.0]]), np.log([1.0, 0.5, 9.0]), seed=1) is found
    law, = seen
    assert law["numbers"] == law["linear"] == [numbers.tolist()]
    first, second = 0.5 * 2 + 0.5 * 0.1, 2.5 * (0.75 * 2 + 0.25 * 0.1)
    assert (law["acts"], law["expected"], law["small"]) == (pytest.approx([0.625]), pytest.approx([first + second]), pytest.approx([(0.05 + 2.5 * 0.025) / (first + second)]))


def test_a_law_is_not_given_where_no_normal_law_drew_the_effects():
    for knobs in ({"cases": 0.1}, {"huge": 0.5}):
        with pytest.raises(SystemExit, match="measured trait"):
            hunt.one(SMALL | knobs, 3, {"a": "."}, 1, 60, False, None, {"a": "true"})


def test_the_table_takes_every_difference_over_the_seeds(tmp_path, monkeypatch):
    law = {"starts": ["few", "wide"], "columns": ["frequency", learned_laws.DISTANCE], "acts": [0.5, 0.4], "expected": [50 * np.exp(-3.0)] * 2, "small": [0.1, 0.1], "factors": [[[0, -1, 1], [-0.2, -1.0, 0.5]]] * 2, "prior": [[0, -2, 2], [0, -2.0, 2.0]]}
    monkeypatch.setattr(learned_laws.yardstick, "FOLDER", tmp_path / "none")
    scores = {"learned": 0.3, "unannotated": 0.28, "true": 0.4, "flat": 0.35}
    studies = [{"setting": "real_measured", "seed": seed, "knobs": {"causal": 0.1, "records": 100}, "genetic_variance": [2 * np.exp(-3.0), 1.0],
                "engines": {f"new/{name}": [{"r2": r2 - (seed if name == "learned" else 0), "slope": 1.0, "converged": "yes", "seconds": 4.0} | ({"law": law} if name == "learned" else {}), {"r2": 0.0, "why": "Stopped"}] for name, r2 in scores.items()}}
               for seed in (0, 0.02)]
    learned_laws.add(learned_laws.rows_of(studies, {"new": "abc"}), tmp_path)
    learned_laws.add(learned_laws.rows_of(studies[:1], {"new": "abc"}), tmp_path)
    rows = list(csv.DictReader(learned_laws.tables(tmp_path)["summary.tsv"].splitlines(), delimiter="\t"))
    assert [row["setting"] for row in rows] == ["all", *learned_laws.SETTINGS]
    for row in rows[:2]:
        assert (row["traits"], row["no_end"]) == ("2", "8")
        assert {name: float(row[name]) for name in ("loss", "loss_se", "worst", "annotation", "annotation_learned", "own_numbers", "acts", "expected", "distance", "distance_width")} == pytest.approx(
            {"loss": 0.11, "loss_se": 0.01, "worst": 0.12, "annotation": 0.05, "annotation_learned": 0.01, "own_numbers": 0.07, "acts": 0.5, "expected": 25.0, "distance": -0.2, "distance_width": 1.5}, rel=1e-3)
