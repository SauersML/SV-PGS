"""The map of what drives the package's accuracy (``benchmarks/drivers.py``, ``drivers_map.py``): its settings, people, exact scores and tables."""
import inspect
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import integrate
from scipy.special import ndtr

from benchmarks import best_score, drivers, drivers_map
from benchmarks.prior_study.ceiling import ALL_GIVEN, linked, posterior_mean
from sv_pgs.draw_laws import SampledDraws
from tests.oracles import normal_law


@pytest.fixture
def haplotypes(monkeypatch):
    """In place of the coalescent, which needs a package that isn't installed here: neighbours alike, no populations."""
    real = inspect.signature(drivers.chromosome)

    def drawn(people, length, wanted, order, seed, early_migration):
        real.bind(people, length, wanted, order, seed, early_migration)
        rng = np.random.default_rng(seed)
        latent = rng.standard_normal((wanted, 2 * order.size), dtype=np.float32)
        for row in range(1, wanted):
            latent[row] = 0.9 * latent[row - 1] + np.sqrt(1 - 0.81) * latent[row]
        position = np.sort(rng.choice(np.arange(1, length), wanted, replace=False))
        return position, 1e-6 * position, (latent < rng.uniform(-1.5, 0, (wanted, 1))).astype(np.uint8)

    monkeypatch.setattr(drivers, "chromosome", drawn)


def test_one_knob_moves_and_the_rest_of_the_study_stays(haplotypes):
    knobs = drivers.setting(0) | {"records": 500, "people": 2_000, "cases": 0.0, "traits": 2, "sv_error": 0.0}
    study = drivers.simulate(knobs, 7)
    fewer = drivers.simulate(knobs | {"people": 1_000}, 7)
    np.testing.assert_array_equal(fewer.codes[:, :1_000], study.codes[:, :1_000])
    np.testing.assert_array_equal(fewer.traits[-drivers.TEST:], study.traits[-drivers.TEST:])
    yes_no = drivers.simulate(knobs | {"cases": 0.1}, 7)
    np.testing.assert_array_equal(yes_no.genetic, study.genetic)
    assert yes_no.traits[:, 0][study.traits[:, 0].argsort()[-100:]].all() and yes_no.traits.mean() == pytest.approx(0.1, abs=0.02)
    louder = drivers.simulate(knobs | {"heritability": knobs["heritability"] / 2}, 7)
    np.testing.assert_allclose(louder.effects, study.effects / np.sqrt(2))
    np.testing.assert_allclose(np.ptp(study.genetic - (study.effects @ study.genotypes).T, axis=0), 0, atol=1e-9)


def test_a_study_can_have_more_people_than_the_knob_goes_to(haplotypes):
    people = int(drivers.KNOBS["people"][1]) + 1_000
    study = drivers.simulate(drivers.setting(0) | {"records": 500, "people": people, "cases": 0.01, "traits": 1}, 7)
    assert study.training == people and study.codes.shape == (500, people + drivers.TEST) and study.risk.shape == (people + drivers.TEST, 1)
    assert study.traits.sum() == pytest.approx(0.01 * (people + drivers.TEST), abs=1)


def test_the_told_variance_is_the_posteriors_and_the_kept_draws_are_those_of_the_fit(haplotypes, tmp_path):
    study = drivers.simulate(drivers.setting(0) | {"records": 500, "people": 1_000, "sv_variance": 0.3}, 1)
    rows = np.flatnonzero(study.codes[:, :1_000].std(axis=1))
    scale, count = study.codes[:, :1_000].std(axis=1)[rows], rows.size
    # One normal prior and one posterior for every record: variance .01 and .005, mean .02.
    draws = replace(normal_law(np.full(count, 0.02), np.full(count, np.sqrt(0.005)), 64), prior_variance=np.full(count, 0.01))
    scoring = SimpleNamespace(store_rows=rows, signed_scales=scale, coefficients=np.full(count, 0.02), posterior_draws=draws, draw_count=64, draw_spread=None)
    told = drivers.by_side(study, 0, scoring)
    drivers.keep_posterior(tmp_path / "kept.npz", study, (scoring,), ({"nodes": np.log([0.01])},))
    with np.load(tmp_path / "kept.npz") as kept:
        again = SampledDraws.from_arrays({name: kept[f"trait0_{name}"] for name in draws.arrays()})
        np.testing.assert_array_equal(again.effects, draws.effects)
        np.testing.assert_allclose(kept["trait0_nodes"], np.log([0.01]), rtol=1e-6)
        np.testing.assert_allclose(kept["effects"], study.effects, rtol=1e-6)
    svs, others = (dict(zip(drivers.TOLD, told[name])) for name in ("SVs", "others"))
    assert svs["records"] + others["records"] == 500
    assert others["posterior"] == pytest.approx((0.02**2 + 0.005) * np.count_nonzero(study.records["kind"][rows] < drivers.SVS), rel=1e-3)
    assert others["prior"] == pytest.approx(0.01 / (0.02**2 + 0.005) * others["posterior"], rel=1e-3)
    assert others["low"] < others["posterior"] < others["high"]
    assert svs["seen"] + others["seen"] == pytest.approx(np.sum(np.square(study.effects[0]) * (study.codes[:, :1_000] / 127).var(axis=1)), rel=1e-3)


def test_the_yes_no_posterior_mean_is_the_integral():
    rng = np.random.default_rng(3)
    people, causal, variance = 60, 0.4, 0.5
    basis = np.linalg.qr(np.ones((people, 1)))[0]
    values = rng.normal(size=people)
    values -= basis[:, 0] * (basis[:, 0] @ values)
    outcome = (0.9 * values + 0.4 + rng.normal(size=people) > 0).astype(float)
    sign = 2 * outcome - 1

    def likelihood(level: float, effect: float) -> float:
        return float(np.prod(ndtr(sign * (level + effect * values))) * 1e12)

    def slab(effect: float) -> float:
        return np.exp(-0.5 * effect**2 / variance) / np.sqrt(2 * np.pi * variance)

    none = integrate.quad(lambda level: likelihood(level, 0.0), -3, 4)[0]
    some, first = (integrate.dblquad(lambda level, effect: effect**power * slab(effect) * likelihood(level, effect), -1, 4, -3, 4, epsrel=1e-4)[0] for power in (0, 1))
    gram = np.array([[values @ values]])
    found = best_score.probit_mean(values[None].astype(np.float32), basis.astype(np.float32), outcome, gram, np.array([causal]), np.array([variance]), linked(gram), 500, 40_000, 1)
    assert found[0] == pytest.approx(causal * first / (causal * some + (1 - causal) * none), abs=0.01)


def test_the_measured_traits_sampler_is_the_ceilings():
    rng = np.random.default_rng(5)
    people, records, noise = 80, 5, 0.8
    basis = np.linalg.qr(np.ones((people, 1)))[0]
    values = np.sqrt(0.8) * rng.normal(size=people) + np.sqrt(0.2) * rng.normal(size=(records, people))
    values -= (values @ basis) @ basis.T
    outcome, gram = 0.4 * values[1] + np.sqrt(noise) * rng.normal(size=people), values @ values.T
    causal, variance = np.array([0.1, 0.3, 0.1, 0.05, 1.0]), np.array([0.1, 0.1, 0.4, 0.1, 0.05])
    tally, law = np.zeros((3, records)), best_score.one_variance(gram, noise, causal, variance)
    for _effects in best_score.walk(values.astype(np.float32), basis.astype(np.float32), outcome, gram, noise, law, linked(gram), 500, 60_000, 1, tally):
        pass
    np.testing.assert_allclose(tally[0] / 60_000, posterior_mean(gram, values @ outcome, noise, causal, variance, *linked(gram), 500, 200_000, 2, ALL_GIVEN)[0], atol=0.005)


def test_a_failed_fit_leaves_its_cells_empty_and_its_reason():
    line = {"setting": "3 traits=1", "seed": 0, "commit": "c"}
    study, = drivers.gathered([
        line | {"method": "best", "scores": [{"r2": 0.4, "expected_r2": 0.42, "apart": 0.01}]}, line | {"method": "ridge", "scores": [{"r2": 0.3, "expected_r2": 0.31}]},
        line | {"method": "package", "why": "Stopped: at the limit", "seconds": 1800.0}, line | {"method": "without_svs", "scores": [{"r2": 0.2, "expected_r2": 0.21, "converged": "yes"}]},
    ])
    row, = drivers_map.rows_of(study)
    assert row["note"] == "package: Stopped: at the limit" and row["converged_without_svs"] == "yes"
    assert [row[column] for column in drivers_map.EXPECTED.values()] == [0.42, 0.31, None, 0.21]
    told = {name: "" if row.get(name) is None else str(row[name]) for name in drivers_map.FITS}
    assert {name: value for name, read in drivers_map.OUTCOMES.items() if (value := read(told)) is not None} == {"settles": 0.0, "seconds": pytest.approx(np.log(1800))}


def test_a_trait_that_ridge_has_no_number_for_has_no_lead_over_it():
    told = {"best": ".4", "best_apart": ".001", "best_expected": ".4", "expected": ".3", "ridge_expected": ""}
    assert drivers_map.OUTCOMES["lead over ridge"](told) is None
    assert drivers_map.OUTCOMES["lead over ridge"](told | {"ridge_expected": ".2"}) == pytest.approx(0.25)


def test_a_setting_s_name_says_which_study_it_is():
    names = drivers.settings("3-6 heritability=lower real")
    assert sorted(names) == [f"{point} heritability=lower real" for point in range(3, 7)]
    sizes = [drivers.setting(int(name.split()[0])) for name in names]
    assert [size["people"] * size["records"] for size in sizes] == sorted((size["people"] * size["records"] for size in sizes), reverse=True)
    assert drivers.parts("3 heritability=lower real") == (3, {"heritability": pytest.approx(0.01 * 50**0.25)}, True)
    assert drivers.parts("12 sv_variance=none people=2e3") == (12, {"sv_variance": None, "people": 2_000}, False)


def test_a_limit_that_gets_lost_strikes_again(monkeypatch):
    monkeypatch.setattr(drivers, "AGAIN", 0.1)
    with pytest.raises(drivers.Stopped), drivers.at_most(1):
        try:
            time.sleep(5)
        except drivers.Stopped:
            pass  # as code between the fit and its limit may do
        time.sleep(5)
        raise AssertionError("the fit went on")
