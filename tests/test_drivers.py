"""The map of what drives the package's accuracy (``benchmarks/drivers.py``): its spread of settings, its people and its exact scores."""
import numpy as np
import pytest
from scipy import integrate
from scipy.special import ndtr

from benchmarks import drivers
from benchmarks.prior_study.ceiling import linked


@pytest.fixture
def haplotypes(monkeypatch):
    """In place of the coalescent, which needs a package that isn't installed here: neighbours alike, no populations."""
    def drawn(people, length, wanted, order, seed, _early_migration):
        rng = np.random.default_rng(seed)
        latent = rng.normal(size=(wanted, 2 * order.size), dtype=np.float32)
        for row in range(1, wanted):
            latent[row] = 0.9 * latent[row - 1] + np.sqrt(1 - 0.81) * latent[row]
        position = np.sort(rng.choice(np.arange(1, length), wanted, replace=False))
        return position, 1e-6 * position, (latent < rng.uniform(-1.5, 0, (wanted, 1))).astype(np.uint8)

    monkeypatch.setattr(drivers, "chromosome", drawn)


def test_the_settings_fill_every_knobs_range_evenly():
    settings = [drivers.setting(point) for point in range(256)]
    for name, (low, high, log) in drivers.KNOBS.items():
        values = np.array([knobs[name] for knobs in settings])
        if name == "traits":
            assert sorted(set(values)) == [1, 2, 4]
            continue
        if name == "cases":
            assert np.mean(values == 0) == pytest.approx(drivers.MEASURED, abs=0.01)
            values = values[values > 0]
        assert low <= values.min() and values.max() <= high
        middle = np.sqrt(low * high) if log else (low + high) / 2
        assert np.mean(values < middle) == pytest.approx(0.5, abs=0.02)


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


def test_the_prior_gives_the_variance_that_the_knobs_name(haplotypes):
    knobs = drivers.setting(0) | {"records": 500, "sv_variance": 0.3, "heritability": 0.2}
    study = drivers.simulate(knobs, 1)
    spread = (study.codes / 127.0).var(axis=1) / study.records["quality"]
    expected, structural = study.causal * study.variance * spread, study.records["kind"] >= drivers.SVS
    assert expected.sum() == pytest.approx(0.2, rel=0.1)
    assert expected[structural].sum() / expected.sum() == pytest.approx(0.3, abs=0.06)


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
    found = drivers.probit_mean(values[None].astype(np.float32), basis.astype(np.float32), outcome, gram, np.array([causal]), np.array([variance]), linked(gram), 500, 40_000, 1)
    assert found[0] == pytest.approx(causal * first / (causal * some + (1 - causal) * none), abs=0.01)
