"""The map of what drives the package's accuracy (``benchmarks/drivers.py``, ``drivers_map.py``): its settings, people, exact scores and tables."""
import csv
import inspect
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import integrate
from scipy.special import ndtr

from benchmarks import drivers, drivers_map
from benchmarks.prior_study.arms import accuracy
from benchmarks.prior_study.ceiling import ALL_GIVEN, linked, posterior_mean
from benchmarks.summarize import table_text
from sv_pgs.draw_laws import ProductMixtureDraws, SampledDraws
from tests.oracles import draws_of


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


def test_the_settings_fill_every_knobs_range_evenly():
    settings = [drivers.setting(point) for point in range(256)]
    for name, (low, high, log) in drivers.KNOBS.items():
        values = np.array([knobs[name] for knobs in settings])
        if name == "traits":
            assert sorted(set(values)) == [1, 2, 4]
            continue
        if name == "sv_variance":
            assert sum(value is None for value in values) == 256 * drivers.ALIKE
            values = np.array([value for value in values if value is not None], dtype=float)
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
    np.testing.assert_allclose(np.ptp(study.genetic - (study.effects @ study.genotypes).T, axis=0), 0, atol=1e-9)


def test_the_prior_gives_the_variance_that_the_knobs_name(haplotypes):
    knobs = drivers.setting(0) | {"records": 500, "sv_variance": 0.3, "heritability": 0.2}
    study = drivers.simulate(knobs, 1)
    expected, structural = study.causal * study.variance * study.spread, study.records["kind"] >= drivers.SVS
    np.testing.assert_allclose((study.codes / 127.0).var(axis=1).sum(), (study.spread * study.records["quality"]).sum(), rtol=0.05)
    assert expected.sum() == pytest.approx(0.2, rel=0.1)
    assert expected[structural].sum() / expected.sum() == pytest.approx(0.3, abs=0.06)


def test_svs_like_the_others_get_effects_by_the_others_rule(haplotypes):
    knobs = drivers.setting(0) | dict([drivers.moved_knob("sv_variance=none"), drivers.moved_knob("records=2000")]) | {"annotation": 0.0, "causal": 0.02}
    study = drivers.simulate(knobs, 1)
    rule = study.variance / (2 * study.records["frequency"] * (1 - study.records["frequency"])) ** knobs["frequency_power"]
    np.testing.assert_allclose(rule, rule[0])
    np.testing.assert_array_equal(study.causal, 0.02)


def test_the_told_variance_is_the_posteriors_and_the_kept_draws_are_those_of_the_fit(haplotypes, tmp_path):
    study = drivers.simulate(drivers.setting(0) | {"records": 500, "people": 1_000, "sv_variance": 0.3}, 1)
    rows = np.flatnonzero(study.codes[:, :1_000].std(axis=1))
    scale, count = study.codes[:, :1_000].std(axis=1)[rows], rows.size
    draws = draws_of(ProductMixtureDraws(  # one normal prior and one posterior for every record: variance .01 and .005, mean .02
        class_index=np.zeros(count, dtype=np.int64), log_scale=np.zeros(count), log_density=np.zeros((1, 1)), log_variance_grid=np.array([np.log(0.01)]),
        shift=np.full((3, count), 4.0), omega=np.full((3, count), 100.0), weights=np.array([[0.1], [0.2], [0.7]]), place=np.zeros(count, dtype=np.int64), key=(1, 2), draw_count=64,
    ))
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


def test_a_yes_no_trait_gets_its_line_and_keeps_what_it_learned(haplotypes, tmp_path):
    study = drivers.simulate(drivers.setting(0) | {"records": 200, "people": 500, "traits": 1, "cases": 0.5, "heritability": 0.3}, 1)
    line, = drivers.package(study, False, tmp_path / "kept.npz")
    with np.load(tmp_path / "kept.npz") as kept:
        assert kept["trait0_log_density"].shape[1] == kept["trait0_nodes"].size and kept["trait0_log_scale"].size == kept["trait0_store_rows"].size
    assert line["converged"] in ("yes", "no") and 0 <= line["r2"] <= 1 and np.isfinite(float(line["best_other"]))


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


def test_the_measured_traits_sampler_is_the_ceilings():
    rng = np.random.default_rng(5)
    people, records, noise = 80, 5, 0.8
    basis = np.linalg.qr(np.ones((people, 1)))[0]
    values = np.sqrt(0.8) * rng.normal(size=people) + np.sqrt(0.2) * rng.normal(size=(records, people))
    values -= (values @ basis) @ basis.T
    outcome, gram = 0.4 * values[1] + np.sqrt(noise) * rng.normal(size=people), values @ values.T
    causal, variance = np.array([0.1, 0.3, 0.1, 0.05, 1.0]), np.array([0.1, 0.1, 0.4, 0.1, 0.05])
    total = np.zeros(records)
    for _effects in drivers.walk(values.astype(np.float32), basis.astype(np.float32), outcome, gram, noise, causal, variance, linked(gram), 500, 60_000, 1, total):
        pass
    np.testing.assert_allclose(total / 60_000, posterior_mean(gram, values @ outcome, noise, causal, variance, *linked(gram), 500, 200_000, 2, ALL_GIVEN)[0], atol=0.005)


@pytest.mark.parametrize("cases", [0.0, 0.3])
def test_the_expected_r2_is_the_mean_over_the_posteriors_draws(haplotypes, cases, tmp_path):
    study = drivers.simulate(drivers.setting(0) | {"records": 500, "people": 1_000, "traits": 1, "sv_variance": 0.3, "heritability": 0.4, "causal": 0.02, "cases": cases}, 2)
    assert "expected_r2" not in drivers.judged(study, 0, study.genetic[-drivers.TEST:, 0])
    found = drivers.references(study, tmp_path / "kept.npz")
    covariates = np.column_stack([np.ones(drivers.TEST), study.covariates[-drivers.TEST:]])
    score = study.genetic[-drivers.TEST:, 0] + np.random.default_rng(1).normal(size=drivers.TEST)
    each = [accuracy(truth, score, covariates)[0] for truth in study.likely[0].T]
    kept = np.load(tmp_path / "kept.npz")["trait0_effects"]
    assert kept.shape == (len(each), study.causal.size) and found["best"][0]["r2"] == pytest.approx(accuracy(study.genetic[-drivers.TEST:, 0], kept.mean(axis=0) @ study.genotypes[:, -drivers.TEST:], covariates)[0], abs=0.03)
    assert np.mean(np.var(kept @ study.genotypes, axis=1)) == pytest.approx(np.var(study.genetic[:, 0]), rel=0.5)  # in the units of the true effects
    assert len(each) == drivers.CHAINS * drivers.SWEEPS // drivers.EVERY
    assert drivers.judged(study, 0, score)["expected_r2"] == pytest.approx(np.mean(each))
    best, ridge = found["best"][0], found["ridge"][0]
    assert best["expected_r2"] > ridge["expected_r2"] and best["r2"] == pytest.approx(best["expected_r2"], abs=0.2)


@pytest.mark.parametrize("out", [False, True])
def test_each_point_gets_a_process_with_the_threads_it_was_given(monkeypatch, tmp_path, capsys, out):
    started = []

    def run(command, **options):
        started.append((command, options["env"]))
        return SimpleNamespace(returncode=0, stdout=json.dumps({"point": 3, "failed": {}}) + "\n", stderr="")

    monkeypatch.setattr(drivers.subprocess, "run", run)
    monkeypatch.setattr(drivers, "provenance", dict)
    monkeypatch.setattr("sys.argv", ["drivers", "--points", "3", "4", "--threads", "1", *(["--out", str(tmp_path / "rows.jsonl")] if out else [])])
    drivers.main()
    [(command, environment)] = started
    assert "--here" in command and {environment[name] for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")} == {"1"}
    rows = (tmp_path / "rows.jsonl").read_text() if out else capsys.readouterr().out
    assert json.loads(rows) == {"point": 3, "failed": {}, "cores": 1}


def test_a_failed_fit_leaves_its_cells_empty_and_its_reason():
    study = {"point": 3, "seed": 3, "knobs": drivers.setting(3) | {"traits": 1}, "moved": [], "failed": {"package": {"why": "Stopped: at the limit", "seconds": 1800.0}}, "best": [{"r2": 0.4, "expected_r2": 0.42, "apart": 0.01}],
             "ridge": [{"r2": 0.3, "expected_r2": 0.31}], "without_svs": [{"r2": 0.2, "expected_r2": 0.21, "converged": "yes"}], "commit": "c"}
    row, = drivers_map.rows_of(study)
    assert row["note"] == "package: Stopped: at the limit" and row["converged_without_svs"] == "yes"
    assert [row[column] for column in drivers_map.EXPECTED.values()] == [0.42, 0.31, None, 0.21]
    told = {name: "" if row.get(name) is None else str(row[name]) for name in drivers_map.FITS}
    assert {name: value for name, read in drivers_map.OUTCOMES.items() if (value := read(told)) is not None} == {"settles": 0.0, "seconds": pytest.approx(np.log(1800))}


def test_a_cause_is_the_difference_between_twins(tmp_path):
    rows = []
    for point in range(3):
        for value, r2 in ((0.03, 0.30 + 0.01 * point), (0.18, 0.34 + 0.012 * point)):
            rows.append(drivers.setting(point) | {"traits": 1, "sv_variance": 0.3, "heritability": value, "point": point, "seed": point, "moved": "heritability", "best_expected": 0.4, "best_apart": 0.0, "ridge_expected": 0.2, "expected": r2})
    (tmp_path / "moved.tsv").write_text(table_text(drivers_map.FITS, rows))
    (tmp_path / "curves.tsv").write_text(table_text(("outcome", "knob", "at", "effect", "se"), [
        {"outcome": "lead over ridge", "knob": "heritability", "at": at, "effect": 0.06 * np.log(at), "se": 0.001} for at in (0.01, 0.1, 0.5)
    ]))
    found = {row["outcome"]: row for row in csv.DictReader(io.StringIO(drivers_map.causes(tmp_path)), delimiter="\t")}
    lead = found["lead over ridge"]
    assert float(lead["difference"]) == pytest.approx((0.04 + 0.002) / 0.4, rel=1e-3) and lead["studies"] == "3"
    assert float(lead["map_says"]) == pytest.approx(0.06 * np.log(6), rel=1e-3)
    assert lead["cause"] == "yes" and found["loses against the best"]["map_says"] == ""


def test_the_outcomes_and_chance_are_read_from_the_rows():
    rows = [{**{name: str(value) for name, value in (drivers.setting(point) | {"traits": 1, "sv_variance": 0.3}).items()}, "point": str(point), "seed": str(seed), "best_expected": "0.4", "best_apart": "0.01", "ridge_expected": "0.2", "expected": str(r2),
             "expected_without_svs": "0.25", "converged": "yes", "seconds": "60"} for point, seed, r2 in ((0, 0, 0.3), (0, 5_000, 0.34), (1, 1, 0.2))]
    lost = drivers_map.studies(rows, "loses against the best")
    assert [study["y"] for study in lost] == pytest.approx([0.25, 0.15, 0.5])
    assert [study["y"] for study in drivers_map.studies(rows, "SVs add")] == pytest.approx([0.05, 0.09, -0.05])
    assert drivers_map.chance(rows, "loses against the best") == (pytest.approx(0.1**2 / 2), 1)
    for unusable in ({"best_expected": "0.01"}, {"best_apart": "0.02"}):
        assert not drivers_map.studies([row | unusable for row in rows], "lead over ridge")


def test_the_summary_says_whether_the_best_score_is_what_it_claims(tmp_path):
    rows = [drivers.setting(point) | {"traits": 1, "sv_variance": 0.3, "cases": 0.0, "point": point, "seed": point, "best": 0.3 + 0.1 * point, "best_expected": 0.35} for point in range(2)]
    (tmp_path / "fits.tsv").write_text(table_text(drivers_map.FITS, rows))
    row, = csv.DictReader(io.StringIO(drivers_map.tables(tmp_path)["summary.tsv"]), delimiter="\t")
    assert row["third"] == "measured traits" and row["studies"] == "2" and float(row["mean"]) == pytest.approx(0) and float(row["se"]) == pytest.approx(0.05)


def test_a_fit_without_effects_says_nothing_about_the_svs_share():
    row = {"svs_posterior": "0.0", "others_posterior": "0.0", "svs_seen": "0.1", "others_seen": "0.3"}
    read = drivers_map.OUTCOMES["SVs' share, told less true"]
    assert read(row) is None and read(row | {"svs_posterior": "0.2", "others_posterior": "0.2"}) == pytest.approx(0.25)
