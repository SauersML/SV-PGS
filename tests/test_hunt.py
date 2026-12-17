"""The hunt for traits where the package loses (``benchmarks/hunt.py``): its studies, where it looks next, and its table."""
import contextlib
import gzip
import json
import math
import pickle

import numpy as np
import pytest
from scipy.optimize import check_grad, minimize

from benchmarks import drivers, hunt, variant_effects
from benchmarks.summarize import table_text
from sv_pgs.data import InputError
from tests.test_drivers import haplotypes  # noqa: F401  a fixture

SMALL = hunt.MIDDLE | {"people": 1_000, "records": 500, "causal": 0.5}


def test_a_plain_study_is_the_generators_with_noise_of_its_own(haplotypes):  # noqa: F811
    study = hunt.simulate(SMALL, 3)
    base = drivers.simulate({name: SMALL[name] for name in drivers.KNOBS}, 3)
    np.testing.assert_array_equal(study.codes, base.codes)
    np.testing.assert_allclose(study.effects, base.effects)
    np.testing.assert_allclose(np.ptp(study.genetic - base.genetic, axis=0), 0, atol=1e-9)
    assert study.noise == pytest.approx(base.noise)
    assert study.genetic.var() == pytest.approx(0.1, rel=0.4) and (study.traits - study.genetic).var() == pytest.approx(0.9 + 0.05, rel=0.1)
    more = hunt.simulate(SMALL | {"people": 2_000, "useless": 5}, 3)
    np.testing.assert_allclose((more.traits - more.genetic)[-drivers.TEST:], (study.traits - study.genetic)[-drivers.TEST:])
    assert list(more.records["annotation_names"][-4:]) == ["useless_1", "useless_2", "useless_3", "useless_4"] and "useless_4" in more.records


def test_each_way_to_go_wrong_does_what_it_says(haplotypes, monkeypatch):  # noqa: F811
    monkeypatch.setattr(hunt, "STEP_AT", 0.2)  # these made-up people have no rarer alleles
    plain = hunt.simulate(SMALL, 3)
    svs, minor = plain.records["kind"] >= drivers.SVS, np.minimum(plain.records["frequency"], 1 - plain.records["frequency"])
    sizes = np.abs(hunt.simulate(SMALL | {"equal": 1.0}, 3).effects) / np.sqrt(plain.variance)
    np.testing.assert_allclose(sizes[sizes > 0], 1)
    copied = hunt.simulate(SMALL | {"copies": 1.0}, 3)
    np.testing.assert_array_equal(copied.genotypes[~svs], plain.genotypes[~svs])
    for row in np.flatnonzero(svs):
        assert max(np.corrcoef(copied.genotypes[row], copied.genotypes[other])[0, 1] for other in range(max(row - 20, 0), min(row + 21, 500)) if not svs[other] and minor[other] > 0.05) > 0.8
    step = hunt.simulate(SMALL | {"step": 100.0}, 3)
    grown = np.abs(step.effects[plain.effects != 0] / plain.effects[plain.effects != 0])
    rare = np.broadcast_to(minor < hunt.STEP_AT, plain.effects.shape)[plain.effects != 0]
    assert rare.any() and not rare.all()
    np.testing.assert_allclose(grown / grown[~rare][0], np.where(rare, 10, 1))
    assert np.sum(step.causal * step.variance * step.spread) == pytest.approx(0.1)
    huge = hunt.simulate(SMALL | {"huge": 0.7}, 3)
    assert max(np.corrcoef(huge.genetic[:, 0], record)[0, 1] ** 2 for record in huge.genotypes) == pytest.approx(0.7, abs=0.1)
    apart, together = (hunt.simulate(SMALL | {"apart": apart, "minority": 0.6}, 3) for apart in (0.8, 1e-9))
    ours = hunt.populations(SMALL | {"minority": 0.6}, 3) == "CEU"
    assert np.corrcoef(apart.genetic[ours, 0], together.genetic[ours, 0])[0, 1] == pytest.approx(1)
    assert abs(np.corrcoef(apart.genetic[~ours, 0], together.genetic[~ours, 0])[0, 1]) < 0.6


def test_the_surface_finds_the_one_knob_that_matters(monkeypatch):
    rng = np.random.default_rng(1)
    points = rng.random((150, len(hunt.KNOBS | hunt.MORE)))
    inputs = np.array([hunt.coordinates(hunt.setting(point)) for point in points])
    density = 1 + list(hunt.KNOBS).index("density")
    values = 0.1 * inputs[:, density] ** 2 + 0.01 * rng.standard_normal(150)
    seen = {}
    monkeypatch.setattr(hunt, "minimize", lambda loss, start, **options: seen.update(loss=loss, start=start) or minimize(loss, start, **options))
    surface = hunt.Surface(inputs, values)
    assert check_grad(lambda theta: seen["loss"](theta)[0], lambda theta: seen["loss"](theta)[1], seen["start"]) < 1e-3
    mean, error = surface(inputs)
    assert np.sqrt(np.mean((mean - 0.1 * inputs[:, density] ** 2) ** 2)) < 0.01 and error.max() < 0.02
    monkeypatch.setattr(hunt, "RANDOM_SHARE", 0.0)
    chosen = [hunt.setting(point)["density"] for point in hunt.next_points(points, surface, rng, 20)]
    assert np.median(chosen) > 1_200


def test_the_exact_posterior_under_a_learned_prior_is_ridge_regression_where_the_prior_is_one_normal(haplotypes):  # noqa: F811
    study = hunt.simulate(SMALL | {"records": 200, "heritability": 0.4}, 3)
    rows, training = np.flatnonzero(study.codes[:, :study.training].std(axis=1)), study.training
    scales, noise, variance = -study.codes[rows, :training].std(axis=1), 0.7, 0.002
    basis = np.linalg.qr(np.column_stack([np.ones(training), study.covariates[:training]]))[0]
    columns = study.codes[rows] / scales[:, None]
    columns = columns - columns[:, :training].mean(axis=1, keepdims=True)
    design = columns[:, :training] - (columns[:, :training] @ basis) @ basis.T
    gram = design @ design.T
    kept = {"store_rows": rows, "signed_scales": scales, "class_index": np.zeros(rows.size, dtype=np.int64), "log_scale": np.zeros(rows.size), "log_density": np.zeros((1, 1)),
            "log_variance_grid": np.array([np.log(variance)]), "noise": np.array(noise)}
    found = hunt.exact_under_learned(study, {f"trait1_{name}": values for name, values in kept.items()}, 1)
    effects = np.linalg.solve(gram + np.eye(rows.size) * noise / variance, design @ study.traits[:training, 1])
    right = drivers.judged(study, 1, effects @ columns[:, -drivers.TEST:])
    assert found["noise"] == pytest.approx(noise) and found["r2"] == pytest.approx(right["r2"], abs=0.005) and found["slope"] == pytest.approx(right["slope"], rel=0.02)


def test_a_kept_measured_fit_is_read_by_the_studies_of_its_effects(haplotypes, tmp_path):  # noqa: F811
    moved = {"records": 200, "people": 1_000, "traits": 1, "cases": 0.0, "heritability": 0.8}
    line = drivers.point(0, 1, moved, ["package"], 600, tmp_path, None)
    assert not line["failed"], line["failed"]
    assert line["package"][0]["found_nothing"] == "no" and line["package"][0]["best_other"] == ""
    path, = tmp_path.glob("*.npz")
    rows, parts = variant_effects.studied(path, line, None)
    assert rows and parts
    with np.load(path) as kept:
        assert 0.0 < hunt.exact_under_learned(drivers.simulate(line["knobs"], 1), kept, 0)["r2"] <= 1.0


def test_the_aims_and_the_table(tmp_path):
    def score(r2, slope=1.0, **more):
        return {"r2": r2, "slope": slope, **more}

    studies = [{"setting": "near_zero", "seed": seed, "knobs": SMALL, "cores": 2, "python": "3.12", "processor": "p", "best": None, "ridge": [score(0.1), score(0.1)], "ridge_per_sd": [score(0.2 + seed), score(0.2)],
                "ldpred2": [score(0.0, math.nan, why="no chain"), score(0.3)], "engines": {"main": [score(0.1, 2.0, converged="yes", open_gain="0", seconds=5.0), score(0.0, math.nan, converged="no", open_gain="1", seconds=5.0)]}}
               for seed in (0, 0.1)]
    assert hunt.aim(studies[0], "loss") == pytest.approx((0.1 + 0.3) / 2)
    assert hunt.aim(studies[0], "silent") == hunt.aim(studies[0], "open") == 0.5
    assert hunt.aim(studies[0], "slope") == pytest.approx((math.log(2) + math.log(10)) / 2)
    assert hunt.aim(studies[0], "change") == 0
    assert hunt.aim(studies[0] | {"engines": {"before": [score(0.3)], "after": [score(0.1)]}}, "change") == pytest.approx(0.2)
    stopped = studies[0] | {"seed": 7, "engines": {"main": [score(0.0, math.nan, why="Stopped")] * 2}}
    assert hunt.aim(stopped, "loss") == hunt.aim(stopped, "silent") == hunt.aim(stopped, "change") == 0 and hunt.aim(stopped, "open") == 1
    studies.append(stopped)
    lines = tmp_path / "confirm.0.jsonl"
    lines.write_text("".join(json.dumps(study) + "\n" for study in studies) + '{"half')
    (tmp_path / "fits.tsv").write_text(table_text(hunt.FITS, [row for study in hunt.read(lines) for row in hunt.rows_of(study)]))
    row = dict(zip(hunt.SUMMARY, hunt.tables(tmp_path)["summary.tsv"].splitlines()[1].split("\t")))
    assert row["rival"] == "ridge_per_sd" and float(row["loss"]) == pytest.approx(0.175) and float(row["se"]) == pytest.approx(0.025) and row["silent"] == row["converged"] == "0.5"
    assert (row["studies"], row["no_end"], row["elastic"], row["change"]) == ("3", "1", "", "")


def test_a_run_keeps_its_row_and_says_which_fit_had_no_end(tmp_path, monkeypatch, capsys):
    row = {name: [{"r2": 0.25, "slope": 1.0}] for name in hunt.RIVALS} | {"engines": {"main": [{"r2": 0.5, "slope": 1.0, "seconds": 3.0, "converged": "yes"}], "other": [{"r2": 0.0, "slope": math.nan, "why": "Stopped"}]}}
    monkeypatch.setattr(hunt.os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    monkeypatch.setattr(hunt.drivers, "provenance", lambda: {"commit": "c", "python": "3.12"})
    monkeypatch.setattr(hunt.subprocess, "run", lambda *_, **__: hunt.subprocess.CompletedProcess([], 0, json.dumps(row), ""))
    runner = hunt.Runner(tmp_path / "confirm.0.jsonl", {"main": "."}, 1, 2, 60)
    runner(hunt.MIDDLE, 5, {"setting": "middle"})
    kept, = hunt.read(tmp_path / "confirm.0.jsonl")
    assert kept["setting"] == "middle" and kept["cores"] == 2 and "'main': [0.5], 'other': ['no end']" in capsys.readouterr().out


def test_a_failed_trait_has_its_reason_and_costs_no_other_and_a_stopped_one_has_no_score(haplotypes, tmp_path, monkeypatch, capsys):  # noqa: F811
    study = hunt.simulate(SMALL, 3)
    path = tmp_path / "study"
    path.write_bytes(pickle.dumps(study))

    def package(one, _hidden, keep):
        trait = int(np.flatnonzero((study.traits == one.traits).all(axis=0))[0])
        keep.with_suffix(".log.gz").write_bytes(gzip.compress(b"a line"))
        if trait:
            raise InputError("Model cannot be scored: no certified start")
        return [{"r2": 0.5, "slope": 1.0, "converged": "yes", "seconds": 1.0}]

    monkeypatch.setattr(hunt.drivers, "package", package)
    monkeypatch.setattr(hunt.drivers, "at_most", lambda _seconds: contextlib.nullcontext())
    hunt.engine(path, 60, False)
    good, failed = json.loads(capsys.readouterr().out)
    assert good["r2"] == 0.5 and failed["converged"] == "failed" and failed["r2"] == 0 and "no certified start" in failed["refusals"][0] and failed["last"] == ["a line"] and hunt.scored(failed)

    def stopped(*_):
        (tmp_path / "kept.log.gz").write_bytes(gzip.compress(b"a line"))
        raise hunt.drivers.Stopped("at the limit")

    monkeypatch.setattr(hunt.drivers, "package", stopped)
    ended = hunt.fitted(hunt.alone(study, 0), tmp_path / "kept.npz", 60, False)
    assert not hunt.scored(ended) and ended["why"] == "Stopped: at the limit" and ended["last"] == ["a line"]
