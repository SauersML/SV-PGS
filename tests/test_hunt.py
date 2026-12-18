"""The hunt for traits where the package loses (``benchmarks/hunt.py``): its studies, where it looks next, and its table."""
import contextlib
import gzip
import json
import pickle

import numpy as np
import pytest

from benchmarks import drivers, hunt
from sv_pgs.config import InputError
from tests.test_drivers import haplotypes  # noqa: F401  a fixture

SMALL = hunt.MIDDLE | {"people": 1_000, "records": 500, "causal": 0.5}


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


def test_a_failed_trait_has_its_reason_and_costs_no_other_and_a_stopped_one_has_no_score(haplotypes, tmp_path, monkeypatch, capsys):  # noqa: F811
    study = hunt.simulate(SMALL, 3)
    path = tmp_path / "study"
    path.write_bytes(pickle.dumps(study))

    def package(one, _hidden, keep, _law):
        trait = int(np.flatnonzero((study.traits == one.traits).all(axis=0))[0])
        keep.with_suffix(".log.gz").write_bytes(gzip.compress(b"a line"))
        if trait:
            raise InputError("Model cannot be scored: no certified start")
        return [{"r2": 0.5, "slope": 1.0, "converged": "yes", "seconds": 1.0}]

    monkeypatch.setattr(hunt.drivers, "package", package)
    monkeypatch.setattr(hunt.drivers, "at_most", lambda _seconds: contextlib.nullcontext())
    hunt.engine(path, 60)
    good, failed = json.loads(capsys.readouterr().out)
    assert good["r2"] == 0.5 and failed["converged"] == "failed" and failed["r2"] == 0 and "no certified start" in failed["refusals"][0] and failed["last"] == ["a line"] and hunt.scored(failed)

    def stopped(*_):
        (tmp_path / "kept.log.gz").write_bytes(gzip.compress(b"a line"))
        raise hunt.drivers.Stopped("at the limit")

    monkeypatch.setattr(hunt.drivers, "package", stopped)
    ended = hunt.fitted(hunt.alone(study, 0), tmp_path / "kept.npz", 60)
    assert not hunt.scored(ended) and ended["why"] == "Stopped: at the limit" and ended["last"] == ["a line"]


def test_a_score_that_points_the_wrong_way_is_judged_by_its_size():
    assert hunt.silent({"r2": -0.0004, "slope": -50.0}) and not hunt.silent({"r2": -0.04, "slope": -0.5})
    assert hunt.AIMS["share"]({"r2": 0.0}, {"r2": -0.02}) == -1.0
