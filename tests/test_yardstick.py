"""The yardstick (``benchmarks/yardstick.py``): what it stores, what it leaves out, and what its table says."""
import csv
import io
import json
import math

import numpy as np
import pytest

from benchmarks import hunt, yardstick
from tests.test_drivers import haplotypes  # noqa: F401  a fixture

SEED = yardstick.SEEDS[0]


def score(r2):
    return {"r2": r2, "slope": 1.0}


def fit(r2, converged="yes", **more):
    return score(r2) | {"converged": converged, "seconds": 5.0, "never_tried": 0, "refusals": ["no certified start"] * (converged == "failed"), "log": {"rounds": "3", "sweeps": "40"}} | more


def study(setting, seed, ridge, ldpred2, **engines):
    others = {name: [score(0.0)] * 2 for name in hunt.RIVALS} | {"ridge": [score(value) for value in ridge], "ldpred2": [score(value) for value in ldpred2]}
    return {"setting": setting, "seed": seed, "genetic_variance": [0.1, 0.2]} | others | {"engines": engines}


def table(text):
    return list(csv.DictReader(io.StringIO(text), delimiter="\t"))


def test_the_table_counts_failures_as_nothing_and_stops_by_themselves(tmp_path):
    stopped = {"r2": 0.0, "slope": math.nan, "why": "Stopped: at the limit of 900 s", "log": {"rounds": "9", "sweeps": "800"}}
    studies = [
        study("middle", SEED, (0.5, 0.4), (0.3, 0.3), old=[fit(0.4), fit(0.0, "failed", slope=math.nan)], new=[fit(0.5), stopped]),
        study("middle", SEED + 1, (0.2, 0.2), (0.5, 0.1), old=[fit(0.3), stopped], new=[fit(0.2, "no"), fit(0.3)]),
    ]
    yardstick.keep_rivals(studies, tmp_path)
    yardstick.add(yardstick.fit_rows(studies, {"old": "a" * 10, "new": "b" * 10}, "a note"), tmp_path)
    made = yardstick.tables(tmp_path)
    best, = table(made["best.tsv"])
    assert (best["ridge"], best["ldpred2"], best["ridge_best"], best["ldpred2_best"]) == ("0.325", "0.3", "1", "1")
    old, all_old, new, all_new = table(made["summary.tsv"])
    assert (old["rival"], old["traits"], old["stopped"], old["failed"], old["note"]) == ("ridge", "4", "1", "1", "a note")
    assert float(old["loss"]) == pytest.approx(((0.1 + 0.4) / 2 - 0.1) / 2) and old["studies_lost"] == "1" and old["change"] == ""
    assert float(old["rival_r2"]) - float(old["r2"]) == pytest.approx(float(old["loss"]), abs=1e-4)
    gaps = {(row["version"], row["rival"], row["setting"]): row for row in table(made["gaps.tsv"])}
    assert len(gaps) == 2 * len(hunt.RIVALS) * 2 and gaps["old", "ridge", "middle"]["loss"] == old["loss"] == gaps["old", "ridge", "all hard"]["loss"]
    assert float(gaps["old", "ldpred2", "middle"]["loss"]) == pytest.approx(((-0.1 + 0.3) / 2 + 0.2) / 2) and gaps["old", "ldpred2", "middle"]["studies_lost"] == "2"
    assert float(new["change"]) == pytest.approx((0.1 - 0.1) / 2, abs=1e-9) and float(new["change_se"]) == pytest.approx(0.1)  # one trait of each study ended in both
    assert float(old["converged"]) == pytest.approx(2 / 3, abs=1e-4) and new["stopped"] == "1" and all_old["setting"] == all_new["setting"] == "all hard"
    assert all_new["loss"] == new["loss"] and all_new["change"] == new["change"]


def test_stored_scores_stand_only_beside_their_own_study(haplotypes, monkeypatch):  # noqa: F811
    monkeypatch.setattr(hunt, "rivals", lambda *_: pytest.fail("the other methods are stored"))
    small = hunt.MIDDLE | {"people": 1_000, "records": 500, "causal": 0.5}
    others = {name: [score(0.25)] * 2 for name in hunt.RIVALS} | {"genetic_variance": hunt.simulate(small, 3).genetic.var(axis=0).tolist()}
    row = hunt.one(small, 3, {}, 1, 60, False, others)
    assert row["ldpred2"] == others["ldpred2"] and np.allclose(row["genetic_variance"], others["genetic_variance"])
    with pytest.raises(SystemExit, match="not the one whose scores are stored"):
        hunt.one(small, 4, {}, 1, 60, False, others)


@pytest.mark.parametrize("fails", ["the first", "every other", "none"])
def test_a_run_without_a_single_result_is_an_error_and_its_folder_is_made(tmp_path, monkeypatch, fails) -> None:
    class Workers:
        def __init__(self, count, threads):
            self.asked = []

        def told(self, module, command, task):
            first, others = not self.asked, json.loads(task)["others"]
            self.asked.append(others)
            assert not first or others == {}, "the other methods' programs may be missing"
            yield {"status": 1, "last": ["no memory"]} if fails == ("the first" if first else "every other") else {name: [] for name in hunt.RIVALS} | {"engines": {}}

        def each(self, work, tasks):
            list(map(work, tasks))

    kept = []
    monkeypatch.setattr(hunt.side_by_side, "Workers", Workers)
    monkeypatch.setattr(yardstick, "unpacked", lambda commit, folder: commit)
    monkeypatch.setattr(yardstick, "keep", lambda studies, commits, note: kept.extend(studies))
    folder = tmp_path / "not" / "there"

    def run():
        yardstick.fit(folder, {"new": "a" * 10}, "", yardstick.EVERY[:2], [SEED], 1.0, 1, 1, 10)

    if fails == "none":
        run()
        assert [row["setting"] for row in kept] == list(yardstick.EVERY[:2])
    else:
        with pytest.raises(SystemExit, match={"the first": "compile", "every other": "none of 2 studies"}[fails]):
            run()
        assert not kept
    assert folder.is_dir()
