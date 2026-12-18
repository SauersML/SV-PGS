"""``benchmarks.run``: every fit that is asked for gets its rows, also one that fails or takes its program down. This file is the experiment."""
import os
import sys

import numpy as np
import pytest

from benchmarks import run, side_by_side, summarize
from benchmarks.studies import Study

METHODS = ("ridge",)


def settings(text):
    return text.split(",")


def study(setting, seed, _data):
    if setting == "crash":
        os.abort()
    rng, records, people = np.random.default_rng(seed), 40, 400
    genotypes = rng.binomial(2, 0.3, (records, people)).astype(np.uint8)
    effects = 0.2 * rng.normal(size=(2, records))
    genetic = (effects @ genotypes).T
    traits = (genetic - genetic.mean(axis=0) + rng.normal(size=genetic.shape) > 0).astype(float)
    return Study(
        codes=127 * genotypes, genotypes=genotypes, records={"kind": np.zeros(records, dtype=np.int64)}, covariates=rng.normal(size=(people, 1)), training=300, traits=traits, genetic=genetic,
        risk=np.full(traits.shape, 0.5), causal=np.ones(records), variance=np.full(records, 0.04), spread=genotypes.var(axis=1), noise=1.0, effects=effects,
    )


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="only Linux gives a program its processors")
def test_every_fit_has_its_rows_and_the_same_command_makes_only_what_is_missing(tmp_path, monkeypatch):
    def ended(*more):
        monkeypatch.setattr(sys, "argv", ["run", "tests.test_run", "--settings", "yes_no,crash", "--threads", "1", "--out", str(tmp_path), *more])
        run.main()
        return side_by_side.read(tmp_path / run.LINES)

    first = ended()
    assert ended() == first and len(first) == 2
    assert ended("--methods", "ridge", "true_law")[:2] == first
    rows = {(row["scenario"], row["method"], row["seed"]): row for row in summarize.read_table(tmp_path / "fits.tsv", run.FITS)}
    assert set(rows) == {("yes_no", method, seed) for method in ("ridge", "true_law") for seed in ("0:0", "0:1")} | {("crash", method, "0") for method in ("ridge", "true_law")}
    assert all(float(rows["yes_no", "ridge", seed]["r2"]) > 0.3 for seed in ("0:0", "0:1"))
    assert "only a measured trait" in rows["yes_no", "true_law", "0:1"]["note"] and rows["crash", "ridge", "0"]["note"].startswith("its program ended with status")
    means = {(row["scenario"], row["what"]): row for row in summarize.summary_rows(tmp_path) if row["measure"] == "r2"}
    assert means["yes_no", "ridge"]["seeds"] == 2 and means["crash", "ridge"]["left_out"] == 1


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="only Linux gives a program its processors")
def test_an_experiment_can_bring_methods_studies_and_tables_of_its_own(tmp_path, monkeypatch):
    def ran(*methods):
        monkeypatch.setattr(sys, "argv", ["run", "tests.own_methods", "--settings", "some", "--seeds", "3", "--threads", "1", "--out", str(tmp_path), *methods])
        run.main()

    ran()
    fits = {(row["method"], row["seed"]): row for row in summarize.read_table(tmp_path / "fits.tsv", (*run.FITS, "apart"))}
    assert set(fits) == {(method, seed) for method in ("close", "broken", "gone") for seed in ("3:0", "3:1")}
    assert [fits["close", seed]["apart"] for seed in ("3:0", "3:1")] == ["4", "5"] and fits["broken", "3:1"]["note"] == "ArithmeticError: no number"
    assert fits["gone", "3:0"]["note"].startswith("its program ended with status")  # it comes first, and the others are fitted all the same
    parts = summarize.read_table(tmp_path / "parts.tsv", ("scenario", "seed", "method", "part", "found"))
    assert [(row["seed"], row["part"], row["found"]) for row in parts] == [("3:0", "1", "4"), ("3:0", "2", "8"), ("3:1", "1", "5"), ("3:1", "2", "10")]
    with pytest.raises(SystemExit):
        ran("--methods", "ridge")
