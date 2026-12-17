"""The smallest fits, each with all that the studies read from it: the first look at a version, a minute once the loops are compiled.

How good a score is, others judge. Here every road has to end in one, so a wrong shape, name or number anywhere on it shows at once.
"""
import numpy as np
import pytest

from benchmarks import correctness, drivers, failures
from sv_pgs.dosage_store import DosageStore
from tests.budgets import cpu_budget
from tests.stores import write_store
from tests.test_drivers import haplotypes  # noqa: F401  a fixture

SECONDS = 300
"""A fit's limit: compiling takes most of it, and only the first fit does that."""


@pytest.fixture(autouse=True)
def limit():
    with drivers.at_most(SECONDS):
        yield


@pytest.mark.parametrize("cases", [0.0, 0.5])
def test_a_trait_gets_its_line_in_the_studies(haplotypes, tmp_path, cases):  # noqa: F811
    study = drivers.simulate(drivers.setting(0) | {"records": 200, "people": 300, "traits": 1, "cases": cases, "heritability": 0.3}, 1)
    line, = drivers.package(study, False, tmp_path / "kept.npz")
    assert line["converged"] in ("yes", "no") and 0 <= line["r2"] <= 1
    if cases:
        with np.load(tmp_path / "kept.npz") as kept:
            assert kept["trait0_log_density"].shape[1] == kept["trait0_nodes"].size and kept["trait0_log_scale"].size == kept["trait0_store_rows"].size
        assert np.isfinite(float(line["best_other"]))


def test_both_kinds_of_traits_get_their_rows_beside_ridge_regression(tmp_path):
    kinds, people = ["quantitative", "binary"], 200
    rng, rows = np.random.default_rng(1), people + failures.SCORED
    data = failures.Data(
        rng=rng, people=people, dosage=failures.linked_dosages(rng, rows, 100), covariates=rng.normal(size=(rows, 1)), genetic=np.empty(0), targets=np.empty(0),
        kinds=kinds, training=np.repeat((np.arange(rows) < people)[:, None], len(kinds), axis=1), heritability=0.5, causal=5,
    )
    data.genetic, data.targets = (np.column_stack(part) for part in zip(*(failures.trait(data, kind) for kind in kinds)))
    write_store(tmp_path / "store", [{"chr22": data.dosage.T}])
    found = failures.attempt(data, DosageStore.open(tmp_path / "store"), cpu_budget(data.memory), tmp_path / "work")
    assert [row["outcome"] for row in found] == ["score", "score"], [row["note"] for row in found]
    assert all(0 <= row["r2"] <= 1 for row in found)


def test_the_study_of_the_priors_gets_its_score():
    found = correctness.by_the_package(correctness.drawn(correctness.SETTINGS["strong_ld_0.05_causal_h0.2"], 1000), "full")
    assert 0 <= found["r2"] <= 1, found["note"]
