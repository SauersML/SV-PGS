"""The smallest fits, each with all that the studies read from it: the first look at a version, a minute once the loops are compiled.

How good a score is, others judge. Here every road has to end in one, so a wrong shape, name or number anywhere on it shows at once.
"""
import dataclasses

import numpy as np
import pytest

from benchmarks import correctness, drivers, failures
from sv_pgs import fit_model
from sv_pgs.dosage_store import DosageStore
from sv_pgs.fit_model import DRAW_COUNT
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
    with np.load(tmp_path / "kept.npz") as kept:
        assert kept["trait0_effects"].shape == (kept["trait0_store_rows"].size, DRAW_COUNT) == (kept["trait0_mean"].size, DRAW_COUNT)
    if cases:
        assert np.isfinite(float(line["best_other"]))


def test_a_failed_trait_costs_the_other_one_nothing(haplotypes, monkeypatch):  # noqa: F811
    study, fit = drivers.simulate(drivers.setting(0) | {"records": 200, "people": 300, "traits": 2, "cases": 0.0, "heritability": 0.3}, 1), fit_model.fit
    _, whole = drivers.package(study, False)
    monkeypatch.setattr(fit_model, "fit", lambda request: dataclasses.replace(fit(request), refusals=("model 0: the fit failed: no start",)))
    failed, other = drivers.package(study, False)
    assert (failed["r2"], failed["converged"], failed["refusals"]) == (0, "failed", ("model 0: the fit failed: no start",))
    assert other["r2"] == pytest.approx(whole["r2"], rel=1e-6) and other["r2"] > 0


def attempted(folder, seed, kinds, people, records, causal, lacking=0):
    """The rows of one fit. The first ``lacking`` people have no value of the second trait."""
    rng, rows = np.random.default_rng(seed), people + failures.SCORED
    training = np.repeat((np.arange(rows) < people)[:, None], len(kinds), axis=1)
    training[:lacking, 1] = False
    data = failures.Data(
        rng=rng, people=people, dosage=failures.linked_dosages(rng, rows, records), covariates=rng.normal(size=(rows, 1)), genetic=np.empty(0), targets=np.empty(0),
        kinds=kinds, training=training, heritability=0.5, causal=causal,
    )
    genetic, values = zip(*(failures.trait(data, "quantitative") for _ in kinds))
    data.genetic, data.targets = np.column_stack(genetic), np.column_stack([failures.with_cases(data, value, people // 2) if kind == "binary" else value for kind, value in zip(kinds, values)])
    write_store(folder / "store", [{"chr22": data.dosage.T}])
    found = failures.attempt(data, DosageStore.open(folder / "store"), cpu_budget(data.memory), folder / "work")
    assert [row["outcome"] for row in found] == ["score"] * len(kinds), [row["note"] for row in found]
    return found


def test_both_kinds_of_traits_get_their_rows_beside_ridge_regression(tmp_path):
    assert all(0 <= row["r2"] <= 1 for row in attempted(tmp_path, 1, ["quantitative", "binary"], 200, 100, 5))


@pytest.mark.parametrize("records", [800, 2500])
def test_a_trait_that_some_people_lack_is_predicted_as_well_as_it_can_be(tmp_path, records):
    """In real fits a block has thousands of records, so it is several pieces with borders that move, and a trait that some people lack has tables of its own. Where those are wrong
    a fit can end in a score all the same, so here the true effects say how good it has to be."""
    found = attempted(tmp_path, 1, ["quantitative", "quantitative", "binary"], 600, records, 8, lacking=200)
    print("KNOWN", records, *(f"{row['r2']:.4f}" for row in found))  # for whoever compares two versions
    assert all(row["r2"] > least for row, least in zip(found, (0.9, 0.9, 0.6))), [row["r2"] for row in found]


def test_the_study_of_the_priors_gets_its_score():
    found = correctness.by_the_package(correctness.drawn(correctness.SETTINGS["strong_ld_0.05_causal_h0.2"], 1000), "full")
    assert 0 <= found["r2"] <= 1, found["note"]
