"""The yardstick (``benchmarks/yardstick.py``): what it stores, what it leaves out, and what its table says."""
import csv
import io
import math
import types

import numpy as np
import pytest

from benchmarks import drivers, hunt, yardstick
from benchmarks.summarize import table_text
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


def test_the_error_over_settings_is_that_of_independent_seeds():
    def line(**loss):
        return {"version": "", "commit": "", "note": "", "by_seed": {"loss": loss}}

    same = yardstick._over_all([line(a=0.1, b=0.3), line(a=0.2, b=0.4)])  # the settings go up and down together: two seeds say no more than in one setting
    assert same["loss"] == pytest.approx(0.25) and same["se"] == pytest.approx(yardstick._mean({"a": 0.1, "b": 0.3})[1])
    assert yardstick._over_all([line(a=0.1, b=0.3), line(a=0.4, b=0.2)])["se"] == pytest.approx(0, abs=1e-12)
    apart = yardstick._over_all([line(a=0.1, b=0.3), line(c=0.2, d=0.4)])
    assert apart["se"] == pytest.approx(0.1 / math.sqrt(2) * math.sqrt(4 / 3) / math.sqrt(2))  # 4/3 for the four seeds, where each setting by itself has 2/1


def test_a_setting_counts_as_real_by_both_numbers(tmp_path):
    studies = [study(setting, SEED + number, (0.5, 0.5), (0, 0), main=[fit(r2), fit(r2)]) for setting, r2 in (("middle", 0.4), ("one_size", 0.3), ("real_disease", 0.6), ("all_causal", 0.1)) for number in range(2)]
    yardstick.keep_rivals(studies, tmp_path)
    yardstick.add(yardstick.fit_rows(studies, {"main": "a" * 10}, ""), tmp_path)
    places = [{"setting": setting, "seed": SEED, "per_piece": value, "signal": 1.5, "strength": strength} for setting, value, strength in
              (("middle", 0.5, 0.4), ("one_size", 3.0, 0.4), ("real_disease", 0.1, 0.1), ("all_causal", 0.1, 2.0))]
    (tmp_path / "pieces.tsv").write_text(table_text(yardstick.PIECES, places))
    rows = {row["setting"]: row for row in table(yardstick.tables(tmp_path)["summary.tsv"])}
    assert [float(rows[name]["loss"]) for name in ("all hard", yardstick.WITHIN, yardstick.OUTSIDE)] == pytest.approx([0.7 / 3, 0.0, 0.3], abs=1e-4)
    assert (rows["one_size"]["per_piece"], rows["one_size"]["signal"], rows["one_size"]["strength"], rows[yardstick.WITHIN]["per_piece"]) == ("3", "1.5", "0.4", "")


def test_new_rows_join_the_old_ones_and_replace_their_own(tmp_path):
    first, again = study("one_size", SEED, (0.1, 0.1), (0.2, 0.2), main=[fit(0.1), fit(0.2)]), study("one_size", SEED, (0.9, 0.9), (0.9, 0.9), main=[fit(0.3), fit(0.4)])
    yardstick.keep_rivals([first], tmp_path)
    held = yardstick.stored(tmp_path)["one_size", SEED]
    assert held["genetic_variance"] == [0.1, 0.2] and [value["r2"] for value in held["ldpred2"]] == [0.2, 0.2]
    yardstick.add(yardstick.fit_rows([first], {"main": "a" * 10}, ""), tmp_path)
    yardstick.add(yardstick.fit_rows([again], {"main": "b" * 10}, ""), tmp_path)
    yardstick.add(yardstick.fit_rows([again], {"main": "a" * 10}, ""), tmp_path)
    assert [(row["commit"][0], row["r2"]) for row in table((tmp_path / "fits.tsv").read_text())] == [("a", "0.3"), ("a", "0.4"), ("b", "0.3"), ("b", "0.4")]


def test_the_pieces_are_the_blocks_of_equal_records():
    rng, people = np.random.default_rng(1), 4_000
    blocks = rng.binomial(2, 0.3, (20, people + drivers.TEST))
    genotypes = np.repeat(blocks, 5, axis=0).astype(np.uint8)  # 100 records in 20 blocks of five equal ones
    rare = np.zeros((7, genotypes.shape[1]), dtype=np.uint8)
    rare[:, 0] = 1  # not counted: below 1 %
    causal, variance = np.full(107, 0.2), np.where(np.arange(107) < 100, 1.0, 25 / 7)  # the uncounted ones explain a fifth
    study = types.SimpleNamespace(genotypes=np.vstack([genotypes, rare]), training=people, covariates=rng.standard_normal((genotypes.shape[1], 3)), causal=causal, variance=variance, spread=np.ones(107))
    found = yardstick.per_piece(study, {"heritability": 0.1, "cases": 0.0})
    assert found["counted"] == 100 and found["acting"] == pytest.approx(20) and found["signal"] == pytest.approx(people * 0.1 * 0.8 / 20) and found["pieces"] == pytest.approx(20, rel=0.02)
    assert found["per_piece"] == pytest.approx(1, rel=0.02) and found["strength"] == pytest.approx(people * 0.1 * 0.8 / 20, rel=0.02)
    few = yardstick.per_piece(study, {"heritability": 0.1, "cases": 0.5})
    assert few["strength"] == pytest.approx(found["strength"] * 2 / math.pi)  # half of them cases


def test_stored_scores_stand_only_beside_their_own_study(haplotypes, monkeypatch):  # noqa: F811
    monkeypatch.setattr(hunt, "rivals", lambda *_: pytest.fail("the other methods are stored"))
    small = hunt.MIDDLE | {"people": 1_000, "records": 500, "causal": 0.5}
    others = {name: [score(0.25)] * 2 for name in hunt.RIVALS} | {"genetic_variance": hunt.simulate(small, 3).genetic.var(axis=0).tolist()}
    row = hunt.one(small, 3, {}, 1, 60, False, others)
    assert row["ldpred2"] == others["ldpred2"] and np.allclose(row["genetic_variance"], others["genetic_variance"])
    with pytest.raises(SystemExit, match="not the one whose scores are stored"):
        hunt.one(small, 4, {}, 1, 60, False, others)


def test_a_yes_no_traits_slope_is_the_one_against_the_log_odds(tmp_path):
    """Its score is in log odds: against the true value on the liability, 1 isn't the right slope."""
    studies = [study("real_few_cases", SEED, (0.1, 0.1), (0.2, 0.2), new=[fit(0.3, slope=0.4, expected_slope=1.1, log_loss_saved=1e-4), fit(0.3, slope=0.4, expected_slope=1.1, log_loss_saved=-1e-4)])]
    yardstick.keep_rivals(studies, tmp_path)
    yardstick.add(yardstick.fit_rows(studies, {"new": "c" * 10}, ""), tmp_path)
    assert [row["log_loss_saved"] for row in table((tmp_path / "fits.tsv").read_text())] == ["0.0001", "-0.0001"]
    assert {float(row["slope"]) for row in table(yardstick.tables(tmp_path)["summary.tsv"]) if row["setting"] == "real_few_cases"} == {1.1}
