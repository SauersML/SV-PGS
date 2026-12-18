"""The traits and the best possible scores of ``benchmarks/ancestry.py`` on a few random people, against a regression written out in full."""
from __future__ import annotations

import csv
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from benchmarks import ancestry
from benchmarks.summarize import table_text


@pytest.fixture
def study(tmp_path, monkeypatch):
    trained, tested, records = 120, 30, 25
    monkeypatch.setattr(ancestry, "TRAINED", trained)
    monkeypatch.setattr(ancestry, "COHORTS", {"mixed": (trained, None)})
    rng, everybody = np.random.default_rng(3), trained + tested
    group = rng.integers(0, 3, everybody)
    proportions = np.eye(5)[group]
    proportions[group == 2] = rng.dirichlet(np.ones(5), (group == 2).sum())
    codes = np.uint8(127) * rng.binomial(2, rng.uniform(0.1, 0.9, (records, 3))[:, group]).astype(np.uint8)
    dosages, training = codes / 127.0, np.arange(everybody) < trained
    known = {"group": group, "sex": rng.integers(0, 2, everybody), "age": rng.uniform(18, 80, everybody)}
    np.save(tmp_path / "codes.npy", codes)
    np.savez(tmp_path / "people.npz", proportions=proportions, **known)
    np.savez(tmp_path / "records.npz", mean=dosages[:, training].mean(axis=1), variance=dosages[:, training].var(axis=1))
    cohort = tmp_path / "mixed"
    cohort.mkdir()
    np.save(cohort / "codes.npy", codes)
    np.savez(cohort / "people.npz", covariates=np.column_stack([known["sex"], known["age"], proportions[:, :-1]]), training=training)
    np.savez(cohort / "populations.npz", group=group, names=np.array(["one", "two", "three"]), proportions=proportions, person=np.arange(everybody))
    ancestry.traits(tmp_path, [0, 1])
    return cohort


def test_the_exact_scores_are_those_of_a_regression_on_every_record_and_its_product_with_each_ancestry(study, tmp_path):
    ancestry.exact(study, [0, 1], tmp_path / "out")
    people, groups, traits = (dict(np.load(study / f"{name}.npz")) for name in ("people", "populations", "traits"))
    dosages, training = np.load(study / "codes.npy").T / 127.0, people["training"]
    dosages -= dosages[training].mean(axis=0)
    fixed = np.column_stack([np.ones(training.size), people["covariates"]])
    products = np.concatenate([dosages, *(share[:, None] * dosages for share in groups["proportions"].T)], axis=1)
    for heritability, (assumed, alike) in product(ancestry.HERITABILITIES, ancestry.ALIKE.items()):
        size = heritability / np.load(tmp_path / "records.npz")["variance"].sum()
        spread = np.sqrt(size * np.repeat([alike, *[1 - alike] * 5], dosages.shape[1]))
        design = np.concatenate([fixed, products * spread], axis=1)
        penalty = (1 - heritability) * np.diag(np.repeat([0.0, 1.0], [fixed.shape[1], products.shape[1]]))
        for kind, seed in product(ancestry.ALIKE, (0, 1)):
            name = f"infinitesimal_{kind}_h{heritability}_s{seed}"
            found = np.linalg.lstsq(design[training].T @ design[training] + penalty, design[training].T @ traits[name][training], rcond=None)[0]
            expected = (products * spread)[~training] @ found[fixed.shape[1]:]
            score = np.load(tmp_path / "out" / "mixed" / name / f"exact_{assumed}.npz")["genetic_mean"]
            np.testing.assert_allclose(score, expected, atol=1e-4 * expected.std())


def test_a_trait_with_the_same_effects_everywhere_is_the_sum_of_its_effects(study, tmp_path):
    traits, dosages = np.load(study / "traits.npz"), np.load(study / "codes.npy").T / 127.0
    records, proportions = np.load(tmp_path / "records.npz"), np.load(study / "populations.npz")["proportions"]
    effects = ancestry.draw_effects("infinitesimal", 1, records["mean"].size) * np.sqrt(0.05 / records["variance"].sum())
    centred = dosages - records["mean"]
    np.testing.assert_allclose(traits["genetic_infinitesimal_same_h0.05_s1"], centred @ effects[:, 0], atol=1e-6)
    own = np.sqrt(0.7) * effects[:, 0] + np.sqrt(0.3) * proportions @ effects[:, 1:].T
    np.testing.assert_allclose(traits["genetic_infinitesimal_differ_h0.05_s1"], np.sum(centred * own, axis=1), atol=1e-6)


def test_a_score_that_only_tells_the_populations_apart_has_no_accuracy_within_them(study, tmp_path):
    people, groups = np.load(study / "people.npz"), np.load(study / "populations.npz")
    test = ~people["training"]
    name = "sparse_same_h0.05_s0"
    folder = tmp_path / "out" / "mixed" / name
    folder.mkdir(parents=True)
    np.savez(folder / "ridge.npz", genetic_mean=groups["proportions"][test][:, 0].astype(float))
    (folder / "ridge.json").write_text("{}")
    rows = {row["scored"]: row for row in ancestry.rows([study], tmp_path / "out")}
    assert list(rows) == ["all", "one", "two", "three"]
    assert all(row["r2"] == 0 for row in rows.values())
    assert rows["all"]["trained"] == "mixed" and rows["all"]["people"] == 120


def test_a_summary_pairs_by_seed_counts_a_failed_fit_as_nothing_and_says_how_many_converged(tmp_path: Path) -> None:
    folder = tmp_path / "ancestry"
    folder.mkdir()
    (tmp_path / "contest_sizes").mkdir()
    (tmp_path / "contest_sizes" / "named.tsv").write_text(table_text(("scenario", "heritability", "method"), [{"scenario": "sparse", "heritability": "0.05", "method": "ldpred2"}]))
    rows = []
    for method, seed, r2 in (("svpgs", 0, 0.5), ("svpgs", 1, 0.7), ("ldpred2", 0, 0.4), ("ldpred2", 1, None), ("ridge", 0, 0.1), (ancestry.SEARCHED, 1, 0.6), ("own_effects", 0, 0.8)):
        row = {"trained": "mixed", "people": 30000, "variants": "all", "scenario": "sparse_differ", "heritability": "0.05", "seed": seed, "method": method, "scored": "all",
               "note": None if r2 else "failed: no reason", "converged": {0: "yes", 1: "no"}[seed] if method == "svpgs" else None}
        rows += [row | {"r2": r2}, *(row | {"scored": name, "r2": r2 and r2 / 2} for name in ancestry.SHARES)]
    (folder / "fits.tsv").write_text(table_text((*ancestry.COLUMNS, *ancestry.WITHIN), ancestry.wide(rows)))
    lines = {row["what"]: row for row in csv.DictReader(ancestry.tables(folder)["summary.tsv"].splitlines(), delimiter="\t")}
    ours = ancestry.SEARCHED
    assert set(lines) == {"svpgs", "ldpred2", "ridge", ours, "own_effects", "svpgs - ldpred2", f"svpgs - {ours}", f"{ours} - ldpred2", "own_effects - svpgs"}
    assert [(lines[name]["seeds"], float(lines[name]["r2"])) for name in (f"svpgs - {ours}", "own_effects - svpgs")] == [("1", 0.1), ("1", 0.3)]
    pair = lines["svpgs - ldpred2"]
    assert (pair["seeds"], pair["converged"], pair["failed"]) == ("2", "1", "1")
    assert [lines[name]["converged"] for name in ("svpgs", "ldpred2", "ridge")] == ["1", "", ""]
    np.testing.assert_allclose([float(pair[name]) for name in ("r2", "r2_se", "r2_EAS")], [0.4, 0.3, 0.2], rtol=1e-4)
