"""``benchmarks.yeast_crosses``: how the crosses' files are read, and what its ridge regression gives and promises."""
import gzip
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
from benchmarks import methods, yeast_crosses
from sv_pgs.dosage_store import CODES_PER_DOSAGE

NAMES = ["chrI_100_A_T", "chrI_200_AC_A,*", "chrI_300_G_C,T", "chrI_1300_NA_DEL"]


def test_a_chromosome_has_a_record_for_each_alternative_that_somebody_carries(tmp_path):
    """Every cross has two offspring with the first parent's stretch everywhere, one with the other's, and one that changes
    in the last gap. Only the first cross's parents differ at the site with three alleles, and there the others have the third."""
    cross = np.repeat(np.arange(16), 4)
    alleles = np.tile([[0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 1]], (16, 1))
    written = 2 * alleles - 1
    written[4:, 2] = 0
    archive = tmp_path / "crosses.zip"
    offspring = [f"cross{number}" for number in range(cross.size)]
    lines = ["\t".join(["", *NAMES]), *("\t".join([name, *map(str, row)]) for name, row in zip(offspring, written))]
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("in/joint_biallelic_coding_chrI.tsv.gz", gzip.compress("\n".join([*lines, ""]).encode()))
    sites = {name: (np.full(16, 2 if name == NAMES[2] else 0, dtype=np.int8), (400, -399, "DEL") if name == NAMES[3] else None) for name in NAMES}
    found = yeast_crosses.chromosome((archive, "chrI", sites, offspring, cross, tmp_path))
    codes = np.load(tmp_path / "chrI.npy")
    assert found["pos"].tolist() == [100, 200, 300, 300, 1300] and found["len_change"].tolist() == [0, -1, 0, 0, -399] and found["end"].tolist() == [100, 201, 300, 300, 1700]
    assert found["symbolic"].tolist() == [False] * 4 + [True] and found["svtype"].tolist() == [""] * 4 + ["DEL"]
    assert np.array_equal(codes[0], alleles[:, 0] * 254) and codes[2].nonzero()[0].tolist() == [2] and codes[3].nonzero()[0].tolist() == list(range(4, 64))
    assert found["cm"] == pytest.approx([0, 25 / 12, 50 / 12, 50 / 12, 25])  # a quarter changes on the way from the first site to the last


def test_ridge_is_the_contests_and_reaches_what_it_promises(tmp_path):
    """Three crosses in the training and one held out. The outcomes come from a few large effects, which the promise allows."""
    rng = np.random.default_rng(3)
    cross = np.repeat(np.arange(4), 150)
    codes = (rng.random((400, 600)) < rng.random((400, 1))).astype(np.uint8) * np.uint8(2 * CODES_PER_DOSAGE)
    training, covariates = cross < 3, (cross[:, None] == [1, 2]).astype(float)
    outcomes = {}
    for number in range(150):
        genetic = rng.standard_normal(20) @ codes[rng.choice(400, 20, replace=False)].astype(float)
        outcomes[f"trait{number}"] = yeast_crosses.within(cross, genetic / genetic.std() + rng.standard_normal(600))
    np.save(tmp_path / "codes.npy", codes)
    np.save(tmp_path / "cross.npy", cross)
    np.savez(tmp_path / "people.npz", training=training, covariates=covariates)
    np.savez(tmp_path / "traits.npz", **outcomes)
    promised = yeast_crosses.ridge(tmp_path, tmp_path / "fits", cross[~training])
    reached = []
    for trait, outcome in outcomes.items():
        score = np.load(tmp_path / "fits" / tmp_path.name / trait / "ridge.npz")["genetic_mean"]
        reached.append(np.corrcoef(score, outcome[~training])[0, 1] ** 2)
    yeast_crosses.ridge(tmp_path, tmp_path / "fits", cross[~training], standardized=True)
    varied = codes[codes[:, training].std(axis=1) > 0]  # a record that is the same in everybody has no standard deviation to go by
    assert 0 < varied.shape[0] < codes.shape[0]
    for standardized, name in ((False, "ridge"), (True, "ridge_standardized")):
        score = np.load(tmp_path / "fits" / tmp_path.name / trait / f"{name}.npz")["genetic_mean"]
        means, effects = methods.ridge(varied[:, training], covariates[training], outcomes[trait][training], standardized=standardized)
        known = effects @ (varied[:, ~training] / CODES_PER_DOSAGE - means[:, None])
        assert score == pytest.approx(known - known.mean(), abs=1e-3 * known.std())
    assert np.mean([row["expected"] for row in promised]) == pytest.approx(np.mean(reached), abs=0.02) and np.mean(reached) > 0.05


def test_tables_of_some_traits_count_those_alone(tmp_path: Path) -> None:
    fits = [{"scored": "strains", "scenario": trait, "method": method, "r2": 0.3, "slope": 1.0, "seconds": 5.0} for trait, method in (("a", "ridge"), ("b", "ridge"), ("b", "svpgs"))]
    shares = [{"cohort": "strains", "trait": "a", "cross": "A", "ridge": 0.9, "svpgs": np.nan, "authors": 0.2}]
    shares += [{"cohort": "strains", "trait": "b", "cross": cross, "ridge": 0.3, "svpgs": 0.3 + gain, "authors": 0.2} for cross, gain in (("A", 0.01), ("B", 0.03))]
    expected = [{"cohort": cohort, "trait": trait, "heritability": 0.5, "expected": 0.3} for cohort in ("strains", "crosses_0") for trait in ("a", "b")]
    predicted = [{"quantity": f"{split}: SV-PGS less ridge, share explained", "expected": 0.015, "low": 0.0, "high": 0.03} for split in ("strains", "crosses")]
    for name, rows in (("fits", fits), ("crosses", shares), ("expected", expected), ("predicted", predicted)):
        pd.DataFrame(rows).to_csv(tmp_path / f"{name}.tsv", sep="\t", index=False)
    summary = pd.read_csv(io.StringIO(yeast_crosses.tables(tmp_path)["summary.tsv"]), sep="\t").set_index("quantity")
    assert summary.loc["strains: SV-PGS less ridge, share explained", "value"] == pytest.approx(0.02)
    assert summary.loc["strains: traits for which SV-PGS explains more than ridge, of 1", "value"] == 1
    assert np.isnan(summary.loc["crosses: SV-PGS less ridge, share explained", "value"])


def test_ridge_in_each_cross_is_that_crosss_own(tmp_path):
    rng = np.random.default_rng(5)
    cross, training = np.tile(np.repeat(np.arange(2), 60), 2), np.arange(240) < 120
    codes = (rng.random((300, 240)) < rng.random((300, 1))).astype(np.uint8) * np.uint8(2 * CODES_PER_DOSAGE)
    outcome = rng.standard_normal(300) @ codes.astype(float) / 1e3 + rng.standard_normal(240)
    for name, values in (("codes", codes), ("cross", cross)):
        np.save(tmp_path / f"{name}.npy", values)
    np.savez(tmp_path / "people.npz", training=training)
    np.savez(tmp_path / "traits.npz", growth=outcome)
    yeast_crosses.ridge_in_crosses(tmp_path, tmp_path / "fits", cross[~training])
    score = np.load(tmp_path / "fits" / tmp_path.name / "growth" / "ridge_in_crosses.npz")["genetic_mean"]
    for number in range(2):
        learned, scored = training & (cross == number), ~training & (cross == number)
        means, effects = methods.ridge(codes[:, learned], np.zeros((60, 0)), outcome[learned], standardized=False)
        known = effects @ (codes[:, scored] / CODES_PER_DOSAGE - means[:, None])
        assert score[cross[~training] == number] == pytest.approx(known, abs=1e-3 * known.std())
