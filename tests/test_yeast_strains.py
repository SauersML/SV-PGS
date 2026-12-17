"""``benchmarks.yeast_strains``: how a structural variant is read, what is too rare, and that near copies of a strain stay together."""
import gzip
import io
import json
import tarfile

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
from benchmarks import yeast_strains


def test_a_dosage_that_is_not_known_is_the_mean_and_a_rare_record_is_left_out():
    dosage, known = np.array([2, 0, 0, 1, 2]), np.array([True, True, True, True, False])
    assert yeast_strains.coded(dosage, known).tolist() == [254, 0, 0, 127, 95]
    assert yeast_strains.coded(np.r_[1, np.zeros(99)]) is None and yeast_strains.coded(np.r_[2, np.zeros(99)]) is not None


def test_the_structural_variants_of_the_strains_asked_for(tmp_path):
    lines = [
        "##fileformat=VCFv4.3", "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", "AAA", "AAB", "AAC"]),
        "\t".join(["chromosome1", "2", ".", "<INS>", "ATT", ".", "PASS", "END=2;SVLEN=872;SVTYPE=INS", "GT", "0|0", "1|1", "1|0"]),
        "\t".join(["chromosome4", "10", ".", "ACG", "<CONTR>", ".", "PASS", "END=70;SVLEN=60;SVTYPE=CONTR", "GT", "0|1", "0|0", "1|1"]),
        "\t".join(["chromosome5", "90", ".", ".", "<TRA>", ".", "PASS", "SVLEN=434422;SVTYPE=TRA", "GT", "0|1", "0|0", "0|0"]),
        "\t".join(["chromosome6", "10", ".", "ACG", "<DEL>", ".", "PASS", "END=70;SVLEN=60;SVTYPE=DEL", "GT", "0|0", "1|1", "0|0"]),
    ]
    text = gzip.compress("\n".join([*lines, ""]).encode())
    with tarfile.open(tmp_path / "calls.tar.gz", "w:gz") as archive:
        entry = tarfile.TarInfo("SVcalls/SV.1087Samples.vcf.gz")
        entry.size = len(text)
        archive.addfile(entry, io.BytesIO(text))
    fields, codes = zip(*yeast_strains.structural_variants(tmp_path / "calls.tar.gz", ["AAC", "AAA"]))  # nobody asked for has the last one
    assert fields == ((1, 2, 2, 1, 872, 872, True, "INS"), (4, 10, 70, 1, 60, -60, True, "DEL"), (5, 90, 90, 1, 1, 1, True, "BND"))
    assert np.array(codes).tolist() == [[127, 0], [254, 127], [0, 127]]


def test_the_copy_numbers_of_the_strains_asked_for(tmp_path):
    """Two genes, five strains, so two bytes for each record. The second gene's first allele is the smaller depth."""
    more = np.array([[1, 0, 0, 0, 1], [0, 1, 1, 0, 1]])
    pairs = np.where(more[..., None] == [[[1]], [[0]]], 0, 1).repeat(2, axis=2)  # 0 is twice the first allele
    packed = np.packbits(np.pad(pairs.reshape(2, -1), ((0, 0), (0, 6))), axis=1, bitorder="little")
    files = {"bim": b"1\tYX1_Cov0.75\t0\t8\t1\t2\n17\tYX2_Cov1.25\t0\t99\t2\t1\n", "fam": b"S0 S0 0 0 0 -9\nS1 S1 0 0 0 -9\nS2 S2 0 0 0 -9\nS3 S3 0 0 0 -9\nS4 1a 0 0 0 -9\n", "bed": bytes([108, 27, 1]) + packed.tobytes()}
    with tarfile.open(tmp_path / "calls.tar.gz", "w:gz") as archive:
        for ending, content in files.items():
            entry = tarfile.TarInfo(f"SVcalls/full1086.CNVs.MAC1.plink.{ending}")
            entry.size = len(content)
            archive.addfile(entry, io.BytesIO(content))
    fields, codes = zip(*yeast_strains.copy_numbers(tmp_path / "calls.tar.gz", ["S4_1a", "S0", "S1", "S3"]))
    assert fields == ((1, 8, 8, 1, 1, 1, True, "CNV"), (17, 99, 99, 1, 1, 1, True, "CNV"))
    assert np.array(codes).tolist() == (254 * more[:, [4, 0, 1, 3]]).tolist()


def test_a_missing_value_stays_missing():
    assert yeast_strains.normal_scores(np.array([3.0, np.nan, 1.0, 2.0])) == pytest.approx([0.9674, np.nan, -0.9674, 0], abs=1e-4, nan_ok=True)


def test_near_copies_are_held_out_together(tmp_path):
    """40 strains in pairs that hardly differ, and two pairs joined into one group."""
    strains = [f"S{number}" for number in range(40)]
    distances = np.full((40, 40), 0.9)
    for first in range(0, 40, 2):
        distances[first, first + 1] = distances[first + 1, first] = 0.01
    distances[1, 2] = distances[2, 1] = 0.05
    np.fill_diagonal(distances, 0)
    rows = ["\t".join(["STD", *strains]), *("\t".join([name, *map(str, row)]) for name, row in zip(strains, distances))]
    (tmp_path / "distances.tab.gz").write_bytes(gzip.compress("\n".join(rows).encode()))
    group = yeast_strains.related(tmp_path / "distances.tab.gz", strains)
    assert np.unique(group).size == 19 and np.unique(group[:4]).size == 1
    held_out = yeast_strains.fifths(group)
    assert all(np.unique(held_out[group == number]).size == 1 for number in group)
    assert np.ptp(np.bincount(held_out, minlength=5)) <= 4  # the largest group


def test_the_components_find_two_peoples():
    rng = np.random.default_rng(0)
    side = np.repeat([0, 1], 30)
    codes = (rng.binomial(2, np.where(side, 0.8, 0.2), (500, 60)) * 127).astype(np.uint8)
    first = yeast_strains.components(codes)[:, -1]
    assert abs(np.corrcoef(first, side)[0, 1]) > 0.98 and first.std() == pytest.approx(1, abs=0.05)


def test_the_fits_are_read_and_a_known_gain_is_found(tmp_path):
    """Four traits in 100 strains, 20 in each fifth. The structural part is in the score only with structural variants, and only the first trait has one."""
    rng = np.random.default_rng(4)
    names = ["SC4NQO1ugml_24h", "SC4NQO2ugml_24h", "YPDCHX1_48h", "YPSORBITOL_40h"]
    out = tmp_path / "results"
    out.mkdir()
    for fifth in range(5):
        genetic, large = rng.standard_normal((4, 100)), rng.standard_normal(100)
        traits = {name: genetic[number] + 0.3 * rng.standard_normal(100) + (large if number == 0 else 0) for number, name in enumerate(names)}
        for ending in ("", ".no_svs"):
            cohort = tmp_path / "cohorts" / f"fifth_{fifth}{ending}"
            cohort.mkdir(parents=True)
            np.save(cohort / "codes.npy", np.zeros((3, 100), dtype=np.uint8))
            np.save(cohort / "group.npy", np.arange(100) // 2)
            np.savez(cohort / "people.npz", training=np.arange(100) < 80, covariates=rng.standard_normal((100, 1)))
            np.savez(cohort / "traits.npz", **traits)
            np.savez(cohort / "known.npz", **{name: np.arange(100) != 90 for name in names})
            for number, name in enumerate(names):
                for method in ("svpgs", "ridge"):
                    target = tmp_path / "fits" / cohort.name / name
                    target.mkdir(parents=True, exist_ok=True)
                    np.savez(target / f"{method}.npz", genetic_mean=(genetic[number] + (large if number == 0 and not ending else 0))[80:])
                    (target / f"{method}.json").write_text(json.dumps({"commit": "0" * 40, "seconds": 1.0, "peak_gb": 1.0, "converged": True, "cores": 1, "python": "3.12", "processor": "any"}))
    yeast_strains.read(tmp_path / "cohorts", tmp_path / "fits", out)
    (out / "predicted.tsv").write_text("quantity\texpected\tlow\thigh\nSV-PGS: gain from SVs, mean over traits\t0.1\t0\t0.2\n")
    made = {name: pd.read_csv(io.StringIO(text), sep="\t") for name, text in yeast_strains.tables(out).items()}
    traits = made["traits.tsv"].set_index(["method", "trait"])
    assert len(pd.read_csv(out / "fits.tsv", sep="\t")) == 5 * 4 * 2 * 2
    assert traits.loc[("svpgs", names[0]), "gain"] > 0.3 and traits.loc[("svpgs", names[0]), "sure"] == "yes" and (traits.loc["ridge"]["gain"][names[1:]] == 0).all()
    summary = made["summary.tsv"].set_index("quantity")
    assert summary.loc["SV-PGS: share of the traits with a sure gain", "value"] == 0.25 and summary.loc["SV-PGS: gain from SVs, mean over traits", "predicted"] == 0.1
    assert yeast_strains.medium("YPDCHX05_48h") == yeast_strains.medium("SCCHX025ugml_24h") == "chx" and yeast_strains.medium("SC4NQO1ugml_24h") == "4"
