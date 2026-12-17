"""``benchmarks.yeast_strains``: how a structural variant is read, what is too rare, and that near copies of a strain stay together."""
import gzip
import io
import tarfile

import numpy as np
import pytest

pytest.importorskip("pandas")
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
