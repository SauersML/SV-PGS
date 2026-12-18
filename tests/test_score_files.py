"""The file of a published score, read for a store."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.config import InputError
from sv_pgs.finished import NOT_STATED
from sv_pgs.score_files import PublishedScore, read_score

SITES = (("chr1", 100, "A", "G"), ("chr1", 200, "C", "T"), ("chr1", 300, "G", "GAT"), ("chr2", 50, "T", "C"), ("chr2", 90, "A", "C"))
COLUMNS = ("chr_name", "chr_position", "effect_allele", "other_allele", "effect_weight")


def _sites(folder: Path) -> Path:
    path = folder / "sites.vcf.gz"
    with gzip.open(path, "wt", encoding="utf-8") as lines:
        lines.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        lines.writelines(f"{chromosome}\t{position}\t.\t{ref}\t{alt}\t.\t.\t.\n" for chromosome, position, ref, alt in SITES)
    return path


def _score(folder: Path, rows: list[tuple[object, ...]], columns: tuple[str, ...] = COLUMNS, facts: tuple[str, ...] = ("pgs_id=PGS000001", "genome_build=GRCh38"), build: str = "GRCh38", packed: bool = False) -> PublishedScore:
    text = "###PGS CATALOG SCORING FILE\n" + "".join(f"#{fact}\n" for fact in facts) + "\n".join("\t".join(map(str, row)) for row in (columns, *rows)) + "\n"
    path = folder / ("PGS000001.txt.gz" if packed else "PGS000001.txt")
    path.write_bytes(gzip.compress(text.encode()) if packed else text.encode())
    return read_score(path, _sites(folder), build)


@pytest.mark.parametrize("packed", [False, True])
def test_an_effect_is_that_of_the_allele_which_the_store_counts(tmp_path: Path, packed: bool) -> None:
    score = _score(tmp_path, [
        (2, 50, "C", "T", 0.4), (1, 100, "G", "A", 0.1), ("chr1", 200, "C", "T", 0.2), (1, 300, "GAT", "G", -0.3),
        (1, 101, "G", "A", 0.5), (2, 90, "G", "A", 0.6), ("X", 90, "C", "A", 0.7), (25, 90, "C", "A", 0.8),
    ], packed=packed)
    assert score.name == "PGS000001"
    assert score.rows.tolist() == [0, 1, 2, 3]
    np.testing.assert_allclose(score.effects, [0.1, -0.2, -0.3, 0.4])
    # Another place, another allele, and chromosomes that no store has.
    assert score.listed == 8
    assert score.carried == pytest.approx(0.30 / 2.04)
    said = score.said()
    assert said[0] == "PGS000001: 4 of its 8 variants are in the store, with 14% of the sum of its squared weights"
    assert "most of the score isn't in the store" in said[1]


def test_the_places_are_those_on_the_store_s_build(tmp_path: Path) -> None:
    columns, facts = (*COLUMNS, "hm_chr", "hm_pos"), ("genome_build=hg19", "HmPOS_build=GRCh38")
    rows = [(1, 200, "T", "C", 0.1, 1, 999), (1, 998, "T", "C", 0.2, 1, 200), (1, 997, "T", "C", 0.3, "", "")]
    assert _score(tmp_path, rows, columns, facts).effects.tolist() == [0.2]
    assert _score(tmp_path, rows, columns, facts, build="GRCh37").effects.tolist() == [0.1]


@pytest.mark.parametrize("facts", [("genome_build=GRCh37",), ("genome_build=NR",), ("# Original Genome Build = hg19",)])
def test_a_score_on_another_build_is_refused_with_the_file_that_fits(tmp_path: Path, facts: tuple[str, ...]) -> None:
    with pytest.raises(InputError, match=r"_hmPOS_GRCh38\.txt\.gz") as refused:
        _score(tmp_path, [(1, 100, "G", "A", 0.1)], facts=facts)
    # Only a file that states none can be somebody's own table.
    assert ("put the line #genome_build=GRCh38 at the top" in str(refused.value)) == (facts == ("genome_build=NR",))


def test_a_store_without_a_build_can_not_be_matched(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="into a new store with --build"):
        _score(tmp_path, [(1, 100, "G", "A", 0.1)], build=NOT_STATED)


def test_places_that_only_claim_to_be_on_the_build_are_refused(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="really on GRCh38"):
        _score(tmp_path, [(1, 100, "T", "G", 0.1), (1, 200, "A", "C", 0.1), (2, 50, "C", "T", 0.1)])


def test_association_results_are_no_score(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="has association results, not a score. Give a score that was made from them"):
        _score(tmp_path, [(1, 100, "G", "A", 0.1, 0.02, 1e-6)], ("chromosome", "base_pair_location", "effect_allele", "other_allele", "beta", "standard_error", "p_value"))


def test_weights_that_are_no_logarithms_are_refused(tmp_path: Path) -> None:
    facts = ("genome_build=GRCh38", "weight_type=OR")
    with pytest.raises(InputError, match="ratios"):
        _score(tmp_path, [(1, 100, "G", "A", 1.1), (1, 200, "T", "C", 0.9)], facts=facts)
    # One below zero can't be a ratio, so these are logarithms, whatever the file calls them.
    assert _score(tmp_path, [(1, 100, "G", "A", 0.1), (1, 200, "T", "C", -0.1)], facts=facts).rows.size == 2


def test_lines_that_say_too_little_are_left_out_and_counted(tmp_path: Path) -> None:
    score = _score(tmp_path, [
        (1, 100, "G", "A", 0.1, "False", ""), (1, 200, "T", "", 0.2, "False", "C"), (2, 50, "C", "", 0.3, "False", "A/T"), (2, 90, "C", "A", 0.4, "True", ""),
    ], (*COLUMNS, "is_dominant", "hm_inferOtherAllele"))
    assert score.rows.tolist() == [0, 1]
    assert (score.not_per_copy, score.without_other) == (1, 1)
    assert len(score.said()) == 4


def test_a_weight_that_is_no_number_is_told_with_its_line(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="line 5: the effect_weight 'high' isn't a number"):
        _score(tmp_path, [(1, 100, "G", "A", "high")])


def test_another_weight_is_another_file(tmp_path: Path) -> None:
    one, other = (_score(tmp_path, [(1, 100, "G", "A", weight)]).digest for weight in (0.1, 0.2))
    assert one != other
