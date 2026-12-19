"""The file of a published score, read for a store."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.config import InputError
from sv_pgs.finished import NOT_STATED
from sv_pgs.score_files import PublishedScore, read_score

SITES = (("chr1", 100, "A", "G"), ("chr1", 200, "C", "T"), ("chr1", 300, "G", "GAT"), ("chr2", 50, "T", "C"), ("chr2", 90, "A", "C"), ("chr2", 120, "A", "T"), ("chr2", 150, "A", "C"), ("chr2", 150, "A", "G"), ("chrX", 1_000_000, "A", "G"), ("chrX", 5_000_000, "A", "G"))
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
        (1, 101, "G", "A", 0.5), (2, 90, "G", "A", 0.6), ("Y", 90, "C", "A", 0.7), ("MT", 90, "C", "A", 0.8),
    ], packed=packed)
    assert score.name == "PGS000001"
    assert score.rows.tolist() == [0, 1, 2, 3]
    np.testing.assert_allclose(score.effects, [0.1, -0.2, -0.3, 0.4])
    # Another place, another allele, and chromosomes that no store has.
    assert score.listed == 8
    assert score.carried == pytest.approx(0.30 / 2.04)
    said = score.said()
    assert said[0] == "PGS000001: in the store are 4 of its 8 variants, with 14% of the sum of its squared weights"
    assert "lines left out because they have no place on chromosomes 1 to 22" in said[1] and said[1].endswith(": 2")
    # .25 and .36 of 2.04 aren't there, .49 and .64 are on the other chromosomes: imputing wouldn't bring most of it.
    assert said[2].endswith("29% is in variants that the store lacks, and 55% in lines left out")


@pytest.mark.parametrize("name", ["X", "chrX", 23])
def test_x_is_found_by_each_of_its_names_and_where_a_man_has_one_copy_that_is_said(tmp_path: Path, name: str | int) -> None:
    score = _score(tmp_path, [(name, 5_000_000, "A", "G", 0.4), (1, 100, "G", "A", 0.2), (name, 1_000_000, "G", "A", 0.4), (name, 5_000_001, "G", "A", 0.1)])
    assert score.rows.tolist() == [0, len(SITES) - 2, len(SITES) - 1]
    np.testing.assert_allclose(score.effects, [0.2, 0.4, -0.4])
    # The one at 1,000,000 is in the end that Y shares. .16 of .37 is on the other.
    assert score.said()[1].startswith("PGS000001: 1 of these variants, with 43% of the sum of its squared weights, are on chromosome X")
    assert len(_score(tmp_path, [(name, 1_000_000, "G", "A", 0.4)]).said()) == 1


def test_imputing_is_advised_where_the_store_lacks_most_of_what_is_missing(tmp_path: Path) -> None:
    score = _score(tmp_path, [(1, 100, "G", "A", 0.1), (1, 101, "G", "A", 0.2), (1, 102, "G", "A", 0.2)])
    assert score.said()[-1].endswith("Imputing the genotypes first, on a public panel, brings most small variants back")


def test_all_of_a_score_is_all_of_it(tmp_path: Path) -> None:
    # Added in this order and in the store's, the squares of these differ in their last digit.
    weights = [0.1, 0.2, 0.7, 0.9, 0.3]
    score = _score(tmp_path, [(*place, weight) for place, weight in zip([(2, 90, "C", "A"), (1, 200, "T", "C"), (2, 50, "C", "T"), (1, 100, "G", "A"), (1, 300, "GAT", "G")], weights, strict=True)])
    assert score.carried == 1.0
    assert score.said() == ["PGS000001: in the store are 5 of its 5 variants, with 100% of the sum of its squared weights"]


def test_the_places_are_those_on_the_store_s_build(tmp_path: Path) -> None:
    columns, facts = (*COLUMNS, "hm_chr", "hm_pos"), ("genome_build=hg19", "HmPOS_build=GRCh38")
    rows = [(1, 200, "T", "C", 0.1, 1, 999), (1, 998, "T", "C", 0.2, 1, 200), (1, 997, "T", "C", 0.3, "", "")]
    assert _score(tmp_path, rows, columns, facts).effects.tolist() == [0.2]
    assert _score(tmp_path, rows, columns, facts, build="GRCh37").effects.tolist() == [0.1]


@pytest.mark.parametrize("facts", [("genome_build=GRCh37",), ("genome_build=NR",), ("# Original Genome Build = hg19",)])
def test_a_score_on_another_build_is_refused_with_the_file_that_fits(tmp_path: Path, facts: tuple[str, ...]) -> None:
    with pytest.raises(InputError, match=r"_hmPOS_GRCh38\.txt\.gz") as refused:
        _score(tmp_path, [(1, 100, "G", "A", 0.1)], facts=facts)
    # Only a file that states none and has no number of the Catalog can be somebody's own table.
    assert ("the line #genome_build=GRCh38 at the top" in str(refused.value)) == (facts == ("genome_build=NR",))


@pytest.mark.parametrize("columns", [("rsID", "effect_allele", "effect_weight"), ("rsID", "chr_name", "effect_allele", "effect_weight")])
@pytest.mark.parametrize("catalog", [False, True])
def test_a_score_without_positions_is_told_so(tmp_path: Path, columns: tuple[str, ...], catalog: bool) -> None:
    facts = ("genome_build=GRCh38", *(["pgs_id=PGS000041"] if catalog else []))
    with pytest.raises(InputError, match="variants aren't found by their rs numbers.*_hmPOS_GRCh38") as refused:
        _score(tmp_path, [("rs1", *([1] if "chr_name" in columns else []), "G", 0.1)], columns, facts)
    assert ("A table of your own" in str(refused.value)) != catalog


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
        (1, 100, "G", "A", 0.1, "False", ""), (1, 300, "GAT", "", 0.2, "False", "G"), (1, 300, "GA", "", 0.3, "False", "G/GAT"), (2, 90, "C", "A", 0.4, "True", ""),
        ("", "", "C", "", 0.5, "False", ""), ("14_GL000009v2_random", 7, "C", "T", 0.6, "False", ""), (6, 32_600_000, "HLA-DR3/X", "", 0.7, "False", ""),
    ], (*COLUMNS, "is_dominant", "hm_inferOtherAllele"))
    assert score.rows.tolist() == [0, 2]
    assert (score.not_per_copy, score.without_other, score.without_place, score.either_strand) == (1, 1, 3, 0)
    assert len(score.said()) == 5


@pytest.mark.parametrize("inferred", ["", "NA", "A/C/G/T"])
def test_the_store_tells_an_other_allele_that_the_file_does_not(tmp_path: Path, inferred: str) -> None:
    score = _score(tmp_path, [
        (1, 100, "G", 0.1, inferred), (1, 200, "C", 0.2, inferred), (2, 50, "G", 0.3, inferred), (2, 90, "T", 0.4, inferred),
        # The first could be beside C or G. The second is in A/G as it is and in A/C on the other strand. The store has nothing for the third.
        (2, 150, "A", 0.5, inferred), (2, 150, "G", 0.6, inferred), (2, 160, "A", 0.7, inferred),
    ], ("chr_name", "chr_position", "effect_allele", "effect_weight", "hm_inferOtherAllele"))
    assert score.rows.tolist() == [0, 1, 3, 4]
    # The third and the fourth name the other strand: G there is C here, and T is A.
    np.testing.assert_allclose(score.effects, [0.1, -0.2, 0.3, -0.4])
    assert (score.without_other, score.other_strand) == (2, 0.5)
    assert (score.absent, score.left_out) == (pytest.approx(0.49 / 1.40), pytest.approx(0.61 / 1.40))


@pytest.mark.parametrize(("turned", "counts"), [(0, 1.0), (1, 0.6), (2, 0.2), (4, -0.6)])
def test_a_variant_that_does_not_show_its_strand_counts_for_what_is_to_be_expected(tmp_path: Path, turned: int, counts: float) -> None:
    ways = [((1, 100, "G", "A"), (1, 100, "C", "T")), ((1, 200, "T", "C"), (1, 200, "A", "G")), ((2, 50, "C", "T"), (2, 50, "G", "A")), ((2, 90, "C", "A"), (2, 90, "G", "T"))]
    score = _score(tmp_path, [(*way[number < turned], 0.1) for number, way in enumerate(ways)] + [(2, 120, "T", "A", 0.8)])
    assert score.other_strand == turned / 4
    # With one more as the file writes it, the chance is a fifth for each that is turned.
    np.testing.assert_allclose(score.effects, [0.1] * 4 + [0.8 * counts])
    assert [line.endswith("% of its weight" + ", turned round" * (counts < 0.0)) for line in score.said() if "name the other strand" in line] == [True] * (turned > 0)


def test_a_single_variant_on_the_other_strand_does_not_turn_those_that_do_not_show_it(tmp_path: Path) -> None:
    score = _score(tmp_path, [(1, 100, "C", "T", 0.1), (2, 120, "T", "A", 0.8)])
    assert (score.rows.tolist(), score.other_strand, score.either_counts) == ([0], 1.0, 0.0)
    assert any(line.endswith("with A and T or C and G (1 of them), a variant counts for 0% of its weight") for line in score.said())


def test_a_weight_that_is_no_number_is_told_with_its_line(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="line 5: the effect_weight 'high' isn't a number"):
        _score(tmp_path, [(1, 100, "G", "A", "high")])


def test_another_weight_is_another_file(tmp_path: Path) -> None:
    one, other = (_score(tmp_path, [(1, 100, "G", "A", weight)]).digest for weight in (0.1, 0.2))
    assert one != other
