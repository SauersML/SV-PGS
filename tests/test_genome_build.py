"""A file's genome build is read from its positions (``sv_pgs.genome_build``)."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import genome_build
from sv_pgs.dosage_store import CHROMOSOMES
from sv_pgs.genome_build import build_of, known_places, write_known_places

SNVS, MOVED = 400, 12_345
CHANGES = ("AG", "AC")
STRANDS = str.maketrans("ACGT", "TGCA")


def _sites(chromosome: str, records: list[tuple[int, str, float, float]]) -> str:
    """The lines of the list of sites for SNVs with these places, alleles and frequencies in two parts of the world."""
    return "".join(
        f"{chromosome}\t{place}\t.\t{alleles[0]}\t{alleles[1:]}\t.\tPASS\tAC=9;AN=20;AF=0.5;EAS_AF={one};EUR_AF={other};VT=SNP;NS=10\n" for place, alleles, one, other in sorted(records))


@pytest.fixture
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    """A table made from a small list of sites and a chain: SNVs of both kinds that have moved by MOVED between the builds; and its places on GRCh38."""
    newer = 100_000 * (1 + np.arange(SNVS) // 2) + 7 * np.arange(SNVS)
    first, second = newer[:2].tolist()
    own = [(place, CHANGES[number % 2], 0.4, 0.7) for number, place in enumerate(newer.tolist())]
    # Left out: absent in one part of the world, two at the same place on both builds, the same alleles on both strands, an insertion, two stretches of the chain, none of them, alone in its window.
    own += [(first + 1, "AG", 0.5, 0.0), (90_000_001, "AG", 0.5, 0.5), (90_000_002, "AC", 0.5, 0.5), (first + 3, "AT", 0.5, 0.5), (first + 4, "AAG", 0.5, 0.5)]
    own += [(first + 50, "AG", 0.5, 0.5), (first + 60, "AG", 0.5, 0.5), (80_000_001, "AG", 0.5, 0.5)]
    # A stretch that ends before first + 60, one from first + 61 on, one that has not moved, one over first + 50 only, and one to another chromosome.
    start, gap = first - 10, 70
    with gzip.open(tmp_path / "GRCh38_to_GRCh37.chain.gz", "wt") as lines:
        for name in ("22", "chr22"):  # Ensembl writes each chain with both of GRCh38's names
            lines.write(f"chain 9 {name} 100000000 + {start} 85000000 22 100000000 + {start - MOVED} {85_000_000 - MOVED} 1\n{gap - 1} 1 1\n{85_000_000 - start - gap}\n\n")
        lines.write("chain 5 chr22 100000000 + 90000000 90000100 22 100000000 + 90000000 90000100 2\n100\n\n")
        lines.write(f"chain 4 chr22 100000000 + {first + 45} {first + 55} 22 100000000 + 500 510 3\n10\n\nchain 3 chr22 100000000 + 0 95000000 7 100000000 + 5 95000005 4\n95000000\n\n")
    with gzip.open(tmp_path / "sites.vcf.gz", "wt") as lines:
        lines.write("##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n" + _sites("chr22", own) + _sites("chrX", [(first + 3, "AG", 0.5, 0.5), (second + 3, "TG", 0.5, 0.5)]))
        lines.write(_sites("chr22_KI270879v1_alt", own))
    # X is from a list on GRCh37, whose names have no chr, and from the part of the file that has it: the end of another chromosome's line comes first.
    with gzip.open(tmp_path / "x.vcf.gz", "wt") as lines:
        lines.write("0.5;NS=10\n" + _sites("22", [(first, "AG", 0.5, 0.5)]) + _sites("X", [(first - MOVED, "AG", 0.7, 0.6), (second - MOVED, "TG", 0.2, 0.3)]) + "Y\t1")
    with gzip.open(tmp_path / "GRCh37_to_GRCh38.chain.gz", "wt") as lines:
        for name in ("X", "chrX"):
            lines.write(f"chain 9 {name} 100000000 + {start - MOVED} {85_000_000 - MOVED} X 100000000 + {start} 85000000 1\n{85_000_000 - start}\n\n")
    write_known_places(*(tmp_path / name for name in ("sites.vcf.gz", "GRCh38_to_GRCh37.chain.gz", "x.vcf.gz", "GRCh37_to_GRCh38.chain.gz", "places.npz")))
    monkeypatch.setattr(genome_build, "FILE", tmp_path / "places.npz")
    genome_build._places.cache_clear()
    yield newer
    genome_build._places.cache_clear()


def _alleles(rng: np.random.Generator, number: int) -> tuple[str, str]:
    """The SNV's alleles as some file may have them: in either order, on either strand."""
    ref, alt = CHANGES[number % 2][:: rng.choice([-1, 1])]
    return (ref, alt) if rng.random() < 0.5 else (ref.translate(STRANDS), alt.translate(STRANDS))


def test_the_table_holds_each_window_s_most_common_snvs_that_have_moved(places: np.ndarray) -> None:
    (older, _change), (newer, change) = genome_build._places(22)
    assert newer.tolist() == places.tolist() and older.tolist() == (places - MOVED).tolist() and change.tolist() == [0, 1] * (SNVS // 2)
    (older, _change), (newer, change) = genome_build._places(CHROMOSOMES["chrX"])
    assert newer.tolist() == places[:2].tolist() and older.tolist() == (places[:2] - MOVED).tolist() and change.tolist() == [0, 1] and not known_places(1, places, [("A", "G")] * SNVS).any()


@pytest.mark.parametrize(("build", "moved"), [("GRCh37", MOVED), ("GRCh38", 0)])
def test_a_file_s_positions_tell_its_build(places: np.ndarray, build: str, moved: int) -> None:
    rng = np.random.default_rng(1)
    alleles = [_alleles(rng, number) for number in range(SNVS)]
    counts = known_places(22, places - moved, alleles).sum(axis=2)
    assert counts[genome_build.BUILDS.index(build)].tolist() == [SNVS, SNVS] and build_of(counts) == build
    # One in ten has another allele there, and an insertion at a known place counts for nothing.
    changed = [("A", "T") if number % 10 == 0 else ("A", "AT") if number % 10 == 1 else pair for number, pair in enumerate(alleles)]
    assert build_of(known_places(22, places - moved, changed).sum(axis=2)) == build
    assert not known_places(22, places - moved, [("A", "B")] * SNVS).any()  # letters that stand for the alleles


def test_a_third_build_and_a_file_with_few_variants_have_none(places: np.ndarray) -> None:
    rng = np.random.default_rng(2)
    pairs = [(ref, alt) for ref in "ACGT" for alt in "ACGT" if ref != alt]
    for drawn in (rng.integers(0, len(pairs), SNVS), np.zeros(SNVS, dtype=int), np.ones(SNVS, dtype=int)):  # any change, or all of one kind
        assert build_of(known_places(22, places, [pairs[at] for at in drawn]).sum(axis=2)) is None
    assert build_of(known_places(22, places[:24], [CHANGES[number % 2] for number in range(24)]).sum(axis=2)) is None
    assert build_of(known_places(22, places[:25], [CHANGES[number % 2] for number in range(25)]).sum(axis=2)) == "GRCh38"
    assert build_of(known_places(22, places + 1, [CHANGES[number % 2] for number in range(SNVS)]).sum(axis=2)) is None
