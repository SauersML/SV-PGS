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


@pytest.fixture
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    """A table made from two small lists in dbSNP's form: SNVs of both kinds that have moved by MOVED between the builds; and its places on GRCh38."""
    newer = 100_000 * (1 + np.arange(SNVS) // 2) + 7 * np.arange(SNVS)
    for build, positions in (("GRCh37", newer - MOVED), ("GRCh38", newer)):
        with gzip.open(tmp_path / f"{build}.vcf.gz", "wt") as lines:
            lines.write("##fileformat=VCFv4.0\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
            for number, position in enumerate(positions.tolist()):
                ref, alt = CHANGES[number % 2]
                lines.write(f"22\t{position}\trs{number + 1}\t{ref}\t{alt}\t.\t.\tRS={number + 1};VC=SNV;HD;KGPhase3;CAF=0.6,0.4;COMMON=1\n")
            # Left out: rare beside a common one, the same place on both builds, not on an array, and the same alleles on both strands.
            lines.write(f"22\t{positions[0] + 1}\trs9001\tA\tG\t.\t.\tVC=SNV;HD;CAF=0.99,0.01;COMMON=1\n22\t90000001\trs9002\tA\tG\t.\t.\tVC=SNV;HD;CAF=0.5,0.5;COMMON=1\n")
            lines.write(f"X\t{positions[0]}\trs9005\tA\tG\t.\t.\tVC=SNV;HD;CAF=0.5,0.5;COMMON=1\nX\t{positions[1]}\trs9006\tT\tG\t.\t.\tVC=SNV;HD;CAF=0.5,0.5;COMMON=1\n")
            lines.write(f"1\t{positions[0]}\trs9007\tA\tG\t.\t.\tVC=SNV;HD;CAF=0.5,0.5;COMMON=1\n")  # a window with one kind
            lines.write(f"22\t{positions[0] + 2}\trs9003\tA\tG\t.\t.\tVC=SNV;CAF=0.5,0.5;COMMON=1\n22\t{positions[0] + 3}\trs9004\tA\tT\t.\t.\tVC=SNV;HD;CAF=0.5,0.5;COMMON=1\n")
    write_known_places(tmp_path, tmp_path / "places.npz")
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
    assert genome_build._places(CHROMOSOMES["chrX"])[1][0].tolist() == places[:2].tolist() and not known_places(1, places, [("A", "G")] * SNVS).any()


@pytest.mark.parametrize(("build", "moved"), [("GRCh37", MOVED), ("GRCh38", 0)])
def test_a_file_s_positions_tell_its_build(places: np.ndarray, build: str, moved: int) -> None:
    rng = np.random.default_rng(1)
    alleles = [_alleles(rng, number) for number in range(SNVS)]
    counts = known_places(22, places - moved, alleles).sum(axis=2)
    assert counts[genome_build.BUILDS.index(build)].tolist() == [SNVS, SNVS] and build_of(counts) == build
    # One in ten has another allele there, and an insertion at a known place counts for nothing.
    changed = [("A", "T") if number % 10 == 0 else ("A", "AT") if number % 10 == 1 else pair for number, pair in enumerate(alleles)]
    assert build_of(known_places(22, places - moved, changed).sum(axis=2)) == build


def test_a_third_build_and_a_file_with_few_variants_have_none(places: np.ndarray) -> None:
    rng = np.random.default_rng(2)
    pairs = [(ref, alt) for ref in "ACGT" for alt in "ACGT" if ref != alt]
    for drawn in (rng.integers(0, len(pairs), SNVS), np.zeros(SNVS, dtype=int), np.ones(SNVS, dtype=int)):  # any change, or all of one kind
        assert build_of(known_places(22, places, [pairs[at] for at in drawn]).sum(axis=2)) is None
    assert build_of(known_places(22, places[:24], [CHANGES[number % 2] for number in range(24)]).sum(axis=2)) is None
    assert build_of(known_places(22, places[:25], [CHANGES[number % 2] for number in range(25)]).sum(axis=2)) == "GRCh38"
    assert build_of(known_places(22, places + 1, [CHANGES[number % 2] for number in range(SNVS)]).sum(axis=2)) is None
