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


def _line(chromosome: str, position: int, number: int, alleles: str, rarer: float = 0.4, exceptions: str = "", submitters: str = "1000GENOMES,ILLUMINA,TOPMED,") -> str:
    """An SNV as UCSC's table has it."""
    ref, alt = alleles
    return "\t".join([
        "585", chromosome, str(position - 1), str(position), f"rs{number}", "0", "+", ref, ref, f"{ref}/{alt}", "genomic", "single", "by-frequency", "0.4", "0.1", "unknown", "exact", "1", exceptions,
        "3", submitters, "2", f"{ref},{alt},", "3000.0,2000.0,", f"{1 - rarer:.6f},{rarer:.6f},", "maf-5-some-pop",
    ]) + "\n"


@pytest.fixture
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    """A table made from two small ones in UCSC's form: SNVs of both kinds that have moved by MOVED between the builds; and its places on GRCh38."""
    newer = 100_000 * (1 + np.arange(SNVS) // 2) + 7 * np.arange(SNVS)
    for build, positions in (("GRCh37", newer - MOVED), ("GRCh38", newer)):
        first, second = positions[:2].tolist()
        with gzip.open(tmp_path / f"{build}.txt.gz", "wt") as lines:
            lines.writelines(_line("chr22", position, number + 1, CHANGES[number % 2]) for number, position in enumerate(positions.tolist()))
            lines.write(_line("chrX", first, 9005, "AG") + _line("chrX", second, 9006, "TG"))
            # Left out: rarer than another in its window, the same place on both builds, not on an array, the same alleles on both strands, with several places, on another sequence, alone in its window.
            lines.write(_line("chr22", first + 1, 9001, "AG", rarer=0.01) + _line("chr22", 90_000_001, 9002, "AG", rarer=0.5) + _line("chr22", first + 2, 9003, "AG", rarer=0.5, submitters="1000GENOMES,"))
            lines.write(_line("chr22", first + 3, 9004, "AT", rarer=0.5) + _line("chr22", first + 4, 9008, "AG", rarer=0.5, exceptions="MultipleAlignments"))
            lines.write(_line("chr22_KI270879v1_alt", first, 9009, "AG", rarer=0.5) + _line("chr1", first, 9007, "AG", rarer=0.5))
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
