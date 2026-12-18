"""``sv-pgs import``: the same genotypes give the same store from every kind of file."""
from __future__ import annotations

import gzip
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import genome_build, genotype_files
from sv_pgs.config import InputError, VariantClass
from sv_pgs.dosage_store import CODES_PER_DOSAGE, VARIANT_CLASSES, DosageStore
from sv_pgs.finished import IDENTITY_FILE
from sv_pgs.genotype_files import SITES_FILE, import_genotypes

PEOPLE = [f"P{person}" for person in range(37)]
SITES = [("chr1", 100, "a", "A", "G"), ("chr1", 100, "b", "A", "T"), ("chr1", 900, "sv", "N", "<DEL>"), ("chr2", 50, "c", "CT", "C"), ("chr22", 7, "d", "G", "C")]
LENGTH = 4_000


def _genotypes() -> np.ndarray:
    """ALT alleles [records, people], NaN where somebody has no call."""
    rng = np.random.default_rng(3)
    values = rng.binomial(2, 0.3, (len(SITES), len(PEOPLE))).astype(float)
    values[1, 4] = values[3, 36] = np.nan
    return values


def _vcf(path: Path, sites: list, values: np.ndarray, people: list[str]) -> Path:
    lines = [
        "##fileformat=VCFv4.2", *(f"##contig=<ID=chr{number}>" for number in (1, 2, 22)), '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="t">',
        '##INFO=<ID=SVLEN,Number=1,Type=Integer,Description="l">', '##INFO=<ID=END,Number=1,Type=Integer,Description="e">', '##FORMAT=<ID=GT,Number=1,Type=String,Description="g">',
        "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *people]),
    ]
    for (chromosome, position, name, ref, alt), row in zip(sites, values, strict=True):
        facts = f"SVTYPE=DEL;SVLEN=-{LENGTH};END={position + LENGTH}" if alt == "<DEL>" else "."
        calls = ["./." if np.isnan(value) else ("0/0", "0/1", "1/1")[int(value)] for value in row]
        lines.append("\t".join([chromosome, str(position), name, ref, alt, ".", ".", facts, "GT", *calls]))
    path.write_text("\n".join(lines) + "\n")
    return path


def _plink(path: Path, sites: list, values: np.ndarray, people: list[str]) -> Path:
    path.with_suffix(".bim").write_text("".join(f"{chromosome[3:]} {name} 0 {position} {alt} {ref}\n" for chromosome, position, name, ref, alt in sites))
    path.with_suffix(".fam").write_text("".join(f"0 {name} 0 0 0 -9\n" for name in people))
    bits = np.where(np.isnan(values), 1, np.array([3, 2, 0])[np.nan_to_num(values).astype(int)])
    padded = np.pad(bits, ((0, 0), (0, -len(people) % 4))).reshape(len(sites), -1, 4)
    path.write_bytes(b"\x6c\x1b\x01" + (padded << np.array([0, 2, 4, 6])).sum(axis=2).astype(np.uint8).tobytes())
    return path


def _bgen(path: Path, sites: list, values: np.ndarray, people: list[str]) -> Path:
    def text(size: str, value: str) -> bytes:
        return struct.pack(size, len(value)) + value.encode()

    names = b"".join(text("<H", name) for name in people)
    samples = struct.pack("<II", 8 + len(names), len(people)) + names
    records = []
    for (chromosome, position, name, ref, alt), row in zip(sites, values, strict=True):
        known = ~np.isnan(row)
        chances = np.stack([(row == 0) & known, (row == 1) & known], axis=1).astype(np.uint8) * 255
        block = struct.pack("<IHBB", len(people), 2, 2, 2) + np.where(known, 2, 0x82).astype(np.uint8).tobytes() + b"\x00\x08" + chances.tobytes()
        packed = zlib.compress(block)
        records.append(text("<H", name) + text("<H", name) + text("<H", chromosome[3:]) + struct.pack("<IH", position, 2) + text("<I", ref) + text("<I", alt) + struct.pack("<II", len(packed) + 4, len(block)) + packed)
    header = struct.pack("<III4sI", 20, len(sites), len(people), b"bgen", 1 | 2 << 2 | 1 << 31)
    path.write_bytes(struct.pack("<I", 20 + len(samples)) + header + samples + b"".join(records))
    return path


def _import(files: list[Path], store: Path, svs: Path | None = None, threads: int = 1) -> tuple[np.ndarray, DosageStore]:
    import_genotypes(files, store, svs, threads, 1 << 30)
    opened = DosageStore.open(store)
    return np.array(opened.read_codes(0, opened.n_variants)), opened


def test_the_same_genotypes_give_the_same_store_from_vcf_plink_and_bgen(tmp_path: Path) -> None:
    values = _genotypes()
    (tmp_path / "svs.tsv").write_text(f"id\ttype\tlength\nsv\tDEL\t{LENGTH}\n")
    codes = np.nan_to_num(values) * CODES_PER_DOSAGE
    for row, own in enumerate(values):
        codes[row, np.isnan(own)] = np.rint(np.nanmean(own) * CODES_PER_DOSAGE)
    kinds = [VARIANT_CLASSES.index(kind) for kind in (VariantClass.SNV, VariantClass.SNV, VariantClass.DELETION)]
    for ending, write in (("vcf", _vcf), ("bed", _plink), ("bgen", _bgen)):
        found, store = _import([write(tmp_path / f"all.{ending}", SITES, values, PEOPLE)], tmp_path / ending, None if ending == "vcf" else tmp_path / "svs.tsv")
        np.testing.assert_array_equal(found, codes)
        table = store.variant_table
        assert table.position.tolist() == [100, 100, 900, 50, 7] and table.chromosome.tolist() == [1, 1, 1, 2, 22]
        assert table.variant_class.tolist()[:3] == kinds and table.annotations["sv_length"][2] == LENGTH
        assert [name for half in store.half_samples() for name in half.names] == PEOPLE and store.half_samples()[0].namespace == "sample_name"


def test_a_structural_variant_without_a_length_stays_and_counts_the_changed_allele_in_either_order(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    values = _genotypes()
    stores = {}
    for ending, write in (("bed", _plink), ("bgen", _bgen)):
        for name, (chromosome, position, identifier, ref, alt), row in (("second", SITES[2], values[2]), ("first", (*SITES[2][:3], *SITES[2][:2:-1]), 2.0 - values[2])):
            sites, own = [*SITES[:2], (chromosome, position, identifier, ref, alt), *SITES[3:]], np.vstack([values[:2], row, values[3:]])
            found, store = _import([write(tmp_path / f"{name}.{ending}", sites, own, PEOPLE)], tmp_path / f"{ending}_{name}")
            assert "1 structural variants, such as sv, are stored without a length" in capsys.readouterr().err
            np.testing.assert_array_equal(found[2], values[2] * CODES_PER_DOSAGE)
            table = store.variant_table
            assert table.variant_class[2] == VARIANT_CLASSES.index(VariantClass.DELETION) and np.isnan(table.annotations["sv_length"][2])
            stores[ending, name] = json.loads((tmp_path / f"{ending}_{name}" / IDENTITY_FILE).read_text())
    assert all(store == stores["bed", "second"] for store in stores.values())


def test_several_files_are_put_together_by_variant_for_the_people_they_share(tmp_path: Path) -> None:
    values, other = _genotypes(), PEOPLE[::-1][:30]
    first = _vcf(tmp_path / "small.vcf", SITES[:2] + SITES[3:], values[[0, 1, 3, 4]], PEOPLE)
    second = _plink(tmp_path / "svs.bed", SITES[2:3], values[2:3, ::-1][:, :30], other)
    alone, _store = _import([_vcf(tmp_path / "all.vcf", SITES, values, PEOPLE)], tmp_path / "alone")
    (tmp_path / "svs.tsv").write_text(f"id\ttype\tlength\nsv\tDEL\t{LENGTH}\n")
    found, store = _import([first, second], tmp_path / "both", tmp_path / "svs.tsv", threads=2)
    assert store.half_samples()[0].names == tuple(PEOPLE[7:]) and store.variant_table.position.tolist() == [100, 100, 900, 50, 7]
    whole = [0, 2, 4]  # in the others somebody's call is missing, and the mean is of other people
    np.testing.assert_array_equal(found[whole], alone[whole][:, 7:])
    with pytest.raises(InputError, match="nobody is in all of the files"):
        import_genotypes([first, _plink(tmp_path / "strangers.bed", SITES[2:3], values[2:3], [f"Q{person}" for person in range(37)])], tmp_path / "none", None, 1, 1 << 30)


def test_a_stopped_import_goes_on_and_ends_with_the_same_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(genotype_files, "PIECE_RECORDS", 2)
    file = _plink(tmp_path / "all.bed", SITES, _genotypes(), PEOPLE)
    _import([file], tmp_path / "at_once")
    read, pieces = genotype_files._read_piece, []

    def stopping(work: genotype_files._Work) -> None:
        if len(pieces) == 1:
            pieces.append(None)
            raise KeyboardInterrupt
        pieces.append(work.piece)
        read(work)

    monkeypatch.setattr(genotype_files, "_read_piece", stopping)
    with pytest.raises(KeyboardInterrupt):
        _import([file], tmp_path / "stopped")
    assert not (tmp_path / "stopped").exists()
    _import([file], tmp_path / "stopped")
    assert len(pieces) == 4  # one before the stop, the stop, and the two others
    files = {path.relative_to(tmp_path / "at_once") for path in (tmp_path / "at_once").rglob("*") if path.is_file()}
    assert files and all((tmp_path / "at_once" / path).read_bytes() == (tmp_path / "stopped" / path).read_bytes() for path in files)


def _of_build(path: Path, *contigs: str) -> Path:
    """A VCF with one record on the first of these ``contigs``, each a name or name,length=N, and with all of them in its header."""
    path.parent.mkdir(exist_ok=True)
    people = [f"P{person}" for person in range(5)]
    path.write_text(
        "##fileformat=VCFv4.2\n" + "".join(f"##contig=<ID={contig}>\n" for contig in contigs) + "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"\">\n"
        + "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *people]) + "\n"
        + "\t".join([contigs[0].partition(",")[0], "1000", ".", "A", "C", ".", ".", ".", "GT", *["0/1", "0/0", "0/1", "1/1", "0/0"]]) + "\n"
    )
    return path


def _block(content: bytes) -> bytes:
    """A block as bgzip writes it: gzip with its own size, less 1, in the header."""
    packer = zlib.compressobj(wbits=-15)
    packed = packer.compress(content) + packer.flush()
    return b"\x1f\x8b\x08\x04\0\0\0\0\0\xff\x06\0BC\x02\0" + struct.pack("<H", len(packed) + 25) + packed + struct.pack("<II", zlib.crc32(content), len(content))


def _indexed(path: Path, head: str, lines: list[str]) -> Path:
    """A packed VCF with tabix's index beside it, which has all records of a chromosome in one bin."""
    packed, records = _block(head.encode()), "".join(lines).encode()
    path.write_bytes(packed + _block(records) + _block(b""))
    names = list(dict.fromkeys(line.partition("\t")[0].encode() for line in lines))
    starts = [len(packed) << 16 | place for place in (*(records.index(name + b"\t") for name in names), len(records))]
    index = struct.pack("<4s8i", b"TBI\1", len(names), 2, 1, 2, 0, ord("#"), 0, sum(len(name) + 1 for name in names)) + b"".join(name + b"\0" for name in names)
    index += b"".join(struct.pack("<iIiQQiQ", 1, 0, 1, start, stop, 1, start) for start, stop in zip(starts, starts[1:]))
    Path(f"{path}.tbi").write_bytes(_block(index) + _block(b""))
    return path


def test_an_indexed_vcf_gives_all_its_records_whatever_lengths_its_header_has(tmp_path: Path) -> None:
    """After a change of the build a header can still have the old lengths, and files put together can have one for some chromosomes only."""
    people, places = [f"P{person}" for person in range(5)], [("chr1", 1_000), ("chr1", 10_000_000), ("chr1", 10_000_001), ("chr1", 25_000_000), ("chr2", 7)]
    head = "##fileformat=VCFv4.2\n##contig=<ID=chr1,length=12000000>\n##contig=<ID=chr2>\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"\">\n" + "\t".join(
        ["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *people]) + "\n"
    lines = ["\t".join([name, str(at), ".", "A", "C", ".", ".", ".", "GT", *["0/1", "0/0", "0/1", "1/1", "0/0"]]) + "\n" for name, at in places]
    file = _indexed(tmp_path / "some.vcf.gz", head, lines)
    assert len(genotype_files.Source.of(file).pieces) == 3
    found, store = _import([file], tmp_path / "store", threads=2)
    assert [(f"chr{number}", at) for number, at in zip(store.variant_table.chromosome.tolist(), store.variant_table.position.tolist())] == places
    np.testing.assert_array_equal(found, np.tile(np.array([1, 0, 1, 2, 0]) * CODES_PER_DOSAGE, (len(places), 1)))


def test_any_chromosome_s_length_tells_the_build(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def said(name: str, *files: Path) -> tuple[set[str], bool]:
        """The build in the store, and whether the import told how to state it."""
        import_genotypes(files, tmp_path / name, None, 1, 1 << 30)
        return {chromosome["genome_build"] for chromosome in json.loads((tmp_path / name / IDENTITY_FILE).read_text()).values()}, "--build GRCh38" in capsys.readouterr().err

    newer, older = _of_build(tmp_path / "newer/chr21.vcf", "chr21,length=46709983"), _of_build(tmp_path / "older/chr21.vcf", "21,length=48129895")
    silent = _of_build(tmp_path / "silent/chr22.vcf", "chr22")
    assert said("of_newer", newer) == ({"GRCh38"}, False) and said("of_older", older) == ({"GRCh37"}, False)
    assert said("of_silent", silent) == ({"not stated"}, True)
    # One file that says it speaks for those that don't, and a header of two builds says nothing.
    assert said("of_two", newer, silent) == ({"GRCh38"}, False)
    assert said("of_mixed", _of_build(tmp_path / "mixed.vcf", "chr21,length=46709983", "22,length=51304566")) == ({"not stated"}, True)

    with pytest.raises(InputError, match=r"newer/chr21.vcf says GRCh38, .*older/chr21.vcf says GRCh37"):
        import_genotypes([newer, older], tmp_path / "both", None, 1, 1 << 30)
    assert not (tmp_path / "both").exists()


def test_a_store_says_which_genome_build_its_files_are_of(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    people = [f"P{person}" for person in range(5)]
    values = np.random.default_rng(4).integers(0, 3, (len(SITES[:2]), len(people))).astype(float)
    plink = _plink(tmp_path / "some.bed", SITES[:2], values, people)

    def said(name: str, build: str | None) -> set[str]:
        import_genotypes([plink], tmp_path / name, None, 1, 1 << 30, build)
        return {chromosome["genome_build"] for chromosome in json.loads((tmp_path / name / IDENTITY_FILE).read_text()).values()}

    assert said("silent", None) == {"not stated"} and "--build GRCh38" in capsys.readouterr().err
    assert said("told", "GRCh38") == {"GRCh38"}
    vcf = _of_build(tmp_path / "other.vcf", "chr1,length=249250621")
    with pytest.raises(InputError, match="other.vcf says GRCh37, --build says GRCh38"):
        import_genotypes([vcf], tmp_path / "both", None, 1, 1 << 30, "GRCh38")


def test_the_positions_of_known_snvs_tell_a_file_s_genome_build(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    people, rng = [f"P{person}" for person in range(5)], np.random.default_rng(5)
    (older, change), (newer, _change) = genome_build._places(22)
    # The older places in their own order, each SNV with its alleles there; the same ones on GRCh38.
    pairs, on = [("A", "G") if kind == 0 else ("T", "G") for kind in change[:40].tolist()], {"old": older[:40], "new": newer[:40]}
    files = {}
    for name, places in on.items():
        kinds = pairs if name == "old" else [("A", "G") if kind == 0 else ("T", "G") for kind in genome_build._places(22)[1][1][:40].tolist()]
        sites = [("chr22", int(place), f"{name}{number}", ref, alt) for number, (place, (ref, alt)) in enumerate(zip(places, kinds))]
        files[name] = _plink(tmp_path / f"{name}.bed", sites, rng.integers(0, 3, (len(sites), len(people))).astype(float), people)

    def build(name: str, *own: Path, stated: str | None = None) -> str:
        import_genotypes(list(own), tmp_path / name, None, 1, 1 << 30, stated)
        found, = {chromosome["genome_build"] for chromosome in json.loads((tmp_path / name / IDENTITY_FILE).read_text()).values()}
        with gzip.open(tmp_path / name / SITES_FILE, "rt") as lines:
            assert f"##reference={found}\n" in list(lines)
        return found

    assert build("a", files["old"]) == "GRCh37" and build("b", files["new"], stated="GRCh38") == "GRCh38"
    assert "old.bed: genome build GRCh37" in capsys.readouterr().err
    with pytest.raises(InputError, match="old.bed: its positions are not of the genome build GRCh38, which --build says"):
        build("c", files["old"], stated="GRCh38")
    with pytest.raises(InputError, match="old.bed is GRCh37, .*new.bed is GRCh38"):
        build("d", files["old"], files["new"])
    # Two halves of too few SNVs each are enough together.
    halves = []
    for name, own in (("first", slice(0, 20)), ("second", slice(20, 40))):
        sites = [("chr22", int(place), f"{name}{number}", *pair) for number, (place, pair) in enumerate(zip(older[own], pairs[own]))]
        halves.append(_plink(tmp_path / f"{name}.bed", sites, rng.integers(0, 3, (len(sites), len(people))).astype(float), people))
    assert build("e", halves[0]) == "not stated" and build("f", *halves) == "GRCh37"
