"""Chromosome X in an import: a man's one copy counts as two, however a file writes it (``sv_pgs.x_copies``)."""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import genome_build
from sv_pgs.config import InputError
from sv_pgs.dosage_store import CODES_PER_DOSAGE, DosageStore
from sv_pgs.genotype_files import X_FILE, import_genotypes
from sv_pgs.tables import read_table
from sv_pgs.x_copies import _AT_PLACES, X, outside_the_ends, untold, who_has_one

MEN, WOMEN, SNVS = 9, 11, 60
PEOPLE = [f"P{person}" for person in range(MEN + WOMEN)]
MAN = np.arange(MEN + WOMEN) % 2 == 0
MAN[2 * MEN :] = False
ON_38 = genome_build.BUILDS.index("GRCh38")
CONTIG = "##contig=<ID=chrX,length=156040895>"


def _sites() -> list[tuple[int, str, str]]:
    """Three SNVs in the end that X shares with Y, and then common ones at their known places on GRCh38."""
    places, change = genome_build._places(X)[ON_38]
    chosen = np.flatnonzero(outside_the_ends(places, "GRCh38"))[:SNVS]
    return [(1_000_000 + at, "A", "G") for at in range(3)] + [(int(places[at]), "A", "G" if change[at] == 0 else "C") for at in chosen]


def _truth(rng: np.random.Generator, sites: list[tuple[int, str, str]]) -> tuple[np.ndarray, np.ndarray]:
    """How many copies with the ALT allele everybody has at each SNV, and whether men have one copy there."""
    single = outside_the_ends(np.array([site[0] for site in sites]), "GRCh38")
    haplotypes = rng.random((2, len(sites), len(PEOPLE))) < 0.5
    return haplotypes[0] + np.where(single[:, None] & MAN, 0, haplotypes[1]), single


def _vcf(path: Path, sites: list[tuple[int, str, str]], form: str, shown: np.ndarray, people: list[str], more: tuple[str, ...] = ()) -> Path:
    head = [
        "##fileformat=VCFv4.2", "##contig=<ID=chr2>", CONTIG, '##FORMAT=<ID=GT,Number=1,Type=String,Description="g">', '##FORMAT=<ID=DS,Number=A,Type=Float,Description="d">', '##FORMAT=<ID=CN,Number=1,Type=Integer,Description="c">',
        '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="t">', '##INFO=<ID=SVLEN,Number=1,Type=Integer,Description="l">', "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *people]),
    ]
    path.write_text("\n".join([*head, *("\t".join(["chrX", str(position), ".", ref, alt, ".", ".", ".", form, *row]) for (position, ref, alt), row in zip(sites, shown, strict=True)), *more]) + "\n")
    return path


def _plink(path: Path, sites: list[tuple[int, str, str]], values: np.ndarray, sexes: list[int]) -> Path:
    path.with_suffix(".bim").write_text("".join(f"23 s{position} 0 {position} {alt} {ref}\n" for position, ref, alt in sites))
    path.with_suffix(".fam").write_text("".join(f"0 {name} 0 0 {sex} -9\n" for name, sex in zip(PEOPLE, sexes, strict=True)))
    bits = np.array([3, 2, 0])[values]
    padded = np.pad(bits, ((0, 0), (0, -len(PEOPLE) % 4))).reshape(len(sites), -1, 4)
    path.write_bytes(b"\x6c\x1b\x01" + (padded << np.array([0, 2, 4, 6])).sum(axis=2).astype(np.uint8).tobytes())
    return path


def _bgen(path: Path, sites: list[tuple[int, str, str]], copies: np.ndarray, single: np.ndarray) -> Path:
    """Men with one copy have one probability, as BGEN lays it out."""
    def text(size: str, value: str) -> bytes:
        return struct.pack(size, len(value)) + value.encode()

    names = b"".join(text("<H", name) for name in PEOPLE)
    samples = struct.pack("<II", 8 + len(names), len(PEOPLE)) + names
    records = []
    for (position, ref, alt), row, alone in zip(sites, copies, single, strict=True):
        held = np.where(MAN & alone, 1, 2)
        chances = b"".join(bytes([255 * (value == 0)] if have == 1 else [255 * (value == 0), 255 * (value == 1)]) for value, have in zip(row.tolist(), held.tolist()))
        block = struct.pack("<IHBB", len(PEOPLE), 2, held.min(), 2) + held.astype(np.uint8).tobytes() + b"\x00\x08" + chances
        packed = zlib.compress(block)
        records.append(text("<H", "") + text("<H", f"s{position}") + text("<H", "X") + struct.pack("<IH", position, 2) + text("<I", ref) + text("<I", alt) + struct.pack("<II", len(packed) + 4, len(block)) + packed)
    header = struct.pack("<III4sI", 20, len(sites), len(PEOPLE), b"bgen", 1 | 2 << 2 | 1 << 31)
    path.write_bytes(struct.pack("<I", 20 + len(samples)) + header + samples + b"".join(records))
    return path


def _import(file: Path, name: str, build: str | None = None, sex: Path | None = None) -> tuple[np.ndarray, DosageStore, list[str]]:
    import_genotypes([file], file.parent / name, None, 1, 1 << 30, build, sex)
    store = DosageStore.open(file.parent / name)
    return np.array(store.read_codes(0, store.n_variants)), store, read_table(file.parent / name / X_FILE)["copies"]


def _calls(copies: np.ndarray, single: np.ndarray, of_two: bool) -> np.ndarray:
    """Genotypes as text: a man's one copy as ``1/1`` or as ``1``."""
    two = np.array(["0/0", "0/1", "1/1"])
    alone = two[2 * np.minimum(copies, 1)] if of_two else np.array(["0", "1"])[np.minimum(copies, 1)]
    return np.where(single[:, None] & MAN, alone, two[copies])


def test_a_man_s_one_copy_is_the_same_however_a_file_writes_it(tmp_path: Path) -> None:
    sites = _sites()
    copies, single = _truth(np.random.default_rng(1), sites)
    lone = single[:, None] & MAN
    of_two = np.where(lone, 2 * copies, copies)
    files = {
        "haploid": _vcf(tmp_path / "haploid.vcf", sites, "GT", _calls(copies, single, False), PEOPLE),
        "diploid": _vcf(tmp_path / "diploid.vcf", sites, "GT", _calls(copies, single, True), PEOPLE),
        "to_one": _vcf(tmp_path / "to_one.vcf", sites, "DS", copies.astype(str), PEOPLE),
        "to_two": _vcf(tmp_path / "to_two.vcf", sites, "DS", of_two.astype(str), PEOPLE),
        "plink": _plink(tmp_path / "plink.bed", sites, of_two, [0] * len(PEOPLE)),
        "bgen": _bgen(tmp_path / "bgen.bgen", sites, copies, single),
    }
    for name, file in files.items():
        codes, store, x_copies = _import(file, name)
        np.testing.assert_array_equal(codes, of_two * CODES_PER_DOSAGE, err_msg=name)
        assert x_copies == [str(1 if man else 2) for man in MAN], name
        assert set(store.variant_table.chromosome.tolist()) == {X} and [record.name for record in (tmp_path / name).glob("variants/*")] == ["chrX"]


def test_a_deletion_that_a_file_names_first_is_counted_in_a_man_s_one_copy_too(tmp_path: Path) -> None:
    """PLINK and BGEN give the dosage of the second allele. Where <DEL> is the first, a man with one copy has it or not, whether the file gives him one probability or two copies."""
    common = _sites()
    sites = [*common, (common[-1][0] + 1000, "<DEL>", "N")]
    copies, single = _truth(np.random.default_rng(7), sites)
    of_two = np.where(single[:, None] & MAN, 2 * copies, copies)
    expected = np.where(np.arange(len(sites))[:, None] == len(common), 2 - of_two, of_two) * CODES_PER_DOSAGE
    for name, file in (("bgen", _bgen(tmp_path / "bgen.bgen", sites, copies, single)), ("plink", _plink(tmp_path / "plink.bed", sites, of_two, [0] * len(PEOPLE)))):
        codes, _store, _copies = _import(file, name)
        np.testing.assert_array_equal(codes, expected, err_msg=name)


def test_one_man_s_own_file_gives_the_values_that_he_has_among_others(tmp_path: Path) -> None:
    sites = _sites()
    copies, single = _truth(np.random.default_rng(2), sites)
    him, of_two = int(np.flatnonzero(MAN)[0]), np.where(single[:, None] & MAN, 2 * copies, copies)
    for name, form, shown in (("haploid", "GT", _calls(copies, single, False)), ("diploid", "GT", _calls(copies, single, True)), ("to_one", "DS", copies.astype(str))):
        codes, _store, x_copies = _import(_vcf(tmp_path / f"{name}.vcf", sites, form, shown[:, [him]], [PEOPLE[him]]), name)
        assert x_copies == ["1"] and codes[:, 0].tolist() == (of_two[:, him] * CODES_PER_DOSAGE).tolist(), name


def test_missing_and_impossible_values_and_copy_numbers(tmp_path: Path) -> None:
    """A man who is called to have both alleles has no value. Whoever has none gets the others' mean on the common scale, and a man's one copy of a segment is two."""
    sites = _sites()
    copies, single = _truth(np.random.default_rng(3), sites)
    shown, record, him, her = _calls(copies, single, True), int(np.flatnonzero(single)[5]), int(np.flatnonzero(MAN)[0]), int(np.flatnonzero(~MAN)[0])
    shown[record, [him, her]] = "0/1", "./."
    position = sites[-1][0] + 1000
    numbers = np.where(MAN, 1, 2)
    numbers[[him, her]] = 2, 3
    more = "\t".join(["chrX", str(position), "cnv", "N", "<CNV>", ".", ".", "SVTYPE=CNV;SVLEN=9000", "GT:CN", *(f"./.:{number}" for number in numbers)])
    # Elsewhere on X men mostly have one copy of a segment, which shows that the file writes copies and not twice as many.
    codes, store, _copies = _import(_vcf(tmp_path / "some.vcf", sites, "GT", shown, PEOPLE, (more,)), "some")
    of_two = np.where(single[:, None] & MAN, 2 * copies, copies)[record]
    others = np.delete(of_two, [him, her])
    assert codes[record, [him, her]].tolist() == [np.rint(others.mean() * CODES_PER_DOSAGE)] * 2
    np.testing.assert_array_equal(np.delete(codes[record], [him, her]), others * CODES_PER_DOSAGE)
    table = store.variant_table
    np.testing.assert_array_equal(codes[-1] / table.codes_per_unit[-1] + table.value_origin[-1], np.where(MAN, 2 * numbers, numbers) - 2)
    np.testing.assert_allclose(table.annotations["quality"][record], 1.0 - 2.0 / len(PEOPLE))


def test_where_the_genotypes_can_t_tell_the_sex_it_is_asked_for_and_theirs_counts_where_they_can(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sites = _sites()
    copies, single = _truth(np.random.default_rng(4), sites)
    of_two, few = np.where(single[:, None] & MAN, 2 * copies, copies), slice(10, 14)
    with pytest.raises(InputError, match="the genome build"):
        _import(_plink(tmp_path / "few.bed", sites[few], of_two[few], [0] * len(PEOPLE)), "few")
    with pytest.raises(InputError, match="people, such as P0, have one copy of chromosome X or two can't be told.*--sex"):
        _import(tmp_path / "few.bed", "few", "GRCh38")
    (tmp_path / "sex.tsv").write_text("id\tsex\n" + "".join(f"{name}\t{'male' if man else 'Female'}\n" for name, man in zip(PEOPLE, MAN)))
    codes, _store, x_copies = _import(tmp_path / "few.bed", "few", "GRCh38", tmp_path / "sex.tsv")
    assert x_copies == [str(1 if man else 2) for man in MAN]
    np.testing.assert_array_equal(codes, of_two[few] * CODES_PER_DOSAGE)
    told = [1 if man else 2 for man in MAN]
    told[0] = 2  # the .fam calls one man a woman
    _codes, _store, x_copies = _import(_plink(tmp_path / "all.bed", sites, of_two, told), "all")
    assert x_copies[0] == "1" and "1 people have another number of X chromosomes than the sex that is given for them says, such as P0" in capsys.readouterr().err


def test_a_few_unclear_people_get_the_likelier_number_of_copies(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """One man in 150 has three calls and one woman four. That is too little to be sure, but the likelier answer is rarely wrong. For somebody without calls it is wrong
    half the time, and three of them make more than one wrong answer in a hundred people."""
    sites, people = _sites(), [f"Q{person}" for person in range(150)]
    man = np.arange(len(people)) % 2 == 0
    single = outside_the_ends(np.array([site[0] for site in sites]), "GRCh38")
    haplotypes = np.random.default_rng(8).random((2, len(sites), len(people))) < 0.5
    counts = np.where(single[:, None] & man, 2 * haplotypes[0], haplotypes[0].astype(int) + haplotypes[1])
    shown, first = np.array(["0/0", "0/1", "1/1"])[counts], int(np.flatnonzero(single)[0])
    shown[:, :2] = "./."
    shown[first : first + 3, 0] = "1/1"
    shown[first : first + 4, 1] = "0/1", "1/1", "0/1", "0/1"
    _codes, _store, x_copies = _import(_vcf(tmp_path / "some.vcf", sites, "GT", shown, people), "some")
    assert x_copies == [str(1 if one else 2) for one in man]
    assert "2 of them have too few calls there to be sure" in capsys.readouterr().err
    shown[:, 2:5] = "./."
    with pytest.raises(InputError, match="whether 5 of the 150 people, such as Q0, have one copy"):
        _import(_vcf(tmp_path / "more.vcf", sites, "GT", shown, people), "more")


def test_three_unclear_people_of_150_go_through(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Three are more than one in a hundred, but the import stops for wrong answers and not for unclear people. With three or four calls each, all three are answered
    rightly. A man without any call gets two copies: that is wrong, and one wrong answer in 150."""
    sites, people = _sites(), [f"Q{person}" for person in range(150)]
    man = np.arange(len(people)) % 2 == 0
    single = outside_the_ends(np.array([site[0] for site in sites]), "GRCh38")
    haplotypes = np.random.default_rng(8).random((2, len(sites), len(people))) < 0.5
    counts = np.where(single[:, None] & man, 2 * haplotypes[0], haplotypes[0].astype(int) + haplotypes[1])
    shown, first = np.array(["0/0", "0/1", "1/1"])[counts], int(np.flatnonzero(single)[0])
    shown[:, :3] = "./."
    shown[first : first + 3, 0] = shown[first : first + 3, 2] = "1/1"
    shown[first : first + 4, 1] = "0/1", "1/1", "0/1", "0/1"
    right = [str(1 if one else 2) for one in man]
    _codes, _store, x_copies = _import(_vcf(tmp_path / "calls.vcf", sites, "GT", shown, people), "calls")
    assert x_copies == right
    assert "3 of them have too few calls there to be sure" in capsys.readouterr().err
    shown[:, 2] = "./."
    _codes, _store, x_copies = _import(_vcf(tmp_path / "none.vcf", sites, "GT", shown, people), "none")
    assert x_copies == [*right[:2], "2", *right[3:]]
    assert "3 of them have too few calls there to be sure" in capsys.readouterr().err


@pytest.mark.parametrize("ways", [(2,), (1, 2)])
def test_how_a_file_writes_the_one_copy_is_learned_from_all_its_people(ways: tuple[int, ...]) -> None:
    """With ten SNVs one woman in twenty has no value of 2. In a file that writes the one copy as 2 that doesn't make her a man, and another file may write it as 1.
    Five of 500 is the limit because over 200 seeds 4 women and no man were wrong on average; with the better way chosen for each person it was 34 women."""
    rng, man = np.random.default_rng(9), np.arange(1000) % 2 == 0
    files = []
    for way in ways:
        haplotypes = rng.random((2, 10, man.size)) < 0.5
        values = np.where(man, way * haplotypes[0], haplotypes[0].astype(int) + haplotypes[1])
        counts = np.zeros((_AT_PLACES + 2 * len(genome_build.BUILDS), man.size), dtype=np.int64)
        counts[_AT_PLACES + 2 * ON_38], counts[_AT_PLACES + 2 * ON_38 + 1] = (values == 1).sum(axis=0), (values == 2).sum(axis=0)
        files.append(counts)
    one, _wrong = who_has_one(files, "GRCh38", {})
    assert np.sum(one & ~man) <= 5 and np.sum(~one & man) <= 5


def test_a_covariate_that_tells_men_from_women_is_enough() -> None:
    copies = np.where(MAN, 1.0, 2.0)
    age = np.random.default_rng(6).normal(size=copies.size)
    assert untold(copies, np.zeros((copies.size, 0))) and untold(copies, age[:, None])
    assert not untold(copies, np.column_stack([age, np.where(MAN, 5.0, 3.0)]))


def test_a_store_with_autosomes_and_x_says_which_records_are_on_x(tmp_path: Path) -> None:
    sites = _sites()
    copies, single = _truth(np.random.default_rng(5), sites)
    first = "\t".join(["chr2", "500", "two", "A", "G", ".", ".", ".", "GT", *(["0/1"] * len(PEOPLE))])
    _codes, store, _copies = _import(_vcf(tmp_path / "both.vcf", sites, "GT", _calls(copies, single, False), PEOPLE, (first,)), "both")
    assert store.variant_table.annotations["chromosome_X"].tolist() == [0.0] + [1.0] * len(sites)
