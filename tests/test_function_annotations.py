"""The annotations of a made-up chromosome, each checked base by base against made-up tables."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sv_pgs import cli
from sv_pgs.code_arrays import code_sums
from sv_pgs.config import VariantClass
from sv_pgs.copy_number import allele_count_decode
from sv_pgs.dosage_store import VARIANT_CLASSES, DosageStore, VariantTable, encode_dosage_milli, write_dosage_store
from sv_pgs.function_annotations import CONSTRAINED, GENE_CHANGES, TABLES, covered, touched

LENGTH = 20_000
EXONS = np.array([[100, 210], [300, 420], [500, 640]])
CODING = np.array([[110, 210], [300, 420], [500, 630]])
GENES = {"ENSG01.3": (2_000, "+", 0.2), "ENSG02.1": (12_000, "-", 1.4)}
"""Where each gene's exons are shifted to, its strand and its LOEUF."""
STARTS = {"ENSG01.3": 2_100, "ENSG02.1": 12_639}


def intervals(rng: np.random.Generator, count: int, longest: int) -> np.ndarray:
    starts = rng.integers(0, LENGTH - longest, count)
    return np.column_stack([starts, starts + rng.integers(1, longest, count)])


def chromosome(rng: np.random.Generator) -> np.ndarray:
    bases = rng.choice(list("ACGT"), LENGTH)
    for shift, strand, _ in GENES.values():
        read = np.concatenate([np.arange(*part) for part in CODING + shift])
        codons = np.array(list(("ATG" + "CAA" * 200)[: read.size]))
        bases[read if strand == "+" else read[::-1]] = codons if strand == "+" else [{"A": "T", "C": "G", "G": "C"}.get(letter, "A") for letter in codons]
    return bases


@pytest.fixture
def made(tmp_path: Path) -> dict:
    """The tables in a folder, with what they say about each base."""
    import pyBigWig

    rng, folder = np.random.default_rng(3), tmp_path / "tables"
    folder.mkdir()
    bases, scores = chromosome(rng), np.round(rng.normal(0.5, 2.0, LENGTH), 2).astype(np.float32)
    scores[7_000:7_400] = np.nan
    with gzip.open(folder / "chr22.fa.gz", "wt") as handle:
        handle.write(">chr22\n" + "\n".join("".join(bases[start : start + 60]).lower() for start in range(0, LENGTH, 60)) + "\n")
    with pyBigWig.open(str(folder / TABLES["conservation"].file), "w") as handle:
        handle.addHeader([("chr22", LENGTH)])
        for start, stop in ((0, 7_000), (7_400, LENGTH)):
            handle.addEntries("chr22", start, values=scores[start:stop].astype(float).tolist(), span=1, step=1)
    with gzip.open(folder / TABLES["genes"].file, "wt") as handle:
        for gene, (shift, strand, _) in GENES.items():
            for tag, moved in (("MANE_Select", shift), ("basic", shift + 1_000)):
                # As in GENCODE, the last codon read has a line of its own.
                last = np.array([[CODING[-1, 1] - 3, CODING[-1, 1]]] if strand == "+" else [[CODING[0, 0], CODING[0, 0] + 3]])
                before = CODING - (np.arange(len(CODING))[:, None] == len(CODING) - 1) * [0, 3] if strand == "+" else CODING + (np.arange(len(CODING))[:, None] == 0) * [3, 0]
                for kind, parts in (("exon", EXONS), ("CDS", before), ("stop_codon", last)):
                    for start, stop in parts + moved:
                        handle.write(f'chr22\tmade\t{kind}\t{start + 1}\t{stop}\t.\t{strand}\t.\tgene_id "{gene}"; tag "{tag}";\n')
    with open(folder / TABLES["tolerance"].file, "w") as handle:
        handle.write("gene\tgene_id\tmane_select\tlof.oe_ci.upper\n")
        for gene, (*_, tolerance) in GENES.items():
            handle.write(f"A\t{gene.partition('.')[0]}\ttrue\t{tolerance}\nA\t{gene.partition('.')[0]}\tfalse\t9.0\nA\t1234\ttrue\t9.0\n")
    promoters, enhancers, duplicated = intervals(rng, 6, 300), intervals(rng, 25, 300), intervals(rng, 12, 900)
    with open(folder / TABLES["elements"].file, "w") as handle:
        for parts, kinds in ((promoters, ("PLS", "PLS,CTCF-bound")), (enhancers, ("pELS", "dELS,CTCF-bound")), (intervals(rng, 5, 300), ("CTCF-only,CTCF-bound",))):
            for index, (start, stop) in enumerate(parts):
                handle.write(f"chr22\t{start}\t{stop}\tA\tB\t{kinds[index % len(kinds)]}\n")
        handle.write("chr21\t0\t20000\tA\tB\tPLS\n")
    with gzip.open(folder / TABLES["duplications"].file, "wt") as handle:
        handle.writelines(f"1\tchr22\t{start}\t{stop}\tother\n" for start, stop in duplicated)
    return {"folder": folder, "bases": "".join(bases), "scores": scores, "promoters": promoters, "enhancers": enhancers, "duplicated": duplicated}


def records(bases: str) -> list[tuple[int, str, str, str, list[tuple[int, int]], str, float, str]]:
    """POS, REF, ALT, INFO; the bases that describe the variant; its gene change, coding share and the gene whose tolerance it has."""
    one, two = (shift for shift, *_ in GENES.values())
    coding, coded = CODING + one, 350
    read = np.concatenate([np.arange(*part) for part in coding])
    stop, same = int(read[30]), int(read[32])

    def small(first: int, lost: int, new: str) -> tuple[int, str, str, str, list[tuple[int, int]]]:
        """A change of the bases from ``first`` on, written with the base before it unless it is an SNV."""
        before = 0 if lost == len(new) else 1
        return first - before + 1, bases[first - before : first + lost], bases[first - before : first] + new, ".", [(first, first + lost) if lost else (first - 1, first + 1)]

    other = {"A": "C", "C": "G", "G": "T", "T": "A"}
    rows = [
        (*small(stop, 1, "T"), "copy lost", 1.0, "ENSG01.3"),
        (*small(stop, 1, "A"), "amino acids", 3 / coded, "ENSG01.3"),
        (*small(same, 1, "G"), "synonymous", 3 / coded, "ENSG01.3"),
        (*small(one + 104, 1, other[bases[one + 104]]), "untranslated", 0.0, "ENSG01.3"),
        (*small(5_000, 1, other[bases[5_000]]), "outside exons", 0.0, "ENSG01.3"),
        (*small(7_100, 1, other[bases[7_100]]), "outside exons", 0.0, "ENSG01.3"),
        (*small(9_000, 7, ""), "outside exons", 0.0, "ENSG02.1"),
        (*small(9_500, 80, ""), "outside exons", 0.0, "ENSG02.1"),
        (*small(two + 350, 0, "ACGT" * 20), "copy lost", 1.0, "ENSG02.1"),
        (one + 50, bases[one + 49], "<DEL>", f"SVTYPE=DEL;END={one + 700};SVLEN=-650", [(one + 50, one + 700)], "copy lost", 1.0, "ENSG01.3"),
        (one + 150, bases[one + 149], "<DUP>", f"SVTYPE=DUP;END={one + 250};SVLEN=100", [(one + 150, one + 250)], "part doubled", 60 / coded, "ENSG01.3"),
        (one + 50, bases[one + 49], "<DEL>", f"SVTYPE=DEL;END={two + 700};SVLEN=-10650", [(one + 50, two + 700)], "copy lost", 2.0, "ENSG01.3"),
        (two + 10, bases[two + 9], "<DUP>", f"SVTYPE=DUP;END={two + 690};SVLEN=680", [(two + 10, two + 690)], "copy added", 1.0, "ENSG02.1"),
        (two - 900, bases[two - 901], "<INV>", f"SVTYPE=INV;END={two + 350};SVLEN=1250", [(two - 901, two - 899), (two + 349, two + 351)], "copy lost", 1.0, "ENSG02.1"),
        (15_000, bases[14_999], "<INS:ME:ALU>", "SVTYPE=INS;SVLEN=280", [(14_999, 15_001)], "outside exons", 0.0, "ENSG02.1"),
        (16_000, bases[15_999], f"{bases[15_999]}[chr5:1000[", "SVTYPE=BND", [(15_999, 16_001)], "outside exons", 0.0, "ENSG02.1"),
    ]
    return sorted(rows, key=lambda row: row[0])


def write_inputs(folder: Path, rows: list[tuple]) -> tuple[Path, Path]:
    """The store and the VCF of these records."""
    count = len(rows)
    codes = encode_dosage_milli(1000 * np.random.default_rng(1).binomial(2, 0.3, (count, 40)))
    sums, (codes_per_unit, value_origin), ids = code_sums(codes), allele_count_decode(count), [f"v{row}".encode() for row in range(count)]
    table = VariantTable(
        chromosome=np.full(count, 22, dtype=np.int8), position=np.array([row[0] for row in rows]), genetic_position_cm=np.arange(count) / 100,
        ref_length=np.array([len(row[1]) for row in rows], dtype=np.int32), alt_length=np.array([len(row[2]) for row in rows], dtype=np.int32),
        variant_class=np.full(count, VARIANT_CLASSES.index(VariantClass.SNV), dtype=np.uint8), codes_per_unit=codes_per_unit, value_origin=value_origin,
        group_first=np.arange(count), sum_code=sums[0], sum_code2=sums[1], annotations={"quality": np.ones(count)}, annotation_legends={},
        id_bytes=np.frombuffer(b"".join(ids), dtype=np.uint8), id_offsets=np.cumsum([0, *map(len, ids)]),
    )
    write_dosage_store(folder / "store", 40, table, [codes], codec="zstd")
    header = "##fileformat=VCFv4.2\n##contig=<ID=chr22>\n" + "".join(f'##INFO=<ID={name},Number=1,Type={kind},Description="">\n' for name, kind in (("SVTYPE", "String"), ("SVLEN", "Integer"), ("END", "Integer")))
    header += '##ALT=<ID=DEL,Description="">\n##ALT=<ID=DUP,Description="">\n##ALT=<ID=INV,Description="">\n##ALT=<ID=INS:ME:ALU,Description="">\n'
    lines = (f"chr22\t{position}\t.\t{ref}\t{alt}\t.\t.\t{info}\n" for position, ref, alt, info, *_ in rows)
    (folder / "sites.vcf").write_text(header + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n" + "".join(lines))
    return folder / "store", folder / "sites.vcf"


def test_every_annotation_says_what_the_tables_say_about_the_changed_bases(made: dict, tmp_path: Path) -> None:
    rows = records(made["bases"])
    store, sites = write_inputs(tmp_path, rows)
    arguments = ["annotate", str(store), str(sites), str(made["folder"]), str(tmp_path / "genes.tsv.gz")]
    assert cli.main(arguments) == 0
    with DosageStore.open(store) as opened:
        found, legends = {name: np.array(values) for name, values in opened.variant_table.annotations.items()}, opened.variant_table.annotation_legends
    assert legends["gene_change"] == GENE_CHANGES and np.all(found["quality"] == 1.0)
    for index, (position, ref, alt, info, spans, change, share, gene) in enumerate(rows):
        said = {name: values[index] for name, values in found.items()}
        bases = np.concatenate([np.arange(*span) for span in spans])
        scores = made["scores"][bases]
        assert GENE_CHANGES[said["gene_change"]] == change, (position, alt)
        assert said["coding_share"] == pytest.approx(np.log1p(share)), (position, alt)
        assert said["gene_tolerance"] == GENES[gene][2], (position, alt)
        gaps = [0 if start <= place < stop else min(abs(start - place), abs(stop - 1 - place)) for start, stop in spans for place in STARTS.values()]
        assert said["log_tss_distance"] == pytest.approx(np.log1p(min(gaps))), (position, alt)
        assert np.isnan(said["conservation"]) if np.isnan(scores).all() else said["conservation"] == pytest.approx(np.nanmax(scores)), (position, alt)
        assert said["conserved_bases"] == pytest.approx(np.log1p(np.sum(scores >= CONSTRAINED))), (position, alt)
        for name in ("promoters", "enhancers"):
            meets = sum(start < right and left < stop for left, right in made[name] for start, stop in spans)
            assert said[name] == pytest.approx(np.log1p(meets)), (name, position, alt)
        inside = np.any((made["duplicated"][:, :1] <= bases) & (bases < made["duplicated"][:, 1:]), axis=0)
        assert said["duplicated_share"] == pytest.approx(inside.mean()), (position, alt)
        if "[" in alt:
            assert np.isnan(said["sv_length"])
        elif alt.startswith("<"):
            assert said["sv_length"] == abs(int(info.partition("SVLEN=")[2])), (position, alt)
        else:
            assert said["sv_length"] == max(abs(len(ref) - len(alt)), 1), (position, alt)
    genes = pd.read_csv(tmp_path / "genes.tsv.gz", sep="\t")
    changed = [(index, row[5]) for index, row in enumerate(rows) if row[6]]
    assert sorted(genes["record"].unique()) == [index for index, _ in changed]
    lost = genes[genes["working_copies"] == -1].groupby("record").size()
    assert dict(lost) == {index: 2 if rows[index][6] == 2.0 else 1 for index, change in changed if change == "copy lost"}
    assert set(genes.loc[genes["working_copies"] == 1, "gene"]) == {"ENSG02.1"}
    # A second run gives the same, and keeps the lengths that the store has by then.
    assert cli.main(arguments) == 0
    with DosageStore.open(store) as opened:
        for name, values in opened.variant_table.annotations.items():
            np.testing.assert_array_equal(values, found[name], err_msg=name)


def test_what_does_not_fit_is_refused_with_its_reason(made: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = records(made["bases"])
    store, sites = write_inputs(tmp_path, rows)
    arguments = ["annotate", str(store), str(sites), str(made["folder"]), str(tmp_path / "genes.tsv.gz")]
    text = sites.read_text()

    def refused(reason: str) -> None:
        assert cli.main(arguments) == 1
        assert reason in capsys.readouterr().err

    lines = text.splitlines(keepends=True)
    sites.write_text("".join(lines[:-1]))
    refused("doesn't hold the store's records of chr22")
    position, ref, alt, *_ = next(row for row in rows if row[0] == 5_001)
    wrong = next(letter for letter in "ACGT" if letter not in (ref, alt))
    sites.write_text(text.replace(f"chr22\t{position}\t.\t{ref}\t", f"chr22\t{position}\t.\t{wrong}\t"))
    refused("but hg38 has")
    sites.write_text(text)
    (made["folder"] / TABLES["elements"].file).rename(tmp_path / "elsewhere")
    refused(TABLES["elements"].address)
    assert not (tmp_path / "genes.tsv.gz").exists()
    with DosageStore.open(store) as opened:
        assert set(opened.variant_table.annotations) == {"quality"}


def test_covered_and_touched_agree_with_counting_bases() -> None:
    rng = np.random.default_rng(5)
    for count in (0, 1, 30):
        parts, spans = intervals(rng, count, 4_000), intervals(rng, 200, 3_000)
        inside = np.zeros(LENGTH, dtype=bool)
        for start, stop in parts:
            inside[start:stop] = True
        np.testing.assert_array_equal(covered(*parts.T, *spans.T), [inside[start:stop].sum() for start, stop in spans])
        np.testing.assert_array_equal(touched(*parts.T, *spans.T), [np.sum((parts[:, 0] < stop) & (parts[:, 1] > start)) for start, stop in spans])
