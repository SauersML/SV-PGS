"""The gene columns that a fit adds by itself, against those that ``sv-pgs annotate`` reads from the alleles and the genome's sequence."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.code_arrays import write_column
from sv_pgs.dosage_store import VARIANT_CLASS_LEGEND, VARIANT_CLASSES, DosageStore, variant_column_directory
from sv_pgs.function_annotations import GENE_CHANGES, annotate_store, variant_of
from sv_pgs.finished import IDENTITY_FILE
from sv_pgs.gene_changes import COMPLEMENT, STOPS
from sv_pgs.genotype_files import import_genotypes
from sv_pgs.known_genes import CHROMOSOMES, FILE, SOURCES, CodingBases, add_gene_columns, add_where_known, changed_bases, coding_parts, read_known_genes, write_known_genes
from sv_pgs.variant_typing import BASES, REPLACED_BASE, replaced_bases, variant_class_and_length
from tests.test_function_annotations import CODING, GENES, made, records, write_inputs  # noqa: F401  (made: a fixture)

COLUMNS = ("gene_change", "coding_share", "gene_tolerance", "log_tss_distance", "promoters", "enhancers")


def said(info: str) -> dict[str, str]:
    return dict(part.split("=") for part in info.split(";") if "=" in part)


def typed(rows: list[tuple], folder: Path) -> tuple[Path, Path]:
    """The store and the VCF of these records, each record with its class and length as an import writes them."""
    store, sites = write_inputs(folder, rows)
    classes, lengths = [], []
    for position, ref, alt, info, *_ in rows:
        given = said(info)
        kind, length = variant_class_and_length(
            pos=position, ref=ref, alt=alt, svtype=given.get("SVTYPE"), svlen=float(given["SVLEN"]) if "SVLEN" in given else None, info_end=int(given["END"]) if "END" in given else None,
        )
        classes.append(VARIANT_CLASSES.index(kind))
        lengths.append(length)
    write_column(variant_column_directory(store, "chr22", "variant_class"), np.array(classes, dtype=np.uint8), {"legend": VARIANT_CLASS_LEGEND})
    write_column(variant_column_directory(store, "chr22", "sv_length"), np.array(lengths, dtype=np.float64), {})
    return store, sites


def in_place(bases: str) -> list[tuple]:
    """Other bases in place of those from ``first`` on, more or fewer of them, written with the base before, and what each does to the gene."""
    shift, *_ = GENES["ENSG01.3"]
    coding = np.concatenate([np.arange(*part) for part in CODING + shift]).tolist()
    other, rows = {"A": "C", "C": "G", "G": "T", "T": "A"}, []
    # The first two start before the coding sequence and reach over its first part.
    for first, lost, gained, change in (
        (shift + 50, 300, 100, "copy lost"), (shift + 51, 300, 1_000, "copy lost"), (coding[40], 300, 1_000, "copy lost"), (coding[41], 300, 280, "copy lost"),
        (coding[42], 3, 3, "amino acids"), (coding[45], 14, 11, "amino acids"), (shift + 215, 60, 200, "outside exons"),
    ):
        gone = bases[first : first + lost]
        rows.append((first, bases[first - 1] + gone, bases[first - 1] + other[gone[0]] + "A" * (gained - 2) + other[gone[-1]], ".", [], change, 0.0, ""))
    return rows


@pytest.fixture
def known(made: dict, tmp_path: Path) -> Path:  # noqa: F811
    write_known_genes(made["folder"], tmp_path / "known.npz", ("chr22",))
    return tmp_path / "known.npz"


def test_a_fit_says_of_each_record_what_the_sequence_says(made: dict, known: Path, tmp_path: Path) -> None:  # noqa: F811
    rows = sorted([*records(made["bases"]), *in_place(made["bases"])], key=lambda row: row[0])
    store, sites = typed(rows, tmp_path)
    with DosageStore.open(store) as opened:
        add_gene_columns(opened, known)
        found, legends = dict(opened.variant_table.annotations), opened.variant_table.annotation_legends
        first, stop, kind, _gained = changed_bases(opened.variant_table, slice(None), np.asarray(found["sv_length"]))
    annotate_store(store, sites, made["folder"], tmp_path / "genes.tsv.gz")
    with DosageStore.open(store) as opened:
        exact = dict(opened.variant_table.annotations)
        add_gene_columns(opened, known)
        assert dict(opened.variant_table.annotations).keys() == exact.keys()
    assert legends["gene_change"] == GENE_CHANGES
    assert [GENE_CHANGES[code] for code in exact["gene_change"]] == [change for *_, change, _share, _gene in rows]
    for index, (position, ref, alt, info, *_) in enumerate(rows):
        given = said(info)
        variant = variant_of(position, ref, alt, given.get("SVTYPE"), abs(float(given["SVLEN"])) if "SVLEN" in given else None, int(given["END"]) if "END" in given else None)
        assert (first[index], stop[index], kind[index]) == (variant.first, variant.stop, variant.kind), (position, alt)
    replaced = np.array([len(ref) == len(alt) == 1 for _position, ref, alt, *_ in rows]) & (exact["coding_share"] > 0)
    assert np.count_nonzero(replaced) == 3
    assert {GENE_CHANGES[code] for code in found["gene_change"][replaced]} == {"coding base"}
    for name in COLUMNS:
        same = ~replaced if name in ("gene_change", "coding_share") else np.ones(len(rows), dtype=bool)
        np.testing.assert_allclose(found[name][same], exact[name][same], rtol=1e-6, err_msg=name)


def test_a_replaced_base_says_what_it_does_where_the_store_names_it(made: dict, known: Path, tmp_path: Path) -> None:  # noqa: F811
    rows = sorted([*records(made["bases"]), *in_place(made["bases"])], key=lambda row: row[0])
    store, _sites = typed(rows, tmp_path)
    refs, alts = [row[1] for row in rows], [row[2] for row in rows]
    # As the same file on another reference would have it: the base that it says is replaced isn't the one that stands there.
    for replaced, open_ones in ((replaced_bases(refs, alts), 0), (replaced_bases([ref.translate(str.maketrans("ACGT", "CGTA")) for ref in refs], alts), 3)):
        with DosageStore.open(store) as opened:
            opened.variant_table = dataclasses.replace(opened.variant_table, annotations=opened.variant_table.annotations | {REPLACED_BASE: replaced})
            add_gene_columns(opened, known)
            found = dict(opened.variant_table.annotations)
        said_of = [GENE_CHANGES[code] for code in found["gene_change"]]
        assert said_of.count("coding base") == open_ones
        if not open_ones:
            assert said_of == [change for *_, change, _share, _gene in rows]
            stated = np.array([gene != "" for *_, gene in rows])  # ``in_place`` says nothing of the share
            np.testing.assert_allclose(found["coding_share"][stated], np.log1p([share for *_, share, _gene in rows])[stated], rtol=1e-6)


def test_the_coding_bases_are_those_of_the_sequence(made: dict, known: Path) -> None:  # noqa: F811
    genes = read_known_genes(known, "chr22")
    coded = {place for gene in genes.genes for place in gene.read.tolist()}
    assert {place: genes.bases[place] for place in coded} == {place: made["bases"][place] for place in coded}
    for place in (0, min(coded) - 1, max(coded) + 1):
        with pytest.raises(IndexError):
            genes.bases[place]
    # Two genes can code with the same bases, and one can lie within another.
    apart = [dataclasses.replace(genes.genes[0], coding=np.array(parts)) for parts in ([[10, 20], [40, 50]], [[15, 25], [42, 45]], [[25, 27]])]
    assert coding_parts(apart).tolist() == [[10, 27], [40, 50]] and coding_parts([]).shape == (0, 2)
    with pytest.raises(ValueError, match="other letters"):
        CodingBases.of(np.array([[0, 3]]), "ANA")


def test_a_written_out_duplication_doubles_the_bases_behind_it(made: dict, known: Path, tmp_path: Path) -> None:  # noqa: F811
    """An allele with all its bases and SVTYPE=DUP is no insertion that breaks a gene: here it doubles the whole one."""
    bases = made["bases"]
    whole = (2_050, bases[2_049], bases[2_049:2_700], "SVTYPE=DUP;SVLEN=650")
    store, _sites = typed([(*whole, [], "", 0.0, "")], tmp_path)
    with DosageStore.open(store) as opened:
        add_gene_columns(opened, known)
        table = opened.variant_table
    assert GENE_CHANGES[table.annotations["gene_change"][0]] == "copy added"
    assert table.annotations["coding_share"][0] == pytest.approx(np.log(2.0))


def test_what_a_store_has_already_stays(made: dict, known: Path, tmp_path: Path) -> None:  # noqa: F811
    store, _sites = typed(records(made["bases"]), tmp_path)
    with DosageStore.open(store) as opened:
        mine = np.arange(opened.n_variants, dtype=np.float64)
        opened.variant_table = dataclasses.replace(opened.variant_table, annotations=opened.variant_table.annotations | {"log_tss_distance": mine})
        add_gene_columns(opened, known)
        np.testing.assert_array_equal(opened.variant_table.annotations["log_tss_distance"], mine)
        assert set(COLUMNS) <= set(opened.variant_table.annotations)


def test_the_same_files_give_the_same_table(made: dict, known: Path, tmp_path: Path) -> None:  # noqa: F811
    write_known_genes(made["folder"], tmp_path / "again.npz", ("chr22",))
    assert (tmp_path / "again.npz").read_bytes() == known.read_bytes()


def test_a_fit_uses_the_genes_only_of_the_build_that_they_are_of(made: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    store, _sites = typed(records(made["bases"]), tmp_path)
    with DosageStore.open(store) as opened:
        add_where_known(opened)
        assert set(COLUMNS) <= set(opened.variant_table.annotations)
    identity = store / IDENTITY_FILE
    for build, why in (("GRCh37", "the genotypes are on GRCh37, and the genes are known on GRCh38"), ("not stated", "the store doesn't say which genome build the files are of")):
        identity.write_text(identity.read_text().replace('"GRCh38"', f'"{build}"').replace('"GRCh37"', f'"{build}"'))
        with DosageStore.open(store) as opened:
            add_where_known(opened)
            assert not set(COLUMNS) & set(opened.variant_table.annotations)
        told = "".join(capsys.readouterr())
        assert why in told and ("--build GRCh38" in told) == (build == "not stated")


def test_a_file_that_tells_its_build_only_by_a_chromosomes_length_gets_the_genes(tmp_path: Path) -> None:
    genes = read_known_genes(FILE, "chr21")
    coding = next(gene.coding for gene in genes.genes if gene.coding[0, 1] - gene.coding[0, 0] > 30)
    first = int(coding[0, 0]) + 9
    here = genes.bases[first + 8]
    lines = [
        "##fileformat=VCFv4.2", "##contig=<ID=chr21,length=46709983>", '##FORMAT=<ID=GT,Number=1,Type=String,Description="">',
        "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", "P0", "P1", "P2"]),
        # The first shifts the reading, the second replaces one base.
        *("\t".join(["chr21", str(position), ".", ref, alt, ".", ".", ".", "GT", "0/0", "0/1", "1/1"]) for position, ref, alt in ((first, "AC", "A"), (first + 9, here, BASES[BASES.index(here) - 1]))),
    ]
    (tmp_path / "some.vcf").write_text("\n".join(lines) + "\n")
    import_genotypes([tmp_path / "some.vcf"], tmp_path / "store", None, 1, 1 << 30)
    with DosageStore.open(tmp_path / "store") as opened:
        add_where_known(opened)
        table = opened.variant_table
        shifts, replaces = (table.annotation_legends["gene_change"][level] for level in table.annotations["gene_change"])
        assert shifts == "copy lost" and replaces in ("synonymous", "amino acids", "copy lost")


def test_the_package_has_the_genes_of_every_chromosome() -> None:
    with np.load(FILE) as table:
        assert all(name in str(table["sources"]) for name in SOURCES)
    genes = {chrom: read_known_genes(FILE, chrom) for chrom in CHROMOSOMES}
    assert 17_000 < sum(len(known.genes) for known in genes.values()) < 21_000 and len(genes["chrX"].genes) > 700
    for known in genes.values():
        assert all(gene.coding[0, 0] >= gene.exons[0, 0] and gene.coding[-1, 1] <= gene.exons[-1, 1] for gene in known.genes)
        assert np.all(np.diff([gene.start for gene in known.genes]) >= 0)
        assert min(len(bounds[0]) for bounds in known.elements.values()) > 100
    # BRCA1 is read backwards, has 22 coding exons, and lies on chromosome 17 (GRCh38, 43,044,295 to 43,125,364).
    (brca1,) = [gene for gene in genes["chr17"].genes if gene.gene == "ENSG00000012048"]
    assert not brca1.forward and len(brca1.coding) == 22 and (brca1.exons[0, 0], brca1.exons[-1, 1]) == (43_044_294, 43_125_364)
    # Every gene's reading begins with the codon of methionine and ends with a stop, but for a few that are known not to.
    begins = ends = 0
    for known in genes.values():
        for gene in known.genes:
            first, last = ("".join(known.bases[int(place)] for place in codon) for codon in (gene.read[:3], gene.read[-3:]))
            begins += (first if gene.forward else first.translate(COMPLEMENT)) == "ATG"
            ends += (last if gene.forward else last.translate(COMPLEMENT)) in STOPS
    count = sum(len(known.genes) for known in genes.values())
    assert begins > 0.995 * count and ends > 0.995 * count
