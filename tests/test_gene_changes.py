import gzip
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.gene_changes import COMPLEMENT, GeneChange, Transcript, Variant, gene_table, small_change, sv_change, transcripts

# Two exons in front of the last one, all coding but the first and last 10 bases: ATG, then CAA on and on, whose C -> T makes the stop TAA.
EXONS = np.array([[100, 210], [300, 420], [500, 640]])
CODING = np.array([[110, 210], [300, 420], [500, 630]])
FORWARD, BACKWARD = Transcript("forward", True, EXONS, CODING), Transcript("backward", False, EXONS, CODING)
CODING_BASES = 350


def chromosome(transcript: Transcript) -> str:
    bases = np.array(list("G" * 700))
    codons = np.array(list(("ATG" + "CAA" * 200)[: transcript.read.size]))
    if not transcript.forward:
        codons = np.array([{"A": "T", "C": "G", "G": "C", "T": "A"}[letter] for letter in codons])
    bases[transcript.read] = codons
    return "".join(bases)


def named(transcript: Transcript, place: int, ref: str, alt: str, sequence: str) -> str | None:
    change = small_change(transcript, place, ref, alt, sequence)
    return None if change is None else change[0]


@pytest.mark.parametrize("transcript", [FORWARD, BACKWARD])
def test_a_small_variant_breaks_a_gene_by_a_stop_a_shift_or_a_lost_splice_site(transcript: Transcript) -> None:
    sequence, change = chromosome(transcript), "T" if transcript.forward else "A"

    def said(place: int, ref: str, alt: str) -> str | None:
        assert sequence[place : place + len(ref)] == ref
        return named(transcript, place, ref, alt, sequence)

    first, last = int(transcript.read[30]), int(transcript.read[330])  # both the C of a codon; the last one is in the last exon read
    letter = sequence[first]
    assert said(first, letter, change) == "stop"
    assert said(last, letter, change) == "late stop"
    assert said(first, letter, "A" if transcript.forward else "T") == "amino acids"  # AAA
    third = int(transcript.read[32])
    assert said(third, sequence[third], "G" if transcript.forward else "C") == "synonymous"  # CAG
    assert said(first, letter, letter + "G") == "frameshift"
    assert said(first, letter, letter + "GGG") == "amino acids"
    assert said(first, sequence[first : first + 5], letter) == "frameshift"
    assert said(first, sequence[first : first + 4], letter) == "amino acids"
    start = 300 if transcript.forward else 500  # the first base of an exon
    assert said(start, sequence[start : start + 2], sequence[start : start + 2].translate(COMPLEMENT)) == "amino acids"
    assert said(start, sequence[start : start + 3], "G" if transcript.forward else "C") == "frameshift"
    assert said(210 if transcript.forward else 499, "G", "C") == "splice"
    assert said(212, "G", "C") is None and said(105, "G", "GG") is None


def test_the_stop_codon_is_part_of_the_coding_sequence_also_where_a_junction_divides_it(tmp_path: Path) -> None:
    lines = {
        ("ahead", "+"): {"CDS": [(110, 210), (300, 419)], "stop_codon": [(419, 420), (500, 502)]},
        ("back", "-"): {"CDS": [(301, 420), (500, 630)], "stop_codon": [(208, 210), (300, 301)]},
        ("undivided", "+"): {"CDS": [(110, 210), (300, 390)], "stop_codon": [(390, 393)]},
    }
    with gzip.open(tmp_path / "genes.gtf.gz", "wt") as handle:
        for (gene, strand), kinds in lines.items():
            for kind, parts in ({"exon": EXONS} | kinds).items():
                handle.writelines(f'chr1\tmade\t{kind}\t{start + 1}\t{end}\t.\t{strand}\t.\tgene_id "{gene}"; tag "MANE_Select";\n' for start, end in parts)
    found = transcripts(tmp_path / "genes.gtf.gz", "chr1")
    assert {name: gene.coding.tolist() for name, gene in found.items()} == {
        "ahead": [[110, 210], [300, 420], [500, 502]], "back": [[208, 210], [300, 420], [500, 630]], "undivided": [[110, 210], [300, 393]],
    }
    bases = ["C"] * 700
    for place, letter in zip((419, 500, 501), "TAA"):
        bases[place] = letter
    assert named(found["ahead"], 419, "T", "C", "".join(bases)) == "amino acids"  # the protein grows
    assert named(found["ahead"], 501, "A", "G", "".join(bases)) == "synonymous"  # TAG


def test_a_structural_variant_breaks_or_doubles_a_gene() -> None:
    assert sv_change(FORWARD, "DEL", 50, 700) == "whole deletion"
    assert sv_change(FORWARD, "DEL", 150, 250) == "deletion"
    assert sv_change(FORWARD, "DEL", 220, 290) == "in an intron" and sv_change(FORWARD, "DEL", 630, 700) is None
    assert sv_change(FORWARD, "INS", 150, 150) == "insertion" and sv_change(FORWARD, "INS", 210, 210) is None and sv_change(FORWARD, "INS", 250, 250) == "in an intron"
    # New bases in place of others take those away.
    assert sv_change(FORWARD, "INS", 50, 250) == sv_change(FORWARD, "INS", 50, 700) == "insertion"
    assert sv_change(FORWARD, "INS", 220, 290) == "in an intron" and sv_change(FORWARD, "INS", 630, 700) is None
    assert sv_change(FORWARD, "DUP", 100, 640) == "whole duplication"
    assert sv_change(FORWARD, "DUP", 50, 250) == "duplication, ends inside: 1" and sv_change(FORWARD, "DUP", 250, 450) == "duplication, ends inside: 2"
    assert sv_change(FORWARD, "INV", 50, 250) == "inversion" and sv_change(FORWARD, "INV", 250, 450) == "inversion"
    assert sv_change(FORWARD, "INV", 220, 290) == "in an intron" and sv_change(FORWARD, "INV", 50, 700) is None


def test_the_gene_table_says_how_much_of_the_coding_sequence_each_variant_changes() -> None:
    sequence = chromosome(FORWARD)
    stop, late = int(FORWARD.read[30]), int(FORWARD.read[330])
    variants = [
        Variant(20, 21, "", "G", "A"),  # in no gene
        Variant(20, 700, "DEL"),
        Variant(150, 250, "DEL"),
        # Not in ascending order: a variant's first changed base can lie behind that of the next record.
        Variant(late, late + 1, "", "C", "T"),
        Variant(stop, stop + 1, "", "C", "T"),
        Variant(220, 290, "DEL"),  # in an intron
        Variant(250, 450, "DUP"),
        Variant(0, 700, "DUP"),
        Variant(208, 213, "", sequence[208:213], ""),  # the end of an exon with its splice site
    ]
    assert gene_table([FORWARD], variants, sequence) == [
        GeneChange(1, "forward", "whole deletion", -1, 1.0),
        GeneChange(2, "forward", "deletion", -1, 60 / CODING_BASES),
        GeneChange(3, "forward", "late stop", None, pytest.approx(20 / CODING_BASES)),
        GeneChange(4, "forward", "stop", -1, 1.0),
        GeneChange(6, "forward", "duplication, ends inside: 2", None, 120 / CODING_BASES),
        GeneChange(7, "forward", "whole duplication", 1, 1.0),
        GeneChange(8, "forward", "splice", -1, 1.0),
    ]
