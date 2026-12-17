import numpy as np
import pytest

from benchmarks.breaking_variants import Transcript, different, least_squares, products, rho, shared_parts, small_change, sv_change

# Two exons in front of the last one, all coding but the first and last 10 bases: ATG, then CAA on and on, whose C -> T makes the stop TAA.
EXONS = np.array([[100, 210], [300, 420], [500, 640]])
CODING = np.array([[110, 210], [300, 420], [500, 630]])
FORWARD, BACKWARD = Transcript("forward", True, EXONS, CODING), Transcript("backward", False, EXONS, CODING)


def chromosome(transcript: Transcript) -> str:
    bases = np.array(list("G" * 700))
    codons = np.array(list(("ATG" + "CAA" * 200)[: transcript.read.size]))
    if not transcript.forward:
        codons = np.array([{"A": "T", "C": "G", "G": "C", "T": "A"}[letter] for letter in codons])
    bases[transcript.read] = codons
    return "".join(bases)


@pytest.mark.parametrize("transcript", [FORWARD, BACKWARD])
def test_a_small_variant_breaks_a_gene_by_a_stop_a_shift_or_a_lost_splice_site(transcript: Transcript) -> None:
    sequence, change = chromosome(transcript), "T" if transcript.forward else "A"

    def said(place: int, ref: str, alt: str) -> str | None:
        assert sequence[place : place + len(ref)] == ref
        return small_change(transcript, place, ref, alt, sequence)

    first, last = int(transcript.read[30]), int(transcript.read[330])  # both the C of a codon; the last one is in the last exon read
    letter = sequence[first]
    assert said(first, letter, change) == "stop"
    assert said(last, letter, change) == "late stop"
    assert said(first, letter, "A" if transcript.forward else "T") is None  # AAA, another amino acid
    assert said(first, letter, letter + "G") == "frameshift"
    assert said(first, letter, letter + "GGG") is None
    assert said(first, sequence[first : first + 5], letter) == "frameshift"
    assert said(first, sequence[first : first + 4], letter) is None
    assert said(210 if transcript.forward else 499, "G", "C") == "splice"
    assert said(212, "G", "C") is None and said(105, "G", "GG") is None


def test_a_structural_variant_breaks_or_doubles_a_gene() -> None:
    assert sv_change(FORWARD, "DEL", 50, 700) == "whole deletion"
    assert sv_change(FORWARD, "DEL", 150, 250) == "deletion"
    assert sv_change(FORWARD, "DEL", 220, 290) == "in an intron" and sv_change(FORWARD, "DEL", 630, 700) is None
    assert sv_change(FORWARD, "INS", 150, 150) == "insertion" and sv_change(FORWARD, "INS", 210, 210) is None and sv_change(FORWARD, "INS", 250, 250) == "in an intron"
    assert sv_change(FORWARD, "DUP", 100, 640) == "whole duplication"
    assert sv_change(FORWARD, "DUP", 50, 250) == "duplication, ends inside: 1" and sv_change(FORWARD, "DUP", 250, 450) == "duplication, ends inside: 2"
    assert sv_change(FORWARD, "INV", 50, 250) == "inversion" and sv_change(FORWARD, "INV", 250, 450) == "inversion"
    assert sv_change(FORWARD, "INV", 220, 290) == "in an intron" and sv_change(FORWARD, "INV", 50, 700) is None


def test_two_variants_with_the_same_carriers_count_once() -> None:
    carriers = np.array([[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0, 0]])
    assert different(carriers) == [0, 2]


def test_the_shared_part_is_found_again_from_effects_with_errors() -> None:
    rng, mean, gene, own = np.random.default_rng(1), -0.8, 0.4, 0.2
    basis = np.linalg.qr(np.column_stack([np.ones(400), rng.standard_normal((400, 3))]))[0]
    estimates = []
    for _ in range(1500):
        columns = (rng.random((rng.integers(1, 4), 400)) < 0.03).astype(np.float64)
        columns[:, :2] = 1.0, 0.0
        columns[np.arange(len(columns)), 2 + np.arange(len(columns))] = 1.0
        effects = mean + np.sqrt(gene) * rng.standard_normal() + np.sqrt(own) * rng.standard_normal(len(columns))
        estimates.append(least_squares(columns, effects @ columns + rng.standard_normal(400), basis))
    parts = shared_parts(estimates)
    np.testing.assert_allclose(parts, (mean, gene, own), atol=0.08)
    assert abs(rho(parts)[0] - (mean**2 + gene) / (mean**2 + gene + own)) < 0.06
    values, errors, _, _ = products(estimates, 1.2)
    truth = np.array([mean**2 + gene, mean**2, mean**2 + gene + own, (mean**2 + gene) / (mean**2 + gene + own), gene / (gene + own)])
    assert np.all(np.abs(values - truth) < 4 * errors) and np.all(errors < 0.12)
    # An SV and a small variant: only pairs of one with the other.
    sides = [np.arange(len(effects)) == 0 for effects, _ in estimates]
    value, error = (part[0] for part in products(estimates, 1.2, sides)[:2])
    assert abs(value - (mean**2 + gene)) < 4 * error
