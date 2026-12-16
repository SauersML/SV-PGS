"""Prior classes are mutation kinds at every size; length never splits a class."""
from __future__ import annotations

import math

import pytest

from sv_pgs.config import VariantClass
from sv_pgs.variant_typing import (
    COMMUNITY_SV_MINIMUM_LENGTH,
    sequence_resolved_class_and_length,
    sequence_resolved_kind_and_length,
    structural_variant_class_from_token,
    variant_class_and_length,
)


@pytest.mark.parametrize("deleted", [1, COMMUNITY_SV_MINIMUM_LENGTH - 1, COMMUNITY_SV_MINIMUM_LENGTH, 5_000])
def test_a_deletion_has_one_class_at_every_size(deleted: int) -> None:
    assert sequence_resolved_class_and_length("A" + "C" * deleted, "A") == (VariantClass.DELETION, float(deleted))


@pytest.mark.parametrize("inserted", [1, COMMUNITY_SV_MINIMUM_LENGTH - 1, COMMUNITY_SV_MINIMUM_LENGTH, 5_000])
def test_an_insertion_has_one_class_at_every_size(inserted: int) -> None:
    assert sequence_resolved_class_and_length("G", "G" + "T" * inserted) == (VariantClass.INSERTION, float(inserted))


def test_single_bases_are_snvs_and_balanced_replacements_are_complex() -> None:
    assert sequence_resolved_class_and_length("A", "G") == (VariantClass.SNV, 1.0)
    assert sequence_resolved_class_and_length("AC", "GT") == (VariantClass.OTHER_COMPLEX_SV, 2.0)


def test_a_single_changed_base_is_an_snv_with_unchanged_bases_around_it() -> None:
    # A multi-allelic site split without trimming: REF CAG with ALTs C and CTG.
    assert sequence_resolved_class_and_length("CAG", "CTG") == (VariantClass.SNV, 1.0)


def test_a_symbolic_records_length_without_svlen_is_the_bases_after_pos_through_end() -> None:
    def length(alt: str, svlen: float | None, end: int) -> float:
        return variant_class_and_length(pos=1000, ref="N", alt=alt, svtype=None, svlen=svlen, info_end=end)[1]

    assert length("<DEL>", None, 1500) == length("<DEL>", -500.0, 1500) == 500.0
    # An insertion's END is its anchor or the base after it, and GATK-SV writes SVLEN -1 where it does not know the
    # length: unknown, not 1 bp or the characters of "<INS>".
    assert length("<INS>", 300.0, 1001) == 300.0
    assert all(math.isnan(length("<INS>", svlen, end)) for svlen in (None, -1.0) for end in (1000, 1001))


def test_mobile_elements_are_their_own_insertion_class() -> None:
    assert structural_variant_class_from_token("INS:ME:ALU") == VariantClass.INSERTION_MEI
    assert structural_variant_class_from_token("INS") == VariantClass.INSERTION
    assert structural_variant_class_from_token("DEL:ME:L1") == VariantClass.DELETION
    for alt, expected in (("<INS:ME:ALU>", VariantClass.INSERTION_MEI), ("<INS>", VariantClass.INSERTION)):
        typed = variant_class_and_length(pos=2000, ref="N", alt=alt, svtype="INS", svlen=300.0, info_end=2001)
        assert typed == (expected, 300.0)


def test_external_sv_matching_keeps_the_producers_size_definition() -> None:
    below = "A" + "C" * (COMMUNITY_SV_MINIMUM_LENGTH - 1)
    at = "A" + "C" * COMMUNITY_SV_MINIMUM_LENGTH
    assert sequence_resolved_kind_and_length(below, "A")[0] == "CPX"
    assert sequence_resolved_kind_and_length(at, "A") == ("DEL", float(COMMUNITY_SV_MINIMUM_LENGTH))
