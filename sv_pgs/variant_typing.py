"""Variant class and length of a VCF or BIM record, from its alleles and its SVTYPE, SVLEN and END.

Every genotype source types its records here, so that the same event has the same prior class in each of them.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from sv_pgs._typing import U8Array
from sv_pgs.config import VariantClass

COMMUNITY_SV_MINIMUM_LENGTH = 50
"""The community's definition of a structural variant. It labels results and matches records of other SV call sets. In the
prior it only says which records share the structural variants' one number; length itself is a continuous smooth from 1 bp up."""
_SEQUENCE_BASES = frozenset("ACGTNacgtn")
BASES = "ACGT"
REPLACED_BASE = "replaced_base"
"""The column of a store that says which base an SNV puts in place of which (``replaced_bases``). It is a name, and no fit learns from it."""


def alt_is_symbolic_or_breakend(alt: str) -> bool:
    return bool(alt) and (alt[0] == "<" or "[" in alt or "]" in alt)


def is_sequence_allele(value: str) -> bool:
    return bool(value) and all(base in _SEQUENCE_BASES for base in value)


def normalize_variant_token(value: Any) -> str | None:
    if value is None:
        return None
    normalized_value = str(value).strip().upper()
    if not normalized_value:
        return None
    if normalized_value.startswith("<") and normalized_value.endswith(">"):
        normalized_value = normalized_value[1:-1]
    return normalized_value


def structural_variant_class_from_token(token: str) -> VariantClass:
    """Class of an SV from its SVTYPE or symbolic-ALT token. A CNV is copy-number variation, not a duplication, and a
    mobile-element insertion (an ME token) is a class apart from other insertions."""
    if "DEL" in token:
        return VariantClass.DELETION
    if "CNV" in token:
        return VariantClass.COPY_NUMBER
    if "DUP" in token:
        return VariantClass.DUPLICATION
    if "ME" in token:
        return VariantClass.INSERTION_MEI
    if "INS" in token:
        return VariantClass.INSERTION
    if "INV" in token:
        return VariantClass.INVERSION
    if "BND" in token:
        return VariantClass.INVERSION_BND_COMPLEX
    if "STR" in token or "VNTR" in token or "REPEAT" in token:
        return VariantClass.STR_VNTR_REPEAT
    return VariantClass.OTHER_COMPLEX_SV


def trimmed_allele_cores(ref: str, alt: str) -> tuple[int, int, int]:
    """Shared-prefix length, then the REF and ALT lengths left after removing that prefix and the shared suffix."""
    shortest = min(len(ref), len(alt))
    prefix = 0
    while prefix < shortest and ref[prefix] == alt[prefix]:
        prefix += 1
    suffix = 0
    while suffix < shortest - prefix and ref[len(ref) - 1 - suffix] == alt[len(alt) - 1 - suffix]:
        suffix += 1
    return prefix, len(ref) - prefix - suffix, len(alt) - prefix - suffix


def _core_kind_and_length(ref: str, alt: str, minimum_change: int) -> tuple[str, float]:
    """On the trimmed allele cores: a deletion where REF loses at least ``minimum_change`` bases and the ALT core is at most
    max(10, 10% of the REF core), an insertion in the mirror case, else complex. The length is that of the core lost or
    gained, or the longer core of a complex pair."""
    _, ref_core, alt_core = trimmed_allele_cores(ref, alt)
    # 10, 0.1: imputation strata near-pure rule max(10, 10%) (lrma-strata scripts/finalqc/strata_build.py classify).
    deletion = ref_core - alt_core >= minimum_change and alt_core <= max(10.0, 0.1 * ref_core)
    insertion = alt_core - ref_core >= minimum_change and ref_core <= max(10.0, 0.1 * alt_core)
    if deletion or alt_core == 0:
        length = float(ref_core - alt_core)
    elif insertion or ref_core == 0:
        length = float(alt_core - ref_core)
    else:
        length = float(max(ref_core, alt_core))
    return ("DEL" if deletion else "INS" if insertion else "CPX"), length


def sequence_resolved_kind_and_length(ref: str, alt: str) -> tuple[str, float]:
    """``DEL``, ``INS`` or ``CPX`` for a sequence-resolved SV as its producers type it, with a change of at least
    COMMUNITY_SV_MINIMUM_LENGTH bases: for matching records against other releases and GATK-SV calls."""
    return _core_kind_and_length(ref, alt, COMMUNITY_SV_MINIMUM_LENGTH)


def sequence_resolved_class_and_length(ref: str, alt: str) -> tuple[VariantClass, float]:
    """Prior class and length of a sequence-resolved allele pair: an SNV where one base changes, whatever unchanged bases a
    split multi-allelic record keeps around it, else a deletion, an insertion or a complex event at any size. A 1 bp indel and
    a 1 kb SV of one kind share a class. Telling a DUP or an INV apart would need the reference sequence."""
    if trimmed_allele_cores(ref, alt)[1:] == (1, 1):
        return VariantClass.SNV, 1.0
    kind, length = _core_kind_and_length(ref, alt, 1)
    if kind == "CPX":
        return VariantClass.OTHER_COMPLEX_SV, length
    return structural_variant_class_from_token(kind), length


def variant_class_and_length(
    *,
    pos: int,
    ref: str,
    alt: str,
    svtype: str | None,
    svlen: float | None,
    info_end: int | None,
) -> tuple[VariantClass, float]:
    """Variant class and length of one bi-allelic record.

    The class comes from the SVTYPE, else the symbolic ALT, else the alleles; a single changed base is an SNV whatever the
    SVTYPE says. The length is |SVLEN|, else the alleles' own. A symbolic or breakend record's is the first of |SVLEN| and
    END - POS above one base, NaN where neither is: GATK-SV writes SVLEN -1 and END = POS for an insertion of unknown length."""
    sequence_resolved = not alt_is_symbolic_or_breakend(alt) and is_sequence_allele(ref) and is_sequence_allele(alt)
    if sequence_resolved:
        sequence_class, sequence_length = sequence_resolved_class_and_length(ref, alt)
        length = float(abs(svlen)) if svlen is not None else sequence_length
        if svtype is None or sequence_class == VariantClass.SNV:
            return sequence_class, length
    elif alt_is_symbolic_or_breakend(alt):
        stated = (abs(svlen or 0.0), (info_end or pos) - pos)
        length = next((float(size) for size in stated if size > 1), float("nan"))
    elif svlen is not None:
        length = float(abs(svlen))
    else:
        length = float(max(len(ref), len(alt)))
    if svtype is not None:
        variant_token = normalize_variant_token(svtype)
        # SVTYPE says INS for a mobile-element insertion; its symbolic ALT (<INS:ME:ALU>) says ME.
        if variant_token is not None and alt.startswith("<") and "ME" in (normalize_variant_token(alt) or ""):
            variant_token = f"{variant_token}:ME"
    elif alt_is_symbolic_or_breakend(alt):
        variant_token = normalize_variant_token(alt)
    else:
        variant_token = None
    if variant_token is None:
        return VariantClass.OTHER_COMPLEX_SV, length
    return structural_variant_class_from_token(variant_token), length


def replaced_bases(refs: Iterable[str], alts: Iterable[str]) -> U8Array:
    """Of each record 1 + 4 x REF + ALT, by their places in ``BASES``, and 0 of one that isn't a single base in place of another."""
    pairs = {(ref, alt): 1 + len(BASES) * BASES.index(ref) + BASES.index(alt) for ref in BASES for alt in BASES if ref != alt}
    return np.array([pairs.get((ref.upper(), alt.upper()), 0) for ref, alt in zip(refs, alts, strict=True)], dtype=np.uint8)
