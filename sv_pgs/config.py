from __future__ import annotations

from enum import Enum


class InputError(ValueError):
    """Something wrong with what the user gave, which the message alone explains (``cli`` prints it without a traceback)."""


class TraitType(str, Enum):
    QUANTITATIVE = "quantitative"
    BINARY = "binary"


class VariantClass(str, Enum):
    SNV = "snv"
    DELETION = "deletion"
    INSERTION = "insertion"
    DUPLICATION = "duplication"
    INSERTION_MEI = "insertion_mei"
    INVERSION_BND_COMPLEX = "inversion_bnd_complex"
    STR_VNTR_REPEAT = "str_vntr_repeat"
    OTHER_COMPLEX_SV = "other_complex_sv"
    # Integer copy number from FORMAT/CN (multi-allelic CNVs), not a GT dosage.
    COPY_NUMBER = "copy_number"
    INVERSION = "inversion"
