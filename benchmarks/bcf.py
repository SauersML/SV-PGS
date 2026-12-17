"""Imputed batches as BCF files, written from dosage codes: GT:DS:GP for every person, as GLIMPSE2 gives them after ``pop``.

A text VCF of 100,000 people and a million records has two terabytes. Here each FORMAT field is looked up from a table of the 255 codes
and written as the bytes of the BCF 2.2 specification, so a genotype costs a table look-up and its share of the compression."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from sv_pgs.dosage_store import CODES_PER_DOSAGE

INFO = {"ID": ("A", "String", "Atomic allele"), "INFO": ("1", "Float", "Imputation r2"), "SVLEN": ("A", "Integer", "Length of the structural variant"),
        "CM": ("1", "Float", "Genetic position")}
FORMAT = {"GT": ("1", "String", "Genotype"), "DS": ("A", "Float", "Dosage of the ALT allele"), "GP": ("G", "Float", "Genotype probabilities")}
INDEX = {name: number for number, name in enumerate(["PASS", *INFO, *FORMAT])}
INT8, FLOAT, CHARACTER = 1, 5, 7
MISSING_FLOAT = 0x7F800001
MOST_IN_BLOCK = 0xFF00
"""Bytes of data in one BGZF block, as htslib fills them."""
FIXED = 20
"""Bytes of a record before the number of its people."""
END_OF_FILE = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")

_CODES = np.arange(2 * CODES_PER_DOSAGE + 1)
_MILLI = np.rint(1000 * _CODES / CODES_PER_DOSAGE).astype(np.int64)
_TWO = np.maximum(_MILLI - 1000, 0)
_ONE = _MILLI - 2 * _TWO
GENOTYPE = np.where(_CODES[:, None] >= CODES_PER_DOSAGE * np.array([1.5, 0.5]), 5, 3).astype(np.int8)
"""0|0, 0|1 or 1|1, the nearest to the dosage: (allele + 1) << 1 | phased."""
DOSAGE = (_MILLI / 1000).astype("<f4")
PROBABILITIES = (np.column_stack([1000 - _ONE - _TWO, _ONE, _TWO]) / 1000).astype("<f4")


def _integer(value: int) -> bytes:
    for kind, form, limit in ((1, "<b", 1 << 7), (2, "<h", 1 << 15)):
        if -limit + 8 <= value < limit:
            return bytes([0x10 | kind]) + struct.pack(form, value)
    return b"\x13" + struct.pack("<i", value)


def _described(count: int, kind: int) -> bytes:
    return bytes([count << 4 | kind]) if count < 15 else bytes([0xF0 | kind]) + _integer(count)


def _text(value: str) -> bytes:
    return _described(len(value), CHARACTER) + value.encode()


def _header(chromosomes: list[str], samples: list[str]) -> bytes:
    lines = ["##fileformat=VCFv4.2", '##FILTER=<ID=PASS,Description="All filters passed",IDX=0>']
    for kind, fields in (("INFO", INFO), ("FORMAT", FORMAT)):
        lines += [f'##{kind}=<ID={name},Number={number},Type={type_},Description="{text}",IDX={INDEX[name]}>' for name, (number, type_, text) in fields.items()]
    lines += [f"##contig=<ID={name},length=250000000,IDX={number}>" for number, name in enumerate(chromosomes)]
    text = "\n".join([*lines, "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *samples])]).encode() + b"\n\0"
    return b"BCF\x02\x02" + struct.pack("<I", len(text)) + text


def site(position: int, ref: str, alt: str, identifier: str, r2: float, sv_length: int | None) -> bytes:
    """A record's fields before its people, but for the two lengths and the number of people (``Batch.write``): one contig a file."""
    info = [_integer(INDEX["ID"]) + _text(identifier), _integer(INDEX["INFO"]) + _described(1, FLOAT) + struct.pack("<f", r2)]
    if sv_length is not None:
        info.append(_integer(INDEX["SVLEN"]) + _integer(sv_length))
    fixed = struct.pack("<iiiII", 0, position - 1, len(ref), MISSING_FLOAT, 2 << 16 | len(info))
    return fixed + _described(0, CHARACTER) + _text(ref) + _text(alt) + _integer(INDEX["PASS"]) + b"".join(info)


class Batch:
    """One BCF file of some people on one chromosome."""

    def __init__(self, path: Path, chromosome: str, samples: list[str]) -> None:
        self.file, self.people, self.waiting = open(path, "wb"), len(samples), b""
        self.keys = [_integer(INDEX[name]) + _described(count, kind) for name, count, kind in (("GT", 2, INT8), ("DS", 1, FLOAT), ("GP", 3, FLOAT))]
        self.width = sum(map(len, self.keys)) + self.people * (GENOTYPE[0].nbytes + DOSAGE[0].nbytes + PROBABILITIES[0].nbytes)
        self._compressed(_header([chromosome], samples), whole=True)

    def _compressed(self, data: bytes, whole: bool) -> None:
        self.waiting += data
        end = len(self.waiting) if whole else len(self.waiting) // MOST_IN_BLOCK * MOST_IN_BLOCK
        for start in range(0, end, MOST_IN_BLOCK):
            block = self.waiting[start : min(start + MOST_IN_BLOCK, end)]
            packer = zlib.compressobj(1, zlib.DEFLATED, -15)
            packed = packer.compress(block) + packer.flush()
            self.file.write(bytes.fromhex("1f8b08040000000000ff060042430200") + struct.pack("<H", len(packed) + 25) + packed + struct.pack("<II", zlib.crc32(block), len(block)))
        self.waiting = self.waiting[end:]

    def write(self, sites: list[bytes], codes: np.ndarray) -> None:
        """Adds the records of ``sites`` (``site``) with their people's ``codes`` [records, people]."""
        count = struct.pack("<I", len(FORMAT) << 24 | self.people)
        genotype, dosage, probabilities = (np.take(table, codes, axis=0) for table in (GENOTYPE, DOSAGE, PROBABILITIES))
        pieces = []
        for row, front in enumerate(sites):
            shared = front[:FIXED] + count + front[FIXED:]
            pieces += [struct.pack("<II", len(shared), self.width), shared, self.keys[0], genotype[row].tobytes(), self.keys[1], dosage[row].tobytes(), self.keys[2], probabilities[row].tobytes()]
        self._compressed(b"".join(pieces), whole=False)

    def close(self) -> None:
        self._compressed(b"", whole=True)
        self.file.write(END_OF_FILE)
        self.file.close()
