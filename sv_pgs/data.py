from __future__ import annotations

import struct
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from sv_pgs._typing import F32Array, I32Array, NDArray


class InputError(ValueError):
    """Something wrong with what the user gave, which the message alone explains (``cli`` prints it without a traceback)."""


def read_arrays(path: str | Path, names: Sequence[str], optional: Sequence[str] = ()) -> dict[str, NDArray]:
    """The arrays of an NPZ file that must hold ``names``, may hold ``optional`` and holds nothing else."""
    known = {*names, *optional}
    try:
        with np.load(path, allow_pickle=False) as archive:
            held = set(archive.files)
            if set(names) <= held <= known:
                return {name: archive[name] for name in held}
    except (ValueError, AttributeError, TypeError) as error:
        raise InputError(f"{path} is not an NPZ file of plain arrays: {error}") from error
    raise _other_names(path, held, names, optional)


def _other_names(path: str | Path, held: set[str], names: Sequence[str], optional: Sequence[str] = ()) -> InputError:
    also = f" and may hold {sorted(optional)}" if optional else ""
    return InputError(
        f"{path} must hold {sorted(names)}{also}, nothing else; missing {sorted(set(names) - held)}, not expected {sorted(held - {*names, *optional})}."
    )


_ENTRY = struct.Struct("<4s5H3I2H")
"""What a ZIP archive has before each entry's name, last the lengths of the name and of the fields after it (APPNOTE 4.3.7)."""
_ALIGNMENT_FIELD = 0xD935
"""The field after a name that only fills up to where the data should begin, as Android's zipalign writes it."""


def write_archive(handle: BinaryIO, arrays: Mapping[str, NDArray]) -> None:
    """``arrays`` as the NPZ file ``numpy.savez`` writes, except that the numbers of each begin at a multiple of 64 bytes, for ``map_archive``."""
    with zipfile.ZipFile(handle, "w") as archive:
        for name, values in arrays.items():
            entry = zipfile.ZipInfo(f"{name}.npy")
            entry.CRC = 0  # as opening it will set it: the header's length is asked before
            field = struct.Struct("<HH")
            filled = -(handle.tell() + len(entry.FileHeader(zip64=True)) + field.size) % np.lib.format.ARRAY_ALIGN
            entry.extra = field.pack(_ALIGNMENT_FIELD, filled) + bytes(filled)
            with archive.open(entry, "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(values), version=(1, 0), allow_pickle=False)


def map_archive(path: str | Path, names: Sequence[str]) -> dict[str, NDArray]:
    """The arrays of an NPZ file that ``write_archive`` wrote and that must hold just ``names``. They are parts of one map of the file, whose pages the system
    takes back when it needs the memory. What is written to them stays in memory."""
    whole, arrays = np.memmap(path, dtype=np.uint8, mode="c"), {}
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            with archive.open(entry) as member:
                np.lib.format.read_magic(member)
                shape, by_columns, dtype = np.lib.format.read_array_header_1_0(member)
                *_fixed, name, fields = _ENTRY.unpack_from(whole, entry.header_offset)
                start = entry.header_offset + _ENTRY.size + name + fields + member.tell()
            arrays[entry.filename.removesuffix(".npy")] = np.ndarray(shape, dtype, whole, start, order="F" if by_columns else "C")
    if arrays.keys() != set(names):
        raise _other_names(path, set(arrays), names)
    return arrays


@dataclass(slots=True)
class TieMap:
    """The variants with their duplicates merged: ``kept_indices`` are the groups' representatives, ``original_to_reduced`` each
    variant's group, ``signs`` +1 for a copy of the representative and -1 for a negated copy."""
    kept_indices: I32Array
    original_to_reduced: I32Array
    signs: F32Array
