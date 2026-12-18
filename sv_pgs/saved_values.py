"""Values as two files: the form as JSON, and all arrays one behind the other, never a pickle. ``stage2_wiring.fit_models`` keeps each finished model
(``trait_fit.ModelFit``) as a unit (``units``) that holds them, its draw law included, and ``fit_journal`` what a model under way goes on from."""
from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from enum import Enum
from importlib import import_module
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from sv_pgs.memory_broker import HOST_PIECE_BYTES

FORM, ARRAYS = "form.json", "arrays.bin"
_PACKAGE = "sv_pgs."
Memory = Callable[[tuple[int, ...], Any], np.ndarray]
"""Room for an array of a shape and a kind."""
_COLLECTIONS = {kind.__name__: kind for kind in (tuple, list, set, frozenset)}


def _kind(value: Any) -> str:
    kind = type(value)
    if not kind.__module__.startswith(_PACKAGE):
        raise TypeError(f"a result holds no {kind.__name__}")
    return f"{kind.__module__.removeprefix(_PACKAGE)}.{kind.__qualname__}"


def _named_kind(name: str) -> Any:
    module, _, kind = name.rpartition(".")
    return getattr(import_module(_PACKAGE + module), kind)


def encode(value: Any, keep: Callable[[np.ndarray], Any], other: Callable[[Any], Any] = lambda _value: None) -> Any:
    """``value`` as JSON. ``keep`` puts an array away and returns its name; ``other`` names a value that is kept elsewhere, and returns None for any other."""

    def encoded(value: Any) -> Any:
        if value is None or type(value) in (str, bool, int, float):
            return value
        if (elsewhere := other(value)) is not None:
            return {"other": elsewhere}
        if isinstance(value, np.generic):
            return {"number": value.item(), "dtype": value.dtype.str}
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise ValueError("a result's arrays cannot contain Python objects")
            return {"array": keep(value)}
        if isinstance(value, Enum):
            return {"enum": _kind(value), "value": value.value}
        if dataclasses.is_dataclass(value):
            return {"made": _kind(value), "fields": {field.name: encoded(getattr(value, field.name)) for field in dataclasses.fields(value) if field.init}}
        if type(value) is dict:
            return {"dict": [[encoded(name), encoded(entry)] for name, entry in value.items()]}
        kind = type(value).__name__
        if _COLLECTIONS.get(kind) is not type(value):
            raise TypeError(f"a result holds no {kind}")
        return {kind: [encoded(entry) for entry in (sorted(value) if isinstance(value, (set, frozenset)) else value)]}

    return encoded(value)


def decode(value: Any, array: Callable[[Any], np.ndarray], other: Callable[[Any], Any] = lambda _name: None) -> Any:
    """The value that ``encode`` gave as ``value``; ``array`` and ``other`` find what is under a name."""

    def decoded(value: Any) -> Any:
        match value:
            case {"other": name}:
                return other(name)
            case {"number": number, "dtype": dtype}:
                return np.dtype(dtype).type(number)
            case {"array": name}:
                return array(name)
            case {"enum": kind, "value": own}:
                return _named_kind(kind)(own)
            case {"made": kind, "fields": fields}:
                return _named_kind(kind)(**{name: decoded(entry) for name, entry in fields.items()})
            case {"dict": entries}:
                return {decoded(name): decoded(entry) for name, entry in entries}
            case dict():
                (kind, entries), = value.items()
                return _COLLECTIONS[kind](decoded(entry) for entry in entries)
        return value

    return decoded(value)


class Settled(np.ndarray):
    """The view of an array that nobody writes to any more where it is seen."""


class Laid(NamedTuple):
    """A value as its two files hold it: its ``form``, and its ``arrays`` in C order, each with the place where it begins."""

    form: str
    arrays: list[tuple[int, np.ndarray]]

    @property
    def nbytes(self) -> int:
        return sum(array.nbytes for _start, array in self.arrays)

    @property
    def copied_bytes(self) -> int:
        return sum(array.nbytes for _start, array in self.arrays if not isinstance(array, Settled))

    def copied(self) -> Laid:
        """The same in memory of its own, but for what is ``Settled``: what the value's arrays become later doesn't change it."""
        return self._replace(arrays=[(start, array if isinstance(array, Settled) else np.array(array, order="C")) for start, array in self.arrays])

    def write(self, folder: Path) -> None:
        with open(folder / ARRAYS, "wb") as file:
            for start, array in self.arrays:
                file.write(bytes(start - file.tell()))
                if array.flags.c_contiguous:
                    array.tofile(file)
                    continue
                rows = max(HOST_PIECE_BYTES // max(array[:1].nbytes, 1), 1)
                for first in range(0, len(array), rows):  # number by number it would keep every other thread waiting
                    np.array(array[first : first + rows], order="C").tofile(file)
        (folder / FORM).write_text(self.form, encoding="utf-8")


def laid(value: Any, settled: bool = False) -> Laid:
    """``settled``: all its arrays are."""
    arrays, end = list[tuple[int, np.ndarray]](), 0

    def keep(array: np.ndarray) -> list[Any]:
        nonlocal end
        start, order = end + -end % max(array.itemsize, 1), "F" if array.flags.f_contiguous and not array.flags.c_contiguous else "C"  # a number begins at a multiple of its size
        written = array.T if order == "F" else array
        arrays.append((start, written.view(Settled) if settled else written))
        end = start + array.nbytes
        return [start, array.dtype.str, order, *array.shape]

    return Laid(json.dumps(encode(value, keep)), arrays)


def write(folder: Path, value: Any) -> None:
    laid(value).write(folder)


def read(folder: Path, memory: Memory | None = None) -> Any:
    """The value that ``write`` put in ``folder``. ``memory`` makes room for each of its arrays, of a shape and a kind: ``np.empty``, or ``shared_arrays.shared`` where another process shall
    map them. Without it they stay in their file and are read where they are looked at, so they take no memory that another fit couldn't have. That is one map, since every
    map keeps a file open."""
    place = folder / ARRAYS
    with open(place, "rb") as file:
        arrays = np.memmap(place, mode="r") if memory is None and place.stat().st_size else np.empty(0, dtype=np.uint8)

        def array(kept: list[Any]) -> np.ndarray:
            start, kind, order, *shape = kept
            if memory is None:
                return np.ndarray(shape, dtype=kind, buffer=arrays, offset=start, order=order)
            values = memory(tuple(shape if order == "C" else reversed(shape)), kind)
            file.seek(start)
            file.readinto(values.reshape(-1).view(np.uint8))
            return values if order == "C" else values.T

        return decode(json.loads((folder / FORM).read_text(encoding="utf-8")), array)
