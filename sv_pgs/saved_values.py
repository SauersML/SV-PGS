"""Values as two files: the form as JSON, and all arrays one behind the other, never a pickle. ``stage2_wiring.fit_models`` keeps each finished model
(``saved_fit``) as a unit (``units``) that holds them, its draw law included, and ``fit_journal`` what a model under way goes on from."""
from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from enum import Enum
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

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


def write(folder: Path, value: Any) -> None:
    with open(folder / ARRAYS, "wb") as arrays:

        def keep(array: np.ndarray) -> list[Any]:
            arrays.write(bytes(-arrays.tell() % max(array.itemsize, 1)))  # a number begins at a multiple of its size
            start, order = arrays.tell(), "F" if array.flags.f_contiguous and not array.flags.c_contiguous else "C"
            (array.T if order == "F" else array).tofile(arrays)
            return [start, array.dtype.str, order, *array.shape]

        (folder / FORM).write_text(json.dumps(encode(value, keep)), encoding="utf-8")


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
