"""Results as files: JSON and arrays, never a pickle. ``stage2_wiring.fit_models`` keeps each finished model as one, its draw law included, and
``fit_journal`` what a model under way goes on from."""
from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from enum import Enum
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

_PACKAGE = "sv_pgs."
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


def write(path: Path, value: Any) -> None:
    arrays: dict[str, np.ndarray] = {}

    def keep(array: np.ndarray) -> str:
        name = f"array{len(arrays)}"
        arrays[name] = array
        return name

    encoded = json.dumps(encode(value, keep)).encode()
    np.savez(path, value=np.frombuffer(encoded, dtype=np.uint8), **arrays)


def read(path: Path) -> Any:
    """The value that ``write`` put at ``path``."""
    with np.load(path, allow_pickle=False) as archive:
        return decode(json.loads(archive["value"].tobytes()), archive.__getitem__)
