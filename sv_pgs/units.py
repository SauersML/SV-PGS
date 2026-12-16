"""Finished work that a stopped run goes on from. A unit is a folder that holds its files and one record, RECORD, written last: with
the record it is whole, without it it is not there. The record names each fact the unit was made from by its digest, so a
unit of other facts is never read as the one asked for, and each file's size. A name that starts with "." is work under way or being removed: no reader and no mirror (``run_mirror``) sees it.

The fit keeps its units outside the fit step, a folder an arm: models/<model>/, each finished model, and for the group of models being
fitted <group>/stage0/, farfield/, band/ and codes/, the products it can make again exactly but only in hours."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sv_pgs.artifact import named_digest
from sv_pgs.progress import log

RECORD = "_COMPLETE.json"
UNIT_VERSIONS = {"stage0": 1, "farfield": 1, "band": 1, "codes": 1}
"""The version of what each producer of the fit's units makes. Raise it in the commit that makes the producer give something else for
the same inputs, and in no other: the facts hold no source code, so a restarted fit would go on from what the old code made. A
finished model's facts hold the package's source instead (``fit_model.fit_identity``)."""


def digest(value: Any) -> str:
    """The SHA-256 of an array's dtype, shape and bytes, or of any other value's JSON."""
    if isinstance(value, np.ndarray):
        return named_digest({"value": value})
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def facts(parts: Mapping[str, Any]) -> dict[str, str]:
    return {name: digest(value) for name, value in parts.items()}


def read_record(place: Path) -> dict[str, Any] | None:
    """The record of the unit at ``place``, or None where there is no whole one."""
    try:
        record: dict[str, Any] = json.loads((place / RECORD).read_text(encoding="utf-8"))
        return record if all((place / name).stat().st_size == size for name, size in record["files"].items()) else None
    except FileNotFoundError:
        return None


def sync(*paths: Path) -> None:
    """Bring each file, or each folder with all it holds, to the disk: a record written after it names nothing that a power cut takes."""
    for path in paths:
        for held in (path, *path.rglob("*")):
            descriptor = os.open(held, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)


def write_record(place: Path, content: bytes) -> None:
    """Make the files in ``place`` a unit, once they are on the disk: one written through a memory map has its size before its bytes."""
    sync(place)
    aside = place / f".{RECORD}"
    aside.write_bytes(content)
    sync(aside)
    os.replace(aside, place / RECORD)


@dataclass(frozen=True)
class Unit:
    """The unit made from ``facts`` whose place is ``place``."""

    place: Path
    facts: Mapping[str, str]

    @classmethod
    def named(cls, folder: Path, facts: Mapping[str, str]) -> Unit:
        """One of the many in ``folder``, each at the digest of its facts."""
        return cls(folder / digest(dict(facts)), facts)

    def record(self) -> dict[str, Any] | None:
        """Its record where it is whole, else None."""
        record = read_record(self.place)
        return record if record is not None and record["facts"] == self.facts else None

    @property
    def build(self) -> str:
        """The id of this making of it, which a unit cut from it has among its facts."""
        record = self.record()
        if record is None:
            raise FileNotFoundError(f"{self.place} holds no whole unit of these facts.")
        return str(record["build"])

    def changed(self) -> str:
        """For the log, why it has to be made: which facts differ from those of the unit at its place."""
        record = read_record(self.place)
        if record is None:
            return "no whole one is there"
        return "changed: " + ", ".join(sorted(name for name in {*self.facts, *record["facts"]} if self.facts.get(name) != record["facts"].get(name)))

    @contextmanager
    def make(self, **values: Any) -> Iterator[Path]:
        """A hidden folder to write its files in. It then takes its place, with ``values`` in its record, and only then is what was
        there removed, which can take minutes. A failure leaves the place as it was."""
        self.place.parent.mkdir(parents=True, exist_ok=True)
        build = uuid.uuid4().hex
        aside = self.place.with_name(f".{self.place.name}.{build}")
        aside.mkdir()
        try:
            yield aside
            files = {path.relative_to(aside).as_posix(): path.stat().st_size for path in sorted(aside.rglob("*")) if path.is_file()}
            write_record(aside, json.dumps({"facts": dict(self.facts), "values": values, "build": build, "files": files}).encode())
            replaced = _hide(self.place) if self.place.exists() else None
            os.rename(aside, self.place)
            if replaced is not None:
                remove_tree(replaced)
        finally:
            if aside.exists():
                discard(aside)


def _hide(path: Path) -> Path:
    """``path`` under a name no reader sees; its own is free at once."""
    aside = path.with_name(f".{path.name.lstrip('.')}.{uuid.uuid4().hex}.released")
    os.rename(path, aside)
    return aside


def discard(path: Path) -> None:
    """Remove ``path``, hidden first, so that nothing reads it half removed."""
    aside = _hide(path)
    if aside.is_dir():
        remove_tree(aside)
    else:
        aside.unlink()


def empty(folder: Path) -> None:
    """Remove what is in ``folder``, but not the folder: it tells the run mirror that this disk is done with what its copy still holds."""
    for path in sorted(folder.iterdir()) if folder.is_dir() else ():
        discard(path)


def clean(folder: Path) -> None:
    """Remove the work under way that a stopped process left in ``folder``."""
    for path in sorted(folder.rglob(".*")):
        if path.exists():
            discard(path)


def remove_tree(directory: Path) -> None:
    """Remove ``directory``, after the reference cycles that can hold memory maps of its files are collected.

    NFS keeps a removed file, and with it the directory, for as long as something maps it. Nothing needs the directory
    any more, so what cannot be removed is named and left, and ends no fit."""
    gc.collect()
    left: list[str] = []
    shutil.rmtree(directory, onexc=lambda _call, path, error: left.append(f"{path} ({error})"))
    if left:
        log(f"could not remove {directory}, which is no longer needed; still there: {left[0]}")


@dataclass(frozen=True)
class CodeCache:
    """Where ``store_block_source.StoreGenotypeBlockSource`` keeps each LD block's signed codes of the store whose content digest is
    ``store_key``: a unit a block in ``folder``. A unit holds no device, mean or scale, so it serves every card."""

    folder: Path
    store_key: str

    def names(self, block_rows: Sequence[NDArray[Any]], samples: NDArray[Any], padded_samples: int) -> list[dict[str, str]]:
        """Each block's facts."""
        shared = facts({"store": self.store_key, "samples": samples, "padded_samples": padded_samples, "version": UNIT_VERSIONS["codes"]})
        return [{**shared, "rows": digest(rows)} for rows in block_rows]

    def file(self, named: Mapping[str, str]) -> Path | None:
        """The block's file of codes where its unit is whole."""
        unit = Unit.named(self.folder, named)
        return None if unit.record() is None else unit.place / "codes.npy"

    def save(self, named: Mapping[str, str], codes: NDArray[Any]) -> None:
        with Unit.named(self.folder, named).make() as folder:
            np.save(folder / "codes.npy", codes, allow_pickle=False)
