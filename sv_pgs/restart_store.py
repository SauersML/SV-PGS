"""The fit's restart store: what a preempted fit resumes from, outside the fit step's keyed directory.

A whole-genome fit spends its first hours on products it can make again exactly: Stage 0's statistics and LD store
(43-50 minutes and 150-169 GB on All of Us whole-genome arms [real]), the far-field scale, the summary band (9-14
minutes, 82-98 GB [real]) and the training samples' signed genotype codes the devices hold (a 20-minute read of the
547 GB store [real]). Then empirical Bayes runs for hours. A Spot preemption took all of it, and a step key changed by
any edit (the fit step is keyed by its code) took the completed models too. This store keeps each of these products and
each completed model as a unit keyed by exactly what determines it, so a restarted fit makes only what it lacks. A model
stopped before it was complete goes on after its last finished stage of the empirical Bayes or order of the mode
search (``Kept``), to the same fit:

- **sealed units** (``build``): ``<kind>/<key>/`` with every file closed before ``MANIFEST`` is written and the
  directory renamed into place, the manifest naming each file's size. Stage 0 (``stage0``: its arrays,
  ``save_statistics``, beside its LD files), the far-field scale (``farfield``), the band (``band``), each LD
  block's codes (``codes``) and each finished stage and order (``eb``). A unit is immutable: one made again under its key replaces nothing that is whole.
- **mutable units** (``mutable``): ``<kind>/<key>/`` whose files each check themselves and are replaced atomically:
  each completed model's engine checkpoint (``checkpoints``: ``fit_checkpoint``).

A key is the digest of named parts (``facts``), each part's own digest recorded in the manifest, so a unit made again
says which part changed (``explain``). The parts are the inputs and the source of the code that produces the bytes,
never more (``step_code.UNIT_ROOTS``: what its producers reach), so an engine edit keeps Stage 0 and an
edit to Stage 0 never reuses a stale one. Each unit belongs to a group (the
LD-sharing group of models it serves, or ``REQUEST`` for the request's completed models): a group's units are
released (``release``) once its models are checkpointed, and a newer unit of a kind supersedes the group's older ones.

The run mirror (``run_mirror``) carries the store between jobs: sealed units payload first and manifest last, and
never replaces a whole remote unit; the fit itself never touches the bucket, so publishing a unit is a local rename
and its upload overlaps the fit. No unit holds a participant-level value outside the run's own disk and mirror.
"""
from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import os
import shutil
import tempfile
import uuid
import zipfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sv_pgs.artifact import named_digest
from sv_pgs.fit_checkpoint import load_checkpoint, save_checkpoint, value_digest
from sv_pgs.progress import log

FORMAT = "svpgs-restart-unit-v1"
MANIFEST = "UNIT.json"
"""A unit's manifest, written last: its format, kind, key, group, facts, values, build id and (sealed) file sizes."""
REQUEST = "request"
"""The group of the request's completed models, which no group's release removes."""
KINDS = ("stage0", "farfield", "band", "codes", "eb", "checkpoints")
"""The units' kinds, each a directory of the store (the module docstring); nothing else in it is the store's."""
STATISTICS = "statistics.npz"


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------


def _part(value: Any) -> str:
    """One named part's digest: a string's bytes, a scalar's JSON, or an array's dtype, shape and bytes."""
    if isinstance(value, str):
        return hashlib.sha256(value.encode()).hexdigest()
    if value is None or isinstance(value, (bool, int, float)):
        return hashlib.sha256(json.dumps(value).encode()).hexdigest()
    return named_digest({"value": np.asarray(value)})


def facts(parts: Mapping[str, Any]) -> dict[str, str]:
    """Each named part as its own digest, in name order (a float by its repr, which reads back exactly)."""
    return {name: _part(parts[name]) for name in sorted(parts)}


def unit_key(named: Mapping[str, str]) -> str:
    """The unit's key: the digest of its facts, names and values separated so neither can run into the next."""
    return hashlib.sha256(json.dumps(dict(named), sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------


class RestartStore:
    """One fit's restart units under ``directory`` (the module docstring): ``<kind>/<key>/`` with ``MANIFEST``. Names
    starting with "." are work in progress or released, which every reader and the mirror ignore."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    @staticmethod
    def _record(path: Path) -> dict | None:
        """The unit at ``path``'s manifest where it is whole: the format, its own kind and key, and every sealed file
        at its recorded size (a relative path inside the unit); None otherwise."""
        try:
            record = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
            if record["format"] != FORMAT or record["kind"] != path.parent.name or record["key"] != path.name:
                return None
            if record["files"] is not None:
                for name, size in record["files"].items():
                    relative = Path(name)
                    if relative.is_absolute() or ".." in relative.parts or name == MANIFEST or (path / relative).stat().st_size != size:
                        return None
            return record
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def units(self, kind: str) -> list[tuple[Path, dict]]:
        """Every whole unit of ``kind``, in key order."""
        parent = self.directory / kind
        if not parent.is_dir():
            return []
        found = [(path, self._record(path)) for path in sorted(parent.iterdir()) if path.is_dir() and not path.name.startswith(".")]
        return [(path, record) for path, record in found if record is not None]

    def unit(self, kind: str, key: str) -> tuple[Path, dict] | None:
        """The whole unit ``kind``/``key``, or None."""
        path = self.directory / kind / key
        record = self._record(path) if path.is_dir() else None
        return None if record is None else (path, record)

    def explain(self, kind: str, group: str, named: Mapping[str, str]) -> None:
        """Log why ``group``'s ``kind`` is made again: the parts that differ from its earlier unit's, or that there is none."""
        earlier = [record for _path, record in self.units(kind) if record["group"] == group]
        if not earlier:
            log(f"restart store: {kind} of {group}: no earlier unit; making it")
            return
        for record in earlier:
            changed = sorted(name for name in set(named) | set(record["facts"]) if named.get(name) != record["facts"].get(name))
            log(f"restart store: {kind} of {group} made again: {', '.join(changed) or 'its values'} changed since unit {record['key'][:16]}")

    def _install(self, staging: Path, record: dict) -> Path:
        """Write ``record`` into ``staging`` last and rename it into place; a whole unit already there stays."""
        manifest = staging / MANIFEST
        temporary = staging / f".{MANIFEST}"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(record, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, manifest)
        target = self.directory / record["kind"] / record["key"]
        if target.exists():
            if self._record(target) is not None:
                discard(staging)
                return target
            discard(target)
        os.rename(staging, target)
        return target

    @contextmanager
    def build(self, kind: str, key: str, *, group: str, named: Mapping[str, str], values: Mapping[str, Any] | None = None,
              supersede: bool = True) -> Iterator[Path]:
        """A hidden directory to make sealed unit ``kind``/``key`` in; on a clean exit its files are recorded with
        their sizes, the manifest written last and the directory renamed into place (``unit``), and, with
        ``supersede``, ``group``'s other units of the kind are released. A failure leaves no unit and removes its work."""
        parent = self.directory / kind
        parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{key[:16]}.", dir=parent))
        try:
            yield staging
            files = {
                path.relative_to(staging).as_posix(): path.stat().st_size
                for path in sorted(staging.rglob("*")) if path.is_file()
            }
            self._install(staging, {
                "format": FORMAT, "kind": kind, "key": key, "group": group, "facts": dict(named), "values": dict(values or {}),
                "id": uuid.uuid4().hex, "files": files,
            })
        finally:
            if staging.exists():
                discard(staging)
        if supersede:
            self._supersede(kind, key, group)

    def mutable(self, kind: str, key: str, *, group: str, named: Mapping[str, str], supersede: bool = False) -> Path:
        """Mutable unit ``kind``/``key``'s directory, made (empty, with its manifest) where it is not whole; with
        ``supersede``, ``group``'s other units of the kind are released, also where it was whole already (a stop, or a
        restore of a push cut short, can leave the older beside it)."""
        found = self.unit(kind, key)
        if found is not None:
            path = found[0]
        else:
            parent = self.directory / kind
            parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=f".{key[:16]}.", dir=parent))
            path = self._install(staging, {
                "format": FORMAT, "kind": kind, "key": key, "group": group, "facts": dict(named), "values": {},
                "id": uuid.uuid4().hex, "files": None,
            })
        if supersede:
            self._supersede(kind, key, group)
        return path

    def _supersede(self, kind: str, key: str, group: str) -> None:
        for path, record in self.units(kind):
            if record["group"] == group and path.name != key:
                log(f"restart store: {kind} {path.name[:16]} of {group} superseded by {key[:16]}")
                discard(path)

    def release(self, group: str | None = None) -> None:
        """Remove ``group``'s units of every kind (None: every group's but ``REQUEST``'s): its models are
        checkpointed, so nothing reads them again. The mirror removes their remote copies at its next push."""
        for kind in KINDS:
            for path, record in self.units(kind):
                if record["group"] == group or (group is None and record["group"] != REQUEST):
                    discard(path)

    def clean(self) -> None:
        """Remove work in progress a stopped process left (hidden entries: an unfinished unit, a released one, an
        archive's temporary); only one fit writes a store at a time."""
        for parent in (self.directory / kind for kind in KINDS):
            if not parent.is_dir():
                continue
            for path in parent.iterdir():
                if path.name.startswith("."):
                    discard(path)
                elif path.is_dir():
                    for inner in path.iterdir():
                        if inner.name.startswith("."):
                            discard(inner)


@dataclass(frozen=True)
class Kept:
    """The finished parts of one fit: each a function of its start alone, sealed as it ends under the digest of that start
    and of ``fit`` (what all of them share, the engine's source among it), and read instead of run where it is there."""

    store: RestartStore
    group: str
    fit: str

    def __call__(self, part: str, start: Any, run: Callable[[], Any]) -> Any:
        named = facts({"fit": self.fit, "part": part, "start": value_digest(start)})
        key = unit_key(named)
        found = self.store.unit("eb", key)
        if found is not None:
            try:
                value = load_checkpoint(found[0] / "part.npz", key)
                log(f"restart store: {part} of {self.group} was finished before the stop: read, not run again")
                return value
            except (OSError, EOFError, KeyError, RuntimeError, ValueError, zipfile.BadZipFile) as error:
                # What a damaged archive raises, by where the damage is. Left in place it would end every later attempt
                # the same way.
                log(f"restart store: {part} of {self.group} was finished before the stop but is damaged ({error}): run again")
                discard(found[0])
        value = run()
        with self.store.build("eb", key, group=self.group, named=named, supersede=False) as directory:
            save_checkpoint(directory / "part.npz", value, key)
        return value


def remove_tree(directory: Path) -> None:
    """Remove ``directory``, after the reference cycles that can hold memory maps of its files are collected.

    NFS keeps a removed file, and with it the directory, for as long as something maps it. Nothing needs the directory
    any more, so what cannot be removed is named and left, and ends no fit."""
    gc.collect()
    left: list[str] = []
    shutil.rmtree(directory, onexc=lambda _call, path, error: left.append(f"{path} ({error})"))
    if left:
        log(f"could not remove {directory}, which is no longer needed; still there: {left[0]}")


def discard(path: Path) -> None:
    """Hide ``path`` first (a rename: no reader sees it half removed, and its name is free at once), then remove it."""
    aside = path.with_name(f".released.{path.name.lstrip('.')}.{uuid.uuid4().hex}") if not path.name.startswith(".released.") else path
    os.rename(path, aside)
    if aside.is_dir():
        remove_tree(aside)
    else:
        aside.unlink()


@dataclass(frozen=True)
class CodeCache:
    """Where ``store_block_source.StoreGenotypeBlockSource`` keeps each LD block's signed codes: ``store``'s ``codes``
    units of ``group``, keyed with ``store_key`` (the store's content digest, ``artifact.store_digest``)."""

    store: RestartStore
    group: str
    store_key: str


# ---------------------------------------------------------------------------
# Stage 0's statistics
# ---------------------------------------------------------------------------


def save_statistics(directory: Path, statistics: Any) -> None:
    """Stage 0's arrays beside its LD files (``directory``/ld): every field with its stored dtype and exact values, the
    tie map as its three arrays and the boundaries' cut costs per chromosome, never a pickle."""
    ties, boundaries = statistics.tie_map, statistics.boundaries
    arrays = {
        field.name: np.asarray(getattr(statistics, field.name)) for field in dataclasses.fields(statistics)
        if field.name not in ("ld", "tie_map", "boundaries")
    }
    arrays.update(tie_kept=ties.kept_indices, tie_reduced=ties.original_to_reduced, tie_signs=ties.signs)
    arrays.update({f"boundary_{field.name}": np.asarray(getattr(boundaries, field.name)) for field in dataclasses.fields(boundaries)
                   if field.name not in ("cut_costs", "chromosomes")})
    arrays["boundary_chromosomes"] = np.array(list(boundaries.chromosomes), dtype=np.str_)
    names = sorted(boundaries.cut_costs)
    arrays["cut_names"] = np.array(names, dtype=np.str_)
    arrays.update({f"cut{index}": np.asarray(boundaries.cut_costs[name]) for index, name in enumerate(names)})
    np.savez(directory / STATISTICS, **arrays)


def load_statistics(directory: Path) -> Any:
    """The statistics ``save_statistics`` wrote in ``directory``, its LD store opened from ``directory``/ld."""
    from sv_pgs.genotype_statistics import GenotypeSufficientStatistics, LdGramStore
    from sv_pgs.ld_partition import LdBlockBoundaries
    from sv_pgs.data import TieMap

    with np.load(directory / STATISTICS, allow_pickle=False) as saved:
        arrays = {name: np.array(saved[name]) for name in saved.files}
    ties = TieMap(arrays.pop("tie_kept"), arrays.pop("tie_reduced"), arrays.pop("tie_signs"))
    names = [str(name) for name in arrays.pop("cut_names").tolist()]
    boundary = {
        "cut_costs": {name: arrays.pop(f"cut{index}") for index, name in enumerate(names)},
        "chromosomes": tuple(str(name) for name in arrays.pop("boundary_chromosomes").tolist()),
    }
    for field in dataclasses.fields(LdBlockBoundaries):
        if field.name not in boundary:
            boundary[field.name] = arrays.pop(f"boundary_{field.name}")
    boundary["block_cap"], boundary["forced_cuts"] = int(boundary["block_cap"]), int(boundary["forced_cuts"])
    arrays["sample_count"], arrays["covariate_rank"] = int(arrays["sample_count"]), int(arrays["covariate_rank"])
    return GenotypeSufficientStatistics(**arrays, tie_map=ties, boundaries=LdBlockBoundaries(**boundary), ld=LdGramStore(directory / "ld"))
