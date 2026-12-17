"""The runner: a step's key, its checkpoint, and a finished step found again, on this disk or in a mirror."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Mapping, Sequence

from all_of_us.bucket import Remote, download
from all_of_us.config import WorkspaceBindings, WorkspaceConfig
from sv_pgs import all_of_us
from sv_pgs.all_of_us import resolve_disease_definition, resolve_measurement_definition
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.content_identity import file_digest, record_restored, require_whole_vcf
from sv_pgs.dosage_store import DosageStore
from sv_pgs.phase_timer import GB, timing
from sv_pgs.units import sync

LOGGER = logging.getLogger(__name__)

STEP_NAMES = ("samples", "store", "phenotypes", "cohort", "measurement", "direct_sv", "fit", "score", "report", "effects", "export")
STEP_VERSIONS = {
    "samples": 2, "store": 3, "store of truth_calls": 2, "phenotypes of diseases": 2, "phenotypes of traits": 3, "cohort": 1,
    "measurement": 3, "direct_sv": 4, "fit": 36, "score": 2, "report": 4, "effects": 5, "export": 2,
}
"""The version of what each step writes, in its key. Raise it in the commit that makes the step write something else from the same
inputs, and in no other: without that, a run goes on from what the old code wrote. "<step> of <key>" is the version of what the step
makes of that key of the config, in the key of the runs that set it: a change to how diseases are prepared makes no trait's run
again, and one to how truth calls are stored no run without them."""
COMPLETE_FILE = "_COMPLETE.json"
KEY_FILE = "_KEY"
RESTORING = ".restoring"
DIRECTORIES = ".directories.json"
"""Beside a mirrored step, its directories, which Cloud Storage keeps only as the prefixes of objects: an empty one is
made again from this list."""
CARRIED = STEP_NAMES[: STEP_NAMES.index("fit")]
"""The steps before the fit. Runs of other traits share them by key, so a run also finds them in the runs it is based on."""
BASES = ".bases"
"""In a run's mirror, an empty object .bases/<bucket>/<prefix> for each run that one of its steps was found in, so that a
listing of the bucket shows which runs that one must outlive."""
RESTART_DIRECTORY = "restart"
"""In a run directory, a folder for each arm of what a stopped fit goes on from (``sv_pgs.units``)."""
BATCHES = "batches"
"""The folder of a score or effects step's units (``score.batch_unit``)."""
FINISH_INPUTS = ("samples", "cohort")
"""The steps before the fit whose files a finishing run reads: the samples step's, which the store's key reads
(``store._store_sample_layout``), and the cohort (``read_cohort``); of the others it reads only their COMPLETE_FILE, for
their keys (``all_of_us.mirror.restore``'s ``finishing``)."""


def json_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def genotype_file_fingerprint(path: Path) -> tuple[int, str]:
    """Size and complete content hash of a file that is whole. Nothing later would notice the records that a cut file has lost."""
    require_whole_vcf(path)
    return path.stat().st_size, file_digest(path)


def each(identity: Callable[[Path], Any], paths: Sequence[Path]) -> list[Any]:
    """``identity`` of each of ``paths``, in their order, as many at a time as the storage client keeps connections: on a bucket
    mount each file is a request. The ``timing`` line gives the files and the slowest one's seconds."""
    from requests.adapters import DEFAULT_POOLSIZE

    if not paths:
        return []

    def timed(path: Path) -> tuple[Any, float]:
        started = time.perf_counter()
        return identity(path), time.perf_counter() - started

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(len(paths), len(os.sched_getaffinity(0)), DEFAULT_POOLSIZE)) as pool:
        identities = list(pool.map(timed, paths))
    timing(identity.__name__.lstrip("_"), time.perf_counter() - started, files=len(paths), slowest=max(seconds for _value, seconds in identities))
    return [value for value, _seconds in identities]


def utc() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def write_json(path: Path, value: Any) -> None:
    """Write JSON atomically: a reader sees the old file or the whole new one, also after a power cut."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    sync(temporary)
    os.replace(temporary, path)


def write_marker(config: WorkspaceConfig, step: str, event: str) -> None:
    """An empty marker file named by time, step and event, never by a value computed from data. One that cannot be written is
    logged, and the run goes on."""
    if config.marker_directory is None:
        return
    try:
        config.marker_directory.mkdir(parents=True, exist_ok=True)
        (config.marker_directory / f"{utc()}_{step}_{event}").touch()
    except OSError as error:
        LOGGER.warning("workspace pipeline: marker %s_%s not written: %s", step, event, error)


def set_aside(directory: Path, key: str) -> None:
    target = directory.with_name(f"{directory.name}.superseded-{key[:16]}")
    if target.exists():
        target = directory.with_name(f"{target.name}-{utc()}")
    LOGGER.info("workspace pipeline: %s was made from other inputs; kept as %s", directory.name, target.name)
    os.rename(directory, target)


def remove_own(path: Path, owner: Path) -> None:
    """Remove a file or directory this driver wrote inside ``owner``, refusing any path outside it."""
    if not path.resolve().is_relative_to(owner.resolve()):
        raise ValueError(f"refusing to remove {path}, which is outside {owner}.")
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


@dataclass(frozen=True)
class Disk:
    """A run directory, looked through for finished work the way a mirror is (``bucket.Remote``)."""

    root: Path

    @property
    def url(self) -> str:
        return str(self.root)

    def within(self, prefix: str) -> Disk:
        return Disk(self.root / prefix)

    def sizes(self, prefix: str) -> dict[str, int]:
        folder = self.root / prefix
        return {path.relative_to(self.root).as_posix(): path.stat().st_size for path in folder.rglob("*") if path.is_file()} if folder.is_dir() else {}

    def read(self, name: str) -> bytes | None:
        path = self.root / name
        return path.read_bytes() if path.is_file() else None


def key_at(place: Disk | Remote, step: str) -> str | None:
    """The key of what ``place`` holds of ``step``: a finished one's is in its COMPLETE_FILE, a begun one's in its KEY_FILE."""
    record = place.read(f"{step}/{COMPLETE_FILE}")
    if record is not None:
        return str(json.loads(record)["key"])
    begun = place.read(f"{step}/{KEY_FILE}")
    return None if begun is None else begun.decode()


@dataclass(frozen=True)
class Finished:
    """A finished step where it was found, with its COMPLETE_FILE there."""

    place: Disk | Remote
    record: bytes


def base_reference(url: str) -> str:
    """The name, in a run's mirror, of the run at ``url`` that it is based on (BASES)."""
    return f"{BASES}/{url.split('://', 1)[-1].strip('/')}"


def fetch_step(remote: Remote, step: str, record: bytes, run_directory: Path) -> None:
    """Bring a finished step, which has ``record`` at ``remote``, to this disk. It is downloaded aside and renamed at the end, so
    that it is here whole or not at all."""
    started = time.perf_counter()
    aside = run_directory / f"{step}{RESTORING}"
    if aside.exists():
        shutil.rmtree(aside)
    aside.mkdir()
    for directory in json.loads(remote.read(f"{step}{DIRECTORIES}") or "[]"):
        (aside / directory).mkdir(parents=True, exist_ok=True)
    held = remote.sizes(f"{step}/")
    paths = [aside / name.removeprefix(f"{step}/") for name in held]
    digests = download([(remote, name, path, size) for (name, size), path in zip(held.items(), paths)], hashed=True)
    # The record goes first where a step is taken away or written again, so with the same one before and after, all of it is one step.
    if f"{step}/{COMPLETE_FILE}" not in held or remote.read(f"{step}/{COMPLETE_FILE}") != record:
        raise RuntimeError(f"{step} changed at {remote.url} after this run found it there; start the run again.")
    # Each file's digest as its bytes were written, so a digest of this step's store reads none of them again.
    record_restored((path, digest) for path, digest in zip(paths, digests) if digest is not None)
    os.rename(aside, run_directory / step)
    timing("fetch", time.perf_counter() - started, step=step, files=len(held), gb=sum(held.values()) / GB)
    LOGGER.info("workspace pipeline: brought %s here from %s", step, remote.url)


@dataclass(slots=True)
class Run:
    config: WorkspaceConfig
    bindings: WorkspaceBindings
    budget: ComputeBudget
    keys: dict[str, str]
    """The key of each step this driver has come to, the one under way included."""
    store_chromosomes: tuple[str, ...] | None = None
    """The chromosomes this run's store step converts, or None for every one (``run_pipeline``'s ``store_shard``)."""
    fit_arms: tuple[str, ...] | None = None
    """The arms this run's fit step fits, or None for every one (``run_pipeline``'s ``fit_arms``)."""
    finish: bool = False
    """Whether this run only finishes the steps from the fit on from the parts its arms' runs left in it (``run_pipeline``'s
    ``finish``): it makes no step before the fit, fits nothing and reads no store."""
    repeats: frozenset[str] = frozenset()
    """The finished steps a person lets this run set aside and make again (``run_pipeline``'s ``refit``: the fit)."""
    parts: set[str] = field(default_factory=set)
    """The steps this driver stopped after their part (StepPart); each of ARM_PARTS then does its own part of its step."""
    store: DosageStore | None = None
    """The final store, opened once for the score and effects steps (``opened_store``) and closed with the run."""
    mirror: Remote | None = None
    """This run's copy in the workspace bucket (``all_of_us.mirror``)."""
    bases: tuple[Remote, ...] = ()
    """The mirrors of the runs this one is based on, which it only reads."""
    shared: Run | None = None
    """For a region's run, the run whose steps before the fit it reads."""
    elsewhere: dict[str, Finished] = field(default_factory=dict)
    """The finished steps that are not on this disk (``find``), until one is opened (``output``)."""

    def places(self, step: str) -> list[Disk | Remote]:
        """Where ``step`` of this run can lie, in the order they are looked through."""
        mirror = [] if self.mirror is None else [self.mirror]
        return [Disk(self.config.run_directory), *mirror, *(self.bases if step in CARRIED else ())]

    def find(self, step: str, key: str) -> Finished | None:
        """The finished ``step`` with ``key``, from the first place that holds it. Its files stay there until they are read."""
        for place in self.places(step):
            record = place.read(f"{step}/{COMPLETE_FILE}")
            if record is None or json.loads(record)["key"] != key:
                continue
            found = Finished(place, record)
            if not isinstance(place, Disk):
                self.elsewhere[step] = found
                LOGGER.info("workspace pipeline: %s is finished at %s", step, place.url)
                if self.mirror is not None and place is not self.mirror:
                    self.mirror.write(base_reference(place.url), b"")
            return found
        return None

    def output(self, step: str) -> Path:
        """The directory of ``step`` on this disk. One that was found elsewhere is brought here first."""
        if self.shared is not None and step in CARRIED:
            self.shared.output(step)
        found = self.elsewhere.get(step)
        if found is not None:
            fetch_step(found.place, step, found.record, self.config.run_directory)
            del self.elsewhere[step]
        return self.config.run_directory / step

    def file(self, path: str) -> Path:
        """A file or directory of a finished step, named by its ``path`` from the run directory."""
        step, _, inside = path.partition("/")
        return self.output(step) / inside

    def summary(self, step: str) -> dict[str, Any]:
        if self.shared is not None and step in CARRIED:
            return self.shared.summary(step)
        found = self.elsewhere.get(step)
        record = (self.output(step) / COMPLETE_FILE).read_bytes() if found is None else found.record
        return dict(json.loads(record)["summary"])


class StepPart(Exception):
    """A step body did the part of its work its run was given, and the step is not complete: its directory holds
    that part for another run (or a later one) to finish."""


@dataclass(frozen=True, slots=True)
class Step:
    name: str
    upstream: tuple[str, ...]
    inputs: Callable[[WorkspaceConfig], Any]
    body: Callable[[Run, Path], dict[str, Any]]
    key_reads: tuple[str, ...] = ()
    """The steps whose files ``inputs`` reads."""
    definitions: bool = False
    """Whether the step reads the run's trait definitions, which its key then holds (``_definition_entries``)."""
    if_finished: Callable[[WorkspaceConfig], str] | None = None
    """Set for a step no run makes again unasked once it is finished: what a person can do, and its cost (``_stop_before_repeating``)."""


def _definition_entries(config: WorkspaceConfig) -> list[str]:
    """The trait definitions the phenotypes step reads: each disease's, the lab measurements its criteria name, and each
    trait's. A definition added for one study moves no other run's key."""
    diseases = [resolve_disease_definition(name) for name in config.diseases]
    named = [all_of_us.resolve_lab_criterion_measurement(criterion) for definition in diseases for criterion in definition.lab_criteria]
    return [repr(definition) for definition in [*diseases, *named, *map(resolve_measurement_definition, config.traits)]]


def step_versions(step: Step, config: WorkspaceConfig) -> dict[str, int]:
    """The versions (``STEP_VERSIONS``) of what ``step`` writes for ``config``."""
    parts = {name: name.partition(" of ") for name in STEP_VERSIONS}
    return {name: STEP_VERSIONS[name] for name, (made_by, _of, key) in parts.items() if made_by == step.name and (not key or getattr(config, key))}


def step_key(step: Step, config: WorkspaceConfig, upstream: Mapping[str, str]) -> str:
    """The key of ``step``: the digest of its inputs, its versions, the trait definitions it reads and the keys of the steps it reads."""
    return json_digest({
        "step": step.name, "inputs": step.inputs(config), "upstream": {name: upstream[name] for name in step.upstream},
        "versions": step_versions(step, config), "definitions": _definition_entries(config) if step.definitions else [],
    })


ARM_PARTS = ("score", "effects")
"""The steps after the fit that a run fitting some arms (``run_pipeline``'s ``fit_arms``) does its part of when its fit
stops after its own arms: each scores or summarizes those arms while the store is on the run's disk, and stops after
that part, which the run holding every arm finishes from with no store."""
