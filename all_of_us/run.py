"""The runner: a step's key, its checkpoint, and a finished step reused."""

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

from all_of_us.config import WorkspaceBindings, WorkspaceConfig
from sv_pgs import all_of_us
from sv_pgs.all_of_us import resolve_disease_definition, resolve_measurement_definition
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.content_identity import file_digest, require_whole_vcf
from sv_pgs.dosage_store import DosageStore
from sv_pgs.phase_timer import timing
from sv_pgs.units import sync

LOGGER = logging.getLogger(__name__)

STEP_NAMES = ("samples", "store", "phenotypes", "cohort", "measurement", "direct_sv", "fit", "score", "report", "effects", "export")
STEP_VERSIONS = {
<<<<<<< HEAD
    "samples": 2, "store": 3, "store of truth_calls": 2, "phenotypes of diseases": 2, "phenotypes of traits": 3, "cohort": 2,
||||||| 35c875d6
    "samples": 2, "store": 3, "store of truth_calls": 2, "phenotypes of diseases": 2, "phenotypes of traits": 3, "cohort": 1,
    "measurement": 3, "direct_sv": 4, "fit": 49, "score": 2, "report": 4, "effects": 5, "export": 2,
=======
    "samples": 2, "store": 3, "store of truth_calls": 2, "phenotypes of diseases": 2, "phenotypes of traits": 3, "cohort": 1,
>>>>>>> origin/main
    "measurement": 3, "direct_sv": 4, "fit": 50, "score": 2, "report": 4, "effects": 5, "export": 2,
}
"""The version of what each step writes, in its key. Raise it in the commit that makes the step write something else from the same
inputs, and in no other: without that, a run goes on from what the old code wrote. "<step> of <key>" is the version of what the step
makes of that key of the config, in the key of the runs that set it: a change to how diseases are prepared makes no trait's run
again, and one to how truth calls are stored no run without them."""
COMPLETE_FILE = "_COMPLETE.json"
KEY_FILE = "_KEY"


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


def held_key(place: Path) -> str | None:
    """The key of the step at ``place``, or None: a finished step's is in its record, one only begun has it in KEY_FILE."""
    if (place / COMPLETE_FILE).is_file():
        return str(json.loads((place / COMPLETE_FILE).read_text(encoding="utf-8"))["key"])
    return (place / KEY_FILE).read_text(encoding="utf-8") if (place / KEY_FILE).is_file() else None


def set_aside(directory: Path, key: str) -> None:
    target = directory.with_name(f"{directory.name}.superseded-{key[:16]}")
    if target.exists():
        target = directory.with_name(f"{target.name}-{utc()}")
    LOGGER.info("workspace pipeline: %s was made from other inputs; kept as %s", directory.name, target.name)
    os.rename(directory, target)


def was_set_aside(directory: Path, key: str) -> bool:
    """Whether ``set_aside`` moved a step made under ``key`` from ``directory`` on this disk."""
    return any(directory.parent.glob(f"{directory.name}.superseded-{key[:16]}*"))


def remove_own(path: Path, owner: Path) -> None:
    """Remove a file or directory this driver wrote inside ``owner``, refusing any path outside it."""
    if not path.resolve().is_relative_to(owner.resolve()):
        raise ValueError(f"refusing to remove {path}, which is outside {owner}.")
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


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

    def output(self, step: str) -> Path:
        return self.config.run_directory / step

    def summary(self, step: str) -> dict[str, Any]:
        record: dict[str, Any] = json.loads((self.output(step) / COMPLETE_FILE).read_text(encoding="utf-8"))
        return dict(record["summary"])


class StepPart(Exception):
    """A step body did the part of its work its run was given, and the step is not complete: its directory holds
    that part for another run (or a later one) to finish."""


@dataclass(frozen=True, slots=True)
class Step:
    name: str
    upstream: tuple[str, ...]
    inputs: Callable[[WorkspaceConfig], Any]
    body: Callable[[Run, Path], dict[str, Any]]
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
