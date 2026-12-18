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
from typing import Any, Callable, Iterator, Mapping, Sequence

from all_of_us.bucket import DownloadFailed, Remote, download
from all_of_us.config import ARMS, WorkspaceBindings, WorkspaceConfig
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.dosage_store import DosageStore
from sv_pgs.finished import file_digest, record_restored, sync
from sv_pgs.progress import GB, timing

LOGGER = logging.getLogger(__name__)

STEP_NAMES = ("samples", "store", "phenotypes", "cohort", "measurement", "direct_sv", "fit", "score", "report", "effects", "export")
STEP_VERSIONS = {
    "samples": 2, "store": 3, "store of truth_calls": 2, "store of called_genotypes": 1, "phenotypes of diseases": 3, "phenotypes of traits": 9,
    "cohort": 2, "measurement": 3, "direct_sv": 5, "fit": 150, "score": 2, "report": 7, "effects": 7, "export": 2,
}
"""The version of what each step writes, in its key. Raise it in the commit that makes the step write something else from the same
inputs, and in no other: without that, a run goes on from what the old code wrote. "<step> of <key>" is the version of what the step
makes of that key of the config, in the key of the runs that set it: a change to how diseases are prepared makes no trait's run
again, and one to how truth calls are stored no run without them. Its version 2 covers two rules of filling a missing call; the
store's record names its own (``no_call_fill``)."""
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
FINISHERS = ".finishers"
"""In a run's mirror, for each set of keys of its effects steps, an object that names the arm whose job finishes the run
(``pipeline._arms_now``)."""
OFFSETS = ".offsets"
"""In a run's mirror, for each key of its fit step, the digest of the record offsets that the first job to fit has (``fit._fit_models``)."""
RESTART_DIRECTORY = "restart"
"""In a run directory, a folder for each arm of what a stopped fit goes on from (``sv_pgs.finished``), and TABLES."""
TABLES = "tables"
"""The folder in RESTART_DIRECTORY of the sample tables that a phenotypes step has finished, until all are (``traits``)."""
BATCHES = "batches"
"""The folder of a step's units that nobody needs once it is finished: a score or effects step's, a folder for each arm (``score.batch_unit``); a
store's decoded batches (``store._decode``) and a measurement's sums, by chromosome."""
AWAY = ".codes_away.json"
"""In a finished step that came to this disk without the codes of its store, the names of their files that are still away (``fetch_codes``)."""
ARM_DONE = "done"
"""The unit in an arm's folder of the effects step's BATCHES that says that all of the arm's parts are made (``effects.arm_done``)."""
def json_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


_BGZF_END = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")
"""The empty block that ends every BGZF file (SAM specification, 4.1.2)."""


def require_whole_vcf(path: Path) -> None:
    """Refuse a VCF or BCF without its end. Cut at a block's end, a BGZF file reads as a shorter file; cut inside its last value, a
    text reads as another value. A text cut at a line's end looks whole."""
    with path.open("rb") as handle:
        handle.seek(max(path.stat().st_size - len(_BGZF_END), 0))
        end = handle.read()
        if end == _BGZF_END:
            return
        handle.seek(0)
        head = handle.read(len(_BGZF_END))
    if head.startswith(b"##fileformat=VCF") and not end.endswith(b"\n"):
        raise ValueError(f"{path}: its last line has no end; the file was cut short.")
    # A gzip member with an extra field named BC. Any other file has no end block to look for.
    if head.startswith(b"\x1f\x8b\x08\x04") and b"BC" in head:
        raise ValueError(
            f"{path}: the BGZF end-of-file block is missing. The file was cut short, or its writer left the block out, and the two look the "
            "same: compare it with its source, and write a whole one again with bgzip or bcftools, which add the block."
        )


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


def superseded(step: str, key: str) -> str:
    """The name that ``step`` gets where it was made under ``key`` and this run makes it under another."""
    return f"{step}.superseded-{key[:16]}"


def set_aside(directory: Path, key: str) -> None:
    target = directory.with_name(superseded(directory.name, key))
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

    def objects(self, prefix: str) -> list[str]:
        return [path.relative_to(self.root).as_posix() for path in (self.root / prefix).rglob("*") if path.is_file()]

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


def read_config(path: str | Path, mirror: Remote | None = None) -> WorkspaceConfig:
    """The run config at ``path``. A run that was begun, here or in its ``mirror``, before a config had to name ``disease_likelihood``
    goes on with the default it was started with."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if "disease_likelihood" not in raw and "run_directory" in raw:
        places = [Disk(Path(raw["run_directory"])), *([] if mirror is None else [mirror])]
        if any(name.rpartition("/")[2] in (KEY_FILE, COMPLETE_FILE) for place in places for name in place.objects("")):
            LOGGER.warning("workspace pipeline: the run config names no disease_likelihood; this run was begun with gaussian_working and goes on with it")
            raw["disease_likelihood"] = "gaussian_working"
    return WorkspaceConfig.from_mapping(raw)


@dataclass(frozen=True)
class Finished:
    """A finished step where it was found, with its COMPLETE_FILE there."""

    place: Disk | Remote
    record: bytes


def base_reference(url: str) -> str:
    """The name, in a run's mirror, of the run at ``url`` that it is based on (BASES)."""
    return f"{BASES}/{url.split('://', 1)[-1].strip('/')}"


def _codes_of(name: str) -> str | None:
    """The chromosome whose codes a step's file ``name`` holds, None for every other file (``dosage_store.dosage_array_directory``)."""
    parts = name.split("/")
    return parts[3] if parts[:2] == ["store", "dosage"] and parts[4:5] == ["c"] else None


def fetch_step(remote: Remote, step: str, record: bytes, run_directory: Path, codes: bool = True) -> None:
    """Bring a finished step, which has ``record`` at ``remote``, to this disk. It is downloaded aside and renamed at the end, so
    that it is here whole or not at all; without ``codes`` those of its store stay where they are until ``fetch_codes``."""
    started = time.perf_counter()
    aside = run_directory / f"{step}{RESTORING}"
    if aside.exists():
        shutil.rmtree(aside)
    aside.mkdir()
    for directory in json.loads(remote.read(f"{step}{DIRECTORIES}") or "[]"):
        (aside / directory).mkdir(parents=True, exist_ok=True)
    held = {name: listed for name, listed in remote.objects(f"{step}/").items() if not name.startswith(f"{step}/{BATCHES}/")}
    away = [] if codes else [name for name in held if _codes_of(name.removeprefix(f"{step}/"))]
    for name in away:
        del held[name]
    paths = [aside / name.removeprefix(f"{step}/") for name in held]
    digests = download([(remote, name, path, listed) for (name, listed), path in zip(held.items(), paths)])
    # No two makings have the same record, and it goes first where a step is taken away. ``record`` was read before the listing, so where
    # it still came as it was listed, it stood the whole time, and all that was listed is one step.
    if None in digests or f"{step}/{COMPLETE_FILE}" not in held or (aside / COMPLETE_FILE).read_bytes() != record:
        raise DownloadFailed(f"{step} changed at {remote.url} after this run found it there; start the run again.")
    # Each file's digest as its bytes were written, so a digest of this step's store reads none of them again.
    record_restored(zip(paths, digests))
    if away:
        write_json(aside / AWAY, sorted(name.removeprefix(f"{step}/") for name in away))
    os.rename(aside, run_directory / step)
    timing("fetch", time.perf_counter() - started, step=step, files=len(held), gb=sum(listed.size for listed in held.values()) / GB)
    LOGGER.info("workspace pipeline: brought %s here from %s%s", step, remote.url, ", its codes later" if away else "")


def fetch_codes(remote: Remote, place: Path, chromosome: str | None) -> None:
    """Bring the codes of ``chromosome``, or all, that are still away to ``place``, a finished step that came from ``remote`` without them."""
    started, step, aside = time.perf_counter(), place.name, place / RESTORING
    away = json.loads((place / AWAY).read_text(encoding="utf-8"))
    names = [name for name in away if chromosome in (None, _codes_of(name))]
    held = remote.objects(f"{step}/") if names else {}
    digests = download([(remote, f"{step}/{name}", aside / name, held[f"{step}/{name}"]) for name in names if f"{step}/{name}" in held])
    if len(digests) < len(names) or None in digests or names and remote.read(f"{step}/{COMPLETE_FILE}") != (place / COMPLETE_FILE).read_bytes():
        raise DownloadFailed(f"{step} changed at {remote.url} after this run found it there; start the run again.")
    for name in names:
        (place / name).parent.mkdir(parents=True, exist_ok=True)
        os.replace(aside / name, place / name)
    record_restored(zip([place / name for name in names], digests))
    if left := sorted({*away} - {*names}):
        write_json(place / AWAY, left)
    else:
        (place / AWAY).unlink()
        shutil.rmtree(aside, ignore_errors=True)
    timing("fetch_codes", time.perf_counter() - started, step=step, chromosome=chromosome, gb=sum(held[f"{step}/{name}"].size for name in names) / GB)


@dataclass(slots=True)
class Run:
    config: WorkspaceConfig
    bindings: WorkspaceBindings
    budget: ComputeBudget
    keys: dict[str, str]
    """The key of each step this driver has come to, the one under way included."""
    store_chromosomes: tuple[str, ...] | None = None
    """The chromosomes this run's store step converts, or None for every one (``run_pipeline``'s ``store_shard``)."""
    arms: tuple[str, ...] = ARMS
    """The arms this driver makes. With only some of them it makes their parts of the steps of ARM_PARTS and finishes none."""
    first_traits: tuple[str, ...] = ()
    """The diseases and traits whose models the fit step makes before it ends, the others' left to a later run; empty: every one's. Runs of other ones can be
    under way at the same time, each on a disk of its own."""
    repeats: frozenset[str] = frozenset()
    """The finished steps a person lets this run set aside and make again (``run_pipeline``'s ``refit``: the fit)."""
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

    def restart(self, arm: str) -> str:
        """The name of the folder in RESTART_DIRECTORY that this driver's fit of ``arm`` goes on from. A run of some traits has one of its own, so that no two
        jobs write to one place, and the run that makes the others brings their finished models together (``mirror.fetch_models``)."""
        return f"{arm}.{json_digest(sorted(self.first_traits))[:16]}" if self.first_traits else arm

    def places(self, step: str) -> list[Disk | Remote]:
        """Where ``step`` of this run can lie, in the order they are looked through."""
        mirror = [] if self.mirror is None else [self.mirror]
        return [Disk(self.config.run_directory), *mirror, *(self.bases if step in CARRIED else ())]

    def find(self, step: str, key: str | None = None) -> Finished | None:
        """The finished ``step``, with ``key`` where given, from the first place that holds it. Its files stay there until they are read."""
        for place in self.places(step):
            record = place.read(f"{step}/{COMPLETE_FILE}")
            if record is None or key not in (None, json.loads(record)["key"]):
                continue
            found = Finished(place, record)
            if not isinstance(place, Disk):
                self.elsewhere[step] = found
                LOGGER.info("workspace pipeline: %s is finished at %s", step, place.url)
                if self.mirror is not None and place is not self.mirror:
                    self.mirror.write(base_reference(place.url), b"")
            return found
        return None

    def output(self, step: str, codes: bool = True) -> Path:
        """The directory of ``step`` on this disk. A finished one that lies elsewhere is brought here first, without ``codes`` but for those of its
        store, which then come a chromosome at a time (``arriving``)."""
        if self.shared is not None and step in CARRIED:
            self.shared.output(step, codes)
        place = self.config.run_directory / step
        found = self.elsewhere.get(step) or (None if place.exists() else self.find(step))
        if found is not None and not isinstance(found.place, Disk):
            fetch_step(found.place, step, found.record, self.config.run_directory, codes)
            del self.elsewhere[step]
        if codes:
            self._bring_codes(step)
        return place

    def _bring_codes(self, step: str, chromosome: str | None = None) -> None:
        """Bring here the codes of ``chromosome``, or of all, of the finished ``step``'s store that are still away."""
        place = self.config.run_directory / step
        if not (place / AWAY).is_file():
            return
        record = (place / COMPLETE_FILE).read_bytes()
        for held in (self.shared or self).places(step)[1:]:
            if held.read(f"{step}/{COMPLETE_FILE}") == record:
                return fetch_codes(held, place.resolve(), chromosome)
        raise DownloadFailed(f"the codes of {step} are no longer where its other files came from; start the run again on a new disk.")

    def arriving(self, step: str, chromosomes: Sequence[str]) -> Iterator[str]:
        """Each of ``chromosomes`` once the codes that the finished ``step``'s store holds of it are here. The next ones' come meanwhile, so a step that
        works through them has whole pieces to show long before all of the store is here."""
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="codes") as pool:
            coming = [pool.submit(self._bring_codes, step, chromosome) for chromosome in chromosomes]
            try:
                for chromosome, brought in zip(chromosomes, coming):
                    brought.result()
                    yield chromosome
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

    def file(self, path: str) -> Path:
        """A file or directory of a finished step, named by its ``path`` from the run directory."""
        step, _, inside = path.partition("/")
        return self.output(step) / inside

    def record(self, step: str) -> dict[str, Any] | None:
        """What the finished ``step``'s COMPLETE_FILE holds, wherever the step lies."""
        if self.shared is not None and step in CARRIED:
            return self.shared.record(step)
        found = self.elsewhere.get(step) or self.find(step)
        return None if found is None else dict(json.loads(found.record))

    def summary(self, step: str) -> dict[str, Any]:
        record = self.record(step)
        if record is None:
            raise FileNotFoundError(f"{step} is not finished in {self.config.run_directory} or its mirrors.")
        return dict(record["summary"])


@dataclass(frozen=True, slots=True)
class Step:
    name: str
    upstream: tuple[str, ...]
    inputs: Callable[[WorkspaceConfig], Any]
    body: Callable[[Run, Path], dict[str, Any] | None]
    """Makes the step in its directory and returns its summary, or None where the run was given only a part of it."""
    key_reads: tuple[str, ...] = ()
    """The steps whose files ``inputs`` reads."""
    if_finished: Callable[[WorkspaceConfig], str] | None = None
    """Set for a step no run makes again unasked once it is finished, or a fit once it has begun: what a person can do, and its cost
    (``_stop_before_repeating``)."""
    ready: Callable[[Run], Any] | None = None
    """Raises what would stop the step at its first line. It is called before anything of the step counts as begun."""


def step_versions(step: Step, config: WorkspaceConfig) -> dict[str, int]:
    """The versions (``STEP_VERSIONS``) of what ``step`` writes for ``config``."""
    parts = {name: name.partition(" of ") for name in STEP_VERSIONS}
    return {name: STEP_VERSIONS[name] for name, (made_by, _of, key) in parts.items() if made_by == step.name and (not key or getattr(config, key))}


def step_key(step: Step, config: WorkspaceConfig, upstream: Mapping[str, str]) -> str:
    """The key of ``step``: the digest of its inputs, its versions and the keys of the steps it reads. Nothing here may
    change it for a finished store, which takes days to convert: the empty list stands in the keys of those there are."""
    return json_digest({
        "step": step.name, "inputs": step.inputs(config), "upstream": {name: upstream[name] for name in step.upstream},
        "versions": step_versions(step, config), "definitions": [],
    })


ARM_PARTS = ("fit", "score", "effects")
"""The steps of which each arm makes its part alone: its models, their scores and their effects, while the store is on the disk. The
driver that has every arm's parts finishes the steps from them, with no store."""
