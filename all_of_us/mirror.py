"""The run directory's copy in the workspace bucket, which carries a run from one Google Batch job to the next. Each job works on
a new disk (https://docs.cloud.google.com/batch/docs/create-run-job-storage): ``restore`` fills it before the driver starts, and
``push`` copies the run's durable state back while the driver runs and once more after it.

That state is made of units, each a set of files and the record that marks them whole: a completed step's directory, what a
partial step has finished (``_units``), what a stopped fit goes on from (``units``), and the same of each region's run. A record
is sent after its files and removed before one of them is replaced, so a unit without a record is never restored; everything else
is made again.

An arm's restart folder is one with its copy: a restore puts it in place only when all of it is here, and a push removes from
the copy what the folder no longer holds. A disk without the folder, new or after a restore that was cut off, removes nothing,
and a job pushes only the folders of the arms it fits.

Of a step's store that a later completed step's replaces, a restore makes only a link, where the bucket is mounted. Base mirrors
(``Base``) of other runs, only ever read, may carry a run's steps before the fit. ``adopt`` brings in the parts of the run that
fitted the other arm."""
from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from sv_pgs.content_identity import record_restored
from sv_pgs.units import RECORD, read_record, write_record
from all_of_us.bucket import Remote, cpus, crc32c, download
from all_of_us.config import ARMS, REGIONS_DIRECTORY
from all_of_us.run import (
    ARM_PARTS,
    BASES,
    BATCHES,
    CARRIED,
    COMPLETE_FILE,
    DIRECTORIES,
    FINISH_INPUTS,
    KEY_FILE,
    PARTIAL,
    RESTART_DIRECTORY,
    RESTORING,
    STEP_NAMES,
    base_reference,
)

LOGGER = logging.getLogger(__name__)
STORE = "store"
"""A step's store payload, <step>/store: a full copy of the genotype codes."""
STORE_CHROMOSOME_FILES = ("fill", "reported", "rows")
"""The store and direct_sv steps' per-chromosome files beside their store, <directory>/<chromosome>.<suffix>. Inside
store/, a chromosome's files are those under a directory named for it."""


def _send(
    remote: Remote, held: Mapping[str, int], name: str, directory: Path, files: Collection[str], record: str, raw: bytes,
    seal: Callable[[bytes], bytes] = bytes, parts: bool = False,
) -> int:
    """Send the unit of ``files`` under ``directory`` to ``name``/ on the mirror, which lists ``held``, unless it is whole there;
    the number of files sent. A file there with this one's size and CRC32C stays, so a push that was cut off goes on where it
    stopped. The ``record`` there is removed first and written last, as ``seal`` of ``raw``, the one that was here with
    ``files``, unless another took its place meanwhile. With ``parts``, files go one after another, each in parts."""
    content = seal(raw)
    alike = {file for file in files if held.get(f"{name}/{file}") == (directory / file).stat().st_size}
    if f"{name}/{record}" in held:
        if len(alike) == len(files) and remote.read(f"{name}/{record}") == content:
            return 0
        remote.delete([f"{name}/{record}"])

    def there(file: str) -> bool:
        return file in alike and remote.version(f"{name}/{file}").crc32c == crc32c(directory / file)

    with ThreadPoolExecutor(max_workers=cpus()) as pool:
        sent = [file for file, found in zip(files, pool.map(there, files)) if not found]
        if not parts:
            list(pool.map(lambda file: remote.upload(directory / file, f"{name}/{file}"), sent))
    if parts:
        for file in sent:
            remote.upload_parts(directory / file, f"{name}/{file}")
    if (directory / record).is_file() and (directory / record).read_bytes() != raw:
        raise FileNotFoundError(f"{directory / record} was replaced while its files were sent.")
    remote.write(f"{name}/{record}", content)
    return len(sent) + 1


def _relative(paths: Iterable[Path], root: Path) -> list[str]:
    return [path.relative_to(root).as_posix() for path in paths]


def _gigabytes(sizes: Iterable[int]) -> str:
    return f"{sum(sizes) / 1e9:.1f} GB"


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Base:
    """Another run's mirror at ``url`` that carries completed steps (CARRIED) for this run, which only reads it;
    ``mount`` is where it shows on this machine (``mounted``)."""

    remote: Remote
    url: str
    mount: Path | None = None

    @property
    def reference(self) -> str:
        """Its name in a mirror it carries steps for (BASES)."""
        return base_reference(self.url)

    @property
    def place(self) -> str:
        return f"the base {self.url}" if self.url else "this run's mirror"


def bases_of(url: str, remote: Remote, urls: Sequence[str], opened: Callable[[str], Base]) -> list[Base]:
    """The bases the run whose mirror is ``remote`` at ``url`` reads, each once: ``urls`` first, then those its mirror
    names (BASES), then those each base names in turn, whose steps that base does not hold itself. So a run need be
    given its base only until its first push names it, and a run based on another based run reads both."""
    found: dict[str, Base | None] = {url: None}
    pending = [*urls, *("gs://" + name.removeprefix(f"{BASES}/") for name in sorted(remote.sizes(f"{BASES}/")))]
    while pending:
        named = pending.pop(0)
        if named not in found:
            base = found[named] = opened(named)
            pending.extend("gs://" + name.removeprefix(f"{BASES}/") for name in sorted(base.remote.sizes(f"{BASES}/")))
    return [base for base in found.values() if base is not None]


def _of_chromosome(name: str, chromosome: str) -> bool:
    """Whether the partial store or direct_sv step's file ``name`` is one of ``chromosome``'s."""
    parts = name.split("/")
    if parts[0] == STORE:
        return chromosome in parts[1:-1]
    return len(parts) == 2 and parts[0] in STORE_CHROMOSOME_FILES and parts[1].split(".", 1)[0] == chromosome


def _units(step: str, names: Iterable[str]) -> dict[str, list[str]]:
    """The units a partial ``step`` has finished among its files ``names``, as each one's files by its record: a model's by
    models/<arm>/<trait>.json, a chromosome's by chromosomes/<chromosome>.json, and a batch's by batches/<batch>/_COMPLETE.json,
    unless it is hidden (still being written)."""
    names = sorted(names)
    units = {}
    for record in names:
        match record.split("/"):
            case ["models", _arm, trait] if trait.endswith(".json"):
                files = [name for name in names if name.startswith(f"{record.removesuffix('.json')}/")]
                whole = bool(files)
            case ["chromosomes", file] if file.endswith(".json"):
                chromosome = file.removesuffix(".json")
                files = [name for name in names if _of_chromosome(name, chromosome)]
                whole = step != "direct_sv" or f"rows/{chromosome}.npz" in files
            case [root, batch, file] if (root, file) == (BATCHES, RECORD) and step in ARM_PARTS:
                files = [name for name in names if name.startswith(f"{BATCHES}/{batch}/") and name != record]
                whole = not batch.startswith(".")
            case _:
                continue
        if whole:
            units[record] = files
    return units


def _key_of(record: bytes | None) -> str | None:
    """The step key a COMPLETE_FILE's content names, or None."""
    try:
        return json.loads(record)["key"] if record is not None else None
    except (ValueError, KeyError, TypeError):
        return None


def _refuse_other(remote: Remote, step: str, key: str) -> None:
    """Raise where the mirror holds ``step`` under another key. This run's driver removed what it replaces before it began the step
    (``pipeline._give_up_others``), so another job makes this run from other code or another config, and one of the two has to stop:
    writing over each other's work, neither would keep any."""
    begun = remote.read(f"{step}{PARTIAL}/{KEY_FILE}")
    others = {_key_of(remote.read(f"{step}/{COMPLETE_FILE}")), None if begun is None else begun.decode()} - {None, key}
    if others:
        raise ValueError(f"the mirror holds {step} under the key {min(others)[:16]}, not this job's {key[:16]}: another job makes this run from other code or config.")


def _push_step(remote: Remote, final: Path, name: str, bases: Sequence[Base]) -> Base | None:
    """Send a completed step; or, where a base holds it whole under the same COMPLETE_FILE, remove this mirror's own copy
    and return that base. A whole mirrored copy under the same key is the same step, made again from the same inputs: it
    is kept, never removed to be sent again, so the mirror always holds one."""
    content = (final / COMPLETE_FILE).read_bytes()  # before its files are listed: a step made again meanwhile is seen by its record
    entries = [path for path in sorted(final.rglob("*")) if name not in ARM_PARTS or path.relative_to(final).parts[0] != BATCHES]
    sizes = {path.relative_to(final).as_posix(): path.stat().st_size for path in entries if path.is_file() and path != final / COMPLETE_FILE}

    def whole(record: bytes | None, held: Mapping[str, int]) -> bool:
        return record == content and all(held.get(f"{name}/{file}") == size for file, size in sizes.items())

    held, mirrored = remote.sizes(f"{name}/"), remote.read(f"{name}/{COMPLETE_FILE}")
    if whole(mirrored, held):
        return None
    for base in bases if name in CARRIED else ():
        if whole(base.remote.read(f"{name}/{COMPLETE_FILE}"), base.remote.sizes(f"{name}/")):
            if held:
                LOGGER.info("run mirror: %s is carried by the base %s; this mirror's own copy is removed", name, base.url)
            remote.delete([*held, *remote.sizes(f"{name}{PARTIAL}/")])
            return base
    _refuse_other(remote, name, json.loads(content)["key"])
    if mirrored != content:
        if mirrored is not None and _key_of(mirrored) == _key_of(content) and all(f"{name}/{file}" in held for file in sizes):
            return None
        record = f"{name}/{COMPLETE_FILE}"
        stale = held.keys() - {f"{name}/{file}" for file in sizes}
        remote.delete(sorted(stale, key=lambda other: other != record))
        held = {other: size for other, size in held.items() if other not in stale}
    remote.write(f"{name}{DIRECTORIES}", json.dumps(_relative((path for path in entries if path.is_dir()), final)).encode())
    sent = _send(remote, held, name, final, sizes, COMPLETE_FILE, content)
    remote.delete(remote.sizes(f"{name}{PARTIAL}/"))
    LOGGER.info("run mirror: pushed %s, %d files of %s", name, sent, _gigabytes(sizes.values()))
    return None


def _push_partial(remote: Remote, partial: Path, step: str) -> None:
    """Send what a partial step has finished, unless the mirror holds the step under another key (``_refuse_other``)."""
    key = (partial / KEY_FILE).read_bytes()
    _refuse_other(remote, step, key.decode())
    if remote.read(f"{partial.name}/{KEY_FILE}") is None:
        remote.write(f"{partial.name}/{KEY_FILE}", key)
    held = remote.sizes(f"{partial.name}/")
    pushed = 0
    for record, files in _units(step, _relative((path for path in partial.rglob("*") if path.is_file()), partial)).items():

        def with_origin(raw: bytes) -> bytes:
            # A model may be adopted by another run, so its record carries the key of its fit and its files' sizes.
            model = json.loads(raw)
            if model.get("fit_key") != key.decode():
                raise ValueError(f"{partial / record} belongs to a different fit key; it cannot be merged into {partial.name}.")
            root = record.removesuffix(".json")
            model.update(fit_key=key.decode(), model_files={file.removeprefix(f"{root}/"): (partial / file).stat().st_size for file in files})
            return (json.dumps(model, indent=2, sort_keys=True) + "\n").encode()

        pushed += _send(remote, held, partial.name, partial, files, record, (partial / record).read_bytes(), seal=with_origin if step == "fit" else bytes) > 0
    if pushed:
        LOGGER.info("run mirror: pushed %d units of %s", pushed, partial.name)


class PushIncomplete(RuntimeError):
    """A push that sent all it could but ``failures``' (each restart unit's prefix or step, with its error): the job's
    pusher (launcher/workspace/run_step.sh.template) counts it a failed push, and the next push sends them again."""

    def __init__(self, failures: list[tuple[str, BaseException]]) -> None:
        shown = "; ".join(f"{name} ({type(error).__name__}: {error})" for name, error in failures[:3])
        super().__init__(f"{len(failures)} not pushed: {shown}{' ...' if len(failures) > 3 else ''}")
        self.failures = failures
        self.names = [name for name, _error in failures]


def push(run_directory: Path, remote: Remote, bases: Sequence[Base] = (), arms: Sequence[str] | None = None) -> None:
    """Send the run's durable state that the mirror lacks: the restart units first (a finished model is the newest
    progress), of ``arms`` only where given (a job that fits those arms), then the steps, but those a base carries. A
    file the driver moves away during the push (a partial renamed to its step, a step set aside, a released unit) ends
    that directory's push for this time. A unit or step whose push fails does not stop the others': the push sends the
    rest and then raises ``PushIncomplete``. Only a push that sent everything removes what the restart folders no longer
    hold (``_left``), found before anything is sent: what took its place is then on the mirror."""
    failed: list[tuple[str, BaseException]] = []
    moved: list[str] = []

    def failing(name: str, error: Exception) -> None:
        LOGGER.warning("run mirror: %s was not pushed (%s: %s); the push goes on", name, type(error).__name__, error)
        failed.append((name, error))

    folders = [folder for arm in arms or ARMS if (folder := run_directory / RESTART_DIRECTORY / arm).is_dir()]
    names = {folder: remote.sizes(f"{RESTART_DIRECTORY}/{folder.name}/") for folder in folders}
    left = _left(run_directory, [name for held in names.values() for name in held])
    for folder in folders:
        prefix = f"{RESTART_DIRECTORY}/{folder.name}/"
        mirrored = _records(remote, prefix, names[folder])
        # A finished model first: it is the fit's newest state, and Stage 0's LD store takes minutes to send.
        for place in sorted(_places(folder), key=lambda place: (place.parent.name != "models", place)):
            name = prefix + place.relative_to(folder).as_posix()
            try:
                _push_unit(remote, place, name, names[folder], mirrored.get(name))
            except FileNotFoundError as error:
                LOGGER.info("run mirror: %s moved during the push (%s); what took its place is pushed next time", name, error)
                moved.append(name)
            except Exception as error:  # noqa: BLE001 - one unit's refused or broken upload must not stop the others'
                failing(name, error)
    references: set[str] = set()
    for step in STEP_NAMES:
        final, partial = run_directory / step, run_directory / f"{step}{PARTIAL}"
        if final.is_symlink():
            # A region's link to its run's step, which the run's own push sends.
            continue
        try:
            if (final / COMPLETE_FILE).is_file():
                carrier = _push_step(remote, final, step, bases)
                if carrier is not None:
                    references.add(carrier.reference)
            elif (partial / KEY_FILE).is_file():
                _push_partial(remote, partial, step)
        except FileNotFoundError as error:
            LOGGER.info("run mirror: %s moved during the push (%s); it is pushed next time", step, error)
            moved.append(step)
        except Exception as error:  # noqa: BLE001 - one step's failed upload must not stop the others'
            failing(step, error)
    try:
        for reference in sorted(references - remote.sizes(f"{BASES}/").keys()) if references else ():
            remote.write(reference, b"")
    except Exception as error:  # noqa: BLE001 - the regions' pushes go on
        failing(BASES, error)
    if left and not failed and not moved:
        remote.delete(_left(run_directory, left))
        LOGGER.info("run mirror: removed %d restart files the fit released", len(left))
    regions = run_directory / REGIONS_DIRECTORY
    for region in sorted(regions.iterdir()) if regions.is_dir() else ():
        inside = f"{REGIONS_DIRECTORY}/{region.name}/"
        try:
            push(region, remote.within(inside), arms=arms)
        except PushIncomplete as incomplete:
            failed.extend((inside + name, error) for name, error in incomplete.failures)
    if failed:
        raise PushIncomplete(failed) from failed[0][1]


def _replaced_stores(names: Iterable[str]) -> set[str]:
    """The completed steps whose mirrored store payload a later completed step's replaces: each but the last."""
    complete = {name.split("/")[0] for name in names if name.split("/")[1:] == [COMPLETE_FILE]}
    holding = {name.split("/")[0] for name in names if name.split("/")[1:2] == [STORE]}
    return set([step for step in STEP_NAMES if step in complete & holding][:-1])


def restore(
    run_directory: Path, remote: Remote, mount: Path | None = None, bases: Sequence[Base] = (), arms: Sequence[str] | None = None,
    finishing: bool = False,
) -> None:
    """Fill a run directory from the mirror: every step it does not hold, completed or what is finished of it, and the restart
    units of ``arms`` (every arm's where None). A step of CARRIED that the mirror lacks comes from the first of ``bases`` that
    holds it, and a store that a later completed step's replaces is linked to the ``mount``. Steps are downloaded aside and
    renamed into place; one whose COMPLETE_FILE changes meanwhile stops the restore. ``finishing``: for a run that only finishes,
    no store and no restart unit, and of the steps before the fit only their records and the files of FINISH_INPUTS."""
    names = remote.sizes("")
    run_directory.mkdir(parents=True, exist_ok=True)
    here = Base(remote, "", mount)
    listings = [(here, names), *((base, base.remote.sizes("")) for base in bases)]
    sources: dict[str, tuple[Base, dict[str, int]]] = {}
    for step in STEP_NAMES:
        partial = f"{step}{PARTIAL}"
        for source, listed in listings if step in CARRIED and f"{partial}/{KEY_FILE}" not in names else listings[:1]:
            if f"{step}/{COMPLETE_FILE}" in listed:
                sources[step] = source, {name: size for name, size in listed.items() if name.startswith(f"{step}/")}
                break
    replaced = _replaced_stores([name for _source, held in sources.values() for name in held])
    planned, objects = [], []
    for step in STEP_NAMES:
        partial = f"{step}{PARTIAL}"
        if (run_directory / step).exists() or (run_directory / partial).exists() or (step not in sources and f"{partial}/{KEY_FILE}" not in names):
            continue
        name = step if step in sources else partial
        aside = run_directory / f"{name}{RESTORING}"
        if aside.exists():
            shutil.rmtree(aside)
        aside.mkdir()
        source, marker = here, None
        if step in sources:
            source, held = sources[step]
            marker = source.remote.read(f"{step}/{COMPLETE_FILE}")
            if marker is None:
                raise RuntimeError(f"{step}'s {COMPLETE_FILE} left {source.place} after it was listed; restore again.")
            if finishing and step in CARRIED and step not in FINISH_INPUTS:
                held, directories = {f"{step}/{COMPLETE_FILE}": held[f"{step}/{COMPLETE_FILE}"]}, []
            else:
                directories = json.loads(source.remote.read(f"{step}{DIRECTORIES}") or "[]")
                payload = source.mount / step / STORE if source.mount is not None and step in replaced else None
                if payload is not None and payload.is_dir():
                    held = {entry: size for entry, size in held.items() if not entry.startswith(f"{step}/{STORE}/")}
                    directories = [directory for directory in directories if Path(directory).parts[0] != STORE]
                    (aside / STORE).symlink_to(payload, target_is_directory=True)
                    LOGGER.info("run mirror: %s/%s, which a later step's store replaces, is read from %s", step, STORE, payload)
            for directory in directories:
                (aside / directory).mkdir(parents=True, exist_ok=True)
        else:
            units = _units(step, [entry.removeprefix(f"{name}/") for entry in names if entry.startswith(f"{name}/")])
            chosen = [KEY_FILE, *units, *(file for files in units.values() for file in files)]
            held = {f"{name}/{file}": names[f"{name}/{file}"] for file in chosen}
        planned.append((name, aside, source, marker, held))
        objects.extend((source.remote, entry, aside / entry.removeprefix(f"{name}/"), size) for entry, size in held.items())
    digests = dict(zip((path for _remote, _name, path, _size in objects), download(objects, hashed=True)))
    for name, aside, source, marker, held in planned:
        if marker is not None and source.remote.read(f"{name}/{COMPLETE_FILE}") != marker:
            raise RuntimeError(f"{name} changed on {source.place} while it was restored; restore again.")
        # Each file's digest as its bytes were written, so a digest of this step's store reads none of them again.
        record_restored((path, digest) for path, digest in digests.items() if digest is not None and path.is_relative_to(aside))
        os.rename(aside, run_directory / name)
        LOGGER.info("run mirror: restored %s from %s, %d files of %s", name, source.place, len(held), _gigabytes(held.values()))
    if not finishing:
        for arm in arms or ARMS:
            fetch_restart(remote, run_directory, arm)
    # Each region's own steps; the driver links the run's steps before the fit into its directory again.
    for region in sorted({entry.split("/")[1] for entry in names if entry.startswith(f"{REGIONS_DIRECTORY}/")}):
        restore(run_directory / REGIONS_DIRECTORY / region, remote.within(f"{REGIONS_DIRECTORY}/{region}/"), arms=arms, finishing=finishing)


# ---------------------------------------------------------------------------
# What a stopped fit goes on from
# ---------------------------------------------------------------------------


def _places(folder: Path) -> list[Path]:
    """The places of the units (``units``) in ``folder``, but not those under way or being removed."""
    places = []
    for place, folders, files in os.walk(folder):
        folders[:] = [name for name in folders if not name.startswith(".")]
        if RECORD in files:
            places.append(Path(place))
    return places


def _records(remote: Remote, prefix: str, held: Mapping[str, int]) -> dict[str, bytes]:
    """The record of each unit under ``prefix`` that is whole on the mirror, which lists ``held``, by the unit's name."""
    named = [name.removesuffix(f"/{RECORD}") for name in held if name.startswith(prefix) and name.endswith(f"/{RECORD}")]
    with ThreadPoolExecutor(max_workers=cpus()) as pool:
        found = zip(named, pool.map(lambda name: remote.read(f"{name}/{RECORD}"), named))
        return {
            name: raw for name, raw in found
            if raw is not None and all(held.get(f"{name}/{file}") == size for file, size in json.loads(raw)["files"].items())
        }


def _left(run_directory: Path, names: Iterable[str]) -> list[str]:
    """Those of the mirror's ``names`` whose folder is not on this disk, each unit's record before its files."""
    return sorted((name for name in names if not (run_directory / name).parent.is_dir()), key=lambda name: not name.endswith(f"/{RECORD}"))


def _push_unit(remote: Remote, place: Path, name: str, held: Mapping[str, int], mirrored: bytes | None) -> None:
    """Send the unit at ``place`` to ``name`` on the mirror, whose whole unit there has the record ``mirrored``, unless it is the same."""
    raw = (place / RECORD).read_bytes()
    record = read_record(place)
    if raw == mirrored or record is None:
        return
    # Another making of the unit: its record goes first, then the files this one does not have.
    others = {other for other in held if other.startswith(f"{name}/") and other.removeprefix(f"{name}/") not in record["files"]}
    remote.delete(sorted(others, key=lambda other: other != f"{name}/{RECORD}"))
    sent = _send(remote, {other: size for other, size in held.items() if other not in others}, name, place, record["files"], RECORD, raw, parts=True)
    LOGGER.info("run mirror: pushed %s, %d files of %s", name, sent, _gigabytes(record["files"].values()))


def _unchanged(remote: Remote, records: Mapping[str, bytes]) -> set[str]:
    """Those of the units' ``records``, each by its name on the mirror, that are the same there now."""
    with ThreadPoolExecutor(max_workers=cpus()) as pool:
        return {name for name, now in zip(records, pool.map(remote.read, records)) if now == records[name]}


def fetch_restart(remote: Remote, run_directory: Path, arm: str) -> None:
    """The restart folder of ``arm``, with the mirror's whole units, where this disk does not have it. It is downloaded aside and
    renamed into place at the end, so the folder is here only when all of it is. A unit that changed while it was downloaded is
    made again."""
    prefix, folder = f"{RESTART_DIRECTORY}/{arm}/", run_directory / RESTART_DIRECTORY / arm
    held = {} if folder.exists() else remote.sizes(prefix)
    if not held:
        return
    aside = folder.with_name(f".{arm}{RESTORING}")
    if aside.exists():
        shutil.rmtree(aside)
    aside.mkdir(parents=True)
    before = _records(remote, prefix, held)
    objects = [
        (remote, f"{name}/{file}", aside / name.removeprefix(prefix) / file, size)
        for name, raw in before.items() for file, size in json.loads(raw)["files"].items()
    ]
    download(objects, hashed=False)
    same = _unchanged(remote, {f"{name}/{RECORD}": raw for name, raw in before.items()})
    for name, raw in before.items():
        place = aside / name.removeprefix(prefix)
        if f"{name}/{RECORD}" in same:
            write_record(place, raw)
        else:
            LOGGER.info("run mirror: %s changed on the mirror while it was brought here; it is made again", name)
            shutil.rmtree(place)
    os.rename(aside, folder)
    LOGGER.info("run mirror: brought %s here, %d units of %s", prefix, len(before), _gigabytes(size for *_object, size in objects))


def _merge(source: Path, target: Path) -> None:
    """Move what ``source`` holds into ``target``. A directory that ``target`` lacks goes in one rename: it is there with all its
    files or not at all."""
    for path in list(source.iterdir()):
        there = target / path.name
        if path.is_dir() and there.is_dir():
            _merge(path, there)
        else:
            os.replace(path, there)


def fetch_units(remote: Remote, partial: Path, key: str) -> None:
    """Bring to ``partial``, a step begun on this disk under ``key``, what the mirror holds finished of it under the same key and this
    disk lacks (``_units``). Each unit's record comes last, and one that changed while it was downloaded stays behind."""
    name = partial.name
    if remote.read(f"{name}/{KEY_FILE}") != key.encode():
        return
    held = remote.sizes(f"{name}/")
    finished = _units(name.removesuffix(PARTIAL), [entry.removeprefix(f"{name}/") for entry in held])
    lacking = [record for record in finished if not (partial / record).is_file()]
    if not lacking:
        return
    aside = partial.with_name(f"{name}{RESTORING}")
    if aside.exists():
        shutil.rmtree(aside)
    aside.mkdir()
    with ThreadPoolExecutor(max_workers=cpus()) as pool:
        read = zip(lacking, pool.map(lambda record: remote.read(f"{name}/{record}"), lacking))
        records = {record: raw for record, raw in read if raw is not None}
    places = {record: aside / str(index) for index, record in enumerate(records)}
    for place in places.values():
        place.mkdir()
    objects = [(remote, f"{name}/{file}", places[record] / file, held[f"{name}/{file}"]) for record in records for file in finished[record]]
    download(objects, hashed=False)
    same = _unchanged(remote, {f"{name}/{record}": raw for record, raw in records.items()})
    for record, raw in records.items():
        if f"{name}/{record}" not in same:
            LOGGER.info("run mirror: %s/%s changed on the mirror while it was brought here; it is made again", name, record)
            continue
        _merge(places[record], partial)
        (partial / record).parent.mkdir(parents=True, exist_ok=True)
        (aside / "record").write_bytes(raw)
        os.replace(aside / "record", partial / record)
    shutil.rmtree(aside)
    LOGGER.info("run mirror: brought %d units of %s here, %s", len(same), name, _gigabytes(size for *_object, size in objects))


# ---------------------------------------------------------------------------
# The other arm's parts
# ---------------------------------------------------------------------------


def _step_key(run_directory: Path, step: str) -> str | None:
    """The key ``step`` holds here: its completed directory's, else its partial's, else None."""
    complete = run_directory / step / COMPLETE_FILE
    if complete.is_file():
        return str(json.loads(complete.read_text(encoding="utf-8"))["key"])
    key = run_directory / f"{step}{PARTIAL}" / KEY_FILE
    return key.read_text(encoding="utf-8") if key.is_file() else None


def _adopt_unit(partner: Remote, held: Mapping[str, int], prefix: str, target: Path) -> bool:
    """Download the partner's objects under ``prefix`` (a directory, '/'-ended) aside, then rename them into ``target``;
    False where the partner lists none. A ``target`` here already is left as it is, unless it is a batch that is not whole
    (``read_record``), which is replaced."""
    if target.exists() and not ((target / RECORD).exists() and read_record(target) is None):
        return True
    entries = sorted(name for name in held if name.startswith(prefix))
    if not entries:
        return False
    aside = target.with_name(f".{target.name}.adopting")
    if aside.exists():
        shutil.rmtree(aside)
    download([(partner, entry, aside / entry.removeprefix(prefix), held[entry]) for entry in entries], hashed=False)
    if target.exists():
        shutil.rmtree(target)
    os.rename(aside, target)
    return True


def _adopt_arm(run_directory: Path, partner: Remote, arm: str, listed: dict, unit: str, handoff: Path) -> bool:
    """The units the partner's handoff of ``arm`` lists (``adopt``), then the handoff itself at ``unit``; False where one
    is not in the partner's mirror."""
    held = {name: size for step in ("fit", *ARM_PARTS) for name, size in partner.sizes(f"{step}{PARTIAL}/").items()}
    models = run_directory / f"fit{PARTIAL}" / "models" / arm
    for trait in [] if (run_directory / "fit" / COMPLETE_FILE).is_file() else listed["models"]:
        if (models / f"{trait}.json").is_file():
            continue
        record = partner.read(f"fit{PARTIAL}/models/{arm}/{trait}.json")
        if record is None:
            return False
        # A model directory without its record is an adoption cut short, made again whole.
        if (models / trait).exists():
            shutil.rmtree(models / trait)
        if not _adopt_unit(partner, held, f"fit{PARTIAL}/models/{arm}/{trait}/", models / trait):
            return False
        aside = models / f".{trait}.json.adopting"
        aside.write_bytes(record)
        os.replace(aside, models / f"{trait}.json")
    for step in ARM_PARTS:
        if (run_directory / step / COMPLETE_FILE).is_file():
            continue
        for name in listed[step]:
            prefix = f"{step}{PARTIAL}/{BATCHES}/{name}/"
            if f"{prefix}{RECORD}" not in held or not _adopt_unit(partner, held, prefix, run_directory / f"{step}{PARTIAL}" / BATCHES / name):
                return False
    return _adopt_unit(partner, partner.sizes(f"{unit}/"), f"{unit}/", handoff)


def adopt(run_directory: Path, partner: Remote) -> bool:
    """Bring the other arm's parts from ``partner``, the mirror of the run that fitted it, into this run's partials, so that this
    run can finish with no store; whether every arm's parts are then here. The partner's handoff
    (``all_of_us.effects.arm_handoff``) names them, and each is renamed into place, the handoff last. False where the partner has
    no handoff: its job is not done, or has finished the run itself. Partials made under other step keys than this run's are an
    error."""
    regions = run_directory / REGIONS_DIRECTORY
    if regions.is_dir():
        return all([adopt(region, partner.within(f"{REGIONS_DIRECTORY}/{region.name}/")) for region in sorted(regions.iterdir()) if region.is_dir()])
    if (run_directory / "effects" / COMPLETE_FILE).is_file():
        return True
    from all_of_us.effects import HANDOFF, arm_handoff

    keys = {step: _step_key(run_directory, step) for step in ("fit", *ARM_PARTS)}
    for step, key in keys.items():
        if (run_directory / step / COMPLETE_FILE).is_file():
            continue
        if key is None:
            raise ValueError(f"{run_directory} holds no {step} part to finish from: its own arm's job has not done its parts.")
        mirrored = partner.read(f"{step}{PARTIAL}/{KEY_FILE}")
        if mirrored is None:
            LOGGER.info("run mirror: the partner holds no %s part: its job has not done its parts, or it finished the run", step)
            return False
        if mirrored.decode() != key:
            raise ValueError(f"the partner's {step} part is keyed {mirrored.decode()[:16]}, not {key[:16]} as this run's: the runs differ in config or code.")
    effects = run_directory / f"effects{PARTIAL}"
    for arm in ARMS:
        handoff = arm_handoff(effects, str(keys["effects"]), arm)
        if handoff.record() is not None:
            continue
        unit = handoff.place.relative_to(run_directory).as_posix()
        record, content = partner.read(f"{unit}/{RECORD}"), partner.read(f"{unit}/{HANDOFF}")
        if record is None or content is None:
            LOGGER.info("run mirror: the partner's mirror holds no %s handoff yet", arm)
            return False
        if json.loads(record)["facts"] != handoff.facts:
            raise ValueError(f"the partner's {arm} handoff is of another effects key than this run's.")
        listed = json.loads(content)
        if listed.get("arm") != arm:
            raise ValueError(f"the partner's {arm} handoff names the arm {listed.get('arm')!r}.")
        try:
            whole = _adopt_arm(run_directory, partner, arm, listed, unit, handoff.place)
        except Exception:
            # Objects that vanish with the handoff were the partner's parts of a run it has since finished.
            if partner.read(f"{unit}/{RECORD}") is not None:
                raise
            whole = False
        if not whole or handoff.record() is None:
            LOGGER.info("run mirror: the partner's %s parts are not all mirrored; nothing is finished from them yet", arm)
            return False
        LOGGER.info("run mirror: adopted the %s parts: %d models, %d score and %d effects batches", arm, len(listed["models"]), len(listed["score"]), len(listed["effects"]))
    return True
