"""The run directory's copy in the workspace bucket, which carries a run from one Google Batch job to the next. Each job works on
a new disk (https://docs.cloud.google.com/batch/docs/create-run-job-storage): ``restore`` fills it before the driver starts, and
``push`` copies the run's durable state back while the driver runs and once more after it.

That state is made of units, each a set of files and the record that marks them whole: a completed step's directory, what a
begun step has finished (``units``, ``_chromosomes``), what a stopped fit goes on from (``units``), and the same of each region's run. A record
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
from sv_pgs.units import RECORD, discard, places, read_record, sync, write_record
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
    RESTART_DIRECTORY,
    RESTORING,
    STEP_NAMES,
    Disk,
    base_reference,
    key_at,
)

LOGGER = logging.getLogger(__name__)
STORE = "store"
"""A step's store payload, <step>/store: a full copy of the genotype codes."""
STORE_CHROMOSOME_FILES = ("fill", "reported", "rows")
"""The store and direct_sv steps' per-chromosome files beside their store, <directory>/<chromosome>.<suffix>. Inside
store/, a chromosome's files are those under a directory named for it."""


def _send(
    remote: Remote, held: Mapping[str, int], name: str, directory: Path, files: Collection[str], record: str, content: bytes, parts: bool = False,
) -> int:
    """Send the unit of ``files`` under ``directory`` to ``name``/ on the mirror, which lists ``held``, unless it is whole there;
    the number of files sent. A file there with this one's size and CRC32C stays, so a push that was cut off goes on where it
    stopped. The ``record`` there is removed first and written last, with the ``content`` it had here beside ``files``, unless
    another took its place meanwhile. With ``parts``, files go one after another, each in parts."""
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
    if (directory / record).is_file() and (directory / record).read_bytes() != content:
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
    """Whether the begun store or direct_sv step's file ``name`` is one of ``chromosome``'s."""
    parts = name.split("/")
    if parts[0] == STORE:
        return chromosome in parts[1:-1]
    return len(parts) == 2 and parts[0] in STORE_CHROMOSOME_FILES and parts[1].split(".", 1)[0] == chromosome


def _chromosomes(step: str, names: Collection[str]) -> dict[str, list[str]]:
    """The chromosomes a begun store or direct_sv ``step`` has finished among its files ``names``: each one's files by its record,
    chromosomes/<chromosome>.json."""
    finished = [name.removeprefix("chromosomes/").removesuffix(".json") for name in sorted(names) if name.startswith("chromosomes/") and name.endswith(".json")]
    found = {chromosome: [name for name in sorted(names) if _of_chromosome(name, chromosome)] for chromosome in finished}
    return {
        f"chromosomes/{chromosome}.json": files for chromosome, files in found.items()
        if step != "direct_sv" or f"rows/{chromosome}.npz" in files
    }


def _refuse_other(remote: Remote, step: str, key: str) -> None:
    """Raise where the mirror holds ``step`` under another key. This run's driver removed what it replaces before it began the step
    (``pipeline._give_up_others``), so another job makes this run from other code or another config, and one of the two has to stop:
    writing over each other's work, neither would keep any."""
    other = key_at(remote, step)
    if other not in (None, key):
        raise ValueError(f"the mirror holds {step} under the key {other[:16]}, not this job's {key[:16]}: another job makes this run from other code or config.")


def _push_step(remote: Remote, place: Path, bases: Sequence[Base]) -> Base | None:
    """Send a completed step, and then remove what it no longer needs; or, where a base holds it whole under the same COMPLETE_FILE,
    remove this mirror's own copy and return that base. A whole mirrored copy under the same key is the same step, made again from
    the same inputs: it is kept, never removed to be sent again, so the mirror always holds one."""
    name, content = place.name, (place / COMPLETE_FILE).read_bytes()  # before its files are listed: a step made again meanwhile is seen by its record
    entries = [path for path in sorted(place.rglob("*")) if path.relative_to(place).parts[0] != BATCHES]
    sizes = {path.relative_to(place).as_posix(): path.stat().st_size for path in entries if path.is_file() and path != place / COMPLETE_FILE}

    def whole(record: bytes | None, held: Mapping[str, int]) -> bool:
        return record == content and all(held.get(f"{name}/{file}") == size for file, size in sizes.items())

    def released(held: Mapping[str, int]) -> list[str]:
        return sorted(held.keys() - {f"{name}/{file}" for file in (*sizes, COMPLETE_FILE)})

    held = remote.sizes(f"{name}/")
    if whole(remote.read(f"{name}/{COMPLETE_FILE}"), held):
        remote.delete(released(held))
        return None
    for base in bases if name in CARRIED else ():
        if whole(base.remote.read(f"{name}/{COMPLETE_FILE}"), base.remote.sizes(f"{name}/")):
            if held:
                LOGGER.info("run mirror: %s is carried by the base %s; this mirror's own copy is removed", name, base.url)
            remote.delete(sorted(held, key=lambda other: other != f"{name}/{COMPLETE_FILE}"))
            return base
    _refuse_other(remote, name, json.loads(content)["key"])
    if f"{name}/{COMPLETE_FILE}" in held and all(f"{name}/{file}" in held for file in sizes):
        return None
    remote.write(f"{name}{DIRECTORIES}", json.dumps(_relative((path for path in entries if path.is_dir()), place)).encode())
    sent = _send(remote, held, name, place, sizes, COMPLETE_FILE, content)
    remote.delete(released(held))
    LOGGER.info("run mirror: pushed %s, %d files of %s", name, sent, _gigabytes(sizes.values()))
    return None


def _push_begun(remote: Remote, place: Path, push_units: Callable[[Path, str, Mapping[str, int]], None]) -> None:
    """Send what a step that is not complete has finished, unless the mirror holds the step complete under the same key."""
    key = (place / KEY_FILE).read_bytes()
    _refuse_other(remote, place.name, key.decode())
    held = remote.sizes(f"{place.name}/")
    if f"{place.name}/{COMPLETE_FILE}" in held:
        return
    if f"{place.name}/{KEY_FILE}" not in held:
        remote.write(f"{place.name}/{KEY_FILE}", key)
    names = _relative((path for path in place.rglob("*") if path.is_file()), place) if place.name in CARRIED else ()
    for record, files in _chromosomes(place.name, names).items():
        _send(remote, held, place.name, place, files, record, (place / record).read_bytes())
    push_units(place, place.name, held)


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
    file the driver moves away during the push (a step set aside, a released unit) ends that directory's push for this time. A unit or step whose push fails does not stop the others': the push sends the
    rest and then raises ``PushIncomplete``. Only a push that sent everything removes what the restart folders no longer
    hold (``_left``), found before anything is sent: what took its place is then on the mirror."""
    failed: list[tuple[str, BaseException]] = []
    moved: list[str] = []

    def failing(name: str, error: Exception) -> None:
        LOGGER.warning("run mirror: %s was not pushed (%s: %s); the push goes on", name, type(error).__name__, error)
        failed.append((name, error))

    def push_units(folder: Path, prefix: str, held: Mapping[str, int]) -> None:
        mirrored = _records(remote, _named(held), held)
        # A finished model first: it is the fit's newest state, and Stage 0's LD store takes minutes to send.
        for place in sorted(places(folder), key=lambda place: (place.parent.name != "models", place)):
            name = f"{prefix}/{place.relative_to(folder).as_posix()}"
            try:
                _push_unit(remote, place, name, held, mirrored.get(name))
            except FileNotFoundError as error:
                LOGGER.info("run mirror: %s moved during the push (%s); what took its place is pushed next time", name, error)
                moved.append(name)
            except Exception as error:  # noqa: BLE001 - one unit's refused or broken upload must not stop the others'
                failing(name, error)

    folders = {f"{RESTART_DIRECTORY}/{arm}": folder for arm in arms or ARMS if (folder := run_directory / RESTART_DIRECTORY / arm).is_dir()}
    names = {prefix: remote.sizes(f"{prefix}/") for prefix in folders}
    left = _left(run_directory, [name for held in names.values() for name in held])
    for prefix, folder in folders.items():
        push_units(folder, prefix, names[prefix])
    references: set[str] = set()
    for step in STEP_NAMES:
        place = run_directory / step
        # A region's link to its run's step is sent by the run's own push.
        if place.is_symlink() or not (place / KEY_FILE).is_file():
            continue
        try:
            if not (place / COMPLETE_FILE).is_file():
                _push_begun(remote, place, push_units)
            elif (carrier := _push_step(remote, place, bases)) is not None:
                references.add(carrier.reference)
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
    """Fill a run directory from the mirror: every step it does not hold, complete or what is finished of it, and the restart
    units of ``arms`` (every arm's where None). A step of CARRIED that the mirror lacks comes from the first of ``bases`` that
    holds it, and a store that a later completed step's replaces is linked to the ``mount``. Steps are downloaded aside and
    renamed into place; one whose COMPLETE_FILE changes meanwhile stops the restore. ``finishing``: for a run that only finishes,
    no store and no restart unit, and of the steps before the fit only their keys and records and the files of FINISH_INPUTS."""
    names = remote.sizes("")
    run_directory.mkdir(parents=True, exist_ok=True)
    here = Base(remote, "", mount)
    listings = [(here, names), *((base, base.remote.sizes("")) for base in bases)]
    sources: dict[str, tuple[Base, dict[str, int]]] = {}
    for step in STEP_NAMES:
        for source, listed in listings if step in CARRIED and f"{step}/{KEY_FILE}" not in names else listings[:1]:
            if f"{step}/{COMPLETE_FILE}" in listed:
                sources[step] = source, {name: size for name, size in listed.items() if name.startswith(f"{step}/")}
                break
    replaced = _replaced_stores([name for _source, held in sources.values() for name in held])
    planned, objects = [], []
    for step in STEP_NAMES:
        if (run_directory / step).exists() or (step not in sources and f"{step}/{KEY_FILE}" not in names):
            continue
        aside = run_directory / f"{step}{RESTORING}"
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
                held, directories = {name: held[name] for name in (f"{step}/{KEY_FILE}", f"{step}/{COMPLETE_FILE}")}, []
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
            chromosomes = _chromosomes(step, [entry.removeprefix(f"{step}/") for entry in names if entry.startswith(f"{step}/")])
            chosen = [KEY_FILE, *chromosomes, *(file for files in chromosomes.values() for file in files)]
            held = {f"{step}/{file}": names[f"{step}/{file}"] for file in chosen}
        planned.append((step, aside, source, marker, held))
        objects.extend((source.remote, entry, aside / entry.removeprefix(f"{step}/"), size) for entry, size in held.items())
    digests = dict(zip((path for _remote, _name, path, _size in objects), download(objects, hashed=True)))
    for name, aside, source, marker, held in planned:
        if marker is None:
            begun = {entry: size for entry, size in names.items() if entry.startswith(f"{name}/")}
            _fetch(remote, begun, {unit: aside / unit.removeprefix(f"{name}/") for unit in _named(begun)})
        elif source.remote.read(f"{name}/{COMPLETE_FILE}") != marker:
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


def _named(held: Iterable[str]) -> list[str]:
    """The names of the units whose record is among the mirror's names ``held``."""
    return [name.removesuffix(f"/{RECORD}") for name in held if name.endswith(f"/{RECORD}")]


def _records(remote: Remote, units: Iterable[str], held: Mapping[str, int]) -> dict[str, bytes]:
    """The record of each of ``units`` that is whole on the mirror, which lists ``held``."""
    named = [name for name in units if f"{name}/{RECORD}" in held]
    with ThreadPoolExecutor(max_workers=cpus()) as pool:
        found = zip(named, pool.map(lambda name: remote.read(f"{name}/{RECORD}"), named))
        return {
            name: raw for name, raw in found
            if raw is not None and all(held.get(f"{name}/{file}") == size for file, size in json.loads(raw)["files"].items())
        }


def _fetch(remote: Remote, held: Mapping[str, int], wanted: Mapping[str, Path]) -> set[str]:
    """Bring the units ``wanted`` names on the mirror, which lists ``held``, each to its place, and return the names of those that came.
    Each is downloaded aside and renamed into place. One that is not whole there, or changed meanwhile, does not come."""
    before = _records(remote, wanted, held)
    asides = {name: wanted[name].with_name(f".{wanted[name].name}{RESTORING}") for name in before}
    for aside in asides.values():
        if aside.exists():
            shutil.rmtree(aside)
        aside.mkdir(parents=True)
    files = {name: json.loads(raw)["files"] for name, raw in before.items()}
    download([(remote, f"{name}/{file}", asides[name] / file, size) for name in before for file, size in files[name].items()], hashed=False)
    after = _records(remote, before, held)
    came = {name for name, raw in before.items() if after.get(name) == raw}
    for name, aside in asides.items():
        if name not in came:
            LOGGER.info("run mirror: %s changed on the mirror while it was brought here", name)
            shutil.rmtree(aside)
            continue
        write_record(aside, before[name])
        if wanted[name].exists():
            discard(wanted[name])
        os.rename(aside, wanted[name])
    if came:
        LOGGER.info("run mirror: brought %d units of %s", len(came), _gigabytes(size for name in came for size in files[name].values()))
    return came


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


def fetch_restart(remote: Remote, run_directory: Path, arm: str) -> None:
    """The restart folder of ``arm``, with the mirror's whole units, where this disk does not have it. It is made aside and renamed
    into place at the end, so the folder is here only when all of it is. A unit that changed meanwhile is made again."""
    prefix, folder = f"{RESTART_DIRECTORY}/{arm}/", run_directory / RESTART_DIRECTORY / arm
    held = {} if folder.exists() else remote.sizes(prefix)
    if not held:
        return
    aside = folder.with_name(f".{arm}{RESTORING}")
    if aside.exists():
        shutil.rmtree(aside)
    aside.mkdir(parents=True)
    _fetch(remote, held, {name: aside / name.removeprefix(prefix) for name in _named(held)})
    os.rename(aside, folder)


def fetch_units(remote: Remote, place: Path, key: str) -> None:
    """Bring to ``place``, a step begun on this disk under ``key``, what the mirror holds finished of it under the same key and this
    disk lacks: its units, and a store or direct_sv step's chromosomes, each one's record last, so that a chromosome cut off here
    is made again as after any stop."""
    step = place.name
    if key_at(remote, step) != key:
        return
    held = remote.sizes(f"{step}/")
    units = {unit: place / unit.removeprefix(f"{step}/") for unit in _named(held) if unit != step}
    _fetch(remote, held, {unit: here for unit, here in units.items() if read_record(here) is None})
    chromosomes = _chromosomes(step, [name.removeprefix(f"{step}/") for name in held])
    lacking = {record: files for record, files in chromosomes.items() if not (place / record).is_file()}
    before = {record: remote.read(f"{step}/{record}") for record in lacking}
    download([(remote, f"{step}/{file}", place / file, held[f"{step}/{file}"]) for files in lacking.values() for file in files], hashed=False)
    for record, files in lacking.items():
        raw = before[record]
        if raw is None or remote.read(f"{step}/{record}") != raw:
            LOGGER.info("run mirror: %s/%s changed on the mirror while it was brought here; it is made again", step, record)
            continue
        sync(*(place / file for file in files))
        (place / record).parent.mkdir(exist_ok=True)
        (aside := place / f".{Path(record).name}").write_bytes(raw)
        os.replace(aside, place / record)
        LOGGER.info("run mirror: brought %s/%s here, %d files of %s", step, record, len(files), _gigabytes(held[f"{step}/{file}"] for file in files))


# ---------------------------------------------------------------------------
# The other arm's parts
# ---------------------------------------------------------------------------


def _adopt_arm(run_directory: Path, partner: Remote, arm: str, listed: dict, handoff: str) -> bool:
    """The units the partner's ``handoff`` of ``arm`` lists (``adopt``) and this run lacks, then the handoff itself; False where one is
    not whole in the partner's mirror."""
    held = {name: size for step in ("fit", *ARM_PARTS) for name, size in partner.sizes(f"{step}/").items()}
    parts = {"fit": [f"models/{arm}/{trait}" for trait in listed["models"]], **{step: [f"{BATCHES}/{name}" for name in listed[step]] for step in ARM_PARTS}}
    units = [f"{step}/{part}" for step, names in parts.items() if not (run_directory / step / COMPLETE_FILE).is_file() for part in names]
    lacking = {unit: run_directory / unit for unit in units if read_record(run_directory / unit) is None}
    return _fetch(partner, held, lacking) == lacking.keys() and bool(_fetch(partner, held, {handoff: run_directory / handoff}))


def adopt(run_directory: Path, partner: Remote) -> bool:
    """Bring the other arm's parts from ``partner``, the mirror of the run that fitted it, into this run's steps, so that this
    run can finish with no store; whether every arm's parts are then here. The partner's handoff
    (``all_of_us.effects.arm_handoff``) names them, and each is renamed into place, the handoff last. False where the partner has
    no handoff: its job is not done, or has finished the run itself. Parts made under other step keys than this run's are an
    error."""
    regions = run_directory / REGIONS_DIRECTORY
    if regions.is_dir():
        return all([adopt(region, partner.within(f"{REGIONS_DIRECTORY}/{region.name}/")) for region in sorted(regions.iterdir()) if region.is_dir()])
    if (run_directory / "effects" / COMPLETE_FILE).is_file():
        return True
    from all_of_us.effects import HANDOFF, arm_handoff

    keys = {step: key_at(Disk(run_directory), step) for step in ("fit", *ARM_PARTS)}
    for step, key in keys.items():
        if (run_directory / step / COMPLETE_FILE).is_file():
            continue
        if key is None:
            raise ValueError(f"{run_directory} holds no {step} part to finish from: its own arm's job has not done its parts.")
        mirrored = partner.read(f"{step}/{KEY_FILE}")
        if mirrored is None:
            LOGGER.info("run mirror: the partner holds no %s part: its job has not done its parts", step)
            return False
        if mirrored.decode() != key:
            raise ValueError(f"the partner's {step} part is keyed {mirrored.decode()[:16]}, not {key[:16]} as this run's: the runs differ in config or code.")
    effects = run_directory / "effects"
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
            whole = _adopt_arm(run_directory, partner, arm, listed, unit)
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
