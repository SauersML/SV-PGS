"""The run directory's copy in the workspace bucket, which carries a run from one Google Batch job to the next. Each job works on
a new disk (https://docs.cloud.google.com/batch/docs/create-run-job-storage): ``push`` copies the run's durable state to the mirror
while the driver runs and once more after it, and the driver brings back what it reads (``run.Run.find``, ``fetch_units``,
``fetch_restart``).

That state is made of units, each a set of files and the record that marks them whole: a completed step's directory, what a
begun step has finished (``units``, ``_chromosomes``), what a stopped fit goes on from (``units``), and the same of each region's run. A record
is sent after its files and removed before one of them is replaced, so a unit without a record is never brought back; everything
else is made again.

A restart folder, an arm's or the sample tables', is one with its copy: it comes to a disk only as a whole, and a push removes
from the copy what the folder no longer holds. A disk without the folder removes nothing, and a job pushes only the tables' and
those of the arms it fits. An arm has one, and one more for each job that fits some of its traits (``Run.restart``), which nobody
else writes to while that job runs."""
from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sv_pgs.finished import AWAY, RECORD, UNDER_WAY, discard, places, read_record, sync, write_record
from all_of_us.bucket import GcsRemote, Object, Remote, cpus, crc32c, download
from all_of_us.config import ARMS, REGIONS_DIRECTORY
from all_of_us.run import (
    ARM_DONE,
    BASES,
    BATCHES,
    CARRIED,
    COMPLETE_FILE,
    DIRECTORIES,
    KEY_FILE,
    RESTART_DIRECTORY,
    RESTORING,
    STEP_NAMES,
    TABLES,
    key_at,
    superseded,
)

LOGGER = logging.getLogger(__name__)
STORE = "store"
"""A step's store payload, <step>/store: a full copy of the genotype codes."""
STORE_CHROMOSOME_FILES = ("fill", "reported", "rows")
"""The store and direct_sv steps' per-chromosome files beside their store, <directory>/<chromosome>.<suffix>. Inside
store/, a chromosome's files are those under a directory named for it."""


def _is_there(held: Mapping[str, Object], name: str, size: int) -> bool:
    return name in held and held[name].size == size


def _send(
    remote: Remote, held: Mapping[str, Object], name: str, directory: Path, files: Collection[str], record: str, content: bytes, parts: bool = False,
    key: str | None = None,
) -> int:
    """Send the unit of ``files`` under ``directory`` to ``name``/ on the mirror, which lists ``held``, unless it is whole there;
    the number of files sent. A file there with this one's size and CRC32C stays, so a push that was cut off goes on where it
    stopped. The ``record`` there is removed first and written last, with the ``content`` it had here beside ``files``, unless
    another took its place meanwhile, on this disk or, of a step made under ``key``, on the mirror. With ``parts``, files go one after
    another, each in parts."""
    alike = {file for file in files if _is_there(held, f"{name}/{file}", (directory / file).stat().st_size)}
    if f"{name}/{record}" in held:
        if len(alike) == len(files) and remote.read(f"{name}/{record}") == content:
            return 0
        remote.delete([f"{name}/{record}"])

    def there(file: str) -> bool:
        return file in alike and held[f"{name}/{file}"].crc32c == crc32c(directory / file)

    with ThreadPoolExecutor(max_workers=cpus()) as pool:
        sent = [file for file, found in zip(files, pool.map(there, files)) if not found]
        if not parts:
            list(pool.map(lambda file: remote.upload(directory / file, f"{name}/{file}"), sent))
    if parts:
        for file in sent:
            remote.upload_parts(directory / file, f"{name}/{file}")
    if (directory / record).read_bytes() != content:
        raise FileNotFoundError(f"{directory / record} was replaced while its files were sent.")
    if key is not None:
        _refuse_other(remote, name, key, begun=True)
    remote.write(f"{name}/{record}", content)
    return len(sent) + 1


def _relative(paths: Iterable[Path], root: Path) -> list[str]:
    return [path.relative_to(root).as_posix() for path in paths]


def _gigabytes(sizes: Iterable[int]) -> str:
    return f"{sum(sizes) / 1e9:.1f} GB"


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def mirrors(url: str, bases: Iterable[str] = ()) -> tuple[Remote, list[Remote]]:
    """The mirror at ``url`` of a run, and those of the runs it is based on (``bases_of``)."""
    remote = GcsRemote(url)
    return remote, bases_of(remote, bases, GcsRemote)


def bases_of(remote: Remote, urls: Iterable[str], opened: Callable[[str], Remote]) -> list[Remote]:
    """The mirrors of the runs that the run of ``remote`` is based on, each once: ``urls`` first, then those its mirror names (BASES),
    then those each of them names in turn, whose steps that one does not hold itself. So a run need be given its base only until
    it has found a step there, and a run based on another based run reads both."""
    def named(mirror: Remote) -> list[str]:
        return ["gs://" + name.removeprefix(f"{BASES}/") for name in sorted(mirror.objects(f"{BASES}/"))]

    found: dict[str, Remote] = {}
    pending = [*urls, *named(remote)]
    while pending:
        url = pending.pop(0)
        if url not in found and url != remote.url:
            found[url] = opened(url)
            pending.extend(named(found[url]))
    return list(found.values())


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


def supersede(remote: Remote, step: str, key: str) -> None:
    """Rename ``step``, which the mirror holds under ``key``, as ``run.set_aside`` does on the disk: all of it is copied, its record last,
    and then removed, its record first, then those of its parts, and its key last. Cut off anywhere, it is whole under one of the two
    names, and what is left under its own is neither finished nor another key's, so the next driver removes the rest.

    Each object is copied and removed only at the generation listed here, so what the run's other job, which may do the same at the same
    time, has since made there stays. A whole copy that is there already is this very step, set aside before, and is kept."""
    aside, record, own_key = superseded(step, key), f"{step}/{COMPLETE_FILE}", f"{step}/{KEY_FILE}"
    listed = {**remote.objects(f"{step}/"), **remote.objects(f"{step}{DIRECTORIES}")}
    if key_at(remote, step) != key:  # after the listing: the other job has already made way, and what is listed may be its own
        return

    def copy(name: str) -> None:
        if name in listed:
            remote.copy(name, listed[name].generation, aside + name.removeprefix(step))

    def remove(name: str) -> None:
        if name in listed:
            remote.remove(name, listed[name].generation)

    others = [name for name in listed if name not in (record, own_key)]
    marks = [name for name in others if name.endswith(f"/{RECORD}") or name.startswith(f"{step}/chromosomes/")]
    with ThreadPoolExecutor(max_workers=cpus()) as pool:
        if remote.read(f"{aside}/{COMPLETE_FILE}") is None:
            list(pool.map(copy, (*others, own_key)))
            copy(record)
        remove(record)
        list(pool.map(remove, marks))
        list(pool.map(remove, set(others).difference(marks)))
        remove(own_key)
    LOGGER.info("run mirror: %s was made from other inputs; kept as %s", step, aside)


def _refuse_other(remote: Remote, step: str, key: str, begun: bool = False) -> None:
    """Raise where the mirror holds ``step`` under another key, or, once this push has ``begun`` to send it, no longer under this one.
    This run's driver set aside what it replaces before it began the step (``pipeline._give_up_others``), so another job makes this run
    from other code or another config, and one of the two has to stop: writing over each other's work, neither would keep any."""
    other = key_at(remote, step)
    if other != key and (begun or other is not None):
        shown = "no key" if other is None else f"the key {other[:16]}"
        raise ValueError(f"the mirror holds {step} under {shown}, not this job's {key[:16]}: another job makes this run from other code or config.")


def _take(remote: Remote, step: str, key: str) -> None:
    """Put ``step``'s key on the mirror. Of two jobs that do so at once the first has the step, and the other raises unless its key is the
    same. A finished step's KEY_FILE there may be an older one: its record says whose it is."""
    if remote.claim(f"{step}/{KEY_FILE}", key.encode()) != key.encode():
        _refuse_other(remote, step, key, begun=True)
        remote.write(f"{step}/{KEY_FILE}", key.encode())


def _push_step(remote: Remote, place: Path, bases: Sequence[Remote]) -> None:
    """Send a completed step, and then remove what it no longer needs, unless it was brought from a base, which has the same
    COMPLETE_FILE. A finished copy there under the same key is the same step, made from the same inputs: it stays with its record, only
    its batches go, and it gets the files that it lacks. So the mirror always holds one, and what this disk has lost of it stays there.
    A record with no file of the step beside it is no step, and is not sent."""
    name, content = place.name, (place / COMPLETE_FILE).read_bytes()  # before its files are listed: a step made again meanwhile is seen by its record
    entries = [path for path in sorted(place.rglob("*")) if path.relative_to(place).parts[0] != BATCHES]
    sizes = {path.relative_to(place).as_posix(): path.stat().st_size for path in entries if path.is_file() and path != place / COMPLETE_FILE}
    # What came here without its store's codes is whole where it came from.
    if (place / AWAY).is_file() or name in CARRIED and any(base.read(f"{name}/{COMPLETE_FILE}") == content for base in bases):
        return
    key = json.loads(content)["key"]
    _refuse_other(remote, name, key)
    if sizes.keys() <= {KEY_FILE}:
        return

    held = remote.objects(f"{name}/")
    batches = [file for file in sorted(held) if file.startswith(f"{name}/{BATCHES}/")]
    if f"{name}/{COMPLETE_FILE}" in held:
        for file in sizes:
            if f"{name}/{file}" not in held:
                remote.upload(place / file, f"{name}/{file}")
        remote.delete(batches)
        return
    _take(remote, name, key)
    remote.write(f"{name}{DIRECTORIES}", json.dumps(_relative((path for path in entries if path.is_dir()), place)).encode())
    # What is no file of the step goes before its record comes, so that nothing is removed under a standing record; but the batches, from
    # which the step could be made again, only after it. Who fetches a finished step leaves them (``run.fetch_step``).
    remote.delete(sorted(held.keys() - {f"{name}/{file}" for file in (*sizes, KEY_FILE)} - set(batches)))
    sent = _send(remote, held, name, place, [file for file in sizes if file != KEY_FILE], COMPLETE_FILE, content, key=key)
    remote.delete(batches)
    LOGGER.info("run mirror: pushed %s, %d files of %s", name, sent, _gigabytes(sizes.values()))


def _push_begun(remote: Remote, place: Path, push_units: Callable[[Path, str, Mapping[str, Object]], None]) -> None:
    """Send what a step that is not complete has finished, unless the mirror holds the step complete under the same key."""
    key = (place / KEY_FILE).read_text()
    _refuse_other(remote, place.name, key)
    held = remote.objects(f"{place.name}/")
    if f"{place.name}/{COMPLETE_FILE}" in held:
        return
    if f"{place.name}/{KEY_FILE}" not in held:
        _take(remote, place.name, key)
    names = _relative((path for path in place.rglob("*") if path.is_file()), place) if place.name in CARRIED else ()
    finished = _chromosomes(place.name, names)
    for record, files in finished.items():
        _send(remote, held, place.name, place, files, record, (place / record).read_bytes(), key=key)
    push_units(place, place.name, held)
    # The batches that a finished chromosome was made of.
    done = {Path(record).stem for record in finished}
    remote.delete([name for name in sorted(held) if name.startswith(f"{place.name}/{BATCHES}/") and name.split("/")[2] in done])


class PushIncomplete(RuntimeError):
    """A push that sent all it could but ``failures``' (each restart unit's prefix or step, with its error): the job's
    pusher (launcher/workspace/run_step.sh) counts it a failed push, and the next push sends them again."""

    def __init__(self, failures: list[tuple[str, BaseException]]) -> None:
        shown = "; ".join(f"{name} ({type(error).__name__}: {error})" for name, error in failures[:3])
        super().__init__(f"{len(failures)} not pushed: {shown}{' ...' if len(failures) > 3 else ''}")
        self.failures = failures
        self.names = [name for name, _error in failures]


def push(run_directory: Path, remote: Remote, bases: Sequence[Remote] = (), arms: Sequence[str] | None = None, ending: bool = False) -> None:
    """Send the run's durable state that the mirror lacks: the restart units first (a finished model is the newest
    progress), of the fit's those of ``arms`` only where given (a job that fits those arms), then the steps, but those of ``bases``. A
    file the driver moves away during the push (a step set aside, a released unit) ends that directory's push for this time. A
    unit or step whose push fails does not stop the others': the push sends the rest and then raises ``PushIncomplete``.

    Only a push that sent everything removes what the restart folders no longer hold (``_left``), found before anything is sent:
    what took its place is then on the mirror. And only after everything else goes an arm's ARM_DONE, with which another arm's job
    takes this one's parts for whole. A push during which something moved leaves it to the next one, and there is a next one: only a
    driver moves anything, and the job pushes once more after its driver has ended. What a fit under way goes on from is pushed by itself.

    On a machine that is ``ending`` in seconds, a push beside a fit sends what the fit has finished and saved and nothing else: the rest can be made
    again, and its sending would keep the save that comes meanwhile from going out."""
    failed: list[tuple[str, BaseException]] = []
    moved: list[str] = []

    def failing(name: str, error: Exception) -> None:
        LOGGER.warning("run mirror: %s was not pushed (%s: %s); the push goes on", name, type(error).__name__, error)
        failed.append((name, error))

    def push_units(folder: Path, prefix: str, held: Mapping[str, Object], models: Collection[bool] = (True, False)) -> None:
        found = [place for place in places(folder) if UNDER_WAY not in place.relative_to(folder).parts and (place.parent.name == "models") in models]
        send(sorted(found, key=lambda place: (place.name == ARM_DONE, place)), folder, prefix, held, moved)

    def push_journal(journal: str) -> None:
        """What one fit goes on from. Fits are saved while others' saves are sent, so each is looked up when its turn comes, and what was there before
        goes as soon as all of the new save is there, whatever else moved."""
        folder, held = run_directory / journal, {name: found for name, found in mirrored_names.items() if journal_of(name) == journal}
        before, released, gone = len(failed), _left(run_directory, held), []
        # The save itself comes after the values it names.
        found = sorted((place for place in places(folder) if place.parent == folder), reverse=True)
        send(found, folder, journal, held, gone)
        if found and not gone and len(failed) == before:
            remote.delete(_left(run_directory, released))

    def send(units: Iterable[Path], folder: Path, prefix: str, held: Mapping[str, Object], gone: list[str]) -> None:
        mirrored = _records(remote, _named(held), held)
        for place in units:
            if place.name == ARM_DONE and (failed or moved):
                continue
            name = f"{prefix}/{place.relative_to(folder).as_posix()}"
            try:
                _push_unit(remote, place, name, held, mirrored.get(name))
            except FileNotFoundError as error:
                LOGGER.info("run mirror: %s moved during the push (%s); what took its place is pushed next time", name, error)
                gone.append(name)
            except Exception as error:  # noqa: BLE001 - one unit's refused or broken upload must not stop the others'
                failing(name, error)

    folders = {f"{RESTART_DIRECTORY}/{name}": run_directory / RESTART_DIRECTORY / name for arm in (*(arms or ARMS), TABLES) for name in restart_folders(None, run_directory, arm)}
    names = {prefix: remote.objects(f"{prefix}/") for prefix in folders}
    mirrored_names = {name: found for held in names.values() for name, found in held.items()}
    journals = {
        place.parent.relative_to(run_directory).as_posix() for folder in folders.values() for place in places(folder) if UNDER_WAY in place.relative_to(folder).parts
    }

    def journal_of(name: str) -> str | None:
        """The innermost of the ``journals`` that ``name`` is in."""
        return max((journal for journal in journals if name.startswith(f"{journal}/")), key=len, default=None)

    left = _left(run_directory, [name for name in mirrored_names if journal_of(name) is None])
    # The fit's newest state first: its finished models, then what each fit goes on from. The rest can be made again, and can take minutes to send.
    for prefix, folder in folders.items():
        push_units(folder, prefix, names[prefix], models=(True,))
    for journal in sorted(journals):
        push_journal(journal)
    everything = not ending or not (run_directory / "fit" / KEY_FILE).is_file() or (run_directory / "fit" / COMPLETE_FILE).is_file()
    for prefix, folder in folders.items() if everything else ():
        push_units(folder, prefix, names[prefix], models=(False,))
    for step in STEP_NAMES if everything else ():
        place = run_directory / step
        # A region's link to its run's step is sent by the run's own push.
        if place.is_symlink() or not any((place / file).is_file() for file in (KEY_FILE, COMPLETE_FILE)):
            continue
        try:
            if (place / COMPLETE_FILE).is_file():
                _push_step(remote, place, bases)
            else:
                _push_begun(remote, place, push_units)
        except FileNotFoundError as error:
            LOGGER.info("run mirror: %s moved during the push (%s); it is pushed next time", step, error)
            moved.append(step)
        except Exception as error:  # noqa: BLE001 - one step's failed upload must not stop the others'
            failing(step, error)
    if everything and left and not failed and not moved:
        remote.delete(_left(run_directory, left))
        LOGGER.info("run mirror: removed %d restart files the fit released", len(left))
    regions = run_directory / REGIONS_DIRECTORY
    for region in sorted(regions.iterdir()) if regions.is_dir() else ():
        inside = f"{REGIONS_DIRECTORY}/{region.name}/"
        try:
            push(region, remote.within(inside), arms=arms, ending=ending)
        except PushIncomplete as incomplete:
            failed.extend((inside + name, error) for name, error in incomplete.failures)
    if failed:
        raise PushIncomplete(failed) from failed[0][1]


# ---------------------------------------------------------------------------
# What a stopped fit goes on from
# ---------------------------------------------------------------------------


def _named(held: Iterable[str]) -> list[str]:
    """The names of the units whose record is among the mirror's names ``held``."""
    return [name.removesuffix(f"/{RECORD}") for name in held if name.endswith(f"/{RECORD}")]


def _records(remote: Remote, units: Iterable[str], held: Mapping[str, Object]) -> dict[str, bytes]:
    """The record of each of ``units`` that is whole on the mirror, which lists ``held``."""
    named = [name for name in units if f"{name}/{RECORD}" in held]
    with ThreadPoolExecutor(max_workers=cpus()) as pool:
        found = zip(named, pool.map(lambda name: remote.read(f"{name}/{RECORD}"), named))
        return {
            name: raw for name, raw in found
            if raw is not None and all(_is_there(held, f"{name}/{file}", size) for file, size in json.loads(raw)["files"].items())
        }


def _fetch(remote: Remote, held: Mapping[str, Object], wanted: Mapping[str, Path]) -> None:
    """Bring the units ``wanted`` names on the mirror, which lists ``held``, each to its place.
    Each is downloaded aside and renamed into place. One that is not whole there, or changed since it was listed, does not come."""
    before = _records(remote, wanted, held)
    asides = {name: wanted[name].with_name(f".{wanted[name].name}{RESTORING}") for name in before}
    for aside in asides.values():
        if aside.exists():
            shutil.rmtree(aside)
        aside.mkdir(parents=True)
    files = [(name, file) for name, raw in before.items() for file in json.loads(raw)["files"]]
    digests = download([(remote, f"{name}/{file}", asides[name] / file, held[f"{name}/{file}"]) for name, file in files])
    came = before.keys() - {name for (name, _file), digest in zip(files, digests) if digest is None}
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
        LOGGER.info("run mirror: brought %d units of %s", len(came), _gigabytes(held[f"{name}/{file}"].size for name, file in files if name in came))


def _left(run_directory: Path, names: Iterable[str]) -> list[str]:
    """Those of the mirror's ``names`` whose folder is not on this disk, each unit's record before its files."""
    return sorted((name for name in names if not (run_directory / name).parent.is_dir()), key=lambda name: not name.endswith(f"/{RECORD}"))


def _push_unit(remote: Remote, place: Path, name: str, held: Mapping[str, Object], mirrored: bytes | None) -> None:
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


def restart_folders(remote: Remote | None, run_directory: Path, arm: str) -> list[str]:
    """The names of ``arm``'s (or TABLES') restart folders on this disk and, where given, on the mirror (``Run.restart``)."""
    root = run_directory / RESTART_DIRECTORY
    here = [folder.name for folder in root.iterdir() if folder.is_dir()] if root.is_dir() else []
    there = [] if remote is None else [name.split("/")[1] for name in remote.objects(f"{RESTART_DIRECTORY}/{arm}")]
    return sorted({name for name in (*here, *there) if name.partition(".")[0] == arm})


def fetch_models(remote: Remote | None, run_directory: Path, arm: str, own: str, models: Iterable[int]) -> None:
    """Those of ``models`` that the restart folder ``own`` lacks come into it from the other folders of ``arm``, on this disk or on the mirror, where other jobs
    have finished them. A mirror's copy stays where it is until the arm is finished."""
    root = run_directory / RESTART_DIRECTORY
    lacking = {str(model) for model in models if read_record(root / own / "models" / str(model)) is None}
    for name in restart_folders(None, run_directory, arm):
        for model in sorted(lacking) if name != own else ():
            place, target = root / name / "models" / model, root / own / "models" / model
            if read_record(place) is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    discard(target)
                os.rename(place, target)
                lacking.remove(model)
    if remote is None or not lacking:
        return
    held = remote.objects(f"{RESTART_DIRECTORY}/{arm}")
    found = {name.rpartition("/")[2]: name for name in _named(held) if (parts := name.split("/"))[1].partition(".")[0] == arm and parts[1] != own and parts[2:-1] == ["models"]}
    _fetch(remote, held, {name: root / own / "models" / model for model, name in found.items() if model in lacking})


def fetch_restart(remote: Remote, run_directory: Path, own: str) -> None:
    """The restart folder ``own``, with the mirror's whole units, where this disk does not have it. It is made aside and renamed
    into place at the end, so the folder is here only when all of it is. A unit that changed meanwhile is made again."""
    prefix, folder = f"{RESTART_DIRECTORY}/{own}/", run_directory / RESTART_DIRECTORY / own
    held = {} if folder.exists() else remote.objects(prefix)
    if not held:
        return
    aside = folder.with_name(f".{own}{RESTORING}")
    if aside.exists():
        shutil.rmtree(aside)
    aside.mkdir(parents=True)
    _fetch(remote, held, {name: aside / name.removeprefix(prefix) for name in _named(held)})
    os.rename(aside, folder)


def fetch_units(remote: Remote, place: Path, key: str, arms: Sequence[str], chromosomes: Sequence[str] | None = None) -> None:
    """Bring to ``place``, a step begun on this disk under ``key``, what the mirror holds finished of it under the same key and this
    disk lacks: its units, of the arms' only those of ``arms``, and a store or direct_sv step's chromosomes, each one's record last, so that a
    chromosome cut off here is made again as after any stop. Where ``chromosomes`` names some, this run makes only them, and nothing of the others comes."""
    step = place.name
    if key_at(remote, step) != key:
        return
    held = remote.objects(f"{step}/")
    # A unit lies in its arm's folder or in its chromosome's, and a finished chromosome needs its batches no more.
    left_out = {*ARMS} - {*arms} | {Path(record).stem for record in _chromosomes(step, [name.removeprefix(f"{step}/") for name in held])}

    def wanted(part: str) -> bool:
        return part not in left_out and (chromosomes is None or part in chromosomes)

    units = {unit: place / unit.removeprefix(f"{step}/") for unit in _named(held) if unit != step and wanted(unit.split("/")[2])}
    _fetch(remote, held, {unit: here for unit, here in units.items() if read_record(here) is None})
    lacking = {
        record: files for record, files in _chromosomes(step, [name.removeprefix(f"{step}/") for name in held]).items()
        if not (place / record).is_file() and (chromosomes is None or Path(record).stem in chromosomes)
    }
    before = {record: remote.read(f"{step}/{record}") for record in lacking}
    names = [file for files in lacking.values() for file in files]
    came = dict(zip(names, download([(remote, f"{step}/{file}", place / file, held[f"{step}/{file}"]) for file in names])))
    for record, files in lacking.items():
        raw = before[record]
        if raw is None or any(came[file] is None for file in files):
            LOGGER.info("run mirror: %s/%s changed on the mirror while it was brought here; it is made again", step, record)
            continue
        sync(*(place / file for file in files))
        (place / record).parent.mkdir(exist_ok=True)
        (aside := place / f".{Path(record).name}").write_bytes(raw)
        os.replace(aside, place / record)
        LOGGER.info("run mirror: brought %s/%s here, %d files of %s", step, record, len(files), _gigabytes(held[f"{step}/{file}"].size for file in files))
