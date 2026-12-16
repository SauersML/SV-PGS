"""The run directory's copy in the workspace bucket, which carries a run from one Google Batch job to the next. Each job works on
a new disk (https://docs.cloud.google.com/batch/docs/create-run-job-storage): ``restore`` fills it before the driver starts, and
``push`` copies the run's durable state back while the driver runs and once more after it.

That state is made of units, each a set of files and the record that marks them whole: a completed step's directory, what a
partial step has finished (``_units``), the fit's restart units (``restart_store``), and the same of each region's run. A record
is sent after its files and removed before one of them is replaced, so a unit without a record is never restored; everything else
is made again. A restart unit the fit released is removed from the mirror only by a disk that held that build of it (RECEIPT), so
no job removes another's.

Of a step's store that a later completed step's replaces, a restore makes only a link, where the bucket is mounted. Base mirrors
(``Base``) of other runs, only ever read, may carry a run's steps before the fit. ``adopt`` brings in the parts of the run that
fitted the other arm."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import multiprocessing
import os
import shutil
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_EXCEPTION, Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import lru_cache
from itertools import repeat
from pathlib import Path
from typing import Protocol

import google_crc32c

from sv_pgs.content_identity import GCS_MOUNTS, record_restored
from sv_pgs.postfit_checkpoint import BATCHES, RECORD, intact
from sv_pgs.restart_store import FORMAT, KINDS, MANIFEST, RestartStore
from sv_pgs.workspace_pipeline import (
    ARM_PARTS, ARMS, COMPLETE_FILE, FINISH_INPUTS, HANDOFF, KEY_FILE, REGIONS_DIRECTORY, RESTART_DIRECTORY, STEP_NAMES, arm_handoff,
)

LOGGER = logging.getLogger(__name__)
PARTIAL = ".partial"
RESTORING = ".restoring"
RECEIPT = ".pushed.json"
"""In the run's restart directory: each mutable unit file's size and modification time when it was last sent or restored, and the
build id of each mirrored unit this disk holds, which a push removes once the fit has released the unit here."""
COMPOSE_SOURCES = 32
"""Cloud Storage's compose: at most 32 source objects into one (cloud.google.com/storage/docs/composite-objects)."""
COMPOSING = ".composing"
"""Where a parallel composite upload's parts wait for their compose, under the mirror's root and outside every step's
and the restart store's names, so a part a killed push leaves behind is never read as a file of either."""
DIRECTORIES = ".directories.json"
"""Beside a mirrored step, its directories, which Cloud Storage keeps only as the prefixes of objects: an empty one is
restored from this list."""
STORE = "store"
"""A step's store payload, <step>/store: a full copy of the genotype codes."""
STORE_CHROMOSOME_FILES = ("fill", "reported", "calibration", "rows")
"""The store and direct_sv steps' per-chromosome files beside their store, <directory>/<chromosome>.<suffix>. Inside
store/, a chromosome's files are those under a directory named for it."""
CARRIED = STEP_NAMES[: STEP_NAMES.index("fit")]
"""The steps a base mirror can carry for a run: those before the fit, which runs of other traits share by key."""
BASES = ".bases"
"""In a run's mirror, an empty object .bases/<bucket>/<prefix> for each base that carries one of its completed steps, so that a
listing of the bucket shows which runs a base must outlive."""


# ---------------------------------------------------------------------------
# The bucket
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Version:
    """An object as a ranged read takes it: its size, the generation every range is read from (None where the mirror
    keeps none) and its CRC32C, big-endian."""

    size: int
    generation: int | None
    crc32c: bytes


class Remote(Protocol):
    """A mirror: objects named by their path relative to the run directory, '/'-separated, each whole or absent."""

    def within(self, prefix: str) -> Remote:
        """The mirror of the objects under ``prefix`` ('/'-ended), named relative to it."""

    def pool(self) -> Executor:
        """Workers, one per CPU this process may use, that call this mirror's methods at once."""

    def sizes(self, prefix: str) -> dict[str, int]: ...

    def read(self, name: str) -> bytes | None: ...

    def version(self, name: str) -> Version: ...

    def write(self, name: str, content: bytes) -> None: ...

    def upload(self, path: Path, name: str) -> None: ...

    def upload_parts(self, path: Path, name: str) -> None:
        """``upload`` of one large file in parts sent at once."""

    def download(self, name: str, path: Path) -> str | None:
        """The object in one stream; the SHA-256 of the bytes written, or None where it cannot say."""

    def download_range(self, name: str, path: Path, start: int, stop: int, generation: int | None) -> None:
        """Bytes ``start`` to ``stop`` of the object, at the same offsets of the file at ``path``, which is there already."""

    def delete(self, names: Iterable[str]) -> None:
        """Remove the objects one after another, in the order given: a record named first is gone before the files it lists."""


class GcsRemote:
    """A ``gs://bucket/prefix`` mirror, billed to GOOGLE_PROJECT when it is set (as in the workspace's jobs). Sent to a
    worker process, it is that process's own (``_process_remote``)."""

    def __init__(self, url: str) -> None:
        from google.cloud import storage

        if not url.startswith("gs://"):
            raise ValueError(f"the mirror is a gs:// URL, not {url!r}.")
        bucket, _, prefix = url.removeprefix("gs://").partition("/")
        project = os.environ.get("GOOGLE_PROJECT")
        self._client = storage.Client(project=project)
        self._bucket = self._client.bucket(bucket, user_project=project)
        self._root = prefix.strip("/") + "/" if prefix.strip("/") else ""
        self._url = url

    def __reduce__(self) -> tuple:
        return _process_remote, (self._url,)

    def within(self, prefix: str) -> GcsRemote:
        return _process_remote(f"{self._url.rstrip('/')}/{prefix}")

    def pool(self) -> Executor:
        # Processes, not threads: the client's per-chunk Python work shares one interpreter lock, and a thread per CPU
        # restored 547 GB at 140 MB/s. Spawned, not forked: a forked child would share this client's connections.
        return ProcessPoolExecutor(max_workers=_cpus(), mp_context=multiprocessing.get_context("spawn"))

    def sizes(self, prefix: str) -> dict[str, int]:
        return {
            blob.name.removeprefix(self._root): int(blob.size)
            for blob in self._client.list_blobs(self._bucket, prefix=self._root + prefix)
        }

    def read(self, name: str) -> bytes | None:
        from google.api_core.exceptions import NotFound

        try:
            return self._bucket.blob(self._root + name).download_as_bytes()
        except NotFound:
            return None

    def version(self, name: str) -> Version:
        blob = self._bucket.get_blob(self._root + name)
        if blob is None:
            raise FileNotFoundError(f"{self._url}/{name} left the mirror after it was listed; restore again.")
        return Version(int(blob.size), int(blob.generation), base64.b64decode(blob.crc32c))

    def write(self, name: str, content: bytes) -> None:
        self._bucket.blob(self._root + name).upload_from_string(content)

    def upload(self, path: Path, name: str) -> None:
        self._bucket.blob(self._root + name).upload_from_filename(str(path))

    def upload_parts(self, path: Path, name: str) -> None:
        """A parallel composite upload: up to COMPOSE_SOURCES ranges of at least the client library's chunk, each its own
        object under COMPOSING, which compose joins into one object and which are then deleted. It needs only the object
        permissions every other push uses; an XML multipart upload needs storage.multipartUploads.create, which the
        workspace's service account does not have. A composed object has a CRC32C and no MD5."""
        from google.cloud.storage import transfer_manager

        size = path.stat().st_size
        if size <= transfer_manager.TM_DEFAULT_CHUNK_SIZE:
            self.upload(path, name)
            return
        count = min(COMPOSE_SOURCES, -(-size // transfer_manager.TM_DEFAULT_CHUNK_SIZE))
        edges = [size * index // count for index in range(count + 1)]
        parts = [f"{COMPOSING}/{name}.part{index}" for index in range(count)]
        with self.pool() as pool:
            list(pool.map(self.upload_range, repeat(path), edges[:-1], edges[1:], parts))
        sources = [self._bucket.blob(self._root + part) for part in parts]
        self._bucket.blob(self._root + name).compose(sources)
        self._bucket.delete_blobs(sources)

    def upload_range(self, path: Path, start: int, stop: int, name: str) -> None:
        """Bytes ``start`` to ``stop`` of the file at ``path`` as the object ``name``."""
        from google.cloud.storage.retry import DEFAULT_RETRY

        with path.open("rb") as handle:
            self._bucket.blob(self._root + name).upload_from_file(_FileRange(handle, start, stop), size=stop - start, retry=DEFAULT_RETRY)

    def download(self, name: str, path: Path) -> str | None:
        from google.cloud.storage.retry import DEFAULT_RETRY

        # A broken read resumes from its last byte for as long as it keeps failing transiently: the client's default
        # deadline of 120 s would end a whole restore for one stalled stream.
        with open(path, "wb") as handle:
            written = _HashingFile(handle)
            self._bucket.blob(self._root + name).download_to_file(written, retry=DEFAULT_RETRY.with_timeout(None))
        return written.hexdigest()

    def download_range(self, name: str, path: Path, start: int, stop: int, generation: int | None) -> None:
        """A broken read resumes as ``download``'s does. No checksum covers a range, so the caller checks the whole
        file's (``_hash_pieces``)."""
        from google.cloud.storage.retry import DEFAULT_RETRY

        with open(path, "r+b") as handle:
            written = _RangeWriter(handle, start, stop)
            self._bucket.blob(self._root + name, generation=generation).download_to_file(
                written, start=start, end=stop - 1, checksum=None, retry=DEFAULT_RETRY.with_timeout(None),
            )
            written.close()

    def delete(self, names: Iterable[str]) -> None:
        blobs = [self._bucket.blob(self._root + name) for name in names]
        if blobs:
            self._bucket.delete_blobs(blobs)


@lru_cache(maxsize=None)
def _process_remote(url: str) -> GcsRemote:
    """This process's own mirror at ``url``, with its own client."""
    return GcsRemote(url)


def _cpus() -> int:
    return len(os.sched_getaffinity(0))


class _FileRange:
    """Bytes ``start`` to ``stop`` of an open file as a stream of their own, its positions from 0: a resumable upload
    starts only from a stream's beginning ("Stream must be at beginning.") and seeks back within it to send a chunk
    again."""

    def __init__(self, handle, start: int, stop: int) -> None:
        self._handle, self._start, self._stop = handle, start, stop
        handle.seek(start)

    def read(self, size: int | None = -1) -> bytes:
        left = self._stop - self._handle.tell()
        return self._handle.read(max(0, left if size is None or size < 0 else min(size, left)))

    def tell(self) -> int:
        return self._handle.tell() - self._start

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        base = {os.SEEK_SET: self._start, os.SEEK_CUR: self._handle.tell(), os.SEEK_END: self._stop}[whence]
        self._handle.seek(base + offset)
        return self.tell()


class _RangeWriter:
    """Bytes ``start`` to ``stop`` of an open file, written front to back by one ranged read (``download_range``). The
    client seeks only to start a transcoded object again from its first byte (``_HashingFile``), which is the range's
    here. ``close`` checks that the range was filled exactly."""

    def __init__(self, handle, start: int, stop: int) -> None:
        self._handle, self._start, self._stop = handle, start, stop
        handle.seek(start)

    def write(self, data) -> int:
        if self._handle.tell() + len(data) > self._stop:
            raise OSError(f"a ranged read returned bytes past {self._stop}; restore again.")
        return self._handle.write(data)

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if offset != 0 or whence != os.SEEK_SET:
            raise io.UnsupportedOperation("a ranged read starts again only from its first byte")
        self._handle.seek(self._start)
        return 0

    def tell(self) -> int:
        return self._handle.tell() - self._start

    def flush(self) -> None:
        self._handle.flush()

    def close(self) -> None:
        self._handle.flush()
        if self._handle.tell() != self._stop:
            raise OSError(f"a ranged read wrote {self._handle.tell() - self._start} of {self._stop - self._start} bytes; restore again.")


class _HashingFile:
    """A file a download writes front to back, hashed as it is written: the SHA-256 of the bytes on the disk, with no
    second read (``content_identity.RESTORED_DIGESTS``). The client seeks only to start a transcoded object again from
    its first byte, which starts the digest again; after any other seek the digest is unknown (None)."""

    def __init__(self, handle) -> None:
        self._handle = handle
        self._digest = hashlib.sha256()

    def write(self, data) -> int:
        written = self._handle.write(data)
        if self._digest is not None:
            self._digest.update(data)
        return written

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        position = self._handle.seek(offset, whence)
        if position == 0:
            self._handle.truncate()
            self._digest = hashlib.sha256()
        else:
            self._digest = None
        return position

    def tell(self) -> int:
        return self._handle.tell()

    def flush(self) -> None:
        self._handle.flush()

    def hexdigest(self) -> str | None:
        return None if self._digest is None else self._digest.hexdigest()


# ---------------------------------------------------------------------------
# Many files at once
# ---------------------------------------------------------------------------


def _piece_bytes(total: int, workers: int) -> int:
    """The range a restore's large files are read in: its ``total`` bytes over ``workers`` squared, so each worker reads
    about ``workers`` pieces and the last ones end within 1/``workers`` of the restore's time after its last byte could;
    at least the client library's chunk for ranged reads at once (``transfer_manager.TM_DEFAULT_CHUNK_SIZE``)."""
    from google.cloud.storage import transfer_manager

    return max(transfer_manager.TM_DEFAULT_CHUNK_SIZE, total // max(workers, 1) ** 2)


def _hash_pieces(path: Path, version: Version, pieces: Sequence[tuple[int, int, Future]]) -> str:
    """The SHA-256 of the file at ``path``, read back a piece at a time as each piece's download ends, in file order, and
    its CRC32C checked against ``version``'s."""
    digest, checksum = hashlib.sha256(), google_crc32c.Checksum()
    with open(path, "rb", buffering=0) as handle:
        for start, stop, written in pieces:
            written.result()
            handle.seek(start)
            while start < stop:
                chunk = handle.read(min(stop - start, shutil.COPY_BUFSIZE))
                if not chunk:
                    raise OSError(f"{path} ended at {start} of its {version.size} bytes; restore again.")
                digest.update(chunk)
                checksum.update(chunk)
                start += len(chunk)
    if checksum.digest() != version.crc32c:
        raise OSError(f"{path}'s restored bytes do not match its object's CRC32C; restore again.")
    return digest.hexdigest()


def _download(objects: Sequence[tuple[Remote, str, Path, int]]) -> list[str | None]:
    """Write each (mirror, object name, local path, listed size) object, all in one pool, and return each file's SHA-256 in the
    same order. A file over one piece (``_piece_bytes``) is read in ranges of one generation, largest file first. The first
    failure ends the rest."""
    if not objects:
        return []
    piece = _piece_bytes(sum(size for *_object, size in objects), _cpus())
    queue: list[tuple[float, int, int, int]] = []
    versions: dict[int, Version] = {}
    for index, (remote, name, path, size) in enumerate(objects):
        path.parent.mkdir(parents=True, exist_ok=True)
        if size <= piece:
            queue.append((0.0, -size, index, 0))
            continue
        versions[index] = remote.version(name)
        size = versions[index].size
        with open(path, "wb") as handle:
            handle.truncate(size)
        queue.extend((start / size, -size, index, start) for start in range(0, size, piece))
    pieces: dict[int, list[tuple[int, int, Future]]] = {index: [] for index in versions}
    digests: dict[int, Future] = {}
    with objects[0][0].pool() as pool, ThreadPoolExecutor(max_workers=max(1, len(versions))) as hashers:
        try:
            for _place, _size, index, start in sorted(queue):
                remote, name, path, _listed = objects[index]
                if index not in versions:
                    digests[index] = pool.submit(remote.download, name, path)
                    continue
                stop = min(start + piece, versions[index].size)
                pieces[index].append((start, stop, pool.submit(remote.download_range, name, path, start, stop, versions[index].generation)))
            for index, version in versions.items():
                digests[index] = hashers.submit(_hash_pieces, objects[index][2], version, pieces[index])
            for ended in wait(digests.values(), return_when=FIRST_EXCEPTION).done:
                ended.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return [digests[index].result() for index in range(len(objects))]


def _crc32c(path: Path) -> bytes:
    checksum = google_crc32c.Checksum()
    with path.open("rb", buffering=0) as handle:
        while chunk := handle.read(shutil.COPY_BUFSIZE):
            checksum.update(chunk)
    return checksum.digest()


def _send(
    remote: Remote, held: Mapping[str, int], name: str, directory: Path, files: Collection[str], record: str,
    seal: Callable[[bytes], bytes] = bytes, parts: bool = False,
) -> int:
    """Send the unit of ``files`` under ``directory`` to ``name``/ on the mirror, which lists ``held``, unless it is whole there;
    the number of files sent. A file there with this one's size and CRC32C stays, so a push that was cut off goes on where it
    stopped. The ``record`` there is removed first and written last, as ``seal`` of the one here, unless another took its
    place here meanwhile. With ``parts``, files go one after another, each in parts."""
    raw = (directory / record).read_bytes()
    content = seal(raw)
    alike = {file for file in files if held.get(f"{name}/{file}") == (directory / file).stat().st_size}
    if f"{name}/{record}" in held:
        if len(alike) == len(files) and remote.read(f"{name}/{record}") == content:
            return 0
        remote.delete([f"{name}/{record}"])

    def there(file: str) -> bool:
        return file in alike and remote.version(f"{name}/{file}").crc32c == _crc32c(directory / file)

    with ThreadPoolExecutor(max_workers=_cpus()) as pool:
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
        return f"{BASES}/{self.url.split('://', 1)[-1].strip('/')}"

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


def mounted(url: str) -> Path | None:
    """Where the mirror ``url`` (gs://bucket/prefix) shows on this machine's bucket mounts (GCS_MOUNTS), or None."""
    bucket, _, prefix = url.removeprefix("gs://").partition("/")
    for mount, shown in json.loads(os.environ.get(GCS_MOUNTS) or "{}").items():
        shown_bucket, _, shown_prefix = shown.removeprefix("gs://").partition("/")
        inside = Path(prefix.strip("/"))
        if shown_bucket == bucket and inside.is_relative_to(shown_prefix.strip("/")):
            return Path(mount) / inside.relative_to(shown_prefix.strip("/"))
    return None


def _of_chromosome(name: str, chromosome: str) -> bool:
    """Whether the partial store or direct_sv step's file ``name`` is one of ``chromosome``'s."""
    parts = name.split("/")
    if parts[0] == STORE:
        return chromosome in parts[1:-1]
    return len(parts) == 2 and parts[0] in STORE_CHROMOSOME_FILES and parts[1].split(".", 1)[0] == chromosome


def _units(step: str, names: Iterable[str]) -> dict[str, list[str]]:
    """The units a partial ``step`` has finished among its files ``names``, as each one's files by its record: a model's by
    models/<arm>/<trait>.json, a chromosome's by chromosomes/<chromosome>.json, and a batch's by batches/<batch>/complete.json,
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


def _push_step(remote: Remote, final: Path, name: str, bases: Sequence[Base]) -> Base | None:
    """Send a completed step; or, where a base holds it whole under the same COMPLETE_FILE, remove this mirror's own copy
    and return that base. A whole mirrored copy under the same key is the same step, made again from the same inputs: it
    is kept, never removed to be sent again, so the mirror always holds one."""
    entries = [path for path in sorted(final.rglob("*")) if name not in ARM_PARTS or path.relative_to(final).parts[0] != BATCHES]
    sizes = {path.relative_to(final).as_posix(): path.stat().st_size for path in entries if path.is_file() and path != final / COMPLETE_FILE}
    content = (final / COMPLETE_FILE).read_bytes()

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
    if mirrored != content:
        if mirrored is not None and _key_of(mirrored) == _key_of(content) and all(f"{name}/{file}" in held for file in sizes):
            return None
        record = f"{name}/{COMPLETE_FILE}"
        stale = held.keys() - {f"{name}/{file}" for file in sizes}
        remote.delete(sorted(stale, key=lambda other: other != record))
        held = {other: size for other, size in held.items() if other not in stale}
    remote.write(f"{name}{DIRECTORIES}", json.dumps(_relative((path for path in entries if path.is_dir()), final)).encode())
    sent = _send(remote, held, name, final, sizes, COMPLETE_FILE)
    remote.delete(remote.sizes(f"{name}{PARTIAL}/"))
    LOGGER.info("run mirror: pushed %s, %d files of %s", name, sent, _gigabytes(sizes.values()))
    return None


def _push_partial(remote: Remote, partial: Path, step: str) -> None:
    """Send what a partial step has finished. A mirrored partial under another key goes, and so does a mirrored
    completed step: the driver set it aside to make it again, and restored it would take the partial's place."""
    key = (partial / KEY_FILE).read_bytes()
    if _key_of(remote.read(f"{step}/{COMPLETE_FILE}")) != key.decode():
        remote.delete(remote.sizes(f"{step}/"))
    if remote.read(f"{partial.name}/{KEY_FILE}") != key:
        remote.delete(remote.sizes(f"{partial.name}/"))
        remote.write(f"{partial.name}/{KEY_FILE}", key)
    held = remote.sizes(f"{partial.name}/")
    pushed = 0
    for record, files in _units(step, _relative((path for path in partial.rglob("*") if path.is_file()), partial)).items():

        def with_origin(raw: bytes) -> bytes:
            # A model may be adopted by another run, so its record carries the key of its fit and its files' sizes.
            model = json.loads(raw)
            if model.get("fit_key", key.decode()) != key.decode():
                raise ValueError(f"{partial / record} belongs to a different fit key; it cannot be merged into {partial.name}.")
            root = record.removesuffix(".json")
            model.update(fit_key=key.decode(), model_files={file.removeprefix(f"{root}/"): (partial / file).stat().st_size for file in files})
            return (json.dumps(model, indent=2, sort_keys=True) + "\n").encode()

        pushed += _send(remote, held, partial.name, partial, files, record, seal=with_origin if step == "fit" else bytes) > 0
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
    """Send the run's durable state that the mirror lacks: the restart units first (a completed model is the newest
    progress), of ``arms`` only where given (a job that fits those arms), then the steps, but those a base carries. A
    file the driver moves away during the push (a partial renamed to its step, a step set aside, a released unit) ends
    that directory's push for this time. A unit or step whose push fails does not stop the others': the push sends the
    rest and then raises ``PushIncomplete``."""
    failed: list[tuple[str, BaseException]] = []

    def failing(name: str, error: Exception) -> None:
        LOGGER.warning("run mirror: %s was not pushed (%s: %s); the push goes on", name, type(error).__name__, error)
        failed.append((name, error))

    try:
        failed.extend(_push_restart(run_directory, remote, arms))
    except Exception as error:  # noqa: BLE001 - the restart units unlisted or their receipt unwritten: the steps go on
        failing(RESTART_DIRECTORY, error)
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
        except FileNotFoundError as moved:
            LOGGER.info("run mirror: %s moved during the push (%s); it is pushed next time", step, moved)
        except Exception as error:  # noqa: BLE001 - one step's failed upload must not stop the others'
            failing(step, error)
    try:
        for reference in sorted(references - remote.sizes(f"{BASES}/").keys()) if references else ():
            remote.write(reference, b"")
    except Exception as error:  # noqa: BLE001 - the regions' pushes go on
        failing(BASES, error)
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
    digests = dict(zip((path for _remote, _name, path, _size in objects), _download(objects)))
    for name, aside, source, marker, held in planned:
        if marker is not None and source.remote.read(f"{name}/{COMPLETE_FILE}") != marker:
            raise RuntimeError(f"{name} changed on {source.place} while it was restored; restore again.")
        # Each file's digest as its bytes were written, so a digest of this step's store reads none of them again.
        record_restored((path, digest) for path, digest in digests.items() if digest is not None and path.is_relative_to(aside))
        os.rename(aside, run_directory / name)
        LOGGER.info("run mirror: restored %s from %s, %d files of %s", name, source.place, len(held), _gigabytes(held.values()))
    if not finishing:
        _restore_restart(run_directory, remote, names, arms)
    # Each region's own steps; the driver links the run's steps before the fit into its directory again.
    for region in sorted({entry.split("/")[1] for entry in names if entry.startswith(f"{REGIONS_DIRECTORY}/")}):
        restore(run_directory / REGIONS_DIRECTORY / region, remote.within(f"{REGIONS_DIRECTORY}/{region}/"), arms=arms, finishing=finishing)


# ---------------------------------------------------------------------------
# The restart store
# ---------------------------------------------------------------------------


def _remote_units(names: Mapping[str, int]) -> dict[str, dict[str, int]]:
    """The mirror's restart objects by unit, restart/<arm>/<kind>/<key>/: each unit's object names (relative to it)
    and sizes, interrupted uploads included."""
    units: dict[str, dict[str, int]] = {}
    for name, size in names.items():
        match name.split("/"):
            case [root, arm, kind, key, *inner] if root == RESTART_DIRECTORY and kind in KINDS and key and inner:
                units.setdefault(f"{root}/{arm}/{kind}/{key}/", {})["/".join(inner)] = size
    return units


def _remote_record(remote: Remote, prefix: str, held: Mapping[str, int]) -> tuple[dict, bytes] | None:
    """The mirrored unit at ``prefix``'s manifest, parsed and as read, where the unit is whole (a sealed unit's every
    file at its recorded size; a mutable unit's files check themselves), else None."""
    if MANIFEST not in held:
        return None
    try:
        content = remote.read(prefix + MANIFEST) or b""
        record = json.loads(content)
        _, _arm, kind, key = prefix.rstrip("/").split("/")
        if record["format"] != FORMAT or record["kind"] != kind or record["key"] != key:
            return None
        if record["files"] is not None and any(
            held.get(name) != size or Path(name).is_absolute() or ".." in Path(name).parts for name, size in record["files"].items()
        ):
            return None
        return record, content
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def _read_receipt(root: Path) -> dict:
    try:
        return json.loads((root / RECEIPT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_receipt(root: Path, receipt: dict) -> None:
    temporary = root / f"{RECEIPT}.tmp"
    temporary.write_text(json.dumps(receipt), encoding="utf-8")
    os.replace(temporary, root / RECEIPT)


def _stamp(file: Path) -> list[int]:
    return [file.stat().st_size, file.stat().st_mtime_ns]


def _push_restart(run_directory: Path, remote: Remote, arms: Sequence[str] | None) -> list[tuple[str, BaseException]]:
    """Send the restart units of ``arms`` (every arm's where None) that the mirror lacks, a sealed one whole and a
    mutable one's changed files, its manifest last; then remove each mirrored unit this disk restored or saw whole there
    but no longer holds, where the mirror's copy is still that build (RECEIPT). Return the units whose push failed, each
    with its error."""
    root = run_directory / RESTART_DIRECTORY
    if not root.is_dir():
        return []
    names = remote.sizes(f"{RESTART_DIRECTORY}/")
    held, receipt = _remote_units(names), _read_receipt(root)
    pushed = 0
    failed: list[tuple[str, BaseException]] = []
    units = [
        (f"{RESTART_DIRECTORY}/{directory.name}/{kind}/{path.name}/", path, record)
        for directory in sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))
        if arms is None or directory.name in arms
        for kind in KINDS for path, record in RestartStore(directory).units(kind)
    ]
    local = {prefix for prefix, _path, _record in units}
    # The mutable units first: a completed model's checkpoint is the fit's newest state, and a sealed unit's push (Stage
    # 0's LD store, minutes) must not hold it back.
    for prefix, path, record in sorted(units, key=lambda unit: unit[2]["files"] is not None):
        try:
            if record["files"] is not None:
                found = _remote_record(remote, prefix, held.get(prefix, {}))
                if found is None:
                    pushed += _send(remote, names, prefix.rstrip("/"), path, record["files"], MANIFEST, parts=True)
                receipt[prefix] = record["id"] if found is None else found[0]["id"]
                continue
            files = [file for file in path.iterdir() if file.is_file() and not file.name.startswith(".")]
            for file in sorted(files, key=lambda file: file.name == MANIFEST):
                stamp = _stamp(file)
                if names.get(prefix + file.name) != stamp[0] or receipt.get(prefix + file.name) != stamp:
                    remote.upload(file, prefix + file.name)
                    receipt[prefix + file.name] = stamp
                    pushed += 1
            receipt[prefix] = record["id"]
        except FileNotFoundError:
            # Released while it was sent: its removal follows below or at the next push.
            local.discard(prefix)
        except Exception as error:  # noqa: BLE001 - one unit's refused or broken upload must not stop the others'
            # The unit stays this disk's (in ``local``), so nothing of it is removed, and the next push sends it again.
            LOGGER.warning("run mirror: restart unit %s was not pushed (%s: %s); the push goes on", prefix, type(error).__name__, error)
            failed.append((prefix, error))
    for prefix, objects in held.items():
        if prefix in local or prefix not in receipt or (arms is not None and prefix.split("/")[1] not in arms):
            continue
        # A unit is released once what replaces it is saved (a completed model's checkpoint for its group's Stage 0), so
        # while a unit of this push was not sent, the released ones stay on the mirror. And one that is on this disk but
        # not whole there (``RestartStore.units`` lists whole units only) is not released.
        if failed or (run_directory / prefix).exists():
            local.add(prefix)
            continue
        try:
            build = json.loads(remote.read(prefix + MANIFEST) or b"{}").get("id") if MANIFEST in objects else None
            if build != receipt[prefix]:
                LOGGER.info("run mirror: restart unit %s on the mirror is not the build this disk held; it is kept", prefix)
                continue
            remote.delete([prefix + MANIFEST, *(prefix + name for name in objects if name != MANIFEST)])
            LOGGER.info("run mirror: removed restart unit %s, which the fit released", prefix)
        except Exception as error:  # noqa: BLE001 - tried again at the next push; the rest go on
            LOGGER.warning("run mirror: released restart unit %s was not removed (%s: %s)", prefix, type(error).__name__, error)
            local.add(prefix)
    # A unit the disk no longer holds is done with here, its mirrored copy removed above or not this disk's to remove.
    for name in list(receipt):
        unit = "/".join(name.split("/")[:4]) + "/"
        if unit not in local and (arms is None or unit.split("/")[1] in arms):
            del receipt[name]
    _write_receipt(root, receipt)
    if pushed:
        LOGGER.info("run mirror: pushed %d restart files", pushed)
    return failed


def _restore_restart(run_directory: Path, remote: Remote, names: Mapping[str, int], arms: Sequence[str] | None) -> None:
    """Every whole mirrored restart unit of ``arms`` (every arm's where None) the disk does not hold, downloaded aside, renamed
    into place and entered in RECEIPT. One that is not whole, or changed while it was downloaded, is left behind and made again."""
    root = run_directory / RESTART_DIRECTORY
    receipt = _read_receipt(root)
    pending: list[tuple[Path, Path, dict, bytes, str]] = []
    objects: list[tuple[Remote, str, Path, int]] = []
    for prefix, held in sorted(_remote_units(names).items()):
        _, arm, kind, key = prefix.rstrip("/").split("/")
        if arms is not None and arm not in arms or RestartStore(root / arm).unit(kind, key) is not None:
            continue
        found = _remote_record(remote, prefix, held)
        if found is None:
            LOGGER.info("run mirror: restart unit %s is not whole on the mirror; it is made again", prefix)
            continue
        record, content = found
        files = record["files"] if record["files"] is not None else [
            name for name in held if name != MANIFEST and "/" not in name and not name.startswith(".")
        ]
        aside = root / arm / kind / f".restoring.{key}"
        if aside.exists():
            shutil.rmtree(aside)
        aside.mkdir(parents=True)
        pending.append((aside, root / arm / kind / key, record, content, prefix))
        objects.extend((remote, prefix + name, aside / name, held[name]) for name in files)
    if not pending:
        return
    _download(objects)
    for aside, target, record, content, prefix in pending:
        if record["files"] is not None and any((aside / name).stat().st_size != size for name, size in record["files"].items()):
            LOGGER.info("run mirror: restart unit %s changed on the mirror while it was restored; it is made again", prefix)
            shutil.rmtree(aside)
            continue
        (aside / MANIFEST).write_bytes(content)
        if target.exists():
            # A unit the disk holds but not whole (``RestartStore.unit``): the mirror's whole one takes its place.
            shutil.rmtree(target)
        os.rename(aside, target)
        receipt.update({prefix + file.name: _stamp(file) for file in target.iterdir()} if record["files"] is None else {})
        receipt[prefix] = record["id"]
    _write_receipt(root, receipt)
    LOGGER.info("run mirror: restored %d restart units of %s", len(pending), _gigabytes(size for *_object, size in objects))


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


def _whole_batch(directory: Path) -> bool:
    """Whether a batch directory (``postfit_checkpoint``) holds every file its record lists, at its size and digest."""
    try:
        return intact(directory, json.loads((directory / RECORD).read_text(encoding="utf-8"))["files"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _adopt_unit(partner: Remote, held: Mapping[str, int], prefix: str, target: Path) -> bool:
    """Download the partner's objects under ``prefix`` (a directory, '/'-ended) aside, then rename them into ``target``;
    False where the partner lists none. A ``target`` here already is left as it is, unless it is a batch its record does
    not certify (``_whole_batch``), which is replaced."""
    if target.exists() and not ((target / RECORD).exists() and not _whole_batch(target)):
        return True
    entries = sorted(name for name in held if name.startswith(prefix))
    if not entries:
        return False
    aside = target.with_name(f".{target.name}.adopting")
    if aside.exists():
        shutil.rmtree(aside)
    _download([(partner, entry, aside / entry.removeprefix(prefix), held[entry]) for entry in entries])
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
    (``workspace_pipeline.arm_handoff``) names them, and each is renamed into place, the handoff last. False where the partner has
    no handoff: its job is not done, or has finished the run itself. Partials made under other step keys than this run's are an
    error."""
    regions = run_directory / REGIONS_DIRECTORY
    if regions.is_dir():
        return all([adopt(region, partner.within(f"{REGIONS_DIRECTORY}/{region.name}/")) for region in sorted(regions.iterdir()) if region.is_dir()])
    if (run_directory / "effects" / COMPLETE_FILE).is_file():
        return True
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
        if handoff.read() is not None:
            continue
        unit = handoff.path.relative_to(run_directory).as_posix()
        record, content = partner.read(f"{unit}/{RECORD}"), partner.read(f"{unit}/{HANDOFF}")
        if record is None or content is None:
            LOGGER.info("run mirror: the partner's mirror holds no %s handoff yet", arm)
            return False
        written = json.loads(record)
        if written.get("identity") != handoff.identity or written.get("files", {}).get(HANDOFF) != {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}:
            raise ValueError(f"the partner's {arm} handoff does not match its record or this run's effects key.")
        listed = json.loads(content)
        if listed.get("arm") != arm:
            raise ValueError(f"the partner's {arm} handoff names the arm {listed.get('arm')!r}.")
        try:
            whole = _adopt_arm(run_directory, partner, arm, listed, unit, handoff.path)
        except Exception:
            # Objects that vanish with the handoff were the partner's parts of a run it has since finished.
            if partner.read(f"{unit}/{RECORD}") is not None:
                raise
            whole = False
        if not whole or handoff.read() is None:
            LOGGER.info("run mirror: the partner's %s parts are not all mirrored; nothing is finished from them yet", arm)
            return False
        LOGGER.info("run mirror: adopted the %s parts: %d models, %d score and %d effects batches", arm, len(listed["models"]), len(listed["score"]), len(listed["effects"]))
    return True
