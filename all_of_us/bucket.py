"""A run's files in a Cloud Storage bucket: read, written and copied, many at once and large ones in parts."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import multiprocessing
import os
import shutil
from collections.abc import Iterable, Sequence
from concurrent.futures import FIRST_EXCEPTION, Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import lru_cache
from itertools import repeat
from pathlib import Path
from typing import Protocol

import google_crc32c

DOWNLOAD_SECONDS = 3600.0
"""How long a broken read is resumed from its last byte. The client's own 120 s would end a whole step's download for one stalled
stream, and without an end a machine would be paid for that waits."""
COMPOSE_SOURCES = 32
"""Cloud Storage's compose: at most 32 source objects into one (cloud.google.com/storage/docs/composite-objects)."""
COMPOSING = ".composing"
"""Where a parallel composite upload's parts wait for their compose, outside every step's and restart
folder's names, so a part that a killed push leaves behind is never read as a file of either."""


@dataclass(frozen=True)
class Version:
    """An object as a ranged read takes it: its size, the generation every range is read from (None where the mirror
    keeps none) and its CRC32C, big-endian."""

    size: int
    generation: int | None
    crc32c: bytes


class Remote(Protocol):
    """A mirror: objects named by their path relative to the run directory, '/'-separated, each whole or absent."""

    @property
    def url(self) -> str:
        """Where it is, for messages and for the runs that are based on it."""

    def within(self, prefix: str) -> Remote:
        """The mirror of the objects under ``prefix`` ('/'-ended), named relative to it."""

    def pool(self) -> Executor:
        """Workers, one per CPU this process may use, that call this mirror's methods at once."""

    def sizes(self, prefix: str) -> dict[str, int]: ...

    def generations(self, prefix: str) -> dict[str, int]:
        """The objects under ``prefix``, each with the generation it is at: another once it is written again."""

    def read(self, name: str) -> bytes | None: ...

    def version(self, name: str) -> Version: ...

    def write(self, name: str, content: bytes) -> None: ...

    def claim(self, name: str, content: bytes) -> bytes:
        """Write the object unless there is one, and return what it then holds: of several callers at once, the first's content."""

    def upload(self, path: Path, name: str) -> None: ...

    def upload_parts(self, path: Path, name: str) -> None:
        """``upload`` of one large file in parts sent at once."""

    def download(self, name: str, path: Path) -> str | None:
        """The object in one stream; the SHA-256 of the bytes written, or None where it cannot say."""

    def download_range(self, name: str, path: Path, start: int, stop: int, generation: int | None) -> None:
        """Bytes ``start`` to ``stop`` of the object, at the same offsets of the file at ``path``, which is there already."""

    def copy(self, name: str, generation: int, to: str) -> None:
        """Copy the object inside the mirror, if it is still at ``generation``."""

    def remove(self, name: str, generation: int) -> None:
        """Remove the object, if it is still at ``generation``."""

    def delete(self, names: Iterable[str]) -> None:
        """Remove the objects one after another, in the order given: a record named first is gone before the files it lists. One that
        is gone already is no error."""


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

    @property
    def url(self) -> str:
        return self._url

    def __reduce__(self) -> tuple:
        return _process_remote, (self._url,)

    def within(self, prefix: str) -> GcsRemote:
        return _process_remote(f"{self._url.rstrip('/')}/{prefix}")

    def pool(self) -> Executor:
        # Processes, not threads: the client's Python work on each chunk would share one interpreter lock. Spawned, not forked:
        # a forked child would share this client's connections.
        return ProcessPoolExecutor(max_workers=cpus(), mp_context=multiprocessing.get_context("spawn"))

    def sizes(self, prefix: str) -> dict[str, int]:
        return {
            blob.name.removeprefix(self._root): int(blob.size)
            for blob in self._client.list_blobs(self._bucket, prefix=self._root + prefix)
        }

    def generations(self, prefix: str) -> dict[str, int]:
        return {
            blob.name.removeprefix(self._root): int(blob.generation)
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
            raise FileNotFoundError(f"{self._url}/{name} left the mirror after it was listed; start the run again.")
        return Version(int(blob.size), int(blob.generation), base64.b64decode(blob.crc32c))

    def write(self, name: str, content: bytes) -> None:
        self._bucket.blob(self._root + name).upload_from_string(content)

    def claim(self, name: str, content: bytes) -> bytes:
        from google.api_core.exceptions import PreconditionFailed

        blob = self._bucket.blob(self._root + name)
        # Generation 0 is no live object (docs.cloud.google.com/storage/docs/request-preconditions). A refusal may also be the
        # client's own second try after a lost answer, so only the content says whose it is.
        with contextlib.suppress(PreconditionFailed):
            blob.upload_from_string(content, if_generation_match=0)
        return blob.download_as_bytes()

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

        with open(path, "wb") as handle:
            written = _HashingFile(handle)
            self._bucket.blob(self._root + name).download_to_file(written, retry=DEFAULT_RETRY.with_timeout(DOWNLOAD_SECONDS))
        return written.hexdigest()

    def download_range(self, name: str, path: Path, start: int, stop: int, generation: int | None) -> None:
        """A broken read resumes as ``download``'s does. No checksum covers a range, so the caller checks the whole
        file's (``_check_pieces``)."""
        from google.cloud.storage.retry import DEFAULT_RETRY

        with open(path, "r+b") as handle:
            written = _RangeWriter(handle, start, stop)
            self._bucket.blob(self._root + name, generation=generation).download_to_file(
                written, start=start, end=stop - 1, checksum=None, retry=DEFAULT_RETRY.with_timeout(DOWNLOAD_SECONDS),
            )
            written.close()

    def copy(self, name: str, generation: int, to: str) -> None:
        from google.api_core.exceptions import NotFound
        from google.cloud.storage.retry import DEFAULT_RETRY

        with contextlib.suppress(NotFound):
            self._bucket.copy_blob(self._bucket.blob(self._root + name), self._bucket, self._root + to, source_generation=generation, retry=DEFAULT_RETRY)

    def remove(self, name: str, generation: int) -> None:
        from google.api_core.exceptions import NotFound, PreconditionFailed

        with contextlib.suppress(NotFound, PreconditionFailed):
            self._bucket.delete_blob(self._root + name, if_generation_match=generation)

    def delete(self, names: Iterable[str]) -> None:
        blobs = [self._bucket.blob(self._root + name) for name in names]
        if blobs:
            self._bucket.delete_blobs(blobs, on_error=lambda gone: None)


@lru_cache(maxsize=None)
def _process_remote(url: str) -> GcsRemote:
    """This process's own mirror at ``url``, with its own client."""
    return GcsRemote(url)


def cpus() -> int:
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
            raise OSError(f"a ranged read returned bytes past {self._stop}; start the run again.")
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
            raise OSError(f"a ranged read wrote {self._handle.tell() - self._start} of {self._stop - self._start} bytes; start the run again.")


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


def _piece_bytes(total: int, workers: int) -> int:
    """The range that large files are read in: its ``total`` bytes over ``workers`` squared, so each worker reads
    about ``workers`` pieces and the last ones end within 1/``workers`` of the download's time after its last byte could;
    at least the client library's chunk for ranged reads at once (``transfer_manager.TM_DEFAULT_CHUNK_SIZE``)."""
    from google.cloud.storage import transfer_manager

    return max(transfer_manager.TM_DEFAULT_CHUNK_SIZE, total // max(workers, 1) ** 2)


def _check_pieces(path: Path, version: Version, pieces: Sequence[tuple[int, int, Future]], hashed: bool) -> str | None:
    """The file at ``path`` read back a piece at a time as each piece's download ends, in file order, and its CRC32C checked
    against ``version``'s; its SHA-256 where ``hashed``."""
    digest, checksum = hashlib.sha256() if hashed else None, google_crc32c.Checksum()
    with open(path, "rb", buffering=0) as handle:
        for start, stop, written in pieces:
            written.result()
            handle.seek(start)
            while start < stop:
                chunk = handle.read(min(stop - start, shutil.COPY_BUFSIZE))
                if not chunk:
                    raise OSError(f"{path} ended at {start} of its {version.size} bytes; start the run again.")
                checksum.update(chunk)
                if digest is not None:
                    digest.update(chunk)
                start += len(chunk)
    if checksum.digest() != version.crc32c:
        raise OSError(f"{path}'s bytes do not match its object's CRC32C; start the run again.")
    return None if digest is None else digest.hexdigest()


class DownloadFailed(RuntimeError):
    """An object of a mirror could not be brought here whole. A step that ends with it can be started again as it is: the marker
    that names it (``run.write_marker``) tells it from an error of the code."""


def download(objects: Sequence[tuple[Remote, str, Path, int]], hashed: bool) -> list[str | None]:
    """Write each (mirror, object name, local path, listed size) object, all in one pool, and return each file's SHA-256 in the
    same order, None for a file read in ranges where not ``hashed``. A file over one piece (``_piece_bytes``) is read in
    ranges of one generation, largest file first. The first failure ends the rest."""
    if not objects:
        return []
    piece = _piece_bytes(sum(size for *_object, size in objects), cpus())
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
                digests[index] = hashers.submit(_check_pieces, objects[index][2], version, pieces[index], hashed)
            for ended in wait(digests.values(), return_when=FIRST_EXCEPTION).done:
                ended.result()
        except BaseException as error:
            pool.shutdown(wait=False, cancel_futures=True)
            if isinstance(error, Exception):
                raise DownloadFailed(f"{type(error).__name__}: {error}") from error
            raise
    return [digests[index].result() for index in range(len(objects))]


def crc32c(path: Path) -> bytes:
    checksum = google_crc32c.Checksum()
    with path.open("rb", buffering=0) as handle:
        while chunk := handle.read(shutil.COPY_BUFSIZE):
            checksum.update(chunk)
    return checksum.digest()
