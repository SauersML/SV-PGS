"""A run mirror in a local directory for the tests, in place of GCS (``all_of_us.bucket.GcsRemote``)."""
from __future__ import annotations

import contextlib
import copy
import os
import shutil
import uuid
from collections.abc import Iterable
from concurrent.futures import Executor, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import google_crc32c

from all_of_us.bucket import Remote, Version, _HashingFile, _RangeWriter
from all_of_us.config import ARMS, REGIONS_DIRECTORY
from all_of_us.mirror import fetch_restart, fetch_units
from all_of_us.run import COMPLETE_FILE, KEY_FILE, Run, STEP_NAMES


class DirectoryRemote:
    """A mirror in a local directory, with GCS's whole-or-absent objects (each file written aside, then renamed)."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    @property
    def url(self) -> str:
        return str(self._root)

    def within(self, prefix: str) -> DirectoryRemote:
        inside = copy.copy(self)
        inside._root = self._root / prefix
        return inside

    def pool(self) -> Executor:
        return ThreadPoolExecutor(max_workers=len(os.sched_getaffinity(0)))

    def sizes(self, prefix: str) -> dict[str, int]:
        if not self._root.is_dir():
            return {}
        found = {path.relative_to(self._root).as_posix(): path.stat().st_size for path in self._root.rglob("*") if path.is_file()}
        return {name: size for name, size in found.items() if name.startswith(prefix)}

    def generations(self, prefix: str) -> dict[str, int]:
        return {name: self._generation(name) for name in self.sizes(prefix)}

    def _generation(self, name: str) -> int:
        """Every write is a new file: another inode, or the same one at another time."""
        shown = (self._root / name).stat()
        return (shown.st_ino << 64) + shown.st_mtime_ns

    def read(self, name: str) -> bytes | None:
        path = self._root / name
        return path.read_bytes() if path.is_file() else None

    def upload(self, path: Path, name: str) -> None:
        target = self._root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        aside = target.with_name(f".{target.name}.{uuid.uuid4().hex}")
        shutil.copyfile(path, aside)
        os.replace(aside, target)

    def upload_parts(self, path: Path, name: str) -> None:
        self.upload(path, name)

    def write(self, name: str, content: bytes) -> None:
        target = self._root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        aside = target.with_name(f".{target.name}.{uuid.uuid4().hex}")
        aside.write_bytes(content)
        os.replace(aside, target)

    def claim(self, name: str, content: bytes) -> bytes:
        target = self._root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        aside = target.with_name(f".{target.name}.{uuid.uuid4().hex}")
        aside.write_bytes(content)
        with contextlib.suppress(FileExistsError):
            os.link(aside, target)
        aside.unlink()
        return target.read_bytes()

    def download(self, name: str, path: Path) -> str | None:
        with open(self._root / name, "rb") as source, open(path, "wb") as handle:
            written = _HashingFile(handle)
            shutil.copyfileobj(source, written)
        return written.hexdigest()

    def version(self, name: str) -> Version:
        checksum = google_crc32c.Checksum()
        with open(self._root / name, "rb") as source:
            for chunk in iter(lambda: source.read(shutil.COPY_BUFSIZE), b""):
                checksum.update(chunk)
        return Version((self._root / name).stat().st_size, None, checksum.digest())

    def download_range(self, name: str, path: Path, start: int, stop: int, generation: int | None) -> None:
        with open(self._root / name, "rb") as source, open(path, "r+b") as handle:
            source.seek(start)
            written = _RangeWriter(handle, start, stop)
            written.write(source.read(stop - start))
            written.close()

    def _is_at(self, name: str, generation: int) -> bool:
        return (self._root / name).is_file() and self._generation(name) == generation

    def copy(self, name: str, generation: int, to: str) -> None:
        if self._is_at(name, generation):
            self.upload(self._root / name, to)

    def remove(self, name: str, generation: int) -> None:
        if self._is_at(name, generation):
            self.delete([name])

    def delete(self, names: Iterable[str]) -> None:
        for name in names:
            path = self._root / name
            path.unlink(missing_ok=True)
            # A GCS prefix with no object left is gone; so is a directory here.
            while path.parent != self._root and not any(path.parent.iterdir()):
                path = path.parent
                path.rmdir()


def bring(run_directory: Path, remote: Remote, bases: Iterable[Remote] = (), arms: Iterable[str] = ARMS) -> None:
    """All that a driver of ``arms`` can read of the run that ``remote`` mirrors, brought to its disk: each finished step, what the begun
    ones have finished, and what a stopped fit goes on from; and the same of each region."""
    run_directory.mkdir(parents=True, exist_ok=True)
    run = Run(SimpleNamespace(run_directory=run_directory), None, None, {}, mirror=remote, bases=tuple(bases))
    for step in STEP_NAMES:
        place, begun = run.output(step), remote.read(f"{step}/{KEY_FILE}")
        if begun is not None and not (place / COMPLETE_FILE).exists():
            place.mkdir(exist_ok=True)
            (place / KEY_FILE).write_bytes(begun)
            fetch_units(remote, place, begun.decode(), tuple(arms))
    for arm in arms:
        fetch_restart(remote, run_directory, arm)
    for region in sorted({name.split("/")[1] for name in remote.sizes(f"{REGIONS_DIRECTORY}/")}):
        bring(run_directory / REGIONS_DIRECTORY / region, remote.within(f"{REGIONS_DIRECTORY}/{region}/"), arms=arms)
