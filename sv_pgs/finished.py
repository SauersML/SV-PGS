"""Finished work that a stopped run goes on from, and what tells whether it was made from the same things.

A unit is a folder that holds its files and one record, RECORD, written last: with the record it is whole, without it it is not
there. The record names each fact the unit was made from by its digest, so a unit of other facts is never read as the one
asked for, and each file's size. A name that starts with "." is work under way or being removed: no reader and no mirror
(``all_of_us.mirror``) sees it.

A file is known by its content, on this machine's disk or in a mounted bucket, values in memory by theirs, and a store's variants
by their exact alleles: another way to write the same variant is refused, never guessed. A store that records no alleles can
score only the models fitted on it."""

from __future__ import annotations

import functools
import gc
import hashlib
import json
import os
import shutil
import struct
import time
import uuid
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from sv_pgs.progress import GB, log, timing

GCS_MOUNTS = "SVPGS_GCS_MOUNTS"
"""The environment variable naming the Cloud Storage buckets mounted on this machine: a JSON object from mount path to
the ``gs://bucket[/prefix]`` it shows. A file under one is identified by its object's generation, which GCS gives anew
to every write of an object and never reuses."""
RESTORED_DIGESTS = "SVPGS_RESTORED_DIGESTS"
"""The environment variable naming a directory on this machine's own disk for restored digests: the SHA-256 of every
file a run brought from its mirror, hashed as the bytes reached the disk (``all_of_us.run.fetch_step``), beside the file's
stamp (``_stamp``) when its download closed it, and of every file of a store hashed since (``content_digests``). It saves the second
read of a whole store at a job's start. Unset, every digest reads every byte."""
DIGESTS_FORMAT = "svpgs-restored-digests-v1"
AWAY = ".codes_away.json"
"""Beside a store that came to this disk without its files of codes, which come when they are read (``all_of_us.run.Arriving``): each one's
name from there, with its SHA-256, or null where that isn't known. It goes when the last of them is here."""


def _stamp(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


# A mebibyte, the most that a network disk commonly gives for one request; it changes the time alone.
_AT_ONCE = 1 << 20
"""The bytes of a file that are asked for at a time."""
# Eight such requests keep a disk busy that takes some milliseconds for each, and are 8 MB of memory a file; it changes the time alone.
_ASKED = 8
"""The pieces of a file that are on their way at a time."""


def _piece(descriptor: int, start: int) -> bytes:
    """The next ``_AT_ONCE`` bytes of a file from ``start`` on, or those up to its end, however few a read brings."""
    parts, left = [], _AT_ONCE
    while left and (part := os.pread(descriptor, left, start)):
        parts.append(part)
        start, left = start + len(part), left - len(part)
    return b"".join(parts)


def _hashed(path: str, stamp: tuple[int, ...]) -> str:
    """The SHA-256 of a file. While a piece is hashed the next ones are read side by side: a network disk gives a single reader little of its speed."""
    digest = hashlib.sha256()
    with open(path, "rb", buffering=0) as handle, ThreadPoolExecutor(_ASKED, thread_name_prefix="tree-digest-pieces") as readers:
        descriptor = handle.fileno()
        starts = iter(range(0, os.fstat(descriptor).st_size, _AT_ONCE))
        asked = deque(readers.submit(_piece, descriptor, start) for start in islice(starts, _ASKED))
        while asked:
            digest.update(asked.popleft().result())
            asked.extend(readers.submit(_piece, descriptor, start) for start in islice(starts, 1))
    if _stamp(Path(path)) != stamp:
        raise RuntimeError(f"{path} changed while its content was hashed")
    return digest.hexdigest()


def record_restored(digests: Iterable[tuple[Path, str]]) -> None:
    """Keep each (file, SHA-256 of the bytes its download wrote) in RESTORED_DIGESTS, beside the file's stamp now,
    as its download has just closed it."""
    _keep_digests((_stamp(Path(path)), digest) for path, digest in digests)


def _keep_digests(digests: Iterable[tuple[tuple[int, ...], str]]) -> None:
    """Keep each (stamp, SHA-256) in RESTORED_DIGESTS; nothing where that is unset. Each call writes its own record, aside
    and then renamed, so a reader sees a whole one or none."""
    directory = os.environ.get(RESTORED_DIGESTS)
    if not directory:
        return
    files = [[*stamp, digest] for stamp, digest in digests]
    if not files:
        return
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    name = uuid.uuid4().hex
    temporary = target / f".{name}.json"
    temporary.write_text(json.dumps({"format": DIGESTS_FORMAT, "files": files}), encoding="utf-8")
    os.replace(temporary, target / f"{name}.json")


def _restored_digests() -> dict[tuple[int, ...], str]:
    """Every restored digest by the stamp its file had when its download closed it. A stamp two records give different
    digests is in neither: such a file is hashed."""
    directory = os.environ.get(RESTORED_DIGESTS)
    if not directory or not Path(directory).is_dir():
        return {}
    found: dict[tuple[int, ...], str] = {}
    disputed: set[tuple[int, ...]] = set()
    for path in sorted(Path(directory).glob("[!.]*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict) or record.get("format") != DIGESTS_FORMAT:
            continue
        for *stamp, digest in record["files"]:
            key = tuple(int(value) for value in stamp)
            if found.setdefault(key, digest) != digest:
                disputed.add(key)
    for key in disputed:
        del found[key]
    return found


def _content(path: Path, stamp: tuple[int, ...], restored: dict[tuple[int, ...], str]) -> str:
    """The SHA-256 of a local file: its restored digest while the file keeps the stamp its download left, else every byte
    read now. The stamp ties the digest to this file: the device and inode name it, and the kernel moves its change time,
    which no call can set back, on any write after its download closed it."""
    known = restored.get(stamp)
    return known if known is not None else _hashed(str(path), stamp)


def file_digest(path: str | Path) -> str:
    """A file's content identity: its object's generation, size and CRC32C on a mounted bucket (GCS_MOUNTS), else the SHA-256
    of its bytes (``_content``). Size and modification time certify nothing."""
    path = Path(path).resolve()
    located = _mounted_object(path)
    if located is not None:
        address, blob = located
        return f"{address}#{blob.generation}:{blob.size}:{blob.crc32c}"
    return _content(path, _stamp(path), _restored_digests())


def bytes_digest(path: str | Path) -> str:
    """The SHA-256 of every byte of ``path``. A file on a mounted bucket is read from its object through the storage API; one with a
    content encoding, which the API would decode, through the mount."""
    located = _mounted_object(Path(path).resolve())
    if located is not None and not located[1].content_encoding:
        address, blob = located
        content = blob.download_as_bytes(if_generation_match=blob.generation)
        if len(content) != blob.size:
            raise RuntimeError(f"{address} gave {len(content)} bytes of its {blob.size}.")
        return hashlib.sha256(content).hexdigest()
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _bucket_and_name(url: str) -> tuple[str, str]:
    bucket, _, name = url.removeprefix("gs://").partition("/")
    return bucket, name.strip("/")


def _mounts() -> list[tuple[Path, str, str]]:
    """Each of GCS_MOUNTS: its path, the bucket and the prefix it shows."""
    return [(Path(mount), *_bucket_and_name(url)) for mount, url in json.loads(os.environ.get(GCS_MOUNTS) or "{}").items()]


@functools.cache
def _storage_client():
    from google.cloud import storage

    return storage.Client(project=os.environ.get("GOOGLE_PROJECT"))


def _mounted_object(path: Path) -> tuple[str, Any] | None:
    """The address of a file under one of GCS_MOUNTS and its object, with the metadata it has now, or None for any other file. The
    request is billed to GOOGLE_PROJECT, as a requester-pays bucket such as the CDR's requires."""
    for mount, bucket, prefix in _mounts():
        if path.is_relative_to(mount):
            name = (Path(prefix) / path.relative_to(mount)).as_posix()
            blob = _storage_client().bucket(bucket, user_project=os.environ.get("GOOGLE_PROJECT")).get_blob(name)
            if blob is None:
                raise FileNotFoundError(f"gs://{bucket}/{name} does not exist")
            return f"gs://{bucket}/{name}", blob
    return None


def away(place: Path) -> dict[str, str | None]:
    """What AWAY says in ``place``: empty where every file is here."""
    try:
        return dict(json.loads((place / AWAY).read_text(encoding="utf-8")))
    except FileNotFoundError:
        return {}


def content_digests(root: str | Path) -> dict[str, str]:
    """The SHA-256 (``_content``) of every file of a directory by its name, all hashed at once and kept in RESTORED_DIGESTS. A file that is
    still AWAY has the one it is known by."""
    started = time.perf_counter()
    root = Path(root).resolve()
    # Read before the files are listed: one that arrives in between is in both.
    absent = {name.removeprefix(f"{root.name}/"): digest for name, digest in away(root.parent).items() if name.startswith(f"{root.name}/")}
    # The largest first, so that none of them is left alone at the end.
    paths = sorted((p for p in root.rglob("*") if p.is_file() and p.name != "CACHE_COMPLETE.json"), key=lambda p: -p.stat().st_size)
    stamps = [_stamp(path) for path in paths]
    restored = _restored_digests()
    with ThreadPoolExecutor(thread_name_prefix="tree-digest") as pool:
        contents = list(pool.map(lambda pair: _content(pair[0], pair[1], restored), zip(paths, stamps)))
    _keep_digests((stamp, content) for stamp, content in zip(stamps, contents) if stamp not in restored)
    timing("tree_digest", time.perf_counter() - started, files=len(paths), gb=sum(stamp[2] for stamp in stamps) / GB, root="/".join(root.parts[-2:]))
    found = {path.relative_to(root).as_posix(): content for path, content in zip(paths, contents)}
    unknown = [name for name, digest in absent.items() if name not in found and digest is None]
    if unknown:
        raise FileNotFoundError(f"{root} has no digest without {unknown[0]} and {len(unknown) - 1} more files, which are not here.")
    return {name: digest for name, digest in absent.items() if digest is not None} | found


def tree_digest(root: str | Path) -> str:
    """The SHA-256 of a directory's file names and contents (``content_digests``)."""
    digest = hashlib.sha256()
    for name, content in sorted(content_digests(root).items(), key=lambda named: PurePosixPath(named[0])):
        digest.update(struct.pack("<Q", len(name.encode())))
        digest.update(name.encode())
        digest.update(bytes.fromhex(content))
    return digest.hexdigest()


def named_digest(parts: Mapping[str, Any]) -> str:
    """SHA-256 over named parts in name order: each name, then either a string's bytes or an array's dtype, shape and
    contiguous bytes. Naming the dtype and shape keeps two different arrays with the same bytes apart."""
    hasher = hashlib.sha256()
    for name in sorted(parts):
        value = parts[name]
        hasher.update(name.encode())
        if isinstance(value, str):
            hasher.update(value.encode())
            continue
        array = np.ascontiguousarray(value)
        hasher.update(f"{array.dtype.str}{array.shape}".encode())
        # The array's own bytes, not a copy of them: a design can be a gigabyte.
        hasher.update(array.reshape(-1).view(np.uint8))
    return hasher.hexdigest()


RECORD = "_COMPLETE.json"
UNDER_WAY = "underway"
"""The folder in which the fits under way each have one for what they go on from (``fit_journal``)."""


def digest(value: Any) -> str:
    """The SHA-256 of an array's dtype, shape and bytes, or of any other value's JSON."""
    if isinstance(value, np.ndarray):
        return named_digest({"value": value})
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def facts(parts: Mapping[str, Any]) -> dict[str, str]:
    return {name: digest(value) for name, value in parts.items()}


def read_record(place: Path) -> dict[str, Any] | None:
    """The record of the unit at ``place``, or None where there is no whole one."""
    try:
        record: dict[str, Any] = json.loads((place / RECORD).read_text(encoding="utf-8"))
        return record if all((place / name).stat().st_size == size for name, size in record["files"].items()) else None
    except FileNotFoundError:
        return None


def places(folder: Path) -> list[Path]:
    """The places of the units in ``folder``, but not those under way or being removed."""
    found = []
    for place, folders, files in os.walk(folder):
        folders[:] = [name for name in folders if not name.startswith(".")]
        if RECORD in files and Path(place) != folder:
            found.append(Path(place))
    return found


def sync(*paths: Path) -> None:
    """Bring each file, or each folder with all it holds, to the disk: a record written after it names nothing that a power cut takes."""
    for path in paths:
        for held in (path, *path.rglob("*")):
            descriptor = os.open(held, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)


def write_record(place: Path, content: bytes) -> None:
    """Make the files in ``place`` a unit, once they are on the disk: one written through a memory map has its size before its bytes."""
    sync(place)
    aside = place / f".{RECORD}"
    aside.write_bytes(content)
    sync(aside)
    os.replace(aside, place / RECORD)


@dataclass(frozen=True)
class Unit:
    """The unit made from ``facts`` whose place is ``place``."""

    place: Path
    facts: Mapping[str, str]

    @classmethod
    def named(cls, folder: Path, facts: Mapping[str, str]) -> Unit:
        """One of the many in ``folder``, each at the digest of its facts."""
        return cls(folder / digest(dict(facts)), facts)

    def record(self) -> dict[str, Any] | None:
        """Its record where it is whole, else None."""
        record = read_record(self.place)
        return record if record is not None and record["facts"] == self.facts else None

    @property
    def build(self) -> str:
        """The id of this making of it, which a unit cut from it has among its facts."""
        record = self.record()
        if record is None:
            raise FileNotFoundError(f"{self.place} holds no whole unit of these facts.")
        return str(record["build"])

    def changed(self) -> str:
        """For the log, why it has to be made: which facts differ from those of the unit at its place."""
        record = read_record(self.place)
        if record is None:
            return "no finished one is there yet"
        return "changed: " + ", ".join(sorted(name for name in {*self.facts, *record["facts"]} if self.facts.get(name) != record["facts"].get(name)))

    @contextmanager
    def make(self, **values: Any) -> Iterator[Path]:
        """A hidden folder to write its files in. It then takes its place, with ``values`` in its record, and only then is what was
        there removed, which can take minutes. A failure leaves the place as it was."""
        self.place.parent.mkdir(parents=True, exist_ok=True)
        build = uuid.uuid4().hex
        aside = self.place.with_name(f".{self.place.name}.{build}")
        aside.mkdir()
        try:
            yield aside
            files = {path.relative_to(aside).as_posix(): path.stat().st_size for path in sorted(aside.rglob("*")) if path.is_file()}
            write_record(aside, json.dumps({"facts": dict(self.facts), "values": values, "build": build, "files": files}).encode())
            replaced = _hide(self.place) if self.place.exists() else None
            os.rename(aside, self.place)
            if replaced is not None:
                remove_tree(replaced)
        finally:
            if aside.exists():
                discard(aside)


def _hide(path: Path) -> Path:
    """``path`` under a name no reader sees; its own is free at once."""
    aside = path.with_name(f".{path.name.lstrip('.')}.{uuid.uuid4().hex}.released")
    os.rename(path, aside)
    return aside


def discard(path: Path) -> None:
    """Remove ``path``, hidden first, so that nothing reads it half removed."""
    aside = _hide(path)
    if aside.is_dir():
        remove_tree(aside)
    else:
        aside.unlink()


def empty(folder: Path) -> None:
    """Remove what is in ``folder``, but not the folder: it tells the run mirror that this disk is done with what its copy still holds."""
    for path in sorted(folder.iterdir()) if folder.is_dir() else ():
        discard(path)


def clean(folder: Path) -> None:
    """Remove the work under way that a stopped process left in ``folder``."""
    for path in sorted(folder.rglob(".*")):
        if path.exists():
            discard(path)


def remove_tree(directory: Path) -> None:
    """Remove ``directory``, after the reference cycles that can hold memory maps of its files are collected.

    NFS keeps a removed file, and with it the directory, for as long as something maps it. Nothing needs the directory
    any more, so what cannot be removed is named and left, and ends no fit."""
    gc.collect()
    left: list[str] = []
    shutil.rmtree(directory, onexc=lambda _call, path, error: left.append(f"{path} ({error})"))
    if left:
        log(f"could not remove {directory}, which is no longer needed; still there: {left[0]}")


IDENTITY_FILE = "FEATURE_IDENTITY.json"
FEATURES_FORMAT = "svpgs-feature-identity-v1"
NOT_STATED = "not stated"


def stated_build(root: Path) -> str:
    """The genome build that the files of the store at ``root`` said, NOT_STATED where they didn't."""
    file = root / IDENTITY_FILE
    return next(iter(json.loads(file.read_text()).values()))["genome_build"] if file.exists() else NOT_STATED


def chromosome_identity(*, genome_build, chromosome, positions, refs, alts, identifiers,
                        ends, sv_types, sv_lengths, codes_per_unit, value_origin) -> dict:
    fields = (positions, refs, alts, identifiers, ends, sv_types, sv_lengths, codes_per_unit, value_origin)
    if not genome_build or len({len(f) for f in fields}) != 1:
        raise ValueError("Feature identities require a genome build and aligned fields")
    digest = hashlib.sha256()
    for pos, ref, alt, identifier, end, kind, length, units, origin in zip(*fields):
        if not ref or not alt or int(pos) < 1 or float(units) <= 0:
            raise ValueError("Invalid feature allele, position or units")
        if str(alt).startswith("<") and end is None and not np.isfinite(length):
            raise ValueError("Symbolic SV identity needs END or SVLEN")
        record = [str(genome_build), str(chromosome), int(pos), str(ref), str(alt), str(identifier),
                  None if end is None else int(end), kind, None if not np.isfinite(length) else float(length),
                  float(units), float(origin), "ALT_count", "exact_input_representation"]
        digest.update(json.dumps(record, separators=(",", ":"), allow_nan=False).encode() + b"\n")
    return {"format": FEATURES_FORMAT, "genome_build": genome_build, "chromosome": chromosome,
            "records": len(positions), "sha256": digest.hexdigest()}


def layout_digest(root, manifest) -> str:
    root = Path(root)
    identity = root / IDENTITY_FILE
    layout = {"format": FEATURES_FORMAT, "chromosomes": manifest["chromosomes"], "counts": manifest["record_counts"],
              "feature_identity": file_digest(identity) if identity.exists() else None, "columns": {}}
    # Bind the actual stored decoder and row ordering as well as the source alleles.
    for chrom in manifest["chromosomes"]:
        for name in ("pos", "ref_len", "alt_len", "variant_class", "codes_per_unit", "value_origin", "group_first", "id_bytes", "id_offsets"):
            directory = root / "variants" / chrom / name
            for path in sorted(p for p in directory.rglob("*") if p.is_file()):
                layout["columns"][path.relative_to(root).as_posix()] = file_digest(path)
    return hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()
