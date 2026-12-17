from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import multiprocessing
import os
import pickle
import shutil
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, create_autospec

import numpy as np
import pytest

from all_of_us import bucket, run as study_run
from all_of_us.bucket import DownloadFailed, GcsRemote
from all_of_us.mirror import PushIncomplete, bases_of, fetch_units, push, supersede
from all_of_us.run import COMPLETE_FILE, KEY_FILE, key_at, superseded
from sv_pgs.units import RECORD, UNDER_WAY, Unit, discard, facts
from tests.directory_remote import DirectoryRemote, bring


def _write(path: Path, content: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, str):
        path.write_text(content)
    else:
        path.write_bytes(content)
    return path


def _complete(place: Path, key: str) -> None:
    """Mark the step at ``place`` complete under ``key``."""
    _write(place / KEY_FILE, key)
    _write(place / COMPLETE_FILE, json.dumps({"key": key}))


def _model(run: Path, arm: str, payload: bytes = b"model") -> Path:
    """The fit step's saved model of ``arm`` for one trait (``all_of_us.fit.saved_model``)."""
    unit = Unit(run / "fit" / "models" / arm / "asthma", facts({"fit": "fitkey", "arm": arm, "trait": "asthma"}))
    with unit.make(refusals=[]) as folder:
        _write(folder / "model.pickle", payload)
    return unit.place


STAGE0, MODEL = "with_sv/model0/stage0", "with_sv/models/0"
"""Two units of an arm's restart folder: Stage 0 of a group being fitted, and a finished model."""


def _tree(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()} if root.is_dir() else {}


def _unit(run: Path, name: str, inputs: str = "inputs", payload: bytes = b"gram") -> Unit:
    """The unit restart/``name`` (``sv_pgs.units``) made from ``inputs``."""
    unit = Unit(run / "restart" / name, facts({"inputs": inputs}))
    with unit.make() as folder:
        _write(folder / "ld" / "gram.f32", payload)
        _write(folder / "statistics.npz", b"statistics")
    return unit


def _here(run: Path, name: str, inputs: str = "inputs") -> bool:
    return Unit(run / "restart" / name, facts({"inputs": inputs})).record() is not None


def _run(root: Path) -> Path:
    """A run directory with two completed steps, a superseded one, the fit step begun (scratch, a saved model and one still
    being saved) and what a stopped fit goes on from: Stage 0, a finished model and a unit still being made."""
    _write(root / "samples" / "samples.json", "{}")
    _complete(root / "samples", "a")
    _write(root / "store" / "store" / "chunk" / "0", np.arange(64, dtype=np.uint8).tobytes())
    _complete(root / "store", "b")
    (root / "store" / "fill").mkdir()
    _complete(root / "store.superseded-0123", "old")
    _write(root / "fit" / KEY_FILE, "fitkey")
    _write(root / "fit" / "work" / "with_sv" / "scratch" / "state.npz", b"scratch")
    _model(root, "snv_indel")
    _write(root / "fit" / "models" / "snv_indel" / ".gout.unfinished" / "model.pickle", b"half")
    _unit(root, STAGE0)
    _unit(root, MODEL)
    _write(root / "restart" / "with_sv" / "model0" / ".band.unfinished" / "within.f32", b"half")
    return root


def test_a_new_disk_gets_the_finished_steps_and_the_fit_s_durable_progress_only(tmp_path: Path) -> None:
    run, remote = _run(tmp_path / "run"), DirectoryRemote(tmp_path / "mirror")
    push(run, remote)
    restored = tmp_path / "restored"
    bring(restored, remote)
    expected = {
        name: content for name, content in _tree(run).items()
        if not name.startswith("store.superseded") and "/." not in name and "/work/" not in name
    }
    assert {name for name in expected if name.startswith("restart/")} == {
        f"restart/{unit}/{name}" for unit in (STAGE0, MODEL) for name in (RECORD, "ld/gram.f32", "statistics.npz")
    }
    assert _tree(restored) == expected and f"fit/models/snv_indel/asthma/{RECORD}" in expected
    assert (restored / "store" / "fill").is_dir()


def test_store_shards_push_their_converted_chromosomes_into_one_step_and_each_whole_one_comes_back(tmp_path: Path) -> None:
    """Each converted chromosome is a unit: its store arrays and its fill and reported files, its record
    chromosomes/<chromosome>.json last. chr1's files are not chr10's, and a chromosome without its record, or a batch's
    decoded codes, stays behind."""
    remote = DirectoryRemote(tmp_path / "mirror")
    shards = []
    for shard, chromosomes in enumerate((["chr1"], ["chr10", "chr2"])):
        step = tmp_path / f"shard{shard}" / "store"
        _write(step / KEY_FILE, "storekey")
        for chromosome in chromosomes:
            _write(step / "store" / "dosage" / "half0" / chromosome / "shard0", chromosome.encode())
            _write(step / "store" / "stats" / "half0" / chromosome / "sum_code" / "values", b"sums")
            _write(step / "store" / "variants" / chromosome / "position" / "values", b"positions")
            _write(step / "store" / "loci" / chromosome / "tr_start" / "values", b"loci")
            for directory in ("fill", "reported"):
                _write(step / directory / f"{chromosome}.npy", chromosome.encode())
            _write(step / "batches" / chromosome / "batch0.codes.npy", b"decoded")
        _write(step / "chromosomes" / f"{chromosomes[0]}.json", "{}")
        shards.append(step.parent)
    for shard in shards:
        push(shard, remote)
    push(shards[0], remote)
    restored = tmp_path / "restored"
    bring(restored, remote)
    expected = {
        name: content for shard in shards for name, content in _tree(shard).items()
        if "/batches/" not in name and "chr2" not in name
    }
    assert _tree(restored) == expected
    assert {"store/store/dosage/half0/chr1/shard0", "store/store/dosage/half0/chr10/shard0"} <= set(expected)


def test_a_push_sends_only_what_changed_and_a_step_that_ends_keeps_what_the_mirror_has_of_it(tmp_path: Path) -> None:
    run, mirror = _run(tmp_path / "run"), tmp_path / "mirror"
    remote = _Recording(mirror)
    push(run, remote)
    pushed = {path: path.stat().st_mtime_ns for path in mirror.rglob("*") if path.is_file()}
    remote.sent.clear()
    push(run, remote)
    assert {path: path.stat().st_mtime_ns for path in mirror.rglob("*") if path.is_file()} == pushed
    shutil.rmtree(run / "fit" / "work")
    shutil.rmtree(run / "fit" / "models" / "snv_indel" / ".gout.unfinished")
    _complete(run / "fit", "fitkey")
    push(run, remote)
    assert _tree(mirror / "fit") == _tree(run / "fit") and remote.sent == []


def test_an_interrupted_push_is_never_brought_back_and_the_disk_keeps_what_it_holds(tmp_path: Path) -> None:
    run, mirror = _run(tmp_path / "run"), tmp_path / "mirror"
    remote = DirectoryRemote(mirror)
    push(run, remote)
    # A push cut off before its marker: the step's files without COMPLETE_FILE.
    (mirror / "store" / COMPLETE_FILE).unlink()
    restored = tmp_path / "restored"
    _write(restored / "samples" / COMPLETE_FILE, "local")
    bring(restored, remote)
    assert _tree(restored / "store") == {KEY_FILE: b"b"}
    assert (restored / "samples" / COMPLETE_FILE).read_text() == "local"
    assert not list(restored.glob("*.restoring"))


class _Stalling(DirectoryRemote):
    """A mirror that takes ``count`` files and then hangs."""

    def __init__(self, root: Path, count: int, stalled) -> None:
        super().__init__(root)
        self._places, self._stalled = iter(range(count)), stalled
        self._lock = threading.Lock()

    def upload(self, path: Path, name: str) -> None:
        with self._lock:
            taken = next(self._places, None) is not None
            if taken:
                super().upload(path, name)
        if not taken:
            self._stalled.set()
            threading.Event().wait()


class _Recording(DirectoryRemote):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.sent: list[str] = []

    def upload(self, path: Path, name: str) -> None:
        self.sent.append(name)
        super().upload(path, name)


def _push_until_it_hangs(run: Path, mirror: Path, count: int, stalled) -> None:
    push(run, _Stalling(mirror, count, stalled))


@pytest.mark.parametrize("unit", ["step", "chromosome", "restart"])
def test_a_push_killed_in_the_middle_goes_on_where_it_stopped(tmp_path: Path, unit: str) -> None:
    run, mirror = tmp_path / "run", tmp_path / "mirror"
    shards = {f"store/dosage/half0/chr21/{shard}": bytes([shard]) * 100 for shard in range(9)}
    if unit == "step":
        prefix = "store"
        for name, content in shards.items():
            _write(run / prefix / name, content)
        _complete(run / prefix, "b")
    elif unit == "chromosome":
        prefix = "store"
        for name, content in {**shards, KEY_FILE: b"b", "chromosomes/chr21.json": b"{}"}.items():
            _write(run / prefix / name, content)
    else:
        prefix = f"restart/{STAGE0}"
        with Unit(run / prefix, facts({"inputs": "stage0"})).make() as folder:
            for name, content in shards.items():
                _write(folder / name, content)
    spawning = multiprocessing.get_context("spawn")
    stalled = spawning.Event()
    pushing = spawning.Process(target=_push_until_it_hangs, args=(run, mirror, 4, stalled))
    pushing.start()
    assert stalled.wait(300)
    pushing.kill()
    pushing.join()
    arrived = {name for name in shards if (mirror / prefix / name).is_file()}
    assert 0 < len(arrived) < len(shards)
    bring(tmp_path / "between", DirectoryRemote(mirror))
    assert not list((tmp_path / "between").rglob("dosage"))
    # One of the four is another build's, as long as this one's.
    foreign = min(arrived)
    (mirror / prefix / foreign).write_bytes(b"x" * 100)
    _write(mirror / prefix / "store" / "dropped", b"of another build")
    remote = _Recording(mirror)
    push(run, remote)
    assert sorted(name for name in remote.sent if "/dosage/" in name) == sorted(f"{prefix}/{name}" for name in set(shards) - arrived | {foreign})
    bring(tmp_path / "restored", DirectoryRemote(mirror))
    assert _tree(tmp_path / "restored" / prefix) == _tree(run / prefix)
    again = _Recording(mirror)
    push(run, again)
    assert again.sent == []


class _FailingRemote(DirectoryRemote):
    def __init__(self, root: Path, failing: str) -> None:
        super().__init__(root)
        self.failing = failing

    def download_range(self, name: str, *place) -> bool:
        if name.endswith(self.failing):
            raise ConnectionError("preempted")
        return super().download_range(name, *place)


def test_an_interrupted_download_leaves_no_step_directory(tmp_path: Path) -> None:
    run, mirror = _run(tmp_path / "run"), tmp_path / "mirror"
    push(run, DirectoryRemote(mirror))
    restored = tmp_path / "restored"
    with pytest.raises(DownloadFailed, match="preempted"):
        bring(restored, _FailingRemote(mirror, "chunk/0"))
    assert (restored / "samples" / COMPLETE_FILE).is_file() and not (restored / "store").exists()
    bring(restored, DirectoryRemote(mirror))
    assert (restored / "store" / COMPLETE_FILE).is_file() and not list(restored.glob("*.restoring"))


def _stores(root: Path, steps: tuple[str, ...]) -> Path:
    """A run directory whose completed steps ``steps`` each hold a store payload, as the store, measurement and
    direct_sv steps do."""
    for position, step in enumerate(steps):
        _write(root / step / "store" / "chunk" / "0", bytes([position]) * 16)
        (root / step / "store" / "loci").mkdir()
        _write(root / step / "summary.json", "{}")
        _complete(root / step, step)
    return root


_SERVED: dict[str, DirectoryRemote] = {}
"""What a worker process opens at each mirror URL, in place of the bucket."""


def _served(url: str) -> DirectoryRemote:
    return _SERVED[url]


class _GcsOverDirectory(GcsRemote):
    """A bucket's remote whose objects a directory holds: what it downloads goes through its spawned processes."""

    def __init__(self, url: str, directory: DirectoryRemote) -> None:
        self._url = url
        self.objects, self.read = directory.objects, directory.read
        _SERVED[url] = directory


@pytest.fixture
def spawned(monkeypatch) -> tuple[list[str], list[tuple[str, str]]]:
    """The start method of each process pool made, and the (method, object name) of each call sent to one: every call is
    pickled as for a process and made by what it unpickles to there."""
    contexts, calls = [], []

    class Pool(ThreadPoolExecutor):
        def __init__(self, max_workers, mp_context):
            assert max_workers == len(os.sched_getaffinity(0))
            contexts.append(mp_context.get_start_method())
            super().__init__(max_workers)

        def submit(self, function, name, *arguments):
            there = pickle.loads(pickle.dumps(function))
            assert type(function.__self__) is _GcsOverDirectory and type(there.__self__) is DirectoryRemote
            calls.append((function.__name__, name))
            return super().submit(there, name, *arguments)

    monkeypatch.setattr(bucket, "_process_remote", _served)
    monkeypatch.setattr(bucket, "ProcessPoolExecutor", Pool)
    return contexts, calls


def test_a_step_s_objects_are_read_by_one_pool_the_largest_first(tmp_path: Path, spawned) -> None:
    run, local = _stores(tmp_path / "run", ("store",)), DirectoryRemote(tmp_path / "mirror")
    push(run, local)
    bring(tmp_path / "restored", _GcsOverDirectory("gs://ops/run", local))
    contexts, calls = spawned
    sizes = {name: listed.size for name, listed in local.objects("").items()}
    assert contexts == ["spawn"] and {method for method, _name in calls} == {"download_range"} and len(calls) > 3
    assert [sizes[name] for _method, name in calls] == sorted((sizes[name] for _method, name in calls), reverse=True)
    assert _tree(tmp_path / "restored") == _tree(run) and (tmp_path / "restored/store/store/loci").is_dir()


def test_a_region_s_mirror_in_a_bucket_is_the_one_at_its_own_url(monkeypatch) -> None:
    opened = []
    monkeypatch.setattr(bucket, "_process_remote", opened.append)
    for url in ("gs://ops/svpgs/run", "gs://ops/svpgs/run/"):
        remote = GcsRemote.__new__(GcsRemote)
        remote._url = url
        remote.within("regions/apoe/")
    assert opened == ["gs://ops/svpgs/run/regions/apoe/"] * 2


def _pieced_run(root: Path) -> Path:
    """A run whose store holds two files larger than a 100-byte piece and one smaller, each of distinct bytes."""
    rng = np.random.default_rng(5)
    for chromosome, size in (("chr1", 350), ("chr2", 1000), ("chr22", 60)):
        _write(root / "store" / "store" / "dosage" / "half0" / chromosome / "c" / "0" / "0", rng.integers(0, 256, size, dtype=np.uint8).tobytes())
    _complete(root / "store", "b")
    return root


def test_a_piece_is_a_download_s_bytes_over_its_workers_squared_and_at_least_the_client_s_chunk() -> None:
    transfer_manager = pytest.importorskip("google.cloud.storage.transfer_manager")
    # The AoU fit job's store: 568 GB on 24 CPUs, about 0.99 GB a piece.
    assert bucket._piece_bytes(568 * 10**9, 24) == 568 * 10**9 // 576
    assert bucket._piece_bytes(10**6, 24) == transfer_manager.TM_DEFAULT_CHUNK_SIZE


def test_a_large_file_comes_in_pieces_in_their_order_and_every_file_is_hashed(tmp_path: Path, monkeypatch) -> None:
    """The largest file first, each in ranges of one piece. Every file is hashed in its own order and its digest recorded."""
    run, mirror = _pieced_run(tmp_path / "run"), tmp_path / "mirror"
    push(run, DirectoryRemote(mirror))
    monkeypatch.setattr(bucket, "_piece_bytes", lambda _total, _workers: 100)
    # One worker, so the pieces are read in the order they were queued.
    monkeypatch.setattr(bucket.os, "sched_getaffinity", lambda _pid: {0})
    ranges, receipts = [], {}

    class Recording(DirectoryRemote):
        def download_range(self, name, path, start, stop, generation):
            ranges.append((name.split("/")[-4] if "/dosage/" in name else name, start, stop))
            return super().download_range(name, path, start, stop, generation)

    def record(pairs):
        # Recorded before the step's rename, at its place aside.
        for path, digest in pairs:
            receipts[path.relative_to(tmp_path / "restored" / f"store{study_run.RESTORING}").as_posix()] = digest

    monkeypatch.setattr(study_run, "record_restored", record)
    bring(tmp_path / "restored", Recording(mirror))
    assert _tree(tmp_path / "restored") == _tree(run)
    assert receipts == {name.removeprefix("store/"): hashlib.sha256(content).hexdigest() for name, content in _tree(run).items()}
    pieced = [("chr2", start, start + 100) for start in range(0, 1000, 100)] + [("chr1", start, min(start + 100, 350)) for start in range(0, 350, 100)]
    assert ranges[:14] == pieced and all(start == 0 and stop <= 100 for _name, start, stop in ranges[14:]) and len(ranges) == 12 + len(receipts)


def test_a_piece_whose_bytes_differ_from_the_object_stops_the_download_before_the_step_is_there(tmp_path: Path, monkeypatch) -> None:
    run, mirror = _pieced_run(tmp_path / "run"), tmp_path / "mirror"
    push(run, DirectoryRemote(mirror))
    monkeypatch.setattr(bucket, "_piece_bytes", lambda _total, _workers: 100)

    class Damaging(DirectoryRemote):
        def download_range(self, name, path, start, stop, generation):
            came = super().download_range(name, path, start, stop, generation)
            if "/chr1/" in name and start == 200:
                with open(path, "r+b") as handle:
                    handle.seek(start + 7)
                    handle.write(bytes([(path.read_bytes()[start + 7] + 1) % 256]))
            return came

    with pytest.raises(DownloadFailed, match="CRC32C"):
        bring(tmp_path / "restored", Damaging(mirror))
    assert not (tmp_path / "restored" / "store").exists()


@pytest.mark.parametrize("at, count", [(99, 1), (100, 100), (249, 1), (250, 1)])
def test_a_piece_that_comes_short_or_too_long_stops_the_download(tmp_path: Path, monkeypatch, at: int, count: int) -> None:
    """Bytes that did not come, where the file holds zeros, and one past the object's end."""
    mirror = DirectoryRemote(tmp_path / "mirror")
    mirror.write("codes", np.random.default_rng(3).integers(1, 256, 250, dtype=np.uint8).tobytes())
    listed = mirror.objects("")["codes"]
    monkeypatch.setattr(bucket, "_piece_bytes", lambda _total, _workers: 100)

    class Wrong(DirectoryRemote):
        def download_range(self, name, path, start, stop, generation):
            came = super().download_range(name, path, start, stop, generation)
            if start == min(at // 100 * 100, 200):
                with open(path, "r+b") as handle:
                    handle.seek(at)
                    handle.write(bytes(count))
            return came

    with pytest.raises(DownloadFailed, match="CRC32C and size"):
        bucket.download([(Wrong(tmp_path / "mirror"), "codes", tmp_path / "wrong", listed)])
    assert bucket.download([(mirror, "codes", tmp_path / "whole", listed)]) == [hashlib.sha256(mirror.read("codes")).hexdigest()]
    assert (tmp_path / "whole").read_bytes() == mirror.read("codes")


def test_an_object_written_again_or_removed_since_it_was_listed_does_not_come(tmp_path: Path) -> None:
    mirror = DirectoryRemote(tmp_path / "mirror")
    for name in ("again", "gone", "kept"):
        mirror.write(name, b"listed")
    mirror.write("empty", b"")
    listed = mirror.objects("")
    mirror.write("again", b"newer.")
    mirror.delete(["gone"])
    names = ("again", "gone", "kept", "empty")
    digests = bucket.download([(mirror, name, tmp_path / "disk" / name, listed[name]) for name in names])
    assert digests == [None, None, hashlib.sha256(b"listed").hexdigest(), hashlib.sha256(b"").hexdigest()]


def test_a_gcs_range_is_read_from_its_listed_generation_at_its_own_offsets(tmp_path: Path) -> None:
    exceptions = pytest.importorskip("google.api_core.exceptions")
    calls = []

    class Bucket:
        def blob(self, name, generation=None):
            def download_to_file(handle, **options) -> None:
                calls.append((name, generation, options))
                if generation != 1712:
                    raise exceptions.NotFound("no such generation")
                # A resumed read writes on from the last byte written.
                handle.write(b"cod")
                handle.write(b"es")

            return SimpleNamespace(download_to_file=download_to_file)

    listing = [SimpleNamespace(name="svpgs/run/store/chr1", size="10", generation="1712", crc32c="AAAAKg==")]
    remote = GcsRemote.__new__(GcsRemote)
    remote._bucket, remote._root, remote._url = Bucket(), "svpgs/run/", "gs://ops/svpgs/run"
    remote._client = SimpleNamespace(list_blobs=lambda _bucket, prefix: [blob for blob in listing if blob.name.startswith(prefix)])
    assert remote.objects("store/") == {"store/chr1": bucket.Object(10, 1712, bytes([0, 0, 0, 42]))} and remote.objects("fit/") == {}
    target = _write(tmp_path / "chr1", b"0123456789")
    assert remote.download_range("store/chr1", target, 2, 7, 1712) is True
    (name, generation, options), = calls
    assert name == "svpgs/run/store/chr1" and generation == 1712 and target.read_bytes() == b"01codes789"
    assert options["start"] == 2 and options["end"] == 6 and options["checksum"] is None and options["retry"].timeout == bucket.DOWNLOAD_SECONDS
    assert remote.download_range("store/chr1", target, 0, 5, 1711) is False and target.read_bytes() == b"01codes789"


def test_gcs_pieces_are_read_in_spawned_processes_through_each_process_s_client(tmp_path: Path, monkeypatch, spawned) -> None:
    run, mirror = _pieced_run(tmp_path / "run"), tmp_path / "mirror"
    push(run, DirectoryRemote(mirror))
    monkeypatch.setattr(bucket, "_piece_bytes", lambda _total, _workers: 100)
    bring(tmp_path / "restored", _GcsOverDirectory("gs://ops/svpgs/run", DirectoryRemote(mirror)))
    assert _tree(tmp_path / "restored") == _tree(run)
    # The small files and the pieces share one spawned pool.
    contexts, calls = spawned
    assert contexts == ["spawn"] and {method for method, _name in calls} == {"download_range"}
    assert sum("/chr1/" in name or "/chr2/" in name for _method, name in calls) == 14


def test_the_first_failed_download_ends_the_others(tmp_path: Path, monkeypatch) -> None:
    """With one worker, a file whose first piece fails is reported before any later piece is read."""
    run, mirror = _pieced_run(tmp_path / "run"), tmp_path / "mirror"
    push(run, DirectoryRemote(mirror))
    monkeypatch.setattr(bucket, "_piece_bytes", lambda _total, _workers: 100)
    monkeypatch.setattr(bucket.os, "sched_getaffinity", lambda _pid: {0})
    failing, read = threading.Event(), []

    class Failing(DirectoryRemote):
        def download_range(self, name, path, start, stop, generation):
            if start == 0 and "/chr1/" in name:
                failing.set()
                raise ConnectionError("preempted")
            if failing.is_set():
                time.sleep(0.05)
            read.append((name, start))
            return super().download_range(name, path, start, stop, generation)

    with pytest.raises(DownloadFailed, match="preempted"):
        bring(tmp_path / "restored", Failing(mirror))
    # chr2's ten pieces come before chr1's first; of the four other files at most what was under way.
    assert len(read) < 12 and not (tmp_path / "restored" / "store").exists()


def test_a_download_keeps_the_digest_of_every_byte_it_wrote_so_the_store_digest_reads_none_of_them(tmp_path: Path, monkeypatch) -> None:
    from sv_pgs import content_identity

    run, remote = _stores(tmp_path / "run", ("store", "measurement", "direct_sv")), DirectoryRemote(tmp_path / "mirror")
    monkeypatch.delenv(content_identity.RESTORED_DIGESTS, raising=False)
    expected = {step: content_identity.tree_digest(run / step / "store") for step in ("store", "measurement", "direct_sv")}
    push(run, remote)
    monkeypatch.setenv(content_identity.RESTORED_DIGESTS, str(tmp_path / "restored-digests"))
    restored = tmp_path / "restored"
    bring(restored, remote)

    def unread(path, stamp):
        pytest.fail(f"{path} was read again after its download")

    monkeypatch.setattr(content_identity, "_hashed", unread)
    assert {step: content_identity.tree_digest(restored / step / "store") for step in expected} == expected


def test_a_record_on_the_mirror_does_not_hide_a_missing_file(tmp_path: Path) -> None:
    """A completed step's file and a saved model's, each lost under its record: the next push sends both again."""
    run, mirror = _run(tmp_path / "run"), tmp_path / "mirror"
    remote = DirectoryRemote(mirror)
    push(run, remote)
    pushed = _tree(mirror)
    (mirror / "store" / "store" / "chunk" / "0").unlink()
    (mirror / "fit" / "models" / "snv_indel" / "asthma" / "model.pickle").unlink()
    push(run, remote)
    assert _tree(mirror) == pushed


def test_a_replacement_model_loses_its_old_record_until_its_upload_finishes(tmp_path: Path) -> None:
    run, mirror = _run(tmp_path / "run"), tmp_path / "mirror"
    remote = DirectoryRemote(mirror)
    push(run, remote)
    model = _model(run, "snv_indel", b"replacement model")

    class InterruptedUpload(DirectoryRemote):
        def upload(self, path, name):
            if name.endswith("model.pickle"):
                raise ConnectionError("interrupted replacement")
            super().upload(path, name)

    with pytest.raises(PushIncomplete, match="interrupted replacement"):
        push(run, InterruptedUpload(mirror))
    restored = tmp_path / "restored"
    bring(restored, remote)
    assert not (restored / model.relative_to(run)).exists()
    push(run, remote)
    assert _tree(mirror / model.relative_to(run)) == _tree(model)


class _Mirror(DirectoryRemote):
    """A mirror in ``root`` that names itself as one of the ops bucket."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self._name = root.name

    @property
    def url(self) -> str:
        return f"gs://ops/svpgs/{self._name}/run"


def _base(tmp_path: Path) -> tuple[Path, _Mirror]:
    """A base run whose samples, store, measurement and fit steps are complete (the store and measurement each with a
    store payload), and its mirror."""
    run = _stores(tmp_path / "base-run", ("store", "measurement"))
    _write(run / "samples" / "samples.json", "{}")
    _complete(run / "samples", "samples")
    _write(run / "fit" / "models.json", "{}")
    _complete(run / "fit", "basefit")
    base = _Mirror(tmp_path / "base")
    push(run, base)
    return run, base


def test_a_base_carries_the_steps_before_the_fit_that_a_run_s_mirror_lacks_and_is_never_written(tmp_path: Path) -> None:
    base_run, base = _base(tmp_path)
    written = {path: path.stat().st_mtime_ns for path in (tmp_path / "base").rglob("*")}
    remote, run = _Mirror(tmp_path / "mirror"), tmp_path / "run"
    bring(run, remote, bases=[base])
    # The base's fit is its own run's result, never this one's.
    assert _tree(run) == {name: content for name, content in _tree(base_run).items() if not name.startswith("fit/")}
    # The run's own work goes to its own mirror; the steps the base carries do not, and the mirror names the base.
    _write(run / "fit" / KEY_FILE, "fitkey")
    push(run, remote, bases=[base])
    push(run, remote, bases=[base])
    assert set(_tree(tmp_path / "mirror")) == {f"fit/{KEY_FILE}", ".bases/ops/svpgs/base/run"}
    assert {path: path.stat().st_mtime_ns for path in (tmp_path / "base").rglob("*")} == written
    # The next job's new disk is filled the same way.
    bring(tmp_path / "again", remote, bases=[base])
    assert _tree(tmp_path / "again") == _tree(run)


def test_a_run_s_own_step_comes_before_a_base_s_and_only_what_the_base_lacks_is_sent(tmp_path: Path) -> None:
    base_run, base = _base(tmp_path)
    remote = _Mirror(tmp_path / "mirror")
    # This run's measurement was made under another key (another cohort).
    run = _stores(tmp_path / "run", ("measurement",))
    _complete(run / "measurement", "other cohort")
    shutil.copytree(base_run / "store", run / "store")
    push(run, remote, bases=[base])
    assert not (tmp_path / "mirror" / "store").exists() and _tree(tmp_path / "mirror" / "measurement") == _tree(run / "measurement")
    bring(tmp_path / "restored", remote, bases=[base])
    assert (tmp_path / "restored" / "measurement" / COMPLETE_FILE).read_text() == '{"key": "other cohort"}'
    assert (tmp_path / "restored" / "samples" / COMPLETE_FILE).read_text() == '{"key": "samples"}'
    # Without the base, every step is sent.
    push(run, remote)
    assert _tree(tmp_path / "mirror" / "store") == _tree(run / "store")


def test_a_run_reads_the_bases_its_mirror_names_and_those_each_base_names(tmp_path: Path) -> None:
    """A run whose samples and store a base carries makes its measurement, and is itself named as a third run's base:
    the third run, given only that one, reads both, and once it has read them it needs neither given."""
    opened = {remote.url: remote for remote in (_Mirror(tmp_path / name) for name in ("s", "a", "r"))}
    s, a, r = opened.values()
    store = _stores(tmp_path / "store-run", ("store",))
    _write(store / "samples" / "samples.json", "{}")
    _complete(store / "samples", "samples")
    push(store, s)
    first = tmp_path / "first-run"
    bring(first, a, bases=bases_of(a, [s.url], opened.__getitem__))
    _stores(first, ("measurement",))
    push(first, a, bases=bases_of(a, [], opened.__getitem__))
    assert set(_tree(tmp_path / "a")) == {".bases/ops/svpgs/s/run", "measurement.directories.json"} | {
        f"measurement/{name}" for name in _tree(first / "measurement")
    }
    # A base that names the run reading it is not read twice.
    s.write(study_run.base_reference(r.url), b"")
    bases = bases_of(r, [a.url], opened.__getitem__)
    assert bases == [a, s]
    third = tmp_path / "third-run"
    bring(third, r, bases=bases)
    assert _tree(third) == _tree(first)
    push(third, r, bases=bases)
    assert set(_tree(tmp_path / "r")) == {".bases/ops/svpgs/a/run", ".bases/ops/svpgs/s/run"}
    assert bases_of(r, [], opened.__getitem__) == [a, s]


def test_a_unit_made_again_replaces_its_copy_and_an_unchanged_one_is_not_sent(tmp_path: Path) -> None:
    run, mirror = tmp_path / "run", tmp_path / "mirror"
    first = _unit(run, MODEL).build
    _unit(run, STAGE0)
    push(run, DirectoryRemote(mirror))
    restored = tmp_path / "restored"
    bring(restored, DirectoryRemote(mirror))
    assert _tree(restored) == _tree(run) and json.loads((restored / "restart" / MODEL / RECORD).read_text())["build"] == first
    for disk in (run, restored):
        remote = _Recording(mirror)
        push(disk, remote)
        assert remote.sent == []
    # One of other inputs, as long as the first and with one file less: only what differs is sent, and nothing of the first is left.
    with Unit(run / "restart" / MODEL, facts({"inputs": "later"})).make() as folder:
        _write(folder / "ld" / "gram.f32", b"GRAM")
    remote = _Recording(mirror)
    push(run, remote)
    assert remote.sent == [f"restart/{MODEL}/ld/gram.f32"] and _tree(mirror) == _tree(run)
    # A disk that has the arm's folder goes on from its own.
    bring(restored, DirectoryRemote(mirror))
    assert _here(restored, MODEL) and not _here(restored, MODEL, "later")


def test_an_interrupted_or_damaged_mirrored_unit_is_never_brought_back_and_the_next_push_completes_it(tmp_path: Path) -> None:
    run, mirror = tmp_path / "run", tmp_path / "mirror"
    _unit(run, STAGE0)

    class Interrupted(DirectoryRemote):
        def upload_parts(self, path: Path, name: str) -> None:
            if name.endswith("statistics.npz"):
                raise ConnectionError("preempted")
            super().upload_parts(path, name)

    with pytest.raises(PushIncomplete, match=f"restart/{STAGE0}"):
        push(run, Interrupted(mirror))
    assert (mirror / "restart" / STAGE0 / "ld" / "gram.f32").is_file()
    bring(tmp_path / "first", DirectoryRemote(mirror))
    assert not _tree(tmp_path / "first" / "restart")
    push(run, DirectoryRemote(mirror))
    # Damaged after its record: a file at another size is no unit, and the next push sends it again.
    (mirror / "restart" / STAGE0 / "ld" / "gram.f32").write_bytes(b"short")
    bring(tmp_path / "second", DirectoryRemote(mirror))
    assert not _tree(tmp_path / "second" / "restart")
    push(run, DirectoryRemote(mirror))
    bring(tmp_path / "third", DirectoryRemote(mirror))
    assert _here(tmp_path / "third", STAGE0)


def test_a_unit_whose_upload_is_refused_holds_back_neither_the_finished_models_nor_the_steps(tmp_path: Path) -> None:
    run, mirror = _run(tmp_path / "run"), tmp_path / "mirror"
    sent: list[str] = []

    class Refusing(DirectoryRemote):
        def upload(self, path: Path, name: str) -> None:
            sent.append(name)
            if "/stage0/" in name:
                raise PermissionError("403 AccessDenied")
            super().upload(path, name)

    with pytest.raises(PushIncomplete) as refused:
        push(run, Refusing(mirror))
    assert refused.value.names == [f"restart/{STAGE0}"]
    # The finished model went first, and the steps and the fit's saved model after the refusal.
    assert sent.index(f"restart/{MODEL}/ld/gram.f32") < next(index for index, name in enumerate(sent) if "/stage0/" in name)
    assert (mirror / "restart" / MODEL / RECORD).is_file() and not (mirror / "restart" / STAGE0 / RECORD).exists()
    assert (mirror / "store" / COMPLETE_FILE).is_file()
    assert (mirror / "fit" / "models" / "snv_indel" / "asthma" / RECORD).is_file()
    push(run, DirectoryRemote(mirror))
    bring(tmp_path / "restored", DirectoryRemote(mirror))
    assert _here(tmp_path / "restored", STAGE0) and _here(tmp_path / "restored", MODEL)


def test_a_released_unit_leaves_the_mirror_and_never_another_arm_s(tmp_path: Path) -> None:
    """Two jobs that fit an arm each push to one run. What a fit released leaves its arm's copy, leftovers of a push that was
    cut off with it, and the other arm's stays, though this disk does not have it."""
    remote = DirectoryRemote(tmp_path / "mirror")
    snv, sv = tmp_path / "snv", tmp_path / "sv"
    _unit(sv, STAGE0)
    push(sv, remote, arms=["with_sv"])
    _unit(snv, "snv_indel/model0/stage0")
    push(snv, remote, arms=["snv_indel"])
    _write(tmp_path / "mirror" / "restart" / "snv_indel" / "model0" / "band" / "within.f32", b"half")
    job = tmp_path / "job"
    bring(job, remote, arms=["snv_indel"])
    assert _here(job, "snv_indel/model0/stage0") and not (job / "restart" / "with_sv").exists()
    _unit(job, "snv_indel/models/0")
    discard(job / "restart" / "snv_indel" / "model0")
    push(job, remote, arms=["snv_indel"])
    assert {name.rsplit("/", 1)[0] for name in remote.objects("") if name.endswith(RECORD)} == {"restart/snv_indel/models/0", f"restart/{STAGE0}"}
    assert not remote.objects("restart/snv_indel/model0/")
    # A unit released before it was ever pushed leaves nothing to remove, and one of an emptied arm goes.
    _unit(sv, "with_sv/model3/stage0")
    discard(sv / "restart" / "with_sv" / "model3")
    discard(sv / "restart" / "with_sv" / "model0")
    push(sv, remote, arms=["with_sv"])
    assert not remote.objects("restart/with_sv/")


def test_a_disk_whose_downloads_were_cut_off_removes_nothing_from_the_mirror(tmp_path: Path) -> None:
    run, mirror = tmp_path / "run", tmp_path / "mirror"
    _unit(run, STAGE0)
    _unit(run, MODEL)
    push(run, DirectoryRemote(mirror))
    pushed = _tree(mirror)

    class CutOff(DirectoryRemote):
        def download_range(self, name: str, *place) -> bool:
            if "/stage0/" in name:
                raise ConnectionError("cut off")
            return super().download_range(name, *place)

    disk = tmp_path / "disk"
    with pytest.raises(DownloadFailed, match="cut off"):
        bring(disk, CutOff(mirror))
    push(disk, DirectoryRemote(mirror))
    push(tmp_path / "new", DirectoryRemote(mirror))
    assert _tree(mirror) == pushed
    bring(disk, DirectoryRemote(mirror))
    assert _tree(disk) == _tree(run)


def test_a_unit_changed_on_the_mirror_while_it_is_downloaded_is_left_behind(tmp_path: Path, monkeypatch) -> None:
    mirror = tmp_path / "mirror"
    _unit(tmp_path / "origin", STAGE0)
    _unit(tmp_path / "origin", MODEL)
    push(tmp_path / "origin", DirectoryRemote(mirror))
    _unit(tmp_path / "origin", STAGE0, payload=b"GRAM")

    class Changing(DirectoryRemote):
        def download_range(self, name: str, *place) -> bool:
            if name == f"restart/{STAGE0}/ld/gram.f32":
                push(tmp_path / "origin", DirectoryRemote(mirror))
            return super().download_range(name, *place)

    # One worker: nothing else of the unit is read while it is replaced.
    monkeypatch.setattr(bucket.os, "sched_getaffinity", lambda _pid: {0})
    bring(tmp_path / "job", Changing(mirror))
    assert not (tmp_path / "job" / "restart" / STAGE0).exists() and _here(tmp_path / "job", MODEL)


def test_a_region_s_restart_units_mirror_in_its_directory(tmp_path: Path) -> None:
    remote = DirectoryRemote(tmp_path / "mirror")
    job, later = tmp_path / "job", tmp_path / "later"
    _unit(job / "regions" / "apoe", STAGE0)
    push(job, remote)
    assert f"regions/apoe/restart/{STAGE0}/{RECORD}" in remote.objects("")
    bring(later, remote)
    assert _here(later / "regions" / "apoe", STAGE0)
    discard(later / "regions" / "apoe" / "restart" / STAGE0)
    push(later, remote)
    assert not remote.objects("regions/apoe/restart/")


def test_a_direct_sv_chromosome_comes_only_with_its_rows(tmp_path: Path) -> None:
    step = tmp_path / "run" / "direct_sv"
    _write(step / KEY_FILE, "directkey")
    for chromosome in ("chr1", "chr2"):
        _write(step / "store" / "dosage" / "half0" / chromosome / "shard0", chromosome.encode())
        _write(step / "chromosomes" / f"{chromosome}.json", "{}")
    _write(step / "rows" / "chr1.npz", b"rows")
    remote = DirectoryRemote(tmp_path / "mirror")
    push(tmp_path / "run", remote)
    # chr2 has no rows: it is made again, never brought here half.
    bring(tmp_path / "restored", remote)
    restored = tmp_path / "restored" / "direct_sv"
    assert (restored / "rows" / "chr1.npz").read_bytes() == b"rows" and (restored / "chromosomes" / "chr1.json").is_file()
    assert not (restored / "chromosomes" / "chr2.json").exists() and not (restored / "store" / "dosage" / "half0" / "chr2").exists()


@pytest.mark.parametrize("key", ["old", "new"])
def test_a_step_made_again_while_it_is_pushed_is_never_mirrored_short(tmp_path: Path, key: str) -> None:
    """The step is replaced, by one with a file more, while the push lists what the mirror holds. The new record must not
    vouch there for the old step's files. The next push sends the new step whole, or stops where it has another key."""
    run, mirror = tmp_path / "run", tmp_path / "mirror"
    _write(run / "report" / "a.tsv", "old")
    _complete(run / "report", "old")

    class Replacing(DirectoryRemote):
        def objects(self, prefix: str) -> dict[str, bucket.Object]:
            if prefix == "report/":
                _write(run / "report" / "b.tsv", "new")
                _write(run / "report" / KEY_FILE, key)
                _write(run / "report" / COMPLETE_FILE, json.dumps({"key": key, "finished": "later"}))
            return super().objects(prefix)

    push(run, Replacing(mirror))
    assert not (mirror / "report" / COMPLETE_FILE).exists()
    if key == "new":
        with pytest.raises(PushIncomplete, match="under the key old"):
            push(run, DirectoryRemote(mirror))
        assert not (mirror / "report" / COMPLETE_FILE).exists()
    else:
        push(run, DirectoryRemote(mirror))
        assert _tree(mirror / "report") == _tree(run / "report")


@pytest.mark.parametrize("made_again", [False, True])
@pytest.mark.parametrize("lost_there", [False, True])
def test_a_push_from_a_disk_that_holds_a_finished_step_only_in_part_takes_nothing_from_the_mirror(tmp_path: Path, made_again: bool, lost_there: bool) -> None:
    """Also where the mirror lacks a file of it that is still here, which is sent, and wherever a push before was cut off."""
    run, whole = _run(tmp_path / "run"), tmp_path / "whole"
    _write(run / "store" / "groups.npy", b"groups")
    push(run, DirectoryRemote(whole))
    pushed = _tree(whole)
    shutil.rmtree(run / "store" / "store")
    if made_again:
        _write(run / "store" / COMPLETE_FILE, '{"key": "b", "finished": "later"}')
    if lost_there:
        (whole / "store" / "groups.npy").unlink()

    class CutOff(DirectoryRemote):
        """Loses its connection after ``left`` changes."""

        left = 0

        def _change(self) -> None:
            if CutOff.left == 0:
                raise ConnectionError("cut off")
            CutOff.left -= 1

        def upload(self, path: Path, name: str) -> None:
            self._change()
            super().upload(path, name)

        def write(self, name: str, content: bytes) -> None:
            self._change()
            super().write(name, content)

        def delete(self, names: Iterable[str]) -> None:
            self._change()
            super().delete(names)

    for changes in itertools.count():
        mirror, CutOff.left, ended = tmp_path / f"mirror{changes}", changes, True
        shutil.copytree(whole, mirror)
        try:
            push(run, CutOff(mirror))
        except (PushIncomplete, ConnectionError):
            ended = False
        push(run, DirectoryRemote(mirror))
        assert _tree(mirror) == pushed
        if ended:
            break
    assert changes


@pytest.mark.parametrize("finished_there", [True, False])
@pytest.mark.parametrize("left", [(COMPLETE_FILE,), (COMPLETE_FILE, KEY_FILE)])
def test_a_disk_that_holds_only_a_step_s_record_changes_nothing_on_the_mirror(tmp_path: Path, left: tuple[str, ...], finished_there: bool) -> None:
    run, mirror = _run(tmp_path / "run"), tmp_path / "mirror"
    push(run, DirectoryRemote(mirror))
    kept = {name: (run / "store" / name).read_text() for name in left}
    shutil.rmtree(run / "store")
    for name, content in kept.items():
        _write(run / "store" / name, content)
    if not finished_there:
        (mirror / "store" / COMPLETE_FILE).unlink()
    held = _tree(mirror)
    push(run, DirectoryRemote(mirror))
    assert _tree(mirror) == held


def test_a_finished_step_of_another_key_is_replaced_only_where_the_driver_set_it_aside(tmp_path: Path) -> None:
    """A disk that never held the mirror's finished store makes one under another key, as a job of other code would: its push stops, whether
    the new store is begun or finished, and nothing there is removed."""
    mirror, other = tmp_path / "mirror", tmp_path / "other"
    remote = DirectoryRemote(mirror)
    push(_run(tmp_path / "run"), remote)
    pushed = _tree(mirror)
    _write(other / "store" / KEY_FILE, "newstore")
    for finished in (False, True):
        if finished:
            _write(other / "store" / "store" / "chunk" / "0", b"new")
            _complete(other / "store", "newstore")
        with pytest.raises(PushIncomplete, match="the mirror holds store under the key b, not this job's newstore"):
            push(other, remote)
        assert _tree(mirror) == pushed
    supersede(remote, "store", "b")
    push(other, remote)
    assert _tree(mirror / "store") == _tree(other / "store")
    assert _tree(mirror / superseded("store", "b")) == {name.removeprefix("store/"): content for name, content in pushed.items() if name.startswith("store/")}


def test_a_finished_step_s_key_on_the_mirror_is_its_record_s(tmp_path: Path) -> None:
    """A store that was given today's key has it in its record alone: neither its own push nor a step begun under that key removes it."""
    run, mirror, begun = _run(tmp_path / "run"), tmp_path / "mirror", tmp_path / "begun"
    remote = DirectoryRemote(mirror)
    push(run, remote)
    for root in (run, mirror):
        _write(root / "store" / COMPLETE_FILE, '{"key": "today"}')
    pushed = _tree(mirror)
    push(run, remote)
    _write(begun / "store" / KEY_FILE, "today")
    push(begun, remote)
    assert _tree(mirror) == pushed


def test_a_step_that_is_set_aside_in_the_mirror_is_whole_under_one_of_its_names_wherever_that_is_cut_off(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _write(run / "cohort" / "rows.npy", b"rows")
    _complete(run / "cohort", "old")
    (run / "cohort" / "empty").mkdir()
    push(run, DirectoryRemote(tmp_path / "whole"))
    whole = {name.removeprefix("cohort"): (tmp_path / "whole" / name).read_bytes() for name in DirectoryRemote(tmp_path / "whole").objects("cohort")}

    class Cut(DirectoryRemote):
        left = 0

        def copy(self, name: str, generation: int, to: str) -> None:
            self._spend()
            super().copy(name, generation, to)

        def remove(self, name: str, generation: int) -> None:
            self._spend()
            super().remove(name, generation)

        def _spend(self) -> None:
            if Cut.left == 0:
                raise ConnectionError("cut off")
            Cut.left -= 1

    aside, steps = superseded("cohort", "old"), 2 * len(whole)
    for before in range(steps + 1):
        mirror = tmp_path / f"mirror{before}"
        shutil.copytree(tmp_path / "whole", mirror)
        for Cut.left in (before, steps):
            with contextlib.suppress(ConnectionError):
                supersede(Cut(mirror), "cohort", "old")
            held = {name: (mirror / name).read_bytes() for name in DirectoryRemote(mirror).objects("")}
            assert {f"{aside}{name}": content for name, content in whole.items()}.items() <= held.items() or (
                {f"cohort{name}": content for name, content in whole.items()}.items() <= held.items())
            assert key_at(DirectoryRemote(mirror), "cohort") == "old" or not DirectoryRemote(mirror).objects("cohort/")
        assert key_at(DirectoryRemote(mirror), "cohort") is None


def test_two_jobs_that_set_a_step_aside_at_once_leave_the_new_one_whole_and_the_old_one_kept(tmp_path: Path, monkeypatch) -> None:
    """The slower job still copies or removes what it listed when the faster one has made the step again and sent it."""
    monkeypatch.setattr("all_of_us.mirror.cpus", lambda: 1)  # one object after another, so that each order is met
    old, new = tmp_path / "old", tmp_path / "new"
    for run, key in ((old, "old"), (new, "new")):
        _complete(run / "cohort", key)
        _write(run / "cohort" / "rows.npy", f"rows of {key}")
        (run / "cohort" / "empty").mkdir()
    before = _tree(old / "cohort")

    def faster(mirror: Path) -> None:
        supersede(DirectoryRemote(mirror), "cohort", "old")
        push(new, DirectoryRemote(mirror))

    class Overtaken(DirectoryRemote):
        waits = 0

        def _meanwhile(self) -> None:
            if Overtaken.waits == 0:
                faster(self._root)
            Overtaken.waits -= 1

        def objects(self, prefix: str) -> dict[str, bucket.Object]:
            found = super().objects(prefix)
            self._meanwhile()
            return found

        def copy(self, name: str, generation: int, to: str) -> None:
            self._meanwhile()
            super().copy(name, generation, to)

        def remove(self, name: str, generation: int) -> None:
            self._meanwhile()
            super().remove(name, generation)

    objects = len(before) + 1  # the step's list of directories is one more
    for waits in range(2 + 2 * objects):
        mirror = tmp_path / f"mirror{waits}"
        push(old, DirectoryRemote(mirror))
        Overtaken.waits = waits
        supersede(Overtaken(mirror), "cohort", "old")
        assert Overtaken.waits < 0
        assert _tree(mirror / "cohort") == _tree(new / "cohort") and (mirror / "cohort.directories.json").read_bytes() == b'["empty"]'
        assert _tree(mirror / superseded("cohort", "old")) == before


def test_a_step_whose_renaming_was_cut_off_offers_no_chromosome_that_lacks_a_file(tmp_path: Path, monkeypatch) -> None:
    run = tmp_path / "run"
    chromosomes = {f"chr{number}": (f"rows/chr{number}.npz", f"store/dosage/half0/chr{number}/c") for number in (1, 2)}
    for chromosome, names in chromosomes.items():
        for name in (*names, f"chromosomes/{chromosome}.json"):
            _write(run / "direct_sv" / name, name)
    _complete(run / "direct_sv", "old")
    monkeypatch.setattr(bucket.os, "sched_getaffinity", lambda _pid: {0})

    class CutOff(DirectoryRemote):
        removals = 0

        def remove(self, name: str, generation: int) -> None:
            if CutOff.removals == 0:
                raise ConnectionError("cut off")
            CutOff.removals -= 1
            super().remove(name, generation)

    found = []
    for removals in range(9):
        mirror, here = DirectoryRemote(tmp_path / f"mirror{removals}"), tmp_path / f"disk{removals}" / "direct_sv"
        push(run, mirror)
        CutOff.removals = removals
        with pytest.raises(ConnectionError):
            supersede(CutOff(tmp_path / f"mirror{removals}"), "direct_sv", "old")
        _write(here / KEY_FILE, "old")
        fetch_units(mirror, here, "old", ())
        came = [chromosome for chromosome in chromosomes if (here / "chromosomes" / f"{chromosome}.json").is_file()]
        assert all((here / name).read_text() == name for chromosome in came for name in chromosomes[chromosome])
        found.append(len(came))
        supersede(mirror, "direct_sv", "old")
        assert not mirror.objects("direct_sv/") and _tree(tmp_path / f"mirror{removals}" / superseded("direct_sv", "old")) == _tree(run / "direct_sv")
    assert found == [2, 2, 1] + [0] * 6


def test_a_finished_step_kept_aside_is_not_mixed_with_a_later_making_of_it_under_the_same_key(tmp_path: Path) -> None:
    run, mirror = tmp_path / "run", DirectoryRemote(tmp_path / "mirror")
    _complete(run / "cohort", "old")
    _write(run / "cohort" / "rows.npy", b"finished")
    push(run, mirror)
    supersede(mirror, "cohort", "old")
    kept = _tree(tmp_path / "mirror")
    for name, content in (("cohort/_KEY", b"old"), ("cohort/rows.npy", b"begun again")):
        mirror.write(name, content)
    supersede(mirror, "cohort", "old")
    assert _tree(tmp_path / "mirror") == kept


@pytest.mark.parametrize("step, made", [("cohort", "a finished step"), ("direct_sv", "a begun step's chromosome")])
def test_a_push_that_another_job_s_step_overtakes_writes_no_record_over_it(tmp_path: Path, step: str, made: str) -> None:
    run = tmp_path / "run"
    if step == "cohort":
        _complete(run / step, "old")
        _write(run / step / "rows.npy", b"rows")
    else:
        _write(run / step / KEY_FILE, "old")
        for name in ("rows/chr1.npz", "chromosomes/chr1.json"):
            _write(run / step / name, b"{}")

    class Overtaken(DirectoryRemote):
        def upload(self, path: Path, name: str) -> None:
            super().upload(path, name)
            if path.name in ("rows.npy", "chr1.npz"):
                self.delete(self.objects(f"{step}/"))
                self.write(f"{step}/{KEY_FILE}", b"new")

    # Set aside, and not begun again yet: no record is written either.
    class SetAside(DirectoryRemote):
        def upload(self, path: Path, name: str) -> None:
            super().upload(path, name)
            if path.name in ("rows.npy", "chr1.npz"):
                self.delete(self.objects(f"{step}/"))

    with pytest.raises(PushIncomplete, match="under no key"):
        push(run, SetAside(tmp_path / "gone"))
    assert not _tree(tmp_path / "gone" / step)
    with pytest.raises(PushIncomplete, match="another job makes this run"):
        push(run, Overtaken(tmp_path / "mirror"))
    assert _tree(tmp_path / "mirror" / step) == {KEY_FILE: b"new"}, made


def test_a_step_whose_record_was_given_another_key_is_sent_under_that_one(tmp_path: Path) -> None:
    """The record says a finished step's key, whatever the file of the key it was begun under says, here and there."""
    run, mirror = tmp_path / "run", DirectoryRemote(tmp_path / "mirror")
    _complete(run / "samples", "old")
    _write(run / "samples" / "samples.json", "{}")
    push(run, mirror)
    for root in (run, tmp_path / "mirror"):
        _write(root / "samples" / COMPLETE_FILE, json.dumps({"key": "new"}))
    mirror.delete(["samples/samples.json"])
    push(run, mirror)
    assert (tmp_path / "mirror/samples/samples.json").read_text() == "{}" and key_at(mirror, "samples") == "new"
    empty = DirectoryRemote(tmp_path / "empty")
    push(run, empty)
    assert key_at(empty, "samples") == "new" and empty.read(f"samples/{KEY_FILE}") == b"new"


def test_a_step_set_aside_on_this_disk_while_it_is_pushed_is_not_recorded_on_the_mirror(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _complete(run / "cohort", "old")
    _write(run / "cohort" / "rows.npy", b"rows")

    class SetAside(DirectoryRemote):
        def upload(self, path: Path, name: str) -> None:
            super().upload(path, name)
            if path.name == "rows.npy":
                os.rename(run / "cohort", run / superseded("cohort", "old"))

    push(run, SetAside(tmp_path / "mirror"))
    assert COMPLETE_FILE not in _tree(tmp_path / "mirror" / "cohort")


def test_an_object_in_a_bucket_is_copied_and_removed_only_at_its_generation() -> None:
    storage = pytest.importorskip("google.cloud.storage")
    from google.api_core.exceptions import NotFound, PreconditionFailed

    remote = GcsRemote.__new__(GcsRemote)
    remote._bucket, remote._root, remote._url = create_autospec(storage.Bucket, instance=True), "svpgs/run/", "gs://bucket/svpgs/run"
    for gone in (None, NotFound("gone"), PreconditionFailed("written again")):
        remote._bucket.delete_blob.side_effect = gone
        remote.remove("cohort/a", 7)
        assert remote._bucket.delete_blob.call_args == call("svpgs/run/cohort/a", if_generation_match=7)
    for gone in (None, NotFound("gone")):
        remote._bucket.copy_blob.side_effect = gone
        remote.copy("cohort/a", 7, "kept/a")
        (_blob, bucket_to, name), options = remote._bucket.copy_blob.call_args
        assert (bucket_to, name, options["source_generation"]) == (remote._bucket, "svpgs/run/kept/a", 7)


def test_a_step_made_again_under_its_own_key_keeps_its_mirrored_copy(tmp_path: Path) -> None:
    run, mirror = _run(tmp_path / "run"), tmp_path / "mirror"
    remote = DirectoryRemote(mirror)
    push(run, remote)
    pushed = (mirror / "samples" / COMPLETE_FILE).read_bytes()
    # A disk without it made the step again: the same key, another finishing time.
    _write(run / "samples" / COMPLETE_FILE, '{"key": "a", "finished": "later"}')
    push(run, remote)
    assert (mirror / "samples" / COMPLETE_FILE).read_bytes() == pushed
    # A begun step of the completed one's own key leaves the mirrored step.
    other = tmp_path / "other"
    _write(other / "store" / KEY_FILE, "b")
    push(other, remote)
    assert (mirror / "store" / COMPLETE_FILE).is_file()


def test_a_gcs_restart_file_is_sent_in_parallel_parts_composed_into_one_object(tmp_path: Path, monkeypatch) -> None:
    transfer_manager = pytest.importorskip("google.cloud.storage.transfer_manager")
    objects: dict[str, bytes] = {}
    deleted: list[str] = []

    class Blob:
        def __init__(self, name: str) -> None:
            self.name = name

        def upload_from_file(self, stream, size: int, retry=None) -> None:
            # as the resumable upload: from the stream's beginning, which a retry seeks back to
            assert stream.tell() == 0
            stream.read(1)
            stream.seek(0)
            objects[self.name] = stream.read(size)
            assert stream.read(1) == b"" and stream.tell() == size

        def compose(self, sources) -> None:
            objects[self.name] = b"".join(objects[source.name] for source in sources)

    class Bucket:
        def blob(self, name: str) -> Blob:
            return Blob(name)

        def delete_blobs(self, blobs, on_error=None) -> None:
            for blob in blobs:
                deleted.append(blob.name)
                del objects[blob.name]

    class Pool:
        """The upload processes, run in this one."""

        def __init__(self, **options) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *raised) -> bool:
            return False

        def map(self, function, *iterables):
            return map(function, *iterables)

    monkeypatch.setattr(transfer_manager, "TM_DEFAULT_CHUNK_SIZE", 2)
    remote = GcsRemote.__new__(GcsRemote)
    remote._bucket, remote._root, remote._url = Bucket(), "svpgs/run/", "gs://bucket/svpgs/run"
    monkeypatch.setattr(bucket, "ProcessPoolExecutor", Pool)
    whole: list[str] = []
    monkeypatch.setattr(remote, "upload", lambda path, name: whole.append(name))
    tiny = _write(tmp_path / "tiny", bytes(2))
    small = _write(tmp_path / "small", bytes(range(7)))
    large = _write(tmp_path / "large", bytes(range(256)) * 3)
    for path in (tiny, small, large):
        remote.upload_parts(path, f"restart/snv_indel/stage0/key/{path.name}")
    # A file within one part is sent whole; a larger one is its bytes, composed from its parts, which are deleted.
    assert whole == ["restart/snv_indel/stage0/key/tiny"]
    prefix = "svpgs/run/restart/snv_indel/stage0/key/"
    assert objects == {prefix + "small": small.read_bytes(), prefix + "large": large.read_bytes()}
    assert all(name.startswith(f"svpgs/run/{bucket.COMPOSING}/restart/") for name in deleted)
    # Parts of at least the default chunk, and no more than compose takes: 4 of 7 bytes, 32 of 768.
    assert sum(name.split("/")[-1].startswith("small.part") for name in deleted) == 4
    assert sum(name.split("/")[-1].startswith("large.part") for name in deleted) == bucket.COMPOSE_SOURCES


def _saved(journal: Path, number: int) -> None:
    """The save ``number`` of a fit under way (``fit_journal``), and the value that it names; what the one before needed goes."""
    named = [f"held{number}", f"course{number}"]
    for name in named:
        with Unit(journal / name, facts({"inputs": "inputs"})).make() as folder:
            _write(folder / "arrays.bin", f"{name} of {journal.name}")
    for place in journal.iterdir():
        if place.name not in named:
            discard(place)


def _under_way(run: Path, model: int) -> Path:
    return run / "restart" / "with_sv" / "model0" / UNDER_WAY / str(model)


def test_fits_that_are_saved_during_every_push_each_have_their_newest_save_on_the_mirror_and_no_older_one(tmp_path: Path) -> None:
    """And what was released besides goes too, though something moves all the time."""
    run, mirror, numbers = tmp_path / "run", tmp_path / "mirror", itertools.count(1)
    fits = [_under_way(run, model) for model in range(3)]
    for fit in fits:
        _saved(fit, next(numbers))
    _unit(run, STAGE0)
    push(run, DirectoryRemote(mirror))
    discard(run / "restart" / STAGE0)
    for fit in fits:
        _saved(fit, next(numbers))

    class Saving(DirectoryRemote):
        def upload(self, path: Path, name: str) -> None:
            super().upload(path, name)
            for fit in fits:
                if "/course" in name and fit not in path.parents:
                    _saved(fit, next(numbers))

    push(run, Saving(mirror))
    assert not (mirror / "restart" / STAGE0).exists()
    bring(tmp_path / "again", DirectoryRemote(mirror))
    # Each one's newest when its turn came.
    came = [sorted(place.name for place in _under_way(tmp_path / "again", model).iterdir()) for model in range(3)]
    assert came == [["course4", "held4"], ["course7", "held7"], ["course10", "held10"]]
    assert _tree(_under_way(tmp_path / "again", 2)) == _tree(fits[2])


def test_a_save_that_the_next_one_overtakes_leaves_the_one_before_on_the_mirror(tmp_path: Path) -> None:
    run, mirror = tmp_path / "run", tmp_path / "mirror"
    fit = _under_way(run, 0)
    _saved(fit, 1)
    push(run, DirectoryRemote(mirror))
    first = _tree(fit)
    _saved(fit, 2)

    class Overtaken(DirectoryRemote):
        def upload(self, path: Path, name: str) -> None:
            if "/course" in name:
                _saved(fit, 3)
            super().upload(path, name)

    push(run, Overtaken(mirror))
    bring(tmp_path / "between", DirectoryRemote(mirror))
    assert first.items() <= _tree(_under_way(tmp_path / "between", 0)).items()
    push(run, DirectoryRemote(mirror))
    bring(tmp_path / "after", DirectoryRemote(mirror))
    assert _tree(_under_way(tmp_path / "after", 0)) == _tree(fit)


def test_a_released_unit_stays_on_the_mirror_while_what_replaced_it_moves_during_the_push(tmp_path: Path) -> None:
    """The fit ends while its last push runs: its finished model leaves the restart folder before it is sent. That push removes
    nothing, and the next one sends the step's record and removes what was released."""
    run, mirror = tmp_path / "run", tmp_path / "mirror"
    _unit(run, STAGE0)
    push(run, DirectoryRemote(mirror))
    _unit(run, MODEL)
    discard(run / "restart" / STAGE0)
    _write(run / "fit" / KEY_FILE, "fitkey")
    _model(run, "with_sv")

    class Ending(DirectoryRemote):
        def upload(self, path: Path, name: str) -> None:
            if name.startswith(f"restart/{MODEL}/"):
                discard(run / "restart" / MODEL)
            elif name.startswith("fit/models/"):
                _complete(run / "fit", "fitkey")
            super().upload(path, name)

    push(run, Ending(mirror))
    bring(tmp_path / "between", DirectoryRemote(mirror))
    assert _here(tmp_path / "between", STAGE0) and not (tmp_path / "between" / "fit" / COMPLETE_FILE).exists()
    push(run, DirectoryRemote(mirror))
    assert (mirror / "fit" / COMPLETE_FILE).is_file() and not DirectoryRemote(mirror).objects("restart/")


@pytest.mark.parametrize("refused", [f"restart/{MODEL}/", "fit/models/"])
def test_a_released_unit_stays_on_the_mirror_while_anything_else_is_not_pushed(tmp_path: Path, refused: str) -> None:
    """A group's Stage 0 is released once its models are kept, and an arm's models once each trait's is saved in the fit step: while
    what replaced a unit is refused, the mirror keeps the unit."""
    run, mirror = tmp_path / "run", tmp_path / "mirror"
    _unit(run, STAGE0)
    push(run, DirectoryRemote(mirror))
    _unit(run, MODEL)
    _write(run / "fit" / KEY_FILE, "fitkey")
    _model(run, "with_sv")
    discard(run / "restart" / STAGE0)

    class Refusing(DirectoryRemote):
        def upload(self, path: Path, name: str) -> None:
            if name.startswith(refused):
                raise PermissionError("403 Forbidden")
            super().upload(path, name)

    with pytest.raises(PushIncomplete, match="403 Forbidden"):
        push(run, Refusing(mirror))
    bring(tmp_path / "between", DirectoryRemote(mirror))
    assert _here(tmp_path / "between", STAGE0)
    push(run, DirectoryRemote(mirror))
    assert not (mirror / "restart" / STAGE0).exists() and (mirror / "restart" / MODEL / RECORD).is_file()
