from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import multiprocessing
import pickle
import shutil
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, create_autospec

import numpy as np
import pytest

from all_of_us import bucket, run as study_run
from all_of_us.bucket import DownloadFailed, GcsRemote
from all_of_us.mirror import PushIncomplete, push, supersede
from all_of_us.run import COMPLETE_FILE, KEY_FILE, key_at, superseded
from sv_pgs.finished import RECORD, UNDER_WAY, Unit, discard, facts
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
    """The unit restart/``name`` (``sv_pgs.finished``) made from ``inputs``."""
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


def _stores(root: Path, steps: tuple[str, ...]) -> Path:
    """A run directory whose completed steps ``steps`` each hold a store payload, as the store, measurement and
    direct_sv steps do."""
    for position, step in enumerate(steps):
        _write(root / step / "store" / "chunk" / "0", bytes([position]) * 16)
        (root / step / "store" / "loci").mkdir()
        _write(root / step / "summary.json", "{}")
        _complete(root / step, step)
    return root


"""What a worker process opens at each mirror URL, in place of the bucket."""


def _pieced_run(root: Path) -> Path:
    """A run whose store holds two files larger than a 100-byte piece and one smaller, each of distinct bytes."""
    rng = np.random.default_rng(5)
    for chromosome, size in (("chr1", 350), ("chr2", 1000), ("chr22", 60)):
        _write(root / "store" / "store" / "dosage" / "half0" / chromosome / "c" / "0" / "0", rng.integers(0, 256, size, dtype=np.uint8).tobytes())
    _complete(root / "store", "b")
    return root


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


def test_a_machine_that_ends_in_seconds_sends_what_its_fit_has_saved_and_nothing_that_could_keep_it_waiting(tmp_path: Path) -> None:
    run, mirror = tmp_path / "run", tmp_path / "mirror"
    _write(run / "fit" / KEY_FILE, "fitkey")
    _unit(run, STAGE0)
    _unit(run, MODEL)
    _saved(_under_way(run, 0), 1)
    push(run, DirectoryRemote(mirror), ending=True)
    sent = {path.relative_to(mirror).as_posix() for path in mirror.rglob("*") if path.is_file()}
    own = _under_way(run, 0).relative_to(run).as_posix()
    assert {f"restart/{MODEL}/{RECORD}", f"{own}/course1/{RECORD}", f"{own}/held1/{RECORD}"} <= sent
    assert not [name for name in sent if not name.startswith((f"restart/{MODEL}/", f"{own}/"))]
    push(run, DirectoryRemote(mirror))
    assert (mirror / "restart" / STAGE0 / RECORD).is_file() and (mirror / "fit" / KEY_FILE).is_file()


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
