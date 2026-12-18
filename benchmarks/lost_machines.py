"""A whole study on machines that are taken away again and again: does it end, with the same result, and what does each loss cost?

    python -m benchmarks.lost_machines STUDY [--kills 30] [--seed 1] [--saves 20]
    python -m benchmarks.lost_machines STUDY --restarts 2

STUDY is a made-up study (``benchmarks.rehearsal study``). It is run on one machine that nobody disturbs, then a second time from the
start on machines that die: each has an empty disk, brings what it needs from the run's mirror, and sends what is new there every few
seconds while the driver works, as ``launcher/workspace/run_step.sh`` does. A machine dies by SIGKILL of all its processes at a random
moment of a chosen step, some of them while a fit's save or a push is being written, some after the notice that Google gives, some while a
finished fit clears up behind itself, and its disk is never read again by a later one. The mirror is a public stand-in for Cloud Storage in this computer's memory, which the
pipeline's own client talks to.

``losses.tsv`` has a row for each machine that died: what it was at, how long it had lived, and the work that was lost, the seconds since the
newest finished piece that was whole on the mirror was made. ``results.tsv`` compares each step's files with those of the undisturbed run. The
fits of a small study last minutes, so a fit saves every ``--saves`` seconds here instead of ``fit_journal.EVERY``; at full size the
same loss is that interval, the push and the way back.

With ``--restarts`` a machine is taken away once a save of its fit and its packed genotypes are on the mirror; until they are,
its fit is made to wait. ``restarts.tsv`` then says how long a machine after it takes from its start to the fit's first new answer: so many times with what lies there, and so many without the genotypes
and the digests of the store's codes, as it was before those were kept. ``saved.tsv`` has what lay on the mirror for the fit at each of these ends. One more machine
then goes on to the end of the study, and ``results.tsv`` compares it with one that nobody disturbs."""

from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

import numpy as np

from all_of_us.bucket import GcsRemote, download
from all_of_us.run import BATCHES, COMPLETE_FILE, DIGESTS, KEY_FILE, RESTART_DIRECTORY, RESTORING, STEP_NAMES
from benchmarks.compare_commits import family
from benchmarks.fetch import File, fetched
from benchmarks.rehearsal import WORKSPACE, database, free_port
from launcher.workspace.round import SAVED
from sv_pgs.finished import RECORD, RESTORED_DIGESTS, UNDER_WAY
from sv_pgs.fit_journal import AHEAD

STAND_IN = File(
    "https://github.com/fsouza/fake-gcs-server/releases/download/v1.56.1/fake-gcs-server_1.56.1_Linux_amd64.tar.gz", "v1.56.1", 10_891_665,
    "0f2f9f6884417acd5cc27126a9aa237ccc627372a4aa5008b399641de6db9469",
)
KILLS = {"samples": 1, "store": 3, "phenotypes": 2, "cohort": 1, "measurement": 1, "direct_sv": 2, "fit": 14, "score": 2, "report": 1, "effects": 2, "export": 1}
"""How many machines die in each step, in proportion where ``--kills`` asks for another number."""
WAYS = {
    "store": ("in a batch", "in a push", "at any moment"), "measurement": ("in a fetch",), "direct_sv": ("in a fetch", "at any moment"),
    "fit": ("with a full disk", "in the copy", "after the copy", "at any moment", "in a save", "in a push", "after a notice", "at any moment", "in a save", "in a push", "after a notice", "at any moment",
            "in the clean-up", "after the clean-up"),
}
"""How the machines of a step die, one way after another; in every other step it is at any moment. "The copy" is that of the fit's packed genotypes. "The
clean-up" is what a fit removes once all models of an arm are saved: its scratch, and with the last arm all that a stopped fit goes on from."""
STAYS = "the fit stays here"
"""What a driver says that waits for its machine's end."""
TRICKS = {
    "in the clean-up": "from all_of_us import fit; fit.remove_own = stays",
    "after the clean-up": "from all_of_us import pipeline; made = pipeline.sync; pipeline.sync = lambda place: (stays if place.name == 'fit' else made)(place)",
    "with a full disk": "import errno; shared_codes._bytes_of = lambda part: (_ for _ in ()).throw(OSError(errno.ENOSPC, 'No space left on device'))",
    "in the copy": "shared_codes._SETTLED = 512",
}
"""What a driver is given so that it can die in such a way: a disk that is full as soon as the copy is begun, a copy that waits for the disk after every
few bytes, since that of a small study is written in no time, or a fit that stays where it begins to clear up, or where it has and isn't yet recorded as finished."""
PUSH_SECONDS = 5.0
"""From the end of a push to the next."""
NOTICE_SECONDS = 25.0
"""What a machine still has after Google's notice (``NOTICE_SECONDS`` of run_step.sh)."""
DRIVER = f'''
import sys, time
from sv_pgs import fit_journal, shared_codes
fit_journal.EVERY = float(sys.argv.pop(1))
def stays(*_own):
    print("{STAYS}", file=sys.stderr, flush=True)
    time.sleep(1e6)
{{}}
if __name__ == "__main__":
    from all_of_us.cli import main
    sys.exit(main())
'''
CHANGES = ("build", "finished", "seconds", "wall_seconds")
"""What a record says of its own making, which no two runs have in common."""


def kill(*processes: subprocess.Popen | None) -> None:
    """End all of the processes and what they started, as a machine that is gone does."""
    # Twice: one can have been about to start another.
    for pause in (0.1, 0.0):
        for folder in [folder for process in processes if process is not None and process.poll() is None for folder in family(process.pid)]:
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(folder.name), signal.SIGKILL)
        time.sleep(pause)


def stand_in(folder: Path) -> subprocess.Popen:
    """The stand-in for Cloud Storage, with one empty bucket, which this process and those it starts then ask."""
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fetched(STAND_IN, folder)) as archive:
        archive.extract("fake-gcs-server", folder, filter="data")
    address = f"http://localhost:{(port := free_port())}"
    server = subprocess.Popen([folder / "fake-gcs-server", "-backend", "memory", "-scheme", "http", "-host", "127.0.0.1", "-port", str(port), "-external-url", address, "-log-level", "warn"],
                              stdout=(folder / "server.log").open("w"), stderr=subprocess.STDOUT)
    os.environ.update(WORKSPACE, STORAGE_EMULATOR_HOST=address, NO_PROXY=f"localhost,127.0.0.1,{os.environ.get('NO_PROXY', '')}")
    from google.cloud import storage

    for _attempt in range(50):
        with contextlib.suppress(OSError):
            storage.Client(project="rehearsal").create_bucket("rehearsal")
            return server
        time.sleep(0.2)
    raise RuntimeError(f"the stand-in for Cloud Storage does not answer: {(folder / 'server.log').read_text()[-500:]}")


@dataclass(frozen=True)
class End:
    """How a machine is to die: at this ``step``, in this way, so many seconds after the step began."""

    step: str
    way: str
    after: float


class Machine:
    """A driver with a push beside it, on a disk of their own."""

    def __init__(self, study: Path, name: str, mirror: str, saves: float, environment: dict[str, str], trick: str = "") -> None:
        self.disk, self.name, self.mirror = study / "run", name, GcsRemote(mirror)
        self.before = set(self.mirror.objects(""))
        self._run = ["--config", str(study / "run_config.json"), "--mirror", mirror]
        self._environment = environment | {RESTORED_DIGESTS: str(study / "digests" / name)}
        self._log = (study / f"{name}.log").open("w")
        self._gone, self._turn = threading.Event(), threading.Lock()
        self._pause, self._ending = PUSH_SECONDS, list[str]()
        self.pushed: Counter[int] = Counter()
        self._push_seconds, self._push_began, self._sending = 3.0, 0.0, None
        # When each finished piece on this disk was made, by its record's name; a newer save removes the one before it.
        self._made: dict[str, float] = {}
        self.began = time.time()
        self.driver = subprocess.Popen([sys.executable, "-c", DRIVER.format(trick), str(saves), "workspace-run", *self._run], env=self._environment, stderr=self._log, stdout=self._log, start_new_session=True)
        self._pusher = threading.Thread(target=self._keep_pushing, daemon=True)
        self._pusher.start()
        threading.Thread(target=self._keep_noting, daemon=True).start()

    def _keep_pushing(self) -> None:
        while not self._gone.wait(self._pause):
            self.push()

    def _keep_noting(self) -> None:
        while not self._gone.wait(0.2):
            self._note()

    def _note(self) -> None:
        for place, _folders, files in os.walk(self.disk):
            for file in files:
                path = Path(place, file)
                if SAVED.search(name := path.relative_to(self.disk).as_posix()):
                    with contextlib.suppress(FileNotFoundError):
                        self._made[name] = path.stat().st_mtime

    def push(self) -> int:
        with self._turn:
            if self._gone.is_set() or not self.disk.is_dir():
                return 0
            self._push_began = time.time()
            self._sending = subprocess.Popen([Path(sys.executable).with_name("all-of-us"), "push", *self._run, *self._ending], env=self._environment, stderr=self._log, stdout=self._log, start_new_session=True)
            status = self._sending.wait()
            self._push_seconds = time.time() - self._push_began
            self.pushed[status] += 1
            return status

    def at(self) -> str:
        """The step under way."""
        begun = [step for step in STEP_NAMES if (self.disk / step / KEY_FILE).is_file() and not (self.disk / step / COMPLETE_FILE).is_file()]
        return begun[-1] if begun else "between steps"

    def _until(self, ready: Callable[[], bool], pause: float = 0.004) -> bool:
        """Whether ``ready`` came true before the driver ended."""
        while self.driver.poll() is None:
            if ready():
                return True
            time.sleep(pause)
        return False

    def _saving(self) -> bool:
        return any(folder.startswith((".course", ".held")) for _place, folders, _files in os.walk(self.disk / RESTART_DIRECTORY) for folder in folders)

    def _copying(self) -> bool:
        return any((self.disk / RESTART_DIRECTORY).glob("*/model*/.genotypes.*"))

    def sent(self, what: str) -> bool:
        """Whether a restart unit whose name ends so, in the form of ``fnmatch``, is whole on the mirror."""
        return any(fnmatch(name, f"{RESTART_DIRECTORY}/*/{what}/{RECORD}") for name in self.mirror.objects(f"{RESTART_DIRECTORY}/"))

    def _can_go_on(self) -> tuple[str, str] | None:
        """The units of a save of a fit and of its packed genotypes that are both on the disk, by their folders in the run's."""
        for record in (self.disk / RESTART_DIRECTORY).glob(f"*/model*/{UNDER_WAY}/*/course*/{RECORD}"):
            course = record.parent
            if ((genotypes := course.parents[2] / "genotypes") / RECORD).is_file():
                return course.relative_to(self.disk).as_posix(), genotypes.relative_to(self.disk).as_posix()
        return None

    def stands(self) -> tuple[str, str] | None:
        """The same two, and the driver stands still from then on: a small study's fit would end before both are on the mirror."""
        with contextlib.suppress(FileNotFoundError):  # the fit clears up while it is looked at
            if self._can_go_on() is None:
                return None
        os.killpg(self.driver.pid, signal.SIGSTOP)
        if (units := self._can_go_on()) is None:
            os.killpg(self.driver.pid, signal.SIGCONT)
        return units

    def sent_models(self) -> bool:
        """Whether every model that the fit has saved is whole on the mirror."""
        own = {path.relative_to(self.disk).as_posix() for path in (self.disk / "fit" / "models").glob(f"*/*/{RECORD}")}
        return bool(own) and own <= self.mirror.objects("fit/models/").keys()

    def fitted(self) -> int:
        """How many groups of models it began to fit."""
        return Path(self._log.name).read_text().count("stage2 wiring: fitting model")

    def went_on(self) -> float | None:
        """The seconds from this machine's start to its first new answer of a fit that was stopped, None where there is none yet."""
        found = re.search(rf"^\[(\S+ \S+) .*{AHEAD}", Path(self._log.name).read_text(), re.MULTILINE)
        return None if found is None else time.mktime(time.strptime(found[1], "%Y-%m-%d %H:%M:%S")) - self.began

    def spent(self, phase: str) -> tuple[float, float]:
        """The seconds and GB of the log's timing lines of ``phase``."""
        lines = re.findall(rf"timing: {phase} ([\d.]+) s(?:.*? gb=([\d.e+-]+))?", Path(self._log.name).read_text())
        return sum(float(seconds) for seconds, _gb in lines), sum(float(gb or 0.0) for _seconds, gb in lines)

    def _in_a_batch(self) -> bool:
        return any(folder.startswith(".half") for _place, folders, _files in os.walk(self.disk / "store" / BATCHES) for folder in folders)

    def _in_a_fetch(self) -> bool:
        """Whether a chromosome's codes are on their way here."""
        return any(files for _place, _folders, files in os.walk(self.disk / "store" / RESTORING))

    def _in_a_push(self, share: float) -> bool:
        sending = self._sending
        return sending is not None and sending.poll() is None and time.time() - self._push_began > share * self._push_seconds

    def dies(self, end: End, rng: np.random.Generator) -> dict[str, object] | None:
        """The machine's row in losses.tsv once it is dead, or None where the driver ended first."""
        share, step = float(rng.uniform(0.3, 1.0)), self.disk / end.step
        if not self._until((step / KEY_FILE).is_file):
            return None
        moment = time.time() + end.after
        if not self._until(lambda: time.time() >= moment):
            return None
        # A step that ends before it saves or pushes once more is followed by a death in the next one.
        now = {
            "with a full disk": lambda: "aren't kept for a restart" in Path(self._log.name).read_text(), "in the copy": self._copying, "after the copy": lambda: self.sent("model*/genotypes"),
            "in the clean-up": lambda: STAYS in Path(self._log.name).read_text(),
            # And the mirror has the models, and no longer what a stopped fit goes on from.
            "after the clean-up": lambda: STAYS in Path(self._log.name).read_text() and self.sent_models() and not self.sent("models/*"),
            "in a save": self._saving, "in a push": lambda: self._in_a_push(share), "in a batch": self._in_a_batch, "in a fetch": self._in_a_fetch,
        }.get(end.way)
        # The mirror is asked twice a second, a disk all the time.
        if now is not None and not self._until(lambda: now() or (step / COMPLETE_FILE).is_file(), 0.5 if end.way in ("after the copy", "after the clean-up") else 0.004):
            return None
        return self.lost(end)

    def lost(self, end: End) -> dict[str, object]:
        """The machine dies now."""
        if end.way == "after a notice":
            os.kill(self.driver.pid, signal.SIGUSR2)
            # As run_step.sh: the push under way ends, and from then on only what the fit has finished and saved is sent, again and again.
            self._pause, self._ending = 1.0, ["--ending"]
            kill(self._sending)
            until = time.time() + NOTICE_SECONDS
            while time.time() < until and self.driver.poll() is None:
                time.sleep(0.1)
        at, sending, died = self.at(), self._sending is not None and self._sending.poll() is None, time.time()
        self._gone.set()
        kill(self.driver, self._sending)
        self.driver.wait()
        self._pusher.join()
        self._note()
        kept = [self._made[name] for name in set(self.mirror.objects("")) - self.before if name in self._made]
        log = Path(self._log.name).read_text()
        return {
            "machine": self.name, "step": at, "way": end.way, "a push under way": "yes" if sending else "no", "lived_s": round(died - self.began, 1),
            "fits begun": self.fitted(), "lost_s": round(died - max(kept, default=self.began), 1), "saved something": "yes" if kept else "no",
            "went on after_s": "" if (first := self.went_on()) is None else round(first, 1), "codes brought_gb": round(self.spent("fetch_codes")[1], 3),
            "genotypes": "copy" if "are those it had before it was stopped" in log else "store" if "timing: genotype_read" in log else "",
        }

    def ends(self) -> None:
        """Wait for the driver's own end and send the rest, as a job does."""
        status = self.driver.wait()
        self._pusher_stops()
        if status or self.push():
            raise SystemExit(f"{self.name} ended with {status}, its pushes with {dict(self.pushed)}: {Path(self._log.name).read_text()[-3000:]}")

    def _pusher_stops(self) -> None:
        self._gone.set()
        self._pusher.join()
        self._gone.clear()


def step_seconds(log: Path) -> dict[str, float]:
    return {step: float(seconds) for step, seconds in re.findall(r"timing: step_(\w+) ([\d.]+) s", log.read_text())}


def _told(value: object) -> object:
    """A record without what it says of its own making."""
    if isinstance(value, dict):
        return {name: _told(own) for name, own in value.items() if name not in CHANGES}
    return [_told(own) for own in value] if isinstance(value, list) else value


def _content(path: Path) -> dict[str, object]:
    """What a file holds: an archive's arrays by name, one array, a record's text, or bytes."""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            return {name: arrays[name] for name in arrays.files}
    if path.suffix == ".npy":
        return {"": np.load(path, allow_pickle=False)}
    if path.suffix == ".json":
        return {"": json.dumps(_told(json.loads(path.read_text())), sort_keys=True).encode()}
    return {"": gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()}


def differences(places: tuple[Path, Path], names: Collection[str]) -> dict[str, float]:
    """The files of ``names`` that hold something else in one folder than in the other, or the parts of them, each with the largest difference of its
    numbers as a share of the largest number; NaN where they can't be compared as numbers."""
    apart = {}
    for name in sorted(names):
        first, second = (_content(place / name) for place in places)
        for part in sorted(first.keys() | second.keys()):
            one, other = first.get(part), second.get(part)
            numbers = isinstance(one, np.ndarray) and isinstance(other, np.ndarray) and one.shape == other.shape and one.dtype == other.dtype
            if one.tobytes() == other.tobytes() if numbers else not isinstance(one, np.ndarray) and not isinstance(other, np.ndarray) and one == other:
                continue
            by = np.nan
            if numbers and one.dtype.kind == "f" and np.array_equal(np.isfinite(one), np.isfinite(other)):
                finite = np.isfinite(one)
                by = float(np.max(np.abs(one[finite] - other[finite]), initial=0.0) / (np.max(np.abs(one[finite]), initial=0.0) or 1.0))
            apart[f"{name}{':' * bool(part)}{part}"] = by
    return apart


def compared(calm: str, lost: str, folder: Path) -> list[dict[str, object]]:
    """Each step's row in results.tsv."""
    names, places = [], (folder / "calm", folder / "lost")
    for url, place in zip((calm, lost), places):
        remote = GcsRemote(url)
        held = {name: listed for name, listed in remote.objects("").items() if name.split("/")[0] in STEP_NAMES and name.count("/") and name.split("/")[1] not in (BATCHES, KEY_FILE)}
        download([(remote, name, place / name, listed) for name, listed in held.items()])
        names.append(set(held))
    rows = []
    for step in STEP_NAMES:
        own = [{name for name in found if name.split("/")[0] == step} for found in names]
        apart = differences(places, own[0] & own[1])
        rows.append({"step": step, "files": len(own[0]), "only in one run": len(own[0] ^ own[1]), **told(apart)})
    return rows


def told(apart: dict[str, float]) -> dict[str, object]:
    """The cells of ``differences`` in a table."""
    return {"other content": len(apart), "largest difference": f"{max((by for by in apart.values() if by == by), default=0.0):.2g}", "which": " ".join(list(apart)[:6])}


def write(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        table = csv.DictWriter(handle, list(rows[0]), delimiter="\t", lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    print(path.read_text(), flush=True)


def planned(kills: int, seconds: dict[str, float], rng: np.random.Generator) -> list[End]:
    """How each machine dies, in the order of the steps. A step goes on where it was, so its deaths together leave it time to end."""
    ends, scale = [], kills / sum(KILLS.values())
    for step, count in KILLS.items():
        for number in range(max(1, round(count * scale))):
            ways = WAYS.get(step, ("at any moment",))
            longest = 0.0 if (way := ways[number % len(ways)]) in ("in a fetch", "in the copy", "after the copy", "in the clean-up", "after the clean-up") else seconds.get(step, 1.0) / (count * scale / 2 if step == "fit" else 1.0)
            ends.append(End(step, way, float(rng.uniform(0.0, longest))))
    return ends


def saved(url: str) -> dict[str, float]:
    """The GB that lie on the mirror for a fit that goes on: its packed genotypes, where it stood, and what it made before its first read."""
    sizes = {"genotypes_gb": 0, "where it stood_gb": 0, "made before the fit_gb": 0}
    for name, held in GcsRemote(url).objects(f"{RESTART_DIRECTORY}/").items():
        kind = "genotypes_gb" if fnmatch(name, "*/model*/genotypes/*") else "where it stood_gb" if UNDER_WAY in name.split("/") else "made before the fit_gb"
        sizes[kind] += held.size
    return {kind: round(size / 1e9, 4) for kind, size in sizes.items()}


def restarts(study: Path, count: int, saves: float, environment: dict[str, str], undisturbed: Callable[[str], str]) -> None:
    """Writes restarts.tsv, saved.tsv and results.tsv."""
    url, rows, weighed, now = "gs://rehearsal/again/run", [], [], End("fit", "at any moment", 0.0)
    first = Machine(study, "first", url, saves, environment)
    while (units := first.stands()) is None:
        if first.driver.poll() is not None:
            raise SystemExit(f"the fit ended before it could be stopped: {(study / 'first.log').read_text()[-3000:]}")
        time.sleep(0.2)
    while not {f"{unit}/{RECORD}" for unit in units} <= first.mirror.objects(f"{RESTART_DIRECTORY}/").keys():
        time.sleep(1.0)
    ended = first.lost(now)
    weighed.append({"machine": first.name, "lost_s": ended["lost_s"], **saved(url)})
    for number, kept in enumerate([True] * count + [False] * count):
        (study / "run").rename(study / f"disk-before-{number}")
        if not kept:
            held = [name for name in GcsRemote(url).objects("") if name.endswith(DIGESTS) or fnmatch(name, f"{RESTART_DIRECTORY}/*/model*/genotypes/*")]
            GcsRemote(url).delete(sorted(held, key=lambda name: not name.endswith(RECORD)))
        machine = Machine(study, f"restart-{number}", url, saves, environment)
        while machine.went_on() is None:
            if machine.driver.poll() is not None:
                raise SystemExit(f"{machine.name} ended without going on: {(study / f'{machine.name}.log').read_text()[-3000:]}")
            time.sleep(1.0)
        parts = {f"{phase} {unit}": round(value, 2) for phase in ("fetch", "fetch_codes", "tree_digest", "genotype_read") for unit, value in zip(("s", "gb"), machine.spent(phase))}
        rows.append({"what lies on the mirror": "genotypes and digests" if kept else "neither", "went on after_s": round(machine.went_on() or 0.0, 1), **parts})
        print(rows[-1], flush=True)
        ended = machine.lost(now)
        weighed.append({"machine": machine.name, "lost_s": ended["lost_s"], **saved(url)})
        print(weighed[-1], flush=True)
    write(study / "restarts.tsv", rows)
    write(study / "saved.tsv", weighed)
    (study / "run").rename(study / "disk-before-last")
    Machine(study, "last", url, saves, environment).ends()
    (study / "run").rename(study / "disk-of-last")
    print(f"the study ended after {len(weighed)} lost machines", flush=True)
    write(study / "results.tsv", compared(undisturbed("undisturbed"), url, study / "compared"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", type=Path)
    parser.add_argument("--kills", type=int, default=sum(KILLS.values()))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--saves", type=float, default=20.0, help="seconds from one save of a fit to the next")
    parser.add_argument("--restarts", type=int, default=0, metavar="N", help="only stop a fit: how long it takes to go on, N times each way, what it saves, and whether it ends the same")
    given = parser.parse_args()
    study, rng = given.study.resolve(), np.random.default_rng(given.seed)
    server = stand_in(study / "bucket")
    environment = dict(os.environ) | database(study)
    lost = "gs://rehearsal/lost/run"

    def undisturbed(name: str) -> str:
        """The mirror of a run on one machine."""
        machine = Machine(study, name, url := f"gs://rehearsal/{name}/run", given.saves, environment)
        machine.ends()
        (study / "run").rename(study / f"disk-of-{name}")
        print(f"{name}: {time.time() - machine.began:.0f} s", flush=True)
        return url

    try:
        if given.restarts:
            return restarts(study, given.restarts, given.saves, environment, undisturbed)
        calm = undisturbed("undisturbed")
        seconds = step_seconds(study / "undisturbed.log")
        print(seconds, flush=True)
        losses, began = [], time.time()
        for end in planned(given.kills, seconds, rng):
            if GcsRemote(lost).read(f"{end.step}/{COMPLETE_FILE}") is not None:
                continue  # an earlier machine outlived this step
            machine = Machine(study, f"machine{len(losses) + 1}", lost, given.saves, environment, TRICKS.get(end.way, ""))
            row = machine.dies(end, rng)
            if row is None:
                machine.ends()
                break
            losses.append(row)
            print(row, flush=True)
            if (study / "run").exists():
                (study / "run").rename(study / f"disk-of-{machine.name}")
        last = Machine(study, "last", lost, given.saves, environment)
        last.ends()
        print(f"with {len(losses)} machines lost: {time.time() - began:.0f} s", flush=True)
        write(study / "losses.tsv", losses)
        names = [*(row["machine"] for row in losses[1:]), "last"]
        if again := [name for row, name in zip(losses, names) if row["way"] == "after the clean-up" and "stage2 wiring: fitting model" in (study / f"{name}.log").read_text()]:
            raise SystemExit(f"{', '.join(again)} fitted again what was finished and on the mirror")
        write(study / "results.tsv", rows := compared(calm, lost, study / "compared"))
        if any(row["only in one run"] or row["other content"] for row in rows):
            (study / "run").rename(study / "disk-of-last")
            print("two undisturbed runs differ by:", flush=True)
            write(study / "chance.tsv", compared(calm, undisturbed("undisturbed-again"), study / "chance"))
    finally:
        server.kill()


if __name__ == "__main__":
    main()
