"""Which arrays hold the memory of a fit of many traits, and how much is that for each trait?

Run again whenever a fit holds something new or takes more traits at a time: the forecast in ``sv_pgs.fit_memory`` must not be below what it finds.

    uv run python -m benchmarks.held_memory COHORT OUT [--people 100000] [--records 100000] [--traits 1 5 10] [--orders 16]
        [--told 400] [--sweeps 60] [--plans 400] [--minutes 60] [--plain] [--measured 1.0]

COHORT is a folder of ``benchmarks.panel_cohort``: ``cohort`` with the people and traits, ``store`` with the genotypes. Each number of
traits is a fit in a process of its own, on the first ``--records`` of the store, told that the machine has ``--told`` GB. ``--sweeps`` and
``--plans`` end the search of each prior early (0: the package's own limits), so that a run reaches every part of the fit in minutes. What a
fit holds doesn't depend on how long it searches, but its scores do, so these fits are good for nothing else. A fit that is still running after
``--minutes`` is ended, and what was seen until then counts.

The traits are the cohort's yes/no ones. With ``--measured`` all of them are its measured trait, each time known of other people, that share of all: below 1 each one's
chains need tables of their own. These fits come one after another, so more traits show whether each gives its memory back.

A thread beside the fit reads twice a second what NumPy has allocated (``tracemalloc``) and what the process holds. Where that is
the most so far in a stage it notes every array by the line of the package that made it. The stages are ``stage0``, ``directions``, ``prior`` (the
search for the prior), ``modes`` (the mode search), ``learning`` and ``sampling`` (a measured trait's law and then its posterior, from samples) and ``law`` (the law that is
scored), and ``before`` is every other moment; traits side by side can be in several. ``OUT/held.tsv`` has a row for
each such line at a stage's highest moment, ``OUT/fits.tsv`` one for each stage of each fit: ``live`` is NumPy's highest sum, ``resident`` the process's, which
also holds what was freed between other arrays, and ``counted`` what the fit's own ledger knew of at that moment. Of several traits on
processors each has a process for its search (``own_process``): ``resident`` is all of them together, ``live`` and ``counted`` the fit's own.
``planned`` is what the package itself took ``resident`` for at that moment (``progress.process_bytes``), by which it decides how many traits go on.
``forecast`` is what the fit said before it began that it would take at the most, and ``kept`` the same with the products among each trait's own people, which stay while there is room.
No ``resident`` may be above ``kept``, or above ``forecast`` where everybody has every trait.
On graphics cards ``card`` is the most that one of them held in the whole fit, with the genotypes, which give way. ``card_needed`` is the most beside these at any look, and
``card_forecast`` what the fit said of that before it began: it must not be below.
With ``--plain`` ``OUT/traits_N/course.tsv`` has both at every look: a difference may come with a curvature and has to go with it.
``OUT/searches.tsv`` has a row for each such process: what it holds that no other maps, before its first search and at its highest.

``--plain`` leaves NumPy's allocations alone, whose notes take memory themselves: then only ``resident`` and ``counted`` are filled in, five times a second,
and they are those of an ordinary fit.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import linecache
import os
import re
import subprocess
import sys
import threading
import time
import tracemalloc
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from sv_pgs.progress import process_bytes

SMALLEST = 1 << 16
"""Bytes: an array below this is counted with the rest."""
FRAMES = 12
GB = 1e9


def own_bytes(process: str = "self") -> int:
    """What a process holds now that no other maps."""
    return 1024 * sum(map(int, re.findall(r"RssAnon:\s+(\d+)", Path(f"/proc/{process}/status").read_text())))


def held_bytes() -> int:
    """What the fit holds now with the processes of its searches: each one's own pages, and what several of them map (``shared_arrays``) once."""
    own, shared, processes = 0, dict[int, int](), ["self"]
    for thread in os.listdir("/proc/self/task"):
        with contextlib.suppress(OSError):  # it has just ended
            processes += Path(f"/proc/self/task/{thread}/children").read_text().split()
    for process in processes:
        with contextlib.suppress(OSError):
            own += own_bytes(process)
            for file in os.scandir(f"/proc/{process}/fd"):
                with contextlib.suppress(OSError):
                    if os.readlink(file.path).startswith("/memfd:"):
                        state = os.stat(file.path)
                        shared[state.st_ino] = 512 * state.st_blocks
    return own + sum(shared.values())


def limit(plans: int) -> None:
    """A plan has so many passes in this process, or with 0 the package's own number."""
    from benchmarks.engine_modules import ENGINE

    for module in ENGINE:
        if plans and hasattr(module, "PLAN_PASSES"):
            module.PLAN_PASSES = plans


def limited(plans: int, work: Callable[..., Any], *arguments: Any) -> Any:
    """``work(*arguments)`` where a plan has so many passes, in the process that calls this."""
    limit(plans)
    return work(*arguments)


@dataclass
class Highest:
    """A stage's highest moment: the arrays by the package's lines that made them and the ledger's leases then, and the most seen between two looks."""

    live: int = 0
    missed: int = 0
    resident: int = 0
    planned: int = 0
    arrays: dict[str, int] = field(default_factory=dict)
    leases: dict[str, int] = field(default_factory=dict)


class Watch(threading.Thread):
    """Beside a fit: each stage's ``Highest``, written to ``place`` as it goes."""

    def __init__(self, package: Path, place: Path) -> None:
        super().__init__(name="held-memory", daemon=True)
        self.package, self.place, self.brokers = str(package), place, []
        self.stages: dict[str, Highest] = defaultdict(Highest)
        self.active: Counter[str] = Counter()
        self.course: list[tuple[float, int, int]] = []
        """The seconds since the fit began, what was held then and what the package took it for."""
        self.searches: dict[int, list[int]] = {}
        """What each process of a search held for itself before its first one, and at its highest."""
        self.failed: list[str] | None = None
        self.card = self.card_needed = 0
        """The most that a card held, and the most beside what gives way there."""
        self.begins, self.began, self.last, self.ended = held_bytes(), time.monotonic(), 0.0, threading.Event()

    def within(self, stage: str, work: Callable[..., Any]) -> Callable[..., Any]:
        """``work``, known as ``stage`` while it runs."""

        def run(*arguments: Any, **named: Any) -> Any:
            self.active[stage] += 1
            try:
                return work(*arguments, **named)
            finally:
                self.active[stage] -= 1

        return run

    def run(self) -> None:
        while not self.ended.wait(0.5 if tracemalloc.is_tracing() else 0.2):
            self.look()
        self.write()

    def look(self) -> None:
        for broker in self.brokers:
            for card in broker.meters:
                self.card = max(self.card, broker.peak(card))
                with broker._lock:  # both at one moment
                    self.card_needed = max(self.card_needed, broker.held(card) - sum(lease.nbytes for lease in broker.leases if lease.cache and lease.pool == card))
        for process, seen in list(self.searches.items()):
            with contextlib.suppress(OSError):  # it has ended
                seen[1] = max(seen[1], own_bytes(str(process)))
        if not tracemalloc.is_tracing():
            highest, now, planned = self.stage(), held_bytes(), process_bytes()
            self.course.append((time.monotonic() - self.began, now, planned))
            if now > highest.resident:
                highest.resident, highest.planned, highest.leases = now, planned, self.ledger()
            if time.monotonic() - self.last > 10.0:
                self.last = time.monotonic()
                self.write()
            return
        now, peak = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        highest = self.stage()
        highest.missed, held = max(highest.missed, peak), held_bytes()
        if held > highest.resident:
            highest.resident, highest.planned = held, process_bytes()
        # A note takes seconds: only where it says something new.
        if now > 1.03 * highest.live and time.monotonic() - self.last > 10.0:
            highest.live, highest.arrays, highest.leases = now, self.owners(), self.ledger()
            self.last = time.monotonic()
            self.write()

    def stage(self) -> Highest:
        return self.stages["+".join(sorted(stage for stage, count in dict(self.active).items() if count)) or "before"]

    def write(self) -> None:
        aside = self.place.with_suffix(".part")
        aside.write_text(json.dumps({
            "seconds": time.monotonic() - self.began, "failed": self.failed, "before": self.begins, "searches": list(self.searches.values()), "card": self.card, "card_needed": self.card_needed, "stages": {stage: vars(highest) for stage, highest in self.stages.items()},
        }))
        os.replace(aside, self.place)
        self.place.with_name("course.tsv").write_text("seconds\tresident_gb\tplanned_gb\n" + "".join(f"{at:.1f}\t{held / GB:.3f}\t{planned / GB:.3f}\n" for at, held, planned in self.course))

    def owners(self) -> dict[str, int]:
        found: dict[str, int] = defaultdict(int)
        for _domain, size, frames, *_rest in tracemalloc.take_snapshot().traces._traces:
            own = [(file, line) for file, line in frames if file.startswith(self.package)] if size >= SMALLEST else []
            found[" < ".join(f"{Path(file).name}:{line}" for file, line in own[:4]) or "smaller or elsewhere"] += size
        return dict(found)

    def ledger(self) -> dict[str, int]:
        found: dict[str, int] = defaultdict(int)
        for broker in self.brokers:
            for lease in list(broker.leases):
                found[lease.purpose] += lease.nbytes
        return dict(found)


def one(cohort: Path, out: Path, people: int, records: int, count: int, orders: int, sweeps: int, plans: int, plain: int, measured: float) -> None:
    """One fit of ``count`` traits, watched; ``out/found.json`` has what was seen. ``measured``: the share of the people, others for each trait, who have the measured one, 0 for yes/no traits."""
    if not plain:
        tracemalloc.start(FRAMES)
    from benchmarks import fitting, held_memory
    from sv_pgs import full_data_fit, law_learning, learned_fit, memory_broker, stage2_wiring
    from sv_pgs.config import TraitType
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.fit_model import fit
    from sv_pgs.own_process import OwnProcess

    if sweeps:
        full_data_fit.EB_PASSES = sweeps
    limit(plans)
    watch, call = Watch(Path(memory_broker.__file__).parent, out / "found.json"), OwnProcess.call

    def watched(process: OwnProcess, work: Callable[..., Any], *arguments: Any) -> Any:
        # By their module's name: the process of a search doesn't know this file as ``__main__``.
        number = process._process.pid
        if number not in watch.searches:
            watch.searches[number] = [call(process, held_memory.own_bytes)] * 2
        return call(process, held_memory.limited, plans, work, *arguments)

    OwnProcess.call = watched
    stage2_wiring._stage0 = watch.within("stage0", stage2_wiring._stage0)
    stage2_wiring.fit_empirical_bayes = watch.within("prior", stage2_wiring.fit_empirical_bayes)
    full_data_fit._mode_mixture = watch.within("modes", full_data_fit._mode_mixture)
    law_learning.learn = watch.within("learning", law_learning.learn)
    learned_fit.sample_further = watch.within("sampling", learned_fit.sample_further)
    stage2_wiring.scoring_models = watch.within("law", stage2_wiring.scoring_models)
    made = memory_broker.MemoryBroker.from_budget

    def noted(budget):
        watch.brokers.append(made(budget))
        return watch.brokers[-1]

    memory_broker.MemoryBroker.from_budget = staticmethod(noted)
    table, traits, store = np.load(cohort / "cohort" / "people.npz"), np.load(cohort / "cohort" / "traits.npz"), DosageStore.open(cohort / "store")
    rows = np.flatnonzero(table["training"])[:people]
    names = ["quantitative"] * count if measured else [name for name in traits.files if not name.startswith("genetic")][1 : 1 + count]
    # Who lacks a target is among the fit's people all the same.
    known = np.random.default_rng(1).random((rows.size, count)) < (measured or 1.0)
    targets = np.where(known, np.column_stack([traits[name][rows].astype(np.float64) for name in names]), np.nan)
    with np.errstate(divide="ignore"):
        reliability = np.log(np.asarray(store.variant_table.annotations["quality"], dtype=np.float64))
    reliability[records:] = -np.inf
    request = fitting.request(
        store, table["covariates"][rows], targets, np.isfinite(targets), store_columns=rows, covariate_names=tuple(map(str, table["covariate_names"])),
        model_names=tuple(f"{name} {number}" for number, name in enumerate(names)), trait_types=(TraitType.QUANTITATIVE if measured else TraitType.BINARY,) * count,
        research_ids=tuple(f"person{row}" for row in rows), log_variance_offset=reliability, work_dir=out / "work", seed=1, mode_orders=orders,
    )
    stage2_wiring.CARD_PAYS = stage2_wiring.CARD_PAYS._replace(traits=1, people=1, records=1, processors=sys.maxsize)  # a card that is there is measured at any size
    watch.start()
    try:
        watch.failed = list(fit(request).failed)
    finally:
        watch.ended.set()
        watch.join()


def rows(cohort: Path, out: Path, given: argparse.Namespace) -> None:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    held, fits, searches = [], [], []
    for count in given.traits:
        folder = out / f"traits_{count}"
        folder.mkdir(parents=True)
        sizes = [given.people, given.records, count, given.orders, given.sweeps, given.plans, int(given.plain), given.measured]
        environment = dict(os.environ) | {"RUNQ_MEM_BYTES": str(int(given.told * GB))}
        with (folder / "fit.log").open("w") as text:
            running = subprocess.Popen([sys.executable, "-m", "benchmarks.held_memory", "--one", *map(str, (cohort, folder, *sizes))], env=environment, stderr=text)
            try:
                end = f"exit {running.wait(60.0 * given.minutes)}"
            except subprocess.TimeoutExpired:
                running.kill()
                running.wait()
                end = f"ended after {given.minutes:g} minutes"
        size = [given.people, given.records, count]
        log = (folder / "fit.log").read_text(errors="replace")
        said = re.findall(r"these fits take up to ([\d.]+) GB of the [\d.]+ GB that are free(?:, \d+ at a time; with ([\d.]+) GB no )?", log)
        forecast = max((float(least) for least, _kept in said), default=0.0)
        kept = max((float(whole or least) for least, whole in said), default=0.0)
        card_forecast = max(map(float, re.findall(r"on each card up to ([\d.]+) GB", log)), default=0.0)
        found = json.loads((folder / "found.json").read_text()) if (folder / "found.json").exists() else {"stages": {}, "seconds": 0.0, "before": 0, "failed": None, "searches": [], "card": 0, "card_needed": 0}
        if found["failed"] is not None:
            end = "; ".join(found["failed"]) or "fitted"
        searches += [[commit, *size, *(f"{nbytes / GB:.3f}" for nbytes in seen)] for seen in found["searches"]]
        each = given.records * count * np.dtype(np.float64).itemsize
        for stage, highest in found["stages"].items() or [("none", vars(Highest()))]:
            sums = highest["live"], highest["missed"], highest["resident"], highest["planned"], sum(highest["leases"].values()), found["before"]
            fits.append([commit, *size, given.orders, given.told, stage, *(f"{nbytes / GB:.3f}" for nbytes in sums), forecast, kept, *(f"{found[name] / GB:.3f}" for name in ("card", "card_needed")), card_forecast, f"{found['seconds']:.0f}", end])
            for kind in ("arrays", "leases"):
                for name, nbytes in sorted(highest[kind].items(), key=lambda entry: -entry[1])[:40]:
                    file, _, line = name.split(" < ")[0].partition(":")
                    source = linecache.getline(str(Path("sv_pgs") / file), int(line)).strip()[:110] if kind == "arrays" and line.isdigit() else ""
                    held.append([*size, stage, kind, f"{nbytes / GB:.4f}", f"{nbytes / each:.2f}", name, source.replace("\t", " ")])
        # After every fit: a job that ends early keeps the fits before.
        header = "commit people records traits orders told_gb stage live_gb highest_gb resident_gb planned_gb counted_gb before_gb forecast_gb kept_gb card_gb card_needed_gb card_forecast_gb seconds end".split()
        (out / "fits.tsv").write_text("\n".join("\t".join(map(str, row)) for row in [header, *fits]) + "\n")
        header = "commit people records traits before_gb highest_gb".split()
        (out / "searches.tsv").write_text("\n".join("\t".join(map(str, row)) for row in [header, *searches]) + "\n")
        header = "people records traits stage kind gb numbers_a_record_and_trait made_at source".split()
        (out / "held.tsv").write_text("\n".join("\t".join(map(str, row)) for row in [header, *held]) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--people", type=int, default=100_000)
    parser.add_argument("--records", type=int, default=100_000)
    parser.add_argument("--traits", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--orders", type=int, default=16)
    parser.add_argument("--told", type=float, default=400.0)
    parser.add_argument("--sweeps", type=int, default=60)
    parser.add_argument("--plans", type=int, default=400)
    parser.add_argument("--minutes", type=float, default=60.0)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--measured", type=float, default=0.0, metavar="SHARE", help="fit the measured trait, each time known of other people, this share of all")
    if sys.argv[1:2] == ["--one"]:
        one(Path(sys.argv[2]), Path(sys.argv[3]), *map(int, sys.argv[4:-1]), float(sys.argv[-1]))
        return
    given = parser.parse_args()
    rows(given.cohort, given.out, given)


if __name__ == "__main__":
    main()
