"""Which arrays hold the memory of a fit of many yes/no traits, and how much is that for each trait?

    uv run python -m benchmarks.held_memory COHORT OUT [--people 100000] [--records 100000] [--traits 1 5 10] [--orders 16]
        [--told 400] [--sweeps 60] [--plans 400]

COHORT is a folder of ``benchmarks.panel_cohort``: ``cohort`` with the people and traits, ``store`` with the genotypes. Each number of
traits is a fit in a process of its own, on the first ``--records`` of the store, told that the machine has ``--told`` GB. ``--sweeps`` and
``--plans`` end the search of each prior early (0: the package's own limits), so that a run reaches every part of the fit in minutes. What a
fit holds doesn't depend on how long it searches, but its scores do, so these fits are good for nothing else.

A thread beside the fit reads twice a second what NumPy has allocated (``tracemalloc``) and what the process holds. Where that is
the most so far it notes every array by the line of the package that made it. ``OUT/held.tsv`` has a row for each such line at the highest
moment, ``OUT/fits.tsv`` one for each fit: ``live`` is NumPy's highest sum, ``resident`` the process's, which also holds what was freed
between other arrays, and ``counted`` what the fit's own ledger knew of at that moment.
"""
from __future__ import annotations

import argparse
import json
import linecache
import os
import subprocess
import sys
import threading
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path

import numpy as np

SMALLEST = 1 << 16
"""Bytes: an array below this is counted with the rest."""
FRAMES = 24
GB = 1e9


def resident() -> int:
    """The process's own memory in bytes, without the pages of files."""
    with open("/proc/self/status", encoding="ascii") as status:
        sizes = dict(line.split(":", 1) for line in status)
    return 1024 * sum(int(sizes[name].split()[0]) for name in ("RssAnon", "RssShmem"))


class Watch(threading.Thread):
    """Beside a fit: the highest moment's arrays, by the package's lines that made them, and the ledger's leases then."""

    def __init__(self, package: Path) -> None:
        super().__init__(name="held-memory", daemon=True)
        self.package, self.brokers = str(package), []
        self.live = self.most_live = self.most_resident = self.missed = 0
        self.arrays: dict[str, int] = {}
        self.leases: dict[str, int] = {}
        self.begins, self.last, self.ended = resident(), 0.0, threading.Event()

    def run(self) -> None:
        while not self.ended.wait(0.5):
            self.look()

    def look(self) -> None:
        now, peak = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        self.missed = max(self.missed, peak)
        self.most_resident = max(self.most_resident, resident())
        # A note takes seconds: only where it says something new.
        if now > 1.03 * self.live and time.monotonic() - self.last > 10.0:
            self.live, self.arrays, self.leases = now, self.owners(), self.ledger()
            self.last = time.monotonic()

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


def one(cohort: Path, out: Path, people: int, records: int, count: int, orders: int, sweeps: int, plans: int) -> None:
    """One fit of ``count`` traits, watched; ``out/found.json`` has what was seen."""
    tracemalloc.start(FRAMES)
    from sv_pgs import full_data_fit, memory_broker, scale_mixture_ep
    from sv_pgs.compute_budget import detect_compute_budget
    from sv_pgs.config import TraitType
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.fit_model import FitRequest, fit

    if sweeps:
        full_data_fit.EB_PASSES = sweeps
    if plans:
        scale_mixture_ep.PLAN_PASSES = plans
    watch = Watch(Path(memory_broker.__file__).parent)
    made = memory_broker.MemoryBroker.from_budget

    def noted(budget):
        watch.brokers.append(made(budget))
        return watch.brokers[-1]

    memory_broker.MemoryBroker.from_budget = staticmethod(noted)
    table, traits, store = np.load(cohort / "cohort" / "people.npz"), np.load(cohort / "cohort" / "traits.npz"), DosageStore.open(cohort / "store")
    rows = np.flatnonzero(table["training"])[:people]
    names = [name for name in traits.files if not name.startswith("genetic")][1 : 1 + count]
    with np.errstate(divide="ignore"):
        reliability = np.log(np.asarray(store.variant_table.annotations["quality"], dtype=np.float64))
    reliability[records:] = -np.inf
    request = FitRequest(
        store=store, store_columns=rows, covariates=table["covariates"][rows], covariate_names=tuple(map(str, table["covariate_names"])),
        covariate_columns=np.ones((count, table["covariates"].shape[1]), dtype=bool), targets=np.column_stack([traits[name][rows].astype(np.float64) for name in names]),
        training=np.ones((rows.size, count), dtype=bool), model_names=tuple(names), trait_types=(TraitType.BINARY,) * count, research_ids=tuple(f"person{row}" for row in rows),
        log_variance_offset=reliability, budget=detect_compute_budget(), work_dir=out / "work", seed=1, mode_orders=orders,
    )
    watch.start()
    started = time.monotonic()
    try:
        failed = fit(request).failed
    finally:
        watch.ended.set()
        watch.join()
    (out / "found.json").write_text(json.dumps({
        "seconds": time.monotonic() - started, "failed": failed, "live": watch.live, "missed": watch.missed, "resident": watch.most_resident, "before": watch.begins, "arrays": watch.arrays,
        "leases": watch.leases,
    }))


def rows(cohort: Path, out: Path, given: argparse.Namespace) -> None:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    held, fits = [], []
    for count in given.traits:
        folder = out / f"traits_{count}"
        folder.mkdir(parents=True)
        sizes = [given.people, given.records, count, given.orders, given.sweeps, given.plans]
        environment = dict(os.environ) | {"RUNQ_MEM_BYTES": str(int(given.told * GB))}
        with (folder / "fit.log").open("w") as text:
            ended = subprocess.run([sys.executable, "-m", "benchmarks.held_memory", "--one", *map(str, (cohort, folder, *sizes))], env=environment, stderr=text).returncode
        size = [commit, given.people, given.records, count, given.orders, given.told]
        if not (folder / "found.json").exists():
            fits.append([*size, "", "", "", "", "", "", f"exit {ended}"])
            continue
        found = json.loads((folder / "found.json").read_text())
        each = given.records * count * np.dtype(np.float64).itemsize
        fits.append([*size, f"{found['live'] / GB:.3f}", f"{found['missed'] / GB:.3f}", f"{found['resident'] / GB:.3f}", f"{sum(found['leases'].values()) / GB:.3f}", f"{found['before'] / GB:.3f}",
                     f"{found['seconds']:.0f}", "; ".join(found["failed"]) or "fitted"])
        for kind in ("arrays", "leases"):
            for name, nbytes in sorted(found[kind].items(), key=lambda entry: -entry[1])[:40]:
                file, _, line = name.split(" < ")[0].partition(":")
                source = linecache.getline(str(Path("sv_pgs") / file), int(line)).strip()[:110] if kind == "arrays" and line.isdigit() else ""
                held.append([*size[1:4], kind, f"{nbytes / GB:.4f}", f"{nbytes / each:.2f}", name, source.replace("\t", " ")])
    header = "commit people records traits orders told_gb live_gb highest_gb resident_gb counted_gb before_gb seconds end".split()
    (out / "fits.tsv").write_text("\n".join("\t".join(map(str, row)) for row in [header, *fits]) + "\n")
    header = "people records traits kind gb numbers_a_record_and_trait made_at source".split()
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
    if sys.argv[1:2] == ["--one"]:
        one(Path(sys.argv[2]), Path(sys.argv[3]), *map(int, sys.argv[4:]))
        return
    given = parser.parse_args()
    rows(given.cohort, given.out, given)


if __name__ == "__main__":
    main()
