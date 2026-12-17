"""Why does the factor of one and the same LD band take a second one time and ten another?

    uv run python -m benchmarks.factor_spread --rounds 25 > benchmarks/results/time_law/factor.tsv

One band of ``BLOCKS`` blocks is factored over and over by ``sv_pgs.band_solve.BandFactor``. Every arm is a process of its own that
changes one thing about how that happens, and the arms take turns: whatever else the machine does meets all of them. Each arm also
runs beside one and beside two programs that keep a processor busy, on whichever of ours the system puts them. Beside each
factor's seconds stand those of its BLAS calls, the processor time, how often a thread waited or was sent off its processor, the
memory pages that were new, the machine's load and how long a copy of ``COPIED`` bytes took just before.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import signal
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import numpy as np

from benchmarks.summarize import table_text

BLOCKS, WIDTH, PEOPLE = 3, 3_333, 4_000
COPIED = 1 << 28
BUSY = (0, 1, 2)
"""How many busy programs run beside a factor."""


class Arm(NamedTuple):
    threads: int = 0
    """BLAS's threads; 0: as many as the fit gives it, one fewer than there are processors."""
    loop: bool = True
    """A parallel loop of Numba's right before the factor, as in a fit."""
    bound: bool = False
    """Every thread stays on a processor of its own."""
    variables: tuple[tuple[str, str], ...] = ()


KEPT = (("MALLOC_MMAP_THRESHOLD_", str(1 << 33)), ("MALLOC_TRIM_THRESHOLD_", str(1 << 34)), ("MALLOC_TOP_PAD_", str(1 << 30)))
ARMS = {
    "as in a fit": Arm(), "no loop before": Arm(loop=False), "1 thread": Arm(threads=1), "4 threads": Arm(threads=4), "8 threads": Arm(threads=8), "every processor": Arm(threads=-1),
    "threads bound": Arm(bound=True), "memory kept": Arm(variables=KEPT), "waiting threads sleep at once": Arm(variables=(("OPENBLAS_THREAD_TIMEOUT", "4"),)),
    "waiting threads never sleep": Arm(variables=(("OPENBLAS_THREAD_TIMEOUT", "30"),)),
}
COLUMNS = (
    "arm", "busy", "round", "threads", "processors", "seconds", "seconds_scaling", "seconds_strsm", "seconds_ssyrk", "seconds_spotrf", "slowest_call", "processor_seconds", "system_seconds",
    "queued_seconds", "others_seconds", "waited", "sent_off", "new_pages", "tries", "load", "copy_seconds", "log_determinant", "processor", "commit",
)
"""``queued_seconds``: how long this process's threads together were ready to run and had no processor. ``others_seconds``: the processor
time that anything else took on the processors this process may use. ``tries``: Cholesky factors begun for each block."""


class Band:
    """What ``BandFactor`` reads of a fit's band: the Gram matrix of records in linkage disequilibrium, in blocks."""

    def __init__(self, blocks: int, width: int, people: int) -> None:
        rng = np.random.default_rng(1)
        genotypes = rng.standard_normal((people, blocks * width), dtype=np.float32)
        for record in range(1, genotypes.shape[1]):
            genotypes[:, record] = 0.9 * genotypes[:, record - 1] + np.sqrt(0.19) * genotypes[:, record]
        self.block_count, self._width = blocks, width
        self.squares = np.sum(genotypes.astype(np.float64) ** 2, axis=0)
        parts = [genotypes[:, self.span(block)] for block in range(blocks)]
        self._within, self._cross = [part.T @ part for part in parts], [one.T @ other for one, other in zip(parts, parts[1:])]

    def span(self, block: int) -> slice:
        return slice(block * self._width, (block + 1) * self._width)

    def within(self, block: int) -> np.ndarray:
        return self._within[block]

    def cross(self, block: int) -> np.ndarray | None:
        return self._cross[block] if 0 <= block < self.block_count - 1 else None


class Timed:
    """A module of BLAS or LAPACK whose calls are timed."""

    def __init__(self, module: object, calls: list[tuple[str, float]]) -> None:
        self._module, self._calls = module, calls

    def __getattr__(self, name: str):
        routine = getattr(self._module, name)

        def call(*arguments, **options):
            began = time.perf_counter()
            result = routine(*arguments, **options)
            self._calls.append((name, time.perf_counter() - began))
            return result

        return call


def threads() -> set[int]:
    return set(map(int, os.listdir("/proc/self/task")))


def queued_seconds() -> float:
    """How long the threads of this process have been ready to run without a processor."""
    return sum(int(Path(f"/proc/self/task/{thread}/schedstat").read_text().split()[1]) for thread in threads()) / 1e9


def busy_seconds(processors: Iterable[int]) -> float:
    """The time these processors have worked, for whatever program."""
    wanted = {f"cpu{number}" for number in processors}
    lines = (line.split() for line in Path("/proc/stat").read_text().splitlines())
    # user, nice, system, idle, waiting for a disk, interrupts, soft interrupts
    return sum(sum(map(int, (*fields[1:4], *fields[6:8]))) for fields in lines if fields[0] in wanted) / os.sysconf("SC_CLK_TCK")


def serve(arm: Arm) -> None:
    """One arm: a factor for every line on standard input, its numbers as a line on standard output."""
    import numba
    from threadpoolctl import threadpool_limits

    from sv_pgs import band_solve
    from sv_pgs.host_kernels import one_processor_free

    @numba.njit(parallel=True)
    def loop(values: np.ndarray) -> float:
        total = 0.0
        for place in numba.prange(values.size):
            total += np.sqrt(values[place])
        return total

    band, calls = Band(BLOCKS, WIDTH, PEOPLE), []
    band_solve.blas, band_solve.lapack = Timed(band_solve.blas, calls), Timed(band_solve.lapack, calls)
    omega, long, source = np.full(BLOCKS * WIDTH, 0.8), np.ones(20_000_000), np.ones(COPIED // 8)
    target, processors = np.empty_like(source), sorted(os.sched_getaffinity(0))
    if arm.threads:
        band_solve.numba = type("Threads", (), {"get_num_threads": staticmethod(lambda: len(processors) if arm.threads < 0 else arm.threads)})
    with threadpool_limits(1, user_api="blas"), one_processor_free():
        if arm.loop:
            loop(long)
        others = threads()
        for _line in sys.stdin:
            began = time.perf_counter()
            target[:] = source
            copied = time.perf_counter() - began
            if arm.loop:
                loop(long)
            calls.clear()
            queued, busy, before, began = queued_seconds(), busy_seconds(processors), resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
            factor = band_solve.BandFactor(band, omega + 0.2, omega)
            seconds, after, busy, queued = time.perf_counter() - began, resource.getrusage(resource.RUSAGE_SELF), busy_seconds(processors) - busy, queued_seconds() - queued
            own = after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime
            found = {name: sum(spent for call, spent in calls if call == name) for name in ("strsm", "ssyrk", "spotrf")}
            print(json.dumps({
                "threads": band_solve.numba.get_num_threads(), "processors": len(processors), "seconds": seconds, "seconds_scaling": seconds - sum(found.values()),
                **{f"seconds_{name}": spent for name, spent in found.items()}, "slowest_call": "{} {:.3f}".format(*max(calls, key=lambda call: call[1])),
                "processor_seconds": after.ru_utime - before.ru_utime, "system_seconds": after.ru_stime - before.ru_stime, "queued_seconds": queued,
                "others_seconds": busy - own, "tries": sum(name == "spotrf" for name, _spent in calls) / BLOCKS, "waited": after.ru_nvcsw - before.ru_nvcsw,
                "sent_off": after.ru_nivcsw - before.ru_nivcsw, "new_pages": after.ru_minflt - before.ru_minflt, "load": os.getloadavg()[0], "copy_seconds": copied,
                "log_determinant": 2.0 * float(sum(np.log(np.diag(lower).astype(np.float64)).sum() for lower in factor._lower)),
            }), flush=True)
            del factor
            if arm.bound:
                # This thread works in both pools. The threads that came with the first factor are BLAS's, those before it Numba's.
                for pool in (others - {os.getpid()}, threads() - others):
                    for place, thread in enumerate(sorted(pool)):
                        os.sched_setaffinity(thread, {processors[1 + place % (len(processors) - 1)]})
                os.sched_setaffinity(os.getpid(), {processors[0]})


def main() -> None:
    from benchmarks.compare_commits import REPOSITORY, git
    from benchmarks.contest import processor

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--minutes", type=float, default=60, help="no new round after this many")
    parser.add_argument("--arm", choices=tuple(ARMS), help=argparse.SUPPRESS)
    given = parser.parse_args()
    if given.arm:
        serve(ARMS[given.arm])
        return
    began, same = time.monotonic(), {"processor": processor(), "commit": git("rev-parse", "HEAD")}
    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "NUMBA_NUM_THREADS": str(len(os.sched_getaffinity(0)))}
    workers = {name: subprocess.Popen([sys.executable, "-m", "benchmarks.factor_spread", "--arm", name], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=REPOSITORY,
                                      env=environment | dict(arm.variables)) for name, arm in ARMS.items()}
    others = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _number in range(max(BUSY))]
    for other in others:
        other.send_signal(signal.SIGSTOP)
    print(table_text(COLUMNS, []), end="", flush=True)
    order = [(name, busy) for busy in BUSY for name in ARMS]
    for number in range(given.rounds):
        if time.monotonic() - began > 60.0 * given.minutes:
            break
        for name, busy in order[:: -1 if number % 2 else 1]:
            worker = workers[name]
            for other in others[:busy]:
                other.send_signal(signal.SIGCONT)
            worker.stdin.write("next\n")
            worker.stdin.flush()
            row = {"arm": name, "busy": busy, "round": number, **json.loads(worker.stdout.readline()), **same}
            for other in others[:busy]:
                other.send_signal(signal.SIGSTOP)
            print(table_text(COLUMNS, [row]).splitlines()[1], flush=True)
    for other in others:
        other.kill()
        other.wait()
    for worker in workers.values():
        worker.stdin.close()
        worker.wait()


if __name__ == "__main__":
    main()
