"""When each processor begins and ends within one launch of the draws of a piece: how long it takes to wake, how long it waits for the last one, and what is done on one processor alone.

    python -m trial.when [REPEATS]

WHEN: milliseconds a launch, the middle one of all launches. EMPTY: a launch of a kernel that does nothing, after the calling thread worked alone for a while."""
import ctypes
import inspect
import os
import subprocess
import sys
import time

import numba
import numpy as np

from sv_pgs import effect_law, visits
from trial.draw_compare import moved_by, new_of
from trial.draw_look import BEFORE, MEMBERS, PASSES, given, load, table_of

library = ctypes.CDLL(None)
clock, processor = library.clock_gettime, library.sched_getcpu
clock.argtypes, clock.restype, processor.argtypes, processor.restype = [ctypes.c_int, ctypes.c_void_p], ctypes.c_int, [], ctypes.c_int
affinity = library.sched_setaffinity
affinity.argtypes, affinity.restype = [ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p], ctypes.c_int
WALL, OWN = 1, 3  # Linux' numbers of the clock that never goes back and of a thread's own time


def with_clocks():
    """``visits.draw`` with the times of each of its tasks, from its own source."""
    text = inspect.getsource(visits.draw)
    text = text[text.index("def draw(") :]
    for old, new in (
        ("def draw(tasks,", "def clocked(when, tasks,"),
        ("Each chain takes the random numbers of its key, a measured trait's the normal ones times its side, 1 or -1 (``keys``, ``sides``).\"\"\"\n", "Drawn.\"\"\"\n    clock(WALL, when[0, 0].ctypes)\n"),
        ("        s, block = np.int64(one) // blocks, np.int64(one) % blocks\n", "        s, block = np.int64(one) // blocks, np.int64(one) % blocks\n        clock(WALL, when[1 + np.int64(one), 0].ctypes)\n"),
        ("            choices[s, j] = _partner_count(partners[s, j])\n",
         "            choices[s, j] = _partner_count(partners[s, j])\n        clock(WALL, when[1 + np.int64(one), 1].ctypes)\n        when[1 + np.int64(one), 4, 0] = numba.get_thread_id()\n    after = 1 + lanes.shape[0] * blocks\n"),
        ("        k = tasks[one, 0]\n", "        k = tasks[one, 0]\n        clock(WALL, when[after + np.int64(one), 0].ctypes)\n        clock(OWN, when[after + np.int64(one), 2].ctypes)\n        when[after + np.int64(one), 4, 1] = processor()\n"),
        ("                steps[k, j] = np.float64(mine[j]) - steps[k, j]\n",
         "                steps[k, j] = np.float64(mine[j]) - steps[k, j]\n        clock(OWN, when[after + np.int64(one), 3].ctypes)\n        clock(WALL, when[after + np.int64(one), 1].ctypes)\n        when[after + np.int64(one), 4, 0] = numba.get_thread_id()\n"),
    ):
        assert text.count(old) == 1 or "s, block" in old or "choices" in old, (old, text.count(old))
        text = text.replace(old, new)
    if "    after = " not in text:  # one loop alone
        text = text.replace("    for one in numba.prange(tasks.shape[0]):\n", "    after = 1\n    for one in numba.prange(tasks.shape[0]):\n")
    text += "    clock(WALL, when[0, 1].ctypes)\n"
    names = dict(vars(visits), clock=clock, processor=processor, WALL=WALL, OWN=OWN, numba=numba)
    exec(text, names)
    return numba.njit(parallel=True, nogil=True)(names["clocked"])


@numba.njit(parallel=True, nogil=True)
def empty(when):
    clock(WALL, when[0, 0].ctypes)
    for one in numba.prange(when.shape[0] - 1):
        clock(WALL, when[1 + np.int64(one), 0].ctypes)
    clock(WALL, when[0, 1].ctypes)


@numba.njit(parallel=True, nogil=True)
def _bind(masks, said):
    for one in numba.prange(masks.shape[0]):
        said[one, 0], said[one, 1] = affinity(0, masks.shape[1], masks[one].ctypes), numba.get_thread_id()


ALL = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []


def bind(how):
    """``free``: every thread may run on all processors. ``workers``: each but the calling one has one of its own. ``each``: the calling one too."""
    threads = numba.get_num_threads()
    masks = np.zeros((threads, 128), dtype=np.uint8)  # 1,024 processors, as in the C library
    for one in range(threads):
        for place in ALL if how == "free" or (how in ("workers", "nudge") and one == 0) else [ALL[one]]:
            masks[one, place // 8] |= 1 << place % 8
    said = np.full((threads, 2), -1, dtype=np.int64)
    _bind(masks, said)
    assert not said[:, 0].any() and len(set(said[:, 1])) == threads, said


def nudge():
    """The calling thread goes to the processor that no worker has, and may leave it again."""
    if processor() != ALL[0]:
        os.sched_setaffinity(0, {ALL[0]})
        os.sched_setaffinity(0, ALL)


def seconds(pairs):
    return pairs[..., 0] + 1e-9 * pairs[..., 1]


def main(beside=""):
    repeats, threads = int(sys.argv[1]) if len(sys.argv) > 1 else 60, numba.get_num_threads()
    print(f"MACHINE threads {threads}, waiting {os.environ.get('OMP_WAIT_POLICY')}, spins {os.environ.get('GOMP_SPINCOUNT')}, members {MEMBERS}, load {load()}", flush=True)
    chains = 2 * threads
    own, clocked = new_of(given(np.random.default_rng(8), table_of(np.random.default_rng(7)), chains, "few")), with_clocks()
    blocks = -(-MEMBERS // visits.BLOCK) if "_partner_count(partners" in inspect.getsource(visits.draw) else 0
    for many, how in [(many, how) for many in (threads, chains) for how in (os.environ["PINS"].split() if "PINS" in os.environ else [""])]:
        if how:
            bind(how)
        said = {}
        for turn in range(repeats + 3):
            effect, found = np.zeros((chains, MEMBERS), dtype=np.float32), np.zeros((chains, len(visits.SUMS) + len(effect_law.TRAIT), MEMBERS))
            steps, here = effect.astype(np.float64), list(own)
            here[0] = visits._tasks(np.arange(many), own[13].which[own[14]])
            # Work of the calling thread alone before a launch, as a read has it, long enough that the others sleep.
            here[1] = (own[1] - moved_by(own, effect)).astype(np.float32)
            when, keys = np.zeros((1 + blocks + many, 5, 2), dtype=np.int64), np.random.SeedSequence([5, turn]).generate_state(chains).astype(np.int64)
            used, began = time.process_time(), time.perf_counter()
            if how == "nudge":
                nudge()
            clocked(when, *here, BEFORE, PASSES, keys, np.ones(chains, dtype=np.float32), effect, steps, found)
            wall, used = time.perf_counter() - began, time.process_time() - used
            if turn < 3:
                continue
            start, stop = seconds(when[:, 0]), seconds(when[:, 1])
            first, tasks = slice(1, 1 + blocks), slice(1 + blocks, None)
            if not blocks:
                start[first.start - 1], stop, first = start[0], np.append(stop, start[0]), slice(-1, None)
                start = np.append(start, start[0])
                tasks = slice(1, 1 + many)
            opened, alone = stop[first].max(), seconds(when[tasks, 3]) - seconds(when[tasks, 2])
            who = when[tasks, 4, 0]
            begins = np.array([start[tasks][who == one].min() for one in np.unique(who)])
            ends = np.array([stop[tasks][who == one].max() for one in np.unique(who)])
            long = stop[tasks] - start[tasks]
            for name, value in {
                "whole": wall, "processors busy": used / wall / 1e3, "before the first loop": start[first].min() - start[0], "first loop": opened - start[first].min(), "its work": (stop[first] - start[first]).sum(),
                "its threads": len(np.unique(when[first, 4, 0])) / 1e3, "wake, first": begins.min() - opened, "wake, middle": np.median(begins) - opened, "wake, last": begins.max() - opened,
                "a task, shortest": long.min(), "a task, middle": np.median(long), "a task, longest": long.max(), "own time of a task, middle": np.median(alone), "own time, longest": alone.max(),
                "without a processor, a task": (long - alone).mean(), "idle after its last task, mean": (ends.max() - ends).mean(), "after the last task": stop[0] - ends.max(), "around the kernel": wall - (stop[0] - start[0]),
                "threads at work": len(begins) / 1e3, "processors at work": len(np.unique(when[tasks, 4, 1])) / 1e3,
            }.items():
                said.setdefault(name, []).append(1e3 * value)
        print(f"WHEN{beside} {how} {many} chains on {threads} threads: " + "; ".join(f"{name} {np.median(values):.3f} ({np.quantile(values, 0.9):.3f})" for name, values in said.items()) + f"; load {load()}", flush=True)
    for alone in (0.0, 1e-5, 1e-4, 1e-3, 1e-2):
        waits, all_of_it = [], []
        for _ in range(repeats + 3):
            when, until = np.zeros((1 + threads, 5, 2), dtype=np.int64), time.perf_counter() + alone
            while time.perf_counter() < until:
                pass
            empty(when)
            waits.append(np.sort(seconds(when[1:, 0]) - seconds(when[0, 0])))
            all_of_it.append(seconds(when[0, 1]) - seconds(when[0, 0]))
        middle = 1e6 * np.median(waits[3:], axis=0)
        print(f"EMPTY after {1e6 * alone:.0f} microseconds alone: the threads begin after {middle[0]:.0f}, {middle[len(middle) // 2]:.0f} and {middle[-1]:.0f} microseconds, all is over after {1e6 * np.median(all_of_it[3:]):.0f}", flush=True)


if __name__ == "__main__":
    main()
    if "BESIDE" in os.environ:
        busy = subprocess.Popen([sys.executable, "-c", "while True: pass"])
        try:
            main(" beside a busy program,")
        finally:
            busy.kill()
            busy.wait()
