"""The two ways along the table's rows alone, one thread: ns a member and pass for the loops before and now, and which instructions they came to.

    python -m trial.rows"""
import re
import time

import numba
import numpy as np

from sv_pgs import visits
from trial import before_visits
from trial.draw_look import MEMBERS, load, table_of

BLOCK, SMALL = visits.BLOCK, np.float32
BLOCKS = -(-MEMBERS // BLOCK)


@numba.njit(nogil=True)
def now(times, table, taken, moved, sums):
    members = moved.shape[0]
    steps, left, units, own = np.zeros(members, dtype=np.int16), np.zeros(members, dtype=SMALL), np.zeros(BLOCKS, dtype=SMALL), np.zeros(BLOCK, dtype=np.int16)
    for _ in range(times):
        for block in range(BLOCKS):
            first, end = visits._border(members, block), visits._border(members, block + 1)
            visits._tell(table, first, end, steps, units, sums, moved)
            units[block] = visits._in_whole_numbers(taken[first:end], left[first:end], own)
            visits._move_on(table, first, end, own, units[block], moved)
            for r in range(end - first):
                steps[first + r] = own[r]


@numba.njit(nogil=True)
def before(times, table, taken, moved, sums):
    members = moved.shape[0]
    steps = np.zeros(members, dtype=SMALL)
    for _ in range(times):
        for block in range(BLOCKS):
            first, end = visits._border(members, block), visits._border(members, block + 1)
            before_visits._tell(table, first, end, steps, sums, moved)
            before_visits._move_on(table, first, taken[first:end], moved)
            for r in range(end - first):
                steps[first + r] = taken[first + r]


def main():
    numba.set_num_threads(1)
    rng, passes = np.random.default_rng(5), 11
    tables = [table_of(np.random.default_rng(turn)) for turn in range(4)]  # another one each time, as in a read: none is in the nearest cache
    taken, said = (1e-5 * rng.standard_normal(MEMBERS)).astype(SMALL), {}
    for turn in range(200):
        for name, loop in (("before", before), ("now", now)):
            moved, sums, began = np.zeros(MEMBERS, dtype=SMALL), np.empty((BLOCK, 8), dtype=SMALL), time.perf_counter()
            loop(passes, tables[turn % 4], taken, moved, sums)
            said.setdefault(name, []).append(1e9 * (time.perf_counter() - began) / passes / MEMBERS)
            said.setdefault(name + "'s sum", []).append(float(moved.sum()))
    print("ROWS", MEMBERS, "; ".join(f"{name} {np.min(values):.1f} at best, {np.median(values):.1f} in the middle" for name, values in said.items() if "sum" not in name), "; sums", said["before's sum"][-1], said["now's sum"][-1], "; load", load(), flush=True)
    for kernel in (visits._tell, visits._move_on):
        (text,) = kernel.inspect_asm().values()
        found = {}
        for word in re.findall(r"^\s+(v?p?[a-z0-9]+)\s", text, re.M):
            found[word] = found.get(word, 0) + 1
        print("ASM", kernel.py_func.__name__, {word: count for word, count in sorted(found.items(), key=lambda item: -item[1])[:14]}, "madd", sum(count for word, count in found.items() if "madd" in word and "wd" in word), flush=True)


if __name__ == "__main__":
    main()
