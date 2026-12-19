"""Instructions and cycles a visit of the draws, counted by the processor: the older loop and the newer one, with and without trades.

    python -m trial.counted

COUNTED: one chain on one thread; what a pass adds, from reads of PASSES and of twice as many, and what a read costs beside its passes. Only the program's own instructions, not the system's."""
import ctypes
import fcntl
import os
import struct

import numba
import numpy as np

from sv_pgs import effect_law, visits
from trial import before_visits
from trial.draw_compare import as_now, moved_by, new_of
from trial.draw_look import BEFORE, MEMBERS, PASSES, given, load, table_of

OPEN, ENABLE, DISABLE, RESET = 298, 0x2400, 0x2401, 0x2403  # Linux on x86-64: the call's number and what the counter is told
CYCLES, INSTRUCTIONS = 0, 1


def counter(what):
    """A counter of this thread, without the system's own work: bits 0, 5 and 6 are off at first, no kernel, no hypervisor."""
    told = ctypes.create_string_buffer(struct.pack("IIQQQQQIIQ", 0, 64, what, 0, 0, 0, 1 | 1 << 5 | 1 << 6, 0, 0, 0), 64)
    library = ctypes.CDLL(None, use_errno=True)
    number = library.syscall(OPEN, told, 0, -1, -1, 0)
    if number < 0:
        raise SystemExit(f"COUNTED not possible here: {os.strerror(ctypes.get_errno())}")
    return number


def main():
    counters = [counter(CYCLES), counter(INSTRUCTIONS)]
    numba.set_num_threads(1)
    names = (*visits.SUMS, *effect_law.TRAIT)
    old = list(given(np.random.default_rng(8), table_of(np.random.default_rng(7)), 1, "few"))
    old[1] = np.repeat(old[1][:, :1], 1, axis=1)
    own = new_of(old)
    *others, chances = own[12]
    print(f"COUNTED {MEMBERS} records, {own[9].size} of them linked, {own[11][0].any(axis=1).sum()} with a partner, load {load()}", flush=True)
    for name, draw, laws in (("older loop", before_visits.draw, before_visits.Laws(*others, chances)), ("newer loop", visits.draw, own[12])):
        if os.environ.get("ONLY", name.split()[0]) != name.split()[0]:
            continue  # the loop called second in a process seems to carry a fixed extra a launch, so each has a process of its own
        for trades in (True, False):
            found = {}
            for passes in (PASSES, 2 * PASSES):
                counts = []
                for turn in range(25):
                    effect, sums, here = np.zeros((1, MEMBERS), dtype=np.float32), np.zeros((1, len(names), MEMBERS)), list(own)
                    here[1], here[12] = (own[1] - moved_by(own, effect)).astype(np.float32), laws
                    if not trades:
                        here[9], here[10] = np.zeros(0, dtype=np.int64), np.zeros(2, dtype=np.int64)
                    steps, keys = effect.astype(np.float64), np.random.SeedSequence([5, turn]).generate_state(1).astype(np.int64)
                    given_now = as_now(here, 1)
                    for one in counters:
                        fcntl.ioctl(one, RESET, 0)
                        fcntl.ioctl(one, ENABLE, 0)
                    draw(*given_now, BEFORE, passes, keys, np.ones(1, dtype=np.float32), effect, steps, sums)
                    for one in counters:
                        fcntl.ioctl(one, DISABLE, 0)
                    counts.append([struct.unpack("Q", os.read(one, 8))[0] for one in counters])
                found[passes] = np.median(counts[5:], axis=0)  # the first ones compile and warm the cache
            a_pass = (found[2 * PASSES] - found[PASSES]) / (PASSES * MEMBERS)
            once = (found[PASSES] - (BEFORE + PASSES) * MEMBERS * a_pass) / MEMBERS
            print(f"COUNTED {name}, {'with' if trades else 'no'} trades: a visit {a_pass[1]:.0f} instructions, {a_pass[0]:.0f} cycles; once a read and record {once[1]:.0f} instructions, {once[0]:.0f} cycles", flush=True)


if __name__ == "__main__":
    main()
