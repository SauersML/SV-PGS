"""Do two copies of one loop take the same time? The package's loop, two copies of its file and the loop before it, all as they are, in turns.

    ORDER=NAME,NAME,... python -m trial.arms

ARMS: ns a visit and processor, and each arm's time over the package's in the same turn (middle, and the quarters). ORDER: in which order the arms are loaded and take turns."""
import os
import time

import numba
import numpy as np

from sv_pgs import effect_law, visits
from trial import copy_a, copy_b, old_copy, single_a, single_b
from trial.draw_compare import moved_by, new_of
from trial.draw_look import BEFORE, MEMBERS, PASSES, given, load, table_of

TURNS = 80


def main():
    names, threads = (*visits.SUMS, *effect_law.TRAIT), numba.get_num_threads()
    chains = max(32, 2 * threads)
    old = list(given(np.random.default_rng(8), table_of(np.random.default_rng(7)), chains, "few"))
    old[1] = np.repeat(old[1][:, :1], chains, axis=1)
    own = new_of(old)
    *others, chances = own[12]

    def told(loop):
        return loop.Laws(*others, chances if "chances" in loop.Laws._fields else np.exp(chances[:, 1]))

    arms = {
        "package": (visits.draw, own[12]), "copy": (copy_a.draw, copy_a.Laws(*own[12])), "other copy": (copy_b.draw, copy_b.Laws(*own[12])),
        "single loop": (single_a.draw, told(single_a)), "other single": (single_b.draw, told(single_b)),
        "before": (old_copy.draw, old_copy.Laws(*others, np.exp(chances[:, 1]))),
    }
    order = os.environ["ORDER"].split(",")
    assert sorted(order) == sorted(arms), order
    for workers, many in ((1, 1), (threads, threads), (threads, 2 * threads)):
        numba.set_num_threads(workers)
        spent = {name: [] for name in arms}
        for turn in range(TURNS + 3):
            first = turn % len(order)
            for name in order[first:] + order[:first]:
                draw, laws = arms[name]
                effect, found, here = np.zeros((chains, MEMBERS), dtype=np.float32), np.zeros((chains, len(names), MEMBERS)), list(own)
                here[1], here[12] = (own[1] - moved_by(own, effect)).astype(np.float32), laws
                steps, keys = effect.astype(np.float64), np.random.SeedSequence([5, turn]).generate_state(chains).astype(np.int64)
                given_now = visits._tasks(np.arange(many), own[13].which[own[14]]), *here[1:]
                began = time.perf_counter()
                draw(*given_now, BEFORE, PASSES, keys, np.ones(chains, dtype=np.float32), effect, steps, found)
                spent[name].append(time.perf_counter() - began)
        visit = 1e9 * workers / ((BEFORE + PASSES) * MEMBERS * many)
        said = {name: np.array(took[3:]) for name, took in spent.items()}
        for name, took in said.items():
            low, middle, high = np.quantile(took / said["package"], [0.25, 0.5, 0.75])
            print(f"ARMS order {order[0]} first, {MEMBERS} records, {many} chains on {workers} threads, {name}: {visit * took.min():.0f} at best, {visit * np.median(took):.0f} in the middle; "
                  f"over the package {middle:.3f} ({low:.3f} to {high:.3f}); load {load()}", flush=True)
    numba.set_num_threads(threads)
    for name in order:
        kernel = arms[name][0]
        (made,) = kernel.overloads.values()
        print(f"ARMS {name}: its code lies at {made.library.get_pointer_to_function(made.fndesc.llvm_cpython_wrapper_name):#x}", flush=True)


if __name__ == "__main__":
    main()
