"""Whether the older loop and the newer one draw the same numbers, bit for bit: the effects, steps and sums of a read, with and without trades.

    python -m trial.alike

ALIKE: how many numbers differ between the loops over all reads, and the largest difference."""
import numba
import numpy as np

from sv_pgs import effect_law, visits
from trial import before_visits
from trial.draw_compare import as_now, moved_by, new_of
from trial.draw_look import BEFORE, MEMBERS, PASSES, given, table_of

READS = 40


def main():
    numba.set_num_threads(1)
    names = (*visits.SUMS, *effect_law.TRAIT)
    old = list(given(np.random.default_rng(8), table_of(np.random.default_rng(7)), 1, "few"))
    old[1] = np.repeat(old[1][:, :1], 1, axis=1)
    own = new_of(old)
    *others, chances = own[12]
    loops = ((before_visits.draw, before_visits.Laws(*others, chances)), (visits.draw, own[12]))
    for trades in (True, False):
        differ, largest, told = np.zeros(3, dtype=np.int64), np.zeros(3), 0
        for turn in range(READS):
            answers = []
            for draw, laws in loops:
                effect, sums, here = np.zeros((1, MEMBERS), dtype=np.float32), np.zeros((1, len(names), MEMBERS)), list(own)
                here[1], here[12] = (own[1] - moved_by(own, effect)).astype(np.float32), laws
                if not trades:
                    here[9], here[10] = np.zeros(0, dtype=np.int64), np.zeros(2, dtype=np.int64)
                steps, keys = effect.astype(np.float64), np.random.SeedSequence([5, turn]).generate_state(1).astype(np.int64)
                draw(*as_now(here, 1), BEFORE, PASSES, keys, np.ones(1, dtype=np.float32), effect, steps, sums)
                answers.append((effect, steps, sums))
            told += np.count_nonzero(answers[0][0])
            for q, (older, newer) in enumerate(zip(*answers)):
                differ[q] += np.count_nonzero(older != newer)
                largest[q] = max(largest[q], np.abs(older.astype(np.float64) - newer).max())
        print(f"ALIKE {MEMBERS} records, {READS} reads, {'with' if trades else 'no'} trades: effects, steps, sums differ in {differ.tolist()} numbers, at most by {largest.tolist()}; {told} effects weren't 0", flush=True)


if __name__ == "__main__":
    main()
