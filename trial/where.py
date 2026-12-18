"""What a chain's read of a piece costs once and what each pass costs, one thread, ns a member; and once alone what is done once.

    python -m trial.where"""
import numba
import numpy as np

from sv_pgs import effect_law, visits
from trial import draw_compare
from trial.draw_look import MEMBERS, given, load, table_of
from trial.parts import clocked

SMALL = np.float32


@numba.njit(nogil=True)
def slopes_alone(times, rates, stretches, terms, least, seen, sums):
    for _ in range(times):
        visits._slopes(rates, stretches, terms, least, seen, sums)


@numba.njit(nogil=True)
def close_alone(times, table, load, lanes, close):
    for _ in range(times):
        for first in range(0, table.shape[0], visits.BLOCK):
            visits._close(table, load, lanes, first, close[first : first + visits.BLOCK])


@numba.njit(nogil=True)
def logs_alone(times, values, found):
    for _ in range(times):
        for j in range(values.shape[0]):
            omega = values[j]
            found[j] = np.sqrt(omega) + np.log1p(-0.1 * omega) + np.log(0.1 * omega) + np.log(omega) + np.exp(-omega)


def main():
    numba.set_num_threads(1)
    table = table_of(np.random.default_rng(7))
    for law in ("few", "wide"):
        own = draw_compare.new_of(given(np.random.default_rng(8), table, 4, law))
        for chains in (1, 4):
            for trades in (True, False):
                here, said = list(own), []
                here[0] = np.arange(chains)
                if not trades:
                    here[9], here[10] = np.zeros(0, dtype=np.int64), np.zeros(2, dtype=np.int64)
                effect, found = np.zeros((4, MEMBERS), dtype=SMALL), np.empty((4, len(visits.SUMS) + len(effect_law.TRAIT), MEMBERS))
                for passes in (1, 10, 100):
                    draw_compare.PASSES = passes
                    said.append(1e9 * np.median([draw_compare.run(visits.draw, here, 4, turn, effect, found)[0] for turn in range(30)]) / MEMBERS / chains)
                each = (said[2] - said[1]) / 90
                print(f"WHERE {law} {chains} chains, {'with' if trades else 'no'} trades: a read of 1, 10 and 100 passes and one before {said[0]:.0f}, {said[1]:.0f}, {said[2]:.0f} ns a member; "
                      f"a pass {each:.1f}, once a read {said[1] - 11 * each:.0f}; load {load()}", flush=True)
    rng, nodes, numbers = np.random.default_rng(3), 24, len(effect_law.TRAIT)
    terms, seen = rng.random((MEMBERS, visits.KINDS, nodes)).astype(SMALL), rng.random((MEMBERS, 2, nodes)).astype(SMALL)
    print(f"ONCE slopes {clocked(slopes_alone, rng.random((numbers, nodes)).astype(SMALL), rng.random((numbers, nodes)).astype(SMALL), terms, rng.random(MEMBERS).astype(SMALL), seen, np.empty((numbers, MEMBERS))):.0f} ns a member for "
          f"{numbers} numbers; close {clocked(close_alone, table, (0.003 * rng.standard_normal((MEMBERS, 16))).astype(SMALL), 16, np.empty((MEMBERS, visits.BLOCK), dtype=SMALL)):.0f}; five functions {clocked(logs_alone, rng.random(MEMBERS), np.empty(MEMBERS)):.0f}", flush=True)


if __name__ == "__main__":
    main()
