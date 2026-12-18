"""The new loop over a piece's records against the old one (``old_visits``): the same posterior, and ns a visit.

    python -m trial.draw_compare [REPEATS [SEED [LAW ...]]]

SAME: the mean square of the differences between both loops' averages in units of their own error, by quantity: 1 where they draw from the same law. SPEED: ns a visit and processor, both in turns."""
import sys
import time

import numba
import numpy as np

from sv_pgs import effect_law, visits
from sv_pgs.piece_sweeps import _UNIT
from trial import before_visits, old_visits, whole_visits
from trial.draw_look import BEFORE, MEMBERS, PASSES, given, load, table_of


def new_of(fixed):
    """The new loop's arguments from the old one's."""
    own = list(fixed)
    own[12], own[13] = visits.Laws(*own[12]), visits.all_measured(1, MEMBERS)
    return own


def moved_by(own, effect):
    """The records' products with the images of ``effect`` [chains, members] beside the covariates, [members, chains]."""
    signs, load, root = own[3], own[6][0], np.sqrt(own[17][0] / own[8][0])
    carried = signs * root * effect
    return ((signs * root) * (carried @ own[4][0][:, :MEMBERS].astype(np.float32) * np.float32(_UNIT) - (carried @ load) @ load.T)).T


def run(draw, own, chains, repeat, effect, found, seed=0):
    steps, own = effect.astype(np.float64), list(own)
    # The products with the residuals of the effects as they are now, as a read brings them to a piece.
    own[1] = (own[1] - moved_by(own, effect)).astype(np.float32)
    if draw is not old_visits.draw:
        keys = np.random.SeedSequence([5 + seed, repeat]).generate_state(chains).astype(np.int64)
        row = own[13].which[own[14]]
        given_now = before_visits._tasks(own[0], row) if draw in (before_visits.draw, whole_visits.draw) else visits._tasks(own[0], row, own[14]), *own[1:]
        sides = np.ones(chains, dtype=np.float32),
    else:
        keys, given_now, sides = np.arange(chains) + 1000 * repeat + 10_000_000 * seed, own, ()
    used, began = time.process_time(), time.perf_counter()
    draw(*given_now, BEFORE, PASSES, keys, *sides, effect, steps, found)
    return time.perf_counter() - began, time.process_time() - used


def main():
    repeats, rng = int(sys.argv[1]) if len(sys.argv) > 1 else 40, np.random.default_rng(7)
    table, chains, names = table_of(rng), max(32, 4 * numba.get_num_threads()), (*visits.SUMS, *effect_law.TRAIT)
    seed, first = int(sys.argv[2]) if len(sys.argv) > 2 else 0, max(repeats // 8, 5)
    for law in sys.argv[3:] or ("few", "wide"):
        old = given(np.random.default_rng(8), table, chains, law)
        # One posterior for all chains, so that their scatter is that of the draws alone.
        old = list(old)
        old[1] = np.repeat(old[1][:, :1], chains, axis=1)
        new = new_of(old)
        averages, times = {}, {}
        for name, draw, own in (("old", old_visits.draw, old), ("new", visits.draw, new)):
            effect, found = np.zeros((chains, MEMBERS), dtype=np.float32), np.empty((chains, len(names), MEMBERS))
            sums, states, spent = np.zeros((chains, len(names), MEMBERS)), np.zeros((chains, 2, MEMBERS)), []
            for repeat in range(repeats + first):
                spent.append(run(draw, own, chains, repeat, effect, found, seed)[0])
                if not np.isfinite(found).all() or not np.isfinite(effect).all():
                    print("NOT FINITE", law, name, repeat, np.argwhere(~np.isfinite(found))[:5].tolist(), flush=True)
                    break
                if repeat >= first:
                    sums += found / PASSES
                    states += np.stack([effect, np.square(effect)], axis=1)
            averages[name], times[name] = np.concatenate([sums, states], axis=1) / repeats, spent[2:]
        for at, name in enumerate((*names, "effect", "its square")):
            a, b = (averages[own][:, at] for own in ("old", "new"))
            error = np.sqrt((a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1)) / chains)
            apart = (a.mean(axis=0) - b.mean(axis=0)) / np.where(error > 0.0, error, np.inf)
            whole = (a.sum(axis=1).mean() - b.sum(axis=1).mean()) / np.sqrt((a.sum(axis=1).var(ddof=1) + b.sum(axis=1).var(ddof=1)) / chains)
            print(f"SAME {law} {name}: mean square {np.mean(np.square(apart)):.3f} (expected {(chains - 1) / (chains - 2):.3f} or so), largest {np.abs(apart).max():.1f}; the sum over all records {whole:+.1f} errors apart, "
                  f"{a.sum(axis=1).mean():.6g} and {b.sum(axis=1).mean():.6g}; scatter {np.median(a.std(axis=0)):.3g} and {np.median(b.std(axis=0)):.3g}", flush=True)
        threads = numba.get_num_threads()
        for workers, many in [(workers, many) for workers in sorted({1, threads}) for many in (1, 2, 4, 8) if workers * many <= chains]:
            numba.set_num_threads(workers)
            visits.all_workers = lambda workers=workers: workers
            for trades in (True, False) if many == 1 else (True,):
                said, some, busy, last = [], {}, {}, {}
                for turn in range(12):
                    for name, draw, own in (("whole table", whole_visits.draw, new), ("before", before_visits.draw, new), ("new", visits.draw, new)):
                        here = list(own)
                        here[0] = np.arange(workers * many)
                        if not trades:
                            here[9], here[10] = np.zeros(0, dtype=np.int64), np.zeros(2, dtype=np.int64)
                        effect, found = np.zeros((chains, MEMBERS), dtype=np.float32), np.zeros((chains, len(names), MEMBERS))
                        spent, used = run(draw, here, chains, turn, effect, found)
                        some.setdefault(name, []).append(spent)
                        busy.setdefault(name, []).append(used / spent)
                        last[name] = effect, found
                for name, spent in some.items():
                    visit = 1e9 / ((BEFORE + PASSES) * MEMBERS * many)
                    said.append(f"{name} {visit * min(spent):.0f} at best, {visit * np.median(spent):.0f} in the middle, {np.median(busy[name]):.1f} processors busy")
                same = all(np.array_equal(one, other) for one, other in zip(last["before"], last["new"]))
                print(f"SPEED {law} {workers * many} chains on {workers} threads, {'with' if trades else 'no'} trades, ns a visit: {'; '.join(said)}; the same bits {same}; load {load()}", flush=True)
        numba.set_num_threads(threads)


if __name__ == "__main__":
    main()
