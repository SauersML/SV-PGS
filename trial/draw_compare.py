"""The new loop over a piece's records against the old one (``old_visits``): the same posterior, and ns a visit.

    python -m trial.draw_compare [REPEATS [SEED [LAW ...]]]

SAME: the mean square of the differences between both loops' averages in units of their own error, by quantity: 1 where they draw from the same law. SPEED: ns a visit and processor, both in turns."""
import os
import sys
import time

import numba
import numpy as np

from sv_pgs import effect_law, visits
from sv_pgs.piece_sweeps import _UNIT
from trial import before_visits, old_visits
from trial.draw_look import BEFORE, MEMBERS, PASSES, given, load, table_of


def new_of(fixed):
    """The new loop's arguments from the old one's."""
    own = list(fixed)
    *others, acting = own[12]
    with np.errstate(divide="ignore"):
        own[12], own[13] = visits.Laws(*others, np.stack([np.log1p(-acting), np.log(acting)], axis=1)), None
    return own


def as_now(own, many):
    """The arguments of ``visits.draw`` up to the numbers of passes, for the first ``many`` chains: it draws all it is given an owner for."""
    return *own[1:13], own[14][:many], *own[15:]


def moved_by(own, effect):
    """The records' products with the images of ``effect`` [chains, members] beside the covariates, [members, chains]."""
    signs, load, root = own[3], own[6][0], np.sqrt(own[17][0] / own[8][0])
    carried = signs * root * effect
    return ((signs * root) * (carried @ own[4][0][:, :MEMBERS].astype(np.float32) * np.float32(_UNIT) - (carried @ load) @ load.T)).T


def run(draw, own, chains, repeat, effect, found, seed=0):
    steps, own = effect.astype(np.float64), list(own)
    # The products with the residuals of the effects as they are now, as a read brings them to a piece.
    own[1] = (own[1] - moved_by(own, effect)).astype(np.float32)
    if draw is before_visits.draw:
        *others, chances = own[12]
        own[12] = before_visits.Laws(*others, chances)
    if draw is not old_visits.draw:
        keys = np.random.SeedSequence([5 + seed, repeat]).generate_state(chains).astype(np.int64)
        given_now = as_now(own, own[0].size)
        sides = np.ones(chains, dtype=np.float32),
    else:
        keys, given_now, sides = np.arange(chains) + 1000 * repeat + 10_000_000 * seed, own, ()
    used, began = time.process_time(), time.perf_counter()
    draw(*given_now, BEFORE, PASSES, keys, *sides, effect, steps, found)
    return time.perf_counter() - began, time.process_time() - used


def main():
    repeats, rng = int(sys.argv[1]) if len(sys.argv) > 1 else 40, np.random.default_rng(7)
    table, chains, names = table_of(rng), max(32, 2 * numba.get_num_threads()), (*visits.SUMS, *effect_law.TRAIT)
    seed, first = int(sys.argv[2]) if len(sys.argv) > 2 else 0, max(repeats // 8, 5)
    for law in sys.argv[3:] or ("few", "wide"):
        old = given(np.random.default_rng(8), table, chains, law)
        speed_alone = repeats == 0
        # One posterior for all chains, so that their scatter is that of the draws alone.
        old = list(old)
        old[1] = np.repeat(old[1][:, :1], chains, axis=1)
        new = new_of(old)
        averages, times = {}, {}
        for name, draw, own in () if speed_alone else (("old", old_visits.draw, old), ("new", visits.draw, new)):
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
        for at, name in enumerate(() if speed_alone else (*names, "effect", "its square")):
            a, b = (averages[own][:, at] for own in ("old", "new"))
            error = np.sqrt((a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1)) / chains)
            apart = (a.mean(axis=0) - b.mean(axis=0)) / np.where(error > 0.0, error, np.inf)
            whole = (a.sum(axis=1).mean() - b.sum(axis=1).mean()) / np.sqrt((a.sum(axis=1).var(ddof=1) + b.sum(axis=1).var(ddof=1)) / chains)
            print(f"SAME {law} {name}: mean square {np.mean(np.square(apart)):.3f} (expected {(chains - 1) / (chains - 2):.3f} or so), largest {np.abs(apart).max():.1f}; the sum over all records {whole:+.1f} errors apart, "
                  f"{a.sum(axis=1).mean():.6g} and {b.sum(axis=1).mean():.6g}; scatter {np.median(a.std(axis=0)):.3g} and {np.median(b.std(axis=0)):.3g}", flush=True)
        threads = numba.get_num_threads()
        for workers, many in ((1, 1), (threads, threads), (threads, 2 * threads)):
            numba.set_num_threads(workers)
            for trades in (True, False):
                said, some, busy = [], {}, {}
                for turn in range(60):
                    for name, draw, own in (("older", before_visits.draw, new), ("newer", visits.draw, new))[:: 1 if turn % 2 else -1]:
                        if os.environ.get("ONLY", name) != name:
                            continue  # a process of its own for each loop, as in trial.counted
                        here = list(own)
                        here[0] = np.arange(many)
                        if not trades:
                            here[9], here[10] = np.zeros(0, dtype=np.int64), np.zeros(2, dtype=np.int64)
                        effect, found = np.zeros((chains, MEMBERS), dtype=np.float32), np.empty((chains, len(names), MEMBERS))
                        spent, used = run(draw, here, chains, turn, effect, found)
                        some.setdefault(name, []).append(spent)
                        busy.setdefault(name, []).append(used / spent)
                for name, spent in some.items():
                    visit = 1e9 * workers / ((BEFORE + PASSES) * MEMBERS * many)
                    said.append(f"{name} {visit * min(spent):.0f} at best, {visit * np.median(spent):.0f} in the middle, {np.median(busy[name]):.1f} processors busy")
                print(f"SPEED {law} {many} chains on {workers} threads, {'with' if trades else 'no'} trades, ns a visit: {'; '.join(said)}; load {load()}", flush=True)
        numba.set_num_threads(threads)


if __name__ == "__main__":
    main()
