"""Does the log evidence's slope stay lower after a step of the law, or does it come back while the effects follow? python -m benchmarks.averages.slope_shift COHORT STORE TRAIT...

Each start's law is learned until the trait has settled. Then it is held, shifted by one stated error in the direction in which it moved over the last quarter of its rounds, held, put back, held,
and shifted the other way. Printed is the slope along the shift in every read, less that at rest. The information says that it falls by ``forecast`` at once and stays there."""
import sys
from pathlib import Path

import numpy as np

from benchmarks.averages.learn_on_genotypes import columns_of, on_genotypes, opened
from benchmarks.prior_regions import SEED
from sv_pgs import effect_law
from sv_pgs.law_learning import STARTS, learn

REST, BURN, HELD = 16, 4, 12
as_it_is = effect_law.Update.found


def found_and_way(update):
    told, quarter = as_it_is(update), max(len(update.late) // 2, 1)  # of all rounds, for `late` are their second half
    return {**told, "went": update.late[-1][0] - update.late[-1 - quarter][0]}


effect_law.Update.found = found_and_way
cohort, store = Path(sys.argv[1]), Path(sys.argv[2])
for trait in sys.argv[3:]:
    with opened(cohort, store, trait) as problem:

        def work(engine):
            _design, columns, base = columns_of(problem, engine, [])
            learnt = learn(engine.main, engine.moments[0], columns, base, seed=11)
            starts, laws, every = learnt.chains, learnt.laws, range(len(engine.stretches))
            print(f"SHIFT {trait} settled {learnt.verdict.settled} after {laws[0]['rounds']} rounds, drift {learnt.verdict.drift:.2f}; away {[law['away'] for law in laws]}", flush=True)
            shifts, forecasts = [], []
            for name, law in zip(STARTS, laws):
                whole, went = effect_law.positive(law["matrix"]), law["went"]
                shift = went * min(1.0 / np.sqrt(max(went @ whole @ went, 1e-300)), 1.0 / np.abs(went).max())
                shifts.append(shift)
                forecasts.append(float(shift @ whole @ shift))
                print(f"SHIFT   {name}: numbers {np.round(law['numbers'], 2).tolist()} shift {np.round(shift, 3).tolist()} forecast {forecasts[-1]:.2f}", flush=True)

            def slopes(turn, reads):
                """[reads, starts, halves]"""
                starts.hold_at([law["numbers"] + turn * shift for law, shift in zip(laws, shifts)])
                told = np.empty((reads, len(laws), 2))
                for read in range(reads):
                    starts.read(every)
                    for start, own in enumerate(starts.slopes(every, starts._parts)):
                        told[read, start] = sum(piece.sum(axis=1) for piece in own) @ shifts[start]
                return told

            rest = slopes(0.0, REST)[BURN:]
            noise = rest.mean(axis=2).std(axis=0, ddof=1)
            for start, name in enumerate(STARTS):
                print(f"SHIFT   {name} at rest: slope {rest[:, start].mean():.2f}, one read's standard deviation {noise[start]:.2f}")
            for label, turn in (("shifted", 1.0), ("put back", 0.0), ("shifted the other way", -1.0), ("put back again", 0.0)):
                own = slopes(turn, HELD).mean(axis=2) - rest.mean(axis=(0, 2))
                for start, name in enumerate(STARTS):
                    first, later = own[:3, start].mean(), own[6:, start].mean()
                    print(f"SHIFT   {name} {label}: forecast {-turn * forecasts[start]:+.2f} | reads 1 to 3 {first:+.2f} (error {noise[start] * np.sqrt(1 / 3 + 1 / len(rest)):.2f}) | 7 to 12 {later:+.2f} (error {noise[start] * np.sqrt(1 / 6 + 1 / len(rest)):.2f}) | each {np.round(own[:, start], 2).tolist()}", flush=True)

        on_genotypes(problem, SEED, work)
