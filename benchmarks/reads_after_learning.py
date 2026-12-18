"""How many reads of the genotypes do a measured trait's chains need after its law is learned? COHORT STORE MINUTES

Fresh traits, one seed each, by the package's own learner and chains, which are looked at after each of ten reads. Bar, fixed before the numbers: the plan with the fewest reads whose r2 is at most .001 below that of
2 + 8 reads on average, with .0015 at the end of the mean's 90 % interval, and at most .005 in any trait, and whose 90 % intervals hold at most .01 fewer people's true score. What each kind of record explains
is read from the same states: its mean may lie at most half of its posterior's deviation from that of 2 + 8 reads (root mean square over traits and kinds)."""
import re, sys, time
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from benchmarks.averages import learn_on_genotypes as on
from benchmarks.judge import beyond
from benchmarks.prior_regions import SEED, ZERO_CODE, codes_of
from sv_pgs import law_learning, posterior_chains
from sv_pgs.visits import SUMS

READS, SEEN = 10, {"measured_0", "measured_1", "measured_2", "published_0", "published_1", "weak_0"}
PLANS = [(0, 1), (0, 2), (1, 2), (0, 3), (0, 4), (1, 4), (2, 4), (0, 6), (0, 8), (2, 8)]
cohort, store, minutes, began = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), time.perf_counter()
values = np.load(cohort / "traits.npz")
fresh = [name for name in values.files if not name.startswith(("genetic", "nothing")) and re.fullmatch(r"[a-z]+_?[a-z]*\d+", name) and name not in SEEN and values[name].ndim == 1 and np.unique(values[name][np.isfinite(values[name])]).size > 2]
kinds = {}
for name in sorted(fresh, key=lambda name: int(re.findall(r"\d+", name)[-1])):
    kinds.setdefault(name.rstrip("0123456789"), []).append(name)
order = [own[at] for at in range(max(map(len, kinds.values()))) for own in kinds.values() if at < len(own)]
print("all names:", *[name for name in values.files if not name.startswith("genetic")])
print("fresh measured traits, in this order:", *order, flush=True)
posterior_chains.READS, resized, seen = READS, posterior_chains.rescaled, []


def looked_at(moving, *rest):
    seen.append((moving.averages()[:, SUMS.index("mean")].astype(np.float32), np.array(moving.states(), dtype=np.float32)))
    resized(moving, *rest)


posterior_chains.rescaled = looked_at


def scored(problem, engine, effects):
    """The people outside the fit under each of the ``effects`` [any, records], beyond the covariates."""
    whole, order = (effects / engine.scales).astype(np.float32), np.argsort(engine.rows)
    scores = np.zeros((len(whole), problem.test.size))
    for part, codes in codes_of(problem.store, engine.rows[order], problem.test):
        scores += whole[:, order[part]] @ (codes.astype(np.float32) - np.float32(ZERO_CODE))
    return beyond(problem.covariates[problem.test], scores.T).T


rows, longest = {}, 0.0
for trait in order:
    here = time.perf_counter()
    if here - began + 1.1 * longest > 60 * minutes:
        print(f"no time left for {trait} and what comes after it")
        break
    with on.opened(cohort, store, trait) as problem:

        def work(engine):
            _design, columns, base = on.columns_of(problem, engine, [])
            truth = beyond(problem.covariates[problem.test], problem.genetic[problem.test])
            start = time.perf_counter()
            got = law_learning.learn(engine.trait, columns, base, seed=21)
            learned = time.perf_counter() - start
            got.chains.hold_at(np.stack([law["numbers"] for law in got.laws]))
            seen.clear()
            draws = np.empty((engine.rows.size, 16), dtype=np.float32)
            posterior = posterior_chains.sample_further(got.chains, draws, 21, burn=0)
            read = time.perf_counter() - start - learned
            assert len(seen) == READS
            both = scored(problem, engine, np.concatenate([one.reshape(-1, engine.rows.size) for pair in zip(*seen) for one in pair]))
            sums, states = both[: 2 * READS].reshape(READS, 2, -1), both[2 * READS :].reshape(READS, 16, -1)
            kind = problem.records["kind"][engine.rows]
            names, counts = np.unique(kind, return_counts=True)
            names = names[np.argsort(-counts)][:5]
            every = np.concatenate([one for _mean, one in seen])
            explained = np.stack([scored(problem, engine, np.where(kind == name, every, np.float32(0.0))).var(axis=1) for name in names]) / truth.var()  # [kinds, states]
            row = {}
            for burn, reads in PLANS:
                until = burn + reads
                halves = (until * sums[until - 1] - (burn * sums[burn - 1] if burn else 0.0)) / reads
                score = halves.mean(axis=0)
                kept = [burn + reads * (number + 1) // min(reads, 4) - 1 for number in range(min(reads, 4))]  # 64 states at most, as in a fit
                spread = states[kept].reshape(-1, truth.size).std(axis=0, ddof=1)
                row[burn, reads] = float(np.corrcoef(score, truth)[0, 1] ** 2), float(np.mean(np.abs(truth - score) <= 1.6449 * spread)), float(score @ truth / (score @ score)), float(np.mean(spread)), *(getattr(explained.reshape(names.size, READS, 16)[:, kept].reshape(names.size, -1), name)(axis=1) for name in ("mean", "std"))
            rows[trait] = row
            print(f"FIT {trait}: {engine.rows.size} records, {len(engine.stretches)} pieces, settled {got.verdict.settled}; learning {learned:.0f} s, ten reads {read:.0f} s, all {time.perf_counter() - here:.0f} s; r2, held by 90 % intervals: "
                  + ", ".join(f"{burn}+{reads} {own[0]:.4f} {own[1]:.3f}" for (burn, reads), own in row.items()), flush=True)

        try:
            on.on_genotypes(problem, SEED, work)
        except Exception as error:
            print(f"LOST {trait}: {type(error).__name__}: {str(error)[:300]}", flush=True)
    longest = max(longest, time.perf_counter() - here)
print(f"## {len(rows)} fresh traits; against 2 + 8 reads of 16 chains in pairs")
for plan in PLANS:
    lost = [row[plan][0] - row[2, 8][0] for row in rows.values()]
    error = stdev(lost) / len(lost) ** 0.5
    held = mean(row[plan][1] - row[2, 8][1] for row in rows.values())
    fits = mean(lost) >= -0.001 and mean(lost) - 1.645 * error >= -0.0015 and min(lost) >= -0.005 and held >= -0.01
    print(f"   {plan[0]} + {plan[1]}: r2 {mean(lost):+.5f} +- {error:.5f}, worst {min(lost):+.4f}; intervals hold {mean(row[plan][1] for row in rows.values()):.3f} of the people, {held:+.4f}; slope {mean(row[plan][2] for row in rows.values()):.3f}; "
          f"a person's spread {mean(row[plan][3] / row[2, 8][3] for row in rows.values()):.3f} times; {'PASSES' if fits else 'misses'}")
print("## what each kind explains, against 2 + 8 reads, in deviations of its posterior: root mean square and mean of the shifts, and the deviation itself, times")
for plan in PLANS:
    shift = np.concatenate([(row[plan][4] - row[2, 8][4])[row[2, 8][5] > 0] / row[2, 8][5][row[2, 8][5] > 0] for row in rows.values()])
    size = np.concatenate([(row[plan][5][row[2, 8][5] > 0] / row[2, 8][5][row[2, 8][5] > 0]) for row in rows.values()])
    print(f"   {plan[0]} + {plan[1]}: {np.sqrt(np.mean(shift**2)):.3f}, {np.mean(shift):+.3f} +- {np.std(shift) / shift.size**0.5:.3f}, {np.median(size):.3f}; {shift.size} of them; {'PASSES' if np.sqrt(np.mean(shift**2)) <= 0.5 else 'misses'}")
