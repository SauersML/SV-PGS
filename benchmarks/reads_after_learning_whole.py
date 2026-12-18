"""The same question at a million records, by whole fits of the package with two seeds: COHORT OUT PEOPLE. The chains are looked at after each of ten reads, none of which is left out.
Bar, fixed before the numbers: with 0 + 4 reads r2 is at most .001 below that with 2 + 8, as the mean of the seeds, and 90 % intervals hold at most .01 fewer people."""
import sys, time
from pathlib import Path

import numpy as np

from sv_pgs import fit_model, learned_fit, posterior_chains, stage2_wiring
from sv_pgs.artifact import load_model
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.dosage_store import DosageStore, StoreRowReader
from sv_pgs.visits import SUMS

READS, PLANS = 10, [(0, 1), (0, 2), (1, 2), (0, 3), (0, 4), (1, 4), (2, 4), (0, 6), (0, 8), (2, 8)]
folder, out, count = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
people, traits = np.load(folder / "cohort/people.npz"), np.load(folder / "cohort/traits.npz")
print("traits:", *traits.files, flush=True)
training, test = np.flatnonzero(people["training"])[:count], np.flatnonzero(~people["training"])
covariates, targets = people["covariates"], traits["quantitative"]
out.mkdir(parents=True)
np.savez(
    out / "cohort.npz", research_ids=np.array([f"person{person}" for person in training]), store_columns=training, covariates=covariates[training], covariate_names=people["covariate_names"],
    covariate_columns=np.ones((1, covariates.shape[1]), dtype=bool), targets=targets[training][:, None], training=np.ones((training.size, 1), dtype=bool), model_names=np.array(["quantitative"]),
    trait_types=np.array(["quantitative"]),
)
design = np.column_stack([np.ones(test.size), covariates[test]])
clean = lambda values: values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
truth = clean(traits["genetic_quantitative" if "genetic_quantitative" in traits.files else "genetic"][test])
resized, further, own_seed, seen = posterior_chains.rescaled, learned_fit.sample_further, fit_model.cohort_seed, []


def looked_at(moving, *rest):
    seen.append((moving.averages()[:, SUMS.index("mean")].astype(np.float32), np.array(moving.states(), dtype=np.float32)))
    resized(moving, *rest)


posterior_chains.READS, posterior_chains.rescaled = READS, looked_at
learned_fit.sample_further = lambda chains, draws, seed, **more: further(chains, draws, seed, burn=0, **more)
fitted, among = stage2_wiring.fit_from_samples, {}


def noted(gaussian, statistics, *rest, **more):
    among["rows"], among["scales"] = np.asarray(statistics.active_rows, dtype=np.int64), np.asarray(statistics.scales, dtype=np.float32)
    return fitted(gaussian, statistics, *rest, **more)


stage2_wiring.fit_from_samples = noted
found = {plan: [] for plan in PLANS}
for seed in (0, 1):
    seen.clear()
    fit_model.cohort_seed = lambda *given, seed=seed: own_seed(*given) + seed
    start = time.perf_counter()
    failed = fit_model.write_model(folder / "store", out / "cohort.npz", out / f"model{seed}", detect_compute_budget())
    print(f"FIT seed {seed}: {time.perf_counter() - start:.0f} s, failed {failed}, looked at {len(seen)} times", flush=True)
    if failed or len(seen) != READS:
        raise SystemExit(4)
    rows, own = among["rows"], load_model(out / f"model{seed}").scoring[0]
    at = np.searchsorted(rows, own.store_rows)
    assert (np.diff(rows) > 0).all() and np.array_equal(rows[at], own.store_rows)
    saved = np.zeros((1, rows.size), dtype=np.float32)
    saved[0, at] = own.coefficients / own.signed_scales
    vectors = np.concatenate([np.concatenate([*(one for one, _states in seen), *(states for _one, states in seen)]) / among["scales"], saved])
    scores = np.zeros((len(vectors), test.size))
    with DosageStore.open(folder / "store") as store:
        reader = StoreRowReader(store, test)
        for first in range(0, rows.size, 4096):
            part = slice(first, first + 4096)
            scores += vectors[:, part] @ (reader.read(rows[part]).astype(np.float32) - np.float32(127.0))
    scores = clean(scores.T).T
    sums, states, whole = scores[: 2 * READS].reshape(READS, 2, -1), scores[2 * READS : -1].reshape(READS, 16, -1), scores[-1]
    r2 = lambda own: float(np.corrcoef(own, truth)[0, 1] ** 2)
    print(f"  {rows.size} records, {training.size} people, {test.size} scored; the model's own effects {r2(whole):.5f}, all ten reads {r2(sums[-1].mean(axis=0)):.5f} (the same); each read by itself "
          + " ".join(f"{r2(((k + 1) * sums[k] - (k * sums[k - 1] if k else 0.0)).mean(axis=0)):.4f}" for k in range(READS)), flush=True)
    for burn, reads in PLANS:
        until = burn + reads
        halves = (until * sums[until - 1] - (burn * sums[burn - 1] if burn else 0.0)) / reads
        score, kept = halves.mean(axis=0), [burn + reads * (number + 1) // min(reads, 4) - 1 for number in range(min(reads, 4))]
        spread = states[kept].reshape(-1, truth.size).std(axis=0, ddof=1)
        found[burn, reads].append((r2(score), float(np.mean(np.abs(truth - score) <= 1.6449 * spread)), float(score @ truth / (score @ score)), float(np.mean(spread))))
last = np.array(found[2, 8])
for plan, own in found.items():
    own = np.array(own)
    less, held = (own - last)[:, 0], (own - last)[:, 1].mean()
    print(f"   {plan[0]} + {plan[1]}: r2 {' '.join(f'{value:.5f}' for value in own[:, 0])}, against 2 + 8 {less.mean():+.5f} ({' '.join(f'{value:+.5f}' for value in less)}); intervals hold {own[:, 1].mean():.3f}, {held:+.4f}; slope {own[:, 2].mean():.3f}; "
          f"a person's spread {np.mean(own[:, 3] / last[:, 3]):.3f} times; {'PASSES' if less.mean() >= -0.001 and held >= -0.01 else 'misses'}")
