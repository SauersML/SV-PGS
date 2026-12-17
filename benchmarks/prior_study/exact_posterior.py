"""The exact posterior means of the study's traits under the true prior, with the SVs and without them (benchmarks/results/exact_posterior).

    python -m benchmarks.prior_study.exact_posterior COHORT all|EUR FIRST_SEED SEEDS SWEEPS CHAINS WORKERS COMMIT OUT.tsv

It takes the drawn traits of ``traits`` with their noise, so each row can be compared with the fit of the same seed, and reads no fit.
The posterior is sampled: every record in turn has an effect or none, and an effect can move to a record in LD with its own.
``chains_apart`` is the variance of the difference between two chains' scores per variance of the true genetic value.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
from scipy import linalg

from benchmarks.prior_study import arms
from benchmarks.summarize import FITS, table_text

root, trained, commit, out_path = Path(sys.argv[1]), sys.argv[2], sys.argv[8], Path(sys.argv[9])
FIRST, SEEDS, SWEEPS, CHAINS, WORKERS = (int(v) for v in sys.argv[3:8])
PEOPLE, SCENARIO, UNIT, STRENGTHS = 10_000, "sv_10_often", 127.0, (0.008,)
clock = time.time()
say = lambda *a: print(f"[{time.time() - clock:6.0f} s]", *a, flush=True)

samples = np.load(root / "samples.npz")
names = [str(n) for n in samples["group_names"]]
group, is_test = samples["group"], samples["is_test"]
held, everyone = np.flatnonzero(is_test), np.flatnonzero(~is_test)
eligible = ~is_test & ((trained == "all") | (group == (names.index(trained) if trained != "all" else 0)))
cohort = arms.Cohort.open(root, "truth", PEOPLE, trained)
train = cohort.training
assert np.array_equal(held, cohort.test)
codes = np.load(root / "observed_truth.npy", mmap_mode="r")
count = codes.shape[0]
mean_all, var_all = np.empty(count), np.empty(count)
x_train, x_held = np.empty((count, PEOPLE), np.float32), np.empty((count, held.size), np.float32)
for a in range(0, count, 2048):
    block = np.asarray(codes[a:a + 2048])
    b = block[:, everyone].astype(np.float32) / np.float32(UNIT)
    mean_all[a:a + 2048], var_all[a:a + 2048] = b.mean(axis=1), b.var(axis=1)
    x_train[a:a + 2048] = block[:, train].astype(np.float32) / np.float32(UNIT)
    x_held[a:a + 2048] = block[:, held].astype(np.float32) / np.float32(UNIT)
frequency = np.clip(mean_all / 2.0, 0.5 / group.size, 1.0 - 0.5 / group.size)
table = cohort.table
is_sv = table["is_sv"]
basis = lambda people: np.linalg.qr(cohort.covariates[people])[0]
q = basis(train).astype(np.float32)
x_train -= (x_train @ q) @ q.T
own_all = np.square(x_train).mean(axis=1, dtype=np.float64)
alive = own_all > 1e-5
keep = np.flatnonzero(alive)
say("records", count, "SVs", int(is_sv.sum()), "| vary in training", keep.size, "SVs", int((alive & is_sv).sum()), "| trained on", trained, "| held out", [int((group[held] == g).sum()) for g in range(len(names))])

# what the other records predict of each SV, by ridge on the training people (penalty chosen inside)
others, svs = np.flatnonzero(alive & ~is_sv), np.flatnonzero(alive & is_sv)
length = np.sqrt(own_all[others] * PEOPLE)
kernel = np.zeros((PEOPLE, PEOPLE), np.float32)
for a in range(0, others.size, 4096):
    part = x_train[others[a:a + 4096]] / length[a:a + 4096, None].astype(np.float32)
    kernel += part.T @ part
z = x_train[svs].astype(np.float64)
back = np.random.default_rng(1).random(PEOPLE) < 0.2
best, chosen = np.full(svs.size, np.inf), np.zeros(svs.size)
PENALTIES = (1e-3, 1e-2, 1e-1, 1.0)
inner = kernel[np.ix_(~back, ~back)].astype(np.float64)
for penalty in PENALTIES:
    solved = linalg.cho_solve(linalg.cho_factor(inner + penalty * np.eye(len(inner)), lower=True), z[:, ~back].T)
    lost = np.square(z[:, back].T - kernel[np.ix_(back, ~back)].astype(np.float64) @ solved).sum(axis=0)
    better = lost < best
    best[better], chosen[better] = lost[better], penalty
del inner
guess_held = np.zeros((svs.size, held.size), np.float32)
for penalty in PENALTIES:
    mine = np.flatnonzero(chosen == penalty)
    if mine.size:
        dual = linalg.cho_solve(linalg.cho_factor(kernel.astype(np.float64) + penalty * np.eye(PEOPLE), lower=True), z[mine].T)
        weights = np.empty((others.size, mine.size), np.float32)
        for a in range(0, others.size, 4096):
            weights[a:a + 4096] = (x_train[others[a:a + 4096]] @ dual.astype(np.float32)) / np.square(length[a:a + 4096, None]).astype(np.float32)
        guess_held[mine] = weights.T @ x_held[others]
del kernel
say("tagging done")

x_kept = x_train[keep]
gram = np.empty((keep.size, keep.size), np.float32)
for a in range(0, keep.size, 4096):
    gram[a:a + 4096] = (x_kept[a:a + 4096] @ x_kept.T) / np.float32(PEOPLE)
own = np.diag(gram).astype(np.float64).copy()
sd = np.sqrt(own).astype(np.float32)
sv_kept = is_sv[keep]
usable = {"without": ~sv_kept, "with": np.ones(keep.size, bool)}
found = {arm: ([], []) for arm in usable}
for a in range(0, keep.size, 1024):
    close = np.square(gram[a:a + 1024] / sd[a:a + 1024, None] / sd[None, :]) > 0.3
    close[np.arange(close.shape[0]), a + np.arange(close.shape[0])] = False
    for arm, ok in usable.items():
        c = close & ok[None, :] & ok[a:a + 1024, None]
        found[arm][0].append(c.sum(axis=1))
        found[arm][1].append(np.nonzero(c)[1].astype(np.int32))
lists = {arm: (np.concatenate([[0], np.cumsum(np.concatenate(n))]).astype(np.int64), np.concatenate(o)) for arm, (n, o) in found.items()}
del found
say("LD done, close pairs", {arm: v[1].size for arm, v in lists.items()})


@nb.njit(nogil=True, fastmath=True)
def gibbs(gram, own, z, slab, share, usable, start, other, people, noise, sweeps, burn, seed):
    np.random.seed(seed)
    m = z.size
    beta, left, mean = np.zeros(m), z.copy(), np.zeros(m)
    base, spread = np.zeros(m), np.zeros(m)
    for k in range(m):
        if usable[k]:
            base[k] = np.log(share[k] / (1 - share[k])) - 0.5 * np.log1p(people * own[k] * slab[k] / noise)
            spread[k] = 1.0 / (people * own[k] / noise + 1.0 / slab[k])
    for sweep in range(sweeps):
        for k in range(m):
            if not usable[k]:
                continue
            pull = people / noise * (left[k] + own[k] * beta[k])
            odds = base[k] + 0.5 * pull * pull * spread[k]
            p = 1.0 / (1.0 + np.exp(-odds)) if odds < 40 else 1.0
            if sweep >= burn:
                mean[k] += p * pull * spread[k]
            new = 0.0
            if np.random.random() < p:
                new = pull * spread[k] + np.sqrt(spread[k]) * np.random.standard_normal()
            step = new - beta[k]
            if step != 0.0:
                row = gram[k]
                for i in range(m):
                    left[i] -= step * row[i]
                beta[k] = new
        present = np.flatnonzero(beta)
        for _ in range(present.size):
            at = np.random.randint(present.size)
            k = present[at]
            if start[k + 1] == start[k]:
                continue
            l = other[start[k] + np.random.randint(start[k + 1] - start[k])]
            if beta[l] != 0.0:
                continue
            pull_k = people / noise * (left[k] + own[k] * beta[k])
            pull_l = people / noise * (left[l] + gram[k, l] * beta[k])
            gain = base[l] + 0.5 * pull_l ** 2 * spread[l] - base[k] - 0.5 * pull_k ** 2 * spread[k]
            gain += np.log((start[k + 1] - start[k]) / (start[l + 1] - start[l]))
            if np.log(np.random.random()) < gain:
                new = pull_l * spread[l] + np.sqrt(spread[l]) * np.random.standard_normal()
                old = beta[k]
                row_k, row_l = gram[k], gram[l]
                for i in range(m):
                    left[i] += old * row_k[i] - new * row_l[i]
                beta[k], beta[l], present[at] = 0.0, new, l
    return mean / (sweeps - burn)


parts = {"all": np.arange(held.size), **{n: np.flatnonzero(group[held] == g) for g, n in enumerate(names)}}
bases = {n: basis(held[p]) for n, p in parts.items()}
beyond = lambda v, n: v[parts[n]].astype(np.float64) - bases[n] @ (bases[n].T @ v[parts[n]].astype(np.float64))
jobs, truth_of, prior_of = [], {}, {}
for h2 in STRENGTHS:
    for seed in range(FIRST, FIRST + SEEDS):
        drawn = dict(np.load(root / "study" / f"{SCENARIO}_h{h2}_s{seed}" / "truth.npz"))
        beta = np.zeros(count, np.float32)
        beta[drawn["causal"]] = drawn["per_allele"]
        level = drawn["nodes"][-1]
        slab = np.exp(level + drawn["log_scale"])[keep]
        noise = 1.0 - h2
        y = drawn["phenotype"][train].astype(np.float32)
        y -= q @ (q.T @ y)
        right = (x_kept @ y).astype(np.float64) / PEOPLE
        truth_of[h2, seed] = beta
        jobs += [(h2, seed, arm, chain, right, slab, noise) for arm in usable for chain in range(CHAINS)]
        if seed == FIRST:
            expected = np.where(is_sv, .1, .01) * var_all * np.exp(level + drawn["log_scale"])
            say(f"h2 {h2}: expected genetic variance {expected.sum():.4f}, SVs' part of it {expected[is_sv].sum() / expected.sum():.3f}, causal here {int((beta != 0).sum())}, SVs {int((beta[is_sv] != 0).sum())}")
share = np.where(sv_kept, 0.1, 0.01)


def run(job):
    h2, seed, arm, chain, right, slab, noise = job
    began = time.time()
    result = gibbs(gram, own, right, slab, share, usable[arm], *lists[arm], float(PEOPLE), noise, SWEEPS, SWEEPS // 5, 1000 * seed + 10 * chain + (arm == "with"))
    if chain == 0 and arm == "with":
        say("trait", h2, seed, f"one chain {time.time() - began:.0f} s")
    return result


with ThreadPoolExecutor(WORKERS) as pool:
    results = list(pool.map(run, jobs))
say(len(jobs), "chains done")
means = {}
for job, result in zip(jobs, results):
    means.setdefault(job[:3], []).append(result)
place = {int(r): i for i, r in enumerate(svs)}
rows = []
sv_all = np.flatnonzero(is_sv)
for (h2, seed), beta in truth_of.items():
    truth, sv_part = beta @ x_held, beta[sv_all] @ x_held[sv_all]
    score = {arm: np.mean(means[h2, seed, arm], axis=0).astype(np.float32) @ x_held[keep] for arm in usable}
    halves = {arm: (means[h2, seed, arm][0] - means[h2, seed, arm][1]).astype(np.float32) @ x_held[keep] for arm in usable}
    causal = [r for r in sv_all if beta[r] != 0]
    for n in parts:
        g = beyond(truth, n)
        v = g @ g
        whole = [beyond(beta[r] * x_held[r], n) for r in causal]
        unseen = [beyond(beta[r] * (x_held[r] - (guess_held[place[int(r)]] if int(r) in place else 0.0)), n) for r in causal]
        shares = {"causal_svs": len(causal), "sv_share": float(sum(w @ w for w in whole) / v), "sv_share_beyond_snps": float(sum(u @ u for u in unseen) / v)}
        for arm, variants in (("with", "all"), ("without", "without SVs")):
            p = beyond(score[arm], n)
            rows.append({
                "scenario": SCENARIO, "heritability": h2, "seed": seed, "trained": trained, "people": PEOPLE, "records": int(usable[arm].sum()), "variants": variants,
                "method": "exact posterior", "scored": n, "r2": float((p @ g) ** 2 / (p @ p) / v), "slope": float((p @ g) / (p @ p)), "commit": commit,
                "error": float((g - p) @ (g - p) / v), **shares, "chains_apart": float(np.square(beyond(halves[arm], n)).sum() / v),
            })
out_path.write_text(table_text((*FITS, "error", "causal_svs", "sv_share", "sv_share_beyond_snps", "chains_apart"), rows), encoding="utf-8")
say("rows written", len(rows))
