"""Does the mean-field bound rank priors as the exact log evidence does?

    python -m benchmarks.evidence_bound JOB JOBS MINUTES

Regions of about 1,500 records, 100,000 people to train and 10,000 outside, simulated by msprime. A trait of heritability .05 is spread over 100,000 records, and a region
sees its own share of it, the rest as noise. In ``sparse`` 1 % of the records act, with a variance per allele of (2p(1-p))^-.38; in ``dense`` all act with one variance per allele,
seen by 100,000 people or by the first 30,000. The priors are log-normals over the variance per allele, given and not learned: five widths at a quarter to twice the
true total variance. Width 0 is one variance for all records.

For each prior and region: the exact log evidence, the bound of the best of eight mean-field solutions, T = -1/2 log |I + A (R - I) A| with a_j^2 = v_j x_j'x_j / noise at that
solution, and both summed over the solutions found at each place. The exact one is the integral along the mixture of the prior and one of a single variance, where it is a determinant, from
Gibbs samplers. ``summary`` adds the regions up: python -m benchmarks.evidence_bound summary LOG...
"""
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

TINY = 1e-7
TRAINING, OUTSIDE, FEWER = 100_000, 10_000, 30_000
HERITABILITY, RECORDS, SHARE, POWER = 0.05, 100_000, 0.01, -0.38
WIDTHS, LEVELS = (0.0, 2.0, 3.0, 4.2, 5.0), (0.25, 0.5, 1.0, 2.0)
POINTS, SWEEPS, TOGETHER, APART = 10, 700, 11, 150
SEED = 20261217


@njit(cache=False, fastmath=True, nogil=True)
def together(G, q, omega, offset, half, inverse, logc, rate, pairs, beta, sweeps, burn, seed, draw):
    """[records, chains, components] at once. With ``draw`` a Gibbs sampler, else mean-field ascents, whose variances and bounds it returns."""
    np.random.seed(seed); p, C, M = offset.shape; field = np.empty((p, C), np.float32); mean = np.zeros((p, C)); slope = np.zeros((sweeps, C)); grown = np.zeros((sweeps, C)); score = np.empty(M); move = np.empty(C, np.float32); variance = np.zeros((p, C)); bound = np.zeros(C); last = np.full(C, -1e300); some = np.empty(C)
    for turn in range(sweeps):
        if turn % 50 == 0:
            for j in range(p):
                some[:] = q[j]; row = G[j]
                for l in range(p):
                    for c in range(C): some[c] -= row[l] * beta[l, c]
                for c in range(C): field[j, c] = some[c]
        lost = np.zeros(C); spread = np.zeros(C)
        for j in range(p):
            for c in range(C):
                b = field[j, c] + omega[j] * beta[j, c]; top = -1e300; square = b * b
                for m in range(M): score[m] = offset[j, c, m] + half[j, c, m] * square
                for m in range(M): top = max(top, score[m])
                total = 0.0; part = 0.0; centre = 0.0; second = 0.0; larger = 0.0; floor = top - 36.0
                for m in range(M):
                    if score[m] > floor:
                        s = np.exp(score[m] - top); w = 2.0 * half[j, c, m]; total += s; part += s * rate[j, c, m]; centre += s * w; second += s * (w + w * w * square); score[m] = s
                        if m > 0: larger += s * ((w + w * w * square) * inverse[j, c, m] - 0.5)
                    else: score[m] = 0.0
                if draw:
                    slope[turn, c] += part / total; grown[turn, c] += larger / total
                    if turn >= burn: mean[j, c] += centre * b / total
                    u = np.random.random() * total; m = 0
                    while m < M - 1 and u > score[m]: u -= score[m]; m += 1
                    w = 2.0 * half[j, c, m]; new = w * b + np.sqrt(w) * np.random.standard_normal()
                else:
                    new = centre * b / total; variance[j, c] = second / total - new * new; lost[c] += b * new - 0.5 * omega[j] * second / total - top - np.log(total); spread[c] += omega[j] * variance[j, c]
                move[c] = new - beta[j, c]; beta[j, c] = new
            row = G[j]
            for l in range(p):
                g = row[l]
                for c in range(C): field[l, c] -= g * move[c]
        if draw:
            for c in range(C):
                for _ in range(p // 40):
                    at = np.random.randint(pairs.shape[0]); j, k = pairs[at, 0], pairs[at, 1]; ratio = np.sqrt(omega[k] / omega[j]); sign = 1.0 if G[j, k] > 0 else -1.0
                    nj, nk = sign * beta[k, c] * ratio, sign * beta[j, c] / ratio; dj, dk = nj - beta[j, c], nk - beta[k, c]
                    change = field[j, c] * dj + field[k, c] * dk - 0.5 * (omega[j] * dj * dj + 2.0 * G[j, k] * dj * dk + omega[k] * dk * dk)
                    for r, x, way in ((j, nj, 1.0), (k, nk, 1.0), (j, beta[j, c], -1.0), (k, beta[k, c], -1.0)):
                        top = -1e300; square = x * x
                        for m in range(M): score[m] = logc[r, c, m] - inverse[r, c, m] * square; top = max(top, score[m])
                        total = 0.0
                        for m in range(M):
                            if score[m] > top - 36.0: total += np.exp(score[m] - top)
                        change += way * (top + np.log(total))
                    if np.log(np.random.random()) < change:
                        first, second_row = G[j], G[k]
                        for l in range(p): field[l, c] -= first[l] * dj + second_row[l] * dk
                        beta[j, c], beta[k, c] = nj, nk
        else:
            done = True
            for c in range(C):
                fit = 0.0
                for j in range(p): fit += beta[j, c] * (q[j] + field[j, c])
                bound[c] = 0.5 * fit - 0.5 * spread[c] - lost[c]
                if bound[c] - last[c] > 1e-4: done = False
                last[c] = bound[c]
            if done and turn > 5: break
    return mean / max(sweeps - burn, 1), slope[burn:], beta, variance, bound, turn + 1, grown[burn:]

def stacked(asked, omega):
    """``ready`` for several (variance, weight, rate) as arrays [records, chains, components]."""
    M = max(one[0].shape[1] for one in asked); p = omega.size; out = [np.full((p, len(asked), M), fill) for fill in (-1e30, 0.0, 0.0, -1e30, 0.0)]
    for c, (variance, weight, rate) in enumerate(asked):
        for whole, piece in zip(out, (*ready(variance, weight, omega), rate)): whole[:, c, : variance.shape[1]] = piece
    return out


def parts(variance, weight, omega):
    """Components as the sampler wants them. Those too small to move the likelihood become one, the same in every prior."""
    small = variance * omega[:, None] < TINY
    null, keep = np.where(small, weight, 0.0).sum(axis=1), np.any(~small & (weight > 1e-13), axis=0)
    floor = (TINY / omega)[:, None]
    return np.concatenate([floor, np.maximum(variance[:, keep], floor)], axis=1), np.concatenate([null[:, None], np.where(small, 0.0, weight)[:, keep]], axis=1)


def between(first, second, share):
    """The mixture of two priors, and the slope of its log density in ``share``."""
    (va, wa), (vb, wb) = first, second
    null = (1 - share) * wa[:, 0] + share * wb[:, 0]
    variance = np.concatenate([va, vb[:, 1:]], axis=1)
    weight = np.concatenate([null[:, None], (1 - share) * wa[:, 1:], share * wb[:, 1:]], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.concatenate([((wb[:, 0] - wa[:, 0]) / null)[:, None], np.full(wa[:, 1:].shape, -1 / (1 - share)), np.full(wb[:, 1:].shape, 1 / share)], axis=1)
    keep = np.any(weight > 0, axis=0)
    return variance[:, keep], weight[:, keep], np.nan_to_num(rate[:, keep], posinf=0.0, neginf=0.0)


def ready(variance, weight, omega):
    with np.errstate(divide="ignore"):
        log = np.maximum(np.log(weight), -700.0)
    return log - 0.5 * np.log1p(variance * omega[:, None]), 0.5 / (1 / variance + omega[:, None]), 0.5 / variance, log - 0.5 * np.log(variance)


def region(number):
    """Standardized genotypes of the people to train on and outside, a record in a row, and 2p(1-p)."""
    import msprime

    people = TRAINING + OUTSIDE
    trees = msprime.sim_ancestry(people, sequence_length=450_000, recombination_rate=1e-8, population_size=10_000, random_seed=SEED + number)
    trees = msprime.sim_mutations(trees, rate=1.25e-8, random_seed=SEED + number, model=msprime.BinaryMutationModel())
    rows, spreads = [], []
    for variant in trees.variants():
        dosage = (variant.genotypes > 0).reshape(people, 2).sum(axis=1).astype(np.float32)
        frequency = float(dosage[:TRAINING].mean()) / 2
        if 0.001 <= frequency <= 0.999:
            middle, spread = float(dosage[:TRAINING].mean()), float(dosage[:TRAINING].std())
            rows.append((dosage - middle) / spread)
            spreads.append(spread)
    rows = np.array(rows)
    return rows[:, :TRAINING], rows[:, TRAINING:], np.square(np.array(spreads))


def log_normal(width, level, per_allele):
    """The variances of the standardized effects and their weights, ``level`` times the true total variance."""
    each = level * HERITABILITY / RECORDS * per_allele / per_allele.mean()
    if width == 0.0:
        return each[:, None], np.ones((each.size, 1))
    nodes = np.arange(-24, 25) * width / 6
    weight = np.exp(-0.5 * np.square(nodes / width))
    weight /= weight.sum()
    size = np.exp(nodes)
    return each[:, None] * size / (weight @ size), np.tile(weight, (each.size, 1))


def half_log(block):
    try:
        return -float(np.log(np.diag(np.linalg.cholesky(block))).sum()), 0
    except np.linalg.LinAlgError:
        values = np.linalg.eigvalsh(block)
        return -0.5 * float(np.log(np.abs(values)).sum()), int((values < 0).sum())


def judged(gram, products, omega, prior, solutions):
    """The bound's parts from the solutions found under one prior, and the means of the best one and of the average over each place's solutions."""
    count = products.size
    every = sorted(solutions, key=lambda one: -one[2])
    beta, variance, bound = every[0]
    offset, half, _, _ = ready(*prior, omega)

    def joint(rows, spread):
        amplitude = np.sqrt(spread[rows])
        block = gram[np.ix_(rows, rows)] * amplitude[:, None] * amplitude
        block[np.diag_indices(rows.size)] = 1.0
        return block

    def lost(mean, spread, field):
        shift = field + omega * mean
        score = offset + half * (shift * shift)[:, None]
        top = score.max(axis=1)
        return shift * mean - 0.5 * omega * mean * mean - top - np.log(np.exp(score - top[:, None]).sum(axis=1))

    term, negative = half_log(joint(np.arange(count), variance))
    field = products - gram @ beta
    own, apart = lost(beta, variance, field), np.zeros(count, bool)
    for mean, *_rest in every[1:]:
        apart |= omega * np.square(mean - beta) > 1e-3
    at = np.flatnonzero(apart)
    places = np.split(at, np.flatnonzero(np.diff(at) > APART) + 1) if at.size else []
    gain, mixed = [0.0, 0.0], beta.copy()
    for place in places:
        rows = np.arange(max(place[0] - APART, 0), min(place[-1] + APART + 1, count))
        piece, here, held = gram[np.ix_(rows, rows)], half_log(joint(rows, variance))[0], [(np.zeros(rows.size), 0.0, 0.0)]
        for mean, spread, _bound in every[1:]:
            move = mean[rows] - beta[rows]
            if all(float((move - other[0]) @ (piece @ (move - other[0]))) > 0.01 for other in held):
                fresh = lost(mean, spread, products - gram @ mean)
                held.append((move, float(field[rows] @ move - 0.5 * move @ (piece @ move) - (fresh - own)[rows].sum()), half_log(joint(rows, spread))[0] - here))
        for which, values in enumerate((np.array([one[1] for one in held]), np.array([one[1] + one[2] for one in held]))):
            top = values.max()
            share = np.exp(values - top)
            gain[which] += float(top + np.log(share.sum()))
        mixed[rows] += sum(weight * one[0] for weight, one in zip(share / share.sum(), held))
    return {"bound": bound, "T": term, "saddle": negative, "places": gain[0], "places, T": gain[1]}, beta, mixed


def compared(gram, products, priors, near, truth, correlations, pool, seed):
    """One row for a trait in a region: each prior by every criterion, and the sums that r2 is made of."""
    from scipy.linalg import cho_factor, cho_solve

    omega, count = np.diag(gram).copy(), products.size
    single = np.ascontiguousarray(gram, np.float32)
    given = {name: parts(variance, weight, omega) for name, (variance, weight) in priors.items()}
    level = 3 * HERITABILITY / RECORDS
    factor = cho_factor(np.eye(count) + level * gram, lower=True)
    ridge = cho_solve(factor, level * products)
    flat = 0.5 * float(products @ ridge) - float(np.log(np.diag(factor[0])).sum())
    base = np.stack([TINY / omega, np.full(count, level)], axis=1), np.tile([0.0, 1.0], (count, 1))
    steps = (np.arange(POINTS) + 0.5) / POINTS
    ladder, width = 3 * steps**2 - 2 * steps**3, 6 * steps * (1 - steps) / POINTS
    chains = [(at, copy) for at in range(-1, POINTS) for copy in (0, 1)]
    tasks = [(name, chains[start : start + TOGETHER]) for name in given for start in range(0, len(chains), TOGETHER)]

    def sampled(task):
        name, items = task
        arrays = stacked([between(base, given[name], ladder[at]) if at >= 0 else (*given[name], np.zeros_like(given[name][0])) for at, _copy in items], omega)
        start = np.stack([ridge if copy else np.zeros(count) for _at, copy in items], axis=1)
        mean, slope, last, *_rest = together(single, products, omega, *arrays, near, start, SWEEPS, SWEEPS // 5, seed + 1000 * list(given).index(name) + items[0][0], True)
        return {(name, *item): (mean[:, c], slope[:, c], last[:, c].copy()) for c, item in enumerate(items)}

    found = {}
    for one in pool.map(sampled, tasks):
        found |= one

    def solved(name):
        starts = [np.zeros(count), ridge, *(found[name, -1, copy][0] for copy in (0, 1)), *(found[name, at, copy][2] for at in (-1, POINTS - 1) for copy in (0, 1))]
        arrays = stacked([(*given[name], np.zeros_like(given[name][0]))] * len(starts), omega)
        _mean, _slope, beta, variance, bound, *_rest = together(single, products, omega, *arrays, near, np.stack(starts, axis=1), 4000, 0, 1, False)
        return judged(gram, products, omega, given[name], [(beta[:, c].copy(), variance[:, c].copy(), float(bound[c])) for c in range(len(starts))])

    row = {}
    for name, (numbers, beta, mixed) in zip(given, pool.map(solved, given)):
        slopes = [found[name, at, copy][1] for copy in (0, 1) for at in range(POINTS)]
        halves = [sum(width[at] * slopes[copy * POINTS + at].mean() for at in range(POINTS)) for copy in (0, 1)]
        blocks = [sum(width[at] * np.array_split(slopes[copy * POINTS + at], 4)[k].mean() for at in range(POINTS)) for copy in (0, 1) for k in range(4)]
        exact = 0.5 * (found[name, -1, 0][0] + found[name, -1, 1][0])
        sums = [[float(score @ correlations @ truth), float(score @ correlations @ score)] for score in (exact, beta, mixed)]
        row[name] = {"exact": flat + 0.5 * sum(halves), "error": float(np.std(blocks, ddof=1)) / 8**0.5} | numbers | {"sums": sums}
    return {"priors": row, "truth": float(truth @ correlations @ truth)}


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(one) for key, one in value.items()}
    if isinstance(value, list):
        return [rounded(one) for one in value]
    return float(f"{value:.7g}") if isinstance(value, float) else value


def run(job, jobs, minutes):
    began = time.time()
    with ThreadPoolExecutor() as pool:
        for number in range(job, 640, jobs):
            if number > job and (time.time() - began) * (1 + jobs / (number - job)) > 60 * minutes:
                break  # no time left for another one
            training, outside, per_allele = region(number)
            rng, correlations = np.random.default_rng([SEED, number]), outside @ outside.T.astype(np.float64) / OUTSIDE
            count, noise = per_allele.size, rng.normal(size=TRAINING).astype(np.float32)
            share = HERITABILITY * count / RECORDS
            acting = per_allele ** (1 + POWER)
            acting *= share / (SHARE * acting.sum())
            effects = {"sparse": np.where(rng.random(count) < SHARE, 1.0, 0.0) * np.sqrt(acting), "dense": np.sqrt(share * per_allele / per_allele.sum())}
            priors = {f"width {width:g} x {level:g}": log_normal(width, level, per_allele) for width in WIDTHS for level in LEVELS}
            law = np.stack([acting * 1e-9, acting], axis=1), np.tile([1 - SHARE, SHARE], (count, 1))
            for trait, kind, people in (("sparse", "sparse", TRAINING), ("dense", "dense", TRAINING), ("dense, 30,000", "dense", FEWER)):
                truth, seen = effects[kind] * np.random.default_rng([SEED, number, int(kind == "dense")]).normal(size=count), training[:, :people]
                gram = (seen @ seen.T).astype(np.float64)
                products = gram @ truth + (seen @ noise[:people]).astype(np.float64)
                near = np.argwhere(np.triu(np.abs(gram) / people, 1) > 0.5).astype(np.int64)
                row = compared(gram, products, priors | ({"law": law} if kind == "sparse" else {}), near if near.size else np.array([[0, 1]]), truth, correlations, pool, 7 + 100_000 * number)
                print("REGION", json.dumps({"trait": trait, "region": number, "records": count, "seconds": round(time.time() - began)} | rounded(row), separators=(",", ":")), flush=True)


CRITERIA = {
    "exact": lambda one: one["exact"], "bound": lambda one: one["bound"], "bound + T": lambda one: one["bound"] + one["T"], "places": lambda one: one["bound"] + one["places"],
    "places + T": lambda one: one["bound"] + one["T"] + one["places, T"],
}


def summary(paths):
    traits = {}
    for path in paths:
        with open(path, errors="replace") as file:
            for line in file:
                if "REGION {" in line:
                    row = json.loads(line[line.index("{") :])
                    traits.setdefault(row["trait"], {})[row["region"]] = row
    for trait, rows in traits.items():
        rows, names = list(rows.values()), list(next(iter(rows.values()))["priors"])
        reference = "law" if "law" in names else "width 0 x 1"
        variance = sum(row["truth"] for row in rows)

        def r2(name, which):
            along, own = (sum(row["priors"][name]["sums"][which][k] for row in rows) for k in (0, 1))
            return along * along / (own * variance), along / own

        print(f"\n{trait}: {len(rows)} regions, {sum(row['records'] for row in rows)} records; nats less those of the true law ({reference}), standard error over the regions; r2 and slope of exact means and of the best solution")
        for name in names:
            cells = []
            for criterion in CRITERIA.values():
                less = [criterion(row["priors"][name]) - criterion(row["priors"][reference]) for row in rows]
                cells.append(f"{sum(less):+8.1f} ({statistics.stdev(less) * len(less) ** 0.5:4.1f})")
            print(f"{name:15s}", " ".join(cells), " ".join(f"{value:.4f}" for value in (*r2(name, 0), *r2(name, 1), *r2(name, 2))), sum(row["priors"][name]["saddle"] > 0 for row in rows), f"{sum(row['priors'][name]['error'] ** 2 for row in rows) ** 0.5:.1f}")
        for label, criterion in CRITERIA.items():
            chosen = max((name for name in names if name != "law"), key=lambda name: sum(criterion(row["priors"][name]) for row in rows))
            print(f"  {label:10s} chooses {chosen}: r2 {r2(chosen, 0)[0]:.4f} exact, {r2(chosen, 1)[0]:.4f} best solution")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary(sys.argv[2:])
    else:
        run(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))
