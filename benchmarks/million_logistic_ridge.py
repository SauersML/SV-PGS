"""Logistic ridge regression of all yes/no traits of a cohort at any size, the simple reference beside a fit of many diseases.

    python -m benchmarks.million_logistic_ridge OUT PEOPLE SCORES.npz [check]

OUT is a folder of ``benchmarks.panel_cohort``. Every dosage has the same variance of its effect, and the heritability on the logistic
scale, var(u) / (var(u) + pi^2 / 3), is given, not learned: .05, .1 and .2. The covariates have no penalty. With K the people's
table of products, scaled to a mean diagonal of 1, and s its variance, the answer has u = s K v, v = y - p and C'v = 0. Each Newton step
solves (I + s W^1/2 K W^1/2) t = W^1/2 z beyond the covariates by conjugate gradients, v = W^1/2 t, with products from the packed
genotypes, so no table of pairs is made. All traits share the reads. ``check`` also solves it with the whole table and compares."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from sv_pgs.code_products import CodeBlockTile
from sv_pgs.dosage_store import DosageStore
from sv_pgs.store_rows import StoreRowReader
from sv_pgs.training_codes import TrainingCodes

folder, count, out, check = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), "check" in sys.argv[4:]
SHARES = (0.05, 0.1, 0.2)
BLOCK, TOLERANCE, FORCING, MOST = 8_192, 1e-3, 0.1, 30
"""The answer's v is y - p up to TOLERANCE of its start; a Newton step's own system is solved to FORCING."""
cohort = folder / "cohort" if (folder / "cohort/people.npz").exists() else folder
people, traits, store = np.load(cohort / "people.npz"), np.load(cohort / "traits.npz"), DosageStore.open(folder / "store")
training, test = np.flatnonzero(people["training"])[:count], np.flatnonzero(~people["training"])
names = [name for name in traits.files if not name.startswith("genetic") and np.isin(traits[name], (0, 1)).all()]
cases = np.column_stack([traits[name][training].astype(float) for name in names])
if (cases.sum(axis=0) == 0).any():
    sys.exit("a trait has no case among the training people")
begun = time.time()
codes = TrainingCodes(store, np.arange(store.n_variants), training)
means = codes.sums / count
spread = np.sqrt(np.maximum(codes.squares / count - means**2, 0.0))
rows = np.flatnonzero(spread > 0)
scale = float(np.sqrt(np.mean(spread[rows] ** 2)))
parts = [(slice(start, min(start + BLOCK, rows.size)), CodeBlockTile.from_rows(codes, rows[start : start + BLOCK], means[rows[start : start + BLOCK]], np.full(rows[start : start + BLOCK].size, scale)))
         for start in range(0, rows.size, BLOCK)]
print("PACKED", json.dumps({"traits": len(names), "records": int(store.n_variants), "varying": int(rows.size), "gb": round(codes.nbytes / 1e9, 2), "seconds": round(time.time() - begun)}), flush=True)
design = np.column_stack([np.ones(count), people["covariates"][training]])
design[:, 1:] = (design[:, 1:] - design[:, 1:].mean(axis=0)) / design[:, 1:].std(axis=0)
passes = 0


def back(left):
    left, effects = np.ascontiguousarray(left), np.empty((rows.size, left.shape[1]))
    for place, tile in parts:
        effects[place] = tile.rmatmat(left)
    return effects


def kernel(values):
    global passes
    passes += 1
    effects, image = back(values), np.zeros((count, values.shape[1]))
    for place, tile in parts:
        tile.accumulate_matmat(np.ascontiguousarray(effects[place]), image, 1e-12)
    return image / rows.size


def probability(eta):
    return 0.5 * (1.0 + np.tanh(0.5 * eta))


def gain(outcome, eta, answer, genetic):
    """The penalized log likelihood of each trait."""
    return (outcome * eta - np.logaddexp(0.0, eta)).sum(axis=0) - 0.5 * (answer * genetic).sum(axis=0)


def covariates_alone(outcome):
    """The linear predictor of a logistic regression on the covariates, one trait after the other."""
    eta = np.empty_like(outcome)
    for trait in range(outcome.shape[1]):
        weights = np.zeros(design.shape[1])
        weights[0] = np.log(outcome[:, trait].mean() / (1.0 - outcome[:, trait].mean()))
        for _turn in range(50):
            chance = probability(design @ weights)
            step = np.linalg.solve((design * (chance * (1.0 - chance))[:, None]).T @ design, design.T @ (outcome[:, trait] - chance))
            weights += step
            if np.abs(step).max() < 1e-8:
                break
        else:
            sys.exit(f"{names[trait]}: the regression on the covariates alone doesn't settle")
        eta[:, trait] = design @ weights
    return eta


def solved(outcome, eta, variance):
    """v, u and the linear predictor of every trait, and how far v is from y - p, relative to the start and with fresh products."""
    answer, genetic = np.zeros_like(outcome), np.zeros_like(outcome)
    first, best, begun = np.linalg.norm(outcome - probability(eta), axis=0), gain(outcome, eta, answer, genetic), time.time()
    for turn in range(MOST):
        chance = probability(eta)
        missing = outcome - chance - answer
        open_ones = np.flatnonzero(np.linalg.norm(missing, axis=0) > TOLERANCE * first)
        print(f"  step {turn}, {open_ones.size} traits open, most left {(np.linalg.norm(missing, axis=0) / first).max():.1e}, {passes} passes, {time.time() - begun:.0f} s", flush=True)
        if not open_ones.size:
            break
        root = np.sqrt(chance[:, open_ones] * (1.0 - chance[:, open_ones]))
        factors = [np.linalg.qr(root[:, [index]] * design) for index in range(open_ones.size)]
        beyond = lambda values: np.column_stack([values[:, index] - basis @ (basis.T @ values[:, index]) for index, (basis, _right) in enumerate(factors)])
        inner, moved = answer[:, open_ones] / root, genetic[:, open_ones].copy()
        left = beyond(missing[:, open_ones] / root)
        step, size = left.copy(), (left**2).sum(axis=0)
        goal = FORCING**2 * size
        while (size > goal).any():
            image = variance * kernel(root * step)
            pushed = beyond(step + root * image)
            length = np.where(size > goal, size / (step * pushed).sum(axis=0), 0.0)
            inner, moved, left = inner + step * length, moved + image * length, left - pushed * length
            smaller = (left**2).sum(axis=0)
            step, size = left + step * (smaller / size), smaller
        target = root * eta[:, open_ones] + (outcome[:, open_ones] - chance[:, open_ones]) / root - inner - root * moved
        weights = np.column_stack([np.linalg.solve(right, basis.T @ target[:, index]) for index, (basis, right) in enumerate(factors)])
        answer[:, open_ones], genetic[:, open_ones] = root * inner, moved
        eta[:, open_ones] = design @ weights + moved
        now = gain(outcome, eta, answer, genetic)
        if (now < best - 1e-9 * np.abs(best)).any():
            sys.exit(f"a Newton step made a trait worse: {[names[index] for index in np.flatnonzero(now < best - 1e-9 * np.abs(best))]}")
        best = now
    else:
        sys.exit(f"not solved after {MOST} Newton steps")
    fresh = variance * kernel(answer)
    apart = np.linalg.norm(outcome - probability(eta - genetic + fresh) - answer, axis=0) / first
    return answer, genetic, apart


def area(score, ill):
    """The chance that somebody ill has the higher score."""
    order = np.empty(score.size)
    order[np.argsort(score, kind="stable")] = np.arange(1, score.size + 1)
    number = int(ill.sum())
    return float((order[ill].sum() - number * (number + 1) / 2) / (number * (score.size - number)))


clean_design = np.column_stack([np.ones(test.size), people["covariates"][test]])
clean = lambda values: values - clean_design @ np.linalg.lstsq(clean_design, values, rcond=None)[0]
alone, scores, reader = covariates_alone(cases), {}, StoreRowReader(store, test)
print(f"COVARIATES alone after {time.time() - begun:.0f} s", flush=True)
for share in SHARES:
    started, variance, before = time.time(), share / (1.0 - share) * np.pi**2 / 3.0, passes
    answer, genetic, apart = solved(cases, alone.copy(), variance)
    effects, total = variance * back(answer) / rows.size / scale, np.zeros((test.size, len(names)))
    for start in range(0, rows.size, 4096):
        own = rows[start : start + 4096]
        held = reader.read(own).astype(np.float32) - (127 + means[own, None]).astype(np.float32)
        total += held.T @ effects[start : start + 4096].astype(np.float32)
    scores[f"heritability {share}"] = total.astype(np.float32)
    found = []
    for index, name in enumerate(names):
        score, truth = clean(total[:, index]), clean(traits["genetic" if name == "binary" else f"genetic_{name}"][test].astype(float))
        found.append(float(np.corrcoef(score, truth)[0, 1] ** 2))
        print("RIDGE", json.dumps({"trait": name, "heritability": share, "cases": int(cases[:, index].sum()), "left": float(f"{apart[index]:.1e}"), "r2_genetic": round(found[-1], 5),
                                   "auc_beyond_covariates": round(area(score, traits[name][test] == 1), 4)}), flush=True)
    print("MEAN", json.dumps({"heritability": share, "traits": len(names), "r2_genetic": round(float(np.mean(found)), 5), "most_left": float(f"{apart.max():.1e}"), "passes": passes - before,
                              "seconds": round(time.time() - started)}), flush=True)
    if check:
        dense = (codes.signed(rows).astype(float) - means[rows, None]) / scale
        table = variance * dense.T @ dense / rows.size
        for index, name in enumerate(names):
            eta, exact = alone[:, index].copy(), None
            for _turn in range(50):
                chance = probability(eta)
                weight = chance * (1.0 - chance)
                whole = table + np.diag(1.0 / weight)
                solution = np.linalg.solve(whole, np.column_stack([eta + (cases[:, index] - chance) / weight, design]))
                weights = np.linalg.solve(design.T @ solution[:, 1:], design.T @ solution[:, 0])
                last, exact = exact, table @ (solution[:, 0] - solution[:, 1:] @ weights)
                eta = design @ weights + exact
                if last is not None and np.linalg.norm(exact - last) < 1e-9 * np.linalg.norm(exact):
                    break
            distance = float(np.linalg.norm(genetic[:, index] - exact) / np.linalg.norm(exact))
            print("CHECK", json.dumps({"trait": name, "heritability": share, "relative_distance_to_exact": float(f"{distance:.1e}")}), flush=True)
            if distance > 1e-2:
                sys.exit("the conjugate gradients don't give the exact logistic ridge")
np.savez(out, test=test, names=np.array(names), **scores)
