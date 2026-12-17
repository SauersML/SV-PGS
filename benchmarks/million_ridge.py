"""Ridge regression of a measured trait at any size, the simple reference beside a fit.

    python -m benchmarks.million_ridge OUT PEOPLE SCORES.npz [check]

OUT is a folder of ``benchmarks.panel_cohort``. The heritability is given, not learned: .05, .1 and .2, once per standard deviation of
a record and once per dosage. The simulation's own is .1, so this ridge knows more than a method may. (K + d I) a = y is solved by conjugate
gradients over the people, with products from the packed genotypes, so no table of pairs is made. ``check`` also solves it exactly from
the whole table and compares; that is for a few thousand people."""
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
SHARES = np.array([0.05, 0.1, 0.2])
BLOCK, TOLERANCE, MOST = 8_192, 1e-4, 400
cohort = folder / "cohort" if (folder / "cohort/people.npz").exists() else folder
people, traits, store = np.load(cohort / "people.npz"), np.load(cohort / "traits.npz"), DosageStore.open(folder / "store")
training, test = np.flatnonzero(people["training"])[:count], np.flatnonzero(~people["training"])
begun = time.time()
codes = TrainingCodes(store, np.arange(store.n_variants), training)
means = codes.sums / count
spread = np.sqrt(np.maximum(codes.squares / count - means**2, 0.0))
rows = np.flatnonzero(spread > 0)
common = np.minimum((means + 127) / 254, 1 - (means + 127) / 254) >= 0.01
print("PACKED", json.dumps({"records": int(store.n_variants), "varying": int(rows.size), "gb": round(codes.nbytes / 1e9, 2), "share_at_1_percent": round(float(common.mean()), 4), "seconds": round(time.time() - begun)}), flush=True)

design = np.column_stack([np.ones(count), people["covariates"][training]])
basis = np.linalg.qr(design)[0]
project = lambda values: values - basis @ (basis.T @ values)
outcome = project(traits["quantitative"][training].astype(float))
clean_design = np.column_stack([np.ones(test.size), people["covariates"][test]])
clean = lambda values: values - clean_design @ np.linalg.lstsq(clean_design, values, rcond=None)[0]
genetic, seen = clean(traits["genetic"][test].astype(float)), clean(traits["quantitative"][test].astype(float))
scores, passes = {}, 0


def tiles(scales):
    return [(slice(start, min(start + BLOCK, rows.size)), CodeBlockTile.from_rows(codes, rows[start : start + BLOCK], means[rows[start : start + BLOCK]], scales[start : start + BLOCK]))
            for start in range(0, rows.size, BLOCK)]


def back(parts, left):
    left, effects = np.ascontiguousarray(left), np.empty((rows.size, left.shape[1]))
    for place, tile in parts:
        effects[place] = tile.rmatmat(left)
    return effects


def forth(parts, effects):
    image = np.zeros((count, effects.shape[1]))
    for place, tile in parts:
        tile.accumulate_matmat(np.ascontiguousarray(effects[place]), image, 1e-12)
    return image


for name, scales in (("standard deviation", spread[rows]), ("dosage", np.full(rows.size, np.sqrt(np.mean(spread[rows] ** 2))))):
    parts, started = tiles(scales), time.time()
    kernel = lambda values: project(forth(parts, back(parts, values)) / rows.size)
    shift = (1 - SHARES) / SHARES
    # One conjugate-gradient solve a share; they only share the reads.
    answer, left = np.zeros((count, SHARES.size)), np.repeat(outcome[:, None], SHARES.size, axis=1)
    step, size, first, turns = left.copy(), (left**2).sum(axis=0), float(outcome @ outcome), 0
    while np.any(size > TOLERANCE**2 * first) and turns < MOST:
        image = kernel(step) + step * shift
        length = np.where(size > TOLERANCE**2 * first, size / np.maximum((step * image).sum(axis=0), np.finfo(float).tiny), 0.0)
        answer, left = answer + step * length, left - image * length
        smaller = (left**2).sum(axis=0)
        step, size, turns = left + step * (smaller / size), smaller, turns + 1
        if turns % 10 == 0:
            print(f"{name}: {turns} turns, {time.time() - started:.0f} s, left {np.sqrt(size / first).max():.2e}", flush=True)
    true_left = np.sqrt((((outcome[:, None] - kernel(answer) - answer * shift) ** 2).sum(axis=0)) / first)
    solved = bool(np.all(true_left <= 2 * TOLERANCE))
    effects = back(parts, answer) / rows.size / scales[:, None]
    total, reader = np.zeros((test.size, SHARES.size)), StoreRowReader(store, test)
    for start in range(0, rows.size, 4096):
        own = rows[start : start + 4096]
        held = reader.read(own).astype(np.float32) - (127 + means[own, None]).astype(np.float32)
        total += held.T @ effects[start : start + 4096].astype(np.float32)
    for index, share in enumerate(SHARES):
        score = clean(total[:, index])
        scores[f"{name}, {share}"] = total[:, index]
        print("RIDGE", json.dumps({"per": name, "heritability": float(share), "solved": solved, "turns": turns, "left": float(f"{true_left[index]:.1e}"), "seconds": round(time.time() - started),
                                   "r2_genetic": round(float(np.corrcoef(score, genetic)[0, 1] ** 2), 5), "r2_outcome": round(float(np.corrcoef(score, seen)[0, 1] ** 2), 5),
                                   "slope_on_genetic": round(float(score @ genetic / (score @ score)), 3), "score_variance_over_outcome_variance": round(float(score.var() / seen.var()), 5)}), flush=True)
    if check:
        dense = (codes.signed(rows).astype(np.float32) - means[rows, None].astype(np.float32)) / scales[:, None].astype(np.float32)
        dense -= (dense @ basis.astype(np.float32)) @ basis.T.astype(np.float32)
        table = (dense.T @ dense).astype(float) / rows.size
        for index, share in enumerate(SHARES):
            exact = np.linalg.solve(table + shift[index] * np.eye(count), outcome)
            apart = float(np.linalg.norm(answer[:, index] - exact) / np.linalg.norm(exact))
            print("CHECK", json.dumps({"per": name, "heritability": float(share), "relative_distance_to_exact": float(f"{apart:.1e}")}), flush=True)
            if apart > 1e-2:
                sys.exit("the conjugate gradients don't give the exact ridge")
np.savez(out, test=test, **scores)
print("GENETIC", json.dumps({"variance_over_outcome_variance": round(float(genetic.var() / seen.var()), 5), "most_possible_r2_outcome": round(float(np.corrcoef(genetic, seen)[0, 1] ** 2), 5)}))
