"""Ridge regression on the traits of the weights test: one variance for all standardized genotypes, or one per allele; variance and noise where the evidence is highest.
python benchmarks/solution_weights_ridge.py PROCESSES SEEDS SETTING...   (SETTING: strong/1/0.05)"""
import json, multiprocessing, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from benchmarks import correctness as bench

def one(work):
    name, seed = work; ld, causal, h2 = name.split("/"); setting = bench.Setting(ld, float(causal), float(h2)); draw = bench.drawn(setting, seed); training = draw.dosage[:, :bench.TRAINED]; varies = training.std(axis=1) > 0
    x = np.asarray(bench.beyond_covariates(draw, training[varies]), float); y = np.asarray(bench.beyond_covariates(draw, draw.trait[:bench.TRAINED]), float); n = y.size - np.linalg.matrix_rank(np.column_stack([np.ones(y.size), draw.covariates[:bench.TRAINED]]))
    centred = draw.dosage[:, bench.TRAINED:] - training.mean(axis=1)[:, None]; true = draw.effects @ centred; test = centred[varies]; row = {"setting": str(setting), "seed": seed}
    for label, scale in (("ridge", 1.0 / np.sqrt(np.square(x).mean(axis=1))), ("ridge per allele", np.ones(x.shape[0]))):
        z = x * scale[:, None]; values, vectors = np.linalg.eigh(z @ z.T); values = np.maximum(values, 0.0); q = vectors.T @ (z @ y); best = None
        for ratio in np.exp(np.arange(-16.0, 3.01, 0.25)):  # effect variance over noise
            left = (y @ y - np.sum(q * q * ratio / (1 + ratio * values))) / n; value = -0.5 * (n * np.log(left) + np.log1p(ratio * values).sum())
            if best is None or value > best[0]: best = value, ratio
        effects = (vectors @ (q * best[1] / (1 + best[1] * values))) * scale; score = effects @ test; row[label] = round(float(np.corrcoef(true, score)[0, 1] ** 2), 5) if score.std() > 0 else 0.0
        row[label + " at the edge"] = bool(best[1] < 2e-7)
    return row

if __name__ == "__main__":
    seeds = range(*map(int, sys.argv[2].split("-")))
    with multiprocessing.get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for row in pool.imap_unordered(one, [(name, seed) for seed in seeds for name in sys.argv[3:]], chunksize=4): print("RIDGE", json.dumps(row), flush=True)
