"""Where the intervals of the draws lose their coverage: shape, levels and noise at the truth, then freed one after another, on the same data sets.

uv run python -m benchmarks.posterior_steps PROCESSES [FIRST_SEED END_SEED]
"""
import json, multiprocessing, sys
from dataclasses import replace
import numpy as np
from benchmarks import posterior_draws as bench
from benchmarks.correctness import BLOCK, SETTINGS, TRAINED, drawn, judged
import numba

@numba.njit(cache=True)
def logistic(x, C, y, V, logw, fixed, block, rounds, burn, thin, seed):
    """The exact posterior of a yes/no trait at a known prior: Polya-Gamma weights drawn anew in every round, two records of a block drawn together. With ``fixed`` weights it is the quadratic's posterior instead."""
    np.random.seed(seed); p, n = x.shape; b, alpha, eta, kappa = np.zeros(p), np.zeros(C.shape[1]), np.zeros(n), y - 0.5
    alpha[0] = np.log(y.mean() / (1 - y.mean())); eta += alpha[0]; kept, total, number, w = np.zeros((p, (rounds - burn) // thin)), np.zeros(n), 0, fixed.copy(); logp = np.empty(4)
    for it in range(rounds):
        if fixed[0] <= 0.0:
            for i in range(n):
                q = eta[i] ** 2 / (4 * np.pi ** 2); part = mean = 0.0
                for k in range(60):
                    d = 1.0 / ((k + 0.5) ** 2 + q); part += np.random.exponential() * d; mean += d
                e = abs(eta[i]); w[i] = part / (2 * np.pi ** 2) + ((np.tanh(0.5 * e) / (2 * e) if e > 1e-6 else 0.25) - mean / (2 * np.pi ** 2))
            if it >= burn: total += w; number += 1
        A = C.T @ (C * w.reshape(-1, 1)); eta -= C @ alpha; L = np.linalg.inv(np.linalg.cholesky(A))
        alpha = L.T @ (L @ (C.T @ (kappa - w * eta)) + np.random.standard_normal(alpha.size)); eta += C @ alpha; res = kappa - w * eta
        for start in range(0, p, block):
            order = np.random.permutation(block) + start
            for i in range(0, block - 1, 2):
                j, k = order[i], order[i + 1]; pj = pk = pjk = sj = sk = 0.0
                for t in range(n):
                    a, c = x[j, t], x[k, t]; pj += w[t] * a * a; pk += w[t] * c * c; pjk += w[t] * a * c; sj += a * res[t]; sk += c * res[t]
                sj += pj * b[j] + pjk * b[k]; sk += pk * b[k] + pjk * b[j]
                for m in range(4):
                    vj, vk = V[j, m // 2], V[k, m % 2]; q1, q2 = pj + 1 / vj, pk + 1 / vk; det = q1 * q2 - pjk * pjk
                    logp[m] = logw[j, m // 2] + logw[k, m % 2] - 0.5 * np.log(vj * vk * det) + 0.5 * (q2 * sj * sj - 2 * pjk * sj * sk + q1 * sk * sk) / det
                u, m, weight = np.random.random(), 0, np.exp(logp - logp.max()); weight /= weight.sum()
                while m < 3 and u > weight[m]: u -= weight[m]; m += 1
                vj, vk = V[j, m // 2], V[k, m % 2]; q1, q2 = pj + 1 / vj, pk + 1 / vk; det = q1 * q2 - pjk * pjk
                newk = (q1 * sk - pjk * sj) / det + np.sqrt(q1 / det) * np.random.standard_normal(); newj = (sj - pjk * newk) / q1 + np.random.standard_normal() / np.sqrt(q1)
                dj, dk = newj - b[j], newk - b[k]; b[j], b[k] = newj, newk
                for t in range(n): move = x[j, t] * dj + x[k, t] * dk; eta[t] += move; res[t] -= w[t] * move
        if it >= burn and (it - burn) % thin == 0 and (it - burn) // thin < kept.shape[1]: kept[:, (it - burn) // thin] = b
    return kept, total / max(number, 1)

def exact_cases(scenario, seed, draw):
    """The exact posterior under the true prior, and the same with the weights held at their posterior mean."""
    x = draw.dosage[:, :TRAINED] - draw.dosage[:, :TRAINED].mean(axis=1)[:, None]; used = [0, -1]
    V = np.exp(draw.nodes[used] + draw.log_scale[:, None]); logw = np.log(np.maximum(draw.weights[draw.is_sv.astype(np.int64)][:, used], 1e-300)); y = draw.trait[:TRAINED].astype(np.float64); out, weights = [], np.zeros(TRAINED)
    for name in ("exact", "exact_fixed_weights"):
        chains = [logistic(np.ascontiguousarray(x), draw.covariates[:TRAINED].copy(), y, V, logw, weights, BLOCK, 5000, 1000, 40, 17 * seed + c) for c in range(4)]
        effects = np.concatenate([c[0] for c in chains], axis=1); middle = np.array([x.T @ c[0].mean(1) for c in chains]); own = np.std(x.T @ effects, axis=1)
        if name == "exact": weights = np.mean([c[1] for c in chains], axis=0)
        found = judged(draw, effects.mean(1), effects)
        out.append({"scenario": scenario, "seed": seed, "step": name, "converged": None, "mixing": float(np.sqrt(np.mean(middle.std(0, ddof=1) ** 2) / np.mean(own ** 2))), "level": 0.0, "noise": None,
                    **{k: found[k] for k in ("people_interval", "people_variance", "error_ratio", "sv", "rare", "common")}, **{"own_" + k: found[k] for k in ("people_variance", "error_ratio", "r2")}, **bench.of_the_svs(draw, effects)})
    return out
# step: the true shape, levels held at the truth, noise held at the truth, reads, the levels' prior centred on the truth
STEPS = {"all_true": (True, True, True, 1, True), "all_true_long": (True, True, True, 5, True), "noise_free": (True, True, False, 1, True), "levels_free": (True, False, False, 1, True), "usual_centre": (True, False, False, 1, False), "learned": (False, False, False, 1, False)}

def one(work):
    scenario, seed = work; draw = drawn(SETTINGS[scenario], seed)
    first = []
    try:
        if SETTINGS[scenario].cases is not None: first = exact_cases(scenario, seed, draw)
        return first + steps(scenario, seed, draw)
    except Exception as error: return first + [{"scenario": scenario, "seed": seed, "step": "failed", "note": repr(error)[:200]}]

def steps(scenario, seed, draw):
    from sv_pgs import posterior_sweeps as sweeps
    from sv_pgs.dosage_store import CODES_PER_DOSAGE
    row, seen = bench.seen_fit(draw)
    if "scoring" not in seen: return [{"scenario": scenario, "seed": seed, "step": "failed", "note": str(row.get("note"))}]
    scoring, made = seen["scoring"], sweeps._trait; rows, per_allele = scoring.store_rows, CODES_PER_DOSAGE / scoring.signed_scales
    def per_record(values):
        whole = np.zeros((draw.dosage.shape[0], *values.shape[1:])); whole[rows] = (values.T * per_allele).T; return whole
    codes = (seen["codes"][rows, :bench.TRAINED].astype(np.int16) - CODES_PER_DOSAGE).astype(np.int8)
    true = replace(scoring.posterior_draws, class_index=draw.is_sv[rows].astype(np.int64), log_scale=draw.log_scale[rows] - 2.0 * np.log(np.abs(per_allele)), log_variance_grid=draw.nodes,
                   log_density=np.log(np.maximum(draw.weights, np.finfo(np.float64).tiny)))
    out, usual, ratio = [], (sweeps.TYPE_SPREAD, sweeps.TOTAL_SPREAD), sweeps.TOTAL_RATIO
    expected = float(np.sum(np.exp(true.log_density)[true.class_index] * np.exp(true.log_scale[:, None] + true.log_variance_grid)))
    for name, (shape, levels, noise, times, centred) in STEPS.items():
        sweeps.TYPE_SPREAD, sweeps.TOTAL_SPREAD = (1e-3, 1e-3) if levels else usual
        start = draw.noise if noise else seen["noise"]; held = noise or draw.normal_trait is not draw.trait; sweeps.TOTAL_RATIO = expected / (sweeps._LOGISTIC_VARIANCE if held else start) if centred else ratio
        sweeps._trait = (lambda *a, **k: replace(made(*a, **k), degrees=0.0)) if noise else made
        try:
            (swept,), (course,) = sweeps.swept_scoring([replace(scoring, posterior_draws=true) if shape else scoring], np.array([start]), codes, draw.covariates[:bench.TRAINED],
                draw.trait[:bench.TRAINED, None], np.ones((bench.TRAINED, 1), dtype=bool), draw.is_sv[rows].astype(np.int64), draw.seed, 1 << 28, times * sweeps.SETTLING, times * sweeps.APART)
        finally: sweeps._trait, (sweeps.TYPE_SPREAD, sweeps.TOTAL_SPREAD), sweeps.TOTAL_RATIO = made, usual, ratio
        effects = per_record(swept.posterior_draws.effects); mean, svs = effects.mean(1), bench.of_the_svs(draw, effects)
        out.append({"scenario": scenario, "seed": seed, "step": name, "converged": bool(row["converged"]), "mixing": float(course.mixing), "level": float(np.abs(course.levels[course.settled:]).max()),
                    "noise": float(course.noises[course.settled:].mean() / draw.noise) if hasattr(course, "noises") else None,
                    **{k: judged(draw, per_record(scoring.coefficients), effects)[k] for k in ("people_interval", "people_variance", "error_ratio", "sv", "rare", "common")},
                    **svs, **{"own_" + k: judged(draw, mean, effects)[k] for k in ("people_variance", "error_ratio", "r2")}})
    return out

if __name__ == "__main__":
    work = [(s, seed) for s in sorted(SETTINGS, key=lambda s: SETTINGS[s].cases or 9) for seed in range(*(map(int, sys.argv[2:4]) if len(sys.argv) > 3 else (1000, 1012)))]
    with multiprocessing.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=4) as pool:
        rows = []
        for group in pool.imap_unordered(one, work):
            rows += group
            for r in group: print("ROW", json.dumps(r), flush=True)
    print("failed:", [r for r in rows if r["step"] == "failed"][:5])
    keys = ("people_interval", "people_variance", "error_ratio", "own_people_variance", "own_error_ratio", "own_r2", "sv_variance", "sv_variance_width", "sv", "rare", "common", "mixing", "level", "noise")
    for label, inside in (("quantitative", lambda r: "cases" not in r["scenario"]), ("quantitative, certified", lambda r: "cases" not in r["scenario"] and r["converged"]), ("30 % cases", lambda r: r["scenario"].endswith("0.3")), ("5 % cases", lambda r: "cases" in r["scenario"] and not r["scenario"].endswith("0.3")), *((s, lambda r, s=s: r["scenario"] == s) for s in SETTINGS)):
        print("==", label)
        for step in ("exact", "exact_fixed_weights", *STEPS):
            mine = [r for r in rows if r["step"] == step and inside(r)]
            if len(mine) > 1: print(f"   {step:14s} n {len(mine)} " + " ".join(f"{k} {np.mean([r[k] for r in mine if r[k] is not None] or [np.nan]):.3f} ({np.std([r[k] for r in mine if r[k] is not None] or [np.nan]) / len(mine)**.5:.3f})" for k in keys))
