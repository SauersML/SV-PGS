"""seeds4.py one SETTING DRAW NUMBER ARM : the same data fitted NUMBER times: with another seed (ARM seed), or with seed 0 and other orders of the records in the search for solutions (ARM orders).
seeds4.py all WORKERS NUMBER OUTER : PLAN, each part in its commit's tree under OUTER, then the tables."""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
PLAN = [(tree, "strong_ld_0.05_causal_h0.2_cases_0.05", draw, "seed") for draw in (1, 3, 4, 6) for tree in ("156b8488", "396cccdb")]
if sys.argv[1] == "one":
    sys.path.insert(0, os.getcwd())
    import dataclasses, time, numpy as np
    from benchmarks import correctness, harmless
    from sv_pgs import fit_model
    setting, number, seeds, arm = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; kept, moved, generator, shift = {}, [0], np.random.default_rng, [0]; whole = fit_model.fit
    def keeping(request): kept["m"] = whole(request); return kept["m"]
    fit_model.fit = keeping
    def other_orders(seed=None):  # the package draws an order from [seed, number of the order]
        if arm == "orders" and isinstance(seed, list) and len(seed) == 2: moved[0] += 1; return generator([seed[0], seed[1], shift[0]] if shift[0] else seed)
        return generator(seed)
    draw = correctness.drawn(correctness.SETTINGS[setting], number); np.random.default_rng = other_orders; given = harmless.as_drawn(draw); true = draw.effects @ draw.dosage[:, correctness.TRAINED:]; base = None
    def plain(value):
        try: return [round(float(v), 4) for v in np.asarray(value, dtype=np.float64).ravel()[:6]]
        except (TypeError, ValueError): return str(value)[:80]
    for seed in range(seeds):
        print(f"SEED {seed}", file=sys.stderr, flush=True); print(f"SEED {seed}", flush=True)
        shift[0], moved[0] = seed, 0; began = time.time(); score, deviation, said = harmless.scored(dataclasses.replace(given, seed=seed if arm == "seed" else 0)); model = kept["m"]
        base = score if base is None else base; move = np.abs(score - base)
        print(json.dumps({"setting": setting, "draw": number, "arm": arm, "seed": seed, "orders_drawn": moved[0], "settled": said["converged"], "open": said["open_gain"], "solutions": int(np.count_nonzero(model.scoring[0].posterior_draws.weights)), "seconds": round(time.time() - began, 1),
            "r2": float(np.corrcoef(score, true)[0, 1] ** 2) if score.std() > 0 else 0.0, "spread": float(score.std()), "of_spread": float(move.max() / max(base.std(), 1e-300)), "deviations": float((move / deviation).max()), "deviation": float(np.median(deviation)),
            "says": {key: plain(value) for key, value in model.certificate.items()}}), flush=True)
else:
    def run(part):
        tree, setting, number, arm = part; where = f"{sys.argv[4]}/{tree}"; work = f"{where}/w_{setting}_{number}_{arm}"; os.makedirs(work, exist_ok=True)
        done = subprocess.run([sys.executable, __file__, "one", setting, str(number), sys.argv[3], arm], cwd=where, env=os.environ | {"PYTHONPATH": where, "TMPDIR": work, "NUMBA_NUM_THREADS": "2"}, capture_output=True, text=True, timeout=3000)
        if done.returncode: print("FAILED", tree, setting, number, done.stderr[-700:].replace("\n", " "), flush=True)
        for text in (done.stdout, done.stderr):
            seed = "?"
            for line in text.splitlines():
                if line.startswith("SEED "): seed = line[5:]
                elif "prior average" in line or "ended uncertified" in line: print(f"SAYS {tree} {setting} {number} seed {seed}: {line[-600:]}", flush=True)
        return [json.loads(line) | {"tree": tree} for line in done.stdout.splitlines() if line.startswith("{")]
    with ThreadPoolExecutor(int(sys.argv[2])) as pool: rows = [row for found in pool.map(run, PLAN) for row in found]
    for row in rows: print("ROW", json.dumps({key: value for key, value in row.items() if key != "says"}))
    for key in dict.fromkeys((r["setting"], r["draw"], r["arm"], r["tree"]) for r in rows):
        own = [r for r in rows if (r["setting"], r["draw"], r["arm"], r["tree"]) == key]; low = [r["r2"] for r in own]
        print("##", *key, f"| {len(own)} fits, r2 {min(low):.4f} to {max(low):.4f}, at most .01: {sum(v <= 0.01 for v in low)} | largest move {max(r['of_spread'] for r in own):.2g} of the spread, {max(r['deviations'] for r in own):.2f} deviations | seconds {sum(r['seconds'] for r in own):.0f} | orders drawn {own[-1]['orders_drawn']}")
        for r in rows:
            if (r["setting"], r["draw"], r["arm"], r["tree"]) == key: print(f"   seed {r['seed']} r2 {r['r2']:.4f} spread {r['spread']:.4g} moved {r['of_spread']:.1e} of it, {r['deviations']:.2f} deviations | solutions {r['solutions']} settled {r['settled']} open {r['open']:.1e} {r['seconds']} s")
    if rows: print("a certificate:", json.dumps(rows[0]["says"])[:1500])
