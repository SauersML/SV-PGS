"""avgdraws.py TREE COMMIT FIRST END LANES : why do 90 % intervals of a measured trait's score hold less than 90 % under the true law?

On the traits of benchmarks/correctness.py where every record acts: the exact average over size and noise ("averaged"), and the package under the true law ("true_prior"), whose 64 draws are
also asked how alike they are: two states of one chain (columns j and j + 32), chains next to each other (one block of 4) and chains 8 apart, which are the two ways to copy 8 ancestors."""
import base64, itertools, json, lzma, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np

tree, commit, first, end, lanes = Path(sys.argv[1]), sys.argv[2], *map(int, sys.argv[3:6])
script = tree / "benchmarks/correctness.py"
text = script.read_text()
mark = '    return {\n        "r2": float(product[0, 1] ** 2'
assert text.count(mark) == 1 and text.count("def judged(") == 1
text = text.replace(mark, mark.replace("return {\n", "return {\n        **of_draws(true, score, spread),\n"))
text = text.replace("def judged(", '''def of_draws(true: np.ndarray, score: np.ndarray, spread: np.ndarray) -> dict:
    """How alike the draws of the people's scores are, and what the intervals hold that some of them give. ``spread`` [people, 64]: less the mean."""
    if spread.shape[1] != 64:
        return {}
    alike, column = spread.T @ spread / np.square(spread).sum() * 64, np.arange(64)
    chain, state = column % 32, column // 32
    same = lambda where: float(alike[where & (column[:, None] != column)].mean())
    together = state[:, None] == state
    eighth = {"by_four": column[:32:4], "by_first": column[:8]}
    error = np.abs(true - score)
    return {
        "alike_chain": same(chain[:, None] == chain), "alike_block": same(together & (chain[:, None] // 4 == chain // 4)), "alike_mod": same(together & (chain[:, None] % 8 == chain % 8)),
        "alike_others": same((chain[:, None] // 4 != chain // 4) & (chain[:, None] % 8 != chain % 8)),
        "first_state": float(inside(true, (score[:, None] + spread)[:, :32]).mean()), "second_state": float(inside(true, (score[:, None] + spread)[:, 32:]).mean()),
        # Eight draws around a mean that all of them gave: Student's t with 8 degrees of freedom.
        **{f"eight_{name}": float((error <= 1.8595 * np.sqrt(np.square(spread[:, own]).mean(axis=1))).mean()) for name, own in eighth.items()},
    }


def judged(''')
compile(text, str(script), "exec")
script.write_text(text)
settings = [f"{ld}_ld_1_causal_h{h2}" for ld, h2 in itertools.product(("none", "strong"), ("0.05", "0.2"))]
out, began, cores, free = tree / "out", time.time(), sorted(os.sched_getaffinity(0)), Queue()
(out / "rows").mkdir(parents=True)
share = len(cores) // lanes
for lane in range(lanes):
    free.put(cores[lane * share : (lane + 1) * share])
threads = {name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")} | {"NUMBA_NUM_THREADS": str(share), "PYTHONPATH": str(tree)}


def part(task: tuple[int, str]) -> None:
    (start, setting), mine = task, free.get()
    for name in ("averaged", "true_prior"):
        command = ["taskset", "-c", ",".join(map(str, mine)), sys.executable, str(script), "one", str(out), "--settings", setting, "--draws", str(start), str(start + 5), "--methods", f"{name}={commit}"]
        ended = subprocess.run(command, cwd=tree, env=os.environ | threads, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if ended.returncode:
            print("FAILED", name, setting, start, ended.stdout[-700:].replace("\n", " | "), flush=True)
    free.put(mine)


with ThreadPoolExecutor(lanes) as pool:
    list(pool.map(part, itertools.product(range(first, end, 5), settings)))
rows = [json.loads(line) for path in sorted((out / "rows").glob("*.jsonl")) for line in path.read_text().splitlines()]
found = {(row["scenario"], row["seed"], row["method"]): row for row in rows if "r2" in row}
print("TABLES", len(rows), "rows,", len(found), "with a score, after", round((time.time() - began) / 60), "minutes")
shown = lambda values: f"{np.mean(values):.4f} +- {np.std(values, ddof=1) / np.sqrt(len(values)):.4f}"
for setting in settings:
    seeds = [seed for seed in range(first, end) if all((setting, seed, name) in found for name in ("averaged", "true_prior"))]
    exact, chains = ([found[setting, seed, name] for seed in seeds] for name in ("averaged", "true_prior"))
    print("##", setting, len(seeds), "pairs")
    for measure in ("people_interval", "people_variance", "r2", "error_ratio", "learned_variance", "noise"):
        a, b = (np.array([row[measure] for row in own]) for own in (exact, chains))
        print(f"   {measure:17s} exact {shown(a)}   package {shown(b)}   package less exact {shown(b - a)}")
    for measure in ("first_state", "second_state", "eight_by_four", "eight_by_first"):
        a, b = np.array([row["people_interval"] for row in exact]), np.array([row[measure] for row in chains])
        print(f"   {measure:17s} {shown(b)}   less exact {shown(b - a)}")
    print("   alike:", {name: shown([row[name] for row in chains]) for name in ("alike_chain", "alike_block", "alike_mod", "alike_others")})
packed = base64.b64encode(lzma.compress("\n".join(json.dumps(row) for row in rows).encode(), preset=9)).decode()
print("PACKED", len(packed))
print("\n".join(packed[i : i + 200] for i in range(0, len(packed), 200)))
print("END")
