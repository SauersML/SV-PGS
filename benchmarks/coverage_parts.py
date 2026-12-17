"""Where do the package's intervals lose coverage: in the total prior variance it learns, in how it splits it over the records, or in its posterior?

    uv run python benchmarks/coverage_parts.py OUT --draws 0 50 --at-once 4

Every record has an effect, traits are quantitative. Each draw of ``benchmarks/correctness.py`` is fitted by the package. Its posterior is then
compared with the closed form of a posterior that treats records as independent, on the same draw:

``bound``     total variance and noise maximize the bound, true relative sizes of the effects
``total``     total variance and noise are those the fit learned, true relative sizes
``records``   every record's prior variance and the noise are those the fit learned
``package``   the fit itself

``total`` less ``bound`` is what the learned total costs, ``records`` less ``total`` what its split over the records costs, and ``package`` less
``records`` what its posterior costs."""
import argparse
import itertools
import json
import os
import signal
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import correctness  # noqa: E402
from benchmarks.summarize import table_text  # noqa: E402

SETTINGS = [name for name, setting in correctness.SETTINGS.items() if setting.causal == 1.0 and setting.cases is None]
MEASURES = ("people_variance", "error_ratio", "people_error", "sv", "rare", "common", "strongest")
SHOWN = ("people_variance", "sv", "rare", "common")
PARTS = ("bound", "total", "records", "package")
SECONDS = 400
"""A fit that takes longer has no row."""


def independent(draw, variance: np.ndarray, noise: float) -> dict:
    """The posterior at these prior variances per allele [records]: the exact mean, and each record's own standard deviation."""
    genotypes, scale = correctness.standardized(draw)
    kept = (scale > 0.0) & (variance > 0.0)
    root = np.sqrt(variance[kept])
    weighted = (root * scale[kept])[:, None] * correctness.beyond_covariates(draw, genotypes[kept, : correctness.TRAINED])
    trait = correctness.beyond_covariates(draw, draw.trait[: correctness.TRAINED])
    gram = weighted @ weighted.T
    mean, draws = np.zeros(correctness.RECORDS), np.zeros((correctness.RECORDS, 1000))
    mean[kept] = root * np.linalg.solve(gram + noise * np.eye(root.size), weighted @ trait)
    spread = root * np.sqrt(noise / (np.diag(gram) + noise))
    draws[kept] = mean[kept, None] + spread[:, None] * np.random.default_rng([correctness.SEED, draw.seed, 4]).standard_normal((root.size, 1000))
    return correctness.judged(draw, mean, draws)


def one(out: Path, name: str, seed: int) -> None:
    from benchmarks.prior_study import arms

    draw, results, fit_arm = correctness.drawn(correctness.SETTINGS[name], seed), [], arms.fit_arm

    def keeping(*arguments, **named):
        found = fit_arm(*arguments, **named)
        results.extend(found)
        return found

    def too_long(_signal, _frame):
        raise TimeoutError

    arms.fit_arm = keeping
    signal.signal(signal.SIGALRM, too_long)
    signal.alarm(SECONDS)
    try:
        fitted = correctness.by_the_package(draw, "full")
    except TimeoutError:
        return
    signal.alarm(0)
    if "people_variance" not in fitted:
        return
    (result,) = results
    true, rows = np.exp(draw.log_scale + draw.nodes[-1]), result["rows"]
    learned = np.zeros(correctness.RECORDS)
    learned[rows] = result["prior_variance"] / result["genotype_variance"]
    size = np.zeros(correctness.RECORDS)
    size[rows] = result["genotype_variance"]
    parts = {"sv": draw.is_sv, "rare": draw.is_rare & ~draw.is_sv, "common": ~draw.is_rare & ~draw.is_sv}
    found = {
        "bound": correctness.closed_form(draw, "bound", "independent"), "total": independent(draw, fitted["learned_variance"] * true, fitted["noise"] * draw.noise),
        "records": independent(draw, learned, fitted["noise"] * draw.noise), "package": fitted,
    }
    row = {"scenario": name, "seed": seed, "converged": fitted["converged"], "learned_variance": fitted["learned_variance"]}
    row |= {f"learned_{kind}": float((learned * size)[members].sum() / (true * size)[members].sum()) for kind, members in parts.items()}
    row |= {f"{method}.{measure}": values[measure] for method, values in found.items() for measure in MEASURES}
    (out / f"{name}.{seed}.json").write_text(json.dumps(row))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--draws", type=int, nargs=2, default=(0, 50))
    parser.add_argument("--at-once", type=int, default=4)
    parser.add_argument("--one", nargs=2)
    given = parser.parse_args()
    given.out.mkdir(parents=True, exist_ok=True)
    if given.one:
        return one(given.out, given.one[0], int(given.one[1]))
    threads = {name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")} | {"NUMBA_NUM_THREADS": "2"}

    def run(part: tuple[int, str]) -> None:
        with open(given.out / "log.txt", "a") as log:
            subprocess.run([sys.executable, os.path.abspath(__file__), str(given.out), "--one", part[1], str(part[0])], env=os.environ | threads, stderr=log, stdout=log)

    with ThreadPoolExecutor(given.at_once) as pool:
        list(pool.map(run, itertools.product(range(*given.draws), SETTINGS)))
    rows = [json.loads(path.read_text()) for path in sorted(given.out.glob("*.json"))]
    columns = ("scenario", "seed", "converged", "learned_variance", "learned_sv", "learned_rare", "learned_common", *(f"{part}_{measure}" for part in PARTS for measure in SHOWN))
    (given.out / "parts.tsv").write_text(table_text(columns, [{name.replace(".", "_"): value for name, value in row.items() if name.replace(".", "_") in columns} | {"converged": "yes" if row["converged"] else "no"} for row in rows]))

    def shown(values: list[float]) -> str:
        return f"{100 * statistics.fmean(values):6.1f} ({100 * statistics.stdev(values) / len(values) ** 0.5:.1f})"

    for name in SETTINGS:
        mine = [row for row in rows if row["scenario"] == name]
        print(f"\n{name}: {len(mine)} fits of {given.draws[1] - given.draws[0]}, {sum(row['converged'] for row in mine)} converged; learned over true variance, medians:",
              ", ".join(f"{kind} {statistics.median(row[f'learned{kind}'] for row in mine):.2f}" for kind in ("_variance", "_sv", "_rare", "_common")))
        for measure in MEASURES:
            if measure == "error_ratio":
                print(f"{measure:16}", "  ".join(f"{method} {statistics.median(row[f'{method}.{measure}'] for row in mine):.2f}" for method in ("bound", "total", "records", "package")))
                continue
            steps = [[row[f"{after}.{measure}"] - row[f"{before}.{measure}"] for row in mine] for before, after in (("bound", "total"), ("total", "records"), ("records", "package"))]
            print(f"{measure:16}", "  ".join(f"{method} {shown([row[f'{method}.{measure}'] for row in mine])}" for method in ("bound", "total", "records", "package")), " | steps: total, split, posterior ", "  ".join(map(shown, steps)))


if __name__ == "__main__":
    main()
