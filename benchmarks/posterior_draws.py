"""Do the intervals hold when all effects are drawn together (``sv-pgs draws``), and not each on its own?

Data sets, fits and the judgement are those of ``correctness.py``: effects come from a prior, the package learns its own, and a 90%
interval should hold the truth in 90%. Here every data set is fitted once and that fit is judged with several laws of its draws, so that
they differ in nothing else.

    uv run python -m benchmarks.posterior_draws fits OUT --draws 0 20 --at-once 8

``package``         The fit's own law, where the records are independent and the prior and the noise are known.
``draws``           ``sv-pgs draws``: all effects together, with a level for each type of variants, and the noise, that move.
``one_level``       The same with one level for all variants.
``wide``            ``draws`` with twice the prior spread between the types' levels.
``short``, ``long`` ``draws`` with half and with five times the reads: what the reads of ``draws`` leave out.
``true_shape``      ``draws`` with the prior the effects came from in the place of the learned one: what a wrong shape costs.

``python -m benchmarks.summarize posterior_draws`` makes the tables; fits without a certificate are counted apart."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import correctness
from benchmarks.correctness import (
    SETTINGS,
    TRAINED,
    Draw,
    by_the_package,
    drawn,
    inside,
    judged,
)
from benchmarks.summarize import FITS, mean_error, read_table, table_text

LAWS = {"draws": (1.0, True, 1.0), "one_level": (1.0, False, 1.0), "wide": (2.0, True, 1.0), "short": (1.0, True, 0.5), "long": (1.0, True, 5.0), "true_shape": (1.0, True, 1.0)}
"""Law -> the types' prior spread, whether each type has a level, and how many times the usual reads it takes."""
MEASURES = ("people_variance", "people_interval", "people_error", "error_ratio", "sv", "rare", "common", "strongest")
OWN = ("sv_variance", "sv_variance_width", "level_snv", "level_sv", "level_snv_width", "level_sv_width", "mixing", "records_kept")
"""Whether the interval of the SVs' genetic variance holds the true one, and its width over the true genetic variance; the types' log levels,
mean and standard deviation over the draws; the chains' spread over one's own."""


def seen_fit(draw: Draw) -> tuple[dict, dict]:
    """The package's fit judged by its own law, and the scoring model, the noise and the codes behind it."""
    from benchmarks.prior_study import arms

    seen: dict = {}
    fit_arm = arms.fit_arm

    def watched(cohort, *arguments, **named):
        keep = arms.engine_scores

        def both(scoring, people):
            seen["scoring"] = scoring
            return keep(scoring, people)

        arms.engine_scores = both
        results = fit_arm(cohort, *arguments, **named)
        seen["noise"], seen["codes"] = results[0]["meta"]["noise_variance"], cohort.codes
        return results

    arms.fit_arm = watched
    try:
        return by_the_package(draw, "full"), seen
    finally:
        arms.fit_arm = fit_arm


def of_the_svs(draw: Draw, effects: np.ndarray) -> dict:
    """The SVs' genetic variance among the people in training, for draws [records, K] of the effects per allele."""
    centred = draw.dosage[:, :TRAINED] - draw.dosage[:, :TRAINED].mean(axis=1)[:, None]
    true, found = (draw.effects[draw.is_sv] @ centred[draw.is_sv]).var(), (centred[draw.is_sv].T @ effects[draw.is_sv]).var(axis=0)
    low, high = np.quantile(found, [0.05, 0.95])
    return {"sv_variance": float(inside(np.array([true]), found[None])[0]), "sv_variance_width": float((high - low) / (draw.effects @ centred).var())}


def laws(draw: Draw) -> list[dict]:
    """One data set's rows, one per law."""
    from sv_pgs import posterior_sweeps
    from sv_pgs.dosage_store import CODES_PER_DOSAGE

    began = time.perf_counter()
    row, seen = seen_fit(draw)
    row = {"method": "package", "seconds": time.perf_counter() - began} | {name: value for name, value in row.items() if name in (*FITS, *MEASURES)}
    if "scoring" not in seen:
        return [row]
    scoring = seen["scoring"]
    rows, per_allele = scoring.store_rows, CODES_PER_DOSAGE / scoring.signed_scales

    def per_record(values: np.ndarray) -> np.ndarray:
        whole = np.zeros((draw.dosage.shape[0], *values.shape[1:]))
        whole[rows] = (values.T * per_allele).T
        return whole

    row |= of_the_svs(draw, per_record(scoring.posterior_draws.tile(0, rows.size))) | {"records_kept": rows.size}
    found = [row]
    codes = (seen["codes"][rows, :TRAINED].astype(np.int16) - CODES_PER_DOSAGE).astype(np.int8)
    law = scoring.posterior_draws
    # The true prior in the same terms: an effect per allele is ``per_allele`` times the standardized one.
    true = replace(
        law, class_index=draw.is_sv[rows].astype(np.int64), log_scale=draw.log_scale[rows] - 2.0 * np.log(np.abs(per_allele)), log_variance_grid=draw.nodes,
        log_density=np.log(np.maximum(draw.weights, np.finfo(np.float64).tiny)),
    )
    for name, (spread, by_type, times) in LAWS.items():
        posterior_sweeps.TYPE_SPREAD = spread
        kind = draw.is_sv[rows].astype(np.int64) if by_type else np.zeros(rows.size, dtype=np.int64)
        began = time.perf_counter()
        (swept,), (course,) = posterior_sweeps.swept_scoring(
            [replace(scoring, posterior_draws=true) if name == "true_shape" else scoring], np.array([seen["noise"]]), codes, draw.covariates[:TRAINED], draw.trait[:TRAINED, None], np.ones((TRAINED, 1), dtype=bool), kind, draw.seed, 1 << 28,
            round(times * posterior_sweeps.SETTLING), round(times * posterior_sweeps.APART),
        )
        seconds, effects, levels = time.perf_counter() - began, per_record(swept.posterior_draws.effects), course.levels[course.settled :]
        found.append({
            "method": name, "seconds": seconds, "converged": row["converged"], "note": row.get("note", ""), "records_kept": rows.size, "mixing": course.mixing,
            **judged(draw, per_record(scoring.coefficients), effects), **of_the_svs(draw, effects),
            **{f"level_{label}": float(levels[..., c].mean()) for c, label in enumerate(("snv", "sv")) if c < levels.shape[2]},
            **{f"level_{label}_width": float(levels[..., c].std()) for c, label in enumerate(("snv", "sv")) if c < levels.shape[2]},
        })
    return found


def one(work: tuple[str, int, str, int]) -> list[dict]:
    scenario, seed, commit, share = work
    setting = SETTINGS[scenario]
    try:
        found = laws(drawn(setting, seed))
    except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        found = [{"method": "package", "converged": "", "note": f"no score: {type(error).__name__}: {error}"[:200].replace("\n", " ")}]
    same = {
        "scenario": scenario, "heritability": setting.heritability, "seed": seed, "trained": "all", "people": TRAINED, "records": correctness.RECORDS, "variants": "all", "scored": "all",
        "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "cores": share, "commit": commit, "tool": "SV-PGS", "python": platform.python_version(),
    }
    rows = [same | row for row in found]
    for row in rows:
        row["converged"] = {True: "yes", False: "no"}.get(row["converged"], "")
        print("ROW", json.dumps(row), flush=True)
    return rows


def tables(folder: Path) -> dict[str, str]:
    """``coverage.tsv``: every law's mean of each measure over the fits with a certificate, and how many had none."""
    cells: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in read_table(folder / "fits.tsv", (*FITS, *MEASURES, *OWN)):
        cells.setdefault((row["scenario"], row["method"]), []).append(row)
    lines = []
    for (scenario, method), rows in cells.items():
        for certified in ("yes", "no"):
            mine = [row for row in rows if row["converged"] == certified]
            for measure in (*MEASURES, *OWN, "seconds"):
                if values := [float(row[measure]) for row in mine if row[measure]]:
                    mean, error = mean_error(values)
                    lines.append({"scenario": scenario, "method": method, "certified": certified, "measure": measure, "fits": len(values), "mean": mean, "se": error})
    return {"coverage.tsv": table_text(("scenario", "method", "certified", "measure", "fits", "mean", "se"), lines)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("fits",))
    parser.add_argument("out", type=Path)
    parser.add_argument("--settings", nargs="+", choices=list(SETTINGS), default=list(SETTINGS))
    parser.add_argument("--draws", type=int, nargs=2, default=(0, 20), metavar=("FIRST", "END"))
    parser.add_argument("--at-once", type=int, default=1, help="processes, each on its share of the cores")
    given = parser.parse_args()
    share = max(1, len(os.sched_getaffinity(0)) // given.at_once)
    os.environ |= {"NUMBA_NUM_THREADS": str(share), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    commit = subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], stdout=subprocess.PIPE, check=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    work = [(scenario, seed, commit, share) for seed in range(*given.draws) for scenario in given.settings]
    with multiprocessing.get_context("spawn").Pool(given.at_once) as pool:
        rows = [row for found in pool.imap_unordered(one, work) for row in found]
    order = ("package", *LAWS)
    rows.sort(key=lambda row: (list(SETTINGS).index(row["scenario"]), row["seed"], order.index(row["method"])))
    given.out.mkdir(parents=True, exist_ok=True)
    (given.out / "fits.tsv").write_text(table_text((*FITS, *MEASURES, *OWN), rows))
    sys.stdout.write(tables(given.out)["coverage.tsv"])


if __name__ == "__main__":
    main()
