"""What the search over orders and the sampler inside the package cost in one fit of a large trait, and what each gives.

    python -m benchmarks.averages.cost COHORT PEOPLE LABEL TRAIT...

``COHORT`` is a folder of ``prior_study.cohort`` with its traits. With another version of the package below these files ``LABEL`` names it and only its own
search runs; ``-`` stands for this version, with the sampler too."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from benchmarks.averages import problems


def main() -> None:
    from benchmarks.prior_study import arms

    root, people, label = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    cohort = arms.Cohort.open(root, "truth", people)
    for name in sys.argv[4:]:
        held: dict = {}
        search, scoring = problems._watched(held, label == "-")
        with search, scoring:
            (result,) = arms.fit_arm(cohort, [root / "study" / name], "full")
        truth, (law,) = np.load(root / "study" / name / "truth.npz"), held["scoring"]
        rows, svs = np.asarray(law.store_rows), cohort.table["is_sv"][np.asarray(law.store_rows)]
        ways = {"package" if label == "-" else label: np.asarray(held["mixture"].mean[:, 0]), "first solution": held["first"]["mean"]}
        if label == "-":
            ways |= {"sampler in the package": held["inside"]["mean"], "the same without the correction": held["inside"]["uncorrected"]}
        means = np.column_stack(list(ways.values()))
        scores, parts = (np.zeros((cohort.test.size, means.shape[1])) for _kind in range(2))
        for first in range(0, rows.size, 1000):
            piece = slice(first, first + 1000)
            columns = (np.asarray(cohort.codes[rows[piece]])[:, cohort.test] - law.signed_means[piece, None]) / law.signed_scales[piece, None]
            scores += columns.T @ means[piece]
            parts += columns[svs[piece]].T @ means[piece][svs[piece]]
        genetic, genetic_svs = np.asarray(truth["genetic_value"])[cohort.test], problems.genetic_svs(cohort, truth)

        def r2(values: np.ndarray, target: np.ndarray) -> float | None:
            return float(np.corrcoef(values, target)[0, 1] ** 2) if np.std(values) > 0.0 and np.std(target) > 0.0 else None

        print("COST " + json.dumps({
            "trait": name, "version": label, "people": people, "records": int(rows.size), "processors": len(os.sched_getaffinity(0)), "fit": round(result["meta"]["fit_seconds"], 1),
            "search": round(held["search"], 1), "solutions": int(held["mixture"].counts[0]), "converged": bool(result["meta"]["converged"]),
            "sampler": {part: round(held["inside"][part], 1) for part in ("seconds", "sampling", "correction")} if label == "-" else None,
            "r2": {way: r2(scores[:, at], genetic) for at, way in enumerate(ways)}, "sv_r2": {way: r2(parts[:, at], genetic_svs) for at, way in enumerate(ways)},
        }), flush=True)


if __name__ == "__main__":
    main()
