"""How much more work is a curvature whose columns are solved in portions, and how much less does it hold?

    uv run python -m benchmarks.curvature_portions COHORT OUT [--people 5000] [--records 100000] [--most 40]

COHORT is a folder of ``benchmarks.panel_cohort``. One yes/no trait is fitted as in ``benchmarks.held_memory --plain``. Each of its first ``--most`` curvatures is solved as
the fit does, with all columns at once, and then again in portions of a half, a quarter, an eighth and a sixteenth of them. The fit goes on with the first answer.
``OUT/portions.tsv`` has a row for each solve: ``columns`` and ``width``, the ``products`` with the genotypes and the ``read`` columns in them, the most columns ``kept`` at
once (each is two numbers a record), ``seconds``, the ``error`` that the solve returned and the one it ``made``, against a solve a thousand times closer.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from benchmarks import held_memory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--people", type=int, default=5_000)
    parser.add_argument("--records", type=int, default=100_000)
    parser.add_argument("--most", type=int, default=40)
    given = parser.parse_args()
    given.out.mkdir(parents=True, exist_ok=True)
    from sv_pgs import band_solve, full_data_fit

    whole, solved, rows = band_solve.inverse_form, band_solve._solved, []

    def compared(product, solve, right, tolerance):
        if len({row["curvature"] for row in rows}) >= given.most:
            return whole(product, solve, right, tolerance)
        read, kept, now = [0], [0], [0]

        def counted(values):
            read[0] += values.shape[1]
            now[0] += values.shape[1]
            kept[0] = max(kept[0], now[0])
            return product(values)

        def portion(*arguments, **keywords):
            now[0] = 0
            return solved(*arguments, **keywords)

        band_solve._solved = portion
        close = whole(product, solve, right, tolerance / 1000)
        values, vectors = np.linalg.eigh(close.form)
        seen = np.abs(values) > np.finfo(np.float64).eps * values.size * np.abs(values).max()
        whitened = vectors[:, seen] / np.sqrt(np.abs(values[seen]))
        answer, number, columns = None, len({row["curvature"] for row in rows}), right.shape[1]
        for width in dict.fromkeys(max(1, -(-columns // parts)) for parts in (1, 2, 4, 8, 16)):
            read[0] = kept[0] = now[0] = 0
            began = time.perf_counter()
            if width == columns:
                found = answer = whole(counted, solve, right, tolerance)
            else:
                found = band_solve.inverse_form_in_portions(counted, solve, right, tolerance, width)
            rows.append({
                "curvature": number, "records": right.shape[0], "columns": columns, "width": width, "tolerance": f"{tolerance:.2e}", "products": found.products, "read": read[0],
                "kept": kept[0], "seconds": f"{time.perf_counter() - began:.2f}", "error": f"{found.error:.2e}", "negative": found.negative,
                "made": f"{np.linalg.norm(whitened.T @ (found.form - close.form) @ whitened, 2):.2e}",
            })
            (given.out / "portions.tsv").write_text("\n".join(["\t".join(rows[0]), *("\t".join(map(str, row.values())) for row in rows)]) + "\n")
        band_solve._solved = solved
        return answer

    full_data_fit.inverse_form = compared
    held_memory.one(given.cohort, given.out, given.people, given.records, 1, 0, 40, 200, 1)


if __name__ == "__main__":
    main()
