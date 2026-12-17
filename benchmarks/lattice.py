"""Does a finer lattice under the prior's densities change a fit? The studies are those of ``benchmarks/drivers.py`` and the draws of
``benchmarks/correctness.py``.

    python -m benchmarks.lattice --point 5000 [--move causal=1 ...] [--limit 900]
    python -m benchmarks.lattice --draw strong_ld_1_causal_h0.2 1000
    python -m benchmarks.lattice --table lines.jsonl

Every study is fitted four times by one package: as it is (``package``: a fit whose lattice check fails is made again on another lattice), and on
the start lattice at its own spacing, half of it and a quarter, each without that second fit. One JSON line per study is printed."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np

from benchmarks import correctness, drivers

ARMS = {"package": None, "whole": 1, "half": 2, "quarter": 4}
"""How many nodes stand where the start lattice has one; None: the package's own way."""
KEPT = ("r2", "slope", "converged", "seconds", "components", "never_tried", "found_nothing", "refusals")


def divided(nodes: np.ndarray, parts: int) -> np.ndarray:
    """Every cell of the lattice in ``parts`` equal ones, by their midpoints: the same interval."""
    spacing = nodes[1] - nodes[0]
    return nodes[0] - 0.5 * spacing + spacing / parts * (np.arange(parts * nodes.size) + 0.5)


@contextmanager
def on_lattice(parts: int | None) -> Iterator[dict[str, list]]:
    """Fits inside stand on the start lattice in ``parts``. Yields what they did: every search's lattice, evidence and end, and every lattice check."""
    from sv_pgs import full_data_fit, stage2_wiring

    start, check, search = stage2_wiring.stage0_lattice, stage2_wiring.lattice_check, full_data_fit.fit_hyperparameters
    seen: dict[str, list] = {"searches": [], "checks": []}

    def lattice(*arguments, **options):
        nodes, floor, top = start(*arguments, **options)
        return (nodes if parts is None else divided(nodes, parts)), floor, top

    def checked(prior, *arguments):
        found = check(prior, *arguments)
        seen["checks"].append([prior.grid_size, found.refined_log_normalizer, found.refined_moments, found.gain_past_top, bool(found.refine), bool(found.extend)])
        return found if parts is None else dataclasses.replace(found, tolerance=np.inf)

    def searched(prior, *arguments, **options):
        fits = search(prior, *arguments, **options)
        seen["searches"].append([prior.grid_size, len(prior.annotation_groups), [[fit.evidence, fit.evidence_error, bool(fit.certified)] for fit in fits]])
        return fits

    with (mock.patch.object(stage2_wiring, "stage0_lattice", lattice), mock.patch.object(stage2_wiring, "lattice_check", checked),
          mock.patch.object(full_data_fit, "fit_hyperparameters", searched)):
        yield seen


def fit_study(study: drivers.Study) -> tuple[list[dict], np.ndarray]:
    """Each trait's results, and the held-out people's scores [people, traits]."""
    scores, judge = [], drivers.judged

    def judged(study, trait, score):
        scores.append(np.asarray(score, dtype=np.float64).copy())
        return judge(study, trait, score)

    with mock.patch.object(drivers, "judged", judged):
        rows = drivers.package(study, False)
    return rows, np.column_stack(scores)


def fit_draw(draw: correctness.Draw) -> tuple[list[dict], np.ndarray]:
    scores, judge = [], correctness.judged

    def judged(draw, mean, draws):
        scores.append(mean @ draw.dosage[:, correctness.TRAINED:])
        return judge(draw, mean, draws)

    with mock.patch.object(correctness, "judged", judged):
        row = correctness.by_the_package(draw, "full")
    return [row | {"converged": "yes" if row["converged"] in (True, "yes") else "no", "refusals": row["note"]}], np.column_stack(scores)


def compared(data: object, fit: Callable, first: int, limit: int) -> dict:
    """``fit`` of the same ``data`` by every version, beginning with number ``first``: the first one of a process also compiles."""
    line, scores = {"arms": {}, "apart": {}, "failed": {}}, {}
    names = list(ARMS)
    for name in names[first % len(names):] + names[: first % len(names)]:
        began = time.perf_counter()
        try:
            with drivers.at_most(limit), on_lattice(ARMS[name]) as seen:
                rows, scores[name] = fit(data)
            seconds = time.perf_counter() - began
            line["arms"][name] = [{key: row.get(key) for key in KEPT} | {"seconds": seconds} | seen for row in rows]
        except (Exception, drivers.Stopped) as error:  # a fit that fails is a result
            line["failed"][name] = [f"{type(error).__name__}: {error}"[:300], traceback.format_exc().splitlines()[-3:-1]]
    for name in scores.keys() - {"whole"}:
        if "whole" in scores:
            line["apart"][name] = (np.std(scores[name] - scores["whole"], axis=0) / np.maximum(np.std(scores["whole"], axis=0), 1e-300)).tolist()
    return line


def table(lines: list[dict]) -> str:
    """Per version: traits, r2, converged, and against ``whole`` on the same traits the r2 and seconds, with the standard error over studies."""
    out = ["| version | traits | r2 | converged | failed | r2 against whole (s.e.) | largest gain, loss | seconds against whole |", "|---|---|---|---|---|---|---|---|"]
    for name in ARMS:
        rows = [row for line in lines for row in line["arms"].get(name, [])]
        both = [line for line in lines if name in line["arms"] and "whole" in line["arms"]]
        gains = [[a["r2"] - b["r2"] for a, b in zip(line["arms"][name], line["arms"]["whole"])] for line in both]
        flat, means = np.concatenate(gains), np.array([np.mean(gain) for gain in gains])
        ratio = np.exp(np.mean([np.log(line["arms"][name][0]["seconds"] / line["arms"]["whole"][0]["seconds"]) for line in both]))
        out.append(
            f"| {name} | {len(rows)} | {np.mean([row['r2'] for row in rows]):.4f} | {sum(row['converged'] == 'yes' for row in rows)} | {sum(name in line['failed'] for line in lines)} "
            f"| {means.mean():+.4f} ({means.std(ddof=1) / np.sqrt(means.size):.4f}) | {flat.max():+.4f}, {flat.min():+.4f} | {ratio:.2f} |"
        )
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--point", type=int)
    parser.add_argument("--move", type=drivers.moved_knob, action="append", default=[])
    parser.add_argument("--draw", nargs=2, metavar=("SETTING", "SEED"), help="a setting of benchmarks/correctness.py, and a seed")
    parser.add_argument("--limit", type=int, default=900, help="seconds after which a fit is stopped")
    parser.add_argument("--table", type=Path)
    arguments = parser.parse_args()
    if arguments.table is not None:
        print(table([json.loads(text) for text in arguments.table.read_text().splitlines() if text.startswith("{")]))
        return
    threads, slot = int(os.environ["NUMBA_NUM_THREADS"]), int(os.environ.get("SLOT", 0))
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[slot * threads : (slot + 1) * threads])
    if arguments.draw is not None:
        setting, seed = arguments.draw[0], int(arguments.draw[1])
        about, data, fit = {"setting": setting, "seed": seed}, correctness.drawn(correctness.SETTINGS[setting], seed), fit_draw
    else:
        seed, moved = arguments.point, dict(arguments.move)
        knobs = drivers.setting(seed) | moved
        about, data, fit = {"point": seed, "knobs": knobs, "moved": sorted(moved)}, drivers.simulate(knobs, seed), fit_study
    print(json.dumps(about | compared(data, fit, seed, arguments.limit)), flush=True)


if __name__ == "__main__":
    main()
