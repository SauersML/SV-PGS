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

ARMS = {"package": None, "whole": 1, "half": 2, "quarter": 4, "longer": -1}
"""How many nodes stand where the start lattice has one; None: the package's own way; -1: one, and the lattice goes on past its top by its own length."""
KEPT = ("r2", "slope", "converged", "components", "never_tried", "found_nothing", "refusals", "people_interval", "people_variance", "learned_variance", "noise")


def divided(nodes: np.ndarray, parts: int) -> np.ndarray:
    """Every cell of the lattice in ``parts`` equal ones, by their midpoints: the same interval. -1: the same cells and as many above them."""
    spacing = nodes[1] - nodes[0]
    if parts < 0:
        return nodes[0] + spacing * np.arange(2 * nodes.size - 1)
    return nodes[0] - 0.5 * spacing + spacing / parts * (np.arange(parts * nodes.size) + 0.5)


@contextmanager
def on_lattice(parts: int | None) -> Iterator[dict[str, list]]:
    """Fits inside stand on the start lattice in ``parts``. Yields what they did: every search's lattice, evidence and end, and every lattice check."""
    from sv_pgs import full_data_fit, stage2_wiring
    from sv_pgs.scale_mixture_ep import log_scale

    start, check, search = stage2_wiring.stage0_lattice, stage2_wiring.lattice_check, full_data_fit.fit_hyperparameters
    seen: dict[str, list] = {"searches": [], "checks": [], "ends": []}

    def lattice(*arguments, **options):
        nodes, floor, top = start(*arguments, **options)
        return (nodes if parts is None else divided(nodes, parts)), floor, top

    def checked(prior, hyperparameters, cavity, *arguments):
        found = check(prior, hyperparameters, cavity, *arguments)
        # The log variance at which an effect alone is likeliest: (h^2 / P - 1) / P over its scale; the largest one, against the lattice's end.
        precision, shift = np.asarray(cavity.precision, dtype=np.float64), np.asarray(cavity.shift, dtype=np.float64)
        proper = precision > 0.0
        excess = np.divide(np.square(shift), precision, out=np.zeros_like(shift), where=proper) - 1.0
        own = np.log(excess[excess > 0.0] / precision[excess > 0.0]) - log_scale(prior, hyperparameters.coefficients)[excess > 0.0]
        nodes = prior.log_variance_grid
        seen["ends"].append([float(nodes[-1]), float(prior.kernel_top), float(own.max(initial=-np.inf)), int(np.count_nonzero(~proper & (shift != 0.0)))])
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


def compared(data: object, fit: Callable, names: list[str], first: int, limit: int) -> dict:
    """``fit`` of the same ``data`` by the versions ``names``, beginning with number ``first``: the first one of a process also compiles."""
    line, scores = {"arms": {}, "apart": {}, "failed": {}}, {}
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
    """Per version: traits, r2 and converged, and against ``whole`` on the same traits the seconds and the mean changes, with standard errors over studies:
    of the r2, and for the draws of the share of people whose 90% interval holds the truth and of the learned variance."""
    if not any(line["arms"].get("whole") for line in lines):
        return f"no fit in {len(lines)} studies: {next(iter(lines[0]['failed'].values()), '') if lines else ''}"
    changes = [name for name in ("r2", "people_interval", "learned_variance") if any(row.get(name) is not None for line in lines for row in line["arms"].get("whole", []))]
    out = [f"| version | traits | r2 | converged | failed | seconds against whole | largest r2 gain, loss | {' | '.join(changes)} |", "|---" * (7 + len(changes)) + "|"]
    for name in ARMS:
        rows = [row for line in lines for row in line["arms"].get(name, [])]
        both = [line["arms"] for line in lines if name in line["arms"] and "whole" in line["arms"]]
        if not both:
            continue
        gains = {change: [[a[change] - b[change] for a, b in zip(arms[name], arms["whole"]) if None not in (a.get(change), b.get(change))] for arms in both] for change in changes}
        means = {change: np.array([np.mean(gain) for gain in found if gain]) for change, found in gains.items()}
        flat, ratio = np.concatenate(gains["r2"]), np.exp(np.mean([np.log(arms[name][0]["seconds"] / arms["whole"][0]["seconds"]) for arms in both]))
        cells = [f"{mean.mean():+.4f} ({mean.std(ddof=1) / np.sqrt(mean.size):.4f})" for mean in means.values()]
        out.append(
            f"| {name} | {len(rows)} | {np.mean([row['r2'] for row in rows]):.4f} | {sum(row['converged'] == 'yes' for row in rows)} | {sum(name in line['failed'] for line in lines)} "
            f"| {ratio:.2f} | {flat.max():+.4f}, {flat.min():+.4f} | {' | '.join(cells)} |"
        )
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--point", type=int)
    parser.add_argument("--move", type=drivers.moved_knob, action="append", default=[])
    parser.add_argument("--draw", nargs=2, metavar=("SETTING", "SEED"), help="a setting of benchmarks/correctness.py, and a seed")
    parser.add_argument("--versions", nargs="+", choices=list(ARMS), default=list(ARMS))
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
    print(json.dumps(about | compared(data, fit, arguments.versions, seed, arguments.limit)), flush=True)


if __name__ == "__main__":
    main()
