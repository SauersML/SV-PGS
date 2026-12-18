"""Whole fits with and without the look beyond a solve's end, both in one process and in turn. The first arm takes the look out of this commit's package.

    uv run python benchmarks/look_beyond.py OUT PROCESSES FIRST_SEED END_SEED SETTING...

Every trait's two fits are printed as a ROW when they end; the table is OUT/fits.tsv."""
import json
import multiprocessing
import os
import resource
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.getcwd())
from benchmarks import correctness as bench  # noqa: E402
from benchmarks.summarize import FITS, table_text  # noqa: E402

ARMS = ("before", "look")


OWN = ("people_variance", "sweeps", "solves", "looks", "went_on", "cpu_seconds")


def table(rows):
    """``fits.tsv``: two rows for each trait."""
    found = []
    for row in sorted(rows, key=lambda row: (row["setting"], row["seed"])):
        for arm, method in zip(ARMS, ("without the look", "with the look")):
            own = row[arm]
            found.append({
                "scenario": row["setting"], "heritability": 0.2, "seed": row["seed"], "trained": "all", "people": 1000, "records": 600, "variants": "all", "method": method, "scored": "all",
                **{name: own[name] for name in ("r2", "slope", "people_variance", "sweeps", "solves", "looks", "went_on")},
                "converged": {True: "yes", False: "no", None: ""}[own["converged"]], "cores": 1, "commit": "f7c632fd", "tool": "SV-PGS", "python": "3.12", "note": own.get("note") or "",
                "cpu_seconds": own["cpu"],
            })
    return table_text((*FITS, *OWN), found)


def cpu():
    """This process's seconds and those of its ended children: a fit's own processes have ended when it returns."""
    return time.process_time() + sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])


def fitted(draw, arm):
    from sv_pgs import full_data_fit as full

    model, seen = full._FullDataMeanField, {"asked": 0, "looks": 0, "seconds": 0.0, "went_on": 0, "nats": 0.0, "sweeps": 0, "solves": 0}
    look, sweeps, solve = model._onward, model._sweeps, model._solve_steps

    def looked(self, number, tolerance):
        seen["asked"] += 1
        if arm == "before":
            return 0.0
        started = time.perf_counter()
        found = look(self, number, tolerance)
        seen["seconds"] += time.perf_counter() - started
        seen["looks"] += 1
        seen["went_on"] += found > 0.5 / self.draw_count
        seen["nats"] += found
        return found

    def counted(self, requests):
        seen["sweeps"] += len(requests)
        return sweeps(self, requests)

    def begun(self, *arguments):
        seen["solves"] += 1
        return solve(self, *arguments)

    started, spent = time.time(), cpu()
    with patch.object(model, "_onward", looked), patch.object(model, "_sweeps", counted), patch.object(model, "_solve_steps", begun):
        try:
            result = bench.by_the_package(draw, "full")
        except Exception as error:  # a row says what went wrong
            result = {"note": repr(error)[:300]}
    shown = {name: result.get(name) for name in ("r2", "converged", "open_gain", "slope", "people_variance", "note")}
    return {**shown, **seen, "cpu": cpu() - spent, "wall": time.time() - started}


def one(work):
    name, seed = work
    draw = bench.drawn(bench.SETTINGS[name], seed)
    return {"setting": name, "seed": seed, **{arm: fitted(draw, arm) for arm in (ARMS if seed % 2 else ARMS[::-1])}}


def warm(name):
    draw = bench.drawn(bench.SETTINGS[name], 7)
    for arm in ARMS:
        fitted(draw, arm)


if __name__ == "__main__":
    work = [(name, seed) for seed in range(int(sys.argv[3]), int(sys.argv[4])) for name in sys.argv[5:]]
    rows = []
    with multiprocessing.get_context("spawn").Pool(int(sys.argv[2]), initializer=warm, initargs=(sys.argv[5],)) as pool:
        for row in pool.imap_unordered(one, work):
            rows.append(row)
            print("ROW", json.dumps(row, default=float), flush=True)
    (Path(sys.argv[1]) / "fits.tsv").write_text(table(rows))
