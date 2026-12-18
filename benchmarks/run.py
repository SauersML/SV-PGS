"""The one command for a comparison on people and traits whose truth is known: the studies, the fits, the yardsticks beside them, and a row for each.

    uv run --with msprime python -m benchmarks.run drivers --settings 0-1023 --workers 8 --out FOLDER

An experiment is a module of ``benchmarks``, or any other by its full name. Its docstring says what it asks, and it has

    settings(text)              the names of the settings that one argument of ``--settings`` means, those that take longest first
    study(setting, seed, data)  the ``studies.Study`` of a setting; ``data`` is the folder that ``--data`` names, or None
    METHODS                     which of the ``METHODS`` below it compares, where ``--methods`` doesn't say

Every study has a program and processors of its own, and its methods follow each other there. FOLDER gets a line for each as soon as it is through (``fits.jsonl``), and at the end
``fits.tsv``, a row for each trait in the form that ``benchmarks.summarize`` reads. A fit that fails, reaches ``--limit`` or takes its program down is a row as well, with its reason, and
the others go on. The same command again makes only the fits that FOLDER lacks. All fits in a FOLDER are by one commit.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks import best_score, drivers, hunt, side_by_side, summarize
from benchmarks.machine import peak_gb, provenance
from benchmarks.studies import Study

LINES = "fits.jsonl"
FITS = (*summarize.FITS, "expected_r2")

Scores = list[dict[str, object]]


def true_law(study: Study, keep: Path | None, _threads: int) -> Scores:
    if study.risk is not None:
        raise ValueError("only a measured trait's fit can be given the law that drew the effects")
    return drivers.package(study, False, keep, "true")


def another(method: str, study: Study, _keep: Path | None, threads: int) -> Scores:
    # The peak would be this program's and not the other one's.
    return [hunt.outside(method, study, trait, threads) | {"peak_gb": math.nan} for trait in range(study.traits.shape[1])]


METHODS = {
    "best": lambda study, keep, _threads: best_score.best(study, keep),
    "ridge": lambda study, _keep, _threads: best_score.ridge(study, drivers.SEED),
    "package": lambda study, keep, _threads: drivers.package(study, False, keep),
    "without_svs": lambda study, keep, _threads: drivers.package(study, True, keep),
    "without_annotations": lambda study, keep, _threads: drivers.package(study, False, keep, "unannotated"),
    "true_law": true_law,
    **{name: partial(another, name) for name in hunt.OUTSIDE},
}
"""What a study's traits can be given to: the best possible score, ridge regression, the package, the package with the SVs hidden, with no annotation, and with the law that drew the
effects in place of a learned one, and other programs. They run in this order, because all scores after the best one can also be judged by what it expects (``studies.judged``)."""


def kept(folder: Path, setting: str, seed: int, method: str) -> Path:
    """Where ``--keep`` puts what a method knows of the effects, and the truth. The log of a fit stands beside it."""
    return folder / "kept" / f"{setting.replace(' ', '_')}_{seed}_{method}.npz"


# A study's own program.


def facts(study: Study) -> dict[str, object]:
    """What a study's traits came out as."""
    structural, expected = study.records["kind"] >= drivers.SVS, study.causal * study.variance * study.spread
    return {
        "people": study.training, "records": len(study.codes), "traits": study.traits.shape[1],
        "sv_share": float(expected[structural].sum() / expected.sum()), "genetic_variance": study.genetic.var(axis=0).tolist(),
        "causal_records": np.count_nonzero(study.effects, axis=1).tolist(), "causal_svs": np.count_nonzero(study.effects[:, structural], axis=1).tolist(),
    }


def fitted(study: Study, method: str, keep: Path | None, threads: int, limit: int) -> dict[str, object]:
    """The method's score of each trait, or ``why`` it has none."""
    began = time.perf_counter()
    try:
        with drivers.at_most(limit):
            peak_gb(start=True)
            scores = METHODS[method](study, keep, threads)
            return {"scores": [{"peak_gb": peak_gb()} | score for score in scores]}
    except (Exception, drivers.Stopped) as error:
        return {"why": " ".join(f"{type(error).__name__}: {error}".split())[:300], "where": traceback.format_exc().splitlines()[-3:-1], "log": getattr(error, "__notes__", []), "seconds": time.perf_counter() - began}


def here(experiment: str, setting: str, seed: int, methods: Sequence[str], data: str | None, out: str | None, threads: int, limit: int) -> None:
    """Prints the study's ``facts`` as a line of JSON, and then a line for each method. ``out``: where posteriors are kept."""
    lines = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # whatever a method prints goes to the errors, and only lines to the lines

    def tell(line: Mapping[str, object]) -> None:
        print(json.dumps(line), file=lines, flush=True)

    study = module(experiment).study(setting, seed, data and Path(data))
    tell(facts(study))
    for method in methods:
        tell({"method": method} | fitted(study, method, out and kept(Path(out), setting, seed, method), threads, limit))


# All studies.


def module(experiment: str) -> object:
    return import_module(experiment if "." in experiment else f"benchmarks.{experiment}")


def rows(lines: Iterable[Mapping]) -> Iterator[dict[str, object]]:
    """``FITS`` of each trait. Where a study has several, each counts as a seed of its own: 3:1 is the second trait of seed 3."""
    for line in lines:
        count = line.get("traits", 1)
        for trait, score in enumerate(line.get("scores") or [{"converged": "no", "seconds": line["seconds"], "why": line["why"]}] * count):
            yield {
                **{name: line.get(name) for name in ("people", "records", "method", "cores", "commit", "python", "processor")}, "scenario": line["setting"], "seed": line["seed"] if count == 1 else f"{line['seed']}:{trait}",
                "trained": "all", "variants": "all", "scored": "all", **{name: score.get(name) for name in ("r2", "slope", "expected_r2", "converged", "seconds", "peak_gb")},
                "note": score.get("why") or "; ".join(score.get("refusals", ())),
            }


def fit(arguments: argparse.Namespace, studies: Iterable[tuple[int, str]], add: Callable[[dict[str, object]], None], there: set[tuple[str, int, str]]) -> None:
    """The fits of the ``studies`` that aren't ``there``, each study's line given to ``add`` as it comes."""
    workers = side_by_side.Workers(arguments.workers, arguments.threads)

    def one(task: tuple[int, str]) -> None:
        seed, setting = task
        missing = [method for method in METHODS if method in arguments.methods and (setting, seed, method) not in there]
        if not missing:
            return
        # The best score runs again where another one is missing: that one is judged by what it expects.
        methods = [method for method in METHODS if method in missing or method == "best" and method in arguments.methods]
        told = json.dumps({
            "experiment": arguments.experiment, "setting": setting, "seed": seed, "methods": methods, "data": arguments.data and str(arguments.data.resolve()),
            "out": str(arguments.out.resolve()) if arguments.keep else None, "threads": arguments.threads, "limit": arguments.limit,
        })
        with workers.place() as place, tempfile.TemporaryFile("w+") as errors:
            began, about = time.perf_counter(), {}
            with subprocess.Popen([sys.executable, "-m", "benchmarks.run", "--here", told], stdout=subprocess.PIPE, stderr=errors, cwd=summarize.REPOSITORY, **place) as program:
                for text in program.stdout:
                    if not text.endswith("\n"):
                        break  # its program ended in the middle of the line
                    line = json.loads(text)
                    if "method" not in line:
                        about = line
                    elif line["method"] in missing:
                        missing.remove(line["method"])
                        add({"setting": setting, "seed": seed} | about | line)
            errors.seek(0)
            last = errors.read().splitlines()[-4:]
        for method in missing:
            add({"setting": setting, "seed": seed} | about | {"method": method, "why": f"its program ended with status {program.returncode}", "where": last, "seconds": time.perf_counter() - began})

    workers.each(one, studies)


def numbers(text: str) -> range:
    """``3`` or ``0-9``, both ends in it."""
    first, _, last = text.partition("-")
    return range(int(first), int(last or first) + 1)


def main() -> None:
    if sys.argv[1:2] == ["--here"]:
        here(**json.loads(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="such as drivers")
    parser.add_argument("--settings", nargs="+", required=True, help="which ones, in the words of the experiment")
    parser.add_argument("--seeds", type=numbers, default=range(1), help="3 or 0-9; without it 0")
    parser.add_argument("--methods", choices=METHODS, nargs="+")
    parser.add_argument("--data", type=Path, help="the folder of public files that the experiment asks for")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keep", action="store_true", help="also keep each posterior, the truth and the log, in the folder kept of --out")
    parser.add_argument("--workers", type=int, default=1, help="studies at a time")
    parser.add_argument("--threads", type=int, default=2, help="processors for each")
    parser.add_argument("--limit", type=int, default=2_400, help="seconds after which a fit is stopped")
    arguments = parser.parse_args()
    experiment, about, path = module(arguments.experiment), provenance() | {"cores": arguments.threads}, arguments.out / LINES
    arguments.methods = arguments.methods or experiment.METHODS
    settings = [name for text in arguments.settings for name in experiment.settings(text)]
    (arguments.out / "kept" if arguments.keep else arguments.out).mkdir(parents=True, exist_ok=True)
    done = side_by_side.read(path) if path.exists() else []
    if others := {line["commit"] for line in done} - {about["commit"]}:
        raise SystemExit(f"{arguments.out} has the fits of {', '.join(sorted(others))}: this commit's need a folder of their own")

    def add(line: dict[str, object]) -> None:
        side_by_side.add(path, line | about)
        print(f"{line['setting']}, seed {line['seed']}, {line['method']}:", line.get("why") or [round(score["r2"], 3) for score in line["scores"]], flush=True)

    fit(arguments, [(seed, name) for seed, name in product(arguments.seeds, settings)], add, {(line["setting"], line["seed"], line["method"]) for line in done})
    (arguments.out / "fits.tsv").write_text(summarize.table_text(FITS, rows(side_by_side.read(path))), encoding="utf-8")


if __name__ == "__main__":
    main()
