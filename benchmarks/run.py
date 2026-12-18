"""The one command for a comparison on people and traits whose truth is known: the studies, the fits, the yardsticks beside them, and a row for each.

    uv run --with msprime python -m benchmarks.run drivers --settings 0-1023 --workers 8 --out FOLDER

An experiment is a module of ``benchmarks``, or any other by its full name. Its docstring says what it asks, and it has

    settings(text)              the names of the settings that one argument of ``--settings`` means, those that take longest first
    study(setting, seed, data)  the ``studies.Study`` of a setting; ``data`` is the folder that ``--data`` names, or None
    METHODS                     which of the ``METHODS`` below it compares, where ``--methods`` doesn't say
    COLUMNS                     if it wants more of a score than its r2 in ``fits.tsv``: the names, such as ``studies.RISKS``
    TABLES                      if a score has rows of its own: for each such name of a score, which becomes ``NAME.tsv``, the columns

It can also bring methods of its own. ``METHODS`` then says for each name what makes the scores from the study, the file to keep and the processors, one for each trait and each with an
``r2``. Its studies may be anything, if it has ``facts`` too, which says of a study at least how many ``traits`` it has.

Every study has a program and processors of its own, and its methods follow each other there. FOLDER gets a line for each as soon as it is through (``fits.jsonl``), and at the end
``fits.tsv``, a row for each trait in the form that ``benchmarks.summarize`` reads. A fit that fails, reaches ``--limit`` or takes its program down is a row as well, with its reason, and
the others go on, the study's other methods too. The same command again makes only the fits that FOLDER lacks. All fits in a FOLDER are by one commit.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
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


def as_numbers(study: Study, keep: Path | None, _threads: int) -> Scores:
    if study.risk is None:
        raise ValueError("only a yes/no trait has zeros and ones to fit as measurements")
    return drivers.package(study, False, keep, as_numbers=True)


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
    "as_numbers": as_numbers,
    **{name: partial(another, name) for name in hunt.OUTSIDE},
}
"""What a study's traits can be given to: the best possible score, ridge regression, the package, the package with the SVs hidden, with no annotation, with the law that drew the
effects in place of a learned one, and with a yes/no trait's zeros and ones as measurements, and other programs. They run in this order, because all scores after the best one can also be judged by what it expects (``studies.judged``)."""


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


def fitted(study: Study, method: Callable[[Study, Path | None, int], Scores], keep: Path | None, threads: int, limit: int) -> dict[str, object]:
    """The method's score of each trait, or ``why`` it has none."""
    began = time.perf_counter()
    try:
        with drivers.at_most(limit):
            peak_gb(start=True)
            scores = method(study, keep, threads)
            return {"scores": [{"peak_gb": peak_gb()} | score for score in scores]}
    except (Exception, drivers.Stopped) as error:
        return {"why": " ".join(f"{type(error).__name__}: {error}".split())[:300], "where": traceback.format_exc().splitlines()[-3:-1], "log": getattr(error, "__notes__", []), "seconds": time.perf_counter() - began}


def here(experiment: str, setting: str, seed: int, methods: Sequence[str], data: str | None, out: str | None, threads: int, limit: int) -> None:
    """Tells the study's ``facts``, and then a line for each method. ``out``: where posteriors are kept."""
    tell, asked = side_by_side.telling(), module(experiment)
    study, known = asked.study(setting, seed, data and Path(data)), methods_of(asked)
    tell(getattr(asked, "facts", facts)(study))
    for method in methods:
        tell({"method": method} | fitted(study, known[method], out and kept(Path(out), setting, seed, method), threads, limit))


# All studies.


def module(experiment: str) -> object:
    return import_module(experiment if "." in experiment else f"benchmarks.{experiment}")


def methods_of(experiment: object) -> Mapping[str, Callable[[Study, Path | None, int], Scores]]:
    """What the experiment can compare: its own methods if it has some, else those of this file."""
    return experiment.METHODS if isinstance(experiment.METHODS, Mapping) else METHODS


def seed_of(line: Mapping, trait: int) -> object:
    """Where a study has several traits, each counts as a seed of its own: 3:1 is the second trait of seed 3."""
    return line["seed"] if line.get("traits", 1) == 1 else f"{line['seed']}:{trait}"


def rows(lines: Iterable[Mapping], more: Sequence[str] = ()) -> Iterator[dict[str, object]]:
    """``FITS`` of each trait, and what its score has of the columns ``more``."""
    for line in lines:
        for trait, score in enumerate(line.get("scores") or [{"converged": "no", "seconds": line["seconds"], "why": line["why"]}] * line.get("traits", 1)):
            yield {
                **{name: line.get(name) for name in ("people", "records", "method", "cores", "commit", "python", "processor")}, "scenario": line["setting"], "seed": seed_of(line, trait),
                "trained": "all", "variants": "all", "scored": "all", **{name: score.get(name) for name in ("r2", "slope", "expected_r2", "converged", "seconds", "peak_gb", *more)},
                "note": score.get("why") or "; ".join(score.get("refusals", ())),
            }


def own_rows(lines: Iterable[Mapping], name: str) -> Iterator[dict[str, object]]:
    """The rows that the scores have under ``name``, each with the fit it belongs to."""
    for line in lines:
        for trait, score in enumerate(line.get("scores", ())):
            for row in score.get(name, ()):
                yield {"scenario": line["setting"], "seed": seed_of(line, trait), "method": line["method"]} | row


def fit(arguments: argparse.Namespace, studies: Iterable[tuple[int, str]], add: Callable[[dict[str, object]], None], there: set[tuple[str, int, str]]) -> None:
    """The fits of the ``studies`` that aren't ``there``, each study's line given to ``add`` as it comes."""
    workers, known = side_by_side.Workers(arguments.workers, arguments.threads), methods_of(module(arguments.experiment))

    def one(task: tuple[int, str]) -> None:
        seed, setting = task
        missing, about = [method for method in known if method in arguments.methods and (setting, seed, method) not in there], {"setting": setting, "seed": seed}
        for _program in range(len(missing)):  # a new one after each method that took its program down
            if missing:
                fit_missing(setting, seed, missing, about)

    def fit_missing(setting: str, seed: int, missing: list[str], about: dict[str, object]) -> None:
        # The best score runs again where another one is missing: that one is judged by what it expects.
        methods = [method for method in known if method in missing or method == "best" and method in arguments.methods]
        task = json.dumps({
            "experiment": arguments.experiment, "setting": setting, "seed": seed, "methods": methods, "data": arguments.data and str(arguments.data),
            "out": str(arguments.out) if arguments.keep else None, "threads": arguments.threads, "limit": arguments.limit,
        })
        began, made = time.perf_counter(), False
        for line in workers.told("run", "--here", task):
            if "status" in line:
                # The first that has said nothing took it down. Without a study none can be fitted.
                for method in missing[:1] if made else missing[:]:
                    missing.remove(method)
                    add(about | {"method": method, "why": f"its program ended with status {line['status']}", "where": line["last"], "seconds": time.perf_counter() - began})
            elif "method" not in line:
                about |= line
                made = True
            elif line["method"] in missing:
                missing.remove(line["method"])
                add(about | line)
            began = time.perf_counter()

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
    parser.add_argument("--methods", nargs="+", help="some of the experiment's own, or of this file's: " + ", ".join(METHODS))
    parser.add_argument("--data", type=Path, help="the folder of public files that the experiment asks for")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keep", action="store_true", help="also keep each posterior, the truth and the log, in the folder kept of --out")
    parser.add_argument("--workers", type=int, default=1, help="studies at a time")
    parser.add_argument("--threads", type=int, default=2, help="processors for each")
    parser.add_argument("--limit", type=int, default=2_400, help="seconds after which a fit is stopped")
    arguments = parser.parse_args()
    experiment, about, path = module(arguments.experiment), provenance() | {"cores": arguments.threads}, arguments.out / LINES
    arguments.methods, more = arguments.methods or list(experiment.METHODS), getattr(experiment, "COLUMNS", ())
    if unknown := set(arguments.methods) - set(methods_of(experiment)):
        parser.error(f"{arguments.experiment} can't compare {', '.join(sorted(unknown))}, but {', '.join(methods_of(experiment))}")
    settings = [name for text in arguments.settings for name in experiment.settings(text)]
    (arguments.out / "kept" if arguments.keep else arguments.out).mkdir(parents=True, exist_ok=True)
    done = side_by_side.read(path) if path.exists() else []
    if others := {line["commit"] for line in done} - {about["commit"]}:
        raise SystemExit(f"{arguments.out} has the fits of {', '.join(sorted(others))}: this commit's need a folder of their own")

    def add(line: dict[str, object]) -> None:
        side_by_side.add(path, line | about)
        print(f"{line['setting']}, seed {line['seed']}, {line['method']}:", line.get("why") or [round(score["r2"], 3) for score in line["scores"]], flush=True)

    fit(arguments, [(seed, name) for seed, name in product(arguments.seeds, settings)], add, {(line["setting"], line["seed"], line["method"]) for line in done})
    done = side_by_side.read(path)
    (arguments.out / "fits.tsv").write_text(summarize.table_text((*FITS, *more), rows(done, more)), encoding="utf-8")
    for name, columns in getattr(experiment, "TABLES", {}).items():
        (arguments.out / f"{name}.tsv").write_text(summarize.table_text(("scenario", "seed", "method", *columns), own_rows(done, name)), encoding="utf-8")


if __name__ == "__main__":
    main()
