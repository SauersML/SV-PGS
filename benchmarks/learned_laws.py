"""How close the law that a measured trait's fit learns comes to the one that drew the trait's effects, on the yardstick's cut-outs of real traits' genomes.

    uv run --with msprime==1.3.4 --with numpy==1.26.4 python -m benchmarks.learned_laws fit FOLDER NAME=COMMIT ... --workers 8
    uv run python -m benchmarks.summarize learned_laws

``fit`` makes the 36 measured studies of ``yardstick.REAL``, four traits each, and fits every trait by itself with each COMMIT under each of ``drivers.LAWS``: the law learned, learned without
annotations, the true one given, and the true one without its annotation. In these traits an effect's variance depends on the frequency and on the distance to a gene; exons, SVs and noise do
nothing. ``add`` takes the lines of a run made elsewhere. The rows are in ``results/learned_laws/fits.tsv``.
"""
from __future__ import annotations

import argparse
import math
import shutil
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean, geometric_mean, median

import numpy as np

from benchmarks import drivers, hunt, yardstick
from benchmarks.summarize import REPOSITORY, Row, read_table, table_text
from sv_pgs.effect_law import TRAIT, nodes_of, second_moment

FOLDER = REPOSITORY / "benchmarks" / "results" / "learned_laws"
SETTINGS = tuple(name for name in yardstick.REAL if not (hunt.MIDDLE | hunt.SETTINGS[name])["cases"])
DISTANCE = "log_tss_distance"
KEY = ("commit", "law", "setting", "seed", "trait")
FITS = ("version", *KEY, "ended", "r2", "slope", "converged", "seconds", "acts_true", "acts", "acts_other_start", "expected", "expected_other_start", "small", "distance", "distance_low", "distance_high", "distance_prior", "why")
"""``acts``: the share of records that act, true and learned. ``expected``: the genetic variance that the learned law expects, over the real one; ``small``: the part of it in the records that don't
act. ``distance``: what a standard deviation of the distance to a gene adds to the log of an effect's variance, with the ends of its 95 % interval and the width that the prior alone leaves it.
Without another word a number is the first start's."""
SUMMARY = ("version", "commit", "setting", "traits", "no_end", "true", "loss", "loss_se", "worst", "annotation", "annotation_se", "annotation_learned", "annotation_learned_se", "own_numbers", "own_numbers_se",
           "lead_ldpred2", "lead_ldpred2_se", "acts_true", "acts", "expected", "expected_above_2", "distance_true", "distance", "distance_width", "distance_prior", "converged", "median_seconds")
"""``loss``: r2 under the true law less under the learned one, ``worst`` its largest in one trait. ``annotation``: what the true law gains from its annotation, and ``annotation_learned`` what the learned
one gains from all. ``own_numbers``: the true law without its annotation less the learned one without any, so what it costs to learn how many records act and how strongly."""


def learned(law: Mapping[str, list], records: int, variance: float) -> dict[str, float]:
    """What ``FITS`` tells of a learned law (``drivers.told_law``), for a trait with this genetic ``variance``. An average record stands for all."""
    own, starts = len(law["columns"]), []
    for numbers in np.asarray(law["numbers"]):
        acts, expected = 1 / (1 + math.exp(-numbers[0])), records * float(second_moment(nodes_of(numbers, np.zeros((1, own)), np.zeros(1)))[0])
        starts.append((acts, expected / variance, records * (1 - acts) * math.exp(numbers[TRAIT.index("log small variance")]) / expected))
    (acts, expected, small), (other, other_expected, _small) = starts
    found = {"acts": acts, "acts_other_start": other, "expected": expected, "expected_other_start": other_expected, "small": small}
    if DISTANCE in law["columns"]:
        column = law["columns"].index(DISTANCE)
        (middle, low, high), (_middle, prior_low, prior_high) = law["factors"][0][column], law["prior"][column]
        found |= {"distance": middle, "distance_low": low, "distance_high": high, "distance_prior": prior_high - prior_low}
    return found


def rows_of(studies: Iterable[Mapping], commits: Mapping[str, str]) -> Iterable[dict[str, object]]:
    """The rows of a run's lines, whose engines are called VERSION/LAW."""
    for study in studies:
        for engine, fits in study["engines"].items():
            version, law = engine.split("/")
            for trait, fit in enumerate(fits):
                yield {"version": version, "commit": commits[version], "law": law, "setting": study["setting"], "seed": study["seed"], "trait": trait, "acts_true": study["knobs"]["causal"],
                       "ended": "yes" if hunt.scored(fit) else "no", **{name: fit.get(name) if hunt.scored(fit) else None for name in ("r2", "slope", "converged", "seconds")},
                       **(learned(fit["law"], study["knobs"]["records"], study["genetic_variance"][trait]) if fit.get("law") else {}), "why": " ".join(fit.get("why", "").split())[:200]}


def add(rows: Iterable[Mapping[str, object]], folder: Path = FOLDER) -> None:
    """The rows join ``fits.tsv``; one of the same commit, law and trait is replaced."""
    held = {tuple(str(row[name]) for name in KEY): row for row in (*read_table(folder / "fits.tsv", FITS), *rows)}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "fits.tsv").write_text(table_text(FITS, held.values()), encoding="utf-8")


def over_seeds(traits: Iterable[tuple[str, str, str]], value: Callable[[tuple[str, str, str]], float]) -> tuple[float | None, float | None]:
    """The mean of ``value`` and its standard error: over the traits of a study, then the settings of a seed, then the seeds, which share nothing."""
    cells: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for setting, seed, trait in traits:
        cells[seed][setting].append(value((setting, seed, trait)))
    means = [fmean(fmean(values) for values in settings.values()) for settings in cells.values()]
    return (fmean(means), hunt.error_of(means)) if means else (None, None)


def tables(folder: Path) -> dict[str, str]:
    rivals = {(row["setting"], row["seed"], row["trait"]): float(row["ldpred2"]) for row in read_table(yardstick.FOLDER / "rivals.tsv", yardstick.STORED)}
    versions: dict[tuple[str, str], dict[str, dict[tuple[str, str, str], Row]]] = defaultdict(lambda: defaultdict(dict))
    for row in read_table(folder / "fits.tsv", FITS):
        versions[row["version"], row["commit"]][row["law"]][row["setting"], row["seed"], row["trait"]] = row
    table = [summary(version, commit, name, {law: {trait: row for trait, row in rows.items() if name in ("all", trait[0])} for law, rows in laws.items()}, rivals)
             for (version, commit), laws in versions.items() for name in ("all", *SETTINGS)]
    return {"summary.tsv": table_text(SUMMARY, table)} if table else {}


def summary(version: str, commit: str, setting: str, laws: Mapping[str, Mapping[tuple[str, str, str], Row]], rivals: Mapping[tuple[str, str, str], float]) -> dict[str, object]:
    """A line of ``summary.tsv``. Every difference is over the traits that both laws ended."""
    r2 = {law: {trait: float(row["r2"]) for trait, row in rows.items() if row["ended"] == "yes"} for law, rows in laws.items()} | {"ldpred2": rivals}

    def less(first: str, second: str, name: str) -> dict[str, float | None]:
        both = [trait for trait in r2.get(first, {}) if trait in r2.get(second, {})]
        return dict(zip((name, f"{name}_se"), over_seeds(both, lambda trait: r2[first][trait] - r2[second][trait])))

    own = {trait: row for trait, row in laws.get("learned", {}).items() if trait in r2["learned"]}
    line = {"version": version, "commit": commit, "setting": setting, "traits": len(own), "no_end": sum(row["ended"] != "yes" for rows in laws.values() for row in rows.values()),
            "true": over_seeds(r2.get("true", {}), lambda trait: r2["true"][trait])[0], "worst": max((r2["true"][trait] - r2["learned"][trait] for trait in own if trait in r2.get("true", {})), default=None),
            **less("true", "learned", "loss"), **less("true", "flat", "annotation"), **less("learned", "unannotated", "annotation_learned"), **less("flat", "unannotated", "own_numbers"), **less("learned", "ldpred2", "lead_ldpred2")}
    if not own:
        return line
    rows = list(own.values())
    return line | {"acts_true": geometric_mean(float(row["acts_true"]) for row in rows), "acts": geometric_mean(float(row["acts"]) for row in rows), "expected": median(float(row["expected"]) for row in rows),
                   "expected_above_2": sum(float(row["expected"]) > 2 for row in rows), "distance_true": -hunt.MIDDLE["annotation"], "distance": fmean(float(row["distance"]) for row in rows),
                   "distance_width": fmean(float(row["distance_high"]) - float(row["distance_low"]) for row in rows), "distance_prior": fmean(float(row["distance_prior"]) for row in rows),
                   "converged": fmean(row["converged"] == "yes" for row in rows), "median_seconds": median(float(row["seconds"]) for row in rows)}


def fit(folder: Path, commits: Mapping[str, str], laws: Sequence[str], settings: Sequence[str], seeds: Sequence[int], minutes: float, workers: int) -> None:
    """The studies seed by seed, so that a run that is cut off has some of every setting."""
    others, end = yardstick.stored(), time.monotonic() + 60 * minutes
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as trees:
        short = {name: yardstick.unpacked(commit, Path(trees) / name) for name, commit in commits.items()}
        for name in short:  # the choice of a law came later than some of the versions
            shutil.copy(Path(drivers.__file__), Path(trees) / name / "benchmarks" / "drivers.py")
        out = folder / "learned_laws.jsonl"
        runner = hunt.Runner(out, {f"{name}/{law}": str(Path(trees) / name) for name in short for law in laws}, workers, 2, 900, laws={f"{name}/{law}": law for name in short for law in laws})
        runner.warm()

        def one(task: tuple[int, str]) -> None:
            if time.monotonic() < end:
                runner(hunt.MIDDLE | hunt.SETTINGS[task[1]], task[0], {"setting": task[1]}, others=others.get((task[1], task[0])))

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, [(seed, setting) for seed in seeds for setting in settings]))
    if out.exists():
        add(rows_of(hunt.read(out), short))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("fit")
    command.add_argument("folder", type=Path, help="where the lines of this run go")
    command.add_argument("--laws", nargs="+", choices=drivers.LAWS, default=drivers.LAWS)
    command.add_argument("--settings", nargs="+", choices=SETTINGS, default=SETTINGS)
    command.add_argument("--seeds", type=int, nargs=2, default=(yardstick.SEEDS.start, yardstick.SEEDS.stop), metavar=("FIRST", "END"), help="only these, END not among them")
    command.add_argument("--minutes", type=float, default=1e6, help="after which no study is begun")
    command.add_argument("--workers", type=int, default=1, help="studies at once, two processors each")
    commands.add_parser("add").add_argument("lines", type=Path)
    for name in ("fit", "add"):
        commands.choices[name].add_argument("versions", type=yardstick.named, nargs="+", metavar="NAME=COMMIT")
    given = parser.parse_args()
    if given.command == "fit":
        fit(given.folder, dict(given.versions), given.laws, given.settings, range(*given.seeds), given.minutes, given.workers)
    else:
        add(rows_of(hunt.read(given.lines), dict(given.versions)))
    for name, text in tables(FOLDER).items():
        (FOLDER / name).write_text(text, encoding="utf-8")
        print(name, text, sep="\n")


if __name__ == "__main__":
    main()
