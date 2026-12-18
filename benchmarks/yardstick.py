"""The yardstick: twelve settings, made to be hard, and five like real traits, with the scores of four other methods stored. One command says how a version of the package does.

    uv run --with msprime==1.3.4 --with numpy==1.26.4 python -m benchmarks.yardstick fit FOLDER NAME=COMMIT ... --workers 7
    uv run python -m benchmarks.summarize yardstick

``fit`` makes the same 204 studies every time (``EVERY`` x ``SEEDS``, two traits each and four in those of ``REAL``), fits every trait by itself with each COMMIT, in the
study code of that commit, and adds the rows to ``results/yardstick/fits.tsv``. A study that a version already has there is left out, so a run that
was cut off goes on where it stopped, and ``--seeds`` splits it into several. The other methods are fitted only for a study that ``rivals.tsv`` lacks
(R and LDAK on the PATH). ``add`` takes the lines of a run made elsewhere.

A setting's rival is the one with the highest mean over all its stored traits, whatever the version. A FAILED fit has an r2 of 0; one that
was stopped or crashed has no r2 and is counted by itself.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from statistics import NormalDist, fmean, median

import numpy as np

from benchmarks import drivers, hunt
from benchmarks.summarize import REPOSITORY, Row, read_table, table_text

FOLDER = REPOSITORY / "benchmarks" / "results" / "yardstick"
SETTINGS = (
    "strong_ld_rare_large", "strong_ld_rare_larger", "strong_ld_usual", "strong_ld_flat", "all_causal", "all_causal_weak", "one_size",
    "step_at_frequency", "ancestries_apart", "middle", "useless_annotations", "sv_copies",
)
REAL = ("real_disease", "real_measured", "real_most_polygenic", "real_few_cases", "real_strong_ld")
EVERY = (*SETTINGS, *REAL)
PUBLISHED = (0.01, 0.55)
"""The fewest and the most acting records for each independent piece of the genome in published real traits: .001 to .05 of 1.12 million variants
(SBayesS), over the 102,000 pieces of Europeans (``results/independent_pieces``)."""
WITHIN, OUTSIDE = "like real traits", "unlike real traits"
"""``REAL``: cut-outs of a real trait's genome, with as many acting records for each independent piece as published and as much signal for each acting record as
100,000 people give, for the disease with few cases 500,000. Chosen by these two numbers alone, before any fit."""
STRONGEST = 0.5
"""The most signal for each piece in a real trait that 100,000 people have: a heritability of .5 over the 102,000 pieces."""
SEEDS = range(hunt.CONFIRM_SEEDS + 200, hunt.CONFIRM_SEEDS + 212)
TRAIT = ("setting", "seed", "trait")
STORED = (*TRAIT, "genetic_variance", *(f"{name}{end}" for name in hunt.RIVALS for end in ("", "_slope")))
FITS = ("version", "commit", "note", *TRAIT, "ended", "r2", "slope", "expected_slope", "log_loss_saved", "converged", "never_tried", "rounds", "sweeps", "seconds", "why")
"""``slope``: of the true genetic value on the score, 1 where the score has the right size. A yes/no trait's score is in log odds and its true value on the liability, so
there it is ``expected_slope``, against the log odds of the true risks. ``log_loss_saved``: how much better the predicted risks are than the covariates' alone, against the true ones."""
SUMMARY = (
    "version", "commit", "note", "setting", "studies", "traits", "stopped", "failed", "rival", "rival_r2", "r2", "loss", "se", "compared", "studies_lost",
    "change", "change_se", "converged", "slope", "median_sweeps", "median_seconds", "per_piece", "signal", "strength",
)
PIECES = ("setting", "seed", "counted", "acting", "pieces", "per_piece", "signal", "strength")
GAPS = ("version", "commit", "note", "rival", "setting", "compared", "studies_lost", "loss", "se")
BEST = ("setting", *hunt.RIVALS, *(f"{name}_best" for name in hunt.RIVALS))


def stored(folder: Path = FOLDER) -> dict[tuple[str, int], dict[str, list]]:
    """The other methods' scores for each study, as ``hunt.one`` gives them, with the genetic variances that say whether it is the same study."""
    studies: dict[tuple[str, int], dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for row in sorted(read_table(folder / "rivals.tsv", STORED), key=lambda row: int(row["trait"])):
        study = studies[row["setting"], int(row["seed"])]
        study["genetic_variance"].append(float(row["genetic_variance"]))
        for name in hunt.RIVALS:
            study[name].append({"r2": float(row[name]), "slope": float(row[f"{name}_slope"] or "nan")})
    return studies


def rival_rows(studies: Iterable[Mapping]) -> Iterable[dict[str, object]]:
    for study in studies:
        for trait, variance in enumerate(study["genetic_variance"]):
            scores = {name: study[name][trait] for name in hunt.RIVALS}
            yield {"setting": study["setting"], "seed": study["seed"], "trait": trait, "genetic_variance": variance} | {name: score["r2"] for name, score in scores.items()} | {
                f"{name}_slope": score["slope"] for name, score in scores.items()}


def fit_rows(studies: Iterable[Mapping], commits: Mapping[str, str], note: str) -> Iterable[dict[str, object]]:
    """The rows of the versions in ``commits`` (name: commit) in the lines of a run."""
    for study in studies:
        for name, commit in commits.items():
            for trait, fit in enumerate(study["engines"].get(name, ())):
                ended = "failed" if fit.get("converged") == "failed" else "yes" if hunt.scored(fit) else "stopped" if "at the limit" in fit["why"] else "crashed"
                yield {"version": name, "commit": commit, "note": note, "setting": study["setting"], "seed": study["seed"], "trait": trait, "ended": ended} | {
                    key: fit.get(key) for key in ("converged", "never_tried", "seconds")} | {key: fit.get("log", {}).get(key) for key in ("rounds", "sweeps")} | {
                    **{key: fit.get(key) if hunt.scored(fit) else None for key in ("r2", "slope", "expected_slope", "log_loss_saved")},
                    "why": " ".join((fit.get("why") or (" ".join(fit["refusals"][:1]) if ended == "failed" else "")).split())[:200]}


def add(rows: Iterable[Mapping[str, object]], folder: Path = FOLDER) -> None:
    """The rows join ``fits.tsv``; one that is there already, of the same commit and trait, is replaced."""
    held = {tuple(str(row[name]) for name in ("commit", *TRAIT)): row for row in (*read_table(folder / "fits.tsv", FITS), *rows)}
    order: dict[str, int] = {}
    for row in held.values():
        order.setdefault(str(row["commit"]), len(order))
    text = table_text(FITS, sorted(held.values(), key=lambda row: (order[str(row["commit"])], EVERY.index(str(row["setting"])), int(str(row["seed"])), int(str(row["trait"])))))
    (folder / "fits.tsv").write_text(text, encoding="utf-8")


def _means(by_seed: Mapping[str, Sequence[float]]) -> dict[str, float]:
    """The mean over the traits of each study of a setting."""
    return {seed: fmean(values) for seed, values in by_seed.items()}


def _mean(studies: Mapping[str, float]) -> tuple[float | None, float | None]:
    """The mean over the studies of a setting and its standard error."""
    return (fmean(studies.values()), hunt.error_of(list(studies.values()))) if studies else (None, None)


def tables(folder: Path) -> dict[str, str]:
    """``summary.tsv``: each version's loss of r2 against the setting's rival, both over the traits that the version ended, and its ``change`` against the first version
    in the file, over the traits that both ended. ``compared``: the studies with a trait that ended. The row ``all hard`` has the mean over ``SETTINGS``, and two more
    have those over the settings that could be real traits, with ``per_piece`` within ``PUBLISHED`` and ``strength`` up to ``STRONGEST``, and over the others. ``best.tsv``: the other methods' mean r2 in
    each setting, and in how many of its studies each of them is the best of the four. ``gaps.tsv``: the loss against each other method by itself,
    which nobody had to choose after seeing the scores."""
    others, measured = stored(folder), defaultdict(list)
    for row in read_table(folder / "pieces.tsv", PIECES):
        measured[row["setting"]].append(tuple(float(row[name]) for name in ("per_piece", "signal", "strength")))
    place = {setting: tuple(map(fmean, zip(*values))) for setting, values in measured.items()}
    studies = {setting: [study for (name, _seed), study in others.items() if name == setting] for setting in EVERY}
    means = {setting: {name: fmean(score["r2"] for study in of for score in study[name]) for name in hunt.RIVALS} for setting, of in studies.items() if of}
    best = {setting: max(scores, key=lambda name: scores[name]) for setting, scores in means.items()}
    winners = {setting: [max(hunt.RIVALS, key=lambda name: fmean(score["r2"] for score in study[name])) for study in studies[setting]] for setting in means}
    made = {"best.tsv": table_text(BEST, ({"setting": setting} | scores | {f"{name}_best": winners[setting].count(name) for name in hunt.RIVALS} for setting, scores in means.items()))}
    groups: dict[str, dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    for row in read_table(folder / "fits.tsv", FITS):
        groups[row["commit"]][row["setting"]].append(row)
    first = {tuple(row[name] for name in TRAIT): row["r2"] for rows in next(iter(groups.values()), {}).values() for row in rows}
    table: list[dict[str, object]] = []
    gaps: list[dict[str, object]] = []
    for at, (commit, settings) in enumerate(groups.items()):
        lines = []
        for setting, rows in settings.items():
            ended = [row for row in rows if row["r2"]]
            own, theirs, lost, change = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
            for row in ended:
                own[row["seed"]].append(float(row["r2"]))
                theirs[row["seed"]].append(others[setting, int(row["seed"])][best[setting]][int(row["trait"])]["r2"])
                lost[row["seed"]].append(theirs[row["seed"]][-1] - own[row["seed"]][-1])
                if at and (before := first.get(tuple(row[name] for name in TRAIT))):
                    change[row["seed"]].append(float(row["r2"]) - float(before))
            each, moves = _means(lost), _means(change)
            (loss, error), (moved, moved_error) = _mean(each), _mean(moves)
            line = {name: rows[0][name] for name in ("version", "commit", "note")} | {
                "setting": setting, "studies": len({row["seed"] for row in rows}), "traits": len(rows), "stopped": sum(row["ended"] in ("stopped", "crashed") for row in rows),
                "failed": sum(row["ended"] == "failed" for row in rows), "rival": best[setting], "rival_r2": _mean(_means(theirs))[0], "r2": _mean(_means(own))[0], "loss": loss, "se": error,
                "compared": len(each), "studies_lost": sum(value > 0 for value in each.values()), "change": moved, "change_se": moved_error,
                "by_seed": {"loss": each, "change": moves}}
            if ended:
                slopes, sweeps = [float(row["expected_slope"] or row["slope"]) for row in ended if row["slope"]], [float(row["sweeps"]) for row in ended if row["sweeps"]]
                line |= {"converged": fmean(row["converged"] == "yes" for row in ended), "slope": median(slopes) if slopes else None,
                         "median_sweeps": median(sweeps) if sweeps else None, "median_seconds": median(float(row["seconds"]) for row in ended)}
            if setting in place:
                line["per_piece"], line["signal"], line["strength"] = place[setting]
            lines.append(line)
        table += [*lines, *_groups(lines, place)]
        for rival in hunt.RIVALS:
            alone = []
            for setting, rows in settings.items():
                lost = defaultdict(list)
                for row in rows:
                    if row["r2"]:
                        lost[row["seed"]].append(others[setting, int(row["seed"])][rival][int(row["trait"])]["r2"] - float(row["r2"]))
                each = _means(lost)
                loss, error = _mean(each)
                alone.append({name: rows[0][name] for name in ("version", "commit", "note")} | {"rival": rival, "setting": setting, "compared": len(each), "studies_lost": sum(value > 0 for value in each.values()), "loss": loss, "se": error,
                              "by_seed": {"loss": each}})
            gaps += [*alone, *(whole | {"rival": rival} for whole in _groups(alone, place))]
    return made | ({"summary.tsv": table_text(SUMMARY, table), "gaps.tsv": table_text(GAPS, gaps)} if table else {})


def _groups(lines: Sequence[Mapping], place: Mapping[str, Sequence[float]]) -> Iterable[dict[str, object]]:
    """The rows over several settings of one version: the hard ones, and all within and outside the published range."""
    low, high = PUBLISHED
    inside = {setting: low <= value[0] <= high and value[2] <= STRONGEST for setting, value in place.items()}
    for name, chosen in (("all hard", SETTINGS), (WITHIN, [setting for setting in inside if inside[setting]]), (OUTSIDE, [setting for setting in inside if not inside[setting]])):
        if some := [line for line in lines if line["setting"] in chosen]:
            yield _over_all(some) | {"setting": name}


def _over_all(lines: Sequence[Mapping]) -> dict[str, object]:
    """One row for all settings, each with the same weight. Studies with one seed share their people in every setting, so the standard error is that of
    independent seeds, not of independent studies."""
    whole = {name: lines[0][name] for name in ("version", "commit", "note")}
    whole |= {name: sum(line[name] for line in lines) for name in ("studies", "traits", "stopped", "failed", "compared", "studies_lost") if name in lines[0]}
    for name, error in (("loss", "se"), ("change", "change_se")):
        known = [line["by_seed"][name] for line in lines if line["by_seed"].get(name)]
        if known:
            parts: dict[str, float] = defaultdict(float)
            for studies in known:
                for seed, value in studies.items():
                    parts[seed] += (value - fmean(studies.values())) / len(studies) / len(known)
            whole |= {name: fmean(fmean(studies.values()) for studies in known), error: math.sqrt(sum(part**2 for part in parts.values()) * len(parts) / (len(parts) - 1)) if len(parts) > 1 else None}
    return whole | {name: fmean(line[name] for line in lines if line.get(name) is not None) for name in ("r2", "converged") if any(line.get(name) is not None for line in lines)}


def per_piece(study: drivers.Study, knobs: hunt.Knobs) -> dict[str, float]:
    """How many acting records there are for each independent piece of the study's region, among the records with a minor allele frequency from 1 % on.
    ``pieces`` = P^2 / (sum of r^2 over all pairs of these P records), each with itself included, without the covariates' part and without what chance adds to r^2,
    as in ``results/independent_pieces``. ``acting``: how many of them act on average over traits. ``strength`` and ``signal``: people x heritability that these records explain,
    for each piece and for each acting record; for a yes/no trait on the scale of zeros and ones."""
    training = study.training
    genotypes = study.genotypes[:, :training].astype(np.float32)
    frequency = genotypes.mean(axis=1) / 2
    counted = np.minimum(frequency, 1 - frequency) >= 0.01
    basis = np.linalg.qr(np.column_stack([np.ones(training), study.covariates[:training]]))[0].astype(np.float32)
    rows = genotypes[counted] - (genotypes[counted] @ basis) @ basis.T
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    squares = np.square((rows @ rows.T).astype(np.float64))
    np.fill_diagonal(squares, 1.0)
    count, free = rows.shape[0], training - basis.shape[1] - 1
    pieces = count**2 / (squares - (1 - squares) / free).sum()
    acting, expected = float(study.causal[counted].sum()), study.causal * study.variance * study.spread
    share = float(knobs["cases"] or 0)
    observed = NormalDist().pdf(NormalDist().inv_cdf(share)) ** 2 / (share * (1 - share)) if share else 1.0
    explained = training * knobs["heritability"] * observed * float(expected[counted].sum() / expected.sum())
    return {"counted": count, "acting": acting, "pieces": float(pieces), "per_piece": acting / float(pieces), "signal": explained / acting, "strength": explained / float(pieces)}


def _pieces_of(task: tuple[str, int]) -> dict[str, object]:
    setting, seed = task
    knobs = hunt.MIDDLE | hunt.SETTINGS[setting]
    return {"setting": setting, "seed": seed} | per_piece(hunt.simulate(knobs, seed), knobs)


def pieces(workers: int) -> None:
    """``pieces.tsv``: ``per_piece`` of every study."""
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(_pieces_of, [(setting, seed) for setting in EVERY for seed in SEEDS]))
    (FOLDER / "pieces.tsv").write_text(table_text(PIECES, rows), encoding="utf-8")


def unpacked(commit: str, folder: Path) -> str:
    """The checkout of ``commit`` in ``folder``, with this one's ``hunt.py``: its package, and the study code that belongs to it. Returns its short name.
    It also gets the benchmark modules that are newer than itself, because a script of this checkout that is put there may import them."""
    short = subprocess.run(["git", "rev-parse", "--short=10", f"{commit}^{{commit}}"], cwd=REPOSITORY, check=True, capture_output=True, text=True).stdout.strip()
    folder.mkdir()
    archive = subprocess.run(["git", "archive", short, "sv_pgs", "all_of_us", ":(glob)benchmarks/*.py", ":(glob)benchmarks/prior_study/*.py", ":(glob)tests/*.py"], cwd=REPOSITORY, check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(folder)], input=archive, check=True)
    shutil.copy(Path(hunt.__file__), folder / "benchmarks" / "hunt.py")
    for path in Path(__file__).parent.glob("*.py"):
        if not (folder / "benchmarks" / path.name).exists():
            shutil.copy(path, folder / "benchmarks")
    return short


def keep(studies: Sequence[Mapping], commits: Mapping[str, str], note: str) -> None:
    """The lines of a run join both files; the other methods' scores that are there already stay as they are."""
    held = stored()
    keep_rivals(study for study in studies if (study["setting"], study["seed"]) not in held)
    add(fit_rows(studies, commits, note))


def fit(folder: Path, commits: Mapping[str, str], note: str, settings: Sequence[str], seeds: Sequence[int], minutes: float, workers: int, threads: int, limit: int) -> None:
    """The studies that a version of ``commits`` lacks in ``fits.tsv``, seed by seed, so that a run that is cut off has some of every setting."""
    others, end = stored(), time.monotonic() + 60 * minutes
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as trees:
        short = {name: unpacked(commit, Path(trees) / name) for name, commit in commits.items()}
        held = {(row["commit"], row["setting"], int(row["seed"])) for row in read_table(FOLDER / "fits.tsv", FITS)}
        out = folder / "yardstick.jsonl"
        runner = hunt.Runner(out, {name: str(Path(trees) / name) for name in short}, workers, threads, limit)
        runner.warm()

        def one(task: tuple[int, str]) -> None:
            seed, setting = task
            if time.monotonic() < end and any((commit, setting, seed) not in held for commit in short.values()):
                runner(hunt.MIDDLE | hunt.SETTINGS[setting], seed, {"setting": setting}, others=others.get((setting, seed)))

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, [(seed, setting) for seed in seeds for setting in settings]))
    if out.exists():
        keep(hunt.read(out), short, note)


def keep_rivals(studies: Iterable[Mapping], folder: Path = FOLDER) -> None:
    """The other methods' scores of ``studies`` join ``rivals.tsv``."""
    known = ({"setting": setting, "seed": seed} | study for (setting, seed), study in stored(folder).items())
    rows = sorted(rival_rows((*known, *studies)), key=lambda row: (EVERY.index(str(row["setting"])), row["seed"], row["trait"]))
    (folder / "rivals.tsv").write_text(table_text(STORED, rows), encoding="utf-8")


def named(text: str) -> tuple[str, str]:
    name, _equals, commit = text.partition("=")
    if not name or not commit:
        raise argparse.ArgumentTypeError("a version is NAME=COMMIT")
    return name, commit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("fit")
    command.add_argument("folder", type=Path, help="where the lines of this run go")
    command.add_argument("--workers", type=int, default=1)
    command.add_argument("--threads", type=int, default=2, help="processors for each study")
    command.add_argument("--seeds", type=int, nargs=2, default=(SEEDS.start, SEEDS.stop), metavar=("FIRST", "END"), help="only these, END not among them")
    command.add_argument("--settings", nargs="+", choices=EVERY, default=EVERY, metavar="SETTING")
    command.add_argument("--minutes", type=float, default=1e6, help="after which no study is begun")
    command.add_argument("--limit", type=int, default=900, help="seconds for each fit")
    commands.add_parser("pieces").add_argument("--workers", type=int, default=1)
    commands.add_parser("add").add_argument("lines", type=Path)
    for name in ("fit", "add"):
        commands.choices[name].add_argument("versions", type=named, nargs="+", metavar="NAME=COMMIT")
        commands.choices[name].add_argument("--note", default="", help="what a reader has to know about these versions")
    given = parser.parse_args()
    if given.command == "fit":
        fit(given.folder, dict(given.versions), given.note, given.settings, range(*given.seeds), given.minutes, given.workers, given.threads, given.limit)
    elif given.command == "pieces":
        pieces(given.workers)
    else:
        keep([study for study in hunt.read(given.lines) if study.get("setting") in EVERY and study["seed"] in SEEDS], dict(given.versions), given.note)
    for name, text in tables(FOLDER).items():
        (FOLDER / name).write_text(text, encoding="utf-8")
        print(name, text, sep="\n")


if __name__ == "__main__":
    main()
