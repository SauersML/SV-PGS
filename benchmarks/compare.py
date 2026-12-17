"""Is a version of the package worse than another? The smallest studies that can say so come first, and it ends as soon as the answer is clear.

    uv run --with msprime==1.3.4 --with numpy==1.26.4 python -m benchmarks.compare STORE BASE NEW --level seconds --workers 16

BASE and NEW are commits. ``LEVELS``: ``seconds`` are small studies, among them the 48 of ``one_strong_record`` whose whole signal a fit can lose, and yes/no traits
with 1 % cases; ``minutes`` are the 204 of the yardstick. Every trait is fitted by itself, in the checkout of its commit, NEW and BASE one after the
other on the same processors. Each study's line goes to a file of this run in STORE, and what STORE has of a commit already isn't fitted again, so a
commit of main is fitted once for everybody. ``--time`` fits both anyway, until the seconds have their answer: they are compared only between fits of one run.

``--between`` takes the versions between BASE and NEW, the oldest first. Where NEW is worse or slower, they get the studies that show it most, and the last lines
name the step between two of them that did it, with its commits. At most ``STEPS`` of them are fitted at once, evenly
spread, and then those within the step found, until it is one between neighbours. The command then ends with 1.
``.github/workflows/compare.yml`` does this for main.

The studies come in ``LOOKS`` parts, and after each the answer is one of

- ``no worse``: surely less than the level's margin below, in r2 and in log loss, and no more lost than BASE once all studies with one strong record are in;
- ``worse``: surely lower r2 or higher log loss, and maybe by more than the margin, or surely more fits that lost a signal or gave no score. The
  studies with one strong record and the others are judged apart: together, chance among the others hid that a version had lost 11 signals and its base 2;
- ``open``: neither, and the next part begins.

"Surely" is a one-sided error of ``ALPHA`` over all looks together, from the spread between seeds: studies of one seed share their people. The margins
were set before the first comparison. Seconds have one of their own, ``SLOWER``, and never make a version ``worse``. ``no worse`` at one level is what the next level needs, not a proof that nothing changed. Studies with one strong
record count for the lost signals only: there an r2 is near 0 or near its best. A fit that the package calls failed has an r2 of 0. A signal is lost
where a fit's r2 is less than half of the best that any version in STORE has for the trait, and that is at least ``FOUND``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from statistics import fmean, median, stdev
from typing import NamedTuple

from scipy.stats import binom, t

from benchmarks import drivers, hunt, one_strong_record, yardstick
from benchmarks.summarize import REPOSITORY, table_text

STRONG = "one_strong_record"
SMALL = {
    "few_measured": {"people": 1_000, "records": 1_000, "causal": 0.01},
    "many_measured": {"people": 2_000, "records": 1_000, "causal": 1.0, "heritability": 0.2},
    "few_half_cases": {"people": 2_000, "records": 1_000, "causal": 0.01, "heritability": 0.2, "cases": 0.5},
    "few_one_percent": {"people": 8_000, "records": 1_000, "causal": 0.005, "heritability": 0.4, "cases": 0.01},
    "many_one_percent": {"people": 8_000, "records": 1_000, "causal": 1.0, "heritability": 0.4, "cases": 0.01},
}
"""What each small study changes in ``hunt.MIDDLE``."""
LOOKS, ALPHA, FOUND, SLOWER, STEPS = 4, 0.05, one_strong_record.FOUND, 1.1, 8
SEEDS = {setting: range(hunt.CONFIRM_SEEDS + 1_000 * place, hunt.CONFIRM_SEEDS + 1_000 * place + 12) for place, setting in enumerate(SMALL, 1)}

Study = tuple[str, int]
Fits = dict[str, dict[Study, dict]]
"""Commit -> study -> its line."""


class Level(NamedTuple):
    studies: tuple[tuple[Study, ...], ...]
    """Those of each look."""
    margin: float
    """The r2 that a version may lose, and the share of the log loss that it may add."""
    threads: int
    limit: int
    """Seconds for each fit."""


def parts(seeds: Mapping[str, Sequence[int]], looks: int = LOOKS) -> list[tuple[Study, ...]]:
    return [tuple((setting, seed) for setting, own in seeds.items() for seed in own[look::looks]) for look in range(looks)]


LEVELS = {
    "seconds": Level(tuple(strong + small for strong, small in zip((*parts({STRONG: range(48)}, 2), (), ()), parts(SEEDS))), 0.02, 1, 300),
    "minutes": Level(tuple(parts(dict.fromkeys(yardstick.EVERY, yardstick.SEEDS))), 0.005, 2, 900),
}


# The fits.


def strong(seed: int, limit: int) -> list[dict[str, object]]:
    """The fit of a study with one strong record, as ``hunt.engine`` gives those of the others."""
    import sv_pgs

    if Path(sv_pgs.__file__).resolve().parents[1] != Path.cwd().resolve():
        raise SystemExit("this isn't the package of the working directory")
    with drivers.at_most(limit):
        row = one_strong_record.fit(seed)
    return [{"r2": 0.0} | row | ({"why": row["note"]} if row["outcome"] == "crash" else {})]


def one(study: Study, trees: Mapping[str, str], limit: int) -> dict[str, object]:
    """The line of a study: each commit's fits of its traits, by the package in the commit's checkout."""
    (setting, seed), traits = study, 1
    line: dict[str, object] = {"setting": setting, "seed": seed, "engines": {}}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        command, most = ["-m", "benchmarks.compare", "strong", str(seed), str(limit)], 10 * limit  # each fit stops by itself and says where it was
        if setting != STRONG:
            made = hunt.simulate(hunt.MIDDLE | (SMALL | hunt.SETTINGS)[setting], seed)
            traits = made.traits.shape[1]
            line["genetic_variance"], path = made.genetic.var(axis=0).tolist(), Path(folder) / "study"
            path.write_bytes(pickle.dumps(made))
            command = ["-m", "benchmarks.hunt", "engine", str(path), "--limit", str(limit)]
        for commit, tree in trees.items():
            try:
                ended = subprocess.run([sys.executable, *command], cwd=tree, capture_output=True, text=True, timeout=most)
                line["engines"][commit] = json.loads(ended.stdout.splitlines()[-1]) if ended.returncode == 0 else [{"r2": 0.0, "why": " ".join(ended.stderr.split())[-300:]}] * traits
                if not all(map(hunt.scored, line["engines"][commit])):
                    print(ended.stderr, file=sys.stderr)
            except subprocess.TimeoutExpired:
                line["engines"][commit] = [{"r2": 0.0, "why": f"at the limit of {most} s"}] * traits
    return line


def warm(trees: Mapping[str, str], limit: int) -> None:
    """Each version compiles its loops once, for a measured and a yes/no trait, before many processes need them. One that can't do these two fits is no version to compare."""
    with ThreadPoolExecutor() as pool:
        for commit, line in zip(trees, pool.map(lambda commit: [one(study, {commit: trees[commit]}, 4 * limit) for study in ((STRONG, 1_000), ("few_half_cases", 1))], trees)):
            for study in line:
                for fit in study["engines"][commit]:
                    print(f'{commit} {study["setting"]}: {json.dumps({name: fit[name] for name in ("r2", "converged", "seconds", "why", "log") if name in fit})}', flush=True)
            if broken := [fit["why"] for study in line for fit in study["engines"][commit] if not hunt.scored(fit)]:
                raise SystemExit(f"{commit} doesn't fit anything: {broken[0]}")


def fit(studies: Sequence[Study], held: Fits, trees: Mapping[str, str], level: Level, workers: int, out: Path, again: bool) -> None:
    """The fits of ``studies`` that ``held`` lacks join it and the file ``out``."""
    about, free = {"processor": drivers.provenance()["processor"], "threads": level.threads, "run": out.stem}, Queue()
    lock = threading.Lock()
    processors = sorted(os.sched_getaffinity(0))
    for worker in range(workers):
        free.put(processors[worker * level.threads : (worker + 1) * level.threads])

    def run(study: Study) -> None:
        missing = [commit for commit in trees if again and held[commit].get(study, {}).get("run") != out.stem or study not in held[commit]]
        if not missing:
            return
        mine, order = free.get(), missing if study[1] % 2 else missing[::-1]  # neither version is always the second one on a warm machine
        try:
            task = json.dumps([study, {commit: trees[commit] for commit in order}, level.limit])
            environment = os.environ | dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"), str(level.threads))
            ended = subprocess.run([sys.executable, "-m", "benchmarks.compare", "one", task], cwd=REPOSITORY, capture_output=True, text=True, env=environment, preexec_fn=lambda: os.sched_setaffinity(0, mine))
        finally:
            free.put(mine)
        if ended.returncode:
            raise SystemExit(f"{study}: {ended.stderr[-2000:]}")
        with lock, out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(json.loads(ended.stdout.splitlines()[-1]) | about) + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, studies))
    for commit, lines in stored([out] if out.exists() else []).items():
        held[commit].update(lines)


def stored(files: Iterable[Path]) -> Fits:
    """Every version's fits in ``files``. Of two of the same study the later file's counts."""
    held: Fits = defaultdict(dict)
    truth: dict[Study, list[float]] = {}
    for path in files:
        for line in hunt.read(path):
            study = line["setting"], line["seed"]
            variance = line.get("genetic_variance", [])
            if not all(math.isclose(old, new, rel_tol=1e-4) for old, new in zip(truth.setdefault(study, variance), variance)):
                raise SystemExit(f"{path}: study {study} isn't the one that other runs fitted; msprime 1.3.4 and numpy 1.26.4 make that one")
            for commit, fits in line["engines"].items():
                held[commit][study] = {"fits": fits, "run": line["run"]}
    return held


# The answer.


class Pair(NamedTuple):
    """What a study says of NEW against BASE, each the mean over its traits."""

    setting: str
    seed: int
    r2: tuple[float, float]
    lost: tuple[int, int]
    """How many traits' signals each lost, those without a score among them."""
    unseen: int
    """How many traits' signals no version in the store finds. They count as lost by neither."""
    ended: tuple[int, int]
    log_loss: float | None
    """What NEW adds, as a share of BASE's."""
    auc: float | None
    seconds: tuple[float, float] | None
    """Only of fits of one run."""


def pairs(held: Fits, base: str, new: str, studies: Iterable[Study]) -> list[Pair]:
    found = []
    for study in studies:
        lines = [held[commit][study] for commit in (base, new)]
        before, after = (line["fits"] for line in lines)
        best = [max(fit["r2"] for fit in fits) for fits in zip(*(version[study]["fits"] for version in held.values() if study in version and len(version[study]["fits"]) == len(before)))]
        both = [(old, now) for old, now in zip(before, after) if hunt.scored(old) and hunt.scored(now)]
        mean = lambda name: tuple(fmean(fit[name] for fit in side) for side in zip(*both)) if both and all(fit.get(name) is not None for pair in both for fit in pair) else None  # noqa: E731
        loss, auc = mean("expected_log_loss"), mean("expected_auc")
        lost = tuple(sum(not hunt.scored(fit) or top >= FOUND and fit["r2"] < top / 2 for fit, top in zip(fits, best)) for fits in (before, after))
        found.append(Pair(
            *study, mean("r2") or (0.0, 0.0), lost, sum(top < FOUND for top in best), tuple(sum(map(hunt.scored, fits)) for fits in (before, after)), loss and loss[1] / loss[0] - 1, auc and auc[1] - auc[0],
            mean("seconds") if lines[0]["run"] == lines[1]["run"] else None))
    return found


def judged(each: Iterable[tuple[int, float]], margin: float) -> str:
    """``worse``, ``no worse`` or ``open`` for a mean gain (what NEW has more of BASE's good) from its one-sided bounds. ``each``: a seed and its gain."""
    seeds = defaultdict(list)
    for seed, gain in each:
        seeds[seed].append(gain)
    if len(seeds) < 3:
        return "open"
    gains = list(map(fmean, seeds.values()))
    mean, half = fmean(gains), float(t.ppf(1 - ALPHA / LOOKS, len(gains) - 1)) * stdev(gains) / math.sqrt(len(gains))
    return "no worse" if mean - half > -margin else "worse" if mean + half < 0 else "open"


def slowdown(pair: Pair) -> float:
    """The logarithm of how many times NEW's seconds are BASE's."""
    return math.log(pair.seconds[1] / pair.seconds[0]) if pair.seconds else 0.0


def answer(found: Sequence[Pair], margin: float, strong_left: bool) -> tuple[str, dict[str, str]]:
    """The answer, and that of each measure, with the one of the seconds where they can be compared."""
    strong, others = ([pair for pair in found if (pair.setting == STRONG) == of] for of in (True, False))
    said = {"r2": judged([(pair.seed, pair.r2[1] - pair.r2[0]) for pair in others], margin)}
    for name, of, left in (("lost", strong, strong_left), ("lost elsewhere", others, False)):
        more, fewer = (sum(max(0, sign * (pair.lost[1] - pair.lost[0])) for pair in of) for sign in (1, -1))
        said[name] = "worse" if binom.sf(more - 1, more + fewer, 0.5) <= ALPHA / LOOKS else "no worse" if more <= fewer and not left else "open"
    if losses := [(pair.seed, -pair.log_loss) for pair in found if pair.log_loss is not None]:
        said["log loss"] = judged(losses, margin)
    result = "worse" if "worse" in said.values() else "no worse" if set(said.values()) == {"no worse"} else "open"
    if timed := [(pair.seed, -slowdown(pair)) for pair in found if pair.seconds]:
        said["seconds"] = {"worse": "slower", "no worse": "no slower"}.get(at := judged(timed, math.log(SLOWER)), at)
    return result, said


COLUMNS = ("setting", "studies", "r2_base", "r2_new", "change", "se", "worst", "log_loss_added", "auc_change", "lost_base", "lost_new", "ended_base", "ended_new", "timed", "seconds_ratio")


def rows(found: Sequence[Pair]) -> Iterable[dict[str, object]]:
    for setting in (*dict.fromkeys(pair.setting for pair in found), "all"):
        of = [pair for pair in found if setting in (pair.setting, "all")]
        change, timed = [pair.r2[1] - pair.r2[0] for pair in of], [slowdown(pair) for pair in of if pair.seconds]
        known = {"log_loss_added": [pair.log_loss for pair in of if pair.log_loss is not None], "auc_change": [pair.auc for pair in of if pair.auc is not None]}
        yield {"setting": setting, "studies": len(of), "change": fmean(change), "se": hunt.error_of(change), "worst": min(change), "timed": len(timed), "seconds_ratio": math.exp(median(timed)) if timed else None} | {
            f"{name}_{side}": total(getattr(pair, name)[at] for pair in of) for name, total in (("r2", fmean), ("lost", sum), ("ended", sum)) for at, side in enumerate(("base", "new"))} | {
            name: fmean(values) if values else None for name, values in known.items()}


def step(values: Sequence[float]) -> int:
    """Where ``values`` go from one level to another: the place of the first of the second level, by least squares."""
    spread = lambda part: sum((value - fmean(part)) ** 2 for value in part)  # noqa: E731
    return min(range(1, len(values)), key=lambda place: spread(values[:place]) + spread(values[place:]))


def spaced(low: int, high: int) -> list[int]:
    """``low``, at most ``STEPS`` places evenly spread between the two, and ``high``."""
    return sorted({low, high} | {low + 1 + round(at * (high - low - 2) / (STEPS - 1)) for at in range(STEPS) if high - low > 1})


def blamed(held: Fits, trees: Iterable[str], telling: Sequence[Study], slower: bool) -> tuple[int, str]:
    """The step between the versions ``trees`` that made the ``telling`` studies worse or slower, as the place of its later one, and in words."""
    fits = {commit: [fit for study in telling for fit in held[commit][study]["fits"]] for commit in trees}
    r2 = [fmean(fit["r2"] for fit in own) for own in fits.values()]
    seconds = [math.exp(fmean(math.log(fit["seconds"]) for fit in own if hunt.scored(fit))) if any(map(hunt.scored, own)) else math.nan for own in fits.values()]
    lines = [f"{commit}  r2 {accuracy:.4f}  {time:.1f} s  without a score {sum(not hunt.scored(fit) for fit in fits[commit])}" for commit, accuracy, time in zip(trees, r2, seconds)]
    place, names = step(seconds if slower else r2), list(trees)
    told = subprocess.run(["git", "log", "--no-merges", "--format=%h %s", f"{names[place - 1]}..{names[place]}", "--", "sv_pgs"], cwd=REPOSITORY, capture_output=True, text=True).stdout
    return place, "\n".join([f"the {len(telling)} studies that show it most, version by version:", *lines, f"the step is from {names[place - 1]} to {names[place]}:", told])


def compare(store: Path, base: str, new: str, name: str, workers: int, run: str, again: bool, between: Sequence[str] = ()) -> bool:
    """Fits, looks, and ends as soon as the answer is clear. Returns whether NEW is worse or slower."""
    level, seen, each = LEVELS[name], [], {}
    store.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        def unpacked(commits: Sequence[str]) -> dict[str, str]:
            trees = {}
            for commit in commits:
                tree = Path(tempfile.mkdtemp(dir=folder)) / "tree"
                trees[yardstick.unpacked(commit, tree)] = str(tree)
                for path in (one_strong_record.__file__, yardstick.__file__, __file__):
                    shutil.copy(path, tree / "benchmarks")
            return trees

        trees = unpacked((base, new))
        if len(trees) == 1:
            raise SystemExit("both are the same commit")
        held = stored(sorted(store.glob("*.jsonl"), key=lambda path: path.stat().st_mtime))
        every = {study for studies in level.studies for study in studies}
        warm({commit: tree for commit, tree in trees.items() if again or every - held[commit].keys()}, level.limit)
        for look, studies in enumerate(level.studies):
            fit(studies, held, trees, level, workers, store / f"{run}.jsonl", again and each.get("seconds", "open") == "open")
            seen += studies
            left = [study for later in level.studies[look + 1 :] for study in later]
            found = pairs(held, *trees, seen)
            said, each = answer(found, level.margin, any(setting == STRONG for setting, _seed in left))
            print(f"look {look + 1} of {LOOKS}, {len(seen)} studies: {said}  {each}", flush=True)
            if said != "open" and each.get("seconds") != "open":
                break
        table, slower = table_text(COLUMNS, rows(found)), each.get("seconds") == "slower"
        (store / f"{run}.tsv").write_text(table, encoding="utf-8")
        lost = [f"{setting} {seed}" for (setting, seed), pair in zip(seen, found) if pair.lost[1] > pair.lost[0]]
        print(table, f"{' against '.join(reversed(trees))}, level {name}: {said.upper()}{', SLOWER' if slower else ''}" + (f"\nlost or without a score only in the new one: {', '.join(lost)}" if lost else ""), sep="\n", flush=True)
        if strong := [pair.unseen for pair in found if pair.setting == STRONG]:
            print(f"signals of the {len(strong)} studies with one strong record that no version in the store finds, so that neither counts as losing them: {sum(strong)}", flush=True)
        if between and (said == "worse" or slower):
            first, last = trees
            line = [first, *(commit for commit in between if commit not in trees), last]
            for wanted in [reason for reason, true in ((False, said == "worse"), (True, slower)) if true]:
                order = sorted(zip(found, seen), key=lambda one: -slowdown(one[0]) if wanted else (one[0].lost[0] - one[0].lost[1], one[0].r2[1] - one[0].r2[0]))
                telling = [study for _pair, study in order[:workers]]
                low, high = 0, len(line) - 1
                while True:
                    places = spaced(low, high)
                    fresh = unpacked([line[at] for at in places if line[at] not in trees])
                    warm(fresh, level.limit)
                    trees |= fresh
                    fit(telling, held, {line[at]: trees[line[at]] for at in places}, level, workers, store / f"{run}.jsonl", again)
                    later, words = blamed(held, [line[at] for at in places], telling, wanted)
                    print(words, flush=True)
                    low, high = places[later - 1], places[later]
                    if high - low == 1:
                        break
    return said == "worse" or slower


def main() -> None:
    if sys.argv[1:2] == ["strong"]:
        print(json.dumps(strong(*map(int, sys.argv[2:]))))
        return
    if sys.argv[1:2] == ["one"]:
        study, trees, limit = json.loads(sys.argv[2])
        print(json.dumps(one(tuple(study), trees, limit)))
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("store", type=Path, help="where the fits of all runs are")
    parser.add_argument("base")
    parser.add_argument("new")
    parser.add_argument("--level", choices=LEVELS, default="seconds")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--run", default=f"run{os.getpid()}", help="the name of this run's files in STORE")
    parser.add_argument("--time", action="store_true", help="fit both versions in this run, so that their seconds can be compared")
    parser.add_argument("--between", nargs="*", default=(), metavar="COMMIT", help="the versions between them, the oldest first, to find the one that made it worse")
    given = parser.parse_args()
    sys.exit(compare(given.store, given.base, given.new, given.level, given.workers, given.run, given.time, given.between))


if __name__ == "__main__":
    main()
