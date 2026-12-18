"""How long a whole fit takes and where its time goes: the rows of ``results/speed_100k/fits.tsv``.

    uv run --with msprime==1.4.5 python -m benchmarks.speed fit 2k WORK
    uv run --with msprime==1.4.5 python -m benchmarks.speed fit 100k WORK [--people 30000] [--commit COMMIT] [--minutes 110] [--orders 4]
    uv run --with msprime==1.4.5 python -m benchmarks.speed fit 100k WORK --traits 8 [--cases 0.01]
    uv run python -m benchmarks.speed row LOG

``fit`` simulates the cohort in WORK unless it is there, checks that it is the one the table's fits had, fits its quantitative
trait and prints the fit's row, also where the time limit ended it. ``--traits`` fits so many others together instead, with
``--cases`` diseases that this share of the people has. A commit whose fit would choose its route
and its LD blocks by the machine's clock, memory and disk runs over the summary band, with blocks at most CAP records wide. ``row`` reads the same columns from the
log of any fit. An unknown value is empty.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from benchmarks import profile_log, simulate
from benchmarks.compare_commits import REPOSITORY, RUNNER, Commit, Unfinished, beyond, score_beyond, trait_of
from benchmarks.summarize import read_table, table_text

CAP = 8192
SEED = 1
CODES = {
    "2k": "d626828c56286f04f54d270942d63db966ddd2105329a4c74913e370c0f3d0b1",
    "100k": "b96247b22fd34187889b4d7c6b9997600413074cba0b8a9164a225b664e1af83",
    "linked": "40164fb95526eebf4dc2e442415ba188324ff8fa4bc2e93280cd5ac8bd190340",
}
"""The SHA-256 of each cohort's dosages. Another version of msprime or NumPy may draw another cohort."""
SECONDS = ("seconds_stage0", "seconds_rounds", "seconds_curvature", "seconds_factor", "seconds_means", "seconds_rest", "seconds_after", "seconds_whole")
COLUMNS = (
    "cohort", "seed", "people", "records", "traits", "causal", "cases", "method", "commit", "on_main", "python", "processor", "card", "cores", "threads", "orders", "cap", "searches", "rounds", "converged",
    *SECONDS, "core_hours_per_trait", "round_seconds", "peak_gb", "r2", "r2_genetic", "note",
)
"""``causal`` counts each trait's causal records. ``cases`` is the share of people with the disease, empty for quantitative traits. ``orders`` are those the search for other solutions tries at
most, ``cap`` the records of the widest LD block that the fit may choose. ``searches`` are the finished ones. A fit makes at least three for each trait: without annotations, with them, and the closing one. ``on_main`` says whether
the commit can be had from main's history. ``seconds_after`` is what ran after the last finished round: a round the fit's limit ended, or what
follows the searches where all three have finished. ``card`` is the graphics card's name where the fit used one. ``core_hours_per_trait`` is of finished fits alone. ``r2`` is the squared
correlation of score and trait in the held-out people beyond the covariates, ``r2_genetic`` that with the genetic value; the traits' means."""
SUMMARY = (
    "cohort", "people", "records", "traits", "causal", "cases", "method", "commit", "processor", "cores", "orders", "cap", "rounds", "converged", "seconds_whole", "after_round_1", "after_round_5", "after_the_last", "curvature_share", "means_share", "rest_share", "core_hours_per_trait", "peak_gb", "r2", "r2_genetic",
)
PEAK = re.compile(r"\| peak (\d+) MB \|")


def timed(text: str) -> dict[str, str]:
    """A fit's log as columns of its row. The curvature, the means and the rest are the parts of the finished rounds, and
    the factor is part of the curvature. A fit without the band's curvature has none of the three: its solver ran inside the solves for the means."""
    log = profile_log.parse(text.splitlines())
    phases = log.phases
    ends = [place for place, phase in enumerate(phases, 1) if phase.name == "eb_iteration"]
    inside = phases[: ends[-1]] if ends else []

    def of(*names: str) -> list[profile_log.Phase]:
        return [phase for phase in inside if phase.name in names]

    rounds, forms, stage0 = of("eb_iteration"), of("curvature_form"), [phase.seconds for phase in phases if phase.name == "stage0"]
    whole = sum(phase.seconds for phase in rounds)
    curvature, factor, means = sum(phase.seconds for phase in forms), sum(float(phase.extra["factor"]) for phase in forms), sum(float(phase.extra["solve"]) for phase in rounds)
    parts = (curvature, factor, means, whole - curvature - means) if forms else (None,) * 4
    seconds = (sum(stage0) if stage0 else None, whole, *parts, log.span - inside[-1].end if inside else None, log.span if phases else None)
    peaks = [int(peak) for peak in PEAK.findall(text)]
    return {
        "searches": str(sum(phase.name == "eb" for phase in phases)), "rounds": str(len(rounds)),
        **{name: "" if value is None else f"{value:.0f}" for name, value in zip(SECONDS, seconds, strict=True)},
        "round_seconds": ",".join(f"{phase.seconds:.0f}" for phase in rounds), "peak_gb": f"{max(peaks) / 1024:.1f}" if peaks else "",
    }


def cohort(name: str, folder: Path) -> None:
    """The cohort ``name`` in ``folder``, simulated where it isn't there yet, by a process of its own."""
    if not folder.exists():
        subprocess.run([sys.executable, "-m", "benchmarks.simulate", name, str(SEED), str(folder)], check=True, cwd=REPOSITORY)
    with open(folder / "codes.npy", "rb") as handle:
        found = hashlib.file_digest(handle, "sha256").hexdigest()
    if found != CODES[name]:
        raise SystemExit(f"{folder} is not the cohort of the table: its dosages have the checksum {found}")


def held_out(cohort: Path, names: list[str], scores: Path) -> dict[str, str]:
    """Both r2 of the traits' scores, each the mean over the traits."""
    found = []
    for name, score in zip(names, np.load(scores)["genetic_mean"].T, strict=True):
        _kind, outcome, genetic, covariates = trait_of(cohort, name)
        left = score_beyond(covariates, score)
        found.append([np.corrcoef(left, beyond(covariates, values))[0, 1] ** 2 if left.any() else 0.0 for values in (outcome, genetic)])
    return {column: f"{mean:.4f}" for column, mean in zip(("r2", "r2_genetic"), np.mean(found, axis=0), strict=True)}


def fit(name: str, work: Path, people: int | None, commit_name: str, minutes: float, traits: int | None, cases: float | None, orders: int | None, cap: int) -> dict[str, str]:
    """One fit's row."""
    work.mkdir(parents=True, exist_ok=True)
    cohort(name, work / name)
    source, names = work / name, ["quantitative"]
    if traits is not None:
        source = Path(tempfile.mkdtemp(prefix="traits.", dir=work)) / name
        names = simulate.other_traits(work / name, source, traits, cases, SEED)
    size = json.loads((work / name / "summary.json").read_text())
    people = people or size["training"]
    os.environ.setdefault("NUMBA_NUM_THREADS", str(len(os.sched_getaffinity(0))))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    folder = Path(tempfile.mkdtemp(prefix="fit.", dir=work))
    commit = Commit(commit_name, folder)
    # An older commit's own runner knows neither step's limits.
    commit.runner.write_text((REPOSITORY / RUNNER).read_text())
    commit.run("store", source, folder)
    try:
        commit.run("whole", source, folder, str(people), str(cap), "all" if orders is None else str(orders), *names, limit=60 * minutes)
        note = ""
    except Unfinished:
        note = f"stopped by its time limit of {minutes:.0f} minutes"
    if not note:
        commit.run("score", source, folder, names[0])
    accepted = not note and json.loads((folder / "model" / "model.json").read_text())["acceptance"]["accepted"]
    on_main = subprocess.run(["git", "-C", str(REPOSITORY), "merge-base", "--is-ancestor", commit.sha, "origin/main"]).returncode == 0
    python = subprocess.run([commit.python, "-c", "import platform; print(platform.python_version())"], check=True, capture_output=True, text=True).stdout.strip()
    processor = re.search(r"^model name\s*:\s*(.*)$", Path("/proc/cpuinfo").read_text(), re.MULTILINE)
    parts = timed((folder / "whole.log").read_text())
    cores = len(os.sched_getaffinity(0))
    return {
        "cohort": name, "seed": str(SEED), "people": str(people), "records": str(size["records"]), "traits": str(len(names)), "causal": str(size["causal"]), "cases": "" if cases is None else str(cases), "method": "SV-PGS", "commit": commit.name, "on_main": "yes" if on_main else "no",
        "python": python, "processor": processor[1] if processor else "", "card": "", "cores": str(cores), "threads": os.environ["NUMBA_NUM_THREADS"],
        "orders": str(64 if orders is None else orders), "cap": str(cap), **parts, "converged": "yes" if accepted else "no", "note": note,
        **({"core_hours_per_trait": "", "r2": "", "r2_genetic": ""} if note else {
            "core_hours_per_trait": f"{cores * int(parts['seconds_whole']) / 3600 / len(names):.2f}", **held_out(source, names, folder / "scores.npz"),
        }),
    }


def tables(folder: Path) -> dict[str, str]:
    """``summary.tsv`` from ``fits.tsv``. The fits stopped after different numbers of rounds, so each has its seconds after the same ones too;
    the shares are of all its finished rounds."""
    made = []
    for row in read_table(folder / "fits.tsv", COLUMNS):
        rounds = [int(seconds) for seconds in row["round_seconds"].split(",") if seconds]
        after = {f"after_round_{count}": str(sum(rounds[:count])) if len(rounds) >= count else "" for count in (1, 5)}
        shares = {f"{part}_share": f"{int(row[f'seconds_{part}']) / sum(rounds):.2f}" if rounds and row[f"seconds_{part}"] else "" for part in ("curvature", "means", "rest")}
        made.append({**row, **after, **shares, "after_the_last": str(sum(rounds)) if rounds else ""})
    return {"summary.tsv": table_text(SUMMARY, made)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    fitting = commands.add_parser("fit")
    fitting.add_argument("cohort", choices=tuple(CODES))
    fitting.add_argument("work", type=Path)
    fitting.add_argument("--people", type=int, help="fit the first so many training people alone")
    fitting.add_argument("--commit", default="HEAD")
    fitting.add_argument("--minutes", type=float, default=110, help="the fit's time limit")
    fitting.add_argument("--traits", type=int, help="fit so many other traits together, each with causal records of its own")
    fitting.add_argument("--cases", type=float, help="make them diseases that this share of the people has")
    fitting.add_argument("--orders", type=int, help="the orders the search for other solutions tries, 64 unless given")
    fitting.add_argument("--cap", type=int, default=CAP, help="the widest LD block, in records, for commits that choose it by memory")
    commands.add_parser("row").add_argument("log", type=Path)
    given = parser.parse_args()
    if given.command == "fit" and given.cases is not None and given.traits is None:
        parser.error("--cases needs --traits")
    if given.command == "fit":
        print(table_text(COLUMNS, [fit(given.cohort, given.work, given.people, given.commit, given.minutes, given.traits, given.cases, given.orders, given.cap)]), end="")
    else:
        print(json.dumps(timed(given.log.read_text(errors="replace"))))


if __name__ == "__main__":
    main()
