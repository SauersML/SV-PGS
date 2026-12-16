"""How long a whole fit takes and where its time goes: the rows of ``results/speed_100k/fits.tsv``.

    uv run --with msprime==1.4.5 python -m benchmarks.speed fit 2k WORK
    uv run --with msprime==1.4.5 python -m benchmarks.speed fit 100k WORK [--people 30000] [--commit COMMIT] [--minutes 110]
    uv run python -m benchmarks.speed row LOG

``fit`` simulates the cohort in WORK unless it is there, checks that it is the one the table's fits had, fits its quantitative
trait and prints the fit's row, also where the time limit ended it. The fit runs over the summary band with LD blocks at most
CAP records wide; left to itself it chooses both by the machine's free memory and disk. ``row`` reads the same columns from the
log of any fit. An unknown value is empty.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from benchmarks import profile_log
from benchmarks.compare_commits import REPOSITORY, RUNNER, Commit, Unfinished

RESULTS = Path(__file__).parent / "results" / "speed_100k"
CAP = 8192
SEED = 1
CODES = {
    "2k": "d626828c56286f04f54d270942d63db966ddd2105329a4c74913e370c0f3d0b1",
    "100k": "b96247b22fd34187889b4d7c6b9997600413074cba0b8a9164a225b664e1af83",
}
"""The SHA-256 of each cohort's dosages. Another version of msprime or NumPy may draw another cohort."""
SECONDS = ("seconds_stage0", "seconds_rounds", "seconds_curvature", "seconds_factor", "seconds_means", "seconds_rest", "seconds_after", "seconds_whole")
COLUMNS = (
    "cohort", "seed", "people", "records", "method", "commit", "on_main", "python", "processor", "card", "cores", "threads", "searches", "rounds", "converged", *SECONDS, "round_seconds", "peak_gb", "note",
)
"""``searches`` are the finished ones of three: without annotations, with them, and the closing one on the samples. ``on_main`` says whether
the commit can be had from main's history. ``seconds_after`` is what ran after the last finished round: a round the fit's limit ended, or what
follows the searches where all three have finished. ``card`` is the graphics card's name where the fit used one."""
SUMMARY = (
    "people", "records", "method", "commit", "processor", "rounds", "converged", "after_round_1", "after_round_5", "after_the_last", "curvature_share", "means_share", "rest_share", "peak_gb",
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


def fit(name: str, work: Path, people: int | None, commit_name: str, minutes: float) -> dict[str, str]:
    """One fit's row."""
    work.mkdir(parents=True, exist_ok=True)
    cohort(name, work / name)
    size = json.loads((work / name / "summary.json").read_text())
    people = people or size["training"]
    os.environ.setdefault("NUMBA_NUM_THREADS", str(len(os.sched_getaffinity(0))))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    folder = Path(tempfile.mkdtemp(prefix="fit.", dir=work))
    commit = Commit(commit_name, folder)
    # An older commit's own runner knows neither step's limits.
    commit.runner.write_text((REPOSITORY / RUNNER).read_text())
    commit.run("store", work / name, folder)
    try:
        commit.run("whole", work / name, folder, str(people), str(CAP), limit=60 * minutes)
        note = ""
    except Unfinished:
        note = f"stopped by its time limit of {minutes:.0f} minutes"
    accepted = not note and json.loads((folder / "model" / "model.json").read_text())["acceptance"]["accepted"]
    on_main = subprocess.run(["git", "-C", str(REPOSITORY), "merge-base", "--is-ancestor", commit.sha, "origin/main"]).returncode == 0
    python = subprocess.run([commit.python, "-c", "import platform; print(platform.python_version())"], check=True, capture_output=True, text=True).stdout.strip()
    processor = re.search(r"^model name\s*:\s*(.*)$", Path("/proc/cpuinfo").read_text(), re.MULTILINE)
    return {
        "cohort": name, "seed": str(SEED), "people": str(people), "records": str(size["records"]), "method": "SV-PGS", "commit": commit.name, "on_main": "yes" if on_main else "no",
        "python": python, "processor": processor[1] if processor else "", "card": "", "cores": str(len(os.sched_getaffinity(0))), "threads": os.environ["NUMBA_NUM_THREADS"],
        **timed((folder / "whole.log").read_text()), "converged": "yes" if accepted else "no", "note": note,
    }


def table(columns: tuple[str, ...], rows: list[dict[str, str]]) -> str:
    return "".join("\t".join(line) + "\n" for line in (columns, *([row[name] for name in columns] for row in rows)))


def tables(folder: Path) -> dict[str, str]:
    """``summary.tsv`` from ``fits.tsv``. The fits stopped after different numbers of rounds, so each has its seconds after the same ones too;
    the shares are of all its finished rounds."""
    with open(folder / "fits.tsv", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    made = []
    for row in rows:
        rounds = [int(seconds) for seconds in row["round_seconds"].split(",") if seconds]
        after = {f"after_round_{count}": str(sum(rounds[:count])) if len(rounds) >= count else "" for count in (1, 5)}
        shares = {f"{part}_share": f"{int(row[f'seconds_{part}']) / sum(rounds):.2f}" if row[f"seconds_{part}"] else "" for part in ("curvature", "means", "rest")}
        made.append({**row, **after, **shares, "after_the_last": str(sum(rounds)) if rounds else ""})
    return {"summary.tsv": table(SUMMARY, made)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    fitting = commands.add_parser("fit")
    fitting.add_argument("cohort", choices=tuple(CODES))
    fitting.add_argument("work", type=Path)
    fitting.add_argument("--people", type=int, help="fit the first so many training people alone")
    fitting.add_argument("--commit", default="HEAD")
    fitting.add_argument("--minutes", type=float, default=110, help="the fit's time limit")
    commands.add_parser("row").add_argument("log", type=Path)
    given = parser.parse_args()
    if given.command == "fit":
        print(table(COLUMNS, [fit(given.cohort, given.work, given.people, given.commit, given.minutes)]), end="")
    else:
        print(json.dumps(timed(given.log.read_text(errors="replace"))))


if __name__ == "__main__":
    main()
