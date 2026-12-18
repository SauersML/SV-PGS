"""The plain commands, stopped again and again: does the same command go on, and with the same result?

    python -m benchmarks.stopped_commands FOLDER [--seed 1] [--saves 5] [--traits height,tall]

``sv-pgs import``, ``fit`` and ``score`` on the made-up people of ``sv-pgs example``, with their height and a yes/no trait made of it: first each command as it
is, then each killed by SIGKILL at random moments and given again until it ends, on the same disk; then the same once more with another number of processors
each time. ``stops.tsv`` has the seconds that every command took in all, and what its files differ by from those of the first run. A fit saves every
``--saves`` seconds here instead of ``fit_journal.EVERY``, since these last a minute or two."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from benchmarks.lost_machines import differences, kill, told, write
from sv_pgs.results import ACCURACY, LOG
from sv_pgs.tables import write_table

STOPS = {"import": 4, "fit": 12, "score": 2}
"""How often each command is killed, the fit once more right after its score is measured."""
COMMAND = "import sys; from sv_pgs import fit_journal; fit_journal.EVERY = float(sys.argv.pop(1)); from sv_pgs.cli import main; sys.exit(main())"


def started(arguments: Sequence[str], saves: float, cores: int | None, log: Path) -> subprocess.Popen:
    mine = sorted(os.sched_getaffinity(0))[:cores]
    with log.open("a") as handle:
        return subprocess.Popen([sys.executable, "-c", COMMAND, str(saves), *arguments], stdout=handle, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=lambda: os.sched_setaffinity(0, mine))


def commands(data: Path, folder: Path, traits: str) -> dict[str, list[str]]:
    store, result = str(folder / "store"), str(folder / "result")
    return {
        "import": ["import", str(data / "genotypes.vcf.gz"), store],
        "fit": ["fit", store, str(data / "people.tsv"), result, "--traits", traits, "--covariates", "age,sex"],
        "score": ["score", result, store, str(data / "people.tsv"), str(folder / "scores.tsv")],
    }


def made_up(data: Path) -> None:
    """The example's data, whose table gets a yes/no trait: the tallest quarter."""
    subprocess.run([Path(sys.executable).with_name("sv-pgs"), "example", str(data)], check=True)
    with (data / "people.tsv").open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    tall = np.quantile([float(row["height"]) for row in rows], 0.75)
    write_table(data / "people.tsv", (*rows[0], "tall"), [(*row.values(), int(float(row["height"]) > tall)) for row in rows])


def through(data: Path, folder: Path, traits: str, saves: float, seconds: dict[str, float], cores: Sequence[int | None], rng: np.random.Generator) -> dict[str, tuple[int, float]]:
    """Give each command until it ends, killed STOPS times where ``seconds`` says how long it takes undisturbed. How often each was stopped, and its seconds in all."""
    folder.mkdir()
    took = {}
    for name, arguments in commands(data, folder, traits).items():
        stops, began, log, accuracy = 0, time.perf_counter(), folder / f"{name}.log", folder / "result" / ACCURACY
        ends = [float(rng.uniform(0.0, seconds[name])) for _stop in range(STOPS[name])] if seconds else []
        waits_for_accuracy = bool(seconds) and name == "fit"
        while True:
            running = started(arguments, saves, cores[stops % len(cores)], log)
            until, measured = time.perf_counter() + (ends[0] if ends else np.inf), accuracy.exists()
            while running.poll() is None and time.perf_counter() < until and not (waits_for_accuracy and accuracy.exists() and not measured):
                time.sleep(0.01)
            if running.poll() is not None:
                if running.returncode:
                    raise SystemExit(f"{name} ended with {running.returncode} after {stops} stops: {log.read_text()[-3000:]}")
                break
            kill(running)
            running.wait()
            if waits_for_accuracy and accuracy.exists() and not measured:
                waits_for_accuracy = False
            elif ends:
                ends.pop(0)
            stops += 1
        took[name] = stops, time.perf_counter() - began
        print(f"{folder.name}: {name} ended after {stops} stops, {took[name][1]:.0f} s", flush=True)
    return took


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--saves", type=float, default=5.0, help="seconds from one save of a fit to the next")
    parser.add_argument("--traits", choices=("height,tall", "height", "tall"), default="height,tall", help="height is measured, tall is a yes/no trait")
    given = parser.parse_args()
    folder, rng = given.folder.resolve(), np.random.default_rng(given.seed)
    folder.mkdir(parents=True, exist_ok=True)
    made_up(folder / "data")
    calm = through(folder / "data", folder / "calm", given.traits, given.saves, {}, [None], rng)
    seconds, everyone = {name: took for name, (_stops, took) in calm.items()}, len(os.sched_getaffinity(0))
    rows = []
    for name, cores in (("calm-again", [None]), ("stopped", [None]), ("other-cores", [everyone, max(1, everyone // 3), max(1, everyone - 1), 2])):
        took = through(folder / "data", folder / name, given.traits, given.saves, {} if name == "calm-again" else seconds, cores, rng)
        places = folder / "calm", folder / name
        for command, own in (("import", "store"), ("fit", "result"), ("score", "scores.tsv")):
            files = [{path.relative_to(place).as_posix() for path in (place / own, *(place / own).rglob("*")) if path.is_file() and path.name != LOG} for place in places]
            stops, spent = took[command]
            rows.append({"run": name, "command": command, "stops": stops, "seconds": round(spent, 1), "undisturbed": round(seconds[command], 1), "files": len(files[0]), "only in one run": len(files[0] ^ files[1]),
                         **told(differences(places, files[0] & files[1]))})
    write(folder / "stops.tsv", rows)


if __name__ == "__main__":
    main()
