"""Predictions of what SVs add to a score used in other ancestries, scored against the fits. In ``results/theory``:

- ``predicted.tsv``: every prediction, when it was written, the commit whose code gives it, and what had been seen by then.
- ``fits.tsv``: a row per fit and group of held-out people.
- ``summary.tsv``: both beside each other, with the verdicts. This script makes it from the other two:

    python -m benchmarks.theory_score

A gain is r2 with the SVs less r2 without them, and "per share" divides it by the SVs' share of the genetic variance, each
summed over the traits. Errors leave out one trait at a time. The rule, written down before the first fit was seen:

- One gain: right within .05 or two standard errors, otherwise wrong; not decided if two standard errors are above .15.
- The gain in Africans over the gain in Europeans: a prediction is a range. It is right if the 95% range of the measured
  ratio lies inside it. Another prediction's range is then wrong. Not decided if the measured range covers parts of both.
- The default prior (one density for each class) counts on the traits that converged with and without the SVs. All traits
  stand beside them. If the two verdicts differ, or fewer than half of the traits converged, it is not decided. One density
  for all records gets its own verdict.

The rule didn't say what happens if the measured range touches one prediction, lies inside none and misses the other.
Settled after the numbers were seen: the one it misses is wrong, the one it touches is not decided.

The two inputs are put together from the scripts' own output:

    python -m benchmarks.theory_score --trees <sv_study_prediction's --out> --traits <sv_study_by_trait's --out>
    python -m benchmarks.theory_score --results <arms' --out> --gains <sv_gain's seeds.tsv> --commit <the fits' commit> ...
"""
from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from benchmarks.prior_study.traits import SV_SCENARIOS

FOLDER = Path(__file__).parent / "results" / "theory"
HOME, ABROAD = "EUR", "AFR_admixed"
ARMS = {"A": ("full_without_svs", "one per class", "no"), "C": ("full_truth", "one per class", "yes"),
        "D": ("one_density_without_svs", "one for all", "no"), "B": ("one_density_truth", "one for all", "yes")}
"""Name in ``arms``, the learned densities, and whether the score sees the SVs."""
PRIORS = {"one per class": ("A", "C"), "one for all": ("D", "B")}
FITS = ("scenario", "heritability", "seed", "trained", "people", "variants", "arm", "densities", "sees_svs", "scored", "r2", "slope", "sv_share", "converged",
        "seconds", "fitted_together", "cores", "peak_gb", "commit", "python", "processor")
PREDICTED = ("prediction", "written", "commit", "seen", "people", "heritability", "svs_causal", "times", "seed", "scored", "densities", "quantity", "value", "error", "low", "high")
SUMMARY = ("scenario", "heritability", "people", "densities", "traits", "scored", "quantity", "seeds", "left_out", "measured", "error", "measured_low", "measured_high",
           "prediction", "seen", "predicted", "low", "high", "verdict")
NOTHING, THESE = "no fit", "these fits"
HAND = [
    {"prediction": "by hand", "written": "2026-12-16 12:06", "commit": "none", "seen": NOTHING, "people": 10_000, "heritability": 0.05, "svs_causal": 0.1, "times": 10.0,
     "scored": ABROAD, "quantity": "gain_over_europeans", "value": 1.2, "low": 0.9, "high": 1.6},
    *({"prediction": "by hand", "written": "2026-12-16 13:48", "commit": "none", "seen": NOTHING, "people": 10_000, "heritability": 0.05, "svs_causal": 0.1, "times": 10.0,
       "scored": group, "quantity": "gain_per_share", "value": 0.3} for group in ("SAS", "AMR_admixed")),
]
"""Written in a note outside the repository; no commit shows it."""
TREES, RANGE = "simulated trees", (1.6, 2.4)
"""The range counted as right around the calculated ratio of the first runs, 1.9: the simulated history isn't the real one."""


def written(people: int, heritability: float) -> tuple[str, str]:
    """When a prediction from simulated trees was written down, and the first commit whose code gives it."""
    late = people == 10_000 and heritability < 0.05
    return ("2026-12-16 14:27", "773abc8b") if late else ("2026-12-16 13:48", "0ef3d85e")


def read(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    def cell(value: object) -> str:
        return "" if value is None else f"{value:.5g}" if isinstance(value, float) else str(value)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join("\t".join(line) + "\n" for line in [columns, *([cell(row.get(name)) for name in columns] for row in rows)]))


def jackknife(statistic: Callable[[np.ndarray], float], count: int) -> tuple[float, float]:
    """The statistic of all traits and its error; it takes the traits that stay."""
    everyone = np.arange(count)
    left_out = np.array([statistic(everyone[everyone != one]) for one in everyone])
    return float(statistic(everyone)), float(np.sqrt((count - 1) * left_out.var()))


def judge_gain(measured: float, error: float, predicted: float) -> str:
    if not 2.0 * error <= 0.15:
        return "not decided"
    return "right" if abs(measured - predicted) <= max(0.05, 2.0 * error) else "wrong"


def judge_range(low: float, high: float, ranges: dict[str, tuple[float, float]]) -> dict[str, str]:
    """Each prediction's verdict from the measured 95% range and all predicted ranges."""
    inside = {name for name, (first, last) in ranges.items() if first <= low and high <= last}
    return {name: "right" if name in inside else "wrong" if inside or high < first or low > last else "not decided" for name, (first, last) in ranges.items()}


def predicted_rows(trees: Path, traits: Path) -> list[dict]:
    rows = list(HAND)
    for row in read(trees / "predicted.tsv"):
        when, commit = written(int(row["people"]), float(row["heritability"]))
        rows.append({**row, "prediction": TREES, "written": when, "commit": commit, "seen": NOTHING})
    first = {row["scored"]: float(row["value"]) for row in rows if row["prediction"] == TREES and row["quantity"] == "gain_per_share"
             and (int(row["people"]), float(row["heritability"]), float(row["svs_causal"]), float(row["times"])) == (10_000, 0.05, 0.1, 10.0)}
    rows.append({**HAND[0], "prediction": TREES, "written": "2026-12-16 13:48", "commit": "0ef3d85e", "value": first[ABROAD] / first[HOME], "low": RANGE[0], "high": RANGE[1]})
    return rows + [{**row, "written": "2026-12-16 15:21", "commit": "f5e6ccee", "seen": THESE} for row in read(traits / "predicted.tsv")]


def fit_rows(results: Path, gains: Path, trained: str, people: int, made: dict[str, str]) -> list[dict]:
    """The fits behind sv_gain's seeds.tsv; an r2 that differs from the one there is an error."""
    rows = []
    for line in read(gains):
        if (line["trained"], int(line["people"])) != (trained, people):
            continue
        for arm, (folder, densities, sees) in ARMS.items():
            record = json.loads((results / f"{folder}_{trained}_n{people}" / f"{line['trait']}_s{line['seed']}" / "result.json").read_text())
            there = record if line["scored"] == "all" or record.get("failed") else record["ancestry"][line["scored"]]
            if abs(there["r2"] - float(line[f"r2_{arm}"])) > 1e-4:
                raise ValueError(f"{folder} {line['trait']} {line['seed']} {line['scored']}: r2 {there['r2']} here and {line[f'r2_{arm}']} in {gains}")
            scenario, heritability = line["trait"].rsplit("_h", 1)
            rows.append({"scenario": scenario, "heritability": heritability, "seed": line["seed"], "trained": trained, "people": people, "variants": record["records"], "arm": folder,
                         "densities": densities, "sees_svs": sees, "scored": line["scored"], "r2": there["r2"], "slope": there.get("slope"), "sv_share": line["sv_share"],
                         "converged": "failed" if record.get("failed") else "yes" if record["converged"] else "no", "seconds": record["fit_seconds"],
                         "fitted_together": record["fitted_together"], "cores": record["cores"], "peak_gb": record["peak_rss_gb"], **made})
    return rows


def summarize(fits: list[dict], predicted: list[dict]) -> list[dict]:
    out: list[dict] = []
    for setting in sorted({(row["scenario"], row["heritability"], row["people"]) for row in fits}):
        members = [row for row in fits if (row["scenario"], row["heritability"], row["people"]) == setting]
        times, often = SV_SCENARIOS[setting[0]]
        known = [row for row in predicted if (int(row["people"]), float(row["heritability"]), float(row["svs_causal"]), float(row["times"])) == (int(setting[2]), float(setting[1]), often, times)]
        for densities, pair in PRIORS.items():
            table = {(row["scored"], int(row["seed"]), row["sees_svs"]): row for row in members if row["densities"] == densities}
            seeds = sorted({seed for _scored, seed, _sees in table})
            settled = [seed for seed in seeds if all(table["all", seed, sees]["converged"] == "yes" for sees in ("no", "yes"))]
            head = dict(zip(("scenario", "heritability", "people"), setting)) | {"densities": densities}
            parts = [{**head, "traits": name, **row} for name, chosen in (("all", seeds), ("converged", settled)) for row in judged(table, chosen, known, densities, len(seeds) - len(chosen))]
            out += parts
            for row in (row for row in parts if row["traits"] == "converged" and row["verdict"]):
                other = next(one for one in parts if one["traits"] == "all" and all(one[name] == row[name] for name in ("scored", "quantity", "prediction")))
                verdict = row["verdict"] if 2 * len(settled) >= len(seeds) and row["verdict"] == other["verdict"] else "not decided"
                out.append({**head, "traits": "verdict", "verdict": verdict} | {name: row.get(name) for name in ("scored", "quantity", "prediction", "seen", "predicted", "low", "high")})
    return out


def judged(table: dict[tuple[str, int, str], dict], seeds: list[int], known: list[dict], densities: str, left_out: int) -> list[dict]:
    """What the traits ``seeds`` say, each quantity once for every prediction of it."""
    if len(seeds) < 2:
        return []
    groups = sorted({scored for scored, _seed, _sees in table}, key=lambda name: (name != "all", name != HOME, name))
    without, with_svs = ({group: np.array([float(table[group, seed, sees]["r2"]) for seed in seeds]) for group in groups} for sees in ("no", "yes"))
    share = {group: np.array([float(table[group, seed, "no"]["sv_share"]) for seed in seeds]) for group in groups}
    count, reach = len(seeds), float(student.ppf(0.975, len(seeds) - 1))

    def per_share(group: str, gain: np.ndarray, stay: np.ndarray, size: np.ndarray | None = None) -> float:
        return gain[stay].sum() / (share[group] if size is None else size)[stay].sum()

    def by_trait(name: str, group: str, quantity: str) -> np.ndarray:
        rows = {int(row["seed"]): float(row["value"]) for row in known if (row["prediction"], row["scored"], row["quantity"]) == (name, group, quantity) and row["densities"] in ("", densities)}
        return np.array([rows[seed] for seed in seeds])

    out = []

    def add(group: str, quantity: str, measured: tuple[float, float], predictions: list[dict], span: tuple[float, float] | None = None) -> None:
        row = {"scored": group, "quantity": quantity, "seeds": count, "left_out": f"{left_out} not converged" if left_out else "0", "measured": measured[0], "error": measured[1],
               "measured_low": span[0] if span else None, "measured_high": span[1] if span else None, "prediction": "", "verdict": ""}
        out.extend([{**row, **one} for one in predictions] or [row])

    after = sorted({row["prediction"] for row in known if row["seen"] == THESE})
    for group in groups:
        gain = with_svs[group] - without[group]
        measured = jackknife(lambda stay: per_share(group, gain, stay), count)
        fixed = [row for row in known if row["seen"] == NOTHING and row["scored"] == group]
        predictions = [{"prediction": row["prediction"], "seen": NOTHING, "predicted": float(row["value"]), "verdict": judge_gain(*measured, float(row["value"]))} for row in fixed if row["quantity"] == "gain_per_share"]
        differences = []
        for name in after if group != "all" else ():
            size, there = by_trait(name, group, "sv_share"), by_trait(name, group, "gain")
            predictions.append({"prediction": name, "seen": THESE, "predicted": per_share(group, there, np.arange(count), size)})
            differences.append({"name": name, "value": jackknife(lambda stay: per_share(group, gain, stay) - per_share(group, there, stay, size), count)})
        add(group, "gain_per_share", measured, predictions)
        for one in differences:
            add(group, "gain_per_share_less_predicted", one["value"], [{"prediction": one["name"], "seen": THESE}])
        add(group, "r2_without_svs", jackknife(lambda stay: without[group][stay].mean(), count),
            [{"prediction": row["prediction"], "seen": NOTHING, "predicted": float(row["value"])} for row in fixed if row["quantity"] == "r2_without_svs"]
            + [{"prediction": name, "seen": THESE, "predicted": by_trait(name, group, "r2_without_svs").mean()} for name in after if group != "all"])
        add(group, "sv_share", jackknife(lambda stay: share[group][stay].mean(), count),
            [{"prediction": row["prediction"], "seen": NOTHING, "predicted": float(row["value"])} for row in fixed if row["quantity"] == "sv_share"])
    gains = {group: with_svs[group] - without[group] for group in (HOME, ABROAD)}
    ratio, error = jackknife(lambda stay: per_share(ABROAD, gains[ABROAD], stay) / per_share(HOME, gains[HOME], stay), count)
    low, high = ratio - reach * error, ratio + reach * error
    ranges = {row["prediction"]: row for row in known if row["quantity"] == "gain_over_europeans"}
    verdicts = judge_range(low, high, {name: (float(row["low"]), float(row["high"])) for name, row in ranges.items()})
    add(ABROAD, "gain_over_europeans", (ratio, error), [{"prediction": name, "seen": NOTHING, "predicted": float(row["value"]), "low": float(row["low"]), "high": float(row["high"]), "verdict": verdicts[name]} for name, row in ranges.items()], (low, high))
    difference = jackknife(lambda stay: per_share(ABROAD, gains[ABROAD], stay) - per_share(HOME, gains[HOME], stay), count)
    add(ABROAD, "gain_per_share_less_europeans", difference, [], (difference[0] - reach * difference[1], difference[0] + reach * difference[1]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folder", type=Path, default=FOLDER)
    for name in ("trees", "traits", "results", "gains"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--trained", default=HOME)
    parser.add_argument("--people", type=int, default=10_000)
    for name in ("commit", "python", "processor"):
        parser.add_argument(f"--{name}", default="not recorded", help="of the fits")
    args = parser.parse_args()
    if args.trees and args.traits:
        write(args.folder / "predicted.tsv", PREDICTED, predicted_rows(args.trees, args.traits))
    if args.results and args.gains:
        write(args.folder / "fits.tsv", FITS, fit_rows(args.results, args.gains, args.trained, args.people, {name: getattr(args, name) for name in ("commit", "python", "processor")}))
    write(args.folder / "summary.tsv", SUMMARY, summarize(read(args.folder / "fits.tsv"), read(args.folder / "predicted.tsv")))


if __name__ == "__main__":
    main()
