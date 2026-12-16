"""Predictions of what SVs add to a score, scored against the fits. Makes ``results/theory/summary.tsv`` for ``summarize``.

``predicted.tsv`` has every prediction with the time it was written down, the commit whose code gives it, and what had been
``seen`` by then; ``fits.tsv`` has the fits of ``results/sv_gain`` that it is scored on. A gain is r2 with the SVs less r2
without them. Per share, it is divided by the SVs' share of the genetic variance, each summed over the traits, and errors
leave out one trait at a time. The rule, written down before the first fit was seen:

- One gain: right within .05 or two standard errors, otherwise wrong; not decided if two standard errors are above .15.
- The gain in Africans over the gain in Europeans: a prediction is a range. It is right if the 95% range of the measured
  ratio lies inside it. Another prediction's range is then wrong. Not decided if the measured range covers parts of both.
- The default prior (``full``) counts on the traits that converged with and without the SVs. All traits stand beside them.
  If the two verdicts differ, or fewer than half of the traits converged, it is not decided. One density for all records
  gets its own verdict.

The rule didn't say what happens if the measured range touches one prediction, lies inside none and misses the other.
Settled after the numbers were seen: the one it misses is wrong, the one it touches is not decided.

A prediction made trait by trait is compared with the fits of the same traits, so the error is that of the paired
difference. It gets a verdict only if no fit of these traits had been seen.

The two inputs come from other scripts:

    python -m benchmarks.theory_score --fits benchmarks/results/sv_gain/fits.tsv
    python -m benchmarks.theory_score --trees <sv_study_prediction's --out> --traits <sv_study_by_trait's --out> ... --written "2026-12-16 17:00" --commit 1234abcd
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from benchmarks.prior_study.traits import SV_SCENARIOS
from benchmarks.summarize import FITS, read_table, table_text

FOLDER = Path(__file__).parent / "results" / "theory"
HOME, ABROAD = "EUR", "AFR_admixed"
WITHOUT, WITH = "without SVs", "all"
SETS = ((0, 8, 10_000), (9, 13, 10_000), (200, 215, 72_508))
"""First and last seed of the traits that are judged together, and the cohort's records: the traits behind the first
verdict, and two sets that were predicted unseen."""
CELL = ("scenario", "heritability", "trained", "people")
PREDICTED = (*CELL, "records", "scored", "measure", "what", "predicted", "commit", "prediction", "written", "seen", "seed", "se", "low", "high")
SUMMARY = (*CELL, "records", "seeds", "method", "traits", "scored", "measure", "number", "left_out", "mean", "se", "low", "high", "prediction", "seen", "predicted", "predicted_low", "predicted_high",
           "difference", "difference_se", "verdict")
GAIN, PER_SHARE, RATIO, LESS = "r2", "r2 per sv_share", "r2 per sv_share, over Europeans", "r2 per sv_share, less Europeans"
NO_FIT, THESE = "no fit", "these fits"
HAND, TREES = "by hand", "simulated trees"
FIRST_RUNS = {"scenario": "sv_10_often", "heritability": "0.05", "trained": HOME, "people": 10_000, "records": 10_000}
PLACED = {"best sum": "f5e6ccee", "best sum, other weights counted": "f5e6ccee", "closest record": "f5e6ccee", "closest record, other weights counted": "f5e6ccee"}
"""The versions whose numbers for the first set of traits were written down at 15:21, and their commit."""
Row = dict[str, object]


def gain_of(method: str) -> str:
    return f"{method} - {method}, {WITHOUT}"


def jackknife(statistic: Callable[[np.ndarray], float], count: int) -> tuple[float, float]:
    """The statistic of all traits and its error; it takes the traits that stay."""
    everyone = np.arange(count)
    left_out = np.array([statistic(everyone[everyone != one]) for one in everyone])
    return float(statistic(everyone)), float(np.sqrt((count - 1) * left_out.var()))


def judge_gain(difference: float, error: float) -> str:
    if not 2.0 * error <= 0.15:
        return "not decided"
    return "right" if abs(difference) <= max(0.05, 2.0 * error) else "wrong"


def judge_range(low: float, high: float, ranges: dict[str, tuple[float, float]]) -> dict[str, str]:
    """Each prediction's verdict from the measured 95% range and all predicted ranges."""
    inside = {name for name, (first, last) in ranges.items() if first <= low and high <= last}
    return {name: "right" if name in inside else "wrong" if inside or high < first or low > last else "not decided" for name, (first, last) in ranges.items()}


def scenario_of(row: dict[str, str]) -> str:
    return next(name for name, (times, often) in SV_SCENARIOS.items() if (times, often) == (float(row["times"]), float(row["svs_causal"])))


def hand_rows() -> list[Row]:
    """Written in a note outside the repository, so no commit shows that they came first."""
    same = {**FIRST_RUNS, "what": gain_of("full"), "prediction": HAND, "seen": NO_FIT}
    return [{**same, "scored": ABROAD, "measure": RATIO, "predicted": 1.2, "low": 0.9, "high": 1.6, "written": "2026-12-16 12:06"},
            *({**same, "scored": group, "measure": PER_SHARE, "predicted": 0.3, "written": "2026-12-16 13:48"} for group in ("SAS", "AMR_admixed"))]


def tree_rows(folder: Path) -> list[Row]:
    """``sv_study_prediction``'s numbers. Its ratio counts as right from 1.6 to 2.4, as the simulated history isn't the real one."""
    named = {"gain_per_share": (PER_SHARE, gain_of("full")), "r2_without_svs": (GAIN, f"full, {WITHOUT}"), "sv_share": ("sv_share", ""), "gain_per_share_over_guess": (PER_SHARE, "full - full, SVs guessed from SNPs")}
    rows: list[Row] = []
    for row in read_table(folder / "predicted.tsv", ("people", "quantity", "value")):
        # The weaker signals at 10,000 people were calculated later than the rest.
        late = row["people"] == "10000" and float(row["heritability"]) < 0.05
        when = {"written": "2026-12-16 14:27", "commit": "773abc8b"} if late else {"written": "2026-12-16 13:48", "commit": "0ef3d85e"}
        measure, what = named[row["quantity"]]
        rows.append({"scenario": scenario_of(row), "heritability": f"{float(row['heritability']):g}", "trained": HOME, "people": row["people"], "records": 10_000, "scored": row["scored"], "measure": measure, "what": what,
                     "predicted": float(row["value"]), "se": float(row["error"]), "prediction": TREES, "seen": NO_FIT, **when})
    first = {row["scored"]: row for row in rows if row["measure"] == PER_SHARE and row["what"] == gain_of("full") and all(str(row[name]) == str(value) for name, value in FIRST_RUNS.items())}
    ratio = float(first[ABROAD]["predicted"]) / float(first[HOME]["predicted"])
    return [*rows, {**first[ABROAD], "measure": RATIO, "predicted": ratio, "se": None, "low": 1.6, "high": 2.4}]


def trait_rows(folder: Path, written: str, commit: str) -> list[Row]:
    """``sv_study_by_trait``'s numbers: of each trait if they are the study's, and their mean if it drew its own."""
    named = {"gain": GAIN, "r2_without_svs": GAIN, "sv_share": "sv_share"}
    rows: list[Row] = []
    own: dict[tuple, dict[tuple[str, str], dict[int, float]]] = {}
    for row in read_table(folder / "predicted.tsv", ("trained", "records", "prediction", "seed", "quantity", "value")):
        seed, cell = int(row["seed"]), {"scenario": scenario_of(row), **{name: row[name] for name in (*CELL[1:], "records", "scored")}, "prediction": row["prediction"]}
        if seed > SETS[-1][1]:
            own.setdefault(tuple(cell.items()), {}).setdefault((row["quantity"], row["method"]), {})[seed] = float(row["value"])
            continue
        known = seed <= SETS[0][1]
        when = {"written": "2026-12-16 15:21", "commit": PLACED[row["prediction"]]} if known and row["prediction"] in PLACED else {"written": written, "commit": commit}
        for method in (row["method"],) if row["method"] else ("full", "one_density") if row["quantity"] == "r2_without_svs" else ("",):
            what = gain_of(method) if row["quantity"] == "gain" else f"{method}, {WITHOUT}" if method else ""
            rows.append({**cell, **when, "seen": THESE if known else NO_FIT, "seed": seed, "measure": named[row["quantity"]], "what": what, "predicted": float(row["value"])})
    for cell, found in own.items():
        values = {name: np.array([by_seed[seed] for seed in sorted(by_seed)]) for name, by_seed in found.items()}
        share, count = values["sv_share", ""], values["sv_share", ""].size
        expected = [("sv_share", "", jackknife(lambda stay: share[stay].mean(), count))]
        for method in ("full", "one_density"):
            gain = values["gain", method]
            expected.append((PER_SHARE, gain_of(method), jackknife(lambda stay: gain[stay].sum() / share[stay].sum(), count)))
            expected.append((GAIN, f"{method}, {WITHOUT}", jackknife(lambda stay: values["r2_without_svs", ""][stay].mean(), count)))
        rows += [{**dict(cell), "written": written, "commit": commit, "seen": NO_FIT, "measure": measure, "what": what, "predicted": value, "se": error} for measure, what, (value, error) in expected]
    return rows


def summarized(fits: list[dict[str, str]], predicted: list[dict[str, str]]) -> Iterator[Row]:
    for cell in dict.fromkeys(tuple(row[name] for name in CELL) for row in fits):
        for first, last, records in SETS:
            known = [row for row in predicted if (*(row[name] for name in CELL), row["records"]) == (*cell, str(records))]
            members = [row for row in fits if tuple(row[name] for name in CELL) == cell and first <= int(row["seed"]) <= last]
            for method in dict.fromkeys(row["method"] for row in members):
                table = {(row["scored"], int(row["seed"]), row["variants"]): row for row in members if row["method"] == method}
                seeds = sorted({seed for _scored, seed, _variants in table})
                settled = [seed for seed in seeds if all(table[HOME, seed, variants]["converged"] != "no" for variants in (WITHOUT, WITH))]
                head = {**dict(zip(CELL, cell)), "records": records, "seeds": f"{seeds[0]} to {seeds[-1]}", "method": method}
                every = [{**head, "traits": "all", **row} for row in judged(table, seeds, known, method)]
                yield from every
                if len(settled) == len(seeds):
                    continue
                converged = [{**head, "traits": "converged", "left_out": len(seeds) - len(settled), **row} for row in judged(table, settled, known, method)]
                yield from converged
                for one in (row for row in every if row.get("verdict")):
                    other = next((row["verdict"] for row in converged if all(row.get(name) == one.get(name) for name in ("scored", "measure", "prediction"))), None)
                    agreed = 2 * len(settled) >= len(seeds) and other == one["verdict"]
                    yield {**head, "traits": "both", **{name: one.get(name) for name in ("scored", "measure", "prediction", "seen", "predicted", "predicted_low", "predicted_high")}, "verdict": one["verdict"] if agreed else "not decided"}


def judged(table: dict[tuple[str, int, str], dict[str, str]], seeds: Sequence[int], known: list[dict[str, str]], method: str) -> Iterator[Row]:
    """What the traits ``seeds`` say, each measure once for every prediction of it."""
    if len(seeds) < 2:
        return
    groups = sorted({scored for scored, _seed, _variants in table}, key=lambda name: (name != "all", name != HOME, name))
    count, reach = len(seeds), float(student.ppf(0.975, len(seeds) - 1))
    without, with_svs, share = ({group: np.array([float(table[group, seed, variants][column]) for seed in seeds]) for group in groups} for variants, column in ((WITHOUT, "r2"), (WITH, "r2"), (WITH, "sv_share")))
    gain = {group: with_svs[group] - without[group] for group in groups}
    calculated = {"oracle": "full"}.get(method, method)

    def predictions(group: str, measure: str, what: str) -> list[dict[str, str]]:
        """Those for this group. The ones by hand and from trees don't tell the priors apart."""
        return [row for row in known if (row["scored"], row["measure"]) == (group, measure) and row["what"] in {what.replace(method, calculated), what.replace(method, "full") if row["prediction"] in (HAND, TREES) else ""}]

    def by_trait(group: str, measure: str, what: str) -> dict[str, tuple[str, np.ndarray]]:
        """Prediction -> what had been seen, and its value for each of the traits."""
        found: dict[str, dict[int, dict[str, str]]] = {}
        for row in predictions(group, measure, what):
            if row["seed"]:
                found.setdefault(row["prediction"], {})[int(row["seed"])] = row
        return {name: (rows[seeds[0]]["seen"], np.array([float(rows[seed]["predicted"]) for seed in seeds])) for name, rows in found.items() if set(seeds) <= set(rows)}

    def per_share(gains: np.ndarray, shares: np.ndarray, stay: np.ndarray) -> float:
        return gains[stay].sum() / shares[stay].sum()

    def lines(group: str, measure: str, found: tuple[float, float], compared: list[Row]) -> Iterator[Row]:
        row = {"scored": group, "measure": measure, "number": count, "mean": found[0], "se": found[1]}
        for one in compared or [{}]:
            yield {**row, **one}

    def expected(group: str, measure: str, what: str, found: tuple[float, float], verdicts: bool) -> list[Row]:
        rows = [row for row in predictions(group, measure, what) if not row["seed"]]
        return [{"prediction": row["prediction"], "seen": row["seen"], "predicted": float(row["predicted"]), "difference": found[0] - float(row["predicted"]), "difference_se": found[1],
                 "verdict": judge_gain(found[0] - float(row["predicted"]), found[1]) if verdicts else ""} for row in rows]

    for group in groups:
        found = jackknife(lambda stay: per_share(gain[group], share[group], stay), count)
        compared = expected(group, PER_SHARE, gain_of(method), found, True)
        shares = by_trait(group, "sv_share", "")
        for name, (seen, there) in by_trait(group, GAIN, gain_of(method)).items():
            size = shares[name][1]
            difference = jackknife(lambda stay: per_share(gain[group], share[group], stay) - per_share(there, size, stay), count)
            compared.append({"prediction": name, "seen": seen, "predicted": per_share(there, size, np.arange(count)), "difference": difference[0], "difference_se": difference[1], "verdict": judge_gain(*difference) if seen == NO_FIT else ""})
        yield from lines(group, PER_SHARE, found, compared)
        for measure, what, values in ((GAIN, f"{method}, {WITHOUT}", without[group]), ("sv_share", "", share[group])):
            found = jackknife(lambda stay: values[stay].mean(), count)
            compared = expected(group, measure, what, found, False)
            for name, (seen, there) in by_trait(group, measure, what).items():
                difference = jackknife(lambda stay: (values - there)[stay].mean(), count)
                compared.append({"prediction": name, "seen": seen, "predicted": there.mean(), "difference": difference[0], "difference_se": difference[1]})
            yield from lines(group, f"r2, {WITHOUT}" if what else measure, found, compared)
    at_home, away = ((gain[group], share[group]) for group in (HOME, ABROAD))
    ratio = jackknife(lambda stay: per_share(*away, stay) / per_share(*at_home, stay), count)
    low, high = ratio[0] - reach * ratio[1], ratio[0] + reach * ratio[1]
    ranges = {row["prediction"]: row for row in predictions(ABROAD, RATIO, gain_of(method))}
    verdicts = judge_range(low, high, {name: (float(row["low"]), float(row["high"])) for name, row in ranges.items()})
    yield from lines(ABROAD, RATIO, ratio, [{"low": low, "high": high, "prediction": name, "seen": row["seen"], "predicted": float(row["predicted"]), "predicted_low": float(row["low"]), "predicted_high": float(row["high"]), "verdict": verdicts[name]}
                                           for name, row in ranges.items()] or [{"low": low, "high": high}])
    less = jackknife(lambda stay: per_share(*away, stay) - per_share(*at_home, stay), count)
    yield from lines(ABROAD, LESS, less, [{"low": less[0] - reach * less[1], "high": less[0] + reach * less[1]}])


def tables(folder: Path) -> dict[str, str]:
    """The folder's summary, for ``summarize``; nothing before there are fits."""
    return {} if not (folder / "fits.tsv").exists() else {"summary.tsv": table_text(SUMMARY, summarized(read_table(folder / "fits.tsv", (*FITS, "sv_share")), read_table(folder / "predicted.tsv", PREDICTED)))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--fits", type=Path, help="sv_gain's fits.tsv")
    parser.add_argument("--trees", type=Path)
    parser.add_argument("--traits", type=Path, nargs="+")
    parser.add_argument("--written", help="when the numbers of --traits were written down")
    parser.add_argument("--commit", help="the commit whose code gave them")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    predicted = read_table(args.folder / "predicted.tsv", PREDICTED)
    if args.trees and args.traits:
        predicted = [*hand_rows(), *tree_rows(args.trees), *(row for folder in args.traits for row in trait_rows(folder, args.written, args.commit))]
        (args.folder / "predicted.tsv").write_text(table_text(PREDICTED, predicted))
        predicted = read_table(args.folder / "predicted.tsv", PREDICTED)
    if args.fits:
        cells = {tuple(row[name] for name in CELL) for row in predicted}
        fits = [row for row in read_table(args.fits, (*FITS, "sv_share")) if tuple(row[name] for name in CELL) in cells and any(first <= int(row["seed"]) <= last for first, last, _records in SETS)]
        (args.folder / "fits.tsv").write_text(table_text((*FITS, "sv_share"), fits))
    for name, contents in tables(args.folder).items():
        (args.folder / name).write_text(contents)


if __name__ == "__main__":
    main()
