"""Which knobs move the accuracy of SV-PGS, which only together, and how much is chance, from the studies of ``drivers``.

    uv run python -m benchmarks.drivers_map fits FOLDER RUN ...
    uv run --with "gamfit[pandas]" python -m benchmarks.drivers_map map FOLDER --workers 16

``fits`` reads the folders that ``benchmarks.run drivers`` filled and writes ``FOLDER/fits.tsv``, one row per trait, and the same of studies with a moved knob as ``moved.tsv``. ``map`` reads the
first and writes, for each of ``OUTCOMES``, ``knobs.tsv``: how much of the variation between studies is lost when a knob is shuffled in
left-out studies, and how much a surface over two knobs adds; and ``curves.tsv``: each knob's own curve. A study's traits are averaged
and count by their number.
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from statistics import NormalDist, fmean, stdev

from benchmarks.profile_log import ROW as LOG
from benchmarks.summarize import read_table, table_text

ENOUGH, APART = 0.02, 0.01
"""Shares of the best possible r2 are read from ``ENOUGH`` on, and where the chains of its sampler are at most ``APART`` from each other."""
KNOBS = ("people", "records", "heritability", "causal", "sv_variance", "frequency_power", "density", "cases", "annotation", "sv_error", "minority", "traits")
LOGARITHMIC = {"people", "records", "heritability", "causal", "density", "cases", "traits"}
SIDES = {"svs": "SVs", "others": "others"}
TOLD = ("records", "true", "seen", "posterior", "low", "high", "prior", "true_per_allele", "posterior_per_allele")
"""What ``drivers.by_side`` says of the SVs and of the others, as ``fits.tsv`` has it."""
EXPECTED = {"best": "best_expected", "ridge": "ridge_expected", "package": "expected", "without_svs": "expected_without_svs"}
"""The column of each score's r2 as the exact posterior expects it (``studies.judged``): the outcomes are read from these."""
FITS = ("point", "seed", "trait", *KNOBS, "best", "best_apart", "best_sweeps", "ridge", "r2", "slope", "without_svs", *EXPECTED.values(), "converged", "converged_without_svs", "found_nothing", "found_nothing_without_svs", "open_gain", "best_other", "excess_log_loss", "log_loss_saved",
        "seconds", *LOG, "peak_gb", "cores", "commit", "python", "processor", "note", "moved", "svs_alike", *(f"{side}_{what}" for side in SIDES for what in TOLD))
FOLDS, SHUFFLES, SEED = 10, 5, 0
MATTERS = 0.01
"""The share of the variation from which a knob or a pair is said to matter, if it is also above two standard errors."""
CURVE_POINTS = 21
CURVE, SURFACE = 8, 5
"""The basis functions of a knob's curve, and of each direction of a surface: enough for one bend up and one down. Left to choose
for itself, gamfit tries ever finer ones, for minutes."""

Row = Mapping[str, str]


def rows_of(study: Mapping) -> Iterable[dict[str, object]]:
    """The rows of one study of ``drivers.gathered``, one for each trait. A fit stopped at the limit didn't settle, and took at least so long."""
    why = "; ".join(f"{name}: {failure['why']}" for name, failure in study["failed"].items())
    study = study | {name: [{"converged": "no", "seconds": failure["seconds"]}] * study["knobs"]["traits"] for name, failure in study["failed"].items() if failure["why"].startswith("Stopped")}
    for trait in range(study["knobs"]["traits"]):
        found = {name: study[name][trait] for name in ("best", "ridge", "package", "without_svs") if name in study}
        fit, hidden, best = (found.get(name, {}) for name in ("package", "without_svs", "best"))
        told = {f"{side}_{what}": value for side, name in SIDES.items() for what, value in zip(TOLD, fit.get("effects", {}).get(name, ()))}
        yield {
            **study["knobs"], **told, "sv_variance": study.get("sv_share"), "svs_alike": "yes" if study["knobs"]["sv_variance"] is None else "no", **{name: study.get(name) for name in ("point", "seed", "cores", "commit", "python", "processor")}, "trait": trait, "note": why, "moved": " ".join(study["moved"]),
            "best": best.get("r2"), "best_apart": best.get("apart"), "best_sweeps": best.get("sweeps"), "ridge": found.get("ridge", {}).get("r2"), "without_svs": hidden.get("r2"),
            **{column: found.get(name, {}).get("expected_r2") for name, column in EXPECTED.items()},
            **{name: fit.get(name) for name in ("r2", "slope", "converged", "found_nothing", "open_gain", "best_other", "excess_log_loss", "log_loss_saved", "seconds", "peak_gb")}, **fit.get("log", {}),
            "converged_without_svs": hidden.get("converged"), "found_nothing_without_svs": hidden.get("found_nothing"),
        }


def share_of_best(row: Row, value: float) -> float | None:
    return value / float(row["best_expected"]) if float(row["best_expected"]) >= ENOUGH and float(row["best_apart"]) <= APART else None


def sv_share(row: Row, what: str) -> float | None:
    """The SVs' share of the sum of squared effects, by the column ``what`` of ``TOLD``; None where a fit found no effects at all."""
    svs, others = float(row[f"svs_{what}"]), float(row[f"others_{what}"])
    return svs / (svs + others) if svs + others > 0 else None


def told_less_true(row: Row) -> float | None:
    told, true = sv_share(row, "posterior"), sv_share(row, "seen")
    return None if told is None or true is None else told - true


OUTCOMES = {
    "loses against the best": lambda row: share_of_best(row, float(row["best_expected"]) - float(row["expected"])) if row["best_expected"] and row["expected"] else None,
    "lead over ridge": lambda row: share_of_best(row, float(row["expected"]) - float(row["ridge_expected"])) if row["best_expected"] and row["expected"] and row["ridge_expected"] else None,
    "SVs add": lambda row: float(row["expected"]) - float(row["expected_without_svs"]) if row["expected"] and row["expected_without_svs"] else None,
    "SVs' share, told less true": lambda row: told_less_true(row) if row["svs_posterior"] else None,
    "stops below another solution": lambda row: float(float(row["best_other"]) > 0) if row["best_other"] else None,
    "settles": lambda row: float(row["converged"] == "yes") if row["converged"] else None,
    "seconds": lambda row: math.log(float(row["seconds"])) if row["seconds"] else None,
}
"""What is read from each trait's row; None where it says nothing."""


def signal(row: Row) -> float:
    """People x heritability / causal records, in the logarithm; for a yes/no trait times what is left of the heritability on
    the scale of zeros and ones (Dempster and Lerner 1950)."""
    cases, factor = float(row["cases"]), 1.0
    if cases:
        normal = NormalDist()
        factor = normal.pdf(normal.inv_cdf(cases)) ** 2 / (cases * (1 - cases))
    return math.log(float(row["people"]) * float(row["heritability"]) * factor / max(1.0, float(row["records"]) * float(row["causal"])))


def studies(rows: Iterable[Row], outcome: str, moved: str = "seed") -> list[dict[str, float]]:
    """Each study's mean ``outcome`` as ``y``, how many traits gave one, and its knobs, in the logarithm where they are spread so.
    Two studies of one point and seed differ in the column ``moved``."""
    values: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    knobs = {}
    for row in rows:
        if (value := OUTCOMES[outcome](row)) is not None:
            key = row["point"], row["seed"], row[moved]
            values[key].append(value)
            knobs[key] = row
    return [{
        "point": int(key[0]), "seed": int(key[1]), "y": fmean(found), "count": float(len(found)), "signal": signal(knobs[key]), "yes_no": float(float(knobs[key]["cases"]) > 0),
        **{name: math.log(float(knobs[key][name]) or 1.0) if name in LOGARITHMIC else float(knobs[key][name]) for name in KNOBS},
    } for key, found in sorted(values.items(), key=lambda item: (int(item[0][0]), int(item[0][1])))]


def chance(rows: Iterable[Row], outcome: str) -> tuple[float, int]:
    """The variance of a study's mean that comes from its people and traits: half the mean squared difference between a
    study and its repeat with others, and the number of such pairs."""
    pairs = defaultdict(list)
    for study in studies(rows, outcome):
        pairs[study["point"]].append(study["y"])
    twice = [found[0] - found[1] for found in pairs.values() if len(found) == 2]
    return fmean(gap * gap for gap in twice) / 2 if twice else math.nan, len(twice)


def term(name: str) -> str:
    return f"s(cases, k={CURVE}, by=yes_no)" if name == "cases" else "traits" if name == "traits" else f"s({name}, k={CURVE})"


def together(first: str, second: str) -> str:
    """The surface of two knobs beyond their own curves; a pair with ``cases`` is a surface over the yes/no traits."""
    if "traits" in (first, second):
        other = first if second == "traits" else second
        return f"s({other}, k={CURVE}, by={'yes_no_traits' if other == 'cases' else 'traits'})"
    return f"ti({first}, {second}, k={SURFACE}{', by=yes_no' if 'cases' in (first, second) else ''})"


def left_out_errors(task: tuple[list[dict[str, float]], tuple[str, ...], bool]) -> dict[str, dict[int, float]]:
    """For each fold, the weighted squared error of the model with these terms in the studies it hasn't seen, and with each
    knob ``shuffled`` among those studies. A fold whose model gamfit can't fit is left out."""
    import gamfit
    import numpy as np
    import pandas as pd

    data, terms, shuffled = task
    frame = pd.DataFrame(data)
    frame["yes_no_traits"] = frame["yes_no"] * frame["traits"]
    fold, rng = frame["point"].to_numpy() % FOLDS, np.random.default_rng(SEED)
    errors: dict[str, dict[int, float]] = defaultdict(dict)
    for left in range(FOLDS):
        held = frame[fold == left].reset_index(drop=True)
        try:
            model = gamfit.fit(frame[fold != left], "y ~ " + " + ".join(terms), weights="count")
        except gamfit.errors.ConvergenceError:
            continue

        def error(data: pd.DataFrame) -> float:
            predicted = np.asarray(model.predict(data)).reshape(len(data), -1)[:, 0]
            return float(np.average(np.square(held["y"].to_numpy() - predicted), weights=held["count"]))

        errors["none"][left] = error(held)
        for name in KNOBS if shuffled else ():
            columns, found = ["cases", "yes_no", "yes_no_traits"] if name == "cases" else ["traits", "yes_no_traits"] if name == "traits" else [name], []
            for _shuffle in range(SHUFFLES):
                other = held.copy()
                other[columns] = held[columns].to_numpy()[rng.permutation(len(held))]
                found.append(error(other))
            errors[name][left] = fmean(found)
    return errors


def curves(task: tuple[str, list[dict[str, float]], tuple[str, ...]]) -> list[dict[str, object]]:
    """Each knob's own curve in the model of all studies, with its standard error; none if gamfit can't fit it."""
    import gamfit
    import pandas as pd

    outcome, data, terms = task
    frame = pd.DataFrame(data)
    frame["yes_no_traits"] = frame["yes_no"] * frame["traits"]
    try:
        model, rows = gamfit.fit(frame, "y ~ " + " + ".join(terms), weights="count"), []
    except gamfit.errors.ConvergenceError:
        return []
    for name in KNOBS:
        effect = model.partial_dependence(term(name), n_points=CURVE_POINTS)
        rows += [{"outcome": outcome, "knob": name, "at": math.exp(at) if name in LOGARITHMIC else float(at), "effect": float(fit), "se": float(se)}
                 for at, fit, se in zip(effect.x, effect.fit, effect.se)]
    return rows


def write_map(folder: Path, workers: int) -> None:
    rows = read_table(folder / "fits.tsv", FITS)
    main, pairs = tuple(map(term, KNOBS)), list(combinations(KNOBS, 2))
    first_time = {outcome: [study for study in studies(rows, outcome) if study["seed"] == study["point"]] for outcome in OUTCOMES}
    number = tuple(term(name) for name in KNOBS if name not in ("people", "heritability", "records", "causal"))
    tasks = [(outcome, terms, terms == main) for outcome in OUTCOMES for terms in (main, (*number, f"s(signal, k={CURVE})"), number, *((*main, together(*pair)) for pair in pairs))]
    with ProcessPoolExecutor(workers) as pool:
        found = list(pool.map(left_out_errors, [(first_time[outcome], terms, shuffled) for outcome, terms, shuffled in tasks]))
        drawn = [row for rows in pool.map(curves, [(outcome, first_time[outcome], main) for outcome in OUTCOMES]) for row in rows]
    table = []
    for outcome in OUTCOMES:
        mine = [errors for (name, _terms, _shuffled), errors in zip(tasks, found) if name == outcome]
        data, base = first_time[outcome], mine[0]["none"]
        weight = sum(study["count"] for study in data)
        middle = sum(study["count"] * study["y"] for study in data) / weight
        spread = sum(study["count"] * (study["y"] - middle) ** 2 for study in data) / weight

        def add(what: str, worse: Mapping[int, float], better: Mapping[int, float]) -> None:
            gaps = [(worse[fold] - better[fold]) / spread for fold in worse.keys() & better.keys()]
            row = {"outcome": outcome, "what": what, "studies": len(data), "folds": len(gaps)}
            if len(gaps) > 1:
                mean, se = fmean(gaps), stdev(gaps) / math.sqrt(len(gaps))
                row |= {"share": mean, "se": se, "matters": "yes" if mean >= MATTERS and mean > 2 * se else "no"}
            table.append(row)

        add("all knobs, each by its own curve", dict.fromkeys(base, spread), base)
        by_chance, repeats = chance(rows, outcome)
        table.append({"outcome": outcome, "what": "chance", "share": by_chance / spread, "studies": repeats})
        for name in KNOBS:
            add(name, mine[0][name], base)
        add("people, heritability, records and causal share, each by its own curve", mine[2]["none"], base)
        add("people x heritability / causal records in their place", mine[2]["none"], mine[1]["none"])
        for pair, errors in zip(pairs, mine[3:]):
            add(" with ".join(pair), base, errors["none"])
    (folder / "knobs.tsv").write_text(table_text(("outcome", "what", "share", "se", "matters", "studies", "folds"), table), encoding="utf-8")
    (folder / "curves.tsv").write_text(table_text(("outcome", "knob", "at", "effect", "se"), drawn), encoding="utf-8")


def curve_at(curve: list[Row], name: str, value: float) -> tuple[float, float]:
    """A knob's curve and its standard error at ``value``, on the line between the two nearest points."""
    places = [(math.log(float(row["at"])) if name in LOGARITHMIC else float(row["at"]), float(row["effect"]), float(row["se"])) for row in curve]
    after = min(max(1, sum(place[0] < value for place in places)), len(places) - 1)
    (left, effect, se), (right, next_effect, next_se) = places[after - 1 : after + 1]
    part = (value - left) / (right - left)
    return effect + part * (next_effect - effect), se + part * (next_se - se)


def causes(folder: Path) -> str:
    """For each knob moved alone in the same studies: the mean difference of each outcome between its upper and its lower
    quartile, and the difference the map's curve says."""
    moved, drawn, table = read_table(folder / "moved.tsv", FITS), read_table(folder / "curves.tsv", ("outcome", "knob", "at", "effect", "se")), []
    for name in KNOBS:
        rows = [row for row in moved if row["moved"] == name]
        for outcome in OUTCOMES if rows else ():
            pairs = defaultdict(list)
            for study in studies(rows, outcome, name):
                pairs[study["point"], study["seed"]].append(study)
            both = [sorted(pair, key=lambda study: study[name]) for pair in pairs.values() if len(pair) == 2]
            if len(both) < 2:
                continue
            gaps = [high["y"] - low["y"] for low, high in both]
            mean, se = fmean(gaps), stdev(gaps) / math.sqrt(len(gaps))
            row = {"outcome": outcome, "knob": name, "studies": len(gaps), "difference": mean, "se": se}
            if curve := [entry for entry in drawn if entry["outcome"] == outcome and entry["knob"] == name]:
                (low, low_se), (high, high_se) = (curve_at(curve, name, study[name]) for study in both[0])
                said, said_se = high - low, math.hypot(low_se, high_se)
                row |= {"map_says": said, "map_se": said_se, "cause": "yes" if abs(mean) > 2 * se and mean * said > 0 else "no", "agrees": "yes" if abs(mean - said) <= 2 * math.hypot(se, said_se) else "no"}
            table.append(row)
    return table_text(("outcome", "knob", "studies", "difference", "se", "map_says", "map_se", "cause", "agrees"), table)


def tables(folder: Path) -> dict[str, str]:
    """``summary.tsv``: each outcome's mean in the lowest, middle and highest third of each knob, with no model, and whether the best
    possible score's r2 is on average what its posterior expects; ``causes.tsv`` where studies were fitted again with a knob moved."""
    rows = read_table(folder / "fits.tsv", FITS)
    made, table = {"causes.tsv": causes(folder)} if (folder / "moved.tsv").exists() else {}, []
    for outcome in OUTCOMES if rows else ():
        data = [study for study in studies(rows, outcome) if study["seed"] == study["point"]]
        for name in KNOBS:
            ordered = sorted((study for study in data if name != "cases" or study["yes_no"]), key=lambda study: study[name])
            for third, label in enumerate(("lowest", "middle", "highest")):
                part = ordered[third * len(ordered) // 3 : (third + 1) * len(ordered) // 3]
                values = [study["y"] for study in part]
                if len(values) < 2:
                    continue
                low, high = (math.exp(part[at][name]) if name in LOGARITHMIC else part[at][name] for at in (0, -1))
                table.append({"outcome": outcome, "knob": name, "third": label, "from": low, "to": high, "studies": len(part), "mean": fmean(values), "se": stdev(values) / math.sqrt(len(values))})
    for label, wanted in (("measured traits", False), ("yes/no traits", True)):
        gaps = defaultdict(list)
        for row in rows:
            if row["best"] and row["best_expected"] and (float(row["cases"]) > 0) == wanted:
                gaps[row["point"], row["seed"]].append(float(row["best"]) - float(row["best_expected"]))
        if len(gaps) > 1:
            values = [fmean(gap) for gap in gaps.values()]
            table.append({"outcome": "best possible r2, found less expected", "third": label, "studies": len(values), "mean": fmean(values), "se": stdev(values) / math.sqrt(len(values))})
    return made | ({"summary.tsv": table_text(("outcome", "knob", "third", "from", "to", "studies", "mean", "se"), table)} if table else {})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    fits, drawn = commands.add_parser("fits"), commands.add_parser("map")
    for command in (fits, drawn):
        command.add_argument("folder", type=Path)
    fits.add_argument("runs", type=Path, nargs="+")
    drawn.add_argument("--workers", type=int, default=1)
    arguments = parser.parse_args()
    if arguments.command == "map":
        write_map(arguments.folder, arguments.workers)
        return
    from benchmarks import drivers, run, side_by_side  # ``map`` runs beside gamfit, without what the fits need

    lines = sorted((study for folder in arguments.runs for study in drivers.gathered(side_by_side.read(folder / run.LINES))), key=lambda study: (study["seed"] != study["point"], study["point"]))
    for name, chosen in (("fits.tsv", [study for study in lines if not study["moved"]]), ("moved.tsv", [study for study in lines if study["moved"]])):
        if chosen:
            (arguments.folder / name).write_text(table_text(FITS, (row for study in chosen for row in rows_of(study))), encoding="utf-8")


if __name__ == "__main__":
    main()
