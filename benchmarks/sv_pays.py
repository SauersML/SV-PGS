"""When does a structural variant (SV) pay, beyond people times the variance it explains? ``results/sv_pays`` has the answers.

One thing is changed at a time, on the same people, causal records, effects and noise: how well the SVs are read, how good a
neighbour each has, how many people of another ancestry train (``prior_study.altered`` and ``arms --train-group``), and how
many of the people are cases of a yes/no trait (``traits.SV_CASES``).

    python -m benchmarks.sv_pays predict --tags <sv_study_by_trait's --out> ... --mixes <the same> ... --cases <the same> ... --commit 1234abcd
    python -m benchmarks.sv_pays rows --cohort <cohort/chr22> ... --results <arms' --out for each> ... --tagging <tagging.npz>

``summarize`` makes ``verdicts.tsv`` from the two by the rules in the README.

``predict`` writes ``predicted.tsv`` before any fit. ``rows`` writes ``fits.tsv`` in the common form with the SVs' share of the
genetic variance (``sv_share``) and where the time went if the fit's ``log`` lies beside its result. ``held.tsv`` has how much of
the causal SVs' part of the trait the scores hold, by the SVs' strength (people times variance), pooled over traits and SVs.

The expectation for misread SVs. Let the other records predict an SV with squared correlation T, and its calls have q. If the
errors ignore the neighbours, the calls and the neighbours together leave (1 - q)(1 - T) / (1 - q T) of the SV's variance unknown,
where the neighbours alone leave 1 - T. So of what an SV adds,

    left(q, T) = q (1 - T) / (1 - q T)

stays with very many people. With fewer, the effect is learned from calls that carry q times the signal; ``learned`` is the
published share that a score learns at a given people times variance.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np

from benchmarks import profile_log
from benchmarks.prior_study import altered
from benchmarks.prior_study.arms import ALL, Cohort
from benchmarks.prior_study.sv_gain import FIT_COLUMNS, PREDICTED, VARIANTS, Trait, table
from benchmarks.summarize import CELL, read_table, table_text
from benchmarks.theory_score import jackknife, judge_gain

FOLDER = Path(__file__).parent / "results" / "sv_pays"
ABROAD = "AFR_admixed"
METHOD = "one_density"
READS = (0.95, 0.8, 0.5, 0.2)
MISSED = (0.8, 0.5)
TAGS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0)
HALF, STEEPNESS = 15.0, 1.5
"""``learned``: half of an SV's own part is learned at this people x variance share. Read off ``sv_gain``'s table by eye."""
TRAIT = ("scenario", "heritability", "seed", "trained", "people")
HELD = ("scenario", "heritability", "trained", "people", "variants", "method", "scored", "strength", "traits", "svs", "share", "held")
STRENGTHS = ((0.0, 5.0), (5.0, 30.0), (30.0, np.inf))
"""Hardly to be found, around the rule's limit, and above it."""
PREDICTED_COLUMNS = (*CELL, "measure", "what", "predicted", "commit")
PER_SHARE = "r2 per sv_share"
VERDICTS = ("question", "scenario", "heritability", "trained", "scored", "what", "traits", "converged", "measured", "se", "expected", "verdict")
WHERE = ("scenario", "heritability", "trained", "scored")
Fits = dict[int, dict[str, str]]
"""One method on one kind of variants, scored in one group: seed -> the fit's row."""


def learned(strength: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + (HALF / np.maximum(strength, 1e-9)) ** STEEPNESS)


def left(calls: float, neighbours: np.ndarray) -> np.ndarray:
    return calls * (1.0 - neighbours) / np.maximum(1.0 - calls * neighbours, 1e-12)


def gain_kept(svs: Sequence[dict[str, str]], calls: float) -> float:
    """The gain with calls of squared correlation ``calls`` over the gain with true genotypes, pooled over causal SVs."""
    strength, share, neighbours = (np.array([float(row[name]) for row in svs]) for name in ("strength", "share", "r2_trained"))
    neighbours = np.clip(neighbours, 0.0, 1.0)
    unseen = share * (1.0 - neighbours)
    return float((unseen * learned(calls * strength) * left(calls, neighbours)).sum() / (unseen * learned(strength)).sum())


def variants_of(measurement: str) -> str:
    return VARIANTS.get(measurement) or altered.described(measurement)


def named(measurement: str, method: str = METHOD) -> str:
    """As ``summary.tsv`` names a method on these variants."""
    variants = variants_of(measurement)
    return method if variants == "all" else f"{method}, {variants}"


def read_predictions(published: Path) -> Iterator[dict[str, object]]:
    """Misread SVs: the published gain with true genotypes, times what the errors leave of it."""
    cell = {"scenario": "sv_10_often", "heritability": "0.05", "trained": ALL, "people": 10_000, "scored": ALL}
    svs = [row for row in read_table(published / "svs.tsv", ("strength", "share", "r2_trained")) if all(row[name] == str(value) for name, value in cell.items())]
    gain = next(float(row["mean"]) for row in read_table(published / "summary.tsv", ("mean", "what"))
                if all(row[name] == str(value) for name, value in cell.items()) and (row["measure"], row["what"], row["fits"]) == (PER_SHARE, f"{METHOD} - {named('without_svs')}", "all"))
    for name in ("truth", *(f"misread_{calls:g}" for calls in READS), *(f"missed_{calls:g}" for calls in MISSED)):
        kept = 1.0 if name == "truth" else gain_kept(svs, altered.parsed(name)[1])
        yield {**cell, "measure": PER_SHARE, "what": f"{named(name)} - {named('without_svs')}", "predicted": gain * kept}


def calculated(folder: Path, method: str = METHOD) -> tuple[dict[str, object], dict[tuple[str, str], np.ndarray]]:
    """``sv_study_by_trait``'s numbers: what they are about, and (group, quantity) -> its value by trait."""
    rows = [row for row in read_table(folder / "predicted.tsv", ("prediction", "scored", "quantity", "value")) if row["prediction"].startswith("all neighbours") and row["method"] in ("", method)]
    values: dict[tuple[str, str], dict[int, float]] = {}
    for row in rows:
        values.setdefault((row["scored"], row["quantity"]), {})[int(row["seed"])] = float(row["value"])
    cases = f"_binary_{100.0 * float(rows[0]['cases']):g}" if rows[0].get("cases") else ""
    cell = {"scenario": f"sv_10_often{cases}", "heritability": f"{float(rows[0]['heritability']):g}", "trained": rows[0]["trained"], "people": rows[0]["people"]}
    return cell, {name: np.array([by_seed[seed] for seed in sorted(by_seed)]) for name, by_seed in values.items()}


def tag_predictions(folders: Sequence[Path]) -> Iterator[dict[str, object]]:
    """Each SV with a tag, at home and abroad: r2 less r2 with a tag that says nothing. The folders are named after the change."""
    r2 = {}
    for folder in folders:
        cell, values = calculated(folder)
        r2[folder.name] = {group: values[group, "r2_without_svs"] + values[group, "gain"] for group, quantity in values if quantity == "gain"}
    for name in (f"tagged_{number:g}" for number in TAGS[1:]):
        for group in ("EUR", ABROAD):
            yield {**cell, "scored": group, "measure": "r2", "what": f"{named(name)} - {named('tagged_0')}", "predicted": float((r2[name][group] - r2["tagged_0"][group]).mean())}


def mix_predictions(folders: Sequence[Path]) -> Iterator[dict[str, object]]:
    for folder in folders:
        cell, values = calculated(folder)
        for group in ("EUR", ABROAD):
            yield {**cell, "scored": group, "measure": PER_SHARE, "what": f"{METHOD} - {named('without_svs')}", "predicted": float(values[group, "gain"].sum() / values[group, "sv_share"].sum())}


def case_predictions(folders: Sequence[Path]) -> Iterator[dict[str, object]]:
    """The gain and r2 without SVs under one learned density and under the true prior, which the calculation calls ``full``."""
    for folder in folders:
        for method, prior in ((METHOD, METHOD), ("oracle", "full")):
            cell, values = calculated(folder, prior)
            without = named("without_svs", method)
            yield {**cell, "scored": ALL, "measure": PER_SHARE, "what": f"{method} - {without}", "predicted": float(values[ALL, "gain"].sum() / values[ALL, "sv_share"].sum())}
            yield {**cell, "scored": ALL, "measure": "r2", "what": without, "predicted": float(values[ALL, "r2_without_svs"].mean())}


def pooled(svs: Sequence[dict[str, object]]) -> Iterator[dict[str, object]]:
    """``held.tsv``: the SVs of all traits together, each with the weight of its part of the trait. One that nobody in the group carries has none."""
    for cell in dict.fromkeys(tuple(row[name] for name in HELD[:7]) for row in svs):
        for low, high in STRENGTHS:
            members = [row for row in svs if tuple(row[name] for name in HELD[:7]) == cell and low <= row["strength"] < high and row["share"] > 0]
            if not members:
                continue
            share = np.array([row["share"] for row in members])
            yield {**dict(zip(HELD, cell)), "strength": f"{low:g} to {high:g}" if np.isfinite(high) else f"above {low:g}", "traits": len({row["seed"] for row in members}), "svs": len(members),
                   "share": share.sum(), "held": (share * [row["held"] for row in members]).sum() / share.sum()}


def rows(root: Path, results: Path, tagging: dict[str, np.ndarray]) -> tuple[list[list], list[dict[str, object]]]:
    """The fits' rows for the groups the questions are about, and the causal SVs' rows."""
    found: dict[tuple[str, int], list[tuple[dict, Path]]] = {}
    for path in sorted(results.glob("*/*/result.json")):
        record = json.loads(path.read_text())
        found.setdefault((record["train_group"], record["train_count"]), []).append((record, path.parent))
    fits, svs = [], []
    for (trained, people), members in sorted(found.items()):
        cohort, home = Cohort.open(root, "truth", people, trained), trained.partition("+")[0]
        for name in sorted({record["scenario"] for record, _folder in members}):
            trait = Trait(cohort, tagging["row"], tagging[PREDICTED[home]], tagging[PREDICTED[ALL]], home, name)
            trait.key[3] = trained
            for record, folder in (member for member in members if member[0]["scenario"] == name):
                variants = variants_of(record["measurement"])
                spent = profile_log.row((folder / "log").read_text()) if (folder / "log").exists() else {}
                fits += [[*values, *(spent.get(name) for name in profile_log.ROW)] for values in trait.fit_rows({**record, "measurement": "truth"}, folder, variants)
                         if values[FIT_COLUMNS.index("scored")] in (ALL, "EUR", ABROAD)]
                if record.get("failed") or variants == "without SVs" or "+" in trained:
                    continue
                held = trait.recovered(folder, whole=True)
                svs += [{**dict(zip(TRAIT, trait.key)), "variants": variants, "method": record["arm"], "scored": scored, "strength": float(strength), "share": float(share), "held": float(part)}
                        for (scored, _row, _kind, _frequency, strength, share, _tagged, _tagged_all), part in zip(trait.svs, held) if scored in (home, ABROAD)]
    return fits, svs



def share_gained(r2: Sequence[np.ndarray], share: Sequence[np.ndarray]) -> float:
    """The gain of the first fits over the second per share of the genetic variance in SVs."""
    return float((r2[0] - r2[1]).sum() / share[0].sum())


def less(r2: Sequence[np.ndarray], share: Sequence[np.ndarray]) -> float:
    """The gain per share of the first two fits less that of the next two."""
    return share_gained(r2, share) - share_gained(r2[2:], share[2:])


def verdicts(fits: Sequence[dict[str, str]], predicted: Sequence[dict[str, str]]) -> Iterator[dict[str, object]]:
    """Each expectation beside what the fits gave on the traits that have all of its fits, with the README's verdict."""
    members: dict[tuple[str, ...], Fits] = {}
    for row in fits:
        members.setdefault(tuple(row[name] for name in (*WHERE, "method", "variants")), {})[int(row["seed"])] = row
    expected = {tuple(row[name] for name in (*WHERE, "measure", "what")): float(row["predicted"]) for row in predicted}
    measured_trait = "sv_10_often"

    def found(cell: tuple[str, ...], compared: Sequence[tuple[str, ...]], statistic: Callable[..., float]) -> dict[str, object] | None:
        """``compared`` names each fit by its method, what was done to its variants and who trained, if not the cell's people."""
        chosen = [members.get((*cell[:2], *(others or cell[2:3]), cell[3], method, variants_of(change)), {}) for method, change, *others in compared]
        seeds = sorted(set.intersection(*map(set, chosen)))
        if len(seeds) < 2:
            return None
        r2, share = ([np.array([float(one[seed][name]) for seed in seeds]) for one in chosen] for name in ("r2", "sv_share"))
        value, error = jackknife(lambda stay: statistic([one[stay] for one in r2], [one[stay] for one in share]), len(seeds))
        settled = sum(one[seed]["converged"] != "no" for one in chosen for seed in seeds)
        return {**dict(zip(WHERE, cell)), "traits": len(seeds), "converged": f"{settled} of {len(seeds) * len(chosen)}", "measured": value, "se": error}

    def gain(change: str, method: str = METHOD) -> str:
        return f"{named(change, method)} - {named('without_svs', method)}"

    everyone = (measured_trait, "0.05", ALL, ALL)
    for change in (*(f"misread_{calls:g}" for calls in READS), *(f"missed_{calls:g}" for calls in MISSED)):
        if row := found(everyone, [(METHOD, change), (METHOD, "without_svs"), (METHOD, "truth")], lambda r2, _share: float((r2[0] - r2[1]).sum() / (r2[2] - r2[1]).sum())):
            kept = expected[*everyone, PER_SHARE, gain(change)] / expected[*everyone, PER_SHARE, gain("truth")]
            yield {**row, "question": 1, "what": f"part of the gain left, {variants_of(change)}", "expected": kept, "verdict": judge_gain(row["measured"] - kept, row["se"], 0.1, 0.2)}
    for calls in MISSED:
        if row := found(everyone, [(METHOD, f"misread_{calls:g}"), (METHOD, f"missed_{calls:g}")], share_gained):
            same = abs(row["measured"]) < max(0.05, 2.0 * row["se"])
            yield {**row, "question": 1, "what": f"gain per share, misread less missed to r2 {calls:g}", "expected": 0.0, "verdict": "right" if same else "wrong"}
    for change in (f"tagged_{number:g}" for number in TAGS[1:]):
        for group in ("EUR", ABROAD):
            cell = (measured_trait, "0.05", "EUR", group)
            if row := found(cell, [(METHOD, change), (METHOD, "tagged_0")], lambda r2, _share: float((r2[0] - r2[1]).mean())):
                value = expected[*cell, "r2", f"{named(change)} - {named('tagged_0')}"]
                right = abs(row["measured"] - value) <= max(0.01, 2.0 * row["se"])
                yield {**row, "question": 2, "what": f"change in r2, {variants_of(change)}", "expected": value, "verdict": "right" if right else "wrong"}
    for trained in sorted({key[2] for key in members if key[2].startswith("EUR")}, key=lambda name: int(name.partition(":")[2] or 0)):
        for group in ("EUR", ABROAD):
            cell = (measured_trait, "0.05", trained, group)
            if row := found(cell, [(METHOD, "truth"), (METHOD, "without_svs")], share_gained):
                value = expected[*cell, PER_SHARE, gain("truth")]
                yield {**row, "question": 3, "what": "gain per share", "expected": value, "verdict": judge_gain(row["measured"] - value, row["se"]) if group == ABROAD else ""}
            fits_compared = [(METHOD, "truth"), (METHOD, "without_svs"), (METHOD, "truth", "EUR"), (METHOD, "without_svs", "EUR")]
            if trained != "EUR" and (row := found(cell, fits_compared, less)):
                value = expected[*cell, PER_SHARE, gain("truth")] - expected[measured_trait, "0.05", "EUR", group, PER_SHARE, gain("truth")]
                yield {**row, "question": 3, "what": "gain per share, less that without others in training", "expected": value}
    shortfall = {}
    for scenario in sorted({key[0] for key in members if key[4] == "oracle"}, key=lambda name: (name != measured_trait, -float(name.rpartition("_")[2]) if name != measured_trait else 0.0)):
        cell = (scenario, "0.2", ALL, ALL)
        for method in ("oracle", METHOD):
            if row := found(cell, [(method, "truth"), (method, "without_svs")], share_gained):
                value = expected[*cell, PER_SHARE, gain("truth", method)]
                yield {**row, "question": 4, "what": f"gain per share, {method}", "expected": value, "verdict": judge_gain(row["measured"] - value, row["se"]) if method == "oracle" else ""}
        if row := found(cell, [(METHOD, "truth"), (METHOD, "without_svs"), ("oracle", "truth"), ("oracle", "without_svs")], less):
            shortfall[scenario] = row["measured"]
            shown = row["measured"] < -2.0 * row["se"] and row["measured"] < shortfall.get(measured_trait, -np.inf)
            yield {**row, "question": 4, "what": "gain per share, learned less true prior", "verdict": "" if scenario == measured_trait else "shown" if shown else "not shown"}


def tables(folder: Path) -> dict[str, str]:
    """``verdicts.tsv``, for ``summarize``, once there are fits."""
    if not (folder / "fits.tsv").exists():
        return {}
    fits = read_table(folder / "fits.tsv", ("seed", "variants", "method", "scored", "r2", "converged", "sv_share"))
    return {"verdicts.tsv": table_text(VERDICTS, verdicts(fits, read_table(folder / "predicted.tsv", PREDICTED_COLUMNS)))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict")
    predict.add_argument("--published", type=Path, default=FOLDER.parent / "sv_gain")
    predict.add_argument("--tags", type=Path, nargs="+", required=True)
    predict.add_argument("--mixes", type=Path, nargs="+", required=True)
    predict.add_argument("--cases", type=Path, nargs="+", required=True)
    predict.add_argument("--commit", required=True)
    write = commands.add_parser("rows")
    for name in ("cohort", "results"):
        write.add_argument(f"--{name}", type=Path, nargs="+", required=True)
    write.add_argument("--tagging", type=Path, required=True)
    for command in (predict, write):
        command.add_argument("--out", type=Path, default=FOLDER)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "predict":
        expected = [*read_predictions(args.published), *tag_predictions(args.tags), *mix_predictions(args.mixes), *case_predictions(args.cases)]
        (args.out / "predicted.tsv").write_text(table_text(PREDICTED_COLUMNS, ({**row, "commit": args.commit} for row in expected)))
        return
    tagging = dict(np.load(args.tagging))
    made = [rows(cohort, results, tagging) for cohort, results in zip(args.cohort, args.results, strict=True)]
    fits, svs = ([row for part in made for row in part[which]] for which in (0, 1))
    (args.out / "fits.tsv").write_text(table((*FIT_COLUMNS, *profile_log.ROW), fits))
    (args.out / "held.tsv").write_text(table_text(HELD, pooled(svs)))


if __name__ == "__main__":
    main()
