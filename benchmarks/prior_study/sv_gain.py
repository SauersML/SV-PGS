"""What structural variants add to a score, from the fits of ``arms`` with and without them.

    python -m benchmarks.prior_study.sv_gain --cohort <cohort> --results <arms' --out> --tagging <tagging.npz> --out benchmarks/results/sv_gain

The same people, traits and noise are fitted with the SVs and without them, under the default prior (``full``), one density
for all records (``one_density``) and the true prior (``oracle``). Written is what came out of each fit, nothing averaged:

- ``fits.tsv``: a row per fit and group of held-out people that is scored, all of them or one ancestry group. ``variants`` is
  ``arms``' ``--measurement``: ``all`` for ``truth``, ``without SVs`` for ``without_svs``. ``r2`` and ``slope`` are against the true
  genetic value, of a yes/no trait in log odds, as its scores are. ``error`` is the variance of the score's error over that of
  the genetic value: r2 forgives a wrong scale, the error doesn't. ``sv_share`` is the SVs' share of the genetic variance in the
  scored people, ``sv_share_beyond_snps`` the part of it that the other records don't predict, ``strength_per_causal`` people x variance per causal record in the training group,
  the scale on which studies of different sizes compare. ``weights``, ``weights_tried`` and ``weights_in_use``: how many penalty weights
  the learned prior has, how many of them the search was ever free to move, and how many ended below infinity. ``note`` names those
  it never tried. With no annotation's weight tried, the prior is the one without annotations.
- ``svs.tsv``: a row per causal SV and scored group, without ``--tagging`` only in the training group: its frequency and its share of the
  genetic variance there, and what the other records predict of it there, by weights learned in the training group (``r2_trained``) and in all groups
  (``r2_all``). It is below 0 where the training group's weights mislead. ``strength`` is people x h2 of the SV (of a yes/no
  trait: h2 of the liability, and as many people with a measured one as tell the same, ``traits.information``),
  ``close_records`` how many other records have r2 above .9 with it in the training group. ``recovered ...`` is how much of what
  only the SV carries each fit holds. The other records predict its dosage d as d'. With b its effect, g = b (d - d') is out of
  their reach. A score whose error is e holds 1 - cov(g, e) / var(g) of it: 0 without the SVs, 1 with a perfect score. That
  needs the LD the prediction was learned in: outside the training group it isn't 0 without the SVs either.

``tables`` makes three more files from these two alone:

- ``recovered.tsv``: the recovered part by kind, frequency, R2 from the other records and strength, in the training
  group: groups of SVs pooled, with a jackknife error over the seeds.
- ``groups.tsv``: the gain in r2 per share of the genetic variance in SVs, in each scored group less in the training group,
  on the same traits, with a jackknife error over the seeds.
- ``learned.tsv``: does what a fit learned of an SV's own effect hold in every group? Of what the other records' weights from the
  training group leave of the SVs, the fit without them holds a (``recovered_without``) and the fit with them r
  (``recovered_with``). ``learned_share`` is 1 - (1 - r) / (1 - a). Those weights cancel in it, and if learning happens once,
  in the training group, it is the same number wherever the score is used. Only SVs above ``COMMON`` in both groups count.
  ``forecast_per_share`` is the fall of the squared error per SV share that the training group alone would foretell:
  its learned share by class of ``r2_trained``, times what the training group's weights leave of each SV in the scored group.
  ``error_per_share`` is that fall as measured. ``uncarried_share`` is the part of the SVs' variance in SVs that nobody in the
  training group carries, and ``recovered_uncarried`` what the fit with SVs holds of them.

``tagging.npz`` is ``tagging``'s: the SVs' rows in the cohort (``row``) and their dosages predicted from the other records
in the held-out people, learned in others (``predicted``, or in Europeans only ``predicted_european``; [SVs, people]). Without
it the columns that need it stay empty, and ``recovered.tsv`` and ``learned.tsv`` aren't made.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable, Iterable, Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np

from benchmarks.prior_study.arms import ALL, Cohort, cases_of, truth_of
from benchmarks.prior_study.traits import information

ARMS = "full", "one_density", "oracle"
VARIANTS = {"truth": "all", "without_svs": "without SVs"}
FITS = tuple((arm, variants) for arm in ARMS for variants in VARIANTS.values())
PREDICTED = {ALL: "predicted", "EUR": "predicted_european"}
"""The training group's predictions of the SVs."""
GROUPS = {
    "r2_from_snps": (0.2, 0.5, 0.8), "minor_allele_frequency": (0.01, 0.05),
    "strength": (1.0, 3.0, 10.0, 30.0, 100.0), "strength_beyond_snps": (1.0, 3.0, 10.0, 30.0, 100.0),
}
"""The edges of the groups of SVs in ``recovered.tsv``. An SV's strength, whole or beyond the other records, is also crossed
with ``r2_from_snps``: at one strength, do its neighbours help to measure an SV or hide which one is causal?"""
TRAIT = "scenario", "heritability", "seed", "trained", "people"
WEIGHTS = "weights", "weights_tried", "weights_in_use"
FIT_COLUMNS = (
    *TRAIT, "records", "variants", "method", "scored", "r2", "slope", "converged", "seconds", "peak_gb", "cores", "commit", "tool", "python", "processor", "note",
    "error", "causal_svs", "sv_share", "sv_share_beyond_snps", "strength_per_causal", *WEIGHTS,
)
SV_COLUMNS = (
    *TRAIT, "scored", "record", "kind", "frequency", "strength", "share", "r2_trained", "r2_all", "close_records", *(f"recovered {arm}, {variants}" for arm, variants in FITS),
)
CELL = "scenario", "heritability", "trained", "people"
RECOVERED_COLUMNS = *CELL, "method", "variants", "group", "value", "svs", "recovered", "se"
GROUPS_COLUMNS = *CELL, "method", "scored", "traits", "gain_per_sv_share", "se", "less_training_group", "less_training_group_se"
LEARNED_COLUMNS = (
    *CELL, "method", "scored", "traits", "svs", "recovered_without", "recovered_with", "learned_share", "se", "less_training_group", "less_training_group_se",
    "forecast_per_share", "error_per_share", "error_per_share_se", "uncarried_share", "recovered_uncarried", "recovered_uncarried_se",
)
COMMON = 0.001
"""The frequency of the rarer allele from which an SV counts in ``learned_share``: below it a group holds too few carriers to measure on."""
Rows = list[dict[str, str]]


def table(columns: Iterable[str], rows: Iterable[Iterable]) -> str:
    """Tab-separated lines; what isn't known, or isn't a number, is empty."""
    def cell(value: object) -> str:
        return ("" if np.isnan(value) else f"{value:.5g}") if isinstance(value, float) else "" if value is None else str(value)

    return "".join("\t".join(map(cell, row)) + "\n" for row in (columns, *rows))


def weight_counts(record: dict) -> tuple[int, int, int] | tuple[None, None, None]:
    """``WEIGHTS`` of a fit, unknown for a prior that isn't learned and for a fit that has none."""
    weights, untried = record.get("weights"), record.get("untried")
    if weights is None or untried is None:
        return None, None, None
    return len(weights), len(weights) - len(untried), sum(weight is not None for weight in weights.values())


def read(path: Path) -> Rows:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def jackknife(statistic: Callable[[np.ndarray], float], seed: np.ndarray) -> tuple[float, float]:
    """``statistic`` of every row, with its error from leaving out one seed's rows at a time; it takes which rows are kept."""
    seeds = np.unique(seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        left_out = np.array([statistic(seed != one) for one in seeds]) if seeds.size > 1 else np.full(1, np.nan)
        return float(statistic(np.ones(seed.size, dtype=bool))), float(np.sqrt((seeds.size - 1) * np.mean(np.square(left_out - left_out.mean()))))


def pooled_ratio(above: np.ndarray, below: np.ndarray, seed: np.ndarray) -> tuple[float, float]:
    """Sum of ``above`` over sum of ``below``; not a number where ``below`` is 0."""
    return jackknife(lambda kept: above[kept].sum() / below[kept].sum(), seed)


def held_out_groups(cohort: Cohort) -> dict[str, np.ndarray]:
    """Which held-out people are scored: all, then each ancestry group."""
    samples = np.load(cohort.root / "samples.npz")
    group = samples["group"][cohort.test]
    return {ALL: np.ones(group.size, dtype=bool), **{str(name): group == index for index, name in enumerate(samples["group_names"])}}


def close_records(cohort: Cohort, rows: np.ndarray, held: np.ndarray) -> np.ndarray:
    """How many other records have r2 above .9 with each of ``rows`` in the held-out people ``held``, beyond the covariates."""
    people, basis = cohort.test[held], np.linalg.qr(cohort.covariates[cohort.test][held])[0]

    def standardized(records: np.ndarray) -> np.ndarray:
        values = cohort.dosages(records, people).astype(np.float64)
        varies = np.ptp(values, axis=1) > 0
        values -= (values @ basis) @ basis.T
        return values * varies[:, None] / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), np.finfo(np.float64).tiny)

    own, close = standardized(rows), np.zeros(rows.size, dtype=np.int64)
    for first in range(0, len(cohort.codes), 1000):
        records = np.arange(first, min(first + 1000, len(cohort.codes)))
        close += ((np.square(standardized(records) @ own.T) > 0.9) & (records[:, None] != rows)).sum(axis=0)
    return close


class Trait:
    """One trait in the held-out people: what its causal SVs carry, what the other records predict of them, and what a fit holds.

    ``svs`` has a row per scored group and causal SV, ``SV_COLUMNS`` from ``scored`` to ``r2_all``."""

    def __init__(self, cohort: Cohort, rows: np.ndarray, predicted: np.ndarray | None, predicted_all: np.ndarray | None, group: str, name: str):
        case, seed = name.rsplit("_s", 1)
        self.key = [*case.rsplit("_h", 1), int(seed), group, cohort.training.size]
        truth, self.covariates, cases = truth_of(cohort.root / "study" / name), cohort.covariates[cohort.test], cases_of(self.key[0])
        self.genetic_value = truth["genetic_value"][cohort.test]
        _shared, causal, place = np.intersect1d(truth["causal"], rows, assume_unique=True, return_indices=True)
        dosages, effects, people = cohort.dosages(rows[place], cohort.test).T.astype(np.float64), truth["per_allele"][causal], cohort.training.size * (information(cases) if cases else 1) / truth["unit"] ** 2
        self.svs, self.groups, self.carried = [], {}, {}
        for scored, held in held_out_groups(cohort).items():
            values = [self.beyond(dosages[held], held) * effects]
            values += [np.full_like(values[0], np.nan) if known is None else self.beyond((dosages - known[place].T)[held], held) * effects for known in (predicted, predicted_all)]
            whole, unseen, unseen_all = (np.square(part).mean(axis=0) for part in values)
            genetic = self.beyond(self.genetic_value[held], held).var()
            self.carried[scored] = values[0]
            self.groups[scored] = held, values[1], genetic, [place.size, float(whole.sum() / genetic), float(unseen.sum() / genetic)]
            with np.errstate(divide="ignore", invalid="ignore"):  # an SV can be absent from a group
                columns = dosages[held].mean(axis=0) / 2.0, people * whole, whole / genetic, 1.0 - unseen / whole, 1.0 - unseen_all / whole
            self.svs += [[scored, int(row), str(cohort.table["class_names"][row]), *map(float, values)] for row, *values in zip(rows[place], *columns)]
        self.strength_per_causal = float(people * self.groups[group][2] / truth["causal"].size)

    def beyond(self, values: np.ndarray, held: np.ndarray) -> np.ndarray:
        covariates = self.covariates[held]
        return values - covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0]

    def error(self, folder: Path) -> np.ndarray:
        scores = folder / "scores.npy"
        return self.genetic_value - (np.load(scores) if scores.exists() else 0.0)

    def fit_rows(self, record: dict, folder: Path, variants: str | None = None) -> Iterator[list]:
        """A fit's rows of ``fits.tsv``; ``variants`` names them where ``VARIANTS`` doesn't."""
        error, failed, untried = self.error(folder), bool(record.get("failed")), record.get("untried")
        note = "ended without a score" if failed else f"never tried: {', '.join(untried)}" if untried else None
        for scored, (held, _unseen, genetic, sizes) in self.groups.items():
            judged = {} if failed else record if scored == ALL else record["ancestry"][scored]
            yield [
                *self.key, record["records"], variants or VARIANTS[record["measurement"]], record["arm"], scored, judged.get("r2"), judged.get("slope"), "yes" if record["converged"] else "no",
                float(record["fit_seconds"]), float(record["peak_rss_gb"]), record["cores"], record.get("commit"), None, record.get("python"), record.get("processor"),
                note if failed or scored == ALL else None, None if failed else float(self.beyond(error[held], held).var() / genetic), *sizes, self.strength_per_causal, *weight_counts(record),
            ]

    def recovered(self, folder: Path, whole: bool = False) -> np.ndarray:
        """The recovered part of each SV in each scored group, in the order of ``svs``; with ``whole``, how much of all that the
        SV carries the score holds, through the SV itself or its neighbours."""
        error = self.error(folder)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.concatenate([1.0 - part.T @ error[held] / np.square(part).sum(axis=0) for held, part in ((held, self.carried[scored] if whole else unseen) for scored, (held, unseen, *_rest) in self.groups.items())])


def write_fits(root: Path, results: Path, tagging: dict[str, np.ndarray], out: Path) -> None:
    rows = tagging["row"] if tagging else np.flatnonzero(np.load(root / "variants.npz")["cls"] == 3)
    found: dict[tuple[str, int], list[tuple[dict, Path]]] = {}
    for path in sorted(results.glob("*/*/result.json")):
        record = json.loads(path.read_text())
        found.setdefault((record["train_group"], record["train_count"]), []).append((record, path.parent))
    fits, svs = [], []
    for (group, people), members in sorted(found.items()):
        cohort = Cohort.open(root, "truth", people, group)
        traits = {name: Trait(cohort, rows, tagging.get(PREDICTED[group]), tagging.get(PREDICTED[ALL]), group, name) for name in sorted({record["scenario"] for record, _folder in members})}
        close = dict(zip(rows.tolist(), close_records(cohort, rows, held_out_groups(cohort)[group]).tolist()))
        recovered = {name: {fit: np.full(len(trait.svs), np.nan) for fit in FITS} for name, trait in traits.items()}
        for record, folder in members:
            fits += traits[record["scenario"]].fit_rows(record, folder)
            if record.get("failed"):
                continue
            recovered[record["scenario"]][record["arm"], VARIANTS[record["measurement"]]] = traits[record["scenario"]].recovered(folder)
        for name, trait in traits.items():
            svs += [[*trait.key, *row, close[row[1]], *map(float, held)] for row, *held in zip(trait.svs, *recovered[name].values()) if tagging or row[0] == group]
    out.mkdir(parents=True, exist_ok=True)
    (out / "fits.tsv").write_text(table(FIT_COLUMNS, fits))
    (out / "svs.tsv").write_text(table(SV_COLUMNS, svs))


def group_rows(fits: Rows) -> Iterator[list]:
    cells: dict[tuple, dict[str, dict[str, dict[int, tuple[float, float]]]]] = {}
    for row in fits:
        if row["r2"]:
            cell = cells.setdefault((*(row[name] for name in CELL), row["method"]), {}).setdefault(row["scored"], {}).setdefault(row["variants"], {})
            cell[int(row["seed"])] = float(row["r2"]), float(row["sv_share"])
    for cell, groups in cells.items():
        seeds = np.array(sorted(set.intersection(*(set(groups[ALL].get(variants, {})) for variants in VARIANTS.values()))))
        if not seeds.size:
            continue
        # [scored group][gain or share, trait]
        parts = {scored: np.array([(fits["all"][seed][0] - fits["without SVs"][seed][0], fits["all"][seed][1]) for seed in seeds]).T for scored, fits in groups.items()}
        gain, share = parts[cell[CELL.index("trained")]]
        for scored, (gain_there, share_there) in parts.items():
            less = jackknife(lambda kept: gain_there[kept].sum() / share_there[kept].sum() - gain[kept].sum() / share[kept].sum(), seeds)
            yield [*cell, scored, seeds.size, *pooled_ratio(gain_there, share_there, seeds), *less]


def recovered_rows(svs: Rows) -> Iterator[list]:
    cells: dict[tuple, Rows] = {}
    for row in svs:
        if row["scored"] == row["trained"]:
            cells.setdefault(tuple(row[name] for name in CELL), []).append(row)
    for cell, rows in cells.items():
        value = {name: np.array([float(row[name] or "nan") for row in rows]) for name in SV_COLUMNS if name not in ("scenario", "trained", "scored", "kind")}
        value["minor_allele_frequency"], value["r2_from_snps"] = np.minimum(value["frequency"], 1.0 - value["frequency"]), value["r2_trained"]
        weight = value["strength_beyond_snps"] = value["strength"] * (1.0 - value["r2_trained"])
        groups = {"all": np.full(len(rows), "all"), "kind": np.array([row["kind"] for row in rows])}
        for name, edges in GROUPS.items():
            labels = [f"below {edges[0]:g}", *(f"{low:g} to {high:g}" for low, high in pairwise(edges)), f"{edges[-1]:g} and above"]
            groups[name] = np.array(labels)[np.searchsorted(edges, value[name], side="right")]
        for strength in ("strength", "strength_beyond_snps"):
            groups[f"{strength}, r2_from_snps"] = np.array([", ".join(pair) for pair in zip(groups[strength], groups["r2_from_snps"])])
        order = np.lexsort((value["r2_from_snps"], value["strength"]))
        for arm, variants in FITS:
            part = value[f"recovered {arm}, {variants}"]
            for name, labels in groups.items():
                for label in dict.fromkeys(labels[np.argsort(value[name], kind="stable") if name in GROUPS else order]):
                    members = (labels == label) & np.isfinite(part)  # a seed without this fit has no number
                    if members.any():
                        yield [*cell, arm, variants, name, label, int(members.sum()), *pooled_ratio((weight * part)[members], weight[members], value["seed"][members])]


def learned_rows(svs: Rows, fits: Rows) -> Iterator[list]:
    errors = {(*(row[name] for name in (*CELL, "method", "seed", "scored", "variants")),): (float(row["error"]), float(row["sv_share"])) for row in fits if row["error"]}
    at_home = {(*(row[name] for name in (*TRAIT, "record")),): row for row in svs if row["scored"] == row["trained"]}
    cells: dict[tuple, Rows] = {}
    for row in svs:
        cells.setdefault(tuple(row[name] for name in CELL), []).append(row)
    for cell, every_row in cells.items():
        trained, edges = cell[CELL.index("trained")], GROUPS["r2_from_snps"]
        for arm in ARMS:
            fitted = {row["seed"] for row in every_row if all((*cell, arm, row["seed"], trained, variants) in errors for variants in VARIANTS.values())}
            rows = [row for row in every_row if row["seed"] in fitted]
            if not rows:
                continue
            home = [at_home[(*(row[name] for name in (*TRAIT, "record")),)] for row in rows]
            seed, scored = np.array([int(row["seed"]) for row in rows]), np.array([row["scored"] for row in rows])
            share, r2, frequency, without, with_svs = (np.array([float(row[name] or "nan") for row in rows]) for name in (
                "share", "r2_trained", "frequency", f"recovered {arm}, without SVs", f"recovered {arm}, all"))
            r2_home, frequency_home = (np.array([float(row[name] or "nan") for row in home]) for name in ("r2_trained", "frequency"))
            weight, carried = share * (1.0 - r2), (frequency_home > 0.0) & (frequency_home < 1.0)
            if not np.isfinite(weight).any():
                continue
            measured = np.isfinite(weight + without + with_svs)
            common = measured & (np.minimum(frequency, 1.0 - frequency) >= COMMON) & (np.minimum(frequency_home, 1.0 - frequency_home) >= COMMON)
            missed_without, missed_with = weight * (1.0 - without), weight * (1.0 - with_svs)

            def learned(members: np.ndarray) -> float:
                return 1.0 - missed_with[members].sum() / missed_without[members].sum()

            kind = np.searchsorted(edges, r2_home, side="right")
            with np.errstate(divide="ignore", invalid="ignore"):
                by_kind = np.array([learned(common & (scored == trained) & (kind == one)) for one in range(len(edges) + 1)])
            for group in dict.fromkeys(scored):
                here = scored == group
                members, uncarried = here & common, here & measured & ~carried
                foretold = here & carried & np.isfinite(weight + r2_home)
                pairs = np.array([[errors[(*cell, arm, one, group, variants)] for variants in ("without SVs", "all")] for one in sorted(fitted, key=int)])
                yield [
                    *cell, arm, group, len(fitted), int(members.sum()),
                    *(pooled_ratio((weight * part)[members], weight[members], seed[members])[0] for part in (without, with_svs)),
                    *jackknife(lambda kept: learned(members & kept), seed),
                    *jackknife(lambda kept: learned(members & kept) - learned(common & (scored == trained) & kept), seed),
                    float((weight[foretold] * by_kind[kind[foretold]]).sum() / np.nansum(share[here])),
                    *pooled_ratio(pairs[:, 0, 0] - pairs[:, 1, 0], pairs[:, 1, 1], np.arange(len(pairs))),
                    float(share[uncarried].sum() / np.nansum(share[here])),
                    *pooled_ratio((weight * with_svs)[uncarried], weight[uncarried], seed[uncarried]),
                ]


def tables(folder: Path) -> dict[str, str]:
    """What this experiment has beside the paired summary, from the two files in its folder; a table without a row isn't made."""
    made = {
        "learned.tsv": table(LEARNED_COLUMNS, learned_rows(read(folder / "svs.tsv"), read(folder / "fits.tsv"))),
        "recovered.tsv": table(RECOVERED_COLUMNS, recovered_rows(read(folder / "svs.tsv"))),
        "groups.tsv": table(GROUPS_COLUMNS, group_rows(read(folder / "fits.tsv"))),
    }
    return {name: text for name, text in made.items() if text.count("\n") > 1}


def strength_table(folder: Path) -> str:
    """The recovered part by strength as a table in Markdown: one density, 10% of the SVs causal, trained on all groups."""
    chosen = {"scenario": "sv_10_often", "trained": ALL, "method": "one_density", "variants": "all", "group": "strength"}
    rows = [row for row in recovered_rows(read(folder / "svs.tsv")) if chosen.items() <= dict(zip(RECOVERED_COLUMNS, row)).items()]
    lines = ["| People x share of the trait's variance | SVs | Recovered (standard error) |", "|---|---|---|"]
    return "\n".join([*lines, *(f"| {value} | {count} | {part:.2f} ({error:.2f}) |" for *_cell, value, count, part, error in rows)]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("cohort", "results", "tagging", "out"):
        parser.add_argument(f"--{name}", type=Path, required=name != "tagging")
    args = parser.parse_args()
    write_fits(args.cohort, args.results, dict(np.load(args.tagging)) if args.tagging else {}, args.out)
    for name, text in tables(args.out).items():
        (args.out / name).write_text(text)


if __name__ == "__main__":
    main()
