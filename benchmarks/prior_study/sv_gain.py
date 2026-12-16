"""What structural variants add to a score, from the fits of ``arms`` with and without them.

    python -m benchmarks.prior_study.sv_gain --cohort <cohort/chr22> --results <arms' --out> --tagging <tagging.npz> --out <folder>

Six arms on the same people, traits and noise: the default prior without the SVs (A) and with them (C), one density for all
records with them (B) and without them (D), and the true prior with them (E) and without them (F). Four tables:

- ``gain.tsv``: per trait, training group and number of people the difference between two arms in r2 with the true genetic
  value of the held-out people, of all and of each ancestry group (``scored``), paired by seed: what the SVs bring with the
  default prior (C-A), with one density (B-D) and with the true prior (E-F), and what the default prior adds with them (C-B)
  and without them (A-D).
  Beside it what there was to gain: the SVs' share of the genetic variance, the part of it that the other records don't
  predict, and people x variance per causal record, the scale on which studies of different sizes compare.
  ``per_sv_share`` is the difference over that share, each summed over the seeds: the share depends on how many of a
  set's records are SVs, this ratio doesn't. ``error_*`` is the variance of the score's error over that of the genetic value,
  and ``error_drop_per_sv_share`` the same ratio for its fall: r2 forgives a wrong scale, the error doesn't. A seed that lacks one of the two fits is in ``missing``, and a fit that ended
  without a score counts as r2 = 0 and is in ``failed``.
- ``seeds.tsv``: the same seed by seed, with the number of causal SVs and how each fit ended. In a
  trait without a causal SV the SVs can't help, so C - A there is what the fits' own differences come to.
- ``recovered.tsv``: how much of what only the SVs carry the score holds. The SNPs predict an SV's dosage d as d'. With b
  its effect, g = b (d - d') is out of the SNPs' reach. A score whose error is e holds 1 - cov(g, e) / var(g) of it: 0
  without the SVs, 1 with a perfect score. That needs the LD the prediction was learned in, so a score trained in one
  ancestry group is judged on that group's held-out people. Groups of SVs are pooled, sum of cov over sum of var, with a
  jackknife error over the seeds.
- ``svs.tsv``: each trait's causal SVs in each scored group: the frequency and the SV's part of the genetic variance there,
  and what the other records predict of it there, by weights learned in the training group (``r2_trained``) and in all
  groups (``r2_all``). It is below 0 where the training group's weights mislead. ``people_x_h2`` is the SV's strength in a
  training set of that group's people, ``close_records`` how many other records have r2 above .9 with it in the training
  group. ``recovered_*`` is each arm's recovered part; outside the training group it isn't 0 without the SVs either. Pool SVs with the weight share_of_genetic_variance x (1 - r2_trained).

``tagging.npz`` is ``tagging``'s: the SVs' rows in the cohort (``row``) and their dosages predicted from the other records
in the held-out people, learned in others (``predicted``, or in Europeans only ``predicted_european``; [SVs, people]).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np

from benchmarks.prior_study.arms import Cohort

ARMS = {
    "A": "full_without_svs", "B": "one_density_truth", "C": "full_truth", "D": "one_density_without_svs",
    "E": "oracle_truth", "F": "oracle_without_svs",
}
GAINS = ("C", "A"), ("B", "D"), ("E", "F")
"""With the SVs and without them, under one prior."""
PAIRS = *GAINS, ("C", "B"), ("A", "D")
PREDICTED = {"all": "predicted", "EUR": "predicted_european"}
"""The training group's predictions of the SVs."""
GROUPS = {
    "r2_from_snps": (0.2, 0.5, 0.8), "minor_allele_frequency": (0.01, 0.05),
    "people_x_h2": (1.0, 3.0, 10.0, 30.0, 100.0), "people_x_h2_beyond_snps": (1.0, 3.0, 10.0, 30.0, 100.0),
}
"""The edges of the groups of SVs in ``recovered.tsv``. An SV's strength, people x its h2 (or the part beyond the SNPs), is
also crossed with ``r2_from_snps``: at one strength, do its neighbours help to measure an SV or hide which one is causal?"""
Fits = dict[str, dict[tuple[str, int], tuple[dict, Path]]]
"""Arm -> (scenario, seed) -> the fit's record and its folder."""


def mean_error(sample: np.ndarray) -> tuple[float, float]:
    return float(sample.mean()), float(sample.std(ddof=1) / np.sqrt(sample.size)) if sample.size > 1 else float("nan")


def pooled_ratio(above: np.ndarray, below: np.ndarray, seed: np.ndarray) -> tuple[float, float]:
    """Sum of ``above`` over sum of ``below``, with its jackknife error over the seeds; not a number where ``below`` is 0."""
    seeds = np.unique(seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        left_out = np.array([above[seed != one].sum() / below[seed != one].sum() for one in seeds]) if seeds.size > 1 else np.full(1, np.nan)
        return float(above.sum() / below.sum()), float(np.sqrt((seeds.size - 1) * np.mean(np.square(left_out - left_out.mean()))))


def read_fits(results: Path) -> dict[tuple[str, int], Fits]:
    """(training group, people) -> the fits."""
    found: dict[tuple[str, int], Fits] = {}
    for arm, prefix in ARMS.items():
        for path in sorted(results.glob(f"{prefix}_*_n*/*/result.json")):
            group, people = path.parent.parent.name.removeprefix(f"{prefix}_").rsplit("_n", 1)
            scenario, seed = path.parent.name.rsplit("_s", 1)
            found.setdefault((group, int(people)), {name: {} for name in ARMS})[arm][scenario, int(seed)] = json.loads(path.read_text()), path.parent
    return found


def accuracy(record: dict, scored: str) -> float:
    return record["r2"] if scored == "all" or record.get("failed") else record["ancestry"][scored]["r2"]


def gain_rows(fits: Fits, sizes: dict[tuple[str, int], tuple[float, float, float]], scored: str = "all") -> Iterator[list]:
    """A row per scenario and pair of arms for the held-out people of the group ``scored``: the seeds that both arms have,
    their r2 and its paired difference, the means of ``sizes`` over those seeds, and the counts of what went wrong."""
    for scenario in sorted({scenario for found in fits.values() for scenario, _seed in found}):
        for pair in PAIRS:
            seeds = [{seed for name, seed in fits[arm] if name == scenario} for arm in pair]
            shared = sorted(set.intersection(*seeds))
            if not shared:
                continue
            records = [[fits[arm][scenario, seed][0] for seed in shared] for arm in pair]
            more, less = (np.array([accuracy(record, scored) for record in members]) for members in records)
            size, both = np.array([sizes[scenario, seed] for seed in shared]), [*records[0], *records[1]]
            error, error_less = (np.array([record["error"][scored] for record in members]) for members in records)
            yield [scenario, scored, "-".join(pair), len(shared), float(more.mean()), float(less.mean()), *mean_error(more - less),
                   *size.mean(axis=0).tolist(), *pooled_ratio(more - less, size[:, 0], np.array(shared)), float(error.mean()), float(error_less.mean()),
                   *pooled_ratio(error_less - error, size[:, 0], np.array(shared)), len(set.union(*seeds)) - len(shared),
                   sum(bool(record.get("failed")) for record in both), sum(not record["converged"] for record in both)]


def seed_rows(fits: Fits, svs: dict[tuple[str, int], tuple[int, float]], scored: str = "all") -> Iterator[list]:
    """A row per trait: its causal SVs and their share of the genetic variance (``svs``), and each arm's r2 and ending."""
    for key, (count, share) in svs.items():
        records = [found[key][0] if key in found else None for found in fits.values()]
        r2 = {arm: float("nan") if record is None else float(accuracy(record, scored)) for arm, record in zip(fits, records)}
        ending = ["missing" if record is None else "failed" if record.get("failed") else "converged" if record["converged"] else "unconverged" for record in records]
        yield [*key, scored, count, share, *r2.values(), *(r2[more] - r2[less] for more, less in GAINS), *ending]


def held_out_groups(cohort: Cohort) -> dict[str, np.ndarray]:
    """Which held-out people are scored: all, then each ancestry group."""
    samples = np.load(cohort.root / "samples.npz")
    group = samples["group"][cohort.test]
    return {"all": np.ones(group.size, dtype=bool), **{str(name): group == index for index, name in enumerate(samples["group_names"])}}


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
    """One trait's causal SVs in the held-out people: what the other records predict of each, and its size."""

    def __init__(self, cohort: Cohort, rows: np.ndarray, predicted: np.ndarray, predicted_all: np.ndarray, home: np.ndarray, scenario: str, seed: int):
        self.truth, self.covariates = dict(np.load(cohort.root / "study" / f"{scenario}_s{seed}" / "truth.npz")), cohort.covariates[cohort.test]
        self.genetic_value = self.truth["genetic_value"][cohort.test]
        _shared, causal, place = np.intersect1d(self.truth["causal"], rows, assume_unique=True, return_indices=True)
        dosages, effects = cohort.dosages(rows[place], cohort.test).T.astype(np.float64), self.truth["per_allele"][causal]
        self.home, self.unseen = home, self.beyond((dosages - predicted[place].T)[home], home) * effects
        variance, total = np.square(self.unseen).mean(axis=0), np.square(self.beyond(dosages[home], home) * effects).mean(axis=0)
        frequency, people = dosages[home].mean(axis=0) / 2.0, cohort.training.size
        self.svs = {
            "seed": np.full(place.size, seed), "kind": cohort.table["class_names"][rows[place]], "minor_allele_frequency": np.minimum(frequency, 1.0 - frequency),
            "r2_from_snps": 1.0 - variance / total, "people_x_h2": people * total, "people_x_h2_beyond_snps": people * variance, "variance": variance,
        }
        self.sizes, self.in_groups, self.unseen_in, self.genetic_variance = {}, [], [], {}
        for scored, held in held_out_groups(cohort).items():
            parts = (dosages, dosages - predicted[place].T, dosages - predicted_all[place].T)
            values = [self.beyond(part[held], held) * effects for part in parts]
            whole, unseen, unseen_all = (np.square(part).mean(axis=0) for part in values)
            self.unseen_in.append((held, values[1]))
            genetic = self.genetic_variance[scored] = self.beyond(self.genetic_value[held], held).var()
            self.sizes[scored] = float(whole.sum() / genetic), float(unseen.sum() / genetic), float(people * genetic / self.truth["causal"].size)
            with np.errstate(divide="ignore", invalid="ignore"):  # an SV can be absent from a group
                columns = dosages[held].mean(axis=0) / 2.0, people * whole, whole / genetic, 1.0 - unseen / whole, 1.0 - unseen_all / whole
            self.in_groups += [[scenario, seed, scored, int(row), str(kind), *map(float, values)] for row, kind, *values in zip(rows[place], self.svs["kind"], *columns)]

    def beyond(self, values: np.ndarray, held: np.ndarray | slice = slice(None)) -> np.ndarray:
        covariates = self.covariates[held]
        return values - covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0]

    def error(self, folder: Path) -> np.ndarray:
        scores = folder / "scores.npy"
        return self.genetic_value - (np.load(scores) if scores.exists() else 0.0)

    def error_shares(self, folder: Path) -> dict[str, float]:
        """The variance of the score's error over that of the genetic value, both beyond the covariates, in each scored group."""
        error = self.error(folder)
        return {scored: float(self.beyond(error[held], held).var() / genetic) for (held, _unseen), (scored, genetic) in zip(self.unseen_in, self.genetic_variance.items())}

    def scored(self, arm: str, folder: Path) -> dict[str, np.ndarray]:
        """The SVs with the covariance of their unseen parts with the error of ``folder``'s score."""
        error = self.beyond(self.error(folder)[self.home], self.home)
        return {**self.svs, "arm": np.full(self.unseen.shape[1], arm), "covariance": self.unseen.T @ error / error.size}

    def recovered(self, folder: Path) -> np.ndarray:
        """The recovered part of each SV in each scored group, in the order of ``in_groups``."""
        error = self.error(folder)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.concatenate([1.0 - unseen.T @ error[held] / np.square(unseen).sum(axis=0) for held, unseen in self.unseen_in])


def recovered_rows(svs: dict[str, np.ndarray]) -> Iterator[list]:
    groups = {"all": np.full(svs["seed"].size, "all"), "kind": svs["kind"]}
    for name, edges in GROUPS.items():
        labels = [f"below {edges[0]:g}", *(f"{low:g} to {high:g}" for low, high in pairwise(edges)), f"{edges[-1]:g} and above"]
        groups[name] = np.array(labels)[np.searchsorted(edges, svs[name], side="right")]
    for strength in ("people_x_h2", "people_x_h2_beyond_snps"):
        groups[f"{strength}, r2_from_snps"] = np.array([", ".join(pair) for pair in zip(groups[strength], groups["r2_from_snps"])])
    order = np.lexsort((svs["r2_from_snps"], svs["people_x_h2"]))
    for arm in ARMS:
        for name, labels in groups.items():
            for label in dict.fromkeys(labels[np.argsort(svs[name], kind="stable") if name in GROUPS else order]):
                members = (labels == label) & (svs["arm"] == arm)
                if members.any():
                    held = pooled_ratio(svs["variance"][members] - svs["covariance"][members], svs["variance"][members], svs["seed"][members])
                    yield [arm, name, label, int(members.sum()), float(svs["variance"][members].sum()), *held]


def write(path: Path, header: str, rows: list[list]) -> None:
    lines = ["\t".join(f"{value:.5g}" if isinstance(value, float) else str(value) for value in row) for row in rows]
    path.write_text("\n".join([header.replace(" ", "\t"), *lines]) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("cohort", "results", "tagging", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    tagging, gains, seeds, recovered, svs = np.load(args.tagging), [], [], [], []
    for (group, people), fits in sorted(read_fits(args.results).items()):
        cohort, predicted = Cohort.open(args.cohort, "truth", people, group), tagging[PREDICTED[group]]
        home = held_out_groups(cohort)[group]
        traits = {key: Trait(cohort, tagging["row"], predicted, tagging[PREDICTED["all"]], home, *key) for key in sorted({key for found in fits.values() for key in found})}
        close = dict(zip(tagging["row"].tolist(), close_records(cohort, tagging["row"], home).tolist()))
        for found in fits.values():
            for key, (record, folder) in found.items():
                record["error"] = traits[key].error_shares(folder)
        for key, trait in traits.items():
            held = [trait.recovered(found[key][1]) if key in found else np.full(len(trait.in_groups), np.nan) for found in fits.values()]
            svs += [[group, people, *row, close[row[3]], *map(float, parts)] for row, *parts in zip(trait.in_groups, *held)]
        for scored in held_out_groups(cohort):
            seeds += [[group, people, *row] for row in seed_rows(fits, {key: (trait.unseen.shape[1], trait.sizes[scored][0]) for key, trait in traits.items()}, scored)]
            gains += [[group, people, *row] for row in gain_rows(fits, {key: trait.sizes[scored] for key, trait in traits.items()}, scored)]
        for scenario in sorted({scenario for scenario, _seed in traits}):
            parts = [traits[key].scored(arm, folder) for arm, found in fits.items() for key, (_record, folder) in sorted(found.items()) if key[0] == scenario]
            recovered += [[group, people, scenario, *row] for row in recovered_rows({field: np.concatenate([part[field] for part in parts]) for field in parts[0]})]
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "gain.tsv", "trained people trait scored arms seeds r2_first r2_second difference se sv_share sv_share_beyond_snps people_x_variance_per_causal per_sv_share se error_first error_second error_drop_per_sv_share se missing failed unconverged", gains)
    per_arm = {name: " ".join(f"{name}_{arm}" for arm in ARMS) for name in ("r2", "ending", "recovered")}
    write(args.out / "seeds.tsv", f"trained people trait seed scored causal_SVs sv_share {per_arm['r2']} {' '.join(map('-'.join, GAINS))} {per_arm['ending']}", seeds)
    write(args.out / "recovered.tsv", "trained people trait arm group value SVs h2_beyond_snps recovered se", recovered)
    write(args.out / "svs.tsv", f"trained people trait seed scored record kind frequency people_x_h2 share_of_genetic_variance r2_trained r2_all close_records {per_arm['recovered']}", svs)
    print(*((args.out / f"{name}.tsv").read_text() for name in ("gain", "seeds", "recovered")), sep="\n")


if __name__ == "__main__":
    main()
