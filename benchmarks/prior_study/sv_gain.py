"""What structural variants add to a score, from the fits of ``arms`` with and without them.

    python -m benchmarks.prior_study.sv_gain --cohort <cohort/chr22> --results <arms' --out> --tagging <tagging.npz> --out <folder>

Three arms on the same people, traits and noise: A, the default prior without the SVs; B, one density with them; C, the
default prior with them. Three tables:

- ``gain.tsv``: per trait, training group and number of people the r2 with the true genetic value of the held-out people,
  of all and of each ancestry group (``scored``),
  C - A (what the SVs bring) and C - B (what the prior adds to that), paired by seed. Beside them what there was to gain:
  the SVs' share of the genetic variance, the part of it that the other records don't predict, and people x variance per
  causal record, the scale on which studies of different sizes compare. ``C-A_per_sv_share`` is the gain over that share,
  each summed over the seeds: the share depends on how many of a set's records are SVs, this ratio doesn't. A seed that
  lacks a fit in one arm is in ``missing``, and a fit that ended without a score counts as r2 = 0 and is in ``failed``.
- ``recovered.tsv``: how much of what only the SVs carry the score holds. The SNPs predict an SV's dosage d as d'. With b
  its effect, g = b (d - d') is out of the SNPs' reach. A score whose error is e holds 1 - cov(g, e) / var(g) of it: 0
  without the SVs, 1 with a perfect score. Groups of SVs are pooled, sum of cov over sum of var, with a jackknife error
  over the seeds.
- ``svs.tsv``: each trait's causal SVs in each scored group: the frequency and the SV's part of the genetic variance there,
  and what the other records predict of it there, by weights learned in the training group (``r2_trained``) and in all
  groups (``r2_all``). It is below 0 where the training group's weights mislead.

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

ARMS = {"A": "full_without_svs", "B": "one_density_truth", "C": "full_truth"}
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


def gain_rows(fits: Fits, sizes: dict[tuple[str, int], tuple[float, float, float]], scored: str = "all") -> Iterator[list]:
    """A row per scenario for the held-out people of the group ``scored``: the seeds that every arm has, the r2 of each
    arm, the two paired differences, the means of ``sizes`` over those seeds, and the counts of what went wrong."""
    def accuracy(record: dict) -> float:
        return record["r2"] if scored == "all" or record.get("failed") else record["ancestry"][scored]["r2"]

    for scenario in sorted({scenario for found in fits.values() for scenario, _seed in found}):
        seeds = {arm: {seed for name, seed in found if name == scenario} for arm, found in fits.items()}
        shared = sorted(set.intersection(*seeds.values()))
        if not shared:
            continue
        records = {arm: [found[scenario, seed][0] for seed in shared] for arm, found in fits.items()}
        r2 = {arm: np.array([accuracy(record) for record in members]) for arm, members in records.items()}
        every, size = [record for members in records.values() for record in members], np.array([sizes[scenario, seed] for seed in shared])
        yield [scenario, scored, len(shared), *(float(r2[arm].mean()) for arm in ARMS), *mean_error(r2["C"] - r2["A"]), *mean_error(r2["C"] - r2["B"]),
               *size.mean(axis=0).tolist(), *pooled_ratio(r2["C"] - r2["A"], size[:, 0], np.array(shared)),
               len(set.union(*seeds.values())) - len(shared), sum(bool(record.get("failed")) for record in every), sum(not record["converged"] for record in every)]


def held_out_groups(cohort: Cohort) -> dict[str, np.ndarray]:
    """Which held-out people are scored: all, then each ancestry group."""
    samples = np.load(cohort.root / "samples.npz")
    group = samples["group"][cohort.test]
    return {"all": np.ones(group.size, dtype=bool), **{str(name): group == index for index, name in enumerate(samples["group_names"])}}


class Trait:
    """One trait's causal SVs in the held-out people: what the other records predict of each, and its size."""

    def __init__(self, cohort: Cohort, rows: np.ndarray, predicted: np.ndarray, predicted_all: np.ndarray, scenario: str, seed: int):
        self.truth, self.covariates = dict(np.load(cohort.root / "study" / f"{scenario}_s{seed}" / "truth.npz")), cohort.covariates[cohort.test]
        self.genetic_value = self.truth["genetic_value"][cohort.test]
        _shared, causal, place = np.intersect1d(self.truth["causal"], rows, assume_unique=True, return_indices=True)
        dosages, effects = cohort.dosages(rows[place], cohort.test).T.astype(np.float64), self.truth["per_allele"][causal]
        self.unseen = self.beyond(dosages - predicted[place].T) * effects
        variance, total = np.square(self.unseen).mean(axis=0), np.square(self.beyond(dosages) * effects).mean(axis=0)
        frequency, people = dosages.mean(axis=0) / 2.0, cohort.training.size
        self.svs = {
            "seed": np.full(place.size, seed), "kind": cohort.table["class_names"][rows[place]], "minor_allele_frequency": np.minimum(frequency, 1.0 - frequency),
            "r2_from_snps": 1.0 - variance / total, "people_x_h2": people * total, "people_x_h2_beyond_snps": people * variance, "variance": variance,
        }
        self.sizes, self.in_groups = {}, []
        for scored, held in held_out_groups(cohort).items():
            parts = (dosages, dosages - predicted[place].T, dosages - predicted_all[place].T)
            whole, unseen, unseen_all = (np.square(self.beyond(part[held], held) * effects).mean(axis=0) for part in parts)
            genetic = self.beyond(self.genetic_value[held], held).var()
            self.sizes[scored] = float(whole.sum() / genetic), float(unseen.sum() / genetic), float(people * genetic / self.truth["causal"].size)
            with np.errstate(divide="ignore", invalid="ignore"):  # an SV can be absent from a group
                columns = dosages[held].mean(axis=0) / 2.0, whole / genetic, 1.0 - unseen / whole, 1.0 - unseen_all / whole
            self.in_groups += [[scenario, seed, scored, int(row), str(kind), *map(float, values)] for row, kind, *values in zip(rows[place], self.svs["kind"], *columns)]

    def beyond(self, values: np.ndarray, held: np.ndarray | slice = slice(None)) -> np.ndarray:
        covariates = self.covariates[held]
        return values - covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0]

    def scored(self, arm: str, folder: Path) -> dict[str, np.ndarray]:
        """The SVs with the covariance of their unseen parts with the error of ``folder``'s score."""
        scores = folder / "scores.npy"
        error = self.beyond(self.genetic_value - (np.load(scores) if scores.exists() else 0.0))
        return {**self.svs, "arm": np.full(self.unseen.shape[1], arm), "covariance": self.unseen.T @ error / error.size}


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
    tagging, gains, recovered, svs = np.load(args.tagging), [], [], []
    for (group, people), fits in sorted(read_fits(args.results).items()):
        cohort, predicted = Cohort.open(args.cohort, "truth", people, group), tagging[PREDICTED[group]]
        traits = {key: Trait(cohort, tagging["row"], predicted, tagging[PREDICTED["all"]], *key) for key in sorted({key for found in fits.values() for key in found})}
        svs += [[group, people, *row] for trait in traits.values() for row in trait.in_groups]
        for scored in held_out_groups(cohort):
            gains += [[group, people, *row] for row in gain_rows(fits, {key: trait.sizes[scored] for key, trait in traits.items()}, scored)]
        for scenario in sorted({scenario for scenario, _seed in traits}):
            parts = [traits[key].scored(arm, folder) for arm, found in fits.items() for key, (_record, folder) in sorted(found.items()) if key[0] == scenario]
            recovered += [[group, people, scenario, *row] for row in recovered_rows({field: np.concatenate([part[field] for part in parts]) for field in parts[0]})]
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "gain.tsv", "trained people trait scored seeds r2_A r2_B r2_C C-A se C-B se sv_share sv_share_beyond_snps people_x_variance_per_causal C-A_per_sv_share se missing failed unconverged", gains)
    write(args.out / "recovered.tsv", "trained people trait arm group value SVs h2_beyond_snps recovered se", recovered)
    write(args.out / "svs.tsv", "trained people trait seed scored record kind frequency share_of_genetic_variance r2_trained r2_all", svs)
    print((args.out / "gain.tsv").read_text(), (args.out / "recovered.tsv").read_text(), sep="\n")


if __name__ == "__main__":
    main()
