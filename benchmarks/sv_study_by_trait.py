"""The prediction of ``sv_study_prediction`` trait by trait, on the study's own SVs: which of its assumptions fails?

It takes the study's genotypes, causal records and true effects, and no fit. Every causal record is learned as in
``sv_abroad``: the exact posterior of the record and one tag, given the training people. Two things are varied:

- What stands for an SV that isn't typed: ``sum``, the best sum of all other records as if it were one known record, or
  ``single``, the one record closest to it. A real score has to learn from the trait which records carry the effect.
- ``rest``: whether the small weights on records without an effect count. A posterior mean is calibrated where it was
  learned: its covariance with the genetic value equals its own variance on average. What the causal records' weights lack
  of that variance lies on the others.

Printed per scored group: r2 without the SVs, the gain with one prior for each class and with one density for all
records, per share of the genetic variance in SVs, and beside them what the fits gave (``sv_gain``'s seeds.tsv).

    python -m benchmarks.sv_study_by_trait --cohort <cohort/chr22> --tagging <tagging.npz> --seeds 9 --out <folder> [--measured seeds.tsv]

``predicted.tsv`` in ``--out`` has the same trait by trait, for ``theory_score``.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks.prior_study.arms import Cohort
from benchmarks.prior_study.sv_gain import held_out_groups, pooled_ratio
from benchmarks.prior_study.tagging import beyond
from benchmarks.prior_study.traits import SV_SCENARIOS
from benchmarks.sv_abroad import Slabs, posterior

CAUSAL = 0.01
DRAWS = 2_000
ARMS = ("without", "classes", "one density")
VERSIONS = {("sum", False): "these traits, best sum", ("sum", True): "these traits, best sum, other weights counted",
            ("single", False): "these traits, closest record", ("single", True): "these traits, closest record, other weights counted"}


def learned(effect: float, link: float, priors: list[Slabs], typed: bool, where: dict[str, tuple[float, float, float]]) -> dict[str, np.ndarray]:
    """Per place the score's covariance with a causal record's part of the trait and the variance of its weights on the
    record and its tag. Units: standard deviations in the training people, with the noise of an estimate as 1. ``link`` is
    the correlation with the tag there. ``where`` gives each place's variance of the record, its covariance with the tag
    and the tag's variance, in the same units."""
    gram = np.array([[1.0, link], [link, 1.0]])
    half = np.random.default_rng(0).standard_normal((DRAWS // 2, 2)) @ np.linalg.cholesky(gram + 1e-9 * np.eye(2)).T
    data = effect * gram[0] + np.concatenate([half, -half])
    own, tag = posterior(data, gram, priors).T if typed else (np.zeros(DRAWS), posterior(data[:, 1:], gram[1:, 1:], priors[1:])[:, 0])
    return {place: np.array([effect * (variance * own + shared * tag).mean(), (variance * own**2 + loose * tag**2 + 2.0 * shared * own * tag).mean()])
            for place, (variance, shared, loose) in where.items()}


class Study:
    """The genotypes: each record's variance and its closest tag in the training people, and what both are elsewhere."""

    def __init__(self, cohort: Cohort, tagging: dict[str, np.ndarray], scenario: str, heritability: float):
        self.cohort, self.is_sv = cohort, cohort.table["is_sv"]
        self.ratio, self.often = SV_SCENARIOS[scenario]
        self.places = {name: held for name, held in held_out_groups(cohort).items() if name != "all"}
        records = np.arange(len(cohort.codes))
        self.taught = beyond(cohort.dosages(records, cohort.training), cohort.covariates[cohort.training])
        self.held = {name: beyond(cohort.dosages(records, cohort.test[held]), cohort.covariates[cohort.test[held]]) for name, held in self.places.items()}
        self.variance = np.square(self.taught, dtype=np.float64).mean(axis=1)
        self.variance[self.variance < 1e-8] = 0.0
        self.elsewhere = {name: np.square(values, dtype=np.float64).mean(axis=1) for name, values in self.held.items()}
        self.predicted = {name: beyond(tagging["predicted_european"][:, held].astype(np.float32), cohort.covariates[cohort.test[held]]) for name, held in self.places.items()}
        self.place_of = {int(row): index for index, row in enumerate(tagging["row"])}
        self.precision = cohort.training.size / (1.0 - 0.6 * heritability)
        self.tags: dict[tuple[int, str], tuple[float, int, dict[str, tuple[float, float, float]]]] = {}

    def set_prior(self, truth: dict[str, np.ndarray]) -> None:
        """Every arm's prior of every record, from the one the effects were drawn from."""
        self.per_allele = np.exp(truth["nodes"][-1] + truth["log_scale"])
        drawn = self.per_allele * self.variance * self.precision
        plain = np.maximum(np.where(self.is_sv, drawn / self.ratio, drawn), 1e-12)
        svs, others = int(self.is_sv.sum()), int((~self.is_sv).sum())
        self.plain, self.hidden = plain, svs * self.often / others
        both = others * CAUSAL / plain.size, svs * self.often / plain.size
        self.priors: dict[str, list[Slabs]] = {
            "without": [((CAUSAL, size), (self.hidden, self.ratio * size)) for size in plain],
            "classes": [((self.often, self.ratio * size),) if sv else ((CAUSAL, size),) for size, sv in zip(plain, self.is_sv)],
            "one density": [((both[0], size), (both[1], self.ratio * size)) for size in plain],
        }

    def tag(self, row: int, kind: str) -> tuple[float, int, dict[str, tuple[float, float, float]]]:
        """The correlation of a record with its tag at home, the tag's record (-1: the sum) and both of them elsewhere."""
        if (row, kind) not in self.tags:
            self.tags[row, kind] = self.find_tag(row, kind)
        return self.tags[row, kind]

    def find_tag(self, row: int, kind: str) -> tuple[float, int, dict[str, tuple[float, float, float]]]:
        own = np.sqrt(self.variance[row])
        if kind == "sum" and row in self.place_of:
            sums = {name: values[self.place_of[row]].astype(np.float64) for name, values in self.predicted.items()}
            size = sums["EUR"].std()
            if size > 1e-6 and self.elsewhere["EUR"][row] > 0:
                link = float((sums["EUR"] * self.held["EUR"][row]).mean() / size / np.sqrt(self.elsewhere["EUR"][row]))
                return min(max(link, 0.0), 0.9999), -1, {name: (self.elsewhere[name][row] / own**2, float((values * self.held[name][row]).mean()) / own / size, float(np.square(values).mean()) / size**2) for name, values in sums.items()}
        links = (self.taught @ self.taught[row]).astype(np.float64) / self.taught.shape[1] / np.maximum(np.sqrt(self.variance) * own, 1e-12)
        links[self.is_sv | (self.variance == 0.0)] = 0.0
        links[row] = 0.0
        best = int(np.argmax(np.abs(links)))
        size = np.sqrt(self.variance[best])
        return float(np.clip(links[best], -0.9999, 0.9999)), best, {
            name: (self.elsewhere[name][row] / own**2, float((values[best].astype(np.float64) * values[row]).mean()) / own / size, self.elsewhere[name][best] / size**2) for name, values in self.held.items()}

    def trait(self, truth: dict[str, np.ndarray]) -> tuple[dict, dict[str, np.ndarray]]:
        """(arm, tag, place) -> covariance and variance, summed over the causal records; place -> genetic variance and SVs'."""
        sums = {(arm, kind, name): np.zeros(2) for arm in ARMS for kind in ("sum", "single") for name in self.places}
        genetic = {name: np.zeros(2) for name in self.places}
        for row, per_allele in zip(truth["causal"], truth["per_allele"].astype(np.float64)):
            for name in self.places:
                genetic[name] += per_allele**2 * self.elsewhere[name][row] * self.precision * np.array([1.0, self.is_sv[row]])
            if self.variance[row] == 0.0:
                continue
            effect = per_allele * np.sqrt(self.variance[row] * self.precision)
            for kind in ("sum", "single"):
                link, best, where = self.tag(row, kind)
                for arm in ARMS:
                    typed = arm != "without" or not self.is_sv[row]
                    summed: Slabs = ((CAUSAL, self.plain[row]), (self.hidden, max(self.ratio * self.plain[row] * link**2, 1e-12))) if arm == "without" else ((CAUSAL, self.plain[row]),)
                    found = learned(effect, link, [self.priors[arm][row], summed if best < 0 else self.priors[arm][best]], typed, where)
                    for name in self.places:
                        sums[arm, kind, name] += found[name]
        return sums, genetic

    def spill(self, arm: str) -> dict[str, float]:
        """How much more or less the weights on records without an effect vary in each place than in the training people."""
        grid = np.linspace(0.0, 7.0, 71)
        density = np.exp(-0.5 * grid**2)
        weights = np.zeros(self.variance.size)
        for row in np.flatnonzero((self.variance > 0.0) & ((arm != "without") | ~self.is_sv)):
            weights[row] = density @ np.square(posterior(grid[:, None], np.eye(1), [self.priors[arm][row]])[:, 0]) / density.sum()
        return {name: float((weights * np.divide(self.elsewhere[name], self.variance, out=np.zeros_like(weights), where=self.variance > 0)).sum() / weights.sum()) for name in self.places}


def accuracies(study: Study, truths: list[dict[str, np.ndarray]]) -> tuple[dict, dict[str, np.ndarray]]:
    """(version, arm, place) -> [traits] r2, and place -> [traits] the SVs' share of the genetic variance."""
    study.set_prior(truths[0])
    found = [study.trait(truth) for truth in truths]
    spill = {arm: study.spill(arm) for arm in ARMS}
    out = {}
    for kind, rest in VERSIONS:
        for arm in ARMS:
            home = np.array([sums[arm, kind, "EUR"] for sums, _genetic in found])
            missing = max(float((home[:, 0] - home[:, 1]).mean()), 0.0) if rest else 0.0
            for name in study.places:
                shared, spread = np.array([sums[arm, kind, name] for sums, _genetic in found]).T
                total = np.array([genetic[name][0] for _sums, genetic in found])
                out[(kind, rest), arm, name] = np.square(shared) / np.maximum((spread + missing * spill[arm][name]) * total, 1e-12)
    return out, {name: np.array([genetic[name][1] / genetic[name][0] for _sums, genetic in found]) for name in study.places}


def by_trait(found: dict, shares: dict[str, np.ndarray]) -> list[dict]:
    """A row per version, trait, scored group and quantity."""
    rows = []
    for version, name in VERSIONS.items():
        for place, share in shares.items():
            without = found[version, "without", place]
            columns = {("", "sv_share"): share, ("", "r2_without_svs"): without, ("one per class", "gain"): found[version, "classes", place] - without, ("one for all", "gain"): found[version, "one density", place] - without}
            rows += [{"prediction": name, "seed": seed, "scored": place, "densities": densities, "quantity": quantity, "value": f"{value:.5g}"} for (densities, quantity), values in columns.items() for seed, value in enumerate(values)]
    return rows


def report(study: Study, found: dict, shares: dict[str, np.ndarray], measured: list[dict] | None) -> str:
    seeds = np.arange(len(next(iter(shares.values()))))

    def ratio(difference: np.ndarray, share: np.ndarray) -> str:
        value, error = pooled_ratio(difference, share, seeds)
        return f"{value:.2f} ({error:.2f})"

    lines = ["Per share of the genetic variance in SVs, mean over the traits (jackknife error).", "",
             "| for an untyped SV | other weights | scored in | r2 without SVs | gain, a prior for each class | gain, one density | by trait |", "|---|---|---|---|---|---|---|"]
    for kind, rest in VERSIONS:
        for name in study.places:
            without, classes, single = (found[(kind, rest), arm, name] for arm in ARMS)
            lines.append(f"| {kind} | {'counted' if rest else 'left out'} | {name} | {without.mean():.2f} | {ratio(classes - without, shares[name])} | {ratio(single - without, shares[name])} | " + " ".join(f"{value:.2f}" for value in classes - without) + " |")
    if measured:
        for name in study.places:
            rows = [next(row for row in measured if row["trained"] == "EUR" and row["scored"] == name and int(row["seed"]) == seed and row["trait"] == measured[0]["trait"]) for seed in seeds]
            share, gain, single, without = (np.array([float(row[column]) for row in rows]) for column in ("sv_share", "C-A", "B-D", "r2_A"))
            lines.append(f"| the fits | | {name} | {without.mean():.2f} | {ratio(gain, share)} | {ratio(single, share)} | " + " ".join(f"{value:.2f}" for value in gain) + " |")
    lines += ["", "Share of the SVs' expected variance in SVs that no training person carries; the SVs' share of these traits' genetic variance:"]
    weight = study.per_allele * study.is_sv
    for name in study.places:
        there = weight * study.elsewhere[name]
        lines.append(f"{name}: {there[study.variance == 0.0].sum() / there.sum():.2f}; {shares[name].mean():.2f}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("cohort", "tagging"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--measured", type=Path, help="seeds.tsv of sv_gain")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenario", choices=[name for name in SV_SCENARIOS if name != "sv_0"], default="sv_10_often")
    parser.add_argument("--heritability", type=float, default=0.05)
    parser.add_argument("--people", type=int, default=10_000)
    parser.add_argument("--seeds", type=int, default=9)
    args = parser.parse_args()
    study = Study(Cohort.open(args.cohort, "truth", args.people, "EUR"), dict(np.load(args.tagging)), args.scenario, args.heritability)
    truths = [dict(np.load(args.cohort / "study" / f"{args.scenario}_h{args.heritability:g}_s{seed}" / "truth.npz")) for seed in range(args.seeds)]
    found, shares = accuracies(study, truths)
    args.out.mkdir(parents=True, exist_ok=True)
    relative, often = SV_SCENARIOS[args.scenario]
    with open(args.out / "predicted.tsv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, ("people", "heritability", "svs_causal", "times", "prediction", "seed", "scored", "densities", "quantity", "value"), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows({"people": args.people, "heritability": args.heritability, "svs_causal": often, "times": relative, **row} for row in by_trait(found, shares))
    measured = None
    if args.measured:
        with open(args.measured) as handle:
            measured = [row for row in csv.DictReader(handle, delimiter="\t") if row["trait"] == f"{args.scenario}_h{args.heritability:g}" and int(row["people"]) == args.people]
    print(f"{args.people:,} Europeans, {args.scenario}, h2 {args.heritability:g}, {args.seeds} traits")
    print(report(study, found, shares, measured))


if __name__ == "__main__":
    main()
