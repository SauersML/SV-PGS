"""What the second of ``sv-pgs fit``'s two fits costs and is worth: the one on everybody that goes on from the first one's law and chains, against one that begins anew.

    python -m benchmarks.second_fit COHORT WORK OUT.csv TRAITS [--again 1+4 0+4 1+8 2+24]

COHORT is a folder of ``benchmarks.simulate``, whose measured trait is taken first and then TRAITS - 1 others with causal records of their own (``simulate.other_traits``). A fifth of the training people are held
out from a first fit. Then come fits on all of them: two that begin anew, with seeds of their own, which say how much chance does, and those that go on, each with so many reads left out + so many that count.

A row is one fit. ``r2`` is with the trait and ``genetic r2`` with its true genetic value, both beyond the covariates and in the cohort's test people, whom no fit has seen. ``seconds`` is the whole fit,
``learning`` and ``sampling`` are two of its parts. ``settled`` is the fit's own verdict. A small fit goes before the first row, so no row has the time in which loops are compiled."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks import run_commit
from benchmarks.fitting import request
from benchmarks.judge import beyond, score_beyond
from benchmarks.simulate import SIZES, other_traits, simulate
from sv_pgs import learned_fit, posterior_chains
from sv_pgs.artifact import predict_models, save_model
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.dosage_store import DosageStore
from sv_pgs.fit_model import fit

HELD_OUT = 0.2
"""The share of people that ``sv-pgs fit`` holds out from its first fit where nobody says otherwise."""

COLUMNS = ("trait", "fit", "seed", "people", "genetic r2", "r2", "seconds", "learning", "sampling", "noise", "settled")


def made(cohort: Path, work: Path) -> DosageStore:
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "store").exists():
        run_commit.store(cohort, work)
    return DosageStore.open(work / "store")


def values_of(cohort: Path, work: Path, count: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Of each trait its name, its values and its genetic value."""
    own = np.load(cohort / "traits.npz")
    found = [("trait", own["quantitative"], own["genetic"])]
    if count > 1:
        if not (work / "others").exists():
            other_traits(cohort, work / "others", count - 1, None, 1)
        others = np.load(work / "others" / "traits.npz")
        found += [(name, others[name], others[f"genetic_{name}"]) for name in (f"trait{index}" for index in range(count - 1))]
    return found


class Fits:
    """The fits of one trait at a time on a cohort's ``store``, each with its row."""

    def __init__(self, cohort: Path, store: DosageStore, work: Path) -> None:
        people = np.load(cohort / "people.npz")
        self.store, self.work, self.covariates, self.training = store, work, people["covariates"], people["training"]
        self.budget = detect_compute_budget()
        order = np.random.default_rng(0).permutation(np.flatnonzero(self.training))
        self.most = self.training.copy()
        self.most[order[: int(HELD_OUT * order.size)]] = False

    def row(self, trait: tuple[str, np.ndarray, np.ndarray], label: str, people: np.ndarray, seed: int, begun: Path | None = None, kept: Path | None = None) -> dict[str, object]:
        """``begun``: the first fit's model. ``kept``: where this one's goes."""
        (name, values, genetic), parts, folder = trait, {}, Path(tempfile.mkdtemp(dir=self.work))

        def timed(phase: str, seconds: float, **_facts: int) -> None:
            parts[phase] = seconds

        # A person who isn't in the fit has no value here, so all fits of the same people are of the same group.
        asked = request(self.store, self.covariates, values[:, None], people, work_dir=folder, seed=seed, budget=self.budget, begun=begun)
        with patch.object(learned_fit, "timing", timed):
            began = time.perf_counter()
            model = fit(asked)
            seconds = time.perf_counter() - began
        test = np.flatnonzero(~self.training)
        scores = predict_models([model], self.store, test, self.covariates[test], self.budget).genetic[:, 0]
        score, design = score_beyond(self.covariates[test], scores), self.covariates[test]
        r2 = [float(np.corrcoef(score, beyond(design, truth[test]))[0, 1] ** 2) for truth in (genetic, values)]
        found = {
            "trait": name, "fit": label, "seed": seed, "people": np.count_nonzero(people), "genetic r2": round(r2[0], 5), "r2": round(r2[1], 5), "seconds": round(seconds, 1),
            "learning": round(parts.get("law_learning", 0.0), 1), "sampling": round(parts["posterior_chains"], 1), "noise": round(float(model.noise_variance[0]), 5),
            "settled": bool(model.certificate["prior_settled"][0]),
        }
        if kept is not None:
            model.certificate["prior_settled"][:] = True  # so that the others can go on from it: whether it had settled is in its row
            save_model(kept, model)
        # The model has files in the folder mapped. A network disk keeps the names of such files until the program ends, so what it keeps stays for now.
        del model
        shutil.rmtree(folder, ignore_errors=True)
        return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("traits", type=int)
    parser.add_argument("--again", nargs="+", default=["1+4", "0+4", "1+8", "2+24"], metavar="LEFT+KEPT")
    given = parser.parse_args()
    small = given.work / "small"
    if not small.exists():
        simulate(SIZES["tiny"], 1, small)
    warm = Fits(small, made(small, given.work / "small work"), given.work)
    warm.row(values_of(small, given.work / "small work", 1)[0], "small", warm.training, 1)
    fits = Fits(given.cohort, made(given.cohort, given.work), given.work)
    with given.out.open("w", newline="") as handle:
        table = csv.DictWriter(handle, COLUMNS)
        table.writeheader()

        def told(row: dict[str, object]) -> None:
            table.writerow(row)
            handle.flush()
            print(json.dumps(row), flush=True)

        for trait in values_of(given.cohort, given.work, given.traits):
            first = given.work / f"first {trait[0]}"
            told(fits.row(trait, "first", fits.most, 1, kept=first))
            for seed in (1, 2):
                told(fits.row(trait, "anew", fits.training, seed))
            for plan in given.again:
                left, kept = map(int, plan.split("+"))
                with patch.multiple(posterior_chains, BURN_AGAIN=left, READS_ON=kept, LONGEST=kept):
                    told(fits.row(trait, plan, fits.training, 1, begun=first))


if __name__ == "__main__":
    main()
