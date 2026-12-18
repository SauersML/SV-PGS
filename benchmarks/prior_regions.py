"""Traits drawn on a cohort of ``simulate.py``, and one of them as the package's fit takes it.

    uv run python -m benchmarks.prior_regions FOLDER WORK

FOLDER holds the cohort in ``cohort`` and its store in ``store`` (``run_commit.py store``). WORK gets ``traits.npz``, with the traits of TRAITS.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from scipy.stats import norm

from benchmarks import fitting, simulate
from sv_pgs import stage2_wiring
from sv_pgs.dosage_store import DosageStore, StoreRowReader

SEED = 20261217
STRUCTURAL = 4
"""The first structural class of ``simulate.CLASSES``."""
ZERO_CODE = 127.0


@dataclasses.dataclass(frozen=True)
class Trait:
    causal: int = 1_000
    heritability: float = 0.05
    structural: float = 1.0
    """How many times the simulation's own a structural variant's effect is."""
    cases: float | None = None


TRAITS = {
    "measured": Trait(), "many": Trait(causal=10_000), "structural": Trait(structural=2.0), "weak": Trait(heritability=0.01),
    "strong": Trait(heritability=0.2),
    "cases15": Trait(cases=0.15), "cases5": Trait(cases=0.05), "cases1": Trait(cases=0.01),
    "weak_again": Trait(heritability=0.01),
}
"""Beside the cohort's own, ``quantitative``."""


def log_odds_per_liability(cases: float) -> float:
    """By how much a unit of ``simulate.liability`` moves a person's log odds, on average over the people, with that share of cases."""
    spread = np.sqrt(1.0 + 0.2**2 * (1.0 + 0.25))  # the genetic value and the noise explain 1 in all; age and sex come on top
    return float(norm.pdf(norm.isf(cases)) / spread / (cases * (1.0 - cases)))


def codes_of(store: DosageStore, rows: np.ndarray, people: np.ndarray, size: int = 2_048) -> Iterator[tuple[slice, np.ndarray]]:
    reader = StoreRowReader(store, people)
    for start in range(0, rows.size, size):
        part = slice(start, start + size)
        yield part, reader.read(rows[part])


def draw_traits(folder: Path, work: Path) -> None:
    records, covariates = np.load(folder / "cohort" / "records.npz"), np.load(folder / "cohort" / "people.npz")["covariates"]
    drawn = {}
    with DosageStore.open(folder / "store") as store:
        for index, (name, trait) in enumerate(TRAITS.items()):
            rng = np.random.default_rng([SEED, index])
            chosen, effect = simulate.causal_effects(records["kind"], records["in_exon"], records["frequency"], min(trait.causal, records["kind"].size // 10), rng)
            effect = np.where(records["kind"][chosen] >= STRUCTURAL, trait.structural, 1.0) * effect
            order = np.argsort(chosen)
            genetic = np.zeros(covariates.shape[0])
            for part, codes in codes_of(store, chosen[order], np.arange(covariates.shape[0])):
                genetic += effect[order][part] @ codes.astype(np.float32)
            scale = np.sqrt(trait.heritability) / genetic.std()
            genetic = scale * (genetic - genetic.mean())
            values = simulate.liability(genetic, covariates[:, 0], covariates[:, 1], trait.heritability, rng)
            drawn |= {name: values if trait.cases is None else simulate.with_cases(values, trait.cases), f"genetic_{name}": genetic, f"scale_{name}": scale * simulate.CODES_PER_ALLELE}
            print("TRAIT", name, json.dumps(dataclasses.asdict(trait)), flush=True)
    work.mkdir(parents=True, exist_ok=True)
    np.savez(work / "traits.npz", **drawn)


@dataclasses.dataclass(frozen=True)
class Problem:
    """One trait of the cohort."""

    store: DosageStore
    training: np.ndarray
    test: np.ndarray
    covariates: np.ndarray
    values: np.ndarray
    genetic: np.ndarray
    records: dict[str, np.ndarray]
    trait: Trait
    scale: float | None
    """What the drawn effects per allele were multiplied by; None for the cohort's own trait, which doesn't say."""

    @property
    def kind(self) -> np.ndarray:
        return self.records["kind"]

    @classmethod
    @contextlib.contextmanager
    def open(cls, folder: Path, work: Path, trait: str, count: int | None) -> Iterator[Problem]:
        people = np.load(folder / "cohort" / "people.npz")
        traits = np.load(folder / "cohort" / "traits.npz" if trait == "quantitative" else work / "traits.npz")
        genetic = traits["genetic" if trait == "quantitative" else f"genetic_{trait}"]
        records = dict(np.load(folder / "cohort" / "records.npz"))
        with DosageStore.open(folder / "store") as store:
            yield cls(
                store=store, training=np.flatnonzero(people["training"])[:count], test=np.flatnonzero(~people["training"]), covariates=people["covariates"],
                values=traits[trait], genetic=genetic, records=records, trait=TRAITS.get(trait, Trait(causal=int(np.count_nonzero(records["effect"])))),
                scale=float(traits[f"scale_{trait}"]) if f"scale_{trait}" in traits else None,
            )

    def effect_scale(self) -> float:
        """What the drawn effects have to be multiplied by for the fit's unit, the log odds for a yes/no trait: ``scale``, for the cohort's own trait from
        the people outside the fit, since dosages are calibrated, so its genetic value has slope ``scale`` on them."""
        if self.scale is not None:
            return self.scale if self.trait.cases is None else self.scale * log_odds_per_liability(self.trait.cases)
        chosen, unscaled = np.flatnonzero(self.records["effect"]), np.zeros(self.test.size)
        for part, codes in codes_of(self.store, chosen, self.test):
            unscaled += self.records["effect"][chosen[part]] @ codes.astype(np.float64)
        return float(np.polyfit(unscaled / simulate.CODES_PER_ALLELE, self.genetic[self.test], 1)[0])

    def fitted(self, seed: int) -> stage2_wiring.FittedModels:
        """The package's fit, with whatever stands in for its parts at the time."""
        covariates = np.column_stack([np.ones(self.training.size), self.covariates[self.training]])
        return fitting.inside(self.store, self.training, covariates, self.values[self.training][:, None], seed=seed)


class Seen(Exception):
    """Raised where a fit has said what was asked of it, which ends it."""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("work", type=Path)
    given = parser.parse_args()
    draw_traits(given.folder, given.work)
