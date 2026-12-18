"""Measured traits with a few strong records on top of many weak ones, on a cohort that is there already.

    python -m benchmarks.averages.strong_on_weak COHORT STORE OUT

COHORT is a folder of ``law_test`` or of ``panel_cohort``, STORE its genotypes. OUT is a new folder that ``learn_on_genotypes`` takes for COHORT: links to its people and records, and the traits
``away`` and ``within``. A law may be learned on a first part of the genome before it sees the rest (``law_learning.growing``, ``--first``). No strong record of ``away`` is near that part, so the first
law knows of none. All those of ``within`` are in it, so the first law takes the whole genome to be full of them. The weak records are the same in both. A genetic value is that of the dosages.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks import simulate
from benchmarks.panel_cohort import SV_SCALE, SV_WEIGHT
from benchmarks.prior_regions import SEED, codes_of
from sv_pgs.dosage_store import DosageStore
from sv_pgs.law_learning import FIRST, growing
from sv_pgs.piece_sweeps import PIECE

STRONG, WEAK = 15, 20_000
OF_STRONG, OF_WEAK = 0.06, 0.14
"""What all of them explain of a trait. Among 100,000 people a strong record stands 20 standard errors from zero, and a weak one's effect is about as large as its error."""
COMMON = 0.05
"""The least frequency of a strong record's rarer allele."""
NEAR, FAR = 2, 12
"""How many pieces from the middle of a run of the first part a strong record is, at most or at least. A run reaches 4 to each side; the fit cuts its pieces a little differently, since every block of it begins one."""


def distances(records: int) -> np.ndarray:
    """How many pieces each record is from the middle of the nearest run of the first part."""
    pieces = np.array(growing(records // PIECE, FIRST)[0])
    if pieces.size != FIRST:
        raise SystemExit(f"{records:,} records are too few: their law is learned from all of them at once")
    runs = np.split(pieces, np.flatnonzero(np.diff(pieces) > 1) + 1)
    middles = np.array([run.mean() + 0.5 for run in runs])
    return np.abs(np.arange(records)[:, None] / PIECE - middles).min(axis=1)


def value_of(store: DosageStore, chosen: np.ndarray, effects: np.ndarray, people: int, explained: float, alike: bool) -> np.ndarray:
    """Everybody's sum over the ``chosen`` records, which explains ``explained``. ``alike``: ``effects`` are per standard deviation of a record and not per allele."""
    order, total = np.argsort(chosen), np.zeros(people)
    for part, codes in codes_of(store, chosen[order], np.arange(people)):
        dosages = codes.astype(np.float32)
        per_code = effects[order[part]] / (dosages.std(axis=1) if alike else 1.0)
        total += per_code.astype(np.float32) @ dosages
    return np.sqrt(explained) / total.std() * (total - total.mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("out", type=Path)
    given = parser.parse_args()
    given.out.mkdir(parents=True)
    for name in ("people.npz", "records.npz"):
        (given.out / name).symlink_to((given.cohort / name).resolve())
    records, covariates = np.load(given.cohort / "records.npz"), np.load(given.cohort / "people.npz")["covariates"]
    kind, frequency, people = records["kind"], records["frequency"], covariates.shape[0]
    common, apart = np.minimum(frequency, 1.0 - frequency) > COMMON, distances(kind.size)
    traits = {}
    simulate.CAUSAL_WEIGHT, simulate.EFFECT_SCALE = SV_WEIGHT, SV_SCALE  # a panel's records are of three kinds more than simulated ones
    with DosageStore.open(given.store) as store:
        weak = value_of(store, *simulate.causal_effects(kind, records["in_exon"], frequency, WEAK, np.random.default_rng([SEED, 0])), people, OF_WEAK, alike=False)
        for index, (name, where) in enumerate({"away": apart > FAR, "within": apart < NEAR}.items(), start=1):
            rng = np.random.default_rng([SEED, index])
            chosen = rng.choice(np.flatnonzero(common & where), STRONG, replace=False)
            genetic = weak + value_of(store, chosen, rng.choice([-1.0, 1.0], STRONG), people, OF_STRONG, alike=True)
            traits |= {name: simulate.liability(genetic, covariates[:, 0], covariates[:, 1], OF_STRONG + OF_WEAK, rng), f"genetic_{name}": genetic}
            print("TRAIT", name, json.dumps({"strong": np.sort(chosen).tolist(), "genetic variance": round(float(genetic.var()), 4)}), flush=True)
    np.savez(given.out / "traits.npz", **traits)


if __name__ == "__main__":
    main()
