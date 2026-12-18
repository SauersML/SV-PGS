"""Is a yes/no trait better fitted with its own likelihood, or as if its zeros and ones were measurements? An experiment of ``benchmarks.run``.

    uv run --with msprime python -m benchmarks.run likelihood --settings plain predictive missing --seeds 0-7 --limit 3600 --workers 4 --threads 4 --out FOLDER

A setting is what the covariates say, how many records act and the share of cases, such as ``missing sparse 0.01``; a part of it, such as ``missing`` or ``0.01``, means all that have it.
``plain``: no covariate says anything about the trait. ``predictive``: age, sex and the years somebody was observed explain a third of the liability. ``missing``: the same, and ``MISSING``
of the people in training are left out, more often those observed for few years.

People, records and effects are those of ``drivers.simulate``, and a case is a person whose liability is above the level that gives the share of cases. At every share a seed has the same
people, effects and noise. ``package`` fits the zeros and ones as a yes/no trait, ``as_numbers`` as a measured one: the same commit, people, records and covariates.
"""
from __future__ import annotations

import dataclasses
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from benchmarks import drivers
from benchmarks.studies import RISKS, Study

METHODS = "package", "as_numbers"
COLUMNS = RISKS
CALIBRATION = 1_000
"""The held-out people on whom a study would calibrate its risks, as many as in the first run of this comparison. The others judge."""
COVARIATES = "plain", "predictive", "missing"
CAUSAL = {"sparse": 0.005, "infinitesimal": 1.0}
"""The share of the records that act: the two ends of its range in ``drivers.KNOBS``."""
SHARES = "0.005", "0.01", "0.02", "0.05", "0.1", "0.2"
"""Of cases: 50 to 2,000 of the people in training. A trait with few cases takes longest."""
KNOBS = {
    "people": 10_000, "records": 6_000, "heritability": 0.05, "sv_variance": None, "frequency_power": -0.5, "density": 1_000, "cases": 0.0, "annotation": 0.0, "sv_error": 0.3, "minority": 0.33,
    "traits": 1,
}
"""The study of ``drivers.simulate``, all but ``causal``: as many records as ``drivers.KNOBS`` has at most, a heritability that one region of so many can have, effects half way between alike
per allele and alike per standard deviation, SVs drawn like all others, no annotation that says anything, and the middle of the range for the SVs' errors and the smaller populations."""
EFFECTS = np.array([0.5, 0.25, 0.3])
"""What a standard deviation of age, sex and years adds to the liability, whose genetic part and noise have variance 1 together on average: a third of the whole, as years go with age."""
MISSING = 0.15
"""Of the people in training, chosen by hand: the first run of this comparison left out as many."""


def settings(text: str) -> list[str]:
    names = [f"{said} {kind} {share}" for share, said, kind in product(SHARES, COVARIATES, CAUSAL)]
    found = [name for name in names if set(text.split()) <= set(name.split())]
    if not found:
        raise SystemExit(f"no setting has all of {text!r}: it takes {', '.join((*COVARIATES, *CAUSAL, *SHARES))}")
    return found


def standard(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / values.std()


def study(name: str, seed: int, data: Path | None) -> Study:
    said, kind, share = name.split()
    base = drivers.simulate(KNOBS | {"causal": CAUSAL[kind]}, seed)
    # ``simulate`` has the streams 0 to 5 of a seed.
    draws, people = np.random.default_rng([drivers.SEED, seed, 6]), len(base.traits)
    age, sex = (standard(column) for column in base.covariates.T[:2])
    # Most are observed for a few years and some for many, older people for longer.
    years = standard(np.exp(0.6 * (0.4 * age + np.sqrt(1 - 0.4**2) * draws.standard_normal(people))))
    noise, held = np.sqrt(1 - KNOBS["heritability"]), draws.logistic(size=people) + years
    known = base.genetic[:, 0] + (0.0 if said == "plain" else np.column_stack([age, sex, years]) @ EFFECTS)
    liability = known + noise * draws.standard_normal(people)
    level = np.quantile(liability, 1 - float(share))
    kept = np.ones(people, dtype=bool)
    if said == "missing":
        kept[: base.training] = held[: base.training] >= np.quantile(held[: base.training], MISSING)
    return dataclasses.replace(
        base, codes=base.codes[:, kept], genotypes=base.genotypes[:, kept], covariates=np.column_stack([base.covariates, years])[kept], training=int(kept[: base.training].sum()),
        traits=(liability > level).astype(float)[kept, None], genetic=base.genetic[kept], risk=ndtr((known - level) / noise)[kept, None],
        calibration=CALIBRATION,
    )
