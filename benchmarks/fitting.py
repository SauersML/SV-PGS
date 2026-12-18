"""The package's fit as the benchmarks call it. When the package changes what a fit takes, it is changed here and nowhere else.

Import it where a script fits, not at its top, if the script chooses its threads or its version of the package first.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from sv_pgs import fit_model, stage2_wiring
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore


def kinds(values: np.ndarray) -> list[TraitType]:
    """The kind of each trait of ``values`` [people, traits]: one with two values is a yes/no trait."""
    return [TraitType.BINARY if np.unique(one[np.isfinite(one)]).size == 2 else TraitType.QUANTITATIVE for one in values.T]


def request(store: DosageStore, covariates: np.ndarray, values: np.ndarray, training: np.ndarray, **more: Any) -> fit_model.FitRequest:
    """A fit of the traits ``values`` [people, traits] on the people in ``training`` ([people], or [people, traits]), each with all
    ``covariates`` [people, k], without the intercept. Person i is the store's sample i. ``more`` has the ``work_dir``, the ``seed``
    and whatever else shall differ."""
    (people, traits), count = values.shape, covariates.shape[1]
    training = np.broadcast_to(training.reshape(people, -1), values.shape)
    return fit_model.FitRequest(**{
        "store": store, "store_columns": np.arange(people), "research_ids": tuple(f"person{person}" for person in range(people)),
        "covariates": covariates, "covariate_names": tuple(f"covariate{column}" for column in range(count)), "covariate_columns": np.ones((traits, count), dtype=bool),
        "targets": np.where(training, values, np.nan), "training": training, "model_names": tuple(f"trait{trait}" for trait in range(traits)), "trait_types": kinds(values),
        "log_variance_offset": None, "budget": detect_compute_budget(),
    } | more)


def inside(store: DosageStore, people: np.ndarray, covariates: np.ndarray, values: np.ndarray, *, seed: int, **more: Any) -> stage2_wiring.FittedModels | None:
    """The fit without its checks and without a model to save, for a script that looks inside or puts something of its own in place of a part.
    ``people`` are the store's samples, all in training, with their ``covariates``, the intercept among them, and ``values`` [people, traits]."""
    with tempfile.TemporaryDirectory(prefix="benchmark_fit_", ignore_cleanup_errors=True) as place:
        return stage2_wiring.fit_models(**{
            "store": store, "store_columns": people, "covariates": covariates, "covariate_columns": np.ones((values.shape[1], covariates.shape[1]), dtype=bool),
            "targets": values, "training": np.ones(values.shape, dtype=bool), "trait_types": kinds(values), "log_variance_offset": None, "budget": detect_compute_budget(),
            "work_dir": Path(place), "seed": seed, "draw_count": fit_model.DRAW_COUNT,
        } | more)
