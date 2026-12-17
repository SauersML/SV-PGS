"""What Stage 0 (``product_statistics``) keeps of the genotypes of one training set, and its file."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sv_pgs.data import TieMap

STATISTICS = "statistics.npz"


@dataclass(frozen=True, slots=True)
class GenotypeSufficientStatistics:
    """An active record varies in the training set, and not only as the covariates do. A column stands for a group of copies (``tie_map``): X_j are its
    representative's codes with mean 0 and population SD 1. C are the covariates, intercept included, Y the targets, and P takes off what
    the covariates explain."""

    sample_count: int
    active_rows: NDArray[np.int64]
    """The active records' store rows; ``means`` and ``scales`` are of their signed codes."""
    means: NDArray[np.float64]
    scales: NDArray[np.float64]
    tie_map: TieMap
    block_boundaries: NDArray[np.int64]
    """The first column of each block, and the number of columns."""
    chromosome_starts: NDArray[np.int64]
    """The first column of each chromosome."""
    score: NDArray[np.float64]
    """X' P Y [columns, targets]."""
    covariate_cross: NDArray[np.float64]
    """X' C [columns, covariates]."""
    diagonal: NDArray[np.float64]
    """The diagonal of X' P X / n."""
    square_columns: NDArray[np.float64]
    """An estimate of sum_i (X_i' P X_j)^2 over every column i."""
    covariate_gram_pseudo_inverse: NDArray[np.float64]
    """(C' C)^+"""
    covariate_rank: int
    covariate_target: NDArray[np.float64]
    target_gram: NDArray[np.float64]

    def blocks(self) -> list[slice]:
        """Each block's columns."""
        return [slice(first, last) for first, last in zip(self.block_boundaries[:-1].tolist(), self.block_boundaries[1:].tolist())]


def record_bytes(records: int, products: int) -> int:
    """The most the arrays of ``records`` active records take, with ``products`` covariates and targets: eight numbers a record beside
    the products with them."""
    return np.dtype(np.float64).itemsize * records * (8 + products)


def save_statistics(directory: Path, statistics: GenotypeSufficientStatistics) -> None:
    """Every field with its dtype and exact values, the tie map as its three arrays, never a pickle."""
    ties = statistics.tie_map
    arrays = {each.name: np.asarray(getattr(statistics, each.name)) for each in fields(statistics) if each.name != "tie_map"}
    np.savez(directory / STATISTICS, **arrays, tie_kept=ties.kept_indices, tie_reduced=ties.original_to_reduced, tie_signs=ties.signs)


def load_statistics(directory: Path) -> GenotypeSufficientStatistics:
    """The statistics ``save_statistics`` wrote in ``directory``."""
    with np.load(directory / STATISTICS, allow_pickle=False) as saved:
        arrays: dict[str, Any] = {name: saved[name] for name in saved.files}
    ties = TieMap(arrays.pop("tie_kept"), arrays.pop("tie_reduced"), arrays.pop("tie_signs"))
    counts = {name: int(arrays.pop(name)) for name in ("sample_count", "covariate_rank")}
    return GenotypeSufficientStatistics(**arrays, **counts, tie_map=ties)
