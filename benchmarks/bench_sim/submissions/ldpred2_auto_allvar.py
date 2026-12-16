"""bench-sim submission: LDpred2-auto on every variant class, the all-variant arm of ldpred2_auto.py.

ldpred2_auto.py runs on SNVs at HapMap3's density, as published practice does, so part of its gap to a method that sees
every record is input, not method. This arm gets every class at a minor allele frequency of at least 1%
(``common_rows``). The GWAS, the LD window and the settings are ldpred2_auto.py's.

Only the band is built differently, since the correlations of so many variants fit neither in memory nor in one dgCMatrix.
The projected dosages are computed a row block at a time and kept while a column block's window reaches them. Each
column's correlations are streamed to one file (``write_band``), with the LD scores summed on the way, and
ldpred2_auto_allvar.R builds the compact SFBM from it. The structural part of a score is that of the TR and SV records.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import tempfile

import numpy as np

from benchmarks.bench_sim.submissions.ldpred2_auto import CHUNK, MINOR_ALLELE_FLOOR, WINDOW_CM, Model, covariate_basis, read_dosages

_SCRIPT = pathlib.Path(__file__).with_name("ldpred2_auto_allvar.R")


def common_rows(train) -> np.ndarray:
    """Every record of minor allele frequency >= 1%, ordered by genetic position."""
    frequency = np.empty(train.n_variants)
    for start in range(0, train.n_variants, CHUNK):
        rows = np.arange(start, min(start + CHUNK, train.n_variants))
        frequency[rows] = read_dosages(train, rows).mean(axis=1) / 2.0
    rows = np.flatnonzero(np.minimum(frequency, 1.0 - frequency) >= MINOR_ALLELE_FLOOR)
    cm = np.asarray(train.variants["cm"], dtype=np.float64)[rows]
    return rows[np.argsort(cm, kind="stable")]


def gemm_nt(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """left @ right.T in the inputs' precision; on the GPU (CuPy), equal to rounding, when BASELINES_GPU=1."""
    if os.environ.get("BASELINES_GPU") == "1":
        import cupy as cp
        product = cp.asnumpy(cp.asarray(left) @ cp.asarray(right).T)
        cp.get_default_memory_pool().free_all_blocks()
        return product
    return left @ right.T


class Adjuster:
    """The projection P off C = [1, covariates] and the GWAS on P X, P y (as ldpred2_auto.marginal_statistics)."""

    def __init__(self, train) -> None:
        count = train.n_samples
        basis = covariate_basis(train)
        self.basis32 = basis.astype(np.float32)
        phenotype = np.asarray(train.phenotype, dtype=np.float64)
        self.residual = phenotype - basis @ (basis.T @ phenotype)
        self.degrees = count - basis.shape[1] - 1
        self.train = train

    def block(self, rows: np.ndarray):
        """Dosage means, b, se, |P x|^2 and the unit-norm projected dosages (float32) of the records `rows`."""
        dosages = read_dosages(self.train, rows)
        means = dosages.mean(axis=1, dtype=np.float64)
        projected = dosages - (dosages @ self.basis32) @ self.basis32.T
        del dosages
        squares = np.einsum("ij,ij->i", projected, projected, dtype=np.float64)
        cross = projected.astype(np.float64) @ self.residual
        beta = cross / squares
        se = np.sqrt((self.residual @ self.residual - beta * cross) / (self.degrees * squares))
        projected /= np.sqrt(squares).astype(np.float32)[:, None]
        return means, beta, se, squares, projected


def write_band(train, rows: np.ndarray, folder: pathlib.Path):
    """Streams the 3 cM band of the projected dosages' correlations to folder/ld_values.bin, column by column.

    Column j holds rows lo[j] .. hi[j] - 1 (float32, diagonal exactly 1). Returns means, b, se, lo, hi, LD scores."""
    total = rows.shape[0]
    cm = np.asarray(train.variants["cm"], dtype=np.float64)[rows]
    lo = np.searchsorted(cm, cm - WINDOW_CM, side="left")
    hi = np.searchsorted(cm, cm + WINDOW_CM, side="right")
    adjuster = Adjuster(train)
    means, beta, se, scores = (np.empty(total) for _ in range(4))
    cache: dict[int, np.ndarray] = {}
    with open(folder / "ld_values.bin", "wb") as handle:
        for c0 in range(0, total, CHUNK):
            c1 = min(c0 + CHUNK, total)
            r0, r1 = int(lo[c0]), int(hi[c1 - 1])
            for index in [key for key in cache if (key + 1) * CHUNK <= r0]:
                del cache[index]
            for index in range(r0 // CHUNK, (r1 - 1) // CHUNK + 1):
                if index not in cache:
                    part = slice(index * CHUNK, min((index + 1) * CHUNK, total))
                    means[part], beta[part], se[part], _, cache[index] = adjuster.block(rows[part])
            columns = cache[c0 // CHUNK]
            # products[k, i - r0] = r(c0 + k, i) for i in [r0, r1)
            products = np.hstack([gemm_nt(columns, cache[index][max(r0 - index * CHUNK, 0) : r1 - index * CHUNK])
                                  for index in range(r0 // CHUNK, (r1 - 1) // CHUNK + 1)])
            within = np.arange(c1 - c0)
            products[within, np.arange(c0, c1) - r0] = 1.0
            position = np.arange(r0, r1)[None, :]
            inside = (position >= lo[c0:c1, None]) & (position < hi[c0:c1, None])
            values = products[inside]
            handle.write(values.astype("<f4").tobytes())
            scores[c0:c1] = np.where(inside, products.astype(np.float64) ** 2, 0.0).sum(axis=1)
            del products, inside, values
    return means, beta, se, lo, hi, scores


def posterior_effects(train, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The training dosage means and LDpred2-auto's posterior mean effects of the records `rows` (rising in cM)."""
    # on a network scratch TMPDIR, files the R session's forked workers still hold open linger as .nfs entries for a
    # while after it exits; a directory that cannot be removed yet must not discard a finished fit
    with tempfile.TemporaryDirectory(prefix="ldpred2_allvar_", dir=os.environ.get("TMPDIR"),
                                     ignore_cleanup_errors=True) as directory:
        folder = pathlib.Path(directory)
        means, beta, se, lo, hi, scores = write_band(train, rows, folder)
        np.column_stack([beta, se]).astype("<f8").tofile(folder / "sumstats.bin")
        lo.astype("<i4").tofile(folder / "ld_lo.bin")
        hi.astype("<i4").tofile(folder / "ld_hi.bin")
        scores.astype("<f8").tofile(folder / "ld_scores.bin")
        (folder / "meta.txt").write_text(f"{rows.shape[0]} {train.n_samples} {int(train.cores)} {CHUNK}\n")
        single = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        subprocess.run(["Rscript", str(_SCRIPT), str(folder)], check=True, env=os.environ | single)
        return means, np.fromfile(folder / "beta.bin", dtype="<f8")


def fit(train) -> Model:
    rows = common_rows(train)
    structural = (np.asarray(train.variants["cls"])[rows] >= 2).astype(np.float64)
    means, effects = posterior_effects(train, rows)
    return Model(rows, means, effects, structural)
