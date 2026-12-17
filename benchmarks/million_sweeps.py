"""Seconds of one sweep over pieces (``sv_pgs.piece_sweeps``) with 1 and with 64 orders of one measured trait, by kernel.

    NUMBA_NUM_THREADS=32 OPENBLAS_NUM_THREADS=1 python -m benchmarks.million_sweeps OUT PEOPLE RECORDS

OUT is a folder of ``benchmarks.panel_cohort``. The genotypes are held as in a fit, the trait and the covariates are the cohort's, and the
prior is a made-up sparse one on 6 classes x 128 nodes. SETUP is a line on the packed genotypes, SWEEP one for each sweep: its seconds, the
machine's load, the seconds of each kernel, and the lowest fall of an order's objective (none may rise). A process's first sweep also makes
the pieces' tables, which all later ones share."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import sv_pgs  # noqa: F401 - before Numba's first launch: the package says how waiting threads wait
from sv_pgs import host_kernels, piece_sweeps, shared_codes, shared_rows
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.dosage_store import DosageStore
from sv_pgs.dual_solve import DualTileSource, covariate_whitener
from sv_pgs.host_kernels import one_processor_free
from sv_pgs.piece_sweeps import PIECE, Pieces, PieceSweeps, entering
from sv_pgs.shared_codes import SharedCodes
from sv_pgs.store_rows import StoreRowReader

BLOCK, CLASSES, NODES = 8192, 6, 128
cohort, people, records = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
clocks: dict[str, float] = {}


def clocked(start):
    def begin(kernel, *arguments):
        began = time.perf_counter()
        result = start(kernel, *arguments)
        clocks[kernel.__name__] = clocks.get(kernel.__name__, 0.0) + time.perf_counter() - began
        return result

    return begin


for module in (host_kernels, piece_sweeps, shared_codes, shared_rows):
    for name in ("launch", "_launch_blas"):
        if hasattr(module, name):
            setattr(module, name, clocked(getattr(module, name)))


def spent(began: float) -> dict:
    seconds = time.perf_counter() - began
    known = {name: round(value, 3) for name, value in sorted(clocks.items(), key=lambda item: -item[1]) if value >= 0.0005}
    clocks.clear()
    return {"seconds": round(seconds, 3), "load": round(os.getloadavg()[0], 1), "outside kernels": round(seconds - sum(known.values()), 3), **known}


began = time.perf_counter()
folder, cohort = cohort, cohort / "cohort"
stored, table = DosageStore.open(folder / "store"), np.load(cohort / "people.npz")
training = np.flatnonzero(table["training"])[:people]
assert training.size == people and stored.n_variants >= records
reader = StoreRowReader(stored)
codes = SharedCodes(records, people)
for start in range(0, records, 8192):
    codes.put(start, reader.read(np.arange(start, min(start + 8192, records))), training)
means = codes.sums / people
variances = codes.squares / people - means**2
varies = variances > 1e-9
scales = np.sqrt(np.where(varies, variances, 1.0))
bounds = [(start, min(start + BLOCK, records)) for start in range(0, records, BLOCK)]
tiles = [CodeBlockTile.from_rows(codes, np.arange(*bound), means[slice(*bound)], scales[slice(*bound)]) for bound in bounds]
members = np.flatnonzero(varies)
blocks = [np.arange(np.searchsorted(members, start), np.searchsorted(members, stop)) for start, stop in bounds]
print("SETUP", json.dumps({"people": people, "records": records, "vary": int(members.size), "gigabytes": round(codes.nbytes / 1e9, 2), "threads": host_kernels.numba.get_num_threads(),
                           "piece": PIECE, "nodes": NODES, "runs a group": round(float(codes.arrays.runs[-1]) / (codes.arrays.runs.size - 1), 1), "rows of parts a group": round(codes.arrays.table.shape[0] / (codes.arrays.runs.size - 1)),
                           "list entries a group": round(codes.arrays.person.size / (codes.arrays.runs.size - 1)), "seconds": round(time.perf_counter() - began, 1)}), flush=True)
clocks.clear()

covariates = np.column_stack([np.ones(people), table["covariates"][training]])
factor, ones = covariate_whitener(np, covariates), np.ones(people)
spanned = covariates @ factor
outcome = np.load(cohort / "traits.npz")["quantitative"][training]
residual = outcome - spanned @ (spanned.T @ outcome)
noise = float(residual @ residual) / people * 0.9
regressions = np.concatenate([tile.host_codes.back(spanned) for tile in tiles])
squares = people - np.einsum("jk,jk->j", regressions, regressions)[members]
grid = np.linspace(np.log(1e-9), np.log(1e-1), NODES)
weights = -0.5 * ((grid - np.log(1e-5) + 0.3 * np.arange(CLASSES)[:, None]) / 2.0) ** 2
density = weights - np.log(np.exp(weights).sum(axis=1, keepdims=True))
classes, sign = np.random.default_rng(3).integers(0, CLASSES, members.size), np.ones(members.size)
grids = np.broadcast_to(grid, density.shape)


def visits(seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng([9, seed])
    return [np.concatenate([rng.permutation(piece) for piece in np.split(own, range(PIECE, own.size, PIECE))]) for own in blocks]


def one_part(order: list[np.ndarray]):
    return entering(
        Pieces(order), masks=ones[None].copy(), residuals=residual[None].copy(), factors=[factor], log_density=density[None], grid=np.array(grids)[None],
        log_scale=np.zeros((members.size, 1)), squares=squares[:, None], mean=np.zeros((members.size, 1)), shift=np.zeros((members.size, 1)),
    )


class Source(DualTileSource):
    """What the pieces' tables are kept for."""


def swept(sweeps, count: int):
    sweeps.begin(np.full(count, noise))
    for (start, _stop), tile in zip(bounds, tiles):
        sweeps.step(start, tile)
    residuals, totals = sweeps.end()
    return (np.einsum("mn,mn->m", residuals, residuals) + totals[:, 1]) / (2.0 * noise) + totals[:, 0]


source, rose = Source(), 0
with one_processor_free():
    first = PieceSweeps(source, members, sign, classes, covariates, [one_part(visits(0))])
    for number in range(1, 4):  # the first makes the pieces' tables
        began = time.perf_counter()
        swept(first, 1)
        print("SWEEP", 1, "order, sweep", number, "with the tables" if number == 1 else "", json.dumps(spent(began)), flush=True)
    for count in (64, 1, 64):
        sweeps, before = PieceSweeps(source, members, sign, classes, covariates, [one_part(visits(order)) for order in range(count)]), None
        for number in range(1, 4):
            began = time.perf_counter()
            now = swept(sweeps, count)
            fall = float("nan") if before is None else float((before - now).min())
            rose += fall < -1e-9 * float(np.abs(now).max())
            before = now
            print("SWEEP", count, "orders, sweep", number, json.dumps(spent(began) | {"lowest fall": round(fall, 4)}), flush=True)
        del sweeps
print("JOB REACHED ITS END, objectives that rose:", rose, flush=True)
sys.exit(rose > 0)
