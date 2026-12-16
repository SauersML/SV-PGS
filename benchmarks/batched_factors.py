"""Many small positive definite matrices at once, made, factored and solved: on a CUDA card and on processors.

    uv run --extra gpu python -m benchmarks.batched_factors > times.tsv

A block of p records whose genotypes are kept as r directions V (p x r, float32) is solved through one r x r matrix M = I + V'WV, with W a
positive weight for each record. This times the three steps for N such blocks: ``form`` makes every M from its V and W, ``factor`` is the
Cholesky factor of each, ``solve`` solves each with its columns. The numbers are made up; only the sizes matter. On processors every block is one
task with one BLAS thread. On a card the blocks go through CUDA's batched routines, or one after the other. Every time is printed.
"""
from __future__ import annotations

import argparse
import ctypes
import platform
import statistics
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numba
import numpy as np
from numba.extending import get_cython_function_address
from threadpoolctl import threadpool_limits

from benchmarks.summarize import read_table, table_text

SIZES = ((200, 100), (200, 2_000), (500, 100), (500, 2_000), (1_000, 100), (1_000, 500), (2_000, 100))
"""(r, N): matrices of at most 4 GB in float64."""
COLUMNS = (3, 100)
"""The columns of a solve: a curvature's in most rounds, and in its largest."""
RECORDS = 4
"""Records of a block for each direction kept."""
DISTINCT = 4
"""Blocks with numbers of their own; the others take them in turn."""
REPEATS = 3
STEPS = ("form", "factor", *(f"solve {columns}" for columns in COLUMNS))
TIMES = ("on", "workers", "way", "precision", "size", "matrices", "records", "step", "repeat", "seconds", "error")
SUMMARY = ("precision", "size", "matrices", "step", "card", "way", "card_seconds", "processor", "workers", "processor_seconds", "times_faster")


def _routine(library: str, name: str, arguments: int) -> Any:
    """SciPy's BLAS or LAPACK routine as a pointer that Numba calls without Python's lock."""
    return ctypes.CFUNCTYPE(None, *[ctypes.c_void_p] * arguments)(get_cython_function_address(f"scipy.linalg.cython_{library}", name))


def _host_steps(letter: str) -> tuple[Callable, Callable, Callable]:
    """form(V, W^1/2, M), factor(M, L) and solve(L, B, X) for the precision of BLAS ``letter``, a matrix to a task. A symmetric matrix has only the
    triangle BLAS calls lower, and B and X hold a column in each row."""
    syrk, potrf, potrs = _routine("blas", f"{letter}syrk", 10), _routine("lapack", f"{letter}potrf", 5), _routine("lapack", f"{letter}potrs", 8)
    lower, plain = np.array([ord("L")], dtype=np.uint8), np.array([ord("N")], dtype=np.uint8)

    @numba.njit(parallel=True, nogil=True)
    def form(directions, roots, out):
        size, records = np.array([out.shape[1]], dtype=np.int32), np.array([directions.shape[1]], dtype=np.int32)
        one, zero = np.ones(1, dtype=out.dtype), np.zeros(1, dtype=out.dtype)
        for block in numba.prange(out.shape[0]):
            given, target = directions[block % directions.shape[0]], out[block]
            scaled = np.empty(given.shape, dtype=out.dtype)
            for record in range(given.shape[0]):
                for direction in range(given.shape[1]):
                    scaled[record, direction] = roots[block, record] * given[record, direction]
            syrk(
                lower.ctypes, plain.ctypes, size.ctypes, records.ctypes, one.ctypes, scaled.ctypes, size.ctypes, zero.ctypes, target.ctypes, size.ctypes,
            )
            for direction in range(target.shape[0]):
                target[direction, direction] += 1.0

    @numba.njit(parallel=True, nogil=True)
    def factor(matrices, out):
        size = np.array([out.shape[1]], dtype=np.int32)
        failed = 0
        for block in numba.prange(out.shape[0]):
            target, info = out[block], np.zeros(1, dtype=np.int32)
            target[:] = matrices[block]
            potrf(lower.ctypes, size.ctypes, target.ctypes, size.ctypes, info.ctypes)
            failed += info[0] != 0
        return failed

    @numba.njit(parallel=True, nogil=True)
    def solve(factors, right, out):
        size, columns = np.array([out.shape[2]], dtype=np.int32), np.array([out.shape[1]], dtype=np.int32)
        failed = 0
        for block in numba.prange(out.shape[0]):
            target, held, info = out[block], factors[block], np.zeros(1, dtype=np.int32)
            target[:] = right[block]
            potrs(lower.ctypes, size.ctypes, columns.ctypes, held.ctypes, size.ctypes, target.ctypes, size.ctypes, info.ctypes)
            failed += info[0] != 0
        return failed

    return form, factor, solve


class _Host:
    """The steps on processors. The arrays stay from one repeat to the next, as in a fit: the first round alone pays for the pages."""

    way = "a block to a worker"
    matrices: np.ndarray | None = None

    def __init__(self, dtype: Any) -> None:
        self.dtype = dtype
        self.form_all, self.factor_all, self.solve_all = _host_steps("s" if dtype is np.float32 else "d")

    def ready(self, directions: np.ndarray, roots: np.ndarray, right: np.ndarray) -> None:
        if self.matrices is None:
            self.directions, self.roots, self.right = directions, roots.astype(self.dtype), right.astype(self.dtype)
            count, size = right.shape[0], right.shape[2]
            self.matrices, self.factors = (np.empty((count, size, size), dtype=self.dtype) for _ in range(2))
            self.solved = np.empty_like(self.right)

    def release(self) -> None:
        """Nothing: the next repeat uses the same arrays."""

    def form(self) -> None:
        self.form_all(self.directions, self.roots, self.matrices)

    def factor(self) -> None:
        if self.factor_all(self.matrices, self.factors):
            raise np.linalg.LinAlgError("a matrix is not positive definite")

    def solve(self, columns: int) -> None:
        if self.solve_all(self.factors, self.right[:, :columns], self.solved[:, :columns]):
            raise np.linalg.LinAlgError("a solve was refused")

    def wait(self) -> None:
        """Nothing runs on after a step returns."""

    def error(self, columns: int) -> float:
        """The largest ||M X - B|| / ||B|| of the distinct blocks, in float64."""
        return _error([(np.triu(matrix), right[:columns], solved[:columns]) for matrix, right, solved in zip(self.matrices[:DISTINCT], self.right, self.solved)])


class _Card:
    """The steps on the first CUDA card, with the numbers already there."""

    def __init__(self, xp: Any, dtype: Any, batched: bool) -> None:
        self.xp, self.dtype, self.batched, self.way = xp, dtype, batched, "batched" if batched else "one after the other"

    def ready(self, directions: np.ndarray, roots: np.ndarray, right: np.ndarray) -> None:
        self.directions, self.roots = self.xp.asarray(directions), self.xp.asarray(roots, dtype=self.dtype)
        self.right = self.xp.asarray(right.transpose(0, 2, 1), dtype=self.dtype)
        self.matrices = self.xp.zeros((right.shape[0], right.shape[2], right.shape[2]), dtype=self.dtype)
        self.identity = self.xp.eye(right.shape[2], dtype=self.dtype)
        self.factors = self.solved = None

    def release(self) -> None:
        """The card's memory for the other way."""
        self.matrices = self.factors = self.solved = self.right = None
        self.xp.get_default_memory_pool().free_all_blocks()

    def form(self) -> None:
        count, (_, records, size) = self.roots.shape[0], self.directions.shape
        together = max(2**30 // (records * size * np.dtype(self.dtype).itemsize), 1) if self.batched else 1
        for first in range(0, count, together):
            blocks = np.arange(first, min(first + together, count))
            given = self.directions[int(blocks[0]) % DISTINCT] if len(blocks) == 1 else self.directions[self.xp.asarray(blocks % DISTINCT)]
            scaled = given.astype(self.dtype) * (self.roots[first] if len(blocks) == 1 else self.roots[first : first + len(blocks)])[..., None]
            self.matrices[first : first + len(blocks)] = self.xp.matmul(scaled.swapaxes(-1, -2), scaled) + self.identity

    def factor(self) -> None:
        linalg = self.xp.linalg
        self.factors = linalg.cholesky(self.matrices) if self.batched else [linalg.cholesky(matrix) for matrix in self.matrices]

    def solve(self, columns: int) -> None:
        from cupyx.scipy.linalg import solve_triangular

        if self.batched:
            half = solve_triangular(self.factors, self.right[:, :, :columns], lower=True)
            self.solved = solve_triangular(self.factors, half, lower=True, trans=1)
        else:
            # A factor is row-major: its transpose is the column-major triangle the card takes without a copy.
            halves = (solve_triangular(factor.T, right[:, :columns], trans=1) for factor, right in zip(self.factors, self.right))
            self.solved = [solve_triangular(factor.T, half) for factor, half in zip(self.factors, halves)]

    def wait(self) -> None:
        self.xp.cuda.get_current_stream().synchronize()

    def error(self, columns: int) -> float:
        """As ``_Host.error``."""
        return _error([
            (np.triu(self.matrices[block].get()), self.right[block, :, :columns].get().T, self.solved[block].get().T) for block in range(DISTINCT)
        ])


def _error(systems: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> float:
    errors = []
    for upper, right, solved in systems:
        matrix = (upper + np.triu(upper, 1).T).astype(np.float64)
        errors.append(np.linalg.norm(solved.astype(np.float64) @ matrix - right) / np.linalg.norm(right))
    return float(max(errors))


def _processor() -> str:
    known = Path("/proc/cpuinfo")
    names = [line.split(":", 1)[1].strip() for line in known.read_text().splitlines() if line.startswith("model name")] if known.exists() else []
    return names[0] if names else platform.processor()


def _rows(side: Any, on: str, workers: int | str, size: int, matrices: int, repeat: int | None) -> Iterator[dict[str, object]]:
    """The steps' times once; nothing with ``repeat`` None, the round that compiles."""
    known = {"on": on, "workers": workers, "way": side.way, "precision": np.dtype(side.dtype).name, "size": size, "matrices": matrices, "records": RECORDS * size}
    for step, work, columns in (("form", side.form, None), ("factor", side.factor, None), *((f"solve {columns}", side.solve, columns) for columns in COLUMNS)):
        side.wait()
        started = time.perf_counter()
        work() if columns is None else work(columns)
        side.wait()
        seconds = time.perf_counter() - started
        if repeat is not None:
            yield {**known, "step": step, "repeat": repeat, "seconds": seconds, "error": None if columns is None else side.error(columns)}


def measure(sizes: tuple[tuple[int, int], ...], workers: int) -> Iterator[dict[str, object]]:
    """Every time: at each size the sides take turns, so that a change of the machine meets all of them."""
    try:
        import cupy
    except ImportError:
        cupy = None
    numba.set_num_threads(workers)
    threadpool_limits(1)
    generator = np.random.default_rng(1)
    for size, matrices in sizes:
        records = RECORDS * size
        directions = generator.standard_normal((DISTINCT, records, size), dtype=np.float32) / np.float32(np.sqrt(records))
        roots = np.exp(0.5 * generator.standard_normal((matrices, records)))
        right = generator.standard_normal((matrices, max(COLUMNS), size))
        for dtype in (np.float64, np.float32):
            sides: list[tuple[Any, str, int | str]] = [(_Host(dtype), _processor(), workers)]
            if cupy is not None:
                card = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()
                sides += [(_Card(cupy, dtype, batched), card, "") for batched in (True, False)]
            for repeat in (None, *range(REPEATS)):
                for side, on, count in sides if repeat is None or repeat % 2 else sides[::-1]:
                    side.ready(directions, roots, right)
                    try:
                        yield from _rows(side, on, count, size, matrices, repeat)
                    except (ValueError, NotImplementedError, MemoryError) as error:
                        print(f"{on}, {side.way}, {matrices} x {size}, {np.dtype(dtype).name}: {type(error).__name__}: {error}", file=sys.stderr)
                    side.release()


def tables(folder: Path) -> dict[str, str]:
    """``summary.tsv``: each card, by the faster way of each step, against each number of workers. The times are medians of the repeats."""
    found: dict[tuple[str, ...], dict[tuple[str, str, str], dict[str, list[float]]]] = {}
    for row in read_table(folder / "times.tsv", TIMES):
        side = found.setdefault((row["precision"], row["size"], row["matrices"]), {}).setdefault((row["on"], row["workers"], row["way"]), {})
        side.setdefault(row["step"], []).append(float(row["seconds"]))
    rows = []
    for (precision, size, matrices), sides in found.items():
        taken: dict[tuple[str, str], dict[str, tuple[float, str]]] = {}
        for (on, workers, way), times in sides.items():
            fastest = taken.setdefault((on, workers), {})
            for step, seconds in times.items():
                fastest[step] = min(fastest.get(step, (float("inf"), "")), (statistics.median(seconds), way))
        for fastest in taken.values():
            fastest["all"] = sum(fastest[step][0] for step in STEPS), "the faster of each step"
        rows += [
            {"precision": precision, "size": size, "matrices": matrices, "step": step, "card": card, "way": fast[step][1], "card_seconds": fast[step][0],
             "processor": on, "workers": workers, "processor_seconds": slow[step][0], "times_faster": slow[step][0] / fast[step][0]}
            for step in (*STEPS, "all") for (card, none), fast in taken.items() if not none for (on, workers), slow in taken.items() if workers
        ]
    return {"summary.tsv": table_text(SUMMARY, rows)} if rows else {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=max(numba.get_num_threads() - 1, 1), help="processors to use; one is left free unless given")
    parser.add_argument("--largest", type=int, default=max(size for size, _matrices in SIZES), help="the largest size of a matrix")
    given = parser.parse_args()
    print("\t".join(TIMES), flush=True)
    for line in measure(tuple(pair for pair in SIZES if pair[0] <= given.largest), given.workers):
        print(table_text(TIMES, [line]).splitlines()[1], flush=True)
