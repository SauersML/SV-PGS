"""Step ``measurement``: the imputed records' measurement model."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np

from all_of_us.people import read_cohort
from all_of_us.run import BATCHES, Run, write_json
from all_of_us.samples import read_samples
from sv_pgs._typing import F64Array, I64Array, NDArray, U8Array
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.dosage_store import CODES_PER_DOSAGE, DosageStore
from sv_pgs.finished import Unit

MEASUREMENT_MODEL_FILE = "measurement_model.npz"
_INT64_BYTES = np.dtype(np.int64).itemsize


def _group_code_moments(
    store: DosageStore, chromosome: str, columns: I64Array, column_groups: I64Array, group_count: int, budget: ComputeBudget,
) -> tuple[I64Array, I64Array]:
    """Per record of ``chromosome`` and group, the sum and sum of squares of the codes of ``columns`` (exact, in int64), from one read: half
    the host budget is the store's read-ahead, half each block's copies, over the budget's CPU threads."""
    first, last = store.chromosome_starts[(place := store.chromosomes.index(chromosome)) : place + 2].tolist()
    sums = np.zeros((last - first, group_count), dtype=np.int64)
    squares = np.zeros((last - first, group_count), dtype=np.int64)
    rows = max(1, int(budget.host_bytes // 2 // (columns.shape[0] * (1 + 2 * _INT64_BYTES))))
    ranges = [(start, min(start + rows, last)) for start in range(first, last, rows)]
    reader_budget = dataclasses.replace(budget, host_bytes=budget.host_bytes // 2)
    members = [np.flatnonzero(column_groups == group) for group in range(group_count)]
    # A code's square, exact in uint16 (255**2 < 2**16).
    # The 256 values of an 8-bit store code, the square lookup table.
    square_of = np.arange(256, dtype=np.uint16) ** 2
    threads = max(1, budget.cpu_threads)

    def moments(codes: U8Array, start: int, low: int, high: int) -> None:
        for group, member in enumerate(members):
            values = np.take(codes[low:high], member, axis=1)
            sums[start + low : start + high, group] = np.add.reduce(values, axis=1, dtype=np.int64)
            squares[start + low : start + high, group] = np.add.reduce(np.take(square_of, values), axis=1, dtype=np.int64)

    with ThreadPoolExecutor(max_workers=threads) as pool:
        for start, stop, codes in store.iter_codes(ranges, columns, reader_budget):
            step = -(-(stop - start) // threads)
            for _ in pool.map(lambda low: moments(codes, start - first, low, min(low + step, stop - start)), range(0, stop - start, step)):
                pass
    return sums, squares


def group_moments(counts: I64Array, sums: NDArray, squares: NDArray, unit: float = 1) -> tuple[list[F64Array], list[F64Array]]:
    """Each group's mean and variance of every record, from the ``sums`` and ``squares`` [records, groups] of its ``counts`` people's
    codes, ``unit`` codes to one. A group without people takes everybody's, which serve only its unfitted store samples."""
    means, variances = [], []
    for group, count in enumerate(counts):
        mean, second = (sums[:, group] / count, squares[:, group] / count) if count else (sums.sum(axis=1) / counts.sum(), squares.sum(axis=1) / counts.sum())
        means.append(mean / unit)
        variances.append(np.maximum(second - mean * mean, 0.0) / unit**2)
    return means, variances


def measurement_step(run: Run, directory: Path) -> dict[str, Any]:
    """The imputed records' measurement model: each ancestry group's, from its fitted people's codes and the reported r^2, pooled
    over the groups. The sums of each chromosome are kept until all are there, so a stopped run goes on with the next one."""
    samples = read_samples(run)
    cohort = read_cohort(run)
    store_directory = run.output("store", codes=False)
    column_groups = np.concatenate(samples.groups)
    fit_columns = np.sort(cohort.store_columns[cohort.fit_rows])
    groups, group_count = column_groups[fit_columns], len(samples.legend)
    with DosageStore.open(store_directory / "store") as store:
        chromosomes = store.chromosomes
        kept = {chromosome: Unit(directory / BATCHES / chromosome / "moments", {}) for chromosome in chromosomes}
        for chromosome in run.arriving("store", [chromosome for chromosome in chromosomes if kept[chromosome].record() is None]):
            sums, squares = _group_code_moments(store, chromosome, fit_columns, groups, group_count, run.budget)
            with kept[chromosome].make() as folder:
                np.savez(folder / "moments.npz", sums=sums, squares=squares)
    arrays = []
    for chromosome in chromosomes:
        with np.load(kept[chromosome].place / "moments.npz") as values:
            arrays.append((values["sums"], values["squares"]))
    sums, squares = map(np.concatenate, zip(*arrays))
    counts = np.bincount(groups, minlength=group_count).astype(np.int64)
    means, variances = group_moments(counts, sums, squares, CODES_PER_DOSAGE)
    reported = np.concatenate([np.load(store_directory / "reported" / f"{chromosome}.npy") for chromosome in chromosomes])
    models = [run.bindings.group_measurement_model(variance, reported) for variance in variances]
    # The fit takes one model over the store's records until it takes one per ancestry group.
    pooled = run.bindings.pooled_measurement_model(models, np.column_stack(means), np.column_stack(variances), counts)
    pooled.save(directory / MEASUREMENT_MODEL_FILE)
    write_json(directory / "certificate.json", {label: model.certificate for label, model in zip(samples.legend, models)})
    return {"records": int(reported.shape[0])}
