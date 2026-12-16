"""Step ``measurement``: the measurement model from the calibration pairs, and the store it recalibrates."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import dataclasses
from pathlib import Path
import shutil
from typing import Any, Sequence

import numpy as np

from all_of_us.people import read_cohort
from all_of_us.run import Run, write_json
from all_of_us.samples import read_samples
from sv_pgs._typing import F64Array, I64Array, NDArray, U8Array
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.dosage_store import CODES_PER_DOSAGE, Codec, DosageStore, MISSING_CODE, VARIANT_CLASS_LEGEND, read_manifest
from sv_pgs.feature_identity import IDENTITY_FILE
from sv_pgs.sample_ids import ResearchId
from sv_pgs.store_converter import assemble_half, write_store_manifest

MEASUREMENT_MODEL_FILE = "measurement_model.npz"
_INT64_BYTES = np.dtype(np.int64).itemsize
_FLOAT64_BYTES = np.dtype(np.float64).itemsize


def _group_code_moments(store: DosageStore, columns: I64Array, column_groups: I64Array, group_count: int, budget: ComputeBudget) -> tuple[I64Array, I64Array, I64Array]:
    """Per record and group, the count, sum and sum of squares of the codes of ``columns`` (exact, in int64), from one read: half
    the host budget is the store's read-ahead, half each block's copies, over the budget's CPU threads."""
    record_count = store.n_variants
    sums = np.zeros((record_count, group_count), dtype=np.int64)
    squares = np.zeros((record_count, group_count), dtype=np.int64)
    counts = np.bincount(column_groups, minlength=group_count).astype(np.int64)
    rows = max(1, int(budget.host_bytes // 2 // (columns.shape[0] * (1 + 2 * _INT64_BYTES))))
    ranges = [(start, min(start + rows, record_count)) for start in range(0, record_count, rows)]
    reader_budget = dataclasses.replace(budget, host_bytes=budget.host_bytes // 2)
    members = [np.flatnonzero(column_groups == group) for group in range(group_count)]
    # A code's square, exact in uint16 (255**2 < 2**16).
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
            for _ in pool.map(lambda low: moments(codes, start, low, min(low + step, stop - start)), range(0, stop - start, step)):
                pass
    return counts, sums, squares


def group_moments(counts: I64Array, sums: NDArray, squares: NDArray, unit: float = 1) -> tuple[list[F64Array], list[F64Array]]:
    """Each group's mean and variance of every record, from the ``sums`` and ``squares`` [records, groups] of its ``counts`` people's
    codes, ``unit`` codes to one. A group without people takes everybody's, which serve only its unfitted store samples."""
    means, variances = [], []
    for group, count in enumerate(counts):
        mean, second = (sums[:, group] / count, squares[:, group] / count) if count else (sums.sum(axis=1) / counts.sum(), squares.sum(axis=1) / counts.sum())
        means.append(mean / unit)
        variances.append(np.maximum(second - mean * mean, 0.0) / unit**2)
    return means, variances


def _group_calibration(run: Run, directory: Path, chromosomes: Sequence[str], pair_positions: Sequence[int]) -> Any:
    """The calibration moments of one group's pairs over every record, in record chunks that fit the host budget.

    Dosage and truth enter in dosage units, the truth NaN at a no-call.
    """
    rows = max(1, int(run.budget.host_bytes // 2 // (max(len(pair_positions), 1) * 2 * _FLOAT64_BYTES)))
    parts = []
    for chromosome in chromosomes:
        arrays = np.load(directory / "calibration" / f"{chromosome}.npz")
        dosage_codes, truth_codes = arrays["dosage"], arrays["truth"]
        for start in range(0, dosage_codes.shape[0], rows):
            dosage = dosage_codes[start : start + rows][:, pair_positions].astype(np.float64) / CODES_PER_DOSAGE
            truth_block = truth_codes[start : start + rows][:, pair_positions]
            truth = np.where(truth_block == MISSING_CODE, np.nan, truth_block.astype(np.float64) / CODES_PER_DOSAGE)
            parts.append(run.bindings.calibration_moments(dosage, truth))
    return run.bindings.concatenate_calibration_moments(parts)


class _StoredHalfCodes:
    """One half's stored codes of one chromosome, read by row slices as assemble_half reads a batch's codes."""

    def __init__(self, store: DosageStore, start: int, record_count: int) -> None:
        self._store = store
        self._start = start
        self.shape = (record_count, store.n_samples)

    def __getitem__(self, rows: slice) -> U8Array:
        return self._store.read_codes(self._start + rows.start, self._start + rows.stop)


def rewrite_recalibrated_store(
    source_root: Path, target_root: Path, scales: F64Array, groups: Sequence[I64Array], fill_directory: Path, codec: Codec, budget: ComputeBudget
) -> None:
    """The store again with every imputed half's codes recalibrated to D* (scales[record, group]).

    D* is computed from the stored codes. A long-read half is written through unchanged. The
    variant columns and loci are copied, and the MANIFEST records the recalibration.
    """
    manifest = read_manifest(source_root)
    with DosageStore.open(source_root) as source:
        halves = source.half_samples()
        measurements = list(source.manifest_attributes["half_measurements"])
        gates = dict(source.manifest_attributes["gates"])
        chromosomes, starts = source.chromosomes, source.chromosome_starts
    for half_index, measurement in enumerate(measurements):
        # assemble_half takes a kappa for each group up to the half's highest one.
        half_groups = int(groups[half_index].max()) + 1
        with DosageStore.open(source_root, half_indices=[half_index]) as half:
            for position, chromosome in enumerate(chromosomes):
                start, stop = int(starts[position]), int(starts[position + 1])
                assemble_half(
                    target_root, half_index, chromosome, [_StoredHalfCodes(half, start, stop - start)], groups[half_index],
                    scales[start:stop, :half_groups] if measurement == "imputed_dosage" else None,
                    np.load(fill_directory / f"{chromosome}.npy"), codec=codec, budget=budget,
                )
    # A resumed step writes over the copy that an interrupted attempt left.
    if (source_root / IDENTITY_FILE).exists():
        shutil.copy2(source_root / IDENTITY_FILE, target_root / IDENTITY_FILE)
    shutil.copytree(source_root / "variants", target_root / "variants", dirs_exist_ok=True)
    shutil.copytree(source_root / "loci", target_root / "loci", dirs_exist_ok=True)
    write_store_manifest(
        target_root,
        chromosomes=chromosomes,
        record_counts=manifest["record_counts"],
        chromosome_sites_md5=[manifest["sites_md5"][chromosome] for chromosome in chromosomes],
        half_sample_counts=manifest["half_sample_counts"],
        half_samples=halves,
        half_measurements=measurements,
        gates={**gates, "recalibration": "APPLIED"},
        recalibrated=True,
    )


def measurement_step(run: Run, directory: Path) -> dict[str, Any]:
    """The measurement model from the calibration pairs (``calibrating_pairs``), or its form without truth calls, and the store
    rewritten where it recalibrates the dosages."""
    samples = read_samples(run)
    cohort = read_cohort(run)
    store_directory = run.output("store")
    source_root = store_directory / "store"
    group_count = len(samples.legend)
    column_groups = np.concatenate(samples.groups)
    fit_columns = np.sort(cohort.store_columns[cohort.fit_rows])
    with DosageStore.open(source_root) as store:
        counts, sums, squares = _group_code_moments(store, fit_columns, column_groups[fit_columns], group_count, run.budget)
        strata = np.asarray(VARIANT_CLASS_LEGEND)[store.variant_table.variant_class]
        chromosomes = store.chromosomes
    group_means, group_variances = group_moments(counts, sums, squares, CODES_PER_DOSAGE)
    reported = np.concatenate([np.load(store_directory / "reported" / f"{chromosome}.npy") for chromosome in chromosomes])
    pair_groups = [int(samples.groups[pair[1]][pair[2]]) for pair in samples.pairs]
    results = []
    certificates = {}
    calibrated = []
    for group, label in enumerate(samples.legend):
        members = [position for position in samples.calibrating if pair_groups[position] == group]
        calibration = None
        if members:
            calibrated.append(label)
            calibration = run.bindings.calibration_pairs(
                sample_ids=tuple(ResearchId(samples.pairs[position][0]) for position in members),
                moments=_group_calibration(run, store_directory, chromosomes, members),
            )
        result = run.bindings.fit_measurement_model(calibration, group_means[group], group_variances[group], strata, reported_reliability=reported)
        results.append(result)
        certificates[label] = {"pairs_supplied": len(members), "calibration": samples.calibration, **dict(result.certificate)}
    scales = np.column_stack([np.asarray(result.scales, dtype=np.float64) for result in results])
    residual_variance = np.column_stack([np.asarray(result.residual_variance, dtype=np.float64) for result in results])
    np.savez(
        directory / "measurement.npz",
        groups=np.array(samples.legend),
        fit_row_counts=counts,
        scales=scales,
        residual_variance=residual_variance,
        log_reliability=np.column_stack([np.asarray(result.log_reliability, dtype=np.float64) for result in results]),
    )
    # The fit takes one model over the store's records until it takes one per ancestry group: the groups' models
    # pooled over the fit rows (its log reliability is the stacked D*'s r^2), as measurement_model defines it.
    pooled = run.bindings.pooled_measurement_model(results, np.column_stack(group_means), np.column_stack(group_variances), counts)
    pooled.save(directory / MEASUREMENT_MODEL_FILE)
    write_json(directory / "certificate.json", certificates)
    if calibrated:
        rewrite_recalibrated_store(source_root, directory / "store", scales, samples.groups, store_directory / "fill", run.config.codec, run.budget)
    return {
        "store": "measurement/store" if calibrated else "store/store",
        "recalibrated": bool(calibrated),
        "groups_with_calibration_pairs": calibrated,
        "calibration": samples.calibration,
    }
