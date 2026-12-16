"""The measurement arm "truth": every record observed at its true genotype, so that nothing is lost to imputation.

    python -m benchmarks.bench_sim.measurement_truth --dir <cohort/chr22>

Writes observed_truth.npy, the codes (dosage x 127), and imputation_truth.npz, r2 = 1 for every record. What a method then
falls short of the oracle is its own.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmarks.bench_sim.records import STREAM_ROWS
from sv_pgs.dosage_store import CODES_PER_DOSAGE


def write_truth_arm(folder: Path) -> None:
    truth, partial = np.load(folder / "truth_G.npy", mmap_mode="r"), folder / "observed_truth.npy.partial"
    observed = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8, shape=truth.shape)
    for first in range(0, truth.shape[0], STREAM_ROWS):
        observed[first:first + STREAM_ROWS] = np.asarray(truth[first:first + STREAM_ROWS]) * np.uint8(CODES_PER_DOSAGE)
    observed.flush()
    partial.rename(folder / "observed_truth.npy")
    np.savez(folder / "imputation_truth.npz", info=np.ones(truth.shape[0]), realized_r2=np.ones(truth.shape[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", type=Path, required=True)
    write_truth_arm(parser.parse_args().dir)
