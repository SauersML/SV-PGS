"""The data sets in which one record acts, and the count of the signals a version loses."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from benchmarks import failures, one_strong_record, summarize


def test_a_data_set_is_its_seed_s_and_one_record_makes_its_genetic_value() -> None:
    data, again, other = (one_strong_record.data_set(seed) for seed in (3, 3, 4))
    assert np.array_equal(data.dosage, again.dosage) and np.array_equal(data.targets, again.targets) and not np.array_equal(data.targets, other.targets)
    assert data.dosage.shape == (one_strong_record.PEOPLE + failures.SCORED, one_strong_record.RECORDS)
    assert data.genetic.var() == pytest.approx(one_strong_record.HERITABILITY)
    centred = data.dosage - data.dosage.mean(axis=0)
    spread = np.maximum(np.linalg.norm(centred, axis=0), 1.0)
    correlation = np.abs(centred.T @ (data.genetic[:, 0] - data.genetic.mean())) / spread / np.linalg.norm(data.genetic - data.genetic.mean())
    assert correlation.max() == pytest.approx(1.0)


def test_a_signal_is_lost_only_where_another_method_finds_it(tmp_path: Path) -> None:
    r2 = {"before": (0.99, 0.02, 0.9, 0.001), "after": (0.01, 0.98, 0.5, 0.0001)}
    fits = [
        {"scenario": "one", "heritability": 0.2, "seed": seed, "trained": "all", "people": 140, "scored": "all", "variants": "all", "method": method,
         "r2": value, "converged": "no", "seconds": 2.0, "commit": f"{method:0<40}"}
        for method, values in r2.items() for seed, value in enumerate(values)
    ]
    (tmp_path / "fits.tsv").write_text(summarize.table_text((*summarize.FITS, "ridge_r2"), fits))
    (tmp_path / "lost.tsv").write_text(one_strong_record.tables(tmp_path)["lost.tsv"])
    before, after = summarize.read_table(tmp_path / "lost.tsv", one_strong_record.LOST)
    # Nobody finds the fourth signal, and half of the best is enough for the third.
    assert (before["method"], before["data_sets"], before["found_by_any"], before["lost"], before["lost_seeds"]) == ("before", "4", "3", "1", "1")
    assert (after["method"], after["lost"], after["lost_seeds"], after["mean_r2"]) == ("after", "1", "0", "0.37253")
