"""Every small, strange data set of ``benchmarks.failures`` ends in a score, in ridge regression or in one clear sentence, and a trait whose
search finds nothing always has ridge regression to fall back on."""
from __future__ import annotations

import warnings
from collections import Counter
from pathlib import Path

import pytest

from benchmarks import failures

LIMIT = 90.0


def _check(seeds: range, workers: int, tmp_path: Path) -> None:
    rows = [row for _seed, found in failures.run(list(seeds), workers, LIMIT, tmp_path, tmp_path) for row in found]
    assert {row["seed"] for row in rows} == set(seeds)
    broken = [
        row for row in rows if row["outcome"] not in ("score", "ridge", "failed", "refused") or row.get("again", "same") != "same"
        or (row["outcome"] in ("score", "ridge") and row["fallback"] != "ridge")
    ]
    behind = [(row["seed"], row["trait"], round(row["r2"], 3), round(row["ridge_r2"], 3)) for row in rows if row.get("collapse") == "yes"]
    unmet = sum(row.get("converged") == "no" for row in rows)
    warnings.warn(f"{dict(Counter(row['outcome'] for row in rows))} of {len(rows)} traits, {unmet} not converged, clearly behind ridge regression: {behind}", stacklevel=1)
    said = ("seed", "trait", "oddities", "people", "records", "kind", "cases", "outcome", "fallback", "again", "seconds", "note")
    assert not broken, "\n".join(" | ".join(f"{name}: {row.get(name, '')}" for name in said) for row in broken)


def test_a_few_strange_data_sets_end_well(tmp_path: Path) -> None:
    _check(range(8), 1, tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize("first", range(8, 408, 50))
def test_fifty_strange_data_sets_end_well(tmp_path: Path, first: int) -> None:
    _check(range(first, first + 50), 4, tmp_path)
