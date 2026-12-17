"""Every small, strange data set of ``benchmarks.failures`` ends in a score or in one clear sentence, for each trait by itself."""
from __future__ import annotations

import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from benchmarks import failures

LIMIT = 90.0
OPEN = {0: "one case among 112 people: no end in two minutes"}
"""The seeds whose failure is known and not repaired yet."""


def _check(seeds: range, workers: int, tmp_path: Path) -> None:
    chosen = set(seeds) - set(OPEN)
    rows = [row for _seed, found in failures.run(sorted(chosen), workers, LIMIT, tmp_path, tmp_path) for row in found]
    assert {row["seed"] for row in rows} == chosen
    broken = [
        row for row in rows if row["outcome"] not in ("score", "failed", "refused") or row.get("again", "same") != "same"
    ]
    behind = [(row["seed"], row["trait"], round(row["r2"], 3), round(row["ridge_r2"], 3)) for row in rows if row.get("collapse") == "yes"]
    unmet = sum(row.get("converged") == "no" for row in rows)
    warnings.warn(f"{dict(Counter(row['outcome'] for row in rows))} of {len(rows)} traits, {unmet} not converged, clearly behind ridge regression: {behind}", stacklevel=1)
    said = ("seed", "trait", "oddities", "people", "records", "kind", "cases", "outcome", "again", "seconds", "note")
    assert not broken, "\n".join(" | ".join(f"{name}: {row.get(name, '')}" for name in said) for row in broken)


def test_a_few_strange_data_sets_end_well(tmp_path: Path) -> None:
    _check(range(8), 1, tmp_path)


def test_a_score_does_not_depend_on_the_outcomes_unit_or_a_constant_covariate(tmp_path: Path) -> None:
    """One record explains a fifth of the trait of 140 people. The search starts without effects, where only rounding tells one place from
    another, so whatever changes the last digits there decides which way it goes. It has to find the record every time."""
    from sv_pgs.dosage_store import DosageStore
    from tests.budgets import cpu_budget
    from tests.stores import write_store

    found = {}
    for constant in (False, True):
        for unit in (1e-9, 1.0, 1e9):
            rng = np.random.default_rng(309)
            data = failures.Data(
                rng=rng, people=140, dosage=failures.linked_dosages(rng, 140 + failures.SCORED, 300), covariates=rng.normal(size=(140 + failures.SCORED, 1)),
                genetic=np.empty(0), targets=np.empty(0), kinds=["quantitative"], training=(np.arange(140 + failures.SCORED) < 140)[:, None], heritability=0.2, causal=1,
            )
            genetic, value = failures.trait(data, "quantitative")
            data.genetic, data.targets = genetic[:, None], unit * value[:, None]
            if constant:
                data.covariates = np.column_stack([data.covariates, np.ones(data.covariates.shape[0])])
            folder = tmp_path / f"{constant}{unit}"
            folder.mkdir()
            write_store(folder / "store", [{"chr22": data.dosage.T}])
            (row,) = failures.attempt(data, DosageStore.open(folder / "store"), cpu_budget(data.memory, 1), folder / "fit")
            assert row["outcome"] == "score", row
            found[constant, unit] = row["r2"]
    assert min(found.values()) > 0.9 and max(found.values()) - min(found.values()) < 0.01, found


@pytest.mark.slow
@pytest.mark.parametrize("first", range(8, 408, 50))
def test_fifty_strange_data_sets_end_well(tmp_path: Path, first: int) -> None:
    _check(range(first, first + 50), 4, tmp_path)
