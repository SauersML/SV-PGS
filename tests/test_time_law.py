"""benchmarks/time_law.py: a fit's log as seconds and counts."""
from __future__ import annotations

import pytest

from benchmarks.profile_log import Phase
from benchmarks.time_law import BOTH, COUNTS, PARTS, VALUES, Knobs, covered, parts, rows_of

LOG = """\
[2026-01-01 00:00:10 | 10s | peak 100 MB | 90 MB] timing: stage0 9.0 s blocks=3 ld_gb=0.5 genotype_pass=8.0
[2026-01-01 00:00:11 | 11s | peak 100 MB | 90 MB] timing: summary_band 0.4 s blocks=3 parts=3 gb=0.25
[2026-01-01 00:00:15 | 15s | peak 100 MB | 90 MB] timing: mean_field_solve 4.0 s model=0 outcome=solved sweeps=8 per_sweep=0.5
[2026-01-01 00:00:25 | 25s | peak 100 MB | 90 MB] timing: curvature_form 9.0 s factor=3 read_gb=0 columns=900 rank=100 products=4 products_s=1.5 solves_s=4 coupling=1 wider=0
[2026-01-01 00:00:30 | 30s | peak 100 MB | 90 MB] timing: eb_iteration 19.0 s round=1 solve=4.5 other=14.5
[2026-01-01 00:00:36 | 36s | peak 100 MB | 90 MB] timing: mean_field_solve 5.0 s model=0 outcome=solved sweeps=10 per_sweep=0.5
[2026-01-01 00:00:38 | 38s | peak 100 MB | 90 MB] timing: mean_field_solve 6.0 s model=1 outcome=solved sweeps=12 per_sweep=0.5
"""


def test_the_seconds_of_a_log_go_to_their_parts() -> None:
    found = parts(LOG)
    assert {name: found[name] for name in PARTS if name in found} == pytest.approx({
        "seconds_reading": 9.0, "seconds_factor": 3.0, "seconds_band_solves": 4.0, "seconds_products": 1.5, "seconds_means": 4.5, "seconds_prior": 6.0, "seconds_other_solutions": 7.0,
    })
    assert {name: found[name] for name in COUNTS} == pytest.approx({
        "rounds": 1, "forms": 1, "factor_least": 3.0, "factor_most": 3.0, "products": 4, "product_columns": 400, "solves": 1, "sweeps": 8, "other_solves": 2, "other_sweeps": 22,
        "ld_gb": 0.5, "band_gb": 0.25,
    })


def test_seconds_that_overlap_count_once() -> None:
    assert covered([Phase("a", 4.0, 3.0, {}), Phase("b", 9.0, 2.0, {}), Phase("c", 5.0, 3.0, {})]) == pytest.approx(6.0)


def test_smaller_sizes_are_inside_larger_ones() -> None:
    assert set(rows_of(2_500)) < set(rows_of(40_000))
    assert all(getattr(Knobs(), knob) in values for knob, values in VALUES.items()) and all(size.records in VALUES["records"] for size in BOTH)
