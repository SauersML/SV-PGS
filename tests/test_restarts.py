"""A preempted fit goes on from what it made (``sv_pgs.finished``), and is the fit it would have been. All fixtures are small synthetic
CPU problems."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from sv_pgs.store_block_source import STATISTICS, load_statistics, save_statistics
from tests.stores import trait_store, training_statistics


def test_stage_0_s_statistics_come_back_as_they_were_saved_and_nothing_is_pickled(tmp_path: Path) -> None:
    store, covariate, target, genetic = trait_store(tmp_path / "store", 21, tied=True)
    expected = training_statistics(store, covariate, np.column_stack([target, genetic]))
    assert len(expected.blocks()) > 4 and expected.ties.kept.shape[0] < expected.active_rows.shape[0]
    save_statistics(tmp_path, expected)
    with np.load(tmp_path / STATISTICS, allow_pickle=False) as archive:
        assert all(not archive[name].dtype.hasobject for name in archive.files)
    found = load_statistics(tmp_path)
    for field in dataclasses.fields(expected):
        if field.name != "ties":
            np.testing.assert_array_equal(getattr(expected, field.name), getattr(found, field.name))
            assert type(getattr(expected, field.name)) is type(getattr(found, field.name))
    for name in ("kept", "group", "sign"):
        np.testing.assert_array_equal(getattr(expected.ties, name), getattr(found.ties, name))


# ---------------------------------------------------------------------------
# End to end: a preempted group, restarted on another disk from the mirrored store
# ---------------------------------------------------------------------------
