"""A fit that no longer gets anywhere ends and says so. It doesn't repeat the same round until its passes or its time are spent."""
from __future__ import annotations

from pathlib import Path

import pytest

from sv_pgs import full_data_fit
from tests.test_full_data_fit import _two_trait_oracle


def test_a_solve_whose_rounds_change_nothing_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """From the fourth round on every round leaves all values as they were, with a little more still open than a solve may leave. The next round
    would be the same again: seen at 100,000 people, 1,700 rounds with the same bound and the same open value, until the time was up."""
    monkeypatch.setattr(full_data_fit, "SOLVE_PASSES", 200)
    oracle_of, starts, _statistics, _prior = _two_trait_oracle(tmp_path)
    oracle, rounds, last = oracle_of([0]), [], {}
    round_of = oracle._sweeps

    def standing_still(requests):
        rounds.append(1)
        if len(rounds) <= 3:
            last.update(round_of(requests))
        elif hasattr(oracle, "_open"):  # what a round itself measures as open
            oracle._open[:] = 1.2 * 0.5 / oracle.draw_count
        return dict(last)

    monkeypatch.setattr(oracle, "_sweeps", standing_still)
    oracle(starts[:1])
    assert len(rounds) < 30, f"{len(rounds)} rounds; refusals: {oracle.refusals}"
