"""``device_sweep.PanelGrams``: panels are named by their members, and the cache holds what the shared ledger leaves
it, giving its panels back when a mandatory lease needs the bytes."""

import numpy as np

from sv_pgs.device_sweep import PanelGrams
from sv_pgs.memory_broker import MemoryBroker


def _panel(members):
    return (0, np.ascontiguousarray(members, dtype=np.int64).tobytes())


def _get(grams, name, build, pool="device0"):
    correlations = grams.find(pool, name)
    if correlations is None:
        correlations = build()
        grams.keep(pool, name, correlations)
    return correlations


def test_panels_of_other_members_never_read_each_others_gram():
    # Under the old key (a piece's first member plus the panel's offset) these two panels both named (0, 74): the
    # second read the first's Gram.
    first, second = np.arange(74, 138), np.array([74, *range(200, 263)])
    grams, built = PanelGrams(), []

    def build(members):
        def make():
            built.append(members[0])
            return np.full((2, 2), float(members.sum()))
        return make

    one = _get(grams, _panel(first), build(first))
    two = _get(grams, _panel(second), build(second))
    assert len(built) == 2 and one[0, 0] != two[0, 0]
    assert _get(grams, _panel(first), build(first)) is one and len(built) == 2


def _part():
    return np.zeros((4, 4))


def test_the_cache_keeps_the_panels_the_ledger_leaves_room_for_and_rebuilds_the_rest():
    size = _part().nbytes
    broker = MemoryBroker({"device0": 3 * size})
    mandatory = broker.reserve("device0", size, "a mandatory buffer")
    grams, calls = PanelGrams(broker), []

    def build():
        calls.append(1)
        return _part()

    for _sweep in range(2):
        for panel in range(3):
            _get(grams, _panel([panel]), build)
    # The mandatory buffer leaves room for two panels: 0 and 1 are kept, panel 2 is rebuilt on every sweep.
    assert len(calls) == 4 and broker.held("device0") == 3 * size
    grams.clear()
    assert broker.held("device0") == size
    _get(grams, _panel([0]), build)
    assert len(calls) == 5
    mandatory.release()
