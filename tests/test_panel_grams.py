"""``device_sweep.PanelGrams``: panels are named by their members, and the cache holds what the shared ledger leaves
it, giving its panels back when a mandatory lease needs the bytes."""

import numpy as np
import pytest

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


def test_a_mandatory_lease_evicts_panels_and_never_fails_for_them():
    size = _part().nbytes
    broker = MemoryBroker({"device0": 2 * size})
    grams, calls = PanelGrams(broker), []

    def build():
        calls.append(1)
        return _part()

    _get(grams, _panel([0]), build)
    _get(grams, _panel([1]), build)
    assert broker.remaining("device0") == 0
    # The whole pool is mandatory now: both panels are evicted, and the next sweep rebuilds them without keeping them.
    lease = broker.reserve("device0", 2 * size, "the fit's mandatory buffers")
    assert broker.held("device0") == 2 * size
    _get(grams, _panel([0]), build)
    assert len(calls) == 3 and broker.held("device0") == 2 * size
    with pytest.raises(MemoryError):
        broker.reserve("device0", 1, "one byte more")
    lease.release()


def test_a_device_s_panels_are_charged_to_its_own_pool_and_new_proportions_release_only_their_model_s():
    # The batched sweep builds each block's Grams on the block's device (``device_sweep.PanelSweeps``): each panel is
    # named by and charged to that device's pool, and a model whose weights leave their proportions releases its own panels alone.
    size = _part().nbytes
    broker = MemoryBroker({"device0": 4 * size, "device1": 4 * size})
    grams, calls = PanelGrams(broker), []

    def build():
        calls.append(1)
        return _part()

    mask, factor = np.array([0.0, 1.0, 1.0]), np.eye(1)
    for model in (0, 1):
        assert grams.lead(model, mask, factor)
        _get(grams, (model, b"a"), build, pool="device0")
        _get(grams, (model, b"b"), build, pool="device1")
    assert broker.held("device0") == broker.held("device1") == 2 * size
    # The same members on the other device are another panel.
    assert _get(grams, (0, b"a"), build, pool="device0") is not _get(grams, (0, b"a"), build, pool="device1")
    assert len(calls) == 5 and broker.held("device1") == 3 * size
    assert grams.lead(1, mask, factor)
    assert not grams.lead(0, 0.5 * mask, factor)
    assert broker.held("device0") == 2 * size and broker.held("device1") == 3 * size
    assert grams.lead(0, mask * [1.0, 1.0, 1.1], factor)
    assert broker.held("device0") == size and broker.held("device1") == size
    _get(grams, (1, b"a"), build, pool="device0")
    _get(grams, (1, b"b"), build, pool="device1")
    assert len(calls) == 5
    # A pool the ledger does not meter keeps nothing, and still answers.
    assert _get(grams, (1, b"c"), build, pool="device7") is not None
    assert _get(grams, (1, b"c"), build, pool="device7") is not None and len(calls) == 7

