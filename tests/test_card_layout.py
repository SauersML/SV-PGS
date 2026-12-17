import numpy as np
import pytest

from sv_pgs.card_layout import CardArray, blocks_on_card

ARRAYS = (
    CardArray("mean", ("record", "disease"), np.float32),
    CardArray("correlation", ("block", "record", "record"), np.float16),
    CardArray("residual", ("person", "disease"), np.float64),
)
LENGTHS = {"block": 1, "record": 1024, "person": 5000, "disease": 3}
CODES = 1024 * 5000 // 4
STAYING = 5000 * 3 * 8
TRAVELLING = 1024 * 3 * 4 + 1024 * 1024 * 2 + CODES


def test_an_array_by_block_or_record_travels_and_every_other_one_stays():
    assert [array.travels for array in ARRAYS] == [True, True, False]


@pytest.mark.parametrize("held", [2, 3, 6])
def test_as_many_blocks_as_fit_and_not_one_more(held):
    exact = STAYING + held * TRAVELLING
    assert blocks_on_card(ARRAYS, LENGTHS, CODES, 7, exact) == held
    assert blocks_on_card(ARRAYS, LENGTHS, CODES, 7, exact + TRAVELLING - 1) == held


def test_a_card_with_room_holds_every_block():
    assert blocks_on_card(ARRAYS, LENGTHS, CODES, 7, 10**12) == 7


@pytest.mark.parametrize(("blocks", "least"), [(1, 1), (2, 2), (7, 2)])
def test_too_little_for_the_block_at_work_and_the_next_is_said_with_both_numbers(blocks, least):
    needed = STAYING + least * TRAVELLING
    assert blocks_on_card(ARRAYS, LENGTHS, CODES, blocks, needed) == least
    with pytest.raises(MemoryError, match=rf"at least {needed / 1e9:.2f} GB .* {(needed - 1) / 1e9:.2f} GB are free"):
        blocks_on_card(ARRAYS, LENGTHS, CODES, blocks, needed - 1)
