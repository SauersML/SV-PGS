"""A visiting order inside pieces is told by the pieces and each one's turns."""
from __future__ import annotations

import numpy as np

from sv_pgs.pieces import PIECE, Pieces


def test_orders_inside_the_same_pieces_differ_in_their_turns_alone() -> None:
    rng = np.random.default_rng(1)
    blocks = [np.arange(0, 2 * PIECE + 5, 2), np.arange(1, 2 * PIECE + 5, 2), np.arange(2 * PIECE + 5, 5 * PIECE)]
    visits = [np.concatenate([rng.permutation(run) for run in np.split(members, range(PIECE, members.size, PIECE))]) for members in blocks]
    own, other = Pieces(blocks), Pieces(visits)
    assert own.key == other.key != Pieces([rng.permutation(members) for members in blocks]).key
    assert own.of_block == other.of_block == [2, 2, 3] and own.bounds[-1] == own.members.size == 5 * PIECE
    np.testing.assert_array_equal(own.members, np.concatenate(blocks))
    for pieces, order in ((own, blocks), (other, visits)):
        firsts = np.repeat(pieces.bounds[:-1], np.diff(pieces.bounds))
        np.testing.assert_array_equal(pieces.members[firsts + pieces.turns], np.concatenate(order))
