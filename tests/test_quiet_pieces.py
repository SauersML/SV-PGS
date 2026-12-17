"""The weights along the genome in ``benchmarks.quiet_pieces`` against the sum over every choice of solutions."""
import itertools

import numpy as np

from benchmarks.quiet_pieces import chain_weights, in_chromosomes


def test_chain_weights_are_those_of_every_choice_summed():
    random = np.random.default_rng(3)
    sizes = (3, 1, 4, 2, 3)
    alone = [random.normal(size=size) for size in sizes]
    ties = [2 * random.normal(size=pair) for pair in zip(sizes[:-1], sizes[1:])]
    expected = [np.zeros(size) for size in sizes]
    for choice in itertools.product(*map(range, sizes)):
        evidence = sum(piece[one] for piece, one in zip(alone, choice)) - sum(tie[pair] for tie, pair in zip(ties, zip(choice[:-1], choice[1:])))
        for piece, one in enumerate(choice):
            expected[piece][one] += np.exp(evidence)
    for weights, summed in zip(chain_weights(alone, ties), expected):
        np.testing.assert_allclose(weights, summed / summed.sum(), rtol=1e-10)


def test_no_piece_crosses_the_end_of_a_chromosome():
    cuts = in_chromosomes(np.array([0, 700, 1000]), lambda first, last: np.array([first, (first + last) // 2, last]))
    assert cuts.tolist() == [0, 350, 700, 850, 1000]
