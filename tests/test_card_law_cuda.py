"""The laws of many traits on a card and the slopes of their numbers are those of ``learn_law``."""
from __future__ import annotations

import numpy as np
import pytest

from benchmarks.averages import learn_law
from benchmarks.averages.card_law import NUMBERS, CardLaws
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.piece_chains import SUMS

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda

LENGTHS, GROUPS = np.array([1024, 1024, 110]), [[0, 2], [1]]  # the last piece has records for four parts only
LAWS, CHAINS, PASSES, PARTS = 3, 4, 10, 6


@pytest.mark.parametrize("annotations", [0, 5])
def test_laws_and_slopes_are_those_of_the_learner(annotations: int) -> None:
    rng, records = np.random.default_rng(3), int(LENGTHS.sum())
    columns = rng.standard_normal((records, annotations)) * (rng.random((records, annotations)) < 0.4)
    base, squares = rng.normal(-1.0, 0.5, (records, LAWS)), rng.uniform(100.0, 900.0, (records, LAWS))
    squares[rng.random(records) < 0.1, 1] = 0.0  # they don't vary among the second trait's people
    members = np.split(rng.permutation(records), np.cumsum(LENGTHS)[:-1])
    owner, chain = np.divmod(np.arange(LAWS * CHAINS), CHAINS)
    laws = CardLaws(
        cupy, columns, cupy.asarray(base, dtype=np.float32), cupy.asarray(squares, dtype=np.float32), GROUPS,
        [cupy.asarray(np.concatenate([members[piece] for piece in group]), dtype=np.int32) for group in GROUPS], LENGTHS, owner, 2 * owner + 2 * chain // CHAINS, PASSES, PARTS,
    )
    numbers = np.stack([learn_law.start(name, 1e-5, annotations) for name in ("few", "many", "wide")])
    numbers[:, NUMBERS:] = rng.normal(0.0, 0.7, (LAWS, 2 * annotations))
    prior, expected = laws.at(numbers), [learn_law.nodes_of(own, columns, base[:, law]) for law, own in enumerate(numbers)]
    for law, nodes in enumerate(expected):
        np.testing.assert_allclose(prior.acting[:, law].get(), nodes.acting, rtol=1e-6)
        np.testing.assert_allclose(prior.log_scale[:, law].get(), nodes.log_scale, rtol=1e-6, atol=1e-6)
        for found, own in ((prior.density[law, 0], np.exp(nodes.log_weight)), (prior.node_exp[law], np.exp(nodes.log_variance)), (prior.acts[law], nodes.acts),
                           (prior.rates[law], nodes.rates), (prior.stretches[law], nodes.stretches)):
            np.testing.assert_allclose(found.get(), own, rtol=1e-6)

    each = rng.normal(0.0, 3.0, (len(SUMS) + NUMBERS, owner.size, records))  # by record, in the order of all
    each[:, squares.T[owner] == 0.0] = 0.0
    for number, group in enumerate(GROUPS):
        laws.gather(number, cupy.asarray(each[:, :, np.concatenate([members[piece] for piece in group])], dtype=np.float32).ravel())
    halves = each[len(SUMS) :].reshape(NUMBERS, LAWS, 2, CHAINS // 2, records).mean(axis=3) / PASSES
    halves[0] -= np.where(squares.T > 0.0, np.stack([nodes.acting for nodes in expected]), 0.0)[:, None]
    moved = [2, 1]
    for law, own in enumerate(laws.slopes(moved)):
        for piece, found in zip(moved, own, strict=True):
            here = members[piece]
            np.testing.assert_allclose(found, learn_law.slopes_of(np.moveaxis(halves[:, law][:, :, here], 0, 1), columns[here], PARTS), rtol=1e-4, atol=1e-4)
