"""The laws of many traits on a card and the slopes of their numbers are those of ``effect_law``."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import effect_law
from sv_pgs.card_law import NUMBERS, CardLaws
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.law_learning import NO_EFFECT
from sv_pgs.piece_chains import SUMS

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda

LENGTHS, GROUPS = np.array([1024, 1024, 110, 300]), [[0, 2], [1, 3]]
LAWS, CHAINS, PASSES = 3, 4, 10


@pytest.mark.parametrize("annotations", [1, 6])
def test_laws_and_slopes_are_those_of_the_learner(annotations: int) -> None:
    """Two laws of one trait and one of another, which has other frequencies and no more than 40 records of the third piece and none of the first. The other annotations say something of
    those that it lacks as well."""
    rng, records = np.random.default_rng(3), int(LENGTHS.sum())
    members = np.split(rng.permutation(records), np.cumsum(LENGTHS)[:-1])
    every, some = np.ones(records, dtype=bool), rng.random(records) < 0.7
    some[members[0]] = some[members[2][40:]] = False
    others = rng.standard_normal((records, annotations - 1)) * (rng.random((records, annotations - 1)) < 0.4)
    first, second = (
        (effect_law.OwnColumns(own * rng.standard_normal(records), others), np.where(own, rng.normal(-1.0, 0.5, records), NO_EFFECT), own) for own in (every, some)
    )
    columns, bases, own = zip(first, first, second)
    owner, chain = np.divmod(np.arange(LAWS * CHAINS), CHAINS)
    layout = SimpleNamespace(
        pieces=GROUPS, own=[slice(0, 2)] * 2, numbers=[np.concatenate([members[piece] for piece in group]) for group in GROUPS], members=[cupy.asarray(np.concatenate([members[piece] for piece in group]), dtype=np.int32) for group in GROUPS],
        genotypes=SimpleNamespace(groups=[SimpleNamespace(starts=[0, *np.cumsum(LENGTHS[group]).tolist()]) for group in GROUPS]),
    )
    laws = CardLaws(cupy, others, [one.frequency for one in columns], bases, own, layout, owner, 2 * owner + 2 * chain // CHAINS, PASSES)
    numbers = np.stack([effect_law.start(name, 1e-5, annotations) for name in ("few", "many", "wide")])
    numbers[:, NUMBERS:] = rng.normal(0.0, 0.7, (LAWS, 2 * annotations))
    prior, expected = laws.at(numbers, cupy.ones((records, LAWS), dtype=np.float32)), [effect_law.nodes_of(*law) for law in zip(numbers, columns, bases, strict=True)]
    for law, nodes in enumerate(expected):
        np.testing.assert_allclose(prior.acting[:, law].get(), nodes.acting, rtol=1e-6)
        np.testing.assert_allclose(prior.log_scale[:, law].get(), nodes.log_scale, rtol=1e-6, atol=1e-6)
        for found, exact in ((prior.density[law, 0], np.exp(nodes.log_weight)), (prior.node_exp[law], np.exp(nodes.log_variance)), (prior.acts[law], nodes.acts),
                             (prior.rates[law], nodes.rates), (prior.stretches[law], nodes.stretches)):
            np.testing.assert_allclose(found.get(), exact, rtol=1e-6)

    each = rng.normal(0.0, 3.0, (len(SUMS) + NUMBERS, owner.size, records))  # by record, in the order of all
    for column, law in enumerate(owner):  # what a draw leaves of a record without an effect
        each[len(SUMS) :, column, ~own[law]] = 0.0
        each[len(SUMS), column, ~own[law]] = PASSES * expected[law].acting[~own[law]]
    for number, group in enumerate(GROUPS):
        laws.gather(layout, number, cupy.asarray(each[:, :, np.concatenate([members[piece] for piece in group])], dtype=np.float32).ravel())
    halves = each[len(SUMS) :].reshape(NUMBERS, LAWS, 2, CHAINS // 2, records).mean(axis=3) / PASSES
    halves[0] -= np.stack([nodes.acting for nodes in expected])[:, None]
    moved = [2, 1, 0]
    for law, slopes in enumerate(laws.slopes(moved)):
        parts = effect_law.pieces_of(sum(own[law][piece].any() for piece in members))
        for piece, found in zip(moved, slopes, strict=True):
            here = members[piece][own[law][members[piece]]]
            if here.size:
                np.testing.assert_allclose(found, effect_law.slopes_of(np.moveaxis(halves[:, law][:, :, here], 0, 1), columns[law][here], parts), rtol=1e-4, atol=1e-4)
            else:
                assert found.shape == (2, 0, NUMBERS + 2 * annotations)
