"""What the people say of a yes/no trait's records on a card, and what its law gives to their points, is what ``yes_no_terms`` says."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.card_genotypes import Covariates, People
from sv_pgs.card_log_odds import LogOdds
from sv_pgs.card_sampler import Layout, Likelihoods, largest_ratios, squares
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.cuda import kernel
from sv_pgs.yes_no_terms import CURVE, NARROW, Asked, _lost, _peak, _points, _wide_masses, about, in_units, terms_of
from tests.halves import in_halves, weighing
from tests.packed import packed_genotypes
from tests.test_card_sampler_cuda import PADDED, PEOPLE, _problem

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda

RECORDS, TRAITS, CLASSES, NODES, NUMBERS, SIZES = 300, 3, 2, 20, 4, 64


def test_the_largest_ratio_of_each_column_is_found() -> None:
    """How far a trait's points go out hangs on it. A record that nobody carries counts as none, also where a column has no other."""
    rng = np.random.default_rng(4)
    log_scale, squares, units = rng.normal(-3.0, 1.5, (RECORDS, TRAITS)), rng.exponential(50.0, (RECORDS, TRAITS)), rng.random((RECORDS, TRAITS, 2)) + 0.1
    squares[7], squares[:, 1] = 0.0, 0.0
    found = largest_ratios(cupy, *(cupy.asarray(values, dtype=np.float32) for values in (log_scale, squares)), cupy.asarray(units, dtype=np.float32)[:, :, 1])
    assert found[1] == -np.inf
    np.testing.assert_allclose(found[[0, 2]], (log_scale + np.log(np.maximum(squares, 1e-300) / units[:, :, 1])).max(axis=0)[[0, 2]], rtol=1e-5)


@pytest.mark.parametrize("acting", [False, True])
def test_the_masses_of_points_are_those_of_the_processors(acting: bool) -> None:
    rng, traits_of, sizes = np.random.default_rng(5), np.array([2, 0, 1, 0]), np.array([0.0, 0.3, 0.0, -1.0])
    members = rng.permutation(RECORDS)[:170]
    squares, log_scale = rng.exponential(50.0, (RECORDS, TRAITS)), rng.normal(-3.0, 1.5, (RECORDS, TRAITS))
    squares[members[0]], log_scale[members[1]] = 0.0, -40.0  # neither has a wide node
    classes, acts, chance = rng.integers(0, CLASSES, RECORDS), (np.arange(NODES) > 0).astype(np.float64), rng.random((RECORDS, TRAITS))
    density, grid = rng.dirichlet(np.ones(NODES), (TRAITS, CLASSES)), np.sort(rng.normal(0.0, 3.0, (TRAITS, NODES)), axis=1)
    density[:, :, 3] = 0.0
    rates, stretches = rng.standard_normal((2, TRAITS, NUMBERS, NODES))
    terms = rng.random((RECORDS, TRAITS, len(CURVE))) + 0.1
    far, apart = np.zeros((2, TRAITS, SIZES))
    for trait, end in enumerate((8.0, 20.0, 60.0)):
        points, way = _points(15.0, end)
        far[trait, : points.size], apart[trait, : points.size] = points, way
    single, whole = (lambda values: cupy.asarray(values, dtype=np.float32)), (lambda values: cupy.asarray(values, dtype=np.int32))
    found = cupy.empty((traits_of.size, members.size, SIZES, 1 + NUMBERS), dtype=np.float32)
    kernel("yes_no", "masses", SIZES=SIZES, NODES=NODES, ACTING=int(acting), NUMBERS=NUMBERS)((-(-found[..., 0].size // 256),), (256,), (
        whole(members), single(squares), single(log_scale), single(terms), whole(classes), single(density), single(np.exp(grid)), single(chance), single(np.tile(acts, (TRAITS, 1))), single(rates), single(stretches),
        single(far), single(apart), whole(traits_of), cupy.asarray(sizes), found, np.int32(members.size), np.int32(traits_of.size), np.int32(TRAITS), np.int32(CLASSES),
    ))
    found = found.get()
    for law, trait in enumerate(traits_of):
        half = int(np.count_nonzero(apart[trait])) - 1
        assert np.all(found[law, :, half + 1 :, 0] == -np.inf)
        for record, number in enumerate(members):
            variance = np.exp(log_scale[number, trait] + sizes[law] + grid[trait]) * squares[number, trait] / terms[number, trait, CURVE.index("square")]
            if not np.any(variance > NARROW):
                assert np.all(found[law, record, :, 0] == -np.inf) and np.all(found[law, record, :, 1:] == 0.0)
                continue
            weight = density[trait, classes[number]] * (np.where(acts > 0.0, chance[number, trait], 1.0 - chance[number, trait]) if acting else 1.0)
            mass, slopes = np.empty(2 * half + 1, dtype=np.float32), np.empty((NUMBERS, 2 * half + 1), dtype=np.float32)
            _wide_masses(far[trait, : half + 1], apart[trait, : half + 1], half, np.log(np.maximum(weight, 1e-300)), variance, rates[trait], stretches[trait], mass, slopes)
            np.testing.assert_allclose(found[law, record, : half + 1, 0], mass[half:], rtol=1e-5, atol=1e-4)
            np.testing.assert_allclose(found[law, record, : half + 1, 1:], slopes[:, half:].T, rtol=1e-3, atol=1e-3)


def test_the_terms_of_records_are_those_of_the_processors() -> None:
    """Common alleles and one of twelve carriers, dosages, copies and negated records, for a disease of one person in 25 and one of three in ten that all twelve have, about effects that some
    records have on average over three chains, and as means over what chains still move the log odds, with a variance of .5 and of 2. Each disease has two laws, and those beside them stay as they are."""
    (codes, group, sign, means, scales, covariates, *_measured), rng = _problem(600, 3), np.random.default_rng(9)
    tile, design = CodeBlockTile(codes, means, scales, np, 1 << 24), sign[:, None] * ((codes - means[:, None]) / scales[:, None])[group]
    effects = np.where(rng.random((group.size, 2)) < 0.02, rng.normal(0.0, 0.2, (group.size, 2)), 0.0)
    variances, everybody, scores, references, curves, exact = (0.5, 2.0), [], [], [], [], []
    for cases, own, variance in zip((0.04, 0.3), effects.T, variances, strict=True):
        odds = np.log(cases / (1.0 - cases)) + 0.6 * covariates[1] + own @ design
        labels = (rng.random(PEOPLE) < 1.0 / (1.0 + np.exp(-odds))).astype(np.float64)
        if cases == 0.3:
            labels[codes[-1] != np.bincount(codes[-1] + 127).argmax() - 127] = 1.0
        everybody.append(labels)
        scores.append(own @ design)
        reference = about(labels, covariates.T, scores[-1], np.ones(PEOPLE, dtype=bool), variance)
        references.append(weighing(reference, covariates.T, in_halves(reference.weights)))
        terms, curve = terms_of(tile.host_codes, Asked.about(references[-1], covariates.T)).of(group, sign), np.empty((len(CURVE), group.size))
        in_units(np.stack([terms.pull, terms.bend, terms.share]), curve)
        exact.append(terms.square)
        curves.append(curve)

    def single(values: np.ndarray) -> object:
        return cupy.asarray(np.pad(values, ((0, 0), (0, PADDED - PEOPLE))), dtype=np.float32)

    adjusting = Covariates(cupy, single(covariates))
    layout = Layout(cupy, PEOPLE, packed_genotypes(cupy, codes), means, scales, group, sign, adjusting, 1, 2)
    odds = LogOdds(cupy, [adjusting] * 2, np.stack(everybody))
    odds.variance[:] = variances
    odds.write_about(single(np.stack(scores)))
    people = People(cupy, [adjusting] * 2, odds.weights, cupy.zeros((1, PADDED), dtype=np.float32), np.zeros(1, dtype=np.int64))
    weighed = squares(cupy, layout, people)
    np.testing.assert_allclose(weighed.get(), np.stack(exact, axis=1), rtol=1e-4)
    told, chains = Likelihoods.of(cupy, group.size, 6), effects[:, :, None] * np.array([0.0, 1.0, 2.0])
    told.terms[...] = 7.0
    told.tell(cupy, layout, people, weighed, odds, cupy.asarray(chains.reshape(group.size, -1), dtype=np.float32), slice(1, 5))
    found = told.terms.get().astype(np.float64)
    assert np.all(found[:, [0, 5]] == 7.0) and np.array_equal(found[:, [1, 3]], found[:, [2, 4]])
    assert np.all(told.reach[[0, 5]] == 0.0) and np.array_equal(told.reach[[1, 3]], told.reach[[2, 4]]) and np.array_equal(told.gain[[1, 3]], told.gain[[2, 4]])
    found = found[:, [1, 3]]
    for trait, curve in enumerate(curves):
        reach = gain = 0.0
        for record, own in enumerate(curve.T):
            here, size = found[record, trait], np.sqrt(exact[trait][record] / own[3])
            np.testing.assert_allclose(here[0] / np.sqrt(here[3]), own[0] / np.sqrt(own[3]), rtol=1e-3, atol=2e-3)
            for far in (-4.0, -1.0, 1.0, 4.0):  # in standard errors, for the units may differ in their last digits
                expected = _lost(far / np.sqrt(own[3]), *own[1:])
                assert abs(_lost(far / np.sqrt(here[3]), *here[1:]) - expected) < 5e-3 + 5e-3 * expected, (trait, record, far, here, own)
            peak, away = _peak(*own), -effects[record, trait] * size
            reach = max(reach, abs(peak), abs(peak - away))
            gain = max(gain, own[0] * peak - _lost(peak, *own[1:]), own[0] * (peak - away) - _lost(peak, *own[1:]) + _lost(away, *own[1:]))
        np.testing.assert_allclose([told.reach[1 + 2 * trait], told.gain[1 + 2 * trait]], [reach, gain], rtol=1e-2)
