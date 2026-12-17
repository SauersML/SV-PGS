"""What a yes/no trait's law gives to a record's points on a card is what it gives to them in ``yes_no_terms``."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.cuda import kernel
from sv_pgs.yes_no_terms import CURVE, NARROW, _points, _wide_masses

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda

RECORDS, TRAITS, CLASSES, NODES, NUMBERS, SIZES = 300, 3, 2, 20, 4, 64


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
