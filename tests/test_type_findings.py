"""``benchmarks.averages.type_findings``: what the types of records give the people, from products alone."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from benchmarks.averages.type_findings import between
from sv_pgs.effects_by_type import covariances


def test_the_products_give_the_covariances_that_the_people_have() -> None:
    rng = np.random.default_rng(3)
    records, people, draws, types = 1_100, 400, 6, 3
    codes, index = rng.integers(0, 9, (records, people)).astype(np.float64), rng.integers(0, types, records)
    codes -= codes.mean(axis=1, keepdims=True)
    effects = rng.normal(size=(draws, records)) * (rng.random(records) < 0.1)
    values = np.stack([codes[index == kind].T @ effects[:, index == kind].T for kind in range(types)])
    with ThreadPoolExecutor(3) as pool:
        found = between((codes @ codes.T).astype(np.float32), effects.astype(np.float32), index, types, people, pool)
    np.testing.assert_allclose(found, covariances(values), rtol=1e-4, atol=1e-4 * np.abs(found).max())
