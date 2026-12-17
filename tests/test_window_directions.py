"""What the remainders of a window share, from its eigenvalues, against the remainders themselves."""
import numpy as np

from benchmarks.window_directions import bearable, needed, products, shared


def test_what_remainders_share_is_what_the_remainders_themselves_give():
    random = np.random.default_rng(5)
    codes = random.binomial(2, 0.3, size=(12, 60)).astype(np.uint8)
    codes[6:] = np.where(random.random((6, 60)) < 0.8, codes[:6], codes[6:])
    records = (codes - codes.mean(axis=1, keepdims=True)) / codes.std(axis=1, keepdims=True)
    gram = products(codes)
    np.testing.assert_allclose(gram, records @ records.T, rtol=1e-4, atol=1e-3)
    people = np.linalg.svd(records, full_matrices=False)[2]
    common, trace, largest = shared(gram)
    for directions, value in enumerate(common):
        rest = records - (records @ people[:directions].T) @ people[:directions]
        between = rest @ rest.T
        np.testing.assert_allclose(value, np.sum(between**2) - np.sum(np.diag(between) ** 2), rtol=1e-3, atol=1e-2)
        np.testing.assert_allclose(trace[directions], np.trace(between), rtol=1e-3, atol=1e-2)
        assert np.abs(np.linalg.eigvalsh(between - np.diag(np.diag(between)))).max() <= largest[directions] + 1e-2


def test_the_share_a_fit_can_bear_goes_with_the_people():
    assert bearable(100_000, 1.0) == 1.1e-3
    np.testing.assert_allclose(bearable(6_000, 0.3), 8.7e-5 / 2)


def test_needed_is_the_smallest_number_from_which_on_the_limit_holds():
    assert needed(np.array([5.0, 0.5, 2.0, 0.1, 0.0]), 1.0) == 3
    assert needed(np.array([0.5, 0.1]), 1.0) == 0
