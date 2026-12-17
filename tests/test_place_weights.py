"""``place_weights`` against the evidence of whole products of laws, formed densely and with every divergence integrated numerically."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import logsumexp, softmax
from scipy.stats import entropy

from sv_pgs import place_weights
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.place_weights import PlaceWeights, Solutions, weigh_places
from sv_pgs.tie_members import TieGroups
from tests.oracles import DenseDualSource

GRID = np.array([-3.0, -1.0, 0.5])
SHARES = np.array([0.5, 0.3, 0.2])
SAMPLES = 200
NOISE = 0.8


def _law(shift: float, omega: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The weights, means and variances of the normal parts of the prior times exp(shift b - omega b^2 / 2)."""
    prior = np.exp(GRID)
    variance = prior / (1.0 + prior * omega)
    logs = np.log(SHARES) + 0.5 * np.log(variance / prior) + 0.5 * shift**2 * variance
    return np.exp(logs - logsumexp(logs)), shift * variance, variance


def _moments(shift: float, omega: float) -> tuple[float, float]:
    share, mean, variance = _law(shift, omega)
    return float(share @ mean), float(share @ (variance + mean**2) - (share @ mean) ** 2)


def _divergence(shift: float, omega: float) -> float:
    """KL(q || prior), by quadrature."""
    share, mean, variance = _law(shift, omega)

    def density(value: float, weights: np.ndarray, means: np.ndarray, variances: np.ndarray) -> float:
        return float(np.sum(weights * np.exp(-0.5 * (value - means) ** 2 / variances) / np.sqrt(2.0 * np.pi * variances)))

    def term(value: float) -> float:
        own = density(value, share, mean, variance)
        return own * np.log(own / density(value, SHARES, np.zeros(3), np.exp(GRID))) if own > 0.0 else 0.0

    centre, spread = _moments(shift, omega)
    return quad(term, centre - 12.0 * np.sqrt(spread), centre + 12.0 * np.sqrt(spread), limit=400, epsabs=1e-12, epsrel=1e-12)[0]


class _Case:
    """A trait of ``SAMPLES`` people, records ``design`` and solutions of arbitrary (shift, omega)."""

    def __init__(self, design: np.ndarray, effects: np.ndarray, shift: np.ndarray, seed: int, ties: TieGroups | None = None) -> None:
        generator = np.random.default_rng(seed)
        self.design, self.shift = design, shift
        self.ties = TieGroups(np.arange(design.shape[1]), np.ones(design.shape[1]), design.shape[1]) if ties is None else ties
        columns = design[:, self.ties.group] * self.ties.sign
        covariates = np.column_stack([np.ones(SAMPLES), generator.normal(size=SAMPLES)])
        self.basis = np.linalg.qr(covariates)[0]
        self.projected = columns - self.basis @ (self.basis.T @ columns)
        outcome = columns @ effects + np.sqrt(NOISE) * generator.normal(size=SAMPLES)
        self.outcome = outcome - self.basis @ (self.basis.T @ outcome)
        self.squares = np.sum(self.projected**2, axis=0)
        self.omega = np.tile(self.squares / NOISE, (shift.shape[0], 1)) * np.linspace(1.0, 1.1, shift.shape[0])[:, None]
        moments = [[_moments(*pair) for pair in zip(*rows)] for rows in zip(shift, self.omega)]
        self.means, self.variances = np.moveaxis(np.array(moments), 2, 0)

    def evidence(self, chosen: np.ndarray) -> float:
        """The bound of the product whose member j has the law of solution ``chosen[j]``, but for a constant."""
        rows = np.arange(chosen.shape[0])
        rest = self.outcome - self.projected @ self.means[chosen, rows]
        divergence = sum(_divergence(self.shift[c, j], self.omega[c, j]) for j, c in enumerate(chosen))
        return -float(rest @ rest + self.variances[chosen, rows] @ self.squares) / (2.0 * NOISE) - divergence

    def gains(self, members: np.ndarray, before: np.ndarray) -> np.ndarray:
        """Each solution's evidence at the place of ``members``, less the first one's, where the average's move elsewhere is ``before`` (samples)."""
        moves = self.projected[:, members] @ (self.means[:, members] - self.means[0, members]).T
        rest = self.outcome - self.projected @ self.means[0] - before
        own = self.variances[:, members] @ self.squares[members] / (2.0 * NOISE)
        own += [sum(_divergence(self.shift[c, j], self.omega[c, j]) for j in members) for c in range(self.shift.shape[0])]
        return -(np.sum((rest[:, None] - moves) ** 2, axis=0) - rest @ rest) / (2.0 * NOISE) - own + own[0]

    def move(self, weights: np.ndarray, members: np.ndarray) -> np.ndarray:
        return self.projected[:, members] @ (weights @ self.means[:, members] - self.means[0, members])

    def bound(self, found: PlaceWeights) -> float:
        """The evidence of the average, less the first solution's: every place's own gain and entropy, less what the moves of two places share."""
        places = [np.flatnonzero(found.place == place) for place in range(found.weights.shape[1])]
        moves = np.array([self.move(weights, members) for weights, members in zip(found.weights.T, places)])
        gained = sum(weights @ self.gains(members, np.zeros(SAMPLES)) + entropy(weights) for weights, members in zip(found.weights.T, places))
        return float(gained - (np.sum(moves.sum(axis=0) ** 2) - np.sum(moves**2)) / (2.0 * NOISE))

    def weighed(self, only: np.ndarray, resolution: float = 0.0) -> PlaceWeights:
        source = DenseDualSource(self.design, [(0, self.design.shape[1])])
        members = self.ties.member_count
        return source.together(weigh_places, Solutions(
            ties=self.ties, class_index=np.zeros(members, dtype=np.int64), log_scale=np.zeros(members), log_density=np.log(SHARES)[None, :], grid=GRID,
            shift=self.shift, omega=self.omega, only=only, root=np.ones(SAMPLES), basis=self.basis,
            residual=self.outcome - self.projected @ self.means[0], squares=self.squares, noise=NOISE, resolution=resolution,
            bounds=self.gains(np.arange(members), np.zeros(SAMPLES)), moves=self.projected @ (self.means - self.means[0]).T,
        ))


def _apart(seed: int, records: int = 8) -> _Case:
    """Two stretches of four records with orthogonal columns between them, and three solutions that differ in both."""
    generator = np.random.default_rng(seed)
    raw = np.column_stack([np.ones(SAMPLES), generator.normal(size=(SAMPLES, records + 1))])
    basis = np.linalg.qr(raw)[0][:, 2:]
    mixing = np.zeros((records, records))
    mixing[:4, :4], mixing[4:, 4:] = generator.normal(size=(4, 4)), generator.normal(size=(records - 4, records - 4))
    return _Case(np.sqrt(SAMPLES) * basis @ mixing * 0.5, generator.normal(scale=0.2, size=records), generator.normal(scale=6.0, size=(3, records)), seed)


@pytest.mark.parametrize("seed", range(3))
def test_unlinked_places_have_the_weights_of_every_combination_of_solutions(seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Over all nine products that take one of three solutions in each of two places, weighed by their whole evidence, a solution's
    share at a place is its weight there. The covariates here are not orthogonal to the records, so the places are nearly so."""
    monkeypatch.setattr(place_weights, "STRETCH", 4)
    case = _apart(seed)
    pairs = list(product(range(3), repeat=2))
    logs = np.array([case.evidence(np.repeat(pair, 4)) for pair in pairs])
    share = np.exp(logs - logsumexp(logs))
    found = case.weighed(np.zeros((3, 0), dtype=bool))
    linked = np.abs((case.projected[:, :4] @ (case.means[1:, :4] - case.means[0, :4]).T).T @ (case.projected[:, 4:] @ (case.means[1:, 4:] - case.means[0, 4:]).T)).max() / NOISE
    assert found.weights.shape == (3, 2) and found.place.tolist() == [0] * 4 + [1] * 4
    for place in range(2):
        expected = np.array([sum(share[index] for index, pair in enumerate(pairs) if pair[place] == solution) for solution in range(3)])
        np.testing.assert_allclose(found.weights[:, place], expected, atol=1e-9 + 2.0 * linked)
    assert np.isnan(found.error)


def test_what_the_average_returns_is_its_own_law_s(monkeypatch: pytest.MonkeyPatch) -> None:
    """The means, the move, the variances and the spread are those of prod_b sum_c w_cb prod_j q_cj, formed densely. Members 1 and 5 are copies of
    record 1, one of them negated, and copies lie in one place."""
    monkeypatch.setattr(place_weights, "STRETCH", 4)
    generator = np.random.default_rng(5)
    ties = TieGroups(np.array([0, 1, 2, 3, 4, 1, 5, 6]), np.array([1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0]), 7)
    case = _Case(generator.normal(size=(SAMPLES, 7)), generator.normal(scale=0.2, size=8), generator.normal(scale=6.0, size=(3, 8)), 5, ties)
    found = case.weighed(np.zeros((3, 0), dtype=bool))
    assert found.place[1] == found.place[5] and np.all(np.diff(found.place[np.argsort(ties.group, kind="stable")]) >= 0)
    np.testing.assert_allclose(found.weights.sum(axis=0), 1.0, rtol=1e-12)
    own = found.weights[:, found.place]
    np.testing.assert_allclose(found.step, np.sum(own * case.means, axis=0) - case.means[0], atol=1e-12)
    np.testing.assert_allclose(found.move, case.projected @ found.step, atol=1e-10)
    np.testing.assert_allclose(found.variance, np.sum(own * case.variances, axis=0), rtol=1e-10)
    spread = np.zeros(SAMPLES)
    for place, weights in enumerate(found.weights.T):
        parts = case.projected[:, found.place == place] @ case.means[:, found.place == place].T
        spread += parts**2 @ weights - (parts @ weights) ** 2
    np.testing.assert_allclose(found.spread, spread, atol=1e-9)


def test_laws_in_single_precision_give_the_average_of_those_in_double(monkeypatch: pytest.MonkeyPatch) -> None:
    """A search holds its solutions' laws in single precision (``full_data_fit._Component``): no mean moves by a ten-thousandth of its standard deviation,
    also of effects ten standard deviations from zero."""
    monkeypatch.setattr(place_weights, "STRETCH", 2)
    case, only = _linked(3, 12, 4), np.zeros((4, 0), dtype=bool)
    assert np.max(np.abs(case.shift) * np.sqrt(np.exp(GRID[-1]) / (1.0 + np.exp(GRID[-1]) * case.omega))) > 3.0
    double = case.weighed(only)
    case.shift, case.omega = case.shift.astype(np.float32), case.omega.astype(np.float32)
    single = case.weighed(only)
    assert not np.array_equal(single.step, double.step)
    np.testing.assert_array_equal(single.place, double.place)
    np.testing.assert_allclose(single.weights, double.weights, atol=1e-4)
    np.testing.assert_array_less(np.abs(single.step - double.step), 1e-4 * np.sqrt(double.variance))
    np.testing.assert_allclose(single.variance, double.variance, rtol=1e-4)


def test_linked_neighbours_share_their_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """One effect at two near copies, the last record of a stretch and the first of the next. Each solution gives it to one of them, so
    weights of their own would leave it out or count it twice; they are one place, and the average keeps the whole effect."""
    monkeypatch.setattr(place_weights, "STRETCH", 4)
    generator = np.random.default_rng(6)
    design = generator.normal(size=(SAMPLES, 8))
    design[:, 4] = design[:, 3] + 0.02 * generator.normal(size=SAMPLES)
    shift = np.zeros((2, 8))
    shift[0, 3] = shift[1, 4] = 0.7 * SAMPLES / NOISE
    case = _Case(design, np.where(np.arange(8) == 3, 0.7, 0.0), shift, 6)
    found = case.weighed(np.zeros((2, 0), dtype=bool))
    assert found.place.tolist() == [0] * 8
    average = found.weights[:, 0] @ case.means
    assert average[3] + average[4] == pytest.approx(0.7, abs=0.1) and min(found.weights[:, 0]) > 0.01


def _linked(seed: int, records: int, solutions: int) -> _Case:
    """Records in linkage from end to end, and solutions that differ at all of them."""
    generator = np.random.default_rng([11, seed])
    design = generator.normal(size=(SAMPLES, records))
    for record in range(1, records):
        design[:, record] = 0.8 * design[:, record - 1] + 0.6 * design[:, record]
    return _Case(design, generator.normal(scale=0.15, size=records), generator.normal(scale=20.0, size=(solutions, records)), seed)


def _in_turn(case: _Case, place: np.ndarray, held: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """The weights at each of these places, and the average's move: from the ``held`` solutions' whole weights, one place after the other beside the rest."""
    places = [np.flatnonzero(place == index) for index in range(place.max() + 1)]
    begin = softmax(np.where(held, case.gains(np.arange(place.shape[0]), np.zeros(SAMPLES)), -np.inf))
    weights = [begin for _place in places]
    for index, members in enumerate(places):
        elsewhere = sum((case.move(own, others) for own, others in zip(weights, places) if others is not members), np.zeros(SAMPLES))
        weights[index] = softmax(np.where(held, case.gains(members, elsewhere), -np.inf))
    return weights, sum((case.move(own, members) for own, members in zip(weights, places)), np.zeros(SAMPLES))


@pytest.mark.parametrize("seed", range(4))
def test_each_place_is_weighed_beside_the_average_elsewhere(seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A signal that linkage shares between two places counts once: the average's evidence is above that of the whole solutions' weights at every place, from
    which it begins."""
    monkeypatch.setattr(place_weights, "STRETCH", 2)
    case = _linked(seed, 12, 4)
    found = case.weighed(np.zeros((4, 0), dtype=bool))
    weights, move = _in_turn(case, found.place, np.ones(4, dtype=bool))
    np.testing.assert_allclose(found.weights.T, weights, atol=1e-9)
    np.testing.assert_allclose(found.move, move, atol=1e-9)
    begin = np.tile(softmax(case.gains(np.arange(12), np.zeros(SAMPLES)))[:, None], (1, found.weights.shape[1]))
    assert found.weights.shape[1] > 1 and case.bound(found) >= case.bound(found._replace(weights=begin))


def test_the_error_is_the_jackknife_over_the_orders(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each order left out takes the solutions along that nothing else found, from the first weights on, at the same places. The average itself keeps them
    all, the last order's too."""
    monkeypatch.setattr(place_weights, "STRETCH", 2)
    case = _linked(1, 12, 4)
    only = np.array([[False, False, False], [True, False, False], [False, False, True], [False, False, False]])
    found = case.weighed(only)
    np.testing.assert_allclose(found.weights, case.weighed(np.zeros((4, 0), dtype=bool)).weights, atol=1e-12)
    without = np.array([_in_turn(case, found.place, ~only[:, order])[1] for order in range(3)])
    assert found.error == pytest.approx(2.0 / 3.0 * np.sum((without - without.mean(axis=0)) ** 2), rel=1e-7)


def test_a_repeat_takes_no_second_share(monkeypatch: pytest.MonkeyPatch) -> None:
    """Solutions within the resolution of each other at a place share one weight there, and it goes to the one with more evidence."""
    monkeypatch.setattr(place_weights, "STRETCH", 4)
    case = _apart(2)
    twice = _Case(case.design, np.zeros(8), np.vstack([case.shift, case.shift[1]]), 2)
    twice.outcome = case.outcome
    twice.omega = np.vstack([case.omega, case.omega[1]])
    twice.means, twice.variances = np.vstack([case.means, case.means[1]]), np.vstack([case.variances, case.variances[1]])
    once, again = (one.weighed(np.zeros((one.shift.shape[0], 0), dtype=bool), 1.0 / 16.0) for one in (case, twice))
    np.testing.assert_allclose(again.weights[1] + again.weights[3], once.weights[1], atol=1e-12)
    np.testing.assert_array_equal(np.minimum(again.weights[1], again.weights[3]), 0.0)


def test_a_part_of_a_tile_is_its_columns() -> None:
    generator = np.random.default_rng(7)
    codes = generator.integers(-127, 128, size=(23, 50)).astype(np.int8)
    tile = CodeBlockTile(codes, codes.mean(axis=1), codes.std(axis=1), np, 1 << 20)
    right = generator.normal(size=(23, 3))
    for start, stop in ((0, 8), (8, 23), (0, 23)):
        np.testing.assert_allclose(tile.part(start, stop).matmat(right[start:stop]), tile.columns(np.arange(start, stop)) @ right[start:stop], atol=1e-10)
