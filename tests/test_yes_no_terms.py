"""A yes/no trait's likelihood in four numbers a record (``yes_no_terms``), and the chains that draw from it, against sums and walks over the people themselves."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pytest
from scipy.special import expit

from sv_pgs import exponentials, lanes, piece_chains, visits, yes_no_terms
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.compiled import compiled
from sv_pgs.covariates import Adjusted
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.lanes import LANES, STATE, begin, uniform, write
from sv_pgs.piece_chains import Model, PieceChains
from sv_pgs.piece_sweeps import Pieces, shares_of
from sv_pgs.shared_crosses import WHOLE, steps_of
from sv_pgs.visits import SUMS, Law, Laws, laid
from sv_pgs.yes_no_terms import Asked, Reference, about, terms_of
from tests.test_piece_chains import in_one_read, read
from tests.test_piece_sweeps import Source


def _least_loss(chance: np.ndarray, covariates: np.ndarray, moved: np.ndarray) -> float:
    """K itself: what people of these chances lose if their log odds move so far and the covariates' effects follow, by Newton's method."""
    effects = -np.linalg.solve((covariates.T * (chance * (1.0 - chance))) @ covariates, covariates.T @ (chance * (1.0 - chance) * moved))
    for _turn in range(60):
        odds = covariates @ effects + moved
        now = expit(np.log(chance / (1.0 - chance)) + odds)
        step = np.linalg.solve((covariates.T * (now * (1.0 - now) + 1e-12)) @ covariates, covariates.T @ (now - chance))
        effects -= step / max(1.0, np.abs(step).max())
        if np.abs(step).max() < 1e-9:
            break
    odds = covariates @ effects + moved
    return float((np.logaddexp(np.log1p(-chance), np.log(chance) + odds) - chance * odds).sum())


@pytest.mark.parametrize("cases", [0.2, 0.01])
def test_a_records_own_curve_is_the_sum_over_its_people(cases: float) -> None:
    """Called genotypes of rare and common alleles, and dosages of common ones, for people whose chances differ. As far out as 12 nats."""
    rng, people = np.random.default_rng(4), 50_000
    side = np.where(rng.random(people) < 0.3, 1.0, 0.0)
    odds = np.log(cases / (1.0 - cases)) + 0.7 * side + 0.3 * rng.standard_normal(people)
    labels, covariates = (rng.random(people) < 1.0 / (1.0 + np.exp(-odds))).astype(np.float64), np.column_stack([np.ones(people), side])
    alleles = rng.binomial(2, np.array([0.002, 0.02, 0.4])[:, None], (3, people))
    blurred = np.clip(alleles[1:] + 0.15 * rng.standard_normal((2, people)), 0.0, 2.0)
    codes = np.rint(np.concatenate([alleles, blurred]) * CODES_PER_DOSAGE - CODES_PER_DOSAGE).astype(np.int8)
    reference = about(labels, covariates, 0.3 * side, np.ones(people, dtype=bool))
    assert np.max(np.abs(covariates.T @ reference.pull)) < 1e-4
    terms = terms_of(CodeBlockTile(codes, codes.mean(axis=1), codes.std(axis=1), np, 1 << 24).host_codes, Asked.about(reference, covariates))
    root = np.sqrt(reference.weights)[:, None] * covariates @ reference.factor
    for record, own in enumerate((codes - codes.mean(axis=1)[:, None]) / codes.std(axis=1)[:, None]):
        weighted = np.sqrt(reference.weights) * own
        square = weighted @ weighted - np.square(root.T @ weighted).sum()
        np.testing.assert_allclose([terms.square[record], terms.pull[record]], [square, own @ reference.pull / np.sqrt(square)], rtol=1e-6)
        for far in (-4.0, -1.5, 0.4, 1.5, 4.0):
            exact = _least_loss(reference.chance, covariates, far / np.sqrt(square) * own)
            assert abs(yes_no_terms._lost(far, terms.bend[record], terms.share[record], 1.0) - exact) < 0.03 + 0.03 * exact, (record, far, exact)


@pytest.mark.parametrize(("carriers", "ill"), [((0, 5), (0, 5)), ((5, 5), (5, 5)), ((5, 5), (3, 4)), ((3, 40), (0, 0)), ((30, 0), (30, 0))])
def test_no_likelihood_rises_for_ever(carriers: tuple[int, int], ill: tuple[int, int]) -> None:
    """Records whose carriers are all cases, or none, or whose chances differ tenfold, beside a covariate that takes a part of them: far out a likelihood is flat or falls, and near the truth it is the people's."""
    group = np.repeat([0, 1], [5_000, 400])
    labels, codes = np.zeros(group.size), np.full((1, group.size), -CODES_PER_DOSAGE, dtype=np.int8)
    for number, (size, share, found, cases) in enumerate(zip((5_000, 400), (0.004, 0.05), carriers, ill, strict=True)):
        own = np.flatnonzero(group == number)
        codes[0, own[:found]], labels[own[:cases]], labels[own[-int(size * share) :]] = 0, 1.0, 1.0
    covariates = np.column_stack([np.ones(group.size), group])
    reference = about(labels, covariates, np.zeros(group.size), np.ones(group.size, dtype=bool))
    terms = terms_of(CodeBlockTile(codes, codes.mean(axis=1), codes.std(axis=1), np, 1 << 20).host_codes, Asked.about(reference, covariates))
    pull, bend, share = terms.pull[0], terms.bend[0], terms.share[0]

    def height(far: float) -> float:
        return pull * far - yes_no_terms._lost(far, bend, share, 1.0)

    unit = np.sqrt(terms.square[0]) * codes.std() / CODES_PER_DOSAGE  # standard errors in one log odd per allele
    for way in (-1.0, 1.0):
        assert height(way * 2_000.0 * unit) - height(way * 1_000.0 * unit) < 0.1
    for effect in (-1.0, 0.5, 1.0):
        exact = _least_loss(reference.chance, covariates, effect * (codes[0] == 0).astype(np.float64))
        assert abs(yes_no_terms._lost(effect * unit, bend, share, 1.0) - exact) < 0.05 + 0.1 * exact, (effect, exact)


def test_chains_go_by_the_weights_that_their_tables_have() -> None:
    """In a disease of three in a thousand most weigh hardly anything, also most cases. Everybody has a share, the likelihood's slope is the same, and what is in steps stays so to the bit."""
    rng, people = np.random.default_rng(6), 20_000
    covariates = np.column_stack([np.ones(people), rng.standard_normal(people)])
    odds = -7.0 + 1.5 * covariates[:, 1]
    labels = (rng.random(people) < expit(odds)).astype(np.float64)
    reference = about(labels, covariates, np.zeros(people), np.arange(people) >= 100)
    model = Model.yes_no(Adjusted.alone(covariates), reference, None)
    own, half = model.reference, reference.weights.max() / WHOLE / 2.0
    shares = shares_of(np.square(model.root))
    np.testing.assert_array_equal(shares * steps_of(own.weights)[1], own.weights)
    assert not shares[:100].any() and shares[100:].min() > 0 and shares.max() == WHOLE
    assert np.max(np.abs(own.weights - reference.weights)[reference.weights >= half]) <= half * (1.0 + 1e-6)
    np.testing.assert_array_equal(own.pull, reference.pull)
    assert own.in_steps(covariates) is own
    np.testing.assert_allclose(own.predictors(model.residual[None])[0, 100:], reference.predictor[100:], atol=1e-4)


@compiled(error_model="numpy")
def _heights(line, shift, own):
    """The log likelihood at the points of the ``line``, whole lanes of them, by a record's ``own`` [``BENT``]."""
    heights = np.empty(line.shape[0], dtype=np.float32)
    for at in range(0, line.shape[0], LANES):
        far = lanes.read(line, at)
        write(heights, at, own[0] * far - visits._lost_at(own, far + shift))
    return heights


def _own(pull: float, bend: float, share: float) -> np.ndarray:
    """Of ``BENT`` what the curve alone says."""
    return np.array([pull, bend, share, yes_no_terms._scale(bend, share, 1.0), 0.0, 1.0], dtype=np.float32)


def test_heights_in_single_precision_are_those_in_double() -> None:
    far = np.linspace(-40.0, 40.0, 160, dtype=np.float32)
    for bend, square in ((1e-3, 1.0), (0.02, 1.0), (-0.3, 1.0), (1.0, 1.0), (-20.0, 1.0)):
        for share in (1e-6, 0.01, 0.5):
            heights = _heights(far, np.float32(0.7), _own(3.0, bend, share))
            exact = [3.0 * at - yes_no_terms._lost(at + 0.7, float(np.float32(bend)), float(np.float32(share)), square) for at in far.astype(np.float64)]
            # Of a nearly straight curve the difference of two terms counts, 4e6 times over at the least bend: a rounding of 1e-9 is .004 nats there.
            np.testing.assert_allclose(heights, exact, rtol=2e-5, atol=0.02, err_msg=str((bend, share)))
            slope, curvature = yes_no_terms._leaning(2.0, bend, share, square)
            # So many like people make this curve. With a case and a control among them the peak is where the slope says; beyond that it is held where one of the two is expected.
            people, odds = square / (bend**2 * share * (1.0 - share)), share / (1.0 - share) * np.exp(2.0 * bend)
            if people / (1.0 + max(odds, 1.0 / odds)) >= 1.0:
                assert abs(yes_no_terms._peak(slope, bend, share, square) - 2.0) < 1e-6, (bend, share)
            above, here, below = (yes_no_terms._lost(2.0 + step, bend, share, square) for step in (1e-3, 0.0, -1e-3))
            np.testing.assert_allclose([slope, curvature], [(above - below) / 2e-3, (above + below - 2.0 * here) / 1e-6], rtol=1e-3, atol=1e-9)


CARRIERS = [(200, 1_000, 0.01), (0, 200, 0.01), (6, 20, 0.05), (2, 5, 0.0005), (5, 5, 0.0005), (5, 10, 0.001), (30, 1_000, 0.001), (60, 6_000, 0.01), (950, 1_000, 0.2), (40, 40, 0.01)]
"""Cases among so many carriers, and the chance that each had."""


@pytest.mark.parametrize(("cases", "carriers", "chance"), CARRIERS)
@pytest.mark.parametrize("variance", [0.05, 2.0, 9.0])
def test_a_sum_over_the_points_is_the_integral(cases: int, carriers: int, chance: float, variance: float) -> None:
    """Carriers who all have the same chance: far more cases than expected, none, and hardly any expected, all about log odds without the record's own effect."""
    square = carriers * chance * (1.0 - chance)
    curve = np.empty((4, 1))
    yes_no_terms.in_units(np.array([[(cases - carriers * chance) / np.sqrt(square)], [1.0 / np.sqrt(square)], [chance]]), curve)
    spread = variance * square / curve[3, 0]
    assert spread > yes_no_terms.NARROW
    peak = yes_no_terms._peak(*curve[:, 0])
    far, apart = yes_no_terms._points(abs(peak) + yes_no_terms.BEYOND, yes_no_terms._end(yes_no_terms._gain(0.0, peak, *curve[:, 0]), spread))
    line = np.concatenate([-far[:0:-1], far]).astype(np.float32)
    mass = np.empty(line.size, dtype=np.float32)
    yes_no_terms._wide_masses(far, apart, far.size - 1, np.zeros(1), np.array([spread]), np.zeros((0, 1)), np.zeros((0, 1)), mass, np.empty((0, line.size), dtype=np.float32))
    heights = np.array([curve[0, 0] * at - yes_no_terms._lost(at, *curve[1:, 0]) for at in line.astype(np.float64)])
    effect = np.linspace(-1.0, 1.0, 800_001) * (12.0 * np.sqrt(variance) + 15.0)
    exact = cases * effect - carriers * np.log1p(chance * np.expm1(effect)) - 0.5 * np.square(effect) / variance
    exact = np.logaddexp.reduce(exact) + np.log((effect[1] - effect[0]) / np.sqrt(2.0 * np.pi * variance))
    assert abs(np.logaddexp.reduce(heights + mass) - exact) < 0.05


WEIGHTS, VARIANCES = np.array([0.9, 0.04, 0.03, 0.02, 0.01]), np.array([1e-7, 1e-3, 0.1, 1.0, 4.0])
"""A law with narrow and wide nodes, its variances those of log odds per allele."""


def _curves(cases: float, carriers: float, chance: float, members: int) -> tuple[Laws, float, np.ndarray]:
    """A law for ``members`` records like each other, their square, and what their visits need [members, ``BENT``]."""
    square = carriers * chance * (1.0 - chance)
    law = Law(np.log(WEIGHTS)[None], np.log(VARIANCES)[None], np.zeros(members), rates=np.array([[0.0, 0.0, 1.0, 1.0, 1.0], [0.0] * 5]), stretches=np.array([[0.0] * 5, [1.0] * 5]))
    laws = Laws(*laid([law], 2), *(values[None] for values in law.at(np.arange(members))))
    terms = np.repeat([[(cases - carriers * chance) / np.sqrt(square)], [1.0 / np.sqrt(square)], [chance]], members, axis=1)
    rows, curves = visits.bent({0: terms}, np.zeros(1, dtype=np.int64), np.full((1, members), square), 1)
    assert rows.tolist() == [0]
    return laws, square, curves[0]


def _ran(laws: Laws, square: float, curves: np.ndarray, shift: float, passes: int, seed: int, start: float = 0.0) -> np.ndarray:
    """The averages over the ``passes`` of a chain over records that are linked to nobody [``SUMS`` and the law's numbers, members], in standard errors. The others have moved the log odds along each by ``shift``, and the effects ``start``
    where it says. Between the first hundred passes and those that count the products are made from the effects again, as between two reads: a step of a thousand standard errors leaves its rounding in them."""
    members, none = len(curves), np.zeros(0, dtype=np.int64)
    effect, sums = np.full(members, start / np.sqrt(square), dtype=np.float32), np.empty((len(SUMS) + 2, members))
    table, close, load = np.diag(np.full(members, np.iinfo(np.int16).max, dtype=np.int16)), np.empty((members, visits.BLOCK), dtype=np.float32), np.zeros((members, 0), dtype=np.float32)
    for first in range(0, members, visits.BLOCK):
        visits._close(table, load, 0, first, close[first : first + visits.BLOCK])
    for before, counted, key in ((99, 1, seed), (0, passes, len(curves) + seed)):
        products = (np.sqrt(square) * (curves[:, 0] - shift) - square * effect.astype(np.float64)).astype(np.float32)[:, None]
        visits._passes(
            table, close, load, 0, none, np.zeros(members, dtype=np.int64),
            np.zeros((members, 1), dtype=np.uint64), laws, 0, 0.0, curves, np.full(members, square), 1.0, np.ones(members), np.arange(members), np.ones(members), products, 0, before, counted, key, np.float32(1.0), effect, sums,
        )
    sums /= passes
    sums[0], sums[1:3] = sums[0] * np.sqrt(square), sums[1:3] * square
    return sums


def _exactly(square: float, heights: Callable[[np.ndarray, int], np.ndarray]) -> np.ndarray:
    """The effect's mean and mean square in standard errors and the slopes of the evidence in the law's two numbers, where an effect under a node has the log likelihood ``heights``: a sum over a fine line for each node."""
    line = np.linspace(-14.0, 14.0, 40_001)
    found, tops = np.empty((len(WEIGHTS), 5)), np.empty(len(WEIGHTS))
    for m, (weight, variance) in enumerate(zip(WEIGHTS, VARIANCES * square)):
        far = np.sqrt(variance) * line
        height = np.log(weight) - 0.5 * line**2 + heights(far, m)
        tops[m] = height.max()
        density = np.exp(height - tops[m])
        found[m] = density.sum(), density @ far, density @ far**2, (m >= 2) * density.sum(), density @ (0.5 * (line**2 - 1.0))
    whole = np.exp(tops - tops.max()) @ found
    return whole[1:] / whole[0]


def _proposals(square: float, own: np.ndarray, shift: float) -> dict[str, np.ndarray]:
    """What a visit works out for each node of the law (``visits.WAYS``), and the nodes' variances in standard errors."""
    terms, ways = np.zeros((1, visits.KINDS, LANES), dtype=np.float32), np.empty((len(visits.WAYS), LANES), dtype=np.float32)
    terms[0, 0], terms[0, 1, : len(WEIGHTS)] = -np.inf, VARIANCES * square
    terms[0, 0, : len(WEIGHTS)] = np.log(WEIGHTS)
    visits._touching(own, np.float32(shift), terms, 0, ways)
    return dict(zip(visits.WAYS, ways[:, : len(WEIGHTS)].astype(np.float64))) | {"variance": VARIANCES * square}


@pytest.mark.parametrize(("cases", "carriers", "chance"), CARRIERS)
@pytest.mark.parametrize("off", [0.0, 1.0])
def test_visits_have_the_exact_law_whatever_the_parabolas_are(cases: int, carriers: int, chance: float, off: float) -> None:
    """Also where the others hold all of the effect or more, and where the search for the parabolas begins so many log odds ``off`` that most of their proposals are turned down. What is averaged are the proposals' laws
    with what being turned down changes: without that a bad parabola's averages would be its own law's, which is far away. And no chain gets stuck, wherever it starts."""
    members, passes = 64, 20_000
    laws, square, curves = _curves(cases, carriers, chance, members)
    curves[:, 4] += off / curves[:, 1]
    pull, bend, share, _scale, peak, _sharp = curves[0].astype(np.float64)
    seen = 0.0
    for turn, shift in enumerate((0.0, 0.5 * peak, peak, 1.5 * peak)):
        def likelihood(far: np.ndarray, _node: int) -> np.ndarray:
            return pull * far - _lost_at(far + shift, bend, share, 1.0) + yes_no_terms._lost(shift, bend, share, 1.0)

        exact, sums = _exactly(square, likelihood), _ran(laws, square, curves, shift, passes, turn, start=(0.0, -1e3, 1e3, 30.0)[turn])
        found = np.stack([sums[0], sums[1] + sums[2], *sums[len(SUMS):]])
        error = found.std(axis=1, ddof=1) / np.sqrt(members)
        # A mean square is rounded to so many digits in single precision.
        apart = np.abs(found.mean(axis=1) - exact)
        assert np.all(apart < 5.0 * error + 1e-4 * (1.0 + np.abs(exact))), (turn, found.mean(axis=1), exact, error)
        spread = exact[1] - exact[0] ** 2
        visits_for_one = passes * found[0].var(ddof=1) / spread
        print(f"VISITS {cases} of {carriers} off {off} turn {turn}: {visits_for_one:.1f} visits for one")
        assert visits_for_one < (10.0 if off == 0.0 else 100.0), (turn, visits_for_one)
        own = _proposals(square, curves[0], shift)
        weight = np.exp(own["level"] - own["level"].max()) * np.sqrt(own["part"])
        squares = own["part"] * own["variance"] + own["mean"] ** 2
        proposed = np.array([weight @ own["mean"], weight @ squares, weight[2:].sum(), weight @ (0.5 * (squares / own["variance"] - 1.0))]) / weight.sum()
        seen = max(seen, np.max(np.abs(proposed - exact) / (error + 1e-12)))
        print(f"PROPOSED {cases} of {carriers} off {off} turn {turn}: {proposed} for {exact}, {seen:.0f} errors")
    assert off == 0.0 or seen > 20.0


@pytest.mark.parametrize(("cases", "carriers", "chance"), [*CARRIERS, (3_100, 30_000, 0.1)])
def test_each_node_proposes_what_the_posterior_has_under_it(cases: int, carriers: int, chance: float) -> None:
    """More than half of its law is the posterior's under the node, and its weight is at most e^1/2 off, wherever the others have moved the log odds: so most proposals are taken."""
    _laws, square, curves = _curves(cases, carriers, chance, 1)
    pull, bend, share, _scale, peak, _sharp = curves[0].astype(np.float64)
    found, line = [], np.linspace(0.0, 1.0, 200_001)
    for shift in (0.0, 0.5 * peak, peak, 1.5 * peak):
        own = _proposals(square, curves[0], shift)
        for node, variance in enumerate(own["variance"]):
            # The likelihood may put the effects far outside of the node's own law.
            left, begin, end = own["part"][node] * variance, min(own["mean"][node], 0.0) - 14.0 * np.sqrt(variance), max(own["mean"][node], 0.0) + 14.0 * np.sqrt(variance)
            far = begin + (end - begin) * line
            posterior = pull * far - _lost_at(far + shift, bend, share, 1.0) - 0.5 * far**2 / variance
            top = posterior.max()
            posterior = np.exp(posterior - top)
            whole = posterior.sum()
            proposed = np.exp(-0.5 * (far - own["mean"][node]) ** 2 / left)
            shared = np.minimum(posterior / whole, proposed / proposed.sum()).sum()
            exact = np.log(WEIGHTS[node]) + top + np.log(whole * (far[1] - far[0]) / np.sqrt(2.0 * np.pi * variance))
            found.append((shift, node, shared, own["level"][node] + 0.5 * np.log(own["part"][node]) - exact))
    assert min(one[2] for one in found) > 0.5 and max(abs(one[3]) for one in found) < 0.5, "\n".join(f"{shift:.3g} {node} {shared:.3f} {weight:+.3f}" for shift, node, shared, weight in found)


def test_a_chain_finds_its_nodes_again() -> None:
    """Between two reads it has effects only. A node is then drawn as often as the law with that effect says."""
    count, nodes, single = 40_000, len(VARIANCES), np.float32
    grid, density = np.full((1, LANES), 0.0, dtype=single), np.full((1, LANES), -np.inf, dtype=single)
    grid[0, :nodes], density[0, :nodes] = np.log(VARIANCES), np.log(WEIGHTS)
    lots, nothing, node = np.random.default_rng(3).random((2, count)).astype(single), np.zeros(count, dtype=single), np.empty(count, dtype=np.int64)
    for effect in (0.0, 0.01, -0.4, 3.0):
        visits._nodes_of(nothing, np.zeros(count, dtype=np.uint8), density, grid, np.ones(LANES, dtype=single), nothing, nothing, np.full(count, effect, dtype=single), lots, np.empty(LANES, dtype=single), node)
        with np.errstate(under="ignore"):
            exact = WEIGHTS / np.sqrt(VARIANCES) * np.exp(-0.5 * effect**2 / VARIANCES)
        exact /= exact.sum()
        np.testing.assert_allclose(np.bincount(node, minlength=nodes) / count, exact, atol=5.0 * np.sqrt(0.25 / count))


@compiled()
def _random(keys, count):
    state, found = np.empty(STATE, dtype=np.uint32), np.empty((2, count, LANES), dtype=np.float32)
    begin(keys, state)
    for one in range(count):
        write(found[0, one], 0, uniform(state))
        write(found[1, one], 0, exponentials.normal(uniform(state), uniform(state)))
    return found


def test_random_numbers_of_a_lane_go_by_its_own_key() -> None:
    keys, count = np.arange(LANES), 100_000
    even, normal = found = _random(keys, count)
    other = keys + 100
    other[3] = keys[3]
    again = _random(other, count)
    np.testing.assert_array_equal(again[:, :, 3], found[:, :, 3])
    assert np.all(np.any(np.delete(again, 3, axis=2) != np.delete(found, 3, axis=2), axis=1))
    assert even.min() >= 0.0 and even.max() < 1.0
    np.testing.assert_allclose([even.mean(), even.var()], [0.5, 1.0 / 12.0], atol=0.002)
    # The first four moments of a normal number, each within five of its standard errors.
    for power, moment, spread in ((1, 0.0, 1.0), (2, 1.0, 2.0), (3, 0.0, 15.0), (4, 3.0, 96.0)):
        assert abs(np.mean(normal.astype(np.float64) ** power) - moment) < 5.0 * np.sqrt(spread / normal.size), power
    alike = np.corrcoef(normal.T) - np.eye(LANES)
    assert np.abs(alike).max() < 5.0 / np.sqrt(count)


def two_diseases(count: int) -> tuple[dict, Callable[..., PieceChains]]:
    """Three records, and what makes the ``count`` chains of each of some ``traits`` on a source: 30 % have the first, 5 % the second."""
    rng, people = np.random.default_rng(4), 2_000
    alleles, covariates, everybody = rng.binomial(2, [[0.3], [0.1], [0.02]], (3, people)), np.ones((people, 1)), np.ones(people, dtype=bool)
    codes = (alleles * CODES_PER_DOSAGE - CODES_PER_DOSAGE).astype(np.int8)
    means, scales = codes.mean(axis=1), codes.std(axis=1)
    problem = {"tiles": [CodeBlockTile(codes, means, scales, np, 1 << 24)], "bounds": [(0, 3)]}
    references = [about((rng.random(people) < share).astype(np.float64), covariates, np.zeros(people), everybody) for share in (0.3, 0.05)]
    law = Law(np.log([[0.7, 0.3]]), np.log([[1e-5, 0.5]]), 2.0 * np.log(scales / CODES_PER_DOSAGE), rates=np.array([[0.0, 1.0]]), stretches=np.array([[0.0, 1.0]]))

    def begun(traits: Sequence[int], source: Source) -> PieceChains:
        return PieceChains(
            source, Pieces([np.arange(3)]), np.arange(3), np.ones(3), {trait: Model.yes_no(Adjusted.alone(covariates), references[trait], law) for trait in traits},
            names=np.column_stack([np.repeat(traits, count), np.tile(np.arange(count), len(traits))]), sets=range(len(traits) * count), passes=5, seed=3, numbers=1,
        )

    return problem, begun


def test_yes_no_fits_drawn_as_one_set_have_the_bits_that_each_has_alone() -> None:
    """Also where the other one's law has more nodes, narrow and wide ones."""
    problem, begun = two_diseases(3)
    variances = np.log(np.append(np.geomspace(1e-8, 1e-3, 18), [0.05, 0.5, 2.0]))[None]

    def each(sources: Sequence[Source]) -> list[PieceChains]:
        fits = [begun([trait], source) for trait, source in enumerate(sources)]
        fits[1].laws[1] = fits[1].laws[1]._replace(
            log_density=np.full(variances.shape, -np.log(variances.size)), grid=variances, rates=np.linspace(-1.0, 1.0, variances.size)[None], stretches=np.ones(variances.shape),
        )
        return fits

    source = Source()
    alone, together = each([Source(), Source()]), each([source, source])
    assert len(piece_chains._alike(together)) == 1
    for _turn in range(3):
        for chains in alone:
            read(chains, problem, np.ones(3))
        in_one_read(source, problem, [(chains, np.ones(3), None) for chains in together])
    for chains, others in zip(alone, together, strict=True):
        assert np.any(chains.states() != 0.0)
        np.testing.assert_array_equal(chains.states(), others.states())
        np.testing.assert_array_equal(chains.averages(), others.averages())


@compiled(error_model="numpy")
def _lost_at(far, bend, share, square):
    found = np.empty(far.shape[0])
    for p in range(far.shape[0]):
        found[p] = yes_no_terms._lost(far[p], bend, share, square)
    return found


def test_a_trade_gains_what_both_orders_do() -> None:
    """In single precision, eight terms at a time, against one after the other in double."""
    rng = np.random.default_rng(11)

    def height(curves: np.ndarray, shift: np.ndarray, link: float, far: np.ndarray) -> float:
        orders = 0.0
        for one, other in ((0, 1), (1, 0)):
            for own, before in ((one, 0.0), (other, far[one])):
                there = shift[own] + link * before
                orders += yes_no_terms._lost(there, *curves[own, 1:]) - yes_no_terms._lost(there + far[own], *curves[own, 1:])
        return float(curves[:, 0] @ far + 0.5 * orders)

    for _trade in range(40):
        bend, share = rng.choice([-1.0, 1.0], 2) * np.exp(rng.uniform(np.log(0.02), 0.0, 2)), np.exp(rng.uniform(np.log(0.01), np.log(0.5), 2))
        curves = np.stack([_own(*of) for of in zip(rng.normal(0.0, 3.0, 2), bend, share)])
        exact_curves, link, (shift, held, new) = np.column_stack([curves[:, :3], np.ones(2)]).astype(np.float64), rng.uniform(-1.0, 1.0), rng.normal(0.0, 4.0, (3, 2))
        found = visits._bent_gain((curves[0], curves[1]), tuple(shift), link, tuple(held), tuple(new))
        np.testing.assert_allclose(found, height(exact_curves, shift, link, new) - height(exact_curves, shift, link, held), rtol=0.0, atol=0.01)


def test_growths_and_logarithms_are_right_to_the_last_digits() -> None:
    values = np.concatenate([np.linspace(-80.0, 80.0, 4_001), np.geomspace(1e-12, 1.0, 400), -np.geomspace(1e-12, 1.0, 400)]).astype(np.float32)
    found = np.array([exponentials.growth(value) for value in values])
    np.testing.assert_allclose(found, np.expm1(values.astype(np.float64)), rtol=1e-6)
    values = np.concatenate([np.linspace(-0.5, 3.0, 4_001), np.geomspace(1e-12, 1e34, 2_000)]).astype(np.float32)
    found = np.array([exponentials.logarithm(value) for value in values])
    np.testing.assert_allclose(found, np.log1p(values.astype(np.float64)), rtol=5e-7, atol=1e-30)


@compiled(error_model="numpy")
def _law(value, log_weight, variance):
    return np.log(np.exp(log_weight - 0.5 * value * value / variance).sum())


@compiled(error_model="numpy")
def _walked(alleles, design, people, cases, log_weight, variance, rates, stretches, reach, pairs, sweeps, seed):
    """Random walks of the effects per allele, of what one of two linked records takes from the other, of trades between them, and of the covariates' slopes, every group of like people looked at in every step.
    ``pairs``: two records, and 1, or -1 where one is like the other's negative.
    In two halves: the effects' means, the slopes of the evidence in the numbers of the law, and the effects' mean squares."""
    np.random.seed(seed)
    records, groups = alleles.shape
    effect, height, burn, found = np.zeros(records), np.zeros(groups), sweeps // 5, np.zeros((2, 2 + rates.shape[0], records))
    height += np.log(cases.sum() / (people.sum() - cases.sum()))
    for turn in range(sweeps):
        for place in range(records + design.shape[0] + 2 * pairs.shape[0]):
            way, change = np.zeros(records), 0.0
            width = 0.2 if np.random.random() < 0.3 else 2.0
            step = width * np.random.standard_normal()
            if place < records:
                way[place] = reach[place] * step
            elif place >= records + design.shape[0]:
                one, other, sign = pairs[(place - records - design.shape[0]) // 2]
                if (place - records - design.shape[0]) % 2:
                    way[one], way[other] = reach[one] * step, -sign * reach[one] * step
                else:
                    way[one], way[other] = sign * effect[other] - effect[one], sign * effect[one] - effect[other]
            moved = design[place - records] * (reach[place] * step) if records <= place < records + design.shape[0] else np.zeros(groups)
            for record in range(records):
                if way[record] != 0.0:
                    moved = moved + way[record] * alleles[record]
                    change += _law(effect[record] + way[record], log_weight[record], variance[record]) - _law(effect[record], log_weight[record], variance[record])
            for g in range(groups):
                if moved[g] != 0.0:
                    change += cases[g] * moved[g] - people[g] * (np.log1p(np.exp(height[g] + moved[g])) - np.log1p(np.exp(height[g])))
            if np.log(np.random.random()) < change:
                height += moved
                effect += way
        if turn >= burn:
            half = 2 * (turn - burn) // (sweeps - burn)
            found[half, 0] += effect
            found[half, 1 + rates.shape[0]] += effect * effect
            for record in range(records):
                chances = np.exp(log_weight[record] - 0.5 * effect[record] ** 2 / variance[record])
                for number in range(rates.shape[0]):
                    of_node = rates[number] + 0.5 * stretches[number] * (effect[record] ** 2 / variance[record] - 1.0)
                    found[half, 1 + number, record] += (chances * of_node).sum() / chances.sum()
    return found / ((sweeps - burn) / 2)


NAMES = ("200 of 1,000", "its near copy", "0 of 200", "its near copy", "200 of 1,000 alone", "0 of 200 alone", "6 of 20", "common", "linked to it", "common alone", "6 of 20 negated")


def few_cases() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """100,000 people of two ancestries with 1.5 and .4 % cases beside those that rare alleles make, about 1 % in all: (alleles [records, people], cases, covariates). The last member is the record
    before the common ones, negated."""
    rng, people = np.random.default_rng(8), 100_000
    side = np.arange(people) < 30_000
    labels, alleles, free = rng.random(people) < np.where(side, 0.015, 0.004), np.zeros((10, people), dtype=np.int64), rng.permutation(people)
    sets = np.split(free[: 1_000 + 200 + 1_000 + 200 + 20], np.cumsum([1_000, 200, 1_000, 200]))
    for record, carriers, ill in zip((0, 2, 4, 5, 6), sets, (200, 0, 200, 0, 6), strict=True):
        alleles[record, carriers], labels[carriers] = 1, np.arange(carriers.size) < ill
    alleles[1], alleles[3] = alleles[0], alleles[2]
    for record, carriers, others in ((1, sets[0], free[5_000:5_050]), (3, sets[1], free[6_000:6_010])):
        alleles[record, rng.choice(carriers, others.size, replace=False)], alleles[record, others] = 0, 1
    alleles[7:] = rng.binomial(2, 0.3, (3, people))
    alleles[8] = np.where(rng.random(people) < 0.8, alleles[7], alleles[8])
    return alleles, labels.astype(np.float64), np.column_stack([np.ones(people), side])


def _anew(labels: np.ndarray, covariates: np.ndarray, chains: PieceChains) -> Reference:
    """What the learner writes a trait's likelihood about (``law_learning.Starts.turn``)."""
    odds = chains.predictors(0)
    return about(labels, covariates, odds.mean(axis=0), np.ones(labels.size, dtype=bool), float(odds.var(axis=0, ddof=1).mean()))


def compared(reads: int = 400, sweeps: int = 40_000, count: int = 16, passes: int = 10) -> dict[str, np.ndarray]:
    """Of each member: the effect's ``mean`` in standard errors from the chains and from the walk, and the walk's halves, and so its mean ``square`` and its ``slopes`` in two numbers of the law; the chains' effects after every read."""
    alleles, labels, covariates = few_cases()
    codes = (alleles * CODES_PER_DOSAGE - CODES_PER_DOSAGE).astype(np.int8)
    means, scales, everybody = codes.mean(axis=1), codes.std(axis=1), np.ones(labels.size, dtype=bool)
    group, sign, members = np.array([*range(10), 6]), np.array([1.0] * 10 + [-1.0]), 11
    deviation, chances, variances = (scales / CODES_PER_DOSAGE)[group], np.array([0.9, 0.07, 0.03]), np.array([1e-5, 0.05, 2.0])
    rates, stretches = np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    law = Law(np.log(chances)[None], np.log(variances)[None], 2.0 * np.log(deviation), rates=rates, stretches=stretches)
    model = Model.yes_no(Adjusted.alone(covariates), about(labels, covariates, np.zeros(labels.size), everybody), law)
    chains = PieceChains(
        Source(), Pieces([np.arange(members)]), group, sign, {0: model}, names=np.column_stack([np.zeros(count, dtype=np.int64), np.arange(count)]), sets=range(count), passes=passes, seed=3, numbers=2,
    )
    problem, states = {"tiles": [CodeBlockTile(codes, means, scales, np, 1 << 24)], "bounds": [(0, 10)]}, []
    for turn in range(200 + reads):
        if turn in (20, 100, 180):
            chains.write_about(0, _anew(labels, covariates, chains))
        if turn == 200:
            chains.restart()
        read(chains, problem, np.ones(count))
        if turn >= 200:
            states.append(chains.states() / deviation)
    averages = chains.averages()
    # The predictors that the residuals stand for are those of the effects, but for the covariates' part.
    design = (codes - means[:, None])[group] * sign[:, None] / scales[group][:, None]
    left = chains.predictors(0) - chains.states().astype(np.float64) @ design
    left -= left @ np.linalg.qr(covariates)[0] @ np.linalg.qr(covariates)[0].T
    assert np.max(np.abs(left)) < 1e-2
    own = np.concatenate([alleles, -alleles[6:7]])
    kinds, which = np.unique(np.concatenate([own, covariates.T.astype(np.int64)]), axis=1, return_inverse=True)
    people, cases = np.bincount(which.ravel()).astype(np.float64), np.bincount(which.ravel(), weights=labels)
    square = np.square(own - own.mean(axis=1)[:, None]) @ (labels.mean() * np.ones(labels.size))
    error = 1.0 / np.sqrt(square)
    log_weight, variance = np.tile(np.log(chances) - 0.5 * np.log(variances), (members, 1)), np.tile(variances, (members, 1))
    halves = _walked(
        kinds[:members].astype(np.float64), kinds[members:].astype(np.float64), people, cases, log_weight, variance, rates, stretches, np.concatenate([np.minimum(error, 2.0), [0.05, 0.1]]),
        np.array([[0, 1, 1], [2, 3, 1], [7, 8, 1], [6, 10, -1]]), sweeps, 5,
    )
    halves[:, 0] /= error
    halves[:, -1] /= error * error
    return {
        "mean": averages[:, SUMS.index("mean")] / deviation / error, "exact": halves.mean(axis=0)[0], "halves": halves[:, 0],
        "square": (averages[:, SUMS.index("square of the mean")] + averages[:, SUMS.index("variance")]) / np.square(deviation * error), "exact square": halves.mean(axis=0)[-1], "halves of the square": halves[:, -1],
        "slopes": averages[:, len(SUMS) :], "exact slopes": halves.mean(axis=0)[1:-1], "halves of the slopes": halves[:, 1:-1], "states": np.array(states) / error,
    }


def test_a_trait_goes_by_the_weights_that_its_people_have_now() -> None:
    """An allele that lowers the odds to .03, and one that is with it on 14 % of the haplotypes and on another 1 % without it, in 5 % cases. While all people count alike they correlate at .96. About the
    odds as they are the first one's carriers hardly count, and it is far less: by the first table each visit would multiply the chains' distance from the posterior. What goes by
    the weights is that of chains which began with them, and no chain grows."""
    rng, people = np.random.default_rng(12), 100_000
    haplotypes = rng.random((2, people))
    alleles = np.stack([(haplotypes < below).sum(axis=0) for below in (0.14, 0.15)])
    protected, covariates, everybody = np.log(0.03) * alleles[0], np.ones((people, 1)), np.ones(people, dtype=bool)
    labels = (rng.random(people) < expit(protected - 2.63)).astype(np.float64)
    codes = (alleles * CODES_PER_DOSAGE - CODES_PER_DOSAGE).astype(np.int8)
    means, scales, count = codes.mean(axis=1), codes.std(axis=1), 8
    law = Law(np.zeros((1, 1)), np.zeros((1, 1)), 2.0 * np.log(scales / CODES_PER_DOSAGE))
    problem = {"tiles": [CodeBlockTile(codes, means, scales, np, 1 << 24)], "bounds": [(0, 2)]}
    first, now = (about(labels, covariates, score, everybody) for score in (np.zeros(people), protected))

    def begun(reference: Reference) -> PieceChains:
        model, names = Model.yes_no(Adjusted.alone(covariates), reference, law), np.column_stack([np.zeros(count, dtype=np.int64), np.arange(count)])
        return PieceChains(Source(), Pieces([np.arange(2)]), np.arange(2), np.ones(2), {0: model}, names=names, sets=range(count), passes=10, seed=3)

    chains, fresh = begun(first), begun(now)
    read(chains, problem, np.ones(count))
    old = chains._by_trait[0].tables.table(0)
    assert abs(old[0, 1]) > 0.95 * old[0, 0]
    chains.write_about(0, now)
    for _turn in range(20):
        read(chains, problem, np.ones(count))
    read(fresh, problem, np.ones(count))
    (own,), (wanted,) = chains._by_trait, fresh._by_trait
    now_there = wanted.tables.table(0)
    np.testing.assert_array_equal(own.tables.table(0), now_there)
    np.testing.assert_array_equal(own.links[0][1], wanted.links[0][1])
    assert abs(now_there[0, 1]) < 0.75 * old[0, 0]
    assert np.max(np.abs(chains.states() / (scales / CODES_PER_DOSAGE))) < 10.0


@pytest.mark.parametrize("variance", [0.0, 0.3, 3.0])
def test_a_reference_is_a_mean_over_what_the_chains_move(variance: float) -> None:
    """Every number of a person against a Gauss rule, and the covariates take nothing more from the slope."""
    rng, people = np.random.default_rng(21), 4_000
    covariates, everybody = np.column_stack([np.ones(people), rng.standard_normal(people)]), np.ones(people, dtype=bool)
    labels, score = (rng.random(people) < expit(0.5 * covariates[:, 1] - 2.0)).astype(np.float64), rng.standard_normal(people)
    found = about(labels, covariates, score, everybody, variance)
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    chance, weak = expit(found.predictor + np.sqrt(variance) * nodes[:, None]), 1.0 / (people * LOGISTIC_VARIANCE)
    weight, share = chance * (1.0 - chance), weights / weights.sum()
    for own, wanted in (
        *((own, chance**power) for power, own in enumerate(found.powers, 1)), (found.weights - weak, weight),
        (found.pull, labels - chance - weak * (found.predictor - np.log(labels.mean() / (1.0 - labels.mean())))),
    ):
        np.testing.assert_allclose(own, share @ wanted, atol=1e-6)
    assert np.max(np.abs(covariates.T @ found.pull)) < 1e-4


def _left_of_the_labels(relation: np.ndarray, labels: np.ndarray, level: float, draws: int, rng: np.random.Generator) -> np.ndarray:
    """The posterior mean of y - p for log odds of ``level`` + N(0, ``relation``): elliptical slice sampling under the people's likelihood itself."""
    root, signs = np.linalg.cholesky(relation + 1e-9 * np.eye(labels.size)), 2.0 * labels - 1.0

    def height(odds: np.ndarray) -> float:
        return -float(np.logaddexp(0.0, -signs * (level + odds)).sum())

    odds, total, early = np.zeros(labels.size), np.zeros(labels.size), draws // 10
    here = height(odds)
    for draw in range(early + draws):
        other, bar, angle = root @ rng.standard_normal(labels.size), here + np.log(rng.random()), 2.0 * np.pi * rng.random()
        low, high = angle - 2.0 * np.pi, angle
        moved = np.cos(angle) * odds + np.sin(angle) * other
        while (here := height(moved)) <= bar:
            low, high = (angle, high) if angle < 0.0 else (low, angle)
            angle = low + (high - low) * rng.random()
            moved = np.cos(angle) * odds + np.sin(angle) * other
        odds = moved
        if draw >= early:
            total += labels - expit(level + odds)
    return total / draws


def test_a_score_has_its_full_size_where_little_is_known() -> None:
    """400 small effects in 200 people, a fifth of them cases: the chains' log odds still differ by a variance of about 2. About their mean alone the score of new people is a tenth too small."""
    rng, people, records, variance, count = np.random.default_rng(22), 200, 400, 3.0, 16
    codes = (rng.binomial(2, 0.3, (records, people + 300)) * CODES_PER_DOSAGE - CODES_PER_DOSAGE).astype(np.int8)
    own = np.ascontiguousarray(codes[:, :people])
    means, scales = own.mean(axis=1), own.std(axis=1)
    genotypes = (codes - means[:, None]) / scales[:, None]
    odds = rng.normal(0.0, np.sqrt(variance / records), records) @ genotypes[:, :people]
    labels, covariates = np.zeros(people), np.ones((people, 1))
    labels[np.argsort(odds + rng.logistic(size=people))[-people // 5 :]] = 1.0
    law = Law(np.zeros((1, 1)), np.full((1, 1), np.log(variance / records)), np.zeros(records))
    model = Model.yes_no(Adjusted.alone(covariates), about(labels, covariates, np.zeros(people), np.ones(people, dtype=bool)), law)
    names = np.column_stack([np.zeros(count, dtype=np.int64), np.arange(count)])
    chains = PieceChains(Source(), Pieces([np.arange(records)]), np.arange(records), np.ones(records), {0: model}, names=names, sets=range(count), passes=10, seed=3)
    problem = {"tiles": [CodeBlockTile(own, means, scales, np, 1 << 24)], "bounds": [(0, records)]}
    for turn in range(300):
        if turn in (20, 60, 100):
            chains.write_about(0, _anew(labels, covariates, chains))
        if turn == 100:
            chains.restart()
        read(chains, problem, np.ones(count))
    score = chains.averages()[:, SUMS.index("mean")].mean(axis=0) @ genotypes[:, people:]
    # The package's weak prior gives the constant this variance.
    relation = variance / records * genotypes[:, :people].T @ genotypes[:, :people] + LOGISTIC_VARIANCE
    left = _left_of_the_labels(relation, labels, float(np.log(0.25)), 40_000, rng)
    exact = variance / records * (genotypes[:, :people] @ left) @ genotypes[:, people:]
    assert abs(score @ exact / (exact @ exact) - 1.0) < 0.04
    assert np.corrcoef(score, exact)[0, 1] > 0.99


def visits_apart(states: np.ndarray) -> np.ndarray:
    """How many of the ``states`` [turns, chains, members] in a row count as one independent one: twice the sum of their correlations, up to where the sum of two in a row isn't above 0."""
    away = states - states.mean(axis=(0, 1))
    size, found = np.square(away).mean(axis=(0, 1)), np.ones(states.shape[2])
    for member in range(states.shape[2]):
        for lag in range(1, len(states) // 2, 2):
            pair = sum(float((away[: -(lag + more), :, member] * away[lag + more :, :, member]).mean()) for more in (0, 1)) / size[member]
            if pair <= 0.0:
                break
            found[member] += 2.0 * pair
    return found


def test_a_chain_among_eight_has_the_distribution_of_one_alone() -> None:
    """64 chains with a processor's task of their own each, and 64 in eights: every effect's mean, its square and how often it is next to nothing, for two linked records that trade places, a common and a rare one.
    A chain's mean over the reads is one independent number. And the chains of a task know nothing of each other: that they propose the same trades leaves them independent, for each proposal by itself leaves the
    posterior of every chain as it is."""
    rng, people, count, reads = np.random.default_rng(21), 2_000, 64, 300
    alleles = rng.binomial(2, [[0.3], [0.3], [0.4], [0.01]], (4, people))
    alleles[1] = np.where(rng.random(people) < 0.85, alleles[0], alleles[1])
    covariates, everybody, group = np.ones((people, 1)), np.ones(people, dtype=bool), np.arange(4)
    labels = (rng.random(people) < expit(0.35 * alleles[0] - 1.7)).astype(np.float64)
    codes = (alleles * CODES_PER_DOSAGE - CODES_PER_DOSAGE).astype(np.int8)
    means, scales = codes.mean(axis=1), codes.std(axis=1)
    problem = {"tiles": [CodeBlockTile(codes, means, scales, np, 1 << 24)], "bounds": [(0, 4)]}
    law = Law(np.log([[0.7, 0.3]]), np.log([[1e-5, 0.5]]), 2.0 * np.log(scales / CODES_PER_DOSAGE))
    model = Model.yes_no(Adjusted.alone(covariates), about(labels, covariates, np.zeros(people), everybody), law)

    def states(traits: np.ndarray, chains: np.ndarray, seed: int) -> np.ndarray:
        """The effects after each read [reads, chains, records]."""
        ran = PieceChains(
            Source(), Pieces([group]), group, np.ones(4), dict.fromkeys(np.unique(traits).tolist(), model), names=np.column_stack([traits, chains]), sets=range(count), passes=5, seed=seed,
        )
        found = []
        for _turn in range(40 + reads):
            read(ran, problem, np.ones(count))
            found.append(ran.states() / (scales / CODES_PER_DOSAGE))
        assert ran._by_trait[0].links[0][0].tolist() == [0, 1]
        return np.array(found[40:])

    every, none = np.arange(count), np.zeros(count, dtype=np.int64)
    alone, together = states(every, none, 3), states(none, every, 4)
    one, eight = (np.stack([found.mean(axis=0), np.square(found).mean(axis=0), (np.abs(found) < 0.015).mean(axis=0)]) for found in (alone, together))
    noise = np.sqrt((one.var(axis=1, ddof=1) + eight.var(axis=1, ddof=1)) / count)
    assert np.max(noise) < 0.03
    assert np.max(np.abs(one.mean(axis=1) - eight.mean(axis=1)) / noise) < 4.5
    by_lane, tasks = eight.reshape(3, -1, LANES, 4).mean(axis=1), count // LANES
    assert np.max(np.abs(by_lane - one.mean(axis=1)[:, None]) / np.sqrt(one.var(axis=1, ddof=1) * (1.0 / tasks + 1.0 / count))[:, None]) < 5.0
    away = (together - together.mean(axis=(0, 1))) / together.std(axis=(0, 1))
    away = away.reshape(reads, tasks, LANES, 4)
    pairs = LANES * (LANES - 1)
    alike = ((np.square(away.sum(axis=2)) - np.square(away).sum(axis=2)) / pairs).mean(axis=(0, 1))
    assert np.max(np.abs(alike) / np.sqrt(visits_apart(together) / (reads * tasks * pairs / 2))) < 5.0


def test_chains_have_the_posterior_of_the_people_s_likelihood() -> None:
    """The worst record counts, not the mean of all: records with 200 cases among 1,000 carriers and with none among 200 at 1 % cases, alone and with a near copy."""
    found = compared()
    # What is missing in a mean square, over twice its root, is what is missing in the root: in standard errors, as the means are.
    twice = 2.0 * np.sqrt(found["exact square"])
    squares = (found["square"] / twice, found["exact square"] / twice, found["halves of the square"] / twice, 0.12)
    for mean, exact, halves, bar in ((found["mean"], found["exact"], found["halves"], 0.12), squares, (found["slopes"], found["exact slopes"], found["halves of the slopes"], 0.05)):
        apart = np.abs(mean.mean(axis=0) - exact)
        noise = np.sqrt(mean.var(axis=0, ddof=1) / len(mean) + np.square(halves[0] - halves[1]) / 4.0)
        assert np.max(noise) < bar, dict(zip(NAMES, noise.T.round(3).tolist()))
        assert np.max(apart) < bar, dict(zip(NAMES, apart.T.round(3).tolist()))
