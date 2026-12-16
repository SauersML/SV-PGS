"""What the mean-field ELBO misses of log p(y) (sv_pgs/evidence.py), against dense linear algebra and central differences.
Synthetic data only."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize

from sv_pgs.evidence import correction_curvature, correction_slope, evidence_correction, narrowed
from sv_pgs.marginal_variances import BlockGrams
from sv_pgs.mean_field import sweep
from sv_pgs.tie_members import TieGroups


def _squares(grams, ties):
    return np.concatenate([np.diagonal(grams.within_block(block)) for block in range(len(grams.blocks))])[ties.group]


def _correction(grams, ties, *arguments, **named):
    return evidence_correction(grams, ties, _squares(grams, ties), *arguments, 1 << 24, **named)


def _ties(group, sign=None):
    group = np.asarray(group, dtype=np.int64)
    return TieGroups(group=group, sign=np.ones(group.size) if sign is None else np.asarray(sign, dtype=np.float64), group_count=int(group.max()) + 1)


def _grams(design, noise, width):
    """X'X in blocks of ``width`` consecutive columns, with each block's Gram with the next."""
    blocks = [np.arange(start, min(start + width, design.shape[1])) for start in range(0, design.shape[1], width)]
    return BlockGrams(
        blocks=tuple(blocks), within=tuple(design[:, b].T @ design[:, b] for b in blocks),
        next_cross=tuple(design[:, a].T @ design[:, b] for a, b in zip(blocks, blocks[1:])), scale=1.0 / noise,
    )


def _fixed_point(design, target, log_density, node_variance, noise):
    """(ELBO, mean, variance, shift, third moment, residual) of the mean-field solution reached from zero."""
    count = design.shape[1]
    design, rows, squares = np.asfortranarray(design), np.arange(count), np.sum(design**2, axis=0)
    mean, variance, shift, third, fourth = (np.zeros(count) for _name in range(5))
    residual = target.copy()
    for _pass in range(20000):
        before = mean.copy()
        divergence, weighted_variance, residual_square, _sizes = sweep(
            design, squares, rows, np.zeros(count, dtype=np.int64), log_density[None, :], node_variance, np.log(node_variance), noise, mean,
            residual, variance, shift, third, fourth, rows,
        )
        if np.max(np.abs(mean - before)) < 1e-14:
            elbo = -0.5 * target.size * np.log(2.0 * np.pi * noise) - (residual_square + weighted_variance) / (2.0 * noise) - divergence
            return elbo, mean, variance, shift, third, residual
    raise AssertionError("coordinate ascent did not settle")


@pytest.mark.parametrize(("tied", "prior_variance"), [(False, 1e16), (True, 1e8)])
def test_a_wide_prior_needs_no_more_than_grams_in_single_precision(tied, prior_variance):
    """1 - t P is then far below the stored entries' rounding, which is all that C may miss."""
    for seed in range(8):
        rng = np.random.default_rng(seed)
        columns, noise = rng.standard_normal((60, 12)), 0.7
        columns[:, 1:] += 1.5 * columns[:, :-1]
        group, sign = np.array([*range(12), *[4] * tied]), np.array([1.0] * 12 + [-1.0] * tied)
        design, grams = columns[:, group] * sign, _grams(columns, noise, 12)
        precision = np.sum(design**2, axis=0) / noise
        # The mean-field solution of a Gaussian prior: 1 / v = 1 / s + P, about the posterior's own mean.
        response, variance = np.eye(group.size) / prior_variance + design.T @ design / noise, 1.0 / (1.0 / prior_variance + precision)
        missed = -0.5 * (np.sum(np.log(variance)) + np.linalg.slogdet(response)[1])
        shift = rng.standard_normal(group.size)
        single = replace(grams, within=(grams.within[0].astype(np.float32),))
        correction = evidence_correction(single, _ties(group, sign), precision, shift * variance, variance, shift, 60.0, 1e-9, 1 << 24)
        inflation = np.sum(np.diag(np.linalg.inv(columns.T @ columns)) * np.sum(columns**2, axis=0))
        np.testing.assert_allclose(correction.value, missed, atol=np.finfo(np.float32).eps * inflation)


def test_a_matrix_that_is_no_gram_is_refused():
    rng = np.random.default_rng(5)
    design = rng.standard_normal((60, 3))
    precision, variance, shift = np.sum(design**2, axis=0), np.sum(design**2, axis=0) ** -1, np.ones(3)
    wrong = design.T @ design
    wrong[0, 1] = wrong[1, 0] = 1.01 * np.sqrt(wrong[0, 0] * wrong[1, 1])
    with pytest.raises(FloatingPointError):
        evidence_correction(
            replace(_grams(design, 1.0, 3), within=(wrong,)), _ties(np.arange(3)), precision, shift * variance, variance, shift, 60.0, 1e-9, 1 << 24
        )


def test_rows_of_unequal_weight_need_no_grams_of_their_own():
    """The determinant with X'WX, from X'X alone: exact in the limit of many rows, here to a small part of what the weights change."""
    rng = np.random.default_rng(21)
    people, blocks, width = 4000, 4, 300
    columns = rng.standard_normal((people, blocks * width))
    for block in range(blocks):
        for column in range(block * width + 1, (block + 1) * width):
            columns[:, column] = 0.6 * columns[:, column - 1] + 0.8 * columns[:, column]
    weights = rng.gamma(1.0, 1.0, people)
    weights /= weights.mean()
    gram, level = columns.T @ (columns * weights[:, None]), 0.1
    precision = level * np.diag(gram)
    prior_variance = 0.5 / precision.mean()
    variance = 1.0 / (1.0 / prior_variance + precision)
    response = np.eye(precision.size) / prior_variance + level * gram
    missed = -0.5 * (np.sum(np.log(variance)) + np.linalg.slogdet(response)[1])
    shift = rng.standard_normal(precision.size)
    arguments = _ties(np.arange(precision.size)), precision, shift * variance, variance, shift, float(people), 1e-6, 1 << 28
    weighted, plain = (evidence_correction(_grams(columns, 1.0 / level, width), *arguments, weights=given) for given in (weights, None))
    np.testing.assert_allclose(weighted.value, missed, atol=0.05 * abs(plain.value - missed))
    # Where all weights are 1 nothing changes.
    even = evidence_correction(_grams(columns, 1.0 / level, width), *arguments, weights=np.ones(people))
    np.testing.assert_allclose([even.value, even.by_log_noise], [plain.value, plain.by_log_noise], rtol=1e-9)
    # Along the weights' common scale, q's variances 1 / (1 / s + P) following, its slope is the predictor variance's change.
    exact = np.einsum("ij,ij->i", columns @ np.linalg.inv(response), columns) - columns**2 @ variance
    along = weighted.by_log_noise + precision @ (variance**2 * weighted.by_within)
    np.testing.assert_allclose(2.0 * along, level * weights @ exact, rtol=0.02)


def test_the_corrected_elbo_is_the_evidence_of_a_gaussian_prior_with_a_tied_and_a_dead_effect():
    rng = np.random.default_rng(8)
    columns = rng.standard_normal((60, 90))
    columns[:, 1:] += 1.5 * columns[:, :-1]
    group, sign = np.append(np.arange(90), [4, 7]), np.append(np.ones(90), [-1.0, 1.0])
    design, noise, prior_variance = columns[:, group] * sign, 0.7, rng.uniform(0.01, 0.1, 92)
    target = design @ (rng.standard_normal(92) * np.sqrt(prior_variance)) + np.sqrt(noise) * rng.standard_normal(60)
    elbo, mean, variance, shift, *_rest = _fixed_point(design, target, np.zeros(1), prior_variance[:, None], noise)
    covariance = noise * np.eye(60) + (design * prior_variance) @ design.T
    evidence = -0.5 * (60.0 * np.log(2.0 * np.pi) + np.linalg.slogdet(covariance)[1] + target @ np.linalg.solve(covariance, target))
    correction = _correction(_grams(columns, noise, 90), _ties(group, sign), mean, variance, shift, 60.0, 1e-9)
    assert correction.value > 1.0
    np.testing.assert_allclose(elbo + correction.value, evidence, atol=1e-7)
    precision = np.diag(1.0 / prior_variance) + design.T @ design / noise
    np.testing.assert_allclose(2.0 * variance * correction.by_within, np.diag(np.linalg.inv(precision)) / variance - 1.0, rtol=1e-6)
    with_dead = [np.append(values, 0.0) for values in (mean, variance, shift)]
    dead = _correction(_grams(columns, noise, 90), _ties(np.append(group, 3), np.append(sign, 1.0)), *with_dead, 60.0, 1e-9)
    np.testing.assert_allclose([dead.value, dead.by_within[-1]], [correction.value, 0.0], rtol=1e-12)


def test_the_correction_is_finite_and_close_where_the_solution_of_two_near_copies_splits():
    """Two columns at correlation 0.995 under a sparse prior, the evidence by enumeration of its nodes. With l = 1 the
    correction is 0.6 nats too high just before the split."""
    copies, weights, nodes = np.array([[1.0, 0.995], [0.995, 1.0]]), np.array([0.99, 0.01]), np.array([0.05, 30.0])
    design = np.linalg.cholesky(copies).T
    errors, plain = [], []
    for effect in np.linspace(3.0, 3.54, 28):
        target = np.linalg.solve(design.T, effect * copies[:, 0])
        elbo, mean, variance, shift, *_rest = _fixed_point(design, target, np.log(weights), np.tile(nodes, (2, 1)), 1.0)
        densities = []
        for one, two in np.ndindex(2, 2):
            covariance = np.eye(2) + (design * nodes[[one, two]]) @ design.T
            densities.append(np.log(weights[one] * weights[two]) - 0.5 * (np.linalg.slogdet(covariance)[1] + target @ np.linalg.solve(covariance, target)))
        evidence = np.logaddexp.reduce(densities) - np.log(2.0 * np.pi)
        errors.append(elbo + _correction(_grams(design, 1.0, 2), _ties(np.arange(2)), mean, variance, shift, 1e9, 1e-9).value - evidence)
        plain.append(elbo - 0.5 * np.log(1.0 - 0.995**2 * np.prod(variance)) - evidence)
    assert max(plain) > 0.6
    assert max(np.abs(errors)) < 0.15


def test_the_correction_is_the_minimum_over_l_where_l_one_is_not_positive_definite():
    rng = np.random.default_rng(4)
    design = rng.standard_normal((50, 6))
    design[:, 3] = design[:, 2] + 0.05 * design[:, 3]
    squares, shift = np.sum(design**2, axis=0), np.array([1.0, 2.0, 3.0, -2.0, 1.0, 0.0])
    within = np.array([0.3, 0.6, 0.5, 0.7, 0.2, 0.4]) / squares
    between = np.array([0.1, 0.3, 1.1, 0.9, 0.0, 0.0]) / squares
    coupling = design.T @ design - np.diag(squares)
    assert np.linalg.eigvalsh(np.diag(1.0 / (within + between)) + coupling)[0] < 0.0

    def objective(log_level):
        level = np.exp(log_level)
        sign, determinant = np.linalg.slogdet(np.diag(1.0 / (within + between / level)) + coupling)
        value = 0.5 * np.sum(level - 1.0 - log_level) - 0.5 * (determinant + np.sum(np.log(within + between / level)))
        return value if sign > 0.0 and np.linalg.eigvalsh(np.diag(1.0 / (within + between / level)) + coupling)[0] > 0.0 else np.inf

    best = minimize(objective, np.full(6, 2.0), method="Nelder-Mead", options={"maxiter": 20000, "maxfev": 20000, "xatol": 1e-9, "fatol": 1e-12})
    for width in (6, 3):  # one block, and a border between the two near copies
        correction = _correction(_grams(design, 1.0, width), _ties(np.arange(6)), within * shift, within + between, shift, 1e9, 1e-10)
        np.testing.assert_allclose(correction.value, best.fun, atol=1e-6)


def test_narrow_parts_leave_out_no_more_than_their_share_of_the_correction():
    """400 columns, neighbours correlated by .9, in one block; the profile is summed here pair by pair."""
    rng, people, count, draws = np.random.default_rng(5), 800, 400, 10
    design = rng.standard_normal((people, count))
    for column in range(1, count):
        design[:, column] = 0.9 * design[:, column - 1] + np.sqrt(0.19) * design[:, column]
    grams, ties = _grams(design, 1.0, count), _ties(np.arange(count))
    squares = np.sum(design**2, axis=0)
    linked = (design.T @ design) ** 2 / np.outer(squares, squares) - 1.0 / people
    excess = np.array([[0.0] + [2.0 * np.trace(linked, lag) for lag in range(1, count)]])
    parts, share = narrowed(grams, excess, people, draws, 1 << 30), 0.5 / draws
    width = max(block.size for block in parts.blocks)
    assert excess[0, width + 1:].sum() <= share * excess.sum() < excess[0, width // 2:].sum()
    variance = 0.05 / squares
    whole, cut = (
        evidence_correction(held, ties, squares, np.zeros(count), variance, np.zeros(count), float(people), 1e-9, 1 << 30).value for held in (grams, parts)
    )
    assert abs(whole - cut) <= share * whole


def test_ld_between_all_pairs_does_not_make_a_block_one_window():
    """Two ancestries put r^2 near .07 on every pair of 600 columns, at any distance. The windows are then as wide as the cost allows,
    and C counts the pairs that no window holds at chance."""
    rng, people, count, draws = np.random.default_rng(6), 400, 600, 8
    design = rng.standard_normal((people, count)) + 0.6 * np.outer(np.repeat([1.0, -1.0], people // 2), rng.choice([1.0, -1.0], count))
    grams, ties, squares = _grams(design, 1.0, count), _ties(np.arange(count)), np.sum(design**2, axis=0)
    square = (design.T @ design) ** 2 / np.outer(squares, squares)
    np.fill_diagonal(square, 0.0)
    excess = np.array([[0.0] + [2.0 * np.trace(square - 1.0 / people, lag) for lag in range(1, count)]])
    parts = narrowed(grams, excess, people, draws, 1 << 30)
    width = max(block.size for block in parts.blocks)
    # A round costs no more than the genotypes' product with the draws and back; two columns more would.
    assert 4 / 3 * (2 * width) ** 3 * count / width <= 4 * people * count * draws < 4 / 3 * (2 * width + 4) ** 3 * count / (width + 2)
    # Effects so small that C is its second order.
    share = 1e-4
    whole, cut = (
        evidence_correction(held, ties, squares, np.zeros(count), share / squares, np.zeros(count), float(people), 1e-12, 1 << 30).value
        for held in (grams, parts)
    )
    part = np.repeat(np.arange(len(parts.blocks)), [block.size for block in parts.blocks])
    held_pairs = np.abs(part[:, None] - part) <= 1
    np.testing.assert_allclose(whole, 0.25 * share**2 * np.sum(square), rtol=0.03)
    np.testing.assert_allclose(cut, 0.25 * share**2 * np.sum(np.where(held_pairs, square, 1.0 / people)), rtol=0.03)
    assert cut < 0.25 * whole


def test_moments_of_another_noise_are_refused():
    design = np.random.default_rng(2).standard_normal((40, 3))
    squares = np.sum(design**2, axis=0)
    variance, shift = 1.0 / (1e-3 + squares), np.ones(3)
    assert _correction(_grams(design, 1.0, 3), _ties(np.arange(3)), variance, variance, shift, 40.0, 1e-9).value > 0.0
    with pytest.raises(ValueError, match="fixed point"):
        _correction(_grams(design, 0.99, 3), _ties(np.arange(3)), variance, variance, shift, 40.0, 1e-9)


def test_independent_blocks_agree_with_the_spectra_of_their_columns():
    """Blocks of 20 to 60 variants with LD inside and none between. For a Gaussian prior each block's term is a function of
    the eigenvalues of X_b'X_b in the prior's metric, and the d_b are found by plain substitution."""
    rng = np.random.default_rng(3)
    people, noise, sizes = 400, 0.6, [20, 60, 35, 45]
    columns = [rng.standard_normal((people, 1)) + 0.7 * rng.standard_normal((people, size)) for size in sizes]
    prior = [rng.uniform(0.001, 0.01, size) for size in sizes]
    design, prior_variance = np.hstack(columns), np.concatenate(prior)
    spectra = [np.linalg.eigvalsh(np.sqrt(s) * (x.T @ x) * np.sqrt(s)[:, None]) / noise for x, s in zip(columns, prior)]
    share = np.zeros(len(sizes))
    for _round in range(500):
        weight = (1.0 - share.sum()) / (1.0 - share)
        share = np.array([np.sum(w * values / (1.0 + w * values)) for w, values in zip(weight, spectra)]) / people
    logs = sum(np.sum(np.log1p(w * values)) for w, values in zip(weight, spectra))
    logs += people * (np.sum(np.log1p(-share)) - np.log1p(-share.sum()))
    variance = 1.0 / (1.0 / prior_variance + np.sum(design**2, axis=0) / noise)
    shift = rng.standard_normal(variance.size)
    moments = variance * shift, variance, shift
    blocks = tuple(np.split(np.arange(design.shape[1]), np.cumsum(sizes)[:-1]))
    grams = BlockGrams(blocks=blocks, within=tuple(x.T @ x for x in columns), next_cross=(), scale=1.0 / noise)
    correction = _correction(grams, _ties(np.arange(design.shape[1])), *moments, float(people), 1e-9)
    np.testing.assert_allclose(correction.value, 0.5 * (np.sum(np.log(prior_variance / variance)) - logs), atol=1e-6)
    zero = [np.zeros((a, b)) for a, b in zip(sizes, sizes[1:])]
    apart = _correction(replace(grams, next_cross=tuple(zero)), _ties(np.arange(design.shape[1])), *moments, float(people), 1e-9)
    assert apart.value == correction.value


@pytest.mark.parametrize("carried", [0.0, 0.9])
def test_blocks_and_the_chance_ld_between_them_give_the_whole_genomes_log_determinant(carried):
    """1,000 people, 600 variants whose LD runs across the block borders. The blocks alone miss 5 nats or more; with the
    chance LD the value is within the fluctuation of a log-determinant about its large-sample value, a fraction of a nat."""
    rng = np.random.default_rng(5)
    people, count, noise = 1000, 600, 0.5
    design = rng.standard_normal((people, count))
    for column in range(1, count):
        design[:, column] = carried * design[:, column - 1] + np.sqrt(1.0 - carried**2) * design[:, column]
    squares = np.sum(design**2, axis=0)
    prior_variance = rng.gamma(0.5, 2.0, count) * 0.5 / count
    variance = 1.0 / (1.0 / prior_variance + squares / noise)
    shift = rng.standard_normal(count)
    moments = variance * shift, variance, shift
    response = np.diag(1.0 / prior_variance) + design.T @ design / noise
    dense = -0.5 * (np.sum(np.log(variance)) + np.linalg.slogdet(response)[1])
    correction = _correction(_grams(design, noise, 50), _ties(np.arange(count)), *moments, float(people), 1e-6)
    alone = sum(
        _correction(_grams(design[:, rows], noise, 50), _ties(np.arange(50)), *(part[rows] for part in moments), float(people), 1e-6).value
        for rows in np.split(np.arange(count), 12)
    )
    assert dense - alone > 5.0
    np.testing.assert_allclose(correction.value, dense, atol=0.3)
    missing = np.diag(np.linalg.inv(response)) - variance
    np.testing.assert_allclose(2.0 * np.sum(correction.by_within * variance**2), np.sum(missing), rtol=0.01)


@pytest.mark.parametrize("correlation", [0.0, 0.9])
def test_the_slopes_over_many_blocks_with_strong_chance_ld_are_central_differences(correlation):
    """In w, in b and in log sigma^2. A block's share d_b that has not settled leaves the value right and the slopes wrong."""
    rng = np.random.default_rng(6)
    people, count = 110, 90
    design = rng.standard_normal((people, count))
    for column in range(1, count):
        design[:, column] = correlation * design[:, column - 1] + np.sqrt(1.0 - correlation**2) * design[:, column]
    squares, ties = np.sum(design**2, axis=0), _ties(np.arange(count))
    share, shift = rng.uniform(0.2, 0.9, count), rng.choice([-1.0, 1.0], count) * rng.uniform(0.5, 2.0, count)
    within, between = share / squares, rng.uniform(0.0, 0.8, count) * share / squares

    def correction(within, between, log_noise=0.0):
        noise = np.exp(log_noise)
        return _correction(_grams(design, noise, 9), ties, within * shift, within + between, shift, float(people), 1e-13)

    at = correction(within, between)
    assert at.value > 5.0
    # From another point's l and shares the answer is the same.
    other = correction(0.6 * within, 1.5 * between, 0.3)
    again = _correction(_grams(design, 1.0, 9), ties, within * shift, within + between, shift, float(people), 1e-13, start=other)
    np.testing.assert_allclose(again.value, at.value, rtol=1e-9)
    np.testing.assert_allclose(again.by_log_noise, at.by_log_noise, rtol=1e-6)
    np.testing.assert_allclose(again.by_between, at.by_between, rtol=1e-5)
    step = 1e-4
    for _direction in range(3):
        first, second = (rng.standard_normal(count) * part for part in (within, between))
        for by, one, two in ((at.by_within @ first, first, 0.0), (at.by_between @ second, 0.0, second)):
            up, down = (correction(within + sign * step * one, between + sign * step * two).value for sign in (1.0, -1.0))
            np.testing.assert_allclose(by, (up - down) / (2.0 * step), rtol=1e-5, atol=1e-6)
    up, down = (correction(within, between, sign * step).value for sign in (1.0, -1.0))
    np.testing.assert_allclose(at.by_log_noise, (up - down) / (2.0 * step), rtol=1e-5)

    # The second derivative against central differences of these slopes: moves in w, in b, in both with the noise, in the noise.
    first = np.column_stack([rng.standard_normal(count) * within, np.zeros(count), rng.standard_normal(count) * within, np.zeros(count)])
    second = np.column_stack([np.zeros(count), rng.standard_normal(count) * between, rng.standard_normal(count) * between, np.zeros(count)])
    noises = np.array([0.0, 0.0, 0.7, 1.0])
    curvature = correction_curvature(
        at, _grams(design, 1.0, 9), ties, np.sum(design**2, axis=0), within * shift, within + between, shift, float(people), first, second, noises, 1 << 24
    )
    ends = [[correction(within + move * first[:, k], between + move * second[:, k], move * noises[k]) for move in (step, -step)] for k in range(4)]
    differences = np.column_stack([
        (first.T @ (up.by_within - down.by_within) + second.T @ (up.by_between - down.by_between) + noises * (up.by_log_noise - down.by_log_noise)) / (2.0 * step)
        for up, down in ends
    ])
    # The differences' error shows in their asymmetry.
    error = np.max(np.abs(differences - differences.T))
    assert error < 1e-4 * np.max(np.abs(differences))
    np.testing.assert_allclose(curvature, 0.5 * (differences + differences.T), rtol=1e-4, atol=error)


@pytest.mark.parametrize("width", [20, 7])
def test_the_slope_of_the_corrected_elbo_is_its_central_difference(width):
    """In a mixture prior's log weight and scale, and in log sigma^2, every fixed point solved again."""
    rng = np.random.default_rng(12)
    people, count = 120, 20
    design = rng.standard_normal((people, count))
    design[:, 1:] += 1.2 * design[:, :-1]
    squares, ties = np.sum(design**2, axis=0), _ties(np.arange(count))
    target = design @ np.where(np.arange(count) % 6 == 2, 0.35, 0.02) + rng.standard_normal(people)
    nodes, tilt = np.array([1e-4, 3e-3, 0.1]), np.array([0.5, -0.3, -1.0])

    def prior(point):
        weights = tilt + point[0] * np.array([0.0, 0.0, 1.0])
        return weights - np.log(np.sum(np.exp(weights))), np.tile(nodes * np.exp(point[1]), (count, 1)), float(np.exp(point[2]))

    def solved(point):
        log_density, node_variance, noise = prior(point)
        state = _fixed_point(design, target, log_density, node_variance, noise)
        return state, _correction(_grams(design, noise, width), ties, *state[1:4], float(people), 1e-13), noise

    def moments(point, score, precision):
        """(log Z, mean, variance) at fixed score h sigma^2 and precision P sigma^2."""
        log_density, node_variance, noise = prior(point)
        shift, omega = (score / noise)[:, None], (precision / noise)[:, None]
        conditional = node_variance / (1.0 + node_variance * omega)
        logs = log_density - 0.5 * np.log1p(node_variance * omega) + 0.5 * shift**2 * conditional
        normalizer = np.log(np.sum(np.exp(logs), axis=1))
        weights = np.exp(logs - normalizer[:, None])
        mean = np.sum(weights * shift * conditional, axis=1)
        return normalizer, mean, np.sum(weights * (conditional + (shift * conditional) ** 2), axis=1) - mean**2

    at = np.array([0.0, 0.0, 0.0])
    (elbo, mean, variance, shift, third, residual), correction, noise = solved(at)
    response = np.diag(1.0 / variance - squares / noise) + design.T @ design / noise
    by = correction_slope(correction, mean, variance, shift, third, lambda right: np.linalg.solve(response, right))
    assert correction.value > 0.3
    for direction in np.eye(3):
        up, down = (moments(at + step * direction, shift * noise, squares) for step in (1e-5, -1e-5))
        normalizer, mean_step, variance_step = ((a - b) / 2e-5 for a, b in zip(up, down))
        slope = by.by_variance @ variance_step + by.by_mean @ mean_step
        if direction[2]:
            slope += (residual @ residual + squares @ variance) / (2.0 * noise) - 0.5 * people + by.by_log_noise
        else:
            slope += np.sum(normalizer)
        (above, more, _), (below, less, _) = solved(at + 1e-4 * direction), solved(at - 1e-4 * direction)
        difference = (above[0] + more.value - below[0] - less.value) / 2e-4
        np.testing.assert_allclose(slope, difference, rtol=1e-6, atol=1e-6)
        # The ELBO's own slope is not the corrected one's.
        assert abs((above[0] - below[0]) / 2e-4 - difference) > 0.01
