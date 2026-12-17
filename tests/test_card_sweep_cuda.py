"""Sweeps over wide blocks with the diseases' common correlation settle where coordinate ascent with exact products does."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.card_genotypes import CardGenotypes, Covariates, People
from sv_pgs.card_sweep import CardSweeps, Laws
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.mean_field import law_moments, node_terms
from tests.packed import packed_genotypes

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda

PEOPLE, PADDED, RECORDS, WIDTH, DISEASES, NODES = 3_900, 4_096, 600, 256, 3, 40
RARE, CARRIERS = np.array([6, 262, 518]), np.array([7, 8, 9])


def _problem(apart: bool, rare: bool = False):
    """Records in runs of twenty that share ancestors, a fifth of them dosages, and diseases with 50, 10 and 2 % cases whose weights follow a covariate.
    ``apart``: forty records are one and the same in a tenth of the people, who alone have the first disease, and unrelated in the others.
    ``rare``: a record of each block has one carrier, a case of the last disease."""
    rng = np.random.default_rng(11)
    alleles = np.zeros((RECORDS, 2 * PADDED), dtype=np.int8)
    for record in range(RECORDS):
        fresh = rng.random(2 * PADDED) < rng.uniform(0.05, 0.5)
        alleles[record] = fresh if record % 20 == 0 else np.where(rng.random(2 * PADDED) < 0.9, alleles[record - 1], fresh)
    if apart:
        alleles[:40] = rng.random((40, 2 * PADDED)) < 0.3
        alleles[1:40, : 2 * (PADDED // 10)] = alleles[0, : 2 * (PADDED // 10)]
    if rare:
        alleles[RARE] = 0
        alleles[RARE, 2 * CARRIERS] = 1
    codes = 127 * (alleles[:, ::2] + alleles[:, 1::2] - 1)
    codes[::5] = np.clip(codes[::5] + rng.integers(-20, 21, codes[::5].shape), -127, 127)
    codes = codes.astype(np.int8)
    covariates = np.concatenate([np.ones((1, PADDED)), rng.standard_normal((2, PADDED))]).astype(np.float32)
    covariates[:, PEOPLE:] = 0.0
    chance = 1.0 / (1.0 + np.exp(-(np.log([[1.0], [0.11], [0.02]]) + np.array([[0.2], [1.0], [1.5]]) * covariates[1])))
    weights = (chance * (1.0 - chance)).astype(np.float32)
    weights[:, PEOPLE:] = 0.0
    if apart:
        weights[0, PADDED // 10 :] *= 1e-3
    means, scales = codes[:, :PEOPLE].mean(axis=1), codes[:, :PEOPLE].std(axis=1)
    design = (codes - means[:, None]) / scales[:, None]
    design[:, PEOPLE:] = 0.0
    effects = np.where(rng.random((DISEASES, RECORDS)) < 0.03, rng.normal(0.0, 0.3, (DISEASES, RECORDS)), 0.0)
    effects[0, 0] = 0.5 if apart else effects[0, 0]
    residuals = weights * (effects @ design) + np.sqrt(weights) * rng.standard_normal(weights.shape)
    if rare:
        residuals[-1, CARRIERS] = 1.0 - chance[-1, CARRIERS]
    return codes, means, scales, design, covariates, weights, residuals


def _exact(design, covariates, weights, residuals, squares, log_density, grid, passes, start):
    """Coordinate ascent from the means ``start``, one record at a time with its exact product."""
    means, objective = start.copy(), np.zeros(DISEASES)
    for disease in range(DISEASES):
        root = np.sqrt(weights[disease].astype(float))
        basis = np.linalg.qr((covariates * root).T)[0]
        rows = design * root
        rows = rows - (rows @ basis) @ basis.T
        residual = np.divide(residuals[disease], root, out=np.zeros(PADDED), where=root > 0.0)
        residual -= basis @ (basis.T @ residual)
        residual -= means[:, disease] @ rows
        base, conditional = np.empty((RECORDS, NODES)), np.empty((RECORDS, NODES))
        node_terms(np.zeros(RECORDS), grid[None], squares[:, disease], np.zeros(RECORDS, dtype=np.int64), log_density[None], base, conditional)
        mean, scratch, divergence = means[:, disease], np.empty(NODES), np.zeros(RECORDS)
        for _pass in range(passes):
            for record in range(RECORDS):
                shift = rows[record] @ residual + squares[record, disease] * mean[record]
                normalizer, moved = law_moments(shift, base[record], conditional[record], scratch)[:2]
                residual -= (moved - mean[record]) * rows[record]
                mean[record] = moved
                divergence[record] = shift * moved - 0.5 * squares[record, disease] * moved**2 - normalizer
        objective[disease] = 0.5 * residual @ residual + divergence.sum()
    return means, objective


def _swept(problem, stretches, passes, beside=(1, 1, 1), turns=None, directly=False, empty=0):
    """The card's laws after so many passes, with each disease's ``turns`` [record][disease] or the records in their own order, with the residuals before and after them and every pass's objective.
    The law's top ``empty`` nodes have no weight."""
    codes, means, scales, design, covariates, weights, residuals = problem
    squares = np.empty((RECORDS, DISEASES))
    for disease, weight in enumerate(weights.astype(float)):
        cross = (design * weight) @ covariates.T
        squares[:, disease] = (design**2) @ weight - np.einsum("ij,jk,ik->i", cross, np.linalg.inv((covariates * weight) @ covariates.T), cross)
    grid = np.linspace(-14.0, -1.0, NODES)
    density = np.exp(-0.5 * (grid + 11.0) ** 2) + 0.03 * np.exp(-0.5 * (grid + 2.4) ** 2)
    density[NODES - empty :] = 0.0
    density /= density.sum()
    packed = packed_genotypes(cupy, codes[:, :PEOPLE])
    assert np.count_nonzero(packed.fractions) == RECORDS // 5
    genotypes, blocks = CardGenotypes(cupy, PEOPLE, packed, means, scales, WIDTH * max(beside), DISEASES), iter(np.diff([*range(0, RECORDS, WIDTH), RECORDS]))
    adjusting = [Covariates(cupy, cupy.asarray(covariates))] * DISEASES
    state = People(cupy, adjusting, cupy.asarray(weights), cupy.asarray(residuals.astype(np.float32)), np.arange(DISEASES))
    genotypes.arrange([[next(blocks) for _block in range(count)] for count in beside], np.arange(RECORDS), np.ones(RECORDS))
    sweeps = CardSweeps(cupy, genotypes, WIDTH, stretches)
    sweeps.seat(DISEASES)
    sweeps.directly = directly
    shape = (RECORDS, DISEASES)
    turns = np.tile((np.arange(RECORDS) % WIDTH)[:, None], DISEASES) if turns is None else turns
    laws = Laws(
        cupy.asarray(turns, dtype=np.uint16), cupy.asarray(squares), cupy.zeros(shape), cupy.zeros(RECORDS, dtype=np.int32), cupy.asarray(np.tile(density, (DISEASES, 1, 1)).astype(np.float32)),
        cupy.asarray(np.tile(np.exp(grid), (DISEASES, 1)).astype(np.float32)), cupy.ones(DISEASES), cupy.ones(DISEASES), cupy.zeros(shape), cupy.zeros(shape), cupy.zeros(shape),
        cupy.full(shape, np.nan, dtype=np.float32),
    )
    genotypes.begin(state)
    start = state.residuals.get().astype(float)
    objectives = []
    for _pass in range(passes):
        sweeps.sweep(state, laws, 1, 1e-7)
        objectives.append(sweeps.objective.get())
    return sweeps, laws, squares, density, grid, start, state.residuals.get().astype(float), np.array(objectives)


def _drift(problem, start, end, means):
    """How far each disease's r is from what the means leave of its start, of its size, in units of its noise and without the covariates' part."""
    _codes, _means, _scales, design, covariates, weights, _residuals = problem
    found = []
    for disease, weight in enumerate(weights[:, :PEOPLE].astype(float)):
        root = np.sqrt(weight)
        basis = np.linalg.qr((covariates[:, :PEOPLE] * root).T)[0]
        first, last = start[disease, :PEOPLE] / root, end[disease, :PEOPLE] / root
        off = last - first + root * (design[:, :PEOPLE].T @ means[:, disease])
        found.append(np.linalg.norm(off - basis @ (basis.T @ off)) / np.linalg.norm(first - basis @ (basis.T @ first)))
    return np.array(found)


@pytest.mark.parametrize(("stretches", "beside", "directly", "empty"), (
    (1, (1, 1, 1), False, 0), (8, (1, 1, 1), False, 0), (1, (2, 1), False, 0), (1, (3,), False, 0), (1, (2, 1), True, 0), (1, (1, 1, 1), False, 18),
))
def test_exact_coordinate_ascent_stays_where_the_sweeps_settle(stretches: int, beside: tuple[int, ...], directly: bool, empty: int) -> None:
    """Records in runs have several solutions, so ascent from zero can end at another one than the sweeps do. A run goes on from block to block, so
    blocks that step together have more in common here than blocks far apart. With ``empty`` nodes at the law's top one record is so strong that the top one's
    exponent is over a hundred above that of every node with a weight."""
    problem, passes = _problem(False), 150
    _codes, _means, _scales, design, covariates, weights, residuals = problem
    if empty:
        residuals[0] += weights[0] * 0.8 * design[0]
    sweeps, laws, squares, density, grid, start, end, _objectives = _swept(problem, stretches, passes, beside, directly=directly, empty=empty)
    assert float(sweeps.largest.max()) < 1e-4
    found = laws.mean.get()
    with np.errstate(divide="ignore"):
        log_density = np.log(density)
    wanted, _objective = _exact(design, covariates, weights, residuals, squares, log_density, grid, 20, found)
    scores, exact = design.T @ found, design.T @ wanted
    assert np.abs(scores - exact).max() <= 1e-3 * np.abs(exact).max()
    assert _drift(problem, start, end, found).max() <= 2e-6


@pytest.mark.parametrize("directly", (False, True))
@pytest.mark.parametrize("passes", (1, 50))
def test_r_stays_the_means_own_beside_a_step_far_larger_than_all_others(passes: int, directly: bool) -> None:
    """A case alone with an allele: its step per allele is some hundred times the others', which keep fewer digits beside it."""
    problem = _problem(False, rare=True)
    _sweeps, laws, _squares, _density, _grid, start, end, _objectives = _swept(problem, 1, passes, directly=directly)
    means, scales = laws.mean.get(), problem[2]
    sizes = np.abs(means[:, -1] / scales)
    assert np.all(sizes[RARE] > 30 * np.median(sizes))
    drift = _drift(problem, start, end, means)
    print("r is off the means' own by", drift, "after", passes, "passes")
    assert drift.max() <= 2e-6


@pytest.mark.parametrize("beside", ((1, 1, 1), (3,)))
def test_a_disease_s_turns_are_the_order_its_records_are_visited_in(beside: tuple[int, ...]) -> None:
    """Each disease with turns of its own beside the others sweeps as it does over records that are laid out in that order."""
    problem, rng = _problem(False), np.random.default_rng(3)
    codes, means, scales, design, covariates, weights, residuals = problem
    turns = np.stack([np.concatenate([rng.permutation(min(WIDTH, RECORDS - first)) for first in range(0, RECORDS, WIDTH)]) for _disease in range(DISEASES)], axis=1)
    found, plain = (_swept(problem, 1, 3, beside, given)[1].mean.get() for given in (turns, None))
    for disease in range(DISEASES):
        order = turns[:, disease] + np.arange(RECORDS) // WIDTH * WIDTH
        laid = codes[order], means[order], scales[order], design[order], covariates, weights, residuals
        wanted, size = _swept(laid, 1, 3, beside)[1].mean.get()[:, disease], np.abs(found[:, disease]).max()
        np.testing.assert_allclose(found[order, disease], wanted, atol=1e-5 * size)
        assert np.abs(plain[:, disease] - found[:, disease]).max() > 1e-3 * size


def test_the_tables_are_the_genotypes_own_correlations() -> None:
    """Over all people, whoever counts for a disease: to the unit, and nothing with a record that doesn't vary."""
    codes = _problem(False)[0][:WIDTH, :PEOPLE]
    codes[7], codes[8] = 127, 0
    genotypes = CardGenotypes(cupy, PEOPLE, packed_genotypes(cupy, codes), codes.mean(axis=1), np.maximum(codes.std(axis=1), 1.0), WIDTH, 1)
    genotypes.arrange([[WIDTH - 9]], np.arange(WIDTH - 9), np.where(np.arange(WIDTH - 9) % 3 == 0, -1, 1))
    (table,), signed = CardSweeps(cupy, genotypes, WIDTH, 1).tables, codes[: WIDTH - 9].astype(float)
    signed[::3] *= -1.0
    centred = signed - signed.mean(axis=1, keepdims=True)
    sizes = np.linalg.norm(centred, axis=1)
    wanted = np.zeros((WIDTH, WIDTH))
    wanted[: WIDTH - 9, : WIDTH - 9] = centred @ centred.T / np.outer(np.where(sizes > 0.0, sizes, np.inf), np.where(sizes > 0.0, sizes, np.inf)) * 32_767.0
    assert not sizes[7:9].any() and np.abs(table.get() - wanted).max() <= 1.0


@pytest.mark.parametrize("directly", (False, True))
def test_a_disease_whose_people_have_other_correlations_never_gets_worse_and_still_settles(directly: bool) -> None:
    problem = _problem(True)
    _codes, _means, _scales, design, covariates, weights, residuals = problem
    sweeps, laws, squares, density, grid, _start, _end, objectives = _swept(problem, 1, 1_000, directly=directly)
    assert float(sweeps.largest.max()) < 1e-4 and sweeps.shortened[0] > 0
    moves = np.diff(objectives, axis=0)  # from the second pass on: the first one makes the laws
    assert moves.max() <= 1e-3 and np.abs(moves[-1]).max() <= 1e-3
    # Every law is its own at the exact products: nothing is left to do for any record.
    found = laws.mean.get()
    for disease, weight in enumerate(weights.astype(float)):
        own = covariates.astype(float)
        left = residuals[disease] - weight * (design.T @ found[:, disease])
        left -= weight * (own.T @ np.linalg.solve((own * weight) @ own.T, own @ left))
        shift, precision = design @ left + squares[:, disease] * found[:, disease], squares[:, disease]
        base, conditional, scratch = np.empty((RECORDS, NODES)), np.empty((RECORDS, NODES)), np.empty(NODES)
        node_terms(np.zeros(RECORDS), grid[None], precision, np.zeros(RECORDS, dtype=np.int64), np.log(density)[None], base, conditional)
        exact = np.array([law_moments(shift[record], base[record], conditional[record], scratch)[1] for record in range(RECORDS)])
        np.testing.assert_allclose(found[:, disease] * np.sqrt(precision), exact * np.sqrt(precision), atol=2e-3)
