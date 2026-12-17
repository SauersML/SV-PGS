"""Many diseases' forms T'R^-1 T on a card are the dense ones, also where R has a negative direction, and so is the preparation."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs import card_solves
from sv_pgs.card_genotypes import CardGenotypes, People
from sv_pgs.card_solves import CardSolves
from sv_pgs.compute_budget import _try_import_cupy

cupy = _try_import_cupy()
pytestmark = pytest.mark.skipif(cupy is None, reason="needs a CUDA device")

PEOPLE, PADDED, WIDTH, BLOCKS, DISEASES = 3_000, 3_072, 64, 4, 3
MIDDLES = ((0, 1, 2), (3,))


def _problem():
    rng = np.random.default_rng(9)
    ancestors = rng.binomial(1, 0.3, (BLOCKS, 12, 2, PEOPLE))
    chosen = rng.integers(0, 12, (BLOCKS, WIDTH))
    whole = np.concatenate([ancestors[block, chosen[block]].sum(axis=1) for block in range(BLOCKS)])
    codes = (127 * (np.where(rng.random(whole.shape) < 0.1, rng.binomial(2, 0.3, whole.shape), whole) - 1)).astype(np.int8)
    means, scales = codes.mean(axis=1), codes.std(axis=1)
    covariates = np.zeros((3, PADDED), dtype=np.float32)
    covariates[0, :PEOPLE], covariates[1:, :PEOPLE] = 1.0, rng.standard_normal((2, PEOPLE))
    covariates[2, 7] = 40.0
    weights = np.zeros((DISEASES, PADDED), dtype=np.float32)
    weights[:, :PEOPLE] = 0.2 / (1.0 + np.exp(-rng.standard_normal((DISEASES, PEOPLE)) - np.array([[-3.0], [0.0], [2.0]])))
    design = ((codes - means[:, None]) / scales[:, None]).T
    noise = np.array([0.7, 1.0, 1.0])
    grams = []
    for disease in range(DISEASES):
        root = np.sqrt(weights[disease, :PEOPLE].astype(float))[:, None]
        basis = np.linalg.qr(root * covariates[:, :PEOPLE].T)[0]
        rows = root * design
        rows -= basis @ (basis.T @ rows)
        grams.append(rows.T @ rows / noise[disease])
    precision = 100.0 * np.exp(rng.standard_normal((BLOCKS * WIDTH, DISEASES)))
    # Two records that are nearly the same, both wider than their likelihood: their difference is a negative direction.
    pairs = np.concatenate([block * WIDTH + np.flatnonzero(chosen[block] == np.bincount(chosen[block]).argmax())[:2] for block in range(BLOCKS)])
    precision[pairs, 1] = -0.5 * np.diagonal(grams[1])[pairs]
    basis = np.linalg.qr(covariates[:, :PEOPLE].T)[0]
    free = design - basis @ (basis.T @ design)
    people = [np.linalg.qr(free[:, block * WIDTH : (block + 1) * WIDTH] @ rng.standard_normal((WIDTH, 20)))[0] for block in range(BLOCKS)]
    loadings = [(free[:, block * WIDTH : (block + 1) * WIDTH].T @ people[block]).astype(np.float32) for block in range(BLOCKS)]
    middles = [(members, (lambda beside: beside.T @ beside)(np.hstack([people[block] for block in members]))) for members in MIDDLES]
    card = CardGenotypes(cupy, PEOPLE, WIDTH, 4)
    for first in range(0, BLOCKS * WIDTH, WIDTH):
        card.load(first, codes[first : first + WIDTH], means[first : first + WIDTH], scales[first : first + WIDTH])
    state = People(cupy, cupy.asarray(covariates), cupy.asarray(weights), cupy.zeros((DISEASES, PADDED), dtype=np.float32), np.arange(DISEASES))
    squares = np.stack([np.diagonal(gram) * level for gram, level in zip(grams, noise)], axis=1)
    return card, state, grams, precision, squares, noise, loadings, middles, weights


def test_the_preparation_is_the_inverse_of_its_own_matrix() -> None:
    card, state, grams, precision, squares, noise, loadings, middles, weights = _problem()
    solves = CardSolves(cupy, card, loadings, middles)
    solves.prepare(state, cupy.asarray(precision), cupy.asarray(squares), cupy.asarray(noise))
    count = BLOCKS * WIDTH
    for disease, gram in enumerate(grams):
        held, start = np.zeros((count, count)), 0
        for members, middle in middles:
            joined = np.zeros((len(members) * WIDTH, middle.shape[0]))
            for index, block in enumerate(members):
                joined[index * WIDTH : (index + 1) * WIDTH, index * 20 : (index + 1) * 20] = loadings[block]
            raised = middle + np.sqrt(np.finfo(np.float32).eps) * np.eye(middle.shape[0])
            held[start : start + joined.shape[0], start : start + joined.shape[0]] = joined @ raised @ joined.T
            start += joined.shape[0]
        held *= weights[disease].astype(float).sum() / PEOPLE / noise[disease]
        omega = np.diagonal(gram)
        share = np.sqrt(np.minimum(1.0, omega / np.diagonal(held)))
        held *= share[:, None] * share
        diagonal = np.abs(precision[:, disease]) + omega
        wanted = np.linalg.inv(held + np.diag(np.maximum(diagonal - np.diagonal(held), 1.2e-7 * diagonal)))
        out = cupy.empty((count, count))
        solves._apply(cupy.full(count, disease, dtype=np.int32), cupy.arange(count, dtype=np.int32), cupy.eye(count), out)
        size = np.sqrt(np.diagonal(wanted))
        np.testing.assert_allclose(out.get() / size[:, None] / size, wanted / size[:, None] / size, atol=2e-5)


def test_the_forms_are_the_dense_ones() -> None:
    card, state, grams, precision, squares, noise, loadings, middles, _weights = _problem()
    rng = np.random.default_rng(2)
    owner = np.array([0, 0, 1, 1, 1, 1, 1, 2])
    right = rng.standard_normal((owner.size, BLOCKS * WIDTH)) * np.sqrt(np.abs(precision) + squares / noise)[:, owner].T
    right[3] = 0.0
    found = []
    for kept in (loadings, [np.zeros_like(part) + (np.arange(part.shape[1]) == 0) * 1e-9 for part in loadings]):
        solves = CardSolves(cupy, card, [part.astype(np.float32) for part in kept], middles)
        solves.prepare(state, cupy.asarray(precision), cupy.asarray(squares), cupy.asarray(noise))
        forms, products, errors = solves.forms(cupy.asarray(right), owner, 1e-7)
        assert errors.max() <= 1e-7
        found.append(products)
        for disease, form in enumerate(forms):
            total, own = np.diag(precision[:, disease]) + grams[disease], right[owner == disease]
            assert (np.linalg.eigvalsh(total)[0] < 0.0) == (disease == 1)
            wanted = own @ np.linalg.solve(total, own.T)
            assert np.linalg.norm(form - wanted) <= 1e-5 * np.linalg.norm(wanted)
    assert found[0] < found[1], found


def test_columns_solved_in_portions_give_the_same_forms(monkeypatch: pytest.MonkeyPatch) -> None:
    card, state, _grams, precision, squares, noise, loadings, middles, _weights = _problem()
    owner = np.array([0, 0, 1, 1, 1, 2, 2])
    right = cupy.asarray(np.random.default_rng(3).standard_normal((owner.size, BLOCKS * WIDTH)))
    solves = CardSolves(cupy, card, loadings, middles)
    solves.prepare(state, cupy.asarray(precision), cupy.asarray(squares), cupy.asarray(noise))
    whole, _products, _errors = solves.forms(right, owner, 1e-7)
    monkeypatch.setattr(card_solves, "grantable", lambda _cupy, nbytes, evicting: 3 * nbytes // owner.size)
    portions, _products, _errors = solves.forms(right, owner, 1e-7)
    for one, other in zip(whole, portions, strict=True):
        np.testing.assert_allclose(other, one, atol=1e-12 * np.abs(one).max())


def test_a_singular_precision_ends_and_says_how_far_it_came() -> None:
    card, state, grams, _precision, squares, noise, loadings, middles, _weights = _problem()
    # t is less than nothing by an eigenvalue of X'WX: one direction has no solution.
    lengths = [np.linalg.eigvalsh(gram)[-1] for gram in grams]
    precision = np.repeat(-np.array(lengths)[None], BLOCKS * WIDTH, axis=0)
    solves = CardSolves(cupy, card, loadings, middles)
    solves.prepare(state, cupy.asarray(precision), cupy.asarray(squares), cupy.asarray(noise))
    axis = np.linalg.eigh(grams[0])[1][:, -1]
    forms, _products, errors = solves.forms(cupy.asarray(axis[None]), np.array([0]), 1e-10)
    assert errors[0] > 1e-10 and np.isfinite(forms[0]).all()
