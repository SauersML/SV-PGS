"""Many diseases' forms T'R^-1 T on a card are the dense ones, also where R has a negative direction, and so is the preparation. The card holds the
records in an order of its own, and some of them twice, also negated."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs import card_solves
from sv_pgs.card_genotypes import CardGenotypes, People
from sv_pgs.card_solves import CardSolves, Precision
from sv_pgs.compute_budget import _try_import_cupy
from tests.packed import packed_genotypes

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda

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
    count = BLOCKS * WIDTH
    variants = np.concatenate([rng.permutation(count), rng.permutation(count)[:WIDTH]])
    signs = np.where(rng.random(variants.size) < 0.5, -1, 1)
    card = CardGenotypes(cupy, PEOPLE, packed_genotypes(cupy, codes, (100,)), means, scales, 2 * WIDTH, 4)
    card.arrange([[WIDTH] * blocks for blocks in (2, 2, 1)], variants, signs)
    state = People(cupy, cupy.asarray(covariates), cupy.asarray(weights), cupy.zeros((DISEASES, PADDED), dtype=np.float32), np.arange(DISEASES))
    squares = np.stack([np.diagonal(gram) * level for gram, level in zip(grams, noise)], axis=1)
    return CardSolves(cupy, card, cupy.asarray(covariates), loadings, middles), state, grams, precision, squares, noise, loadings, middles, weights


def test_the_preparation_is_the_inverse_of_its_own_matrix() -> None:
    solves, state, grams, precision, squares, noise, loadings, middles, weights = _problem()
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
    prepared, state, grams, precision, squares, noise, loadings, middles, _weights = _problem()
    rng = np.random.default_rng(2)
    owner = np.array([0, 0, 1, 1, 1, 1, 1, 2])
    right = rng.standard_normal((owner.size, BLOCKS * WIDTH)) * np.sqrt(np.abs(precision) + squares / noise)[:, owner].T
    right[3] = 0.0
    found = []
    none = [((np.arange(part.shape[1]) == 0) * np.full(part.shape, 1e-9)).astype(np.float32) for part in loadings]
    for solves in (prepared, CardSolves(cupy, prepared.genotypes, prepared.covariates, none, middles)):
        solves.prepare(state, cupy.asarray(precision), cupy.asarray(squares), cupy.asarray(noise))
        forms = solves.forms([right[owner == disease].T for disease in range(DISEASES)], np.full(DISEASES, 1e-7))
        found.append(max(form.products for form in forms))
        for disease, form in enumerate(forms):
            total, own = np.diag(precision[:, disease]) + grams[disease], right[owner == disease]
            assert (np.linalg.eigvalsh(total)[0] < 0.0) == (disease == 1)
            wanted = own @ np.linalg.solve(total, own.T)
            assert np.linalg.norm(form.form - wanted) <= 1e-5 * np.linalg.norm(wanted)
            assert form.error < 1e-5 and form.rank == np.linalg.matrix_rank(own)
    assert found[0] < found[1], found


def test_each_request_is_answered_as_the_host_answers_it(monkeypatch: pytest.MonkeyPatch) -> None:
    solves, _state, grams, precision, squares, noise, _loadings, _middles, weights = _problem()
    rng = np.random.default_rng(4)
    precision[rng.choice(BLOCKS * WIDTH, 30, replace=False), 0] = np.inf  # variants whose effects have no variance
    wanted, forms = [], []
    for disease, count in ((2, 3), (0, 5), (1, 2), (0, 1)):
        diagonal = squares[:, disease] / noise[disease]
        # Lengths over twelve orders of magnitude, as the directions of a curvature have them.
        columns = rng.standard_normal((BLOCKS * WIDTH, count)) * np.sqrt(np.abs(np.where(np.isfinite(precision[:, disease]), precision[:, disease], 0.0)) + diagonal)[:, None]
        columns *= np.logspace(0.0, -6.0, count)
        wanted.append(Precision(weights[disease, :PEOPLE].astype(float), noise[disease], precision[:, disease], diagonal, columns, 1e-6))
        held = np.isfinite(precision[:, disease])
        total = (np.diag(np.where(held, precision[:, disease], 0.0)) + grams[disease])[np.ix_(held, held)]
        forms.append(columns[held].T @ np.linalg.solve(total, columns[held]))
    for room in (1.0, 0.5, 0.0):
        monkeypatch.setattr(card_solves, "grantable", lambda _cupy, nbytes, evicting: int(room * nbytes))
        for own, form, found in zip(wanted, forms, solves.each(wanted), strict=True):
            size = np.sqrt(np.abs(np.diagonal(form)))
            np.testing.assert_allclose(found.form / size[:, None] / size, form / size[:, None] / size, atol=2e-5)
            assert found.error < 1e-4 and found.rank == own.columns.shape[1]


@pytest.mark.parametrize("together", [1, 3])
def test_columns_solved_in_portions_give_the_same_forms_to_their_errors(monkeypatch: pytest.MonkeyPatch, together: int) -> None:
    """Also with a negative direction, and where a portion has the end of one disease and the beginning of the next."""
    solves, state, grams, precision, squares, noise, _loadings, _middles, _weights = _problem()
    widths = (2, 3, 2)
    wanted = [np.random.default_rng(3 + width).standard_normal((BLOCKS * WIDTH, width)) for width in widths]
    solves.prepare(state, cupy.asarray(precision), cupy.asarray(squares), cupy.asarray(noise))
    whole = solves.forms(wanted, np.full(DISEASES, 1e-7))
    monkeypatch.setattr(card_solves, "grantable", lambda _cupy, nbytes, evicting: together * nbytes // sum(widths))
    for disease, (one, other) in enumerate(zip(whole, solves.forms(wanted, np.full(DISEASES, 1e-7)), strict=True)):
        # In the metric that the errors are in: the form's own, with the sizes of its eigenvalues.
        values, axes = np.linalg.eigh(one.form)
        turned = axes / np.sqrt(np.abs(values))
        assert np.linalg.norm(turned.T @ (other.form - one.form) @ turned, 2) <= one.error + other.error < 1e-5
        dense = wanted[disease].T @ np.linalg.solve(np.diag(precision[:, disease]) + grams[disease], wanted[disease])
        assert np.linalg.norm(turned.T @ (other.form - dense) @ turned, 2) < 1e-5


def test_a_singular_precision_ends_and_says_how_far_it_came() -> None:
    solves, state, grams, _precision, squares, noise, _loadings, _middles, _weights = _problem()
    # t is less than nothing by an eigenvalue of X'WX: one direction has no solution.
    lengths = [np.linalg.eigvalsh(gram)[-1] for gram in grams]
    precision = np.repeat(-np.array(lengths)[None], BLOCKS * WIDTH, axis=0)
    solves.prepare(state, cupy.asarray(precision), cupy.asarray(squares), cupy.asarray(noise))
    axis = np.linalg.eigh(grams[0])[1][:, -1]
    found = solves.forms([axis[:, None], *[np.zeros((axis.size, 0))] * (DISEASES - 1)], np.full(DISEASES, 1e-10))[0]
    assert found.error > 1e-10 and np.isfinite(found.form).all()
