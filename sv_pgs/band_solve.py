"""T'R^-1 T for the mean-field posterior's precision R = diag(t) + A'A, A = (I - H) W^1/2 X / sigma [people, records].

A fixed point's curvature reads R^-1 only through this small matrix (``mean_field_curvature``). The records are fifty times as many as the
people, so the solve goes over the people. Of the weak records, those with t >= omega = diag(A'A), whose prior says more than the data,
R's part is positive definite, and with D their t its inverse is D^-1 - D^-1 A_0' G^-1 A_0 D^-1, where

    G = I + A_0 D^-1 A_0'   [people, people].

The strong records S are the others, those with a posterior wider than their likelihood (t < 0) among them. They are eliminated last: with
Phi = B'G^-1 B for B = [A_0 D^-1 T_0, A_S] and C = diag(t_S) + Phi_SS, a small matrix that can be indefinite,

    T'R^-1 T = T_0'D^-1 T_0 - Phi_TT + r'C^-1 r,   r = T_S - Phi_ST.

So everything comes from the one form Phi in a G that is never less than I. A block Krylov space of G started at B gives it with the square of
its error, so few steps are enough, and a step is one read of the genotypes, back and there again in each block. No array of the solve has a
row for each record but T itself.

A card's products are good to single precision's digits. There the solution Y ~ G^-1 B is held against one more product: with D = B - G Y the
form is B'Y + Y'D, whose error is D'G^-1 D <= D'D, so what the steps before rounded enters squared. What the first and the last product round
themselves enters as it is, and is part of the error that the solve returns.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Any, Callable, NamedTuple

import numpy as np

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.host_kernels import add_product, cross, product as dense_product
from sv_pgs.memory_broker import HOST_PIECE_BYTES
from sv_pgs.prior_curvature import CavityMoves

_EPSILON = float(np.finfo(np.float64).eps)


class InverseForm(NamedTuple):
    """T'R^-1 T, the relative error it reached, T's rank, the products it took, and how many negative directions of R it met; and R^-1 T by record for the
    columns whose answers were asked for, with the largest relative error of one, as the root of e'R e."""

    form: F64Array
    error: float
    rank: int
    products: int
    negative: int
    answers: F64Array
    answers_error: float


def strong_records(precision: F64Array, omega: F64Array) -> I64Array:
    """Those of which the data say more than their prior: t < omega."""
    return np.flatnonzero(~((precision >= omega) & (precision > 0.0)))


def _across(left: Any, right: Any) -> F64Array:
    """left'right of two blocks over the people, on the host."""
    return cross(left, right) if isinstance(left, np.ndarray) else (left.T @ right).get()


def _add(xp: Any, block: Any, small: F64Array, out: Any) -> None:
    """out += block small, for a ``small`` matrix on the host."""
    if xp is np:
        add_product(block, small, out, slice(None))
    else:
        out += block @ xp.asarray(small)


def inverse_form(
    onto: Callable[[F64Array, F64Array, I64Array, F64Array], Any], product: Callable[[F64Array, Any], Any], transposed: Callable[[Any], F64Array],
    right: F64Array, precision: F64Array, omega: F64Array, tolerance: float, xp: Any = np, rounded: float = 0.0, answers: int = 0,
) -> InverseForm:
    """T'R^-1 T for ``right`` = T [records, k], t = ``precision`` (infinite where a record can't respond) and ``omega`` = diag(A'A).
    ``onto``: (d, U, S, e) -> [A diag(d) T U, A_S diag(e)], and ``product``: (d, P) -> A diag(d) A'P, both as arrays of ``xp``, where the blocks stay. ``transposed``: P -> A'P, on the host.
    ``rounded``: the part of their size that these products round, where that is more than float64's.

    It stops where the error is estimated at ``tolerance`` relative to the form in every direction, r'|C|^-1 r in the place of r'C^-1 r where C is
    indefinite, or where there is no more to have: what is left is less than what the products round of Phi, or a step changes less than float64
    resolves, its rounding times G's largest eigenvalue over the form's least. The error it returns is the largest of the three: mostly
    far below what was asked, since a step gains one or two digits. LinAlgError where R is singular, to the digits of its products.

    The last ``answers`` columns c also get R^-1 c [records, answers], by one ``transposed`` more. With z = A R^-1 c, which the blocks hold,
    it is (c - A'z) / t, and for the strong records what their elimination gives. Its error is of first order where the form's is of second, so the solve
    goes on until ``tolerance`` holds for it too, or the root of what the products round.

    Block Lanczos: orthonormal blocks Q_i with B = Q_1 F, on which G is the block tridiagonal K, so Phi is F'(K^-1)_11 F. A column that has converged
    leaves a small row in the next link and not a nearly dependent block, which would turn rounding into errors of order one. What is left is
    l'G^-1 l with l = Q (link) (K^-1)_last,1 F, at most l'l since G >= I, and an error E of Phi is one of -V'E V in the form, V = [I; C^-1 r].

    The recurrence makes a block orthogonal to the two before it, and to the rest only in exact arithmetic, so the blocks are kept, and each new
    one is made orthogonal to all of them, twice: scaling a direction near float64's limit to length one scales its rounding too."""
    strong = strong_records(precision, omega)
    lengths = np.abs(precision[strong]) + omega[strong]
    if not np.all(lengths > 0.0):
        raise np.linalg.LinAlgError("the mean-field posterior's precision is singular: a record has neither a prior nor data")
    weak, sizes = precision.copy(), 1.0 / np.sqrt(lengths)
    weak[strong] = np.inf
    weights, level, own = 1.0 / weak, precision[strong] * sizes**2, sizes[:, None] * right[strong]
    held = _weighed_square(right, weights)
    square = held + cross(own, own)
    if not np.all(np.isfinite(square)):
        raise np.linalg.LinAlgError("the linear response's columns are not finite")
    turn, back = _independent(square, np.sqrt(np.diagonal(square)))
    rank, asked = turn.shape[1], right.shape[1] - answers
    if not rank:
        return InverseForm(np.zeros(square.shape), 0.0, 0, 0, 0, np.zeros((right.shape[0], answers)), 0.0)
    held, own = turn.T @ held @ turn, own @ turn
    blocks: list[F64Array] = []

    def orthonormal(columns: F64Array) -> tuple[F64Array, F64Array]:
        """Q and C with ``columns`` = Q C beside a part in ``blocks``, on the directions that are left to float64. ``columns`` is overwritten."""
        columns, scale = xp.ascontiguousarray(columns), np.eye(columns.shape[1])
        for _pass in range(2):
            for kept in blocks:
                _add(xp, kept, -_across(kept, columns), columns)
            turned, left = _independent(_across(columns, columns), np.ones(columns.shape[1]))
            columns, scale = dense_product(columns, turned) if xp is np else columns @ xp.asarray(turned), left @ scale
        return columns, scale

    def of_people(coefficients: F64Array) -> Any:
        """Q ``coefficients``."""
        combined, start = xp.zeros((blocks[0].shape[0], coefficients.shape[1])), 0
        for kept in blocks:
            _add(xp, kept, coefficients[start : start + kept.shape[1]], combined)
            start += kept.shape[1]
        return combined

    def through(seen: F64Array) -> tuple[F64Array, F64Array]:
        """The columns whose answers are asked for, in the form's own units, and [I; C^-1 r] times them."""
        units = np.linalg.solve(seen[:rank], back[:, asked:])
        return units, seen @ units

    def answers_error(left: F64Array, seen: F64Array) -> float:
        """The answers' largest relative error where Phi's is L'L, for L = ``left``."""
        units, columns = through(seen)
        sizes = np.linalg.norm(units, axis=0)
        return float(np.max(np.linalg.norm(left @ columns, axis=0)[sizes > 0.0] / sizes[sizes > 0.0], initial=0.0))

    def by_record(coefficients: F64Array, seen: F64Array) -> F64Array:
        """R^-1 c from the blocks' ``coefficients`` of G^-1 B."""
        _units, columns = through(seen)
        there = transposed(of_people(coefficients @ columns)) if blocks else 0.0
        found = weights[:, None] * (right[:, asked:] - there)
        found[strong] = sizes[:, None] * columns[rank:]
        return found

    def held_against_a_product(coefficients: F64Array) -> tuple[F64Array, F64Array]:
        """Phi from Y = Q ``coefficients`` and D, and L with L'L = D'D and what the products round, as parts of B'Y (twice, for B's own) and of Y'(G - I) Y."""
        solution = of_people(coefficients)
        image = product(weights, solution)
        missed = -image - solution
        _add(xp, blocks[0], scale, missed)
        spread = scale.T @ coefficients[:first] + _across(solution, missed)
        spread = 0.5 * (spread + spread.T)
        lost = _across(missed, missed) + rounded * (2.0 * spread + _across(solution, image))
        lengths, axes = np.linalg.eigh(0.5 * (lost + lost.T))
        return spread, np.sqrt(np.maximum(lengths, 0.0))[:, None] * axes.T

    block, scale = orthonormal(onto(weights, turn, strong, sizes))
    first, products = block.shape[1], 0
    ritz, link, values, vectors = np.zeros((0, 0)), np.zeros((first, 0)), np.ones(0), np.zeros((0, 0))
    ends, left = np.zeros((0, scale.shape[1])), np.zeros((0, scale.shape[1]))
    earlier: F64Array | None = None
    digits = 2.0 * max(rounded, _EPSILON)  # what the products round of Phi, of both its factors
    while True:
        if block.shape[1]:
            image = product(weights, block)
            image += block
            blocks.append(block)
            products += 1
            part = _across(block, image)
            across = np.hstack([np.zeros((link.shape[0], ritz.shape[0] - link.shape[1])), link])
            ritz = np.block([[ritz, across.T], [across, 0.5 * (part + part.T)]])
            block, link = orthonormal(image)
            values, vectors = np.linalg.eigh(ritz)
            ends = vectors[:first].T @ scale
            left = link @ (vectors[-part.shape[0] :] / values) @ ends
        found = _eliminated(held, own, level, (ends.T / values) @ ends)
        if found is not None:
            form, seen, least, negative = found
            whitener, reached = seen[: form.shape[0]], _of_the_form(left, seen)
            rounding = float(_EPSILON * scale.shape[1] * np.max(values, initial=1.0) / least)
            settled = earlier is not None and np.linalg.norm(whitener.T @ (form - earlier) @ whitener, 2) <= rounding
            unseen = digits * _of_the_form(ends / np.sqrt(values)[:, None], seen)
            enough = reached <= max(tolerance, rounded, unseen) and (not answers or answers_error(left, seen) <= max(tolerance, np.sqrt(max(rounded, unseen))))
            if enough or settled:
                coefficients = vectors @ (ends / values[:, None])
                if rounded and blocks:
                    spread, left = held_against_a_product(coefficients)
                    found, products = _eliminated(held, own, level, spread), products + 1
                    if found is not None:
                        form, seen, _least, negative = found
                        reached = _of_the_form(left, seen)
                error = max(reached, rounding, unseen)
                if found is None or not error < 1.0:
                    raise np.linalg.LinAlgError("the mean-field posterior's precision is singular to its products' digits")
                by_records, off = np.zeros((right.shape[0], 0)), 0.0
                if answers:
                    by_records, off, products = by_record(coefficients, seen), max(answers_error(left, seen), np.sqrt(max(rounding, unseen))), products + 1
                return InverseForm(back.T @ form @ back, error, rank, products, negative, by_records, off)
            earlier = form
        if not block.shape[1] or found is None and np.sum(np.square(left)) <= digits * np.sum(np.square(ends) / values[:, None]):
            raise np.linalg.LinAlgError("the mean-field posterior's precision is singular: its linear response has no solution")


def _weighed_square(right: F64Array, weights: F64Array) -> F64Array:
    """T' diag(w) T for w >= 0, some rows at a time."""
    square, rows = np.zeros((right.shape[1], right.shape[1])), max(HOST_PIECE_BYTES // max(right.shape[1] * right.itemsize, 1), 1)
    for start in range(0, right.shape[0], rows):
        part = np.sqrt(weights[start : start + rows, None]) * right[start : start + rows]
        square += cross(part, part)
    return square


def _independent(square: F64Array, lengths: F64Array) -> tuple[F64Array, F64Array]:
    """U and U^+ with U' ``square`` U = I on the directions that columns with these products have to float64, judged at ``lengths`` of theirs."""
    units = np.where(lengths > 0.0, 1.0 / np.where(lengths > 0.0, lengths, 1.0), 0.0)
    values, axes = np.linalg.eigh(units[:, None] * (0.5 * (square + square.T)) * units)
    seen = values > _EPSILON * values.shape[0] * max(float(np.max(values, initial=0.0)), 0.0)
    roots, axes = np.sqrt(values[seen]), axes[:, seen]
    return units[:, None] * axes / roots, roots[:, None] * axes.T * lengths


def _eliminated(held: F64Array, own: F64Array, level: F64Array, spread: F64Array) -> tuple[F64Array, F64Array, float, int] | None:
    """The form with ``spread`` for Phi, V in units of the form's size (``_of_the_form``; its first rows are a whitener of that size), the size's least eigenvalue
    and C's negative ones; None where C or the form is singular so far."""
    rank = held.shape[0]
    values, axes = np.linalg.eigh(np.diag(level) + spread[rank:, rank:])
    sizes = np.abs(values)
    if values.shape[0] and not np.min(sizes) > _EPSILON * values.shape[0] * np.max(sizes):
        return None
    turned, plain = axes.T @ (own - spread[rank:, :rank]), held - spread[:rank, :rank]
    lengths, across = np.linalg.eigh(plain + (turned.T / sizes) @ turned)
    if not lengths[0] > _EPSILON * rank * lengths[-1]:
        return None
    whitener = across / np.sqrt(lengths)
    return plain + (turned.T / values) @ turned, np.vstack([whitener, axes @ (turned / values[:, None]) @ whitener]), float(lengths[0]), int(np.count_nonzero(values < 0.0))


def _of_the_form(left: F64Array, seen: F64Array) -> float:
    """The form's relative error where Phi's is L'L, for L = ``left``."""
    through = left @ seen
    return float(np.linalg.norm(through, 2) ** 2) if through.shape[0] else 0.0


RANK = 150
"""The directions in which a class density's 700 coefficients moved the variants independently."""


def mean_field_curvature(
    moves: CavityMoves, count: int, omega: F64Array, moments: tuple[F64Array, F64Array, F64Array],
    noise: tuple[float, F64Array, F64Array] | None, inverse_form: Callable[[F64Array], tuple[F64Array, float]],
    room: Callable[[int], AbstractContextManager[Any]] = nullcontext,
) -> tuple[F64Array, float]:
    """The cavities' part of B at a mean-field fixed point, and its solve's relative error: B is the fixed-cavity curvature plus this k x k matrix.

    With Y and W the derivatives of every variant's mean and variance in the ``count`` coefficients at its fixed cavity (``moves``), (m, v, h) its
    ``moments`` (mean, variance, shift) and ``noise`` = (n', k3, k4), the residual's dimension and the third and fourth central moments, the means respond by
    R dm = Y / v - c dlog sigma^2, R = diag(1/v - omega) + Xp'Xp / sigma^2 and c = h - omega m - omega k3 / (2 v), so with
    U = Y / v the part is
        Y'U - U'R^-1 U - (2 / s) a a',   a = (W'omega - Y'(omega k3 / v)) / 2 - U'R^-1 c,
        s = n' - 2 c'R^-1 c - sum_j omega_j^2 (k4 - v^2 - k3^2 / v) / 2,
    the last term the noise's own response; a known noise (None) has none, and nothing else reads k3 and k4. ``inverse_form`` is
    T -> T'R^-1 T and its error, and may write over T. A variant with no variance does not respond.
    ``room`` holds so many bytes for U while ``moves`` forms it, which may be in another process.

    Of many coefficients few move the variants independently (``RANK``). Y'U tells which, to
    float64, and U is held on those alone, the largest array of a fit all the same."""
    mean, variance, shift = moments
    live = variance > 0.0
    inverse = np.where(live, 1.0 / np.where(live, variance, 1.0), 0.0)
    skewed = answering = np.zeros(mean.shape[0])
    if noise is not None:
        residual_dimension, third, fourth = noise
        skewed, answering = omega * third * inverse, omega * live
    own, pull = moves.sums(inverse, -skewed, answering)
    lengths, axes = np.linalg.eigh(0.5 * (own + own.T))
    axes = axes[:, lengths > _EPSILON * count * np.max(lengths, initial=0.0)]
    rank = axes.shape[1]
    beside = int(noise is not None)
    with room((rank + beside) * inverse.nbytes):
        columns = moves.columns(axes, inverse, beside)
    if noise is not None:
        columns[:, rank] = np.where(live, shift - omega * mean - 0.5 * skewed, 0.0)
    form, error = inverse_form(columns)
    part = own - axes @ form[:rank, :rank] @ axes.T
    if noise is None:
        return part, error
    slope = 0.5 * pull - axes @ form[rank, :rank]
    scalar = residual_dimension - 2.0 * float(form[rank, rank]) - 0.5 * float(np.sum(np.square(omega) * (fourth - np.square(variance) - np.square(third) * inverse)))
    return part - (2.0 / scalar) * np.outer(slope, slope), error
