"""Rounds of a mean-field solve on processors: sweeps over windows of linked records that touch no person, and one exact read of the genotypes.

Coordinate ascent (``mean_field``) updates each q_j from x_j'r, r the residual without record j, and moves r by x_j dm_j: two passes over the
people a record. A round takes both from a few directions instead. With a window's records X_w = Z L' + E, Z [people, r] orthonormal, a step dm_k
takes l_j'l_k dm_k from the product of a record j of its window and l_j'(Z_w'Z_v) l_k dm_k from one of the next window, r numbers a record.
What E has in common between two records is left out, but for the records whose posterior is so wide that it matters (``_WIDE``): theirs is exact.

1. Every record's x_j'r is exact where the round begins.
2. Sweeps over the windows move the means until they gain little more (``_SETTLED``).
3. The genotypes are read there and back: X dm moves the residual, X'r is every record's product again. Both are exact.
4. The round goes to the top of the ELBO on a line from where it began: along its own move and a multiple of the last round's (``climbed``).

So the directions decide how many rounds a solve takes and never where it ends: the ELBO of a round's state is its own to rounding, and a
round that moves nothing is a fixed point of coordinate ascent. A yes/no trait weighs the people by W: x_j'W x_k stands as x_j'x_k times the
root of both records' x'Wx / x'x, and the read makes good what that misses.

Windows with an even number are swept side by side, then those with an odd one, so the numbers don't depend on the threads.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Sequence

import numba
import numpy as np

from sv_pgs import host_kernels
from sv_pgs._typing import F64Array, I64Array
from sv_pgs.compiled import compiled
from sv_pgs.dual_solve import BlockWork, covariate_whitener
from sv_pgs.host_kernels import launch
from sv_pgs.mean_field import _node_term, law_moments
from sv_pgs.memory_broker import to_host
from sv_pgs.phase_timer import GB, timing

WINDOW = 1024
"""Records of a window at most."""
_PEOPLE = 8192
"""People the windows' directions are made from, at most: chance correlation between two records is then .011."""
_UNPACKED = 32
"""Records a thread unpacks for everybody at a time: 26 MB at 100,000 people."""
_SHARED = 1.0
"""A window keeps the directions in which its records vary by more than this many records' worth: no direction that is left out joins more."""
_WIDE = 0.25
"""A record is wide where its posterior variance times what the directions leave of its x'x / noise is above this: its own products are then exact."""
_SETTLED = 0.01
"""The visits between two reads end where all that are still to come would gain less than this share of what the visits so far have, or of what the solve may miss."""
_MEANS = 1e-9
"""The share of a mean by which the law found for it may miss it."""
_ROUNDING = 1e-13
"""The share of the terms' sizes by which two values of the bound may differ from rounding alone."""
_LINKED = 0.01
"""Windows whose directions are linked by less than this, and those behind them, count as unlinked where they move at the same time."""
_STEPS = 200
"""Steps of the search for a law's shift: several times what halving alone needs, and it ends for a value that is no number."""
_PASSES = 4
_SWEEPS = 50
"""At most so many passes over a window at a visit, and so many visits of all windows between two reads or halvings of a move."""
_EPSILON = float(np.finfo(np.float64).eps)


@dataclass
class CohortWindows:
    """A cohort's records in windows, made once for all its traits: ``edges`` their bounds in the records, ``loadings`` L [records, r] of every window one after
    the other, ``ranks`` their r, ``beside`` Z_(w-1)'Z_w (without a row at a chromosome's first window), ``squares`` x_j'x_j without the covariates'
    part, ``left`` the share of it that a record's directions leave. A window holds its own steps back by ``crowding`` in all its directions and by ``common``,
    L W [records, ``shares``], along those it shares with others that move at the same time (``_crowding``).
    ``crossed``: sum_(k != j) (2 L_j'L_k E_jk + E_jk^2) for records of length one, E_jk what the directions leave between records j and k. ``remainders``: E'e_j over its window for each record that was
    wide in some round."""

    edges: I64Array
    ranks: I64Array
    loadings: np.ndarray
    beside: np.ndarray
    joined: I64Array
    squares: F64Array
    left: F64Array
    crowding: F64Array
    common: np.ndarray
    shares: I64Array
    crossed: F64Array
    remainders: dict[int, np.ndarray] = field(default_factory=dict)

    @property
    def starts(self) -> tuple[I64Array, I64Array, I64Array]:
        """Where each window's loadings, directions and overlap begin in the flat arrays."""
        widths, before = np.diff(self.edges), self.ranks * self.joined
        return tuple(np.concatenate([[0], np.cumsum(sizes)]) for sizes in (widths * self.ranks, self.ranks, before))


def _directions(columns: F64Array) -> tuple[np.ndarray, np.ndarray, F64Array]:
    """For a window's columns [people, records]: each record's part in the directions the window keeps, of a record of length one, the directions [people, r],
    orthonormal, and ``CohortWindows.crossed``."""
    sizes = np.sqrt(np.einsum("ij,ij->j", columns, columns))
    columns = columns / np.where(sizes > 0.0, sizes, 1.0)
    values, vectors = np.linalg.eigh(columns.T @ columns)
    kept = values > _SHARED
    roots = np.sqrt(values[kept])
    left, squared = (vectors[:, ~kept] ** 2 @ values[~kept] ** power for power in (1, 2))
    return (vectors[:, kept] * roots).astype(np.float32), (columns @ (vectors[:, kept] / roots)).astype(np.float32), squared - left**2 - 2.0 * (1.0 - left) * left


def _crowding(overlaps: list[np.ndarray]) -> tuple[F64Array, list[np.ndarray]]:
    """How the windows of a chromosome, whose Z_(w-1)'Z_w are ``overlaps`` (the first without a row), hold their own steps back for those that move at the same time: a number
    e and a matrix W [directions, k] for each, so that no steps u_a in their directions take more together than sum_a u_a'((1 + e_a) I + W_a W_a') u_a.

    For two windows with C = Z_a'Z_c = U S V', 2 u_a'C u_c <= u_a'(U S U') u_a + u_c'(V S V') u_c: each counts its own part of what they share, and nothing where they share
    nothing. Of the sum of these over the others a window keeps its k largest eigenvalues in W, less the next one, e. The visits a solve needs grow as 1 + e and a record's work
    as 1 + k / directions, and k is where their product is least."""
    held = [np.zeros((overlap.shape[1], overlap.shape[1])) for overlap in overlaps]
    for first in range(len(overlaps) - 2):
        left, right = np.eye(overlaps[first].shape[1]), overlaps[first + 1].astype(np.float64)
        for last in range(first + 2, len(overlaps)):
            right = right @ overlaps[last]
            if not right.size:  # one of the two has no directions, and nothing is linked through it
                break
            turn, sizes, right = np.linalg.svd(right, full_matrices=False)
            linked = sizes >= _LINKED
            if not linked.any():
                break
            left, sizes, right = left @ turn[:, linked], sizes[linked], right[linked]
            if (last - first) % 2 == 0:
                held[first] += (left * sizes) @ left.T
                held[last] += (right.T * sizes) @ right
            right *= sizes[:, None]
    every, along = np.zeros(len(overlaps)), []
    for window, matrix in enumerate(held):
        rank = matrix.shape[0]
        if not rank:
            along.append(matrix)
            continue
        values, vectors = np.linalg.eigh(matrix)
        values, vectors = np.append(np.maximum(values[::-1], 0.0), 0.0), vectors[:, ::-1]
        kept = int(np.argmin((1.0 + values) * (1.0 + np.arange(rank + 1) / rank)))
        every[window] = values[kept]
        along.append(vectors[:, :kept] * np.sqrt(values[:kept] - values[kept]))
    return every, along


def cohort_windows(source: Any, covariates: Any, group_starts: Sequence[int]) -> CohortWindows:
    """The windows of ``source``'s records in one read; a group of blocks begins at each of ``group_starts`` (a chromosome's).

    The directions come from at most ``_PEOPLE`` of the people, evenly spread: they only steer a round, whose read is everybody's."""
    started, covariates = time.perf_counter(), np.asarray(covariates, dtype=np.float64)
    samples = covariates.shape[0]
    people = np.linspace(0, samples - 1, min(samples, _PEOPLE)).astype(np.int64)
    whole, basis = (values @ covariate_whitener(np, values) for values in (covariates, covariates[people]))
    firsts, edges, squares = set(map(int, group_starts)), [0], []
    parts: list[np.ndarray] = []
    crossed: list[F64Array] = []

    def made(tile: Any, low: int, high: int) -> tuple[np.ndarray, np.ndarray, F64Array]:
        columns = np.empty((people.size, high - low))
        for first in range(low, high, _UNPACKED):  # everybody's columns, a few records at a time
            rows = np.arange(first, min(first + _UNPACKED, high))
            columns[:, rows - low] = np.asarray(tile.columns(rows))[people]
        rest = columns - basis @ (basis.T @ columns)
        # Of a record that varies among none of these people only rounding is left, the same for all such records: at length one they'd be copies of each other.
        sizes, whole_sizes = (np.sqrt(np.einsum("ij,ij->j", values, values)) for values in (rest, columns))
        rest[:, sizes <= people.size * _EPSILON * whole_sizes] = 0.0
        return _directions(rest)

    overlaps, before = [], None
    with ThreadPoolExecutor(numba.get_num_threads()) as pool:
        for start, stop, tile in source.blocks():
            bounds = np.linspace(0, stop - start, -(-(stop - start) // WINDOW) + 1).astype(np.int64)
            covered = np.asarray(tile.rmatmat(whole))
            squares.append(np.maximum(np.asarray(tile.weighted_column_squares(np.ones((samples, 1))))[:, 0] - np.einsum("ij,ij->i", covered, covered), 0.0))
            with host_kernels._blas().limit(limits=1):
                found = list(pool.map(lambda piece: made(tile, *piece), zip(bounds[:-1].tolist(), bounds[1:].tolist())))
                neighbours = [None if start in firsts else before, *(directions for _part, directions, _crossed in found[:-1])]
                overlaps += pool.map(
                    lambda pair: np.zeros((0, pair[1].shape[1]), dtype=np.float32) if pair[0] is None else pair[0].T @ pair[1],
                    zip(neighbours, (directions for _part, directions, _crossed in found)),
                )
            before = found[-1][1]
            parts += [part for part, _basis, _crossed in found]
            crossed += [values for _part, _basis, values in found]
            edges += (start + bounds[1:]).tolist()
    chains = np.flatnonzero([not overlap.shape[0] for overlap in overlaps]).tolist() + [len(overlaps)]
    with ThreadPoolExecutor(numba.get_num_threads()) as pool, host_kernels._blas().limit(limits=1):
        held_back = list(pool.map(_crowding, [overlaps[low:high] for low, high in zip(chains[:-1], chains[1:])]))
    crowding, along = np.concatenate([every for every, _along in held_back]), [shared for _every, shares in held_back for shared in shares]
    square = np.concatenate(squares)
    held = np.concatenate([np.einsum("ij,ij->i", part, part, dtype=np.float64) for part in parts])
    parts = [part * np.sqrt(square[low:high, None]).astype(np.float32) for part, low, high in zip(parts, edges[:-1], edges[1:])]
    loadings, common = (np.concatenate([part.ravel() for part in sides]) for sides in (parts, [part @ shared.astype(np.float32) for part, shared in zip(parts, along)]))
    windows = CohortWindows(
        np.array(edges), np.array([part.shape[1] for part in parts]), loadings, np.concatenate([overlap.ravel() for overlap in overlaps]),
        np.array([overlap.shape[0] for overlap in overlaps]), square, np.clip(1.0 - held, 0.0, 1.0), crowding, common, np.array([shared.shape[1] for shared in along]), np.concatenate(crossed),
    )
    timing(
        "windows", time.perf_counter() - started, windows=len(parts), directions=int(windows.ranks.sum()), left=float(windows.left.mean()), people=people.size, crowding=float(crowding.mean()), most=float(crowding.max()), shared=int(windows.shares.sum()), along=max((float(np.einsum("ij,ij->j", shared, shared).max(initial=0.0)) for shared in along), default=0.0),
        gb=(loadings.nbytes + windows.beside.nbytes) / GB,
    )
    return windows


def wide_rows(source: Any, wanted: list[tuple[CohortWindows, Any, np.ndarray]]) -> BlockWork:
    """For each (windows, covariates, records): the records' ``CohortWindows.remainders``, one read."""
    found: list[dict[int, np.ndarray]] = [{} for _request in wanted]
    bases = [np.asarray(covariates) @ covariate_whitener(np, np.asarray(covariates)) for _windows, covariates, _records in wanted]

    def block(start: int, stop: int, tile: Any, _shared: dict, _rows: dict) -> None:
        for (windows, _covariates, records), basis, rows in zip(wanted, bases, found):
            own = records[(records >= start) & (records < stop)]
            if not own.size:
                continue
            columns = np.asarray(tile.columns(own - start), dtype=np.float64)
            columns -= host_kernels.product(basis, host_kernels.cross(basis, columns))
            products, begin = np.asarray(to_host(tile.rmatmat(columns)), dtype=np.float64), windows.starts[0]
            for record, values in zip(own.tolist(), products.T):
                window = int(np.searchsorted(windows.edges, record, side="right")) - 1
                low, high = int(windows.edges[window]), int(windows.edges[window + 1])
                part = windows.loadings[begin[window]:begin[window + 1]].reshape(high - low, -1)
                rest = values[low - start:high - start] - part @ part[record - low].astype(np.float64)
                rest[record - low] = 0.0
                rows[record] = rest.astype(np.float32)

    return BlockWork(block=block, answers=lambda: found)


class Laws(NamedTuple):
    """One model's product of laws, a value a member: the shift of each, its moments, and its log normalizer."""

    shift: F64Array
    mean: F64Array
    variance: F64Array
    third: F64Array
    fourth: F64Array
    normalizer: F64Array


class Members(NamedTuple):
    """The members (``tie_members``) in the order they are visited: ``order``, where each window's begin in it, and by member the record it lies on
    and its sign there."""

    order: I64Array
    begins: I64Array
    record: I64Array
    sign: F64Array


def members_of(windows: CohortWindows, blocks: Sequence[np.ndarray], record: I64Array, sign: F64Array) -> Members:
    """``blocks``' members, each block's in its order, by windows."""
    visited = np.concatenate([np.asarray(members, dtype=np.int64) for members in blocks])
    window = np.searchsorted(windows.edges, record[visited], side="right") - 1
    order = np.argsort(window, kind="stable")
    begins = np.searchsorted(window[order], np.arange(windows.ranks.size + 1))
    return Members(visited[order], begins, np.asarray(record, dtype=np.int64), np.asarray(sign, dtype=np.float64))


class Problem(NamedTuple):
    """One model's own part of a solve: its class densities, lattice and prior scales, the records' x'Wx in its metric, its noise."""

    log_density: F64Array
    grid: F64Array
    log_scale: F64Array
    classes: I64Array
    squares: F64Array
    noise: float


@compiled(nogil=True, fastmath={"reassoc", "contract"})
def _taken(row, directions):
    total = 0.0
    for index in range(row.shape[0]):
        total += np.float64(row[index]) * directions[index]
    return total


@compiled(nogil=True)
def _give(row, step, directions):
    for index in range(row.shape[0]):
        directions[index] += step * np.float64(row[index])


@compiled(nogil=True, error_model="numpy")
def _law(h, omega, log_scale, grid, log_density, base, conditional):
    """``law_moments`` at shift ``h`` of the prior whose nodes are ``grid`` and ``log_density``; ``base`` and ``conditional`` are scratch."""
    for node in range(grid.shape[0]):
        log_variance = log_scale + grid[node]
        base[node], conditional[node] = _node_term(np.exp(log_variance), log_variance, omega, log_density[node])
    return law_moments(h, base, conditional, base)


@compiled(nogil=True, error_model="numpy")
def _visit(
    first, order, record, sign, loadings, directions, around, remainders, place, root, left, squares, noise, log_density, grid, log_scale, classes,
    products, moved, pushed, shift, mean, variance, third, fourth, there, here, held_back, common, stood, anchor,
):
    """Passes over one window's members in order; the steps' part in its directions is added to ``directions``. The first pass's gain. For the window's own members a step
    counts ``held_back`` times in the directions, and once more through ``common``, as if the windows that move at the same time took their part of it too. ``anchor`` times its own x'x more weighs on a member's
    way from ``stood``, its mean where the round began (``Climb.anchor``).

    ``there`` and ``here`` are the members' shifts and means now, ``shift`` to ``fourth`` the law each was last calculated at. While a member's shift is near that place its
    mean follows from the law's own moments, dm = v d + mu_3 d^2 / 2 + (mu_4 - 3 v^2) d^3 / 6: a law costs its nodes' exponentials, as much as all the member's directions."""
    base, conditional = np.empty(grid.shape[1]), np.empty(grid.shape[1])
    seen, together, begun = around + directions, np.zeros(common.shape[1]), 0.0
    for sweep in range(_PASSES):
        gained = 0.0
        for at in range(order.shape[0]):
            member = order[at]
            own, row = record[member], classes[member]
            local, square = own - first, squares[own]
            taken = root[own] * (_taken(loadings[local], seen) + _taken(common[local], together)) + left[own] * square * moved[own]
            if place[own] >= 0:
                rest = remainders[place[own] : place[own] + loadings.shape[0]]
                for other in range(loadings.shape[0]):
                    taken += root[own] * rest[other] * root[first + other] * moved[first + other]
            else:
                taken += pushed[own]
            held, omega = here[member], square / noise
            more = (held_back - 1.0) * (1.0 - left[own]) * omega + root[own] ** 2 * _taken(common[local], common[local]) / noise
            more = more if more * variance[member] > _SETTLED else 0.0
            # The member's own step counts as often too, so its best shift solves h + more m(h) = goal; the left side rises at least as h does.
            goal = (sign[member] * (products[own] - taken) + square * held) / noise + more * held + anchor * omega * stood[member]
            more += anchor * omega
            low, high, before, last, far = -np.inf, np.inf, np.inf, np.inf, 0.0
            for _step in range(_STEPS):
                excess = fourth[member] - 3.0 * variance[member] * variance[member]
                far = (goal - shift[member] - more * mean[member]) / (1.0 + more * variance[member])
                if more > 0.0:
                    beyond = far * far * (0.5 * third[member] + far * excess / 6.0)
                    far -= more * beyond / (1.0 + more * (variance[member] + far * (third[member] + 0.5 * far * excess)))
                if far * far * max(variance[member], (0.5 * third[member] / variance[member]) ** 2, abs(excess) / (6.0 * variance[member])) <= _SETTLED:
                    break  # each term of the mean's series is then at most a tenth of the one before
                h = shift[member] + far
                if not low <= h <= high or 2.0 * abs(far) > before:
                    h = 0.5 * (low + high)
                before, last = last, abs(h - shift[member])
                _normalizer, mean[member], variance[member], third[member], fourth[member] = _law(h, omega, log_scale[member], grid[row], log_density[row], base, conditional)
                shift[member], far = h, 0.0
                if more == 0.0:
                    break
                above = h + more * mean[member] - goal
                if above > 0.0:
                    low, high = max(low, h - above), h
                else:
                    low, high = h, min(high, h - above)
            excess = fourth[member] - 3.0 * variance[member] * variance[member]
            there[member] = shift[member] + far
            here[member] = mean[member] + far * (variance[member] + far * (0.5 * third[member] + far * excess / 6.0))
            step = sign[member] * (here[member] - held)
            if step != 0.0:
                moved[own] += step
                _give(loadings[local], held_back * root[own] * step, seen)
                _give(common[local], root[own] * step, together)
                if place[own] >= 0:
                    rest = remainders[place[own] : place[own] + loadings.shape[0]]
                    for other in range(loadings.shape[0]):
                        pushed[first + other] += root[own] * rest[other] * root[first + other] * step
                gained += 0.5 * step * step / variance[member]
        if sweep == 0:
            begun = gained
        if not _SETTLED * begun < gained <= begun:  # settled, or growing: then the windows' matrix isn't positive definite here, and the read decides
            break
    for index in range(directions.shape[0]):
        directions[index] += (seen[index] - around[index] - directions[index]) / held_back
    return begun


@compiled(nogil=True, parallel=True, error_model="numpy")
def _messages(chains, ranks, joined, direction_starts, beside_starts, beside, directions, around):
    """What the steps of all other windows of its chromosome take from each window, in its directions.

    Windows further apart are linked by the windows between them, Z_a'Z_c = (Z_a'Z_b)(Z_b'Z_c), as in a chain where each passes on its share: the directions' matrix is then
    positive semidefinite however far LD goes, and one way along the chromosome and back is all of it."""
    for task in numba.prange(chains.shape[0] - 1):
        first, last = chains[np.int64(task)], chains[np.int64(task) + 1]
        for window in range(first, last):
            around[direction_starts[window] : direction_starts[window + 1]] = 0.0
        for window in range(first + 1, last):
            above, own = direction_starts[window - 1], direction_starts[window]
            overlap = beside[beside_starts[window] : beside_starts[window + 1]].reshape((joined[window], ranks[window]))
            for index in range(overlap.shape[0]):
                _give(overlap[index], around[above + index] + directions[above + index], around[own : direction_starts[window + 1]])
        passed = np.zeros(ranks[first:last].max())
        for window in range(last - 2, first - 1, -1):
            own, below = direction_starts[window], direction_starts[window + 1]
            overlap = beside[beside_starts[window + 1] : beside_starts[window + 2]].reshape((ranks[window], ranks[window + 1]))
            given = passed[: ranks[window + 1]] + directions[below : direction_starts[window + 2]]
            for index in range(ranks[window]):
                passed[index] = _taken(overlap[index], given)
                around[own + index] += passed[index]


@compiled(nogil=True, parallel=True, error_model="numpy")
def _sweep(
    colour, edges, ranks, loading_starts, direction_starts, loadings, crowding, common, shares, common_starts, order, begins, record, sign, remainders, place, root, left,
    squares, noise, log_density, grid, log_scale, classes, products, directions, around, moved, pushed, shift, mean, variance, third, fourth, there, here, stood, anchor, gained,
):
    """The windows ``colour``, ``colour`` + 2, ... side by side, each given what all others took before (``_messages``).

    Those that move now don't see each other's steps. Each counts its own part of what they share for them (``_crowding``): that bounds what the steps can do together, so
    the bound over the windows' matrix rises, and along directions that nothing else has, nothing is held back."""
    for task in numba.prange((ranks.shape[0] - colour + 1) // 2):
        window = colour + 2 * np.int64(task)
        first, last, own = edges[window], edges[window + 1], slice(direction_starts[window], direction_starts[window + 1])
        gained[window] = _visit(
            first, order[begins[window] : begins[window + 1]], record, sign,
            loadings[loading_starts[window] : loading_starts[window + 1]].reshape((last - first, ranks[window])), directions[own], around[own], remainders, place, root, left,
            squares, noise, log_density, grid, log_scale, classes, products, moved, pushed, shift, mean, variance, third, fourth, there, here, 1.0 + crowding[window],
            common[common_starts[window] : common_starts[window + 1]].reshape((last - first, shares[window])), stood, anchor,
        )


@compiled(nogil=True, parallel=True, error_model="numpy")
def _laws_of_shifts(shift, record, squares, noise, log_density, grid, log_scale, classes, found):
    """The laws at the shifts ``shift``: in ``found`` their (shift, mean, variance, third, fourth, normalizer) a member."""
    for task in numba.prange(shift.shape[0]):
        member = np.int64(task)
        base, conditional, row = np.empty(grid.shape[1]), np.empty(grid.shape[1]), classes[member]
        found[0, member] = shift[member]
        found[5, member], found[1, member], found[2, member], found[3, member], found[4, member] = _law(
            shift[member], squares[record[member]] / noise, log_scale[member], grid[row], log_density[row], base, conditional,
        )


@compiled(nogil=True, parallel=True, error_model="numpy")
def _laws_of_means(target, guess, record, squares, noise, log_density, grid, log_scale, classes, found):
    """The laws whose means are ``target``, and in ``found`` their (shift, mean, variance, third, fourth, normalizer) a member.

    A mean is its shift h times the average of the nodes' variances at h, which rises with |h| from its value at 0 to the widest node's: so h lies
    between target / widest and target / (the average at 0), on the target's side of 0. Between these bounds, as far as they have closed in, Newton's
    steps go at the rate of the law's variance. Where one leaves them, is more than half as long as the one before the last, or is nothing while the mean is still wrong, the next
    place is their geometric mean instead: the upper bound can be many orders too far, where the variance is the rounding of the mean's square, and between two modes Newton's
    steps can go to and fro."""
    nodes = grid.shape[1]
    for task in numba.prange(target.shape[0]):
        member = np.int64(task)
        base, conditional, weights = np.empty(nodes), np.empty(nodes), np.empty(nodes)
        row, omega = classes[member], squares[record[member]] / noise
        for node in range(nodes):
            log_variance = log_scale[member] + grid[row, node]
            base[node], conditional[node] = _node_term(np.exp(log_variance), log_variance, omega, log_density[row, node])
        wanted, side = abs(target[member]), 1.0 if target[member] >= 0.0 else -1.0
        low, high, before, last = wanted / conditional.max(), np.inf, np.inf, np.inf
        h = max(side * guess[member], low) if wanted > 0.0 else 0.0
        for _step in range(_STEPS):
            normalizer, mean, variance, third, fourth = law_moments(h, base, conditional, weights)
            if mean == wanted:
                break
            if mean < wanted:
                low = max(low, h)
            else:
                high = min(high, h)
            move = (wanted - mean) / variance
            new = h + move
            still = abs(move) <= 2.0 * _EPSILON * h and abs(wanted - mean) > _MEANS * wanted
            if not low <= new <= high or 2.0 * abs(move) > before or still:
                high = min(high, wanted / law_moments(0.0, base, conditional, weights)[2])
                new = np.sqrt(low) * np.sqrt(high)
            before, last = last, abs(new - h)
            if last <= 2.0 * _EPSILON * h:
                break
            h = new
        found[0, member], found[1, member], found[2, member] = side * h, side * mean, variance
        found[3, member], found[4, member], found[5, member] = side * third, fourth, normalizer


def wide_records(windows: CohortWindows, members: Members, problem: Problem, laws: Laws) -> I64Array:
    """The records whose own products a round needs (``_WIDE``)."""
    spread = np.bincount(members.record, weights=laws.variance, minlength=windows.squares.shape[0])
    return np.flatnonzero(spread * problem.squares * windows.left > _WIDE * problem.noise)


def swept(
    windows: CohortWindows, members: Members, problem: Problem, laws: Laws, products: F64Array, tolerance: float, last: Climb | None = None,
) -> tuple[Laws, F64Array, int]:
    """The visits between two reads, from ``laws``, those of ``problem`` at their means, with every record's product ``products`` there, anchored as the ``last`` round
    says: the new laws, each record's move, and how many visits."""
    count, root = windows.squares.shape[0], np.sqrt(np.divide(problem.squares, windows.squares, out=np.zeros_like(problem.squares), where=windows.squares > 0.0))
    loading_starts, direction_starts, beside_starts = windows.starts
    common_starts = np.concatenate([[0], np.cumsum(np.diff(windows.edges) * windows.shares)])
    moved, pushed, directions, around = np.zeros(count), np.zeros(count), np.zeros(int(direction_starts[-1])), np.zeros(int(direction_starts[-1]))
    chains = np.append(np.flatnonzero(windows.joined == 0), windows.ranks.size)
    wide = wide_records(windows, members, problem, laws).tolist()
    place, sizes = np.full(count, -1, dtype=np.int64), [windows.remainders[record].shape[0] for record in wide]
    place[wide] = np.concatenate([[0], np.cumsum(sizes)[:-1]]) if wide else []
    remainders = np.concatenate([windows.remainders[record] for record in wide]) if wide else np.zeros(0, dtype=np.float32)
    known, there, here = [values.copy() for values in laws[:5]], laws.shift.copy(), laws.mean.copy()
    gained, gains = np.zeros(windows.ranks.shape[0]), []
    for visit in range(1, _SWEEPS + 1):
        for colour in range(2):
            launch(_messages, chains, windows.ranks, windows.joined, direction_starts, beside_starts, windows.beside, directions, around)
            launch(
                _sweep, colour, windows.edges, windows.ranks, loading_starts, direction_starts, windows.loadings, windows.crowding, windows.common, windows.shares, common_starts,
                members.order, members.begins, members.record, members.sign, remainders, place, root, windows.left, problem.squares, problem.noise, problem.log_density, problem.grid,
                problem.log_scale, problem.classes, products, directions, around, moved, pushed, *known, there, here, laws.mean, 0.0 if last is None else last.anchor, gained,
            )
        # How windows share what they have in common can settle a thousandth at a visit: a small gain says nothing by itself, only with the one before it.
        gains.append(float(gained.sum()))
        rate = gains[-1] / gains[-2] if visit > 1 and gains[-2] > 0.0 else float(gains[-1] > 0.0)
        if not gains[-1] <= gains[0] or rate < 1.0 and gains[-1] * rate / (1.0 - rate) <= _SETTLED * max(sum(gains), tolerance):
            break
    found = np.empty((len(Laws._fields), there.shape[0]))
    launch(_laws_of_shifts, there, members.record, problem.squares, problem.noise, problem.log_density, problem.grid, problem.log_scale, problem.classes, found)
    return Laws(*found), np.bincount(members.record, weights=members.sign * (found[1] - laws.mean), minlength=count), visit


def divergence(problem: Problem, laws: Laws, record: I64Array) -> tuple[float, float, float]:
    """sum_j KL(q_j || p_j), sum_j x_j'x_j v_j, and the sizes of the first one's terms."""
    square = problem.squares[record]
    pull, shrink = laws.shift * laws.mean, 0.5 * square / problem.noise * (laws.mean**2 + laws.variance)
    return float((pull - shrink - laws.normalizer).sum()), float(square @ laws.variance), float((np.abs(pull) + shrink + np.abs(laws.normalizer)).sum())


@compiled(nogil=True, parallel=True, error_model="numpy")
def _own_gains(products, shift, mean, normalizer, record, sign, squares, noise, log_density, grid, log_scale, classes, found):
    """What each member's own step would gain at the records' exact ``products``: with its best shift h there and its law's shift s, log Z(h) - log Z(s) - (h - s) m."""
    nodes = grid.shape[1]
    for task in numba.prange(mean.shape[0]):
        member = np.int64(task)
        base, conditional, weights = np.empty(nodes), np.empty(nodes), np.empty(nodes)
        row, own = classes[member], record[member]
        for node in range(nodes):
            log_variance = log_scale[member] + grid[row, node]
            base[node], conditional[node] = _node_term(np.exp(log_variance), log_variance, squares[own] / noise, log_density[row, node])
        h = (sign[member] * products[own] + squares[own] * mean[member]) / noise
        found[member] = max(law_moments(h, base, conditional, weights)[0] - normalizer[member] - (h - shift[member]) * mean[member], 0.0)


def open_gains(problem: Problem, members: Members, laws: Laws, products: F64Array) -> F64Array:
    """What each member's own step would still gain at ``laws``, whose records' exact products are ``products``: a solve that stands still short of its fixed
    point shows here."""
    found = np.empty(laws.mean.shape[0])
    launch(
        _own_gains, products, laws.shift, laws.mean, laws.normalizer, members.record, members.sign, problem.squares, problem.noise, problem.log_density, problem.grid,
        problem.log_scale, problem.classes, found,
    )
    return found


def laws_at(problem: Problem, members: Members, mean: F64Array, guess: F64Array) -> Laws:
    """The laws whose means are ``mean``, looked for from the shifts ``guess``."""
    found = np.empty((len(Laws._fields), mean.shape[0]))
    launch(
        _laws_of_means, mean, guess, members.record, problem.squares, problem.noise, problem.log_density, problem.grid, problem.log_scale, problem.classes, found,
    )
    apart = np.abs(found[1] - mean)
    if not np.all(apart <= _MEANS * np.abs(mean)):
        worst = int(np.argmax(apart))
        raise FloatingPointError(f"no law with member {worst}'s mean {mean[worst]:.6g}: the nearest found has {found[1, worst]:.6g}, at the shift {found[0, worst]:.6g}")
    return Laws(*found)


class Climb(NamedTuple):
    """Where a round ended, and what the next one builds on: the direction it went by member, what that takes from the residual and from the records' products, the
    ELBO's slope by member where it began, and how fast the round's own move rose there. ``anchor`` is for the next round's visits: 0 after a round that
    went more than ``_SETTLED`` of its way.

    The visits only ever raise the bound of the windows' form, but its end can lie behind a valley, as where one of two near copies takes over from the other, and the exact
    bound be lower there. Such a round ends where it began or next to it, and the same visits would lead there again. With s the move, C the links in the windows' form and D its diagonal,
    visits that take a D s's / 2 off the bound for an ``anchor`` a end with slope's >= s'(C + a D)s / 2 at the start, which is positive from a = 1 on where the form is
    positive definite, and from some a on in any case: so the anchor doubles until a round gets on."""

    share: float
    kept: float
    laws: Laws
    residual: F64Array
    products: F64Array
    step: F64Array
    image: F64Array
    fall: F64Array
    slope: F64Array
    rise: float
    anchor: float


def climbed(
    problem: Problem, members: Members, begin: Laws, end: Laws, before: F64Array, after: F64Array, residual: F64Array, image: F64Array, tolerance: float, last: Climb | None = None,
) -> Climb:
    """From ``begin``, the laws of ``problem`` at their means, to the top of the ELBO along the move to ``end`` and a multiple of the ``last`` round's direction, conjugate to it. ``before`` and ``after`` are the
    records' products at both ends of the move, which takes ``image`` from ``residual``.

    What the windows' form leaves out makes a round's own move too long in some directions and too short in others, and a round that only goes along it takes as many as
    the ratio of the two; with the last direction it takes the root of that. The last direction's products are known, so it costs no read. Where the two together don't
    rise, or the ELBO's slopes at both rounds' starts are alike, the round goes its own way."""
    record, sign, square = members.record, members.sign, problem.squares[members.record]
    slope = (sign * before[record] + square * begin.mean) / problem.noise - begin.shift
    step, fall, kept = end.mean - begin.mean, before - after, 0.0
    rise = float(step @ slope)
    if last is not None and last.rise > 0.0:
        kept = max(float(step @ (slope - last.slope)) / last.rise, 0.0)
        kept = kept if rise + kept * float(last.step @ slope) > 0.0 else 0.0
        if kept > 0.0:
            step, image, fall = step + kept * last.step, image + kept * last.image, fall + kept * last.fall
            end = laws_at(problem, members, begin.mean + step, end.shift)
    share, laws = _top_along(problem, members, begin, end, step, before, fall, float(residual @ image), float(image @ image), tolerance)
    anchor = 0.0 if share > _SETTLED else max(2.0 * last.anchor, 1.0) if last is not None else 1.0
    return Climb(share, kept, laws, residual - share * image, before - share * fall, step, image, fall, slope, rise, anchor)


class _Place(NamedTuple):
    """A place on a line: how far, the bound there less a constant, its slope, and the laws."""

    share: float
    value: float
    slope: float
    laws: Laws


def _top_along(
    problem: Problem, members: Members, begin: Laws, end: Laws, step: F64Array, before: F64Array, fall: F64Array, straight: float, bend: float, tolerance: float,
) -> tuple[float, Laws]:
    """How far to go from ``begin`` along ``step``, and the laws there: to ``end``, a whole step away, where the bound is no lower and hardly rises any more, further where it does,
    or else to the first place found where its slope turns, which is never below the start.

    The bound isn't concave along the line: a law can have two modes, and a move from one to the other goes through a valley to a higher end. Where the end is no higher and the
    line doesn't rise at the start either, the round stays there (``Climb.anchor``)."""
    record, sign, square = members.record, members.sign, problem.squares[members.record]

    def place(share: float, laws: Laws) -> _Place:
        apart, weighted, _sizes = divergence(problem, laws, record)
        slope = float(step @ ((sign * (before - share * fall)[record] + square * laws.mean) / problem.noise - laws.shift))
        return _Place(share, (share * straight - 0.5 * share * share * bend - 0.5 * weighted) / problem.noise - apart, slope, laws)

    def at(share: float, near: Laws) -> _Place:
        return place(share, laws_at(problem, members, begin.mean + share * step, near.shift))

    low, high = place(0.0, begin), place(1.0, end)
    begun, rounding = low, _ROUNDING * divergence(problem, begin, record)[2]
    if high.value < low.value - rounding and low.slope <= 0.0:
        return 0.0, begin
    while high.value >= low.value - rounding and high.slope > 0.0:
        bent = (low.slope - high.slope) / (high.share - low.share)
        ahead = min(high.slope / bent, high.share) if bent > 0.0 else high.share  # to where a straight slope would be 0, at most as far again
        if 0.5 * ahead * high.slope <= _SETTLED * max(high.value - begun.value, tolerance):
            return high.share, high.laws
        low, high = high, at(high.share + ahead, high.laws)
    higher = high.value >= low.value - rounding
    if higher and high.slope >= -_SETTLED * tolerance:
        return high.share, high.laws
    best = high if higher else low
    left, right, floor, near = low.share, high.share, low.value, low.laws
    rising, falling = low.slope if low.slope > 0.0 else np.nan, high.slope if higher else np.nan
    for _step in range(_SWEEPS):
        part = rising / (rising - falling) if rising > 0.0 > falling else 0.5  # where a straight slope between the two would be 0
        found = at(left + (right - left) * min(max(part, _SETTLED), 1.0 - _SETTLED), near)
        near = found.laws
        if found.value >= best.value:
            best = found
        if found.value >= floor and abs(found.slope) <= _SETTLED * abs(begun.slope):
            break
        if found.value < floor:  # a valley before a higher end, or past the top where the end is lower
            left, right, rising, falling = (found.share, right, np.nan, falling) if higher else (left, found.share, rising, np.nan)
        elif found.slope > 0.0:
            left, rising = found.share, found.slope
        else:
            right, falling = found.share, found.slope
        if right - left <= _SETTLED * left:  # the bound is flat at its top: this costs less than its square of the gain
            break
    return best.share, best.laws
