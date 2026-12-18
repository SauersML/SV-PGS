"""ns a visit of each part of the loop over a measured trait's records, one thread, and what the processor does of the simplest things.

    python -m trial.parts"""
import time

import numba
import numpy as np

from sv_pgs import effect_law, lanes, visits
from sv_pgs.piece_sweeps import _UNIT
from trial import before_visits
from trial.draw_look import MEMBERS, PEOPLE, load, table_of

TIMES = 40


@numba.njit(nogil=True)
def lots_alone(times, state, lots):
    for _ in range(times):
        visits._draw_lots(state, np.float32(1.0), lots)


@numba.njit(nogil=True)
def moves_alone(times, table, sizes, moved, steps, sums):
    for _ in range(times):
        for first in range(0, moved.shape[0], visits.BLOCK):
            visits._tell(table, first, first + visits.BLOCK, steps, sums, moved)
            visits._move_on(table, first, sizes, moved)


@numba.njit(nogil=True)
def moves_by_eight(times, table, sizes, moved, steps, sums):
    for _ in range(times):
        for first in range(0, moved.shape[0], visits.BLOCK):
            before_visits._tell(table, first, first + visits.BLOCK, steps, sums, moved)
            before_visits._move_on(table, first, sizes, moved)


@numba.njit(nogil=True)
def visits_alone(times, close, terms, start, own, per, lots, counts, effect, node, moved, load, way, weights, upto, here, sizes, tally, seen):
    for _ in range(times):
        for first in range(0, start.shape[1], visits.BLOCK):
            visits._visit(first, close[first : first + visits.BLOCK], terms, start, own, per, lots, counts, effect, node, moved, load, way, weights, upto, here, sizes, tally, seen)


@numba.njit(nogil=True)
def ways_alone(times, way, load, sizes):
    for _ in range(times):
        for j in range(load.shape[0]):
            visits._towards(way, load, j, sizes[j % sizes.shape[0]])


@numba.njit(nogil=True)
def rows_read(times, table):
    found = 0
    for _ in range(times):
        for j in range(table.shape[0]):
            for i in range(table.shape[1]):
                found += table[j, i]
    return found


def clocked(function, *arguments, times=TIMES):
    function(1, *arguments)
    spent = []
    for _ in range(9):
        began = time.perf_counter()
        function(times, *arguments)
        spent.append(time.perf_counter() - began)
    return 1e9 * min(spent) / (times * MEMBERS)


def main():
    rng, single = np.random.default_rng(7), np.float32
    table = table_of(rng)
    covariates = (0.003 * rng.standard_normal((MEMBERS, 16))).astype(single)
    for name in ("few", "wide"):
        nodes = effect_law.nodes_of(effect_law.start(name, 0.5 / 1e6, 0), np.zeros((MEMBERS, 0)), np.zeros(MEMBERS))
        count = len(nodes.log_weight)
        room = -(-count // lanes.LANES) * lanes.LANES
        density, grid, acts = np.full((1, room), -np.inf, dtype=single), np.zeros((1, room), dtype=single), np.zeros(room, dtype=single)
        density[0, :count], grid[0, :count], acts[:count] = nodes.log_weight, nodes.log_variance, nodes.acts
        terms, least = np.empty((MEMBERS, visits.KINDS, room), dtype=single), np.empty(MEMBERS, dtype=single)
        laid = (nodes.log_scale + np.log(PEOPLE)).astype(single), np.zeros(MEMBERS, dtype=np.uint8), density, grid, acts, np.log(nodes.acting).astype(single), np.log1p(-nodes.acting).astype(single), terms, least
        lay = lambda times, *own: [visits._lay_out(*own) for _ in range(times)]  # noqa: E731
        said = [f"laying out, a member {clocked(lay, *laid):.0f}"]
        state, lots = np.empty(lanes.STATE, dtype=np.uint32), np.empty((len(visits.LOTS), MEMBERS + lanes.LANES), dtype=single)
        lanes.begin(np.arange(lanes.LANES), state)
        said.append(f"random numbers {clocked(lots_alone, state, lots):.1f}")
        sizes, moved, way = np.full(visits.BLOCK, 1e-9, dtype=single), np.zeros(MEMBERS, dtype=single), np.zeros(covariates.shape[1], dtype=single)
        said.append(f"moving all {clocked(moves_alone, table, sizes, moved, np.full(MEMBERS, 1e-9, dtype=single), np.empty((visits.BLOCK, lanes.WIDE), dtype=single)):.1f}")
        said.append(f"by eight {clocked(moves_by_eight, table, sizes, moved, np.full(MEMBERS, 1e-9, dtype=single), np.empty((visits.BLOCK, lanes.LANES), dtype=single)):.1f}")
        said.append(f"covariates {clocked(ways_alone, way, covariates, sizes):.1f}")
        close = np.empty((MEMBERS, visits.BLOCK), dtype=single)
        for first in range(0, MEMBERS, visits.BLOCK):
            visits._close(table, covariates, covariates.shape[1], first, close[first : first + visits.BLOCK])
        start = (rng.standard_normal(MEMBERS)).astype(single)
        for together in (1, 2, 4, 8):
            each = lambda values: np.repeat(values[None], together, axis=0)  # noqa: B023, E731
            for counts, numbers in ((True, len(effect_law.TRAIT)), (False, 0)) if together == 1 else ((True, 0),):
                nothing = np.zeros((together, MEMBERS), dtype=single)
                fixed = (
                    close, each(terms), each(start), nothing + single(1.0), nothing + single(1.0), each(lots), counts, nothing.copy(), nothing.astype(np.int64), nothing.copy(),
                    covariates, np.zeros((together, covariates.shape[1]), dtype=single), np.empty(room, dtype=single), np.empty(room, dtype=single), np.zeros((together, visits.BLOCK), dtype=single), np.empty((together, visits.BLOCK), dtype=single),
                    np.zeros((together, MEMBERS, len(visits.SUMS)), dtype=single), np.zeros((together, MEMBERS if numbers else 0, 2, room), dtype=single),
                )
                said.append(f"visits of {together}{', counted' if counts else ''}{' with the nodes' if numbers else ''} {clocked(visits_alone, *fixed) / together:.1f}")
        print(f"PARTS {name}, {count} nodes, ns a visit: {'; '.join(said)}; reading the table's rows alone {clocked(rows_read, table):.1f}; load {load()}", flush=True)
    print("in units of the table", _UNIT, numba.get_num_threads(), "threads")


if __name__ == "__main__":
    main()
