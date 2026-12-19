"""Where the time of a visit goes: the loop that draws a piece's effects, whole and in its parts, on made-up people. One piece of 1,024 records, a measured trait, ten passes.

    python draw_look.py [SECONDS]

VISIT: ns a visit and chain of ``visits.draw`` by chains and threads, with and without trades. PART: ns a visit of each part alone, on one processor. MACHINE: what the processor does with a plain
loop over numbers in its first-level cache and over a table of 2 MB."""
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numba
import numpy as np

from sv_pgs import effect_law
from sv_pgs.piece_sweeps import _UNIT
from trial import old_visits as visits

MEMBERS, PEOPLE, PASSES, BEFORE, LANES_OF_COVARIATES = int(os.environ.get("MEMBERS", 1024)), 100_000, 10, 1, 16


def table_of(rng):
    """Correlations of ``MEMBERS`` neighbours, from 20,000 made-up people: stretches of 64 within which they fall by 3 % a record."""
    people, columns = 20_000, np.empty((MEMBERS, 20_000), dtype=np.float32)
    for j in range(MEMBERS):
        new = rng.standard_normal(people, dtype=np.float32)
        columns[j] = new if j % 64 == 0 else 0.97 * columns[j - 1] + np.float32(np.sqrt(1.0 - 0.97**2)) * new
    columns *= rng.choice(np.array([-1.0, 1.0], dtype=np.float32), (MEMBERS, 1))
    columns -= columns.mean(axis=1, keepdims=True)
    columns /= np.linalg.norm(columns, axis=1, keepdims=True)
    found = np.rint(np.clip(columns @ columns.T, -1.0, 1.0) / _UNIT).astype(np.int16)
    np.fill_diagonal(found, np.int16(np.rint(1.0 / _UNIT)))
    return found


def given(rng, table, chains, law):
    """The arguments of ``visits.draw`` but for the numbers of passes, for so many ``chains`` of one trait, and those that a call changes."""
    numbers, nobody = effect_law.start(law, 0.5 / 1e6, 0), np.zeros((MEMBERS, 0))
    nodes = effect_law.nodes_of(numbers, nobody, np.zeros(MEMBERS))
    own = visits.Law(nodes.log_weight[None], nodes.log_variance[None], nodes.log_scale, nodes.acting, nodes.acts, nodes.rates, nodes.stretches)
    laws = visits.Laws(*visits.laid([own], len(effect_law.TRAIT)), np.zeros((1, MEMBERS), dtype=np.uint8), own.log_scale[None], own.acting[None])
    effects = np.where(rng.random(MEMBERS) < 0.01, 0.01, 0.0005) * rng.standard_normal(MEMBERS)
    correlation = table * _UNIT
    noise = np.linalg.cholesky(correlation + 1e-3 * np.eye(MEMBERS)) @ rng.standard_normal((MEMBERS, chains))
    products = (PEOPLE * (correlation @ effects)[:, None] + np.sqrt(PEOPLE) * noise).astype(np.float32)
    loads = np.zeros((1, MEMBERS, LANES_OF_COVARIATES), dtype=np.float32)
    loads[0] = 0.003 * rng.standard_normal((MEMBERS, LANES_OF_COVARIATES))
    left = 1.0 - np.square(loads[0].astype(np.float64)).sum(axis=1)[None]
    linked, ends, partners = visits.links([table])
    zero = np.zeros(chains, dtype=np.int64)
    return (
        np.arange(chains), products, np.arange(MEMBERS), np.ones(MEMBERS), table[None], np.zeros(1, dtype=np.int64), loads, np.array([LANES_OF_COVARIATES]), left, linked, ends, partners, laws,
        visits.all_measured(1, MEMBERS), zero, np.zeros(1, dtype=np.int64), np.zeros(chains), np.full((chains, MEMBERS), float(PEOPLE)), np.ones(chains),
    )


def drawn(draw, fixed, chains, repeats, passes=PASSES):
    """The seconds of the fastest and the middle one of ``repeats`` calls."""
    found = np.empty((chains, len(visits.SUMS) + len(effect_law.TRAIT), MEMBERS))
    spent, effect = [], np.zeros((chains, MEMBERS), dtype=np.float32)
    for repeat in range(repeats):
        effect[:] = 0.0
        steps, keys = effect.astype(np.float64), np.arange(chains) + 1000 * repeat
        began = time.perf_counter()
        draw(*fixed, BEFORE, passes, keys, effect, steps, found)
        spent.append(time.perf_counter() - began)
    return min(spent), float(np.median(spent))


njit = numba.njit(nogil=True, error_model="numpy")


@njit
def steps_alone(times, root, table, load, moved, way):
    for turn in range(times):
        for j in range(root.shape[0]):
            visits._step(j, 1e-6, root, table, load, moved, way)


@njit
def rows_alone(times, table, moved):
    for turn in range(times):
        for j in range(table.shape[0]):
            visits._add_row(np.float32(1e-6), table[j], moved)


@njit
def pulls_alone(times, products, record, signs, root, load, moved, way):
    found = 0.0
    for turn in range(times):
        for j in range(root.shape[0]):
            found += visits._pull(j, 0, products, record, signs, root, load, moved, way)
    return found


@njit
def weighs_alone(times, halves, terms, weights):
    found = 0.0
    for turn in range(times):
        for j in range(halves.shape[0]):
            total, middle, spread = visits._weigh(np.float32(halves[j]), terms[j, 0], terms[j, 1], terms[j, 2], terms[j, 3], weights)
            found += total + middle + spread
    return found


@njit
def nodes_alone(times, members, weights):
    found = 0
    for turn in range(times):
        for j in range(members):
            found += visits._drawn_node(weights, np.random.random())
    return found


@njit
def normals_alone(times, members):
    found = 0.0
    for turn in range(times):
        for j in range(members):
            found += np.random.standard_normal()
    return found


@njit
def uniforms_alone(times, members):
    found = 0.0
    for turn in range(times):
        for j in range(members):
            found += np.random.random()
    return found


@njit
def seen_alone(times, weights, seen):
    for turn in range(times):
        for j in range(seen.shape[0]):
            visits._count_in(weights, np.float32(1e-3), np.float32(1e-3), seen[j])


@njit
def trades_alone(times, products, record, signs, table, load, linked, partners, classes, squares, log_scale, log_density, grid, acts, acting, resting, noise, root, effect, node, moved, way):
    for turn in range(times):
        visits._trade(
            products, 0, record, signs, table, load, linked, partners, classes, squares, log_scale, log_density, grid, acts, acting, resting, noise, root, effect, node, moved, way,
        )


@numba.njit(nogil=True, fastmath={"reassoc", "contract"})
def multiply_adds(times, a, b):
    """One sum over products a register: what the arithmetic can do on numbers in the first-level cache."""
    found = np.float32(0.0)
    for turn in range(times):
        own = np.float32(0.0)
        for i in range(a.shape[0]):
            own += a[i] * b[i]
        found += own
        a[turn % a.shape[0]] += np.float32(1e-9)
    return found


@numba.njit(nogil=True)
def summed(times, table):
    """A sum over whole numbers of 16 bits: how fast a table comes in."""
    found = np.int64(0)
    for turn in range(times):
        own = np.int16(0)
        for i in range(table.shape[0]):
            own ^= table[i]
        found += own
        table[turn] ^= np.int16(1)
    return found


def clocked(function, *arguments):
    function(1, *arguments)
    times, spent = 1, 0.0
    while spent < 0.05:
        times *= 4
        began = time.perf_counter()
        function(times, *arguments)
        spent = time.perf_counter() - began
    found = []
    for _ in range(5):
        began = time.perf_counter()
        function(times, *arguments)
        found.append((time.perf_counter() - began) / times)
    return min(found)


def load():
    return round(os.getloadavg()[0])


def main():
    rng = np.random.default_rng(7)
    table = table_of(rng)
    name = next((line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), platform.processor())
    clock = [line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("cpu MHz")]
    print("MACHINE", name, "MHz now", sorted(set(clock))[-1:], "threads", numba.get_num_threads(), "load", load(), flush=True)
    first, second = np.ones(2048, dtype=np.float32), np.ones(2048, dtype=np.float32)
    print(f"MACHINE multiply-adds a ns, one processor, first-level cache: {2048 / (1e9 * clocked(multiply_adds, first, second)):.1f}", flush=True)
    for kilobytes in (16, 256, 2048, 65536):
        numbers = np.zeros(kilobytes * 512, dtype=np.int16)
        print(f"MACHINE bytes a ns read from {kilobytes} kB, one processor: {numbers.nbytes / (1e9 * clocked(summed, numbers)):.1f}", flush=True)
    threads = numba.get_num_threads()
    for law in ("few", "wide"):
        fixed = given(rng, table, 32, law)
        print(f"LAW {law}: linked {fixed[9].size} of {MEMBERS}", flush=True)
        drawn(visits.draw, fixed, 32, 2)
        nobody = list(fixed)
        nobody[9], nobody[10] = np.zeros(0, dtype=np.int64), np.zeros(2, dtype=np.int64)
        for chains, workers in ((1, 1), (8, 1), (8, 8), (8, threads), (16, threads), (32, threads)):
            if workers > threads:
                continue
            numba.set_num_threads(workers)
            for say, own in (("with trades", fixed), ("no trades", tuple(nobody))):
                here = list(own)
                here[0] = np.arange(chains)
                best, middle = drawn(visits.draw, here, 32, 12)
                visit = (BEFORE + PASSES) * MEMBERS * chains
                busy = min(chains, workers)
                print(f"VISIT {law} {say}: {chains} chains, {workers} threads: {1e9 * best * busy / visit:.0f} ns a visit and processor at best, {1e9 * middle * busy / visit:.0f} in the middle; a read of a million records "
                      f"{middle * 1e6 / MEMBERS:.2f} s; load {load()}", flush=True)
        numba.set_num_threads(threads)
        # The parts, as the first chain has them.
        laws, squares, noise = fixed[12], fixed[17][0], 1.0
        count = int(laws.counts[0])
        nodes = -(-count // visits.LANES) * visits.LANES
        terms, least = np.empty((MEMBERS, visits.KINDS, nodes), dtype=np.float32), np.empty(MEMBERS)
        acting, resting = np.log(laws.acting[0]), np.log1p(-laws.acting[0])
        laid = squares, laws.log_scale[0], laws.classes[0], laws.log_density[0], laws.grid[0], laws.acts[0], acting, resting, count, noise, terms, least
        visits._lay_out(*laid)
        began = time.perf_counter()
        visits._lay_out(*laid)
        root, moved, way, loads = np.sqrt(squares / fixed[8][0]), np.zeros(MEMBERS, dtype=np.float32), np.zeros(LANES_OF_COVARIATES, dtype=np.float32), fixed[6][0]
        per = 1e9 / MEMBERS
        print(f"PART {law} lay out, once a piece: {per * (time.perf_counter() - began):.0f}", flush=True)
        products, record, signs = fixed[1], fixed[2], fixed[3]
        weights, seen = np.empty(nodes, dtype=np.float32), np.zeros((MEMBERS, 2, nodes), dtype=np.float32)
        halves = 0.5 * np.square(products[:, 0].astype(np.float64)) / squares
        effect, node = np.zeros(MEMBERS, dtype=np.float32), np.zeros(MEMBERS, dtype=np.int32)
        print(f"PART {law} nodes {count} in {nodes} places", flush=True)
        for name, function, arguments in (
            ("row of the table", rows_alone, (table, moved)), ("step", steps_alone, (root, table, loads, moved, way)), ("pull", pulls_alone, (products, record, signs, root, loads, moved, way)),
            ("weigh", weighs_alone, (halves, terms, weights)), ("node and its uniform", nodes_alone, (MEMBERS, weights)), ("uniform", uniforms_alone, (MEMBERS,)), ("normal", normals_alone, (MEMBERS,)),
            ("count in", seen_alone, (weights, seen)),
        ):
            print(f"PART {law} {name}: {per * clocked(function, *arguments):.1f} ns", flush=True)
        moved[:], way[:] = 0.0, 0.0
        spent = clocked(
            trades_alone, products, record, signs, table, loads, fixed[9], fixed[11][0], laws.classes[0], squares, laws.log_scale[0], laws.log_density[0], laws.grid[0], laws.acts[0], acting, resting, noise, root,
            effect, node, moved, way,
        )
        print(f"PART {law} trades of a pass: {per * spent:.1f} ns a record, {1e9 * spent / max(fixed[9].size, 1):.1f} a proposal", flush=True)
    if "--hot" in sys.argv:  # what perf looks at
        numba.set_num_threads(1)
        fixed = list(given(rng, table, 32, "few"))
        fixed[0] = np.arange(1)
        until = time.perf_counter() + 8.0
        while time.perf_counter() < until:
            drawn(visits.draw, fixed, 32, 10)
    print("DONE", flush=True)


if __name__ == "__main__":
    print("perf:", subprocess.run("command -v perf; cat /proc/sys/kernel/perf_event_paranoid", shell=True, capture_output=True, text=True).stdout.split(), flush=True)
    main()
