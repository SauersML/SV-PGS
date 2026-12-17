"""One sweep of many yes/no traits on a card: panels of 32 records in double precision against blocks of 1,024 in single.

    uv run --extra gpu python -m benchmarks.card_sweeps > sweeps.tsv

Both visit the same simulated genotypes, which stay on the card, from the same start and with the same prior, in the order panels, blocks, blocks,
panels. Every row is one sweep: its seconds, and the objective it reached, summed over the traits, in nats (lower is better), since a sweep that is
quicker but gains less isn't quicker. The first sweep of ``panels`` also forms every trait's own Grams. ``load`` is the time to pack the genotypes and
form the blocks' correlations, once for all traits. The number of records is what the card holds with the most traits, at most ``--records``.
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import numpy as np

from sv_pgs.code_products import CodeBlockTile
from sv_pgs.device_sweep import GRAM_COLUMNS, CudaPanelKernels, PanelGrams, PanelSweeps, SweepLayout
from sv_pgs.dual_solve import covariate_whitener
from sv_pgs.pieces import Pieces
from sv_pgs.wide_sweeps import CardCodes, WideSweeps, entering

BLOCK, COVARIATES, CLASSES, NODES, RUN = 8_192, 8, 7, 136, 50
CASES = 0.5, 0.1, 0.02, 0.2
DOSAGES = 0.2
"""The share of records between whole genotypes, which take a byte a person on the card and not two bits."""


class Source:
    """The blocks of one card, all of them held there."""

    def __init__(self, cupy: Any, bounds: list[tuple[int, int]], tiles: list[CodeBlockTile]) -> None:
        self.array_module, self.block_bounds, self.tiles = cupy, bounds, tiles

    def blocks(self):
        for (start, stop), tile in zip(self.block_bounds, self.tiles, strict=True):
            yield start, stop, tile


def fitting(cupy: Any, people: int, records: int, traits: int) -> int:
    """The records that fit beside ``traits`` traits in 85 % of the free memory, in whole blocks."""
    each = people * (1.25 + 0.75 * DOSAGES) + traits * 8 * (32 + 11 + COVARIATES + 8)
    fixed = 16 * BLOCK * traits * NODES + 32 * GRAM_COLUMNS * people + 64 * traits * people + (3 << 30)
    room = 0.85 * cupy.cuda.runtime.memGetInfo()[0] - fixed
    return min(records, int(room / each)) // BLOCK * BLOCK


def genotypes(cupy: Any, rng: Any, people: int) -> Any:
    """A block's int8 codes [record][person]: runs of ``RUN`` records, each record nine tenths a copy of the one before."""
    codes, alleles = cupy.empty((BLOCK, people), dtype=cupy.int8), None
    rates, dosage = np.random.default_rng(int(rng.integers(1 << 30))).uniform(0.01, 0.5, BLOCK), np.arange(BLOCK) % round(1 / DOSAGES) == 0
    for record in range(BLOCK):
        fresh = rng.random(2 * people, dtype=cupy.float32) < rates[record]
        alleles = fresh if record % RUN == 0 else cupy.where(rng.random(2 * people, dtype=cupy.float32) < 0.9, alleles, fresh)
        codes[record] = 127 * (alleles[::2].astype(cupy.int8) + alleles[1::2] - 1)
        if dosage[record]:
            codes[record] = cupy.clip(codes[record].astype(cupy.int16) + rng.integers(-20, 21, people), -127, 127)
    return codes


def main() -> None:
    import cupy

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--people", type=int, default=100_000)
    parser.add_argument("--records", type=int, default=1 << 20)
    parser.add_argument("--traits", type=int, nargs="+", default=[4, 128, 32, 1])
    parser.add_argument("--sweeps", type=int, default=6)
    parser.add_argument("--minutes", type=float, default=24.0, help="no further number of traits is begun after so long")
    given, began = parser.parse_args(), time.perf_counter()
    people, most = given.people, max(given.traits)
    records = fitting(cupy, people, given.records, most)
    if not records:
        sys.exit("not one block of records fits on this card")
    host, rng = np.random.default_rng(1), cupy.random.default_rng(2)
    bounds = [(first, first + BLOCK) for first in range(0, records, BLOCK)]
    tiles = []
    for _bound in bounds:
        codes = genotypes(cupy, rng, people)
        moments = [(part.mean(axis=1), part.std(axis=1)) for part in (codes[at : at + 512].astype(cupy.float64) for at in range(0, BLOCK, 512))]
        tiles.append(CodeBlockTile(codes, *(cupy.concatenate(values) for values in zip(*moments)), cupy, 1 << 30))
    source = Source(cupy, bounds, tiles)
    covariates = np.column_stack([np.ones(people), host.normal(size=(people, COVARIATES - 1))])
    share = np.resize(CASES, most)[:, None]
    chance = 1.0 / (1.0 + np.exp(-(np.log(share / (1.0 - share)) + 0.5 * covariates[:, 1])))
    weights = chance * (1.0 - chance)
    roots, on_card = np.sqrt(weights), cupy.asarray(covariates)
    effects = np.where(host.random((records, most)) < 0.01, host.normal(0.0, np.sqrt(50.0 / records), (records, most)), 0.0)
    genetic = sum(tile.matmat(cupy.asarray(effects[first:last])) for (first, last), tile in zip(bounds, tiles)).T
    factors, residuals = [], np.empty((most, people))
    for trait in range(most):
        own = on_card * cupy.asarray(roots[trait])[:, None]
        factors.append(covariate_whitener(cupy, own))
        basis, residual = own @ factors[-1], cupy.asarray(roots[trait]) * genetic[trait] + cupy.asarray(host.normal(size=people))
        residuals[trait] = (residual - basis @ (basis.T @ residual)).get()
    regressions, squares = np.empty((most, records, COVARIATES)), np.empty((records, most))
    for (first, last), tile in zip(bounds, tiles):
        for start in range(0, most, 16):
            some = range(start, min(start + 16, most))
            left = cupy.concatenate([on_card * cupy.asarray(weights[trait])[:, None] @ factors[trait] for trait in some], axis=1)
            regressions[some, first:last] = tile.rmatmat(left).reshape(BLOCK, len(some), COVARIATES).transpose(1, 0, 2).get()
        squares[first:last] = tile.weighted_column_squares(cupy.asarray(weights.T)).get()
    squares -= np.einsum("tri,tri->rt", regressions, regressions)
    grid = np.linspace(-18.0, -2.0, NODES)
    density = np.exp(-0.5 * ((grid + 11.0) / 1.5) ** 2) + 0.03 * np.exp(-0.5 * (grid + 7.5) ** 2)
    log_density = np.log(density / density.sum())
    classes, members, zeros = host.integers(0, CLASSES, records), [np.arange(*bound) for bound in bounds], np.zeros((records, most))
    group, sign = np.arange(records), np.ones(records)
    pieces = Pieces(members)
    layout = SweepLayout(cupy, [0] * len(bounds), members, bounds, group, sign, classes, lambda count: iter([(0, count)]), on_card)
    kernels, packed = CudaPanelKernels(cupy, NODES), CardCodes(cupy, pieces, group, sign, covariates)
    name = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()
    print(f"# {name}, {people} people, {records} records, {NODES} nodes; prepared in {time.perf_counter() - began:.0f} s", file=sys.stderr, flush=True)
    print("card\tpeople\trecords\ttraits\tmethod\trepeat\tsweep\tseconds\tobjective", flush=True)

    def row(traits: int, method: str, repeat: int, sweep: int, seconds: float, objective: Any) -> None:
        print(f"{name}\t{people}\t{records}\t{traits}\t{method}\t{repeat}\t{sweep}\t{seconds:.4f}\t{objective}", flush=True)

    started = time.perf_counter()
    packed.seated(source, 1)
    cupy.cuda.get_current_stream().synchronize()
    row(0, "load", 1, 0, time.perf_counter() - started, "")

    def panels(traits: int):
        own, on_nodes = slice(traits), np.broadcast_to(grid, (traits, CLASSES, NODES))
        kept = PanelSweeps(
            cupy, kernels, layout, grams=[PanelGrams() for _trait in range(traits)], names=range(traits), masks=roots[own], residuals=residuals[own],
            log_density=np.broadcast_to(log_density, on_nodes.shape), grid=on_nodes, log_scale=zeros[:, own], squares=squares[:, own], mean=zeros[:, own],
            covariate_factors=factors[own], regressions=list(regressions[own]),
        )

        def sweep(noise: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            kept.begin(noise)
            for (start, _stop), tile in zip(bounds, tiles, strict=True):
                kept.step(start, tile)
            left, totals = kept.end()
            return np.einsum("ij,ij->i", left, left), totals

        return sweep

    def blocks(traits: int):
        own = slice(traits)
        part = entering(
            packed, pieces.turns, weights=weights[own], residuals=residuals[own], squares=squares[:, own], log_scale=zeros[:, own], mean=zeros[:, own], noise=np.ones(traits),
            log_density=np.broadcast_to(log_density, (traits, CLASSES, NODES)), grid=np.broadcast_to(grid, (traits, NODES)),
        )
        kept = WideSweeps(packed, classes, [part])
        return lambda noise: kept.sweep(source, noise)[:2]

    for traits in given.traits:
        if time.perf_counter() - began > 60.0 * given.minutes:
            print(f"# NOT RUN: {traits} traits, the time is up", file=sys.stderr, flush=True)
            continue
        noise = np.ones(traits)
        for method, repeat in ((panels, 1), (blocks, 1), (blocks, 2), (panels, 2)):
            sweep = method(traits)
            for number in range(1, given.sweeps + 1):
                started = time.perf_counter()
                left, totals = sweep(noise)
                seconds = time.perf_counter() - started
                row(traits, method.__name__, repeat, number, seconds, f"{float((totals[:, 0] + 0.5 * (left + totals[:, 1])).sum()):.4f}")
            del sweep
            cupy.get_default_memory_pool().free_all_blocks()
    print(f"# most memory held by the pool: {cupy.get_default_memory_pool().total_bytes() / 1e9:.1f} GB; {time.perf_counter() - began:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
