"""One sweep of many yes/no traits over a million records on a card, and where its seconds go.

    uv run --extra gpu python -m benchmarks.card_sweeps > sweeps.tsv

The people and genotypes are simulated: runs of records that are nearly copies of each other, minor alleles from .5 to 50 % frequent, and a share
of the codes between whole genotypes, as imputation leaves them. The host holds ``BASE`` different records. The card holds ``--records``, each a copy
of one of them in memory of its own, and no two that step together are the same. A row is a sweep's seconds with the objective it reached, summed over
the traits (lower is better), or, where the card is waited for after every launch, the seconds that one kernel took in a sweep. ``load`` packs the
genotypes, sends them and forms the tables of correlations; the second and later ones only form the tables. ``curvature step`` is one product of the
curvature's solve, back and there over all records, for so many traits' blocks of ``--columns`` columns in one pass. With ``--covariates own`` every
trait has the same covariates in an array of its own, as traits with other people have theirs: the sums are the same, and only what is read from the
card's memory grows.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from sv_pgs import card_genotypes, card_sweep, wide_sweeps
from sv_pgs.card_genotypes import CardGenotypes, Covariates
from sv_pgs.compute_budget import _cupy
from sv_pgs.packed_genotypes import PackedGenotypes
from sv_pgs.piece_sweeps import PIECE, Pieces
from sv_pgs.shared_codes import SharedCodes
from sv_pgs.wide_sweeps import CardCodes, WideSweeps, card_back_and_there, entering

BLOCK, BASE, RUN = 8_192, 32_768, 50
COVARIATES, CLASSES, NODES = 8, 7, 136
CASES = 0.5, 0.1, 0.02, 0.2


class Room:
    """A ledger that has room for everything, and a lease of it."""

    def reserve(self, *_wanted: Any) -> Room:
        return self

    admit = reserve

    def release_with(self, _owner: Any) -> None:
        pass

    def release(self) -> None:
        pass


class Source:
    """The first ``records`` records on the card, number i the one of ``codes`` whose number is i modulo their count, as the sweeps read them (``CardCodes``)."""

    def __init__(self, cupy: Any, codes: SharedCodes, records: int, means: np.ndarray, scales: np.ndarray, ledger: Any = Room()) -> None:
        self.array_module, self.codes, self.order = cupy, codes, np.arange(records) % codes.records
        self.bounds = [(first, min(first + BLOCK, records)) for first in range(0, records, BLOCK)]
        self.source = SimpleNamespace(
            packed=PackedGenotypes(cupy, ledger, codes, self.order, np.array([0, *(stop for _start, stop in self.bounds)])), means=means[self.order], scales=scales[self.order])

    def blocks(self):
        cupy = self.array_module
        for start, stop in self.bounds:
            here = self.order[start:stop]
            yield start, stop, SimpleNamespace(
                codes_of=lambda rows, here=here: cupy.asarray(self.codes.signed(here[rows.get()])), means=cupy.asarray(self.source.means[start:stop]),
                scales=cupy.asarray(self.source.scales[start:stop]),
            )


def genotypes(cupy: Any, rng: Any, people: int, fractions: float) -> Any:
    """``BLOCK`` records' int8 codes [record][person], each nine tenths a copy of the one before in its run."""
    codes, alleles = cupy.empty((BLOCK, people), dtype=cupy.int8), None
    rates = np.exp(np.random.default_rng(int(rng.integers(1 << 30))).uniform(np.log(0.005), np.log(0.5), BLOCK // RUN + 1))
    for record in range(BLOCK):
        fresh = rng.random(2 * people, dtype=cupy.float32) < rates[record // RUN]
        alleles = fresh if record % RUN == 0 else cupy.where(rng.random(2 * people, dtype=cupy.float32) < 0.9, alleles, fresh)
        copies, off = alleles[::2].astype(cupy.int8) + alleles[1::2], rng.integers(1, 41, people)
        codes[record] = 127 * (copies - 1) + cupy.where(rng.random(people, dtype=cupy.float32) < fractions, cupy.where(copies == 2, -off, off), 0)
    return codes


def clocked(cupy: Any, spent: dict[str, float], *others: Any) -> list[tuple[Any, str, Any]]:
    """Every launch of a sweep, and of the ``others`` among the modules that launch kernels, waits for its end from now on, and ``spent`` has the seconds by kernel. Returns what undoes it."""
    stream = cupy.cuda.get_current_stream()

    def timed(name: str, launch: Any) -> Any:
        def run(*given: Any) -> None:
            stream.synchronize()
            started = time.perf_counter()
            launch(*given)
            stream.synchronize()
            spent[name] += time.perf_counter() - started

        return run

    before = [(module, "kernel", module.kernel) for module in (card_genotypes, card_sweep, *others)] + [(CardGenotypes, "_product", CardGenotypes._product)]
    for module, name, kernel in before[:-1]:
        setattr(module, name, lambda file, launched, kernel=kernel, **constants: timed(launched, kernel(file, launched, **constants)))
    product = CardGenotypes._product
    CardGenotypes._product = lambda self, right, columns, records, back, *people: timed("tables by the library" if len(people) > 2 else "X'r by the library" if back else "X d by the library", product)(
        self, right, columns, records, back, *people)
    return before


def simulated(cupy: Any, people: int, most: int, fractions: float) -> SimpleNamespace:
    """``BASE`` records' codes with their means and scales, and ``most`` yes/no traits: covariates [person][.], weights and residuals [trait][person] at a fit's
    beginning. ``host`` and ``rng`` are the generators, for what follows."""
    host, rng = np.random.default_rng(1), cupy.random.default_rng(2)
    codes, means, scales = SharedCodes(BASE, people), np.empty(BASE), np.empty(BASE)
    effects = np.where(host.random((BASE, most)) < 0.01, host.normal(0.0, np.sqrt(50.0 / BASE), (BASE, most)), 0.0)
    genetic = cupy.zeros((most, people))
    for first in range(0, BASE, BLOCK):
        made = genotypes(cupy, rng, people, fractions)
        for start in range(0, BLOCK, PIECE):
            part, here = made[start : start + PIECE].astype(cupy.float32), slice(first + start, first + start + PIECE)
            mean, scale = part.mean(axis=1, dtype=np.float64), part.std(axis=1, dtype=np.float64)
            means[here], scales[here] = mean.get(), scale.get()
            genetic += cupy.asarray(effects[here] / scales[here, None], dtype=np.float32).T @ (part - mean[:, None].astype(cupy.float32))
        codes.put(first, (made.view(cupy.uint8) + cupy.uint8(127)).get(), np.arange(people))
    del made, part
    cupy.get_default_memory_pool().free_all_blocks()

    covariates = np.column_stack([np.ones(people), host.normal(size=(people, COVARIATES - 1))])
    share = np.resize(CASES, most)[:, None]
    chance = 1.0 / (1.0 + np.exp(-(np.log(share / (1.0 - share)) + 0.5 * covariates[:, 1])))
    weights = np.square(np.sqrt(chance * (1.0 - chance)).astype(np.float16).astype(np.float64))  # as a card's yes/no traits have them
    residuals = np.sqrt(weights) * genetic.get() + host.normal(size=(most, people))
    for trait in range(most):
        basis = np.linalg.qr(np.sqrt(weights[trait])[:, None] * covariates)[0]
        residuals[trait] -= basis @ (basis.T @ residuals[trait])
    del genetic
    return SimpleNamespace(codes=codes, means=means, scales=scales, covariates=covariates, weights=weights, residuals=residuals, host=host, rng=rng)


def main() -> None:
    cupy, missing = _cupy()
    if cupy is None:
        raise SystemExit(missing)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--people", type=int, default=100_000)
    parser.add_argument("--records", type=int, default=976 * PIECE)
    parser.add_argument("--fractions", type=float, default=0.02)
    parser.add_argument("--traits", type=int, nargs="+", default=[100, 1])
    parser.add_argument("--beside", type=int, nargs="+", default=[4], help="pieces from far apart that step together")
    parser.add_argument("--directly", type=int, nargs="+", default=[card_sweep._DIRECTLY], help="the most traits whose products are made straight from the packed words")
    parser.add_argument("--covariates", choices=("shared", "own"), nargs="+", default=["shared"], help="one array of covariates for all traits, or one for each")
    parser.add_argument("--sweeps", type=int, default=6)
    parser.add_argument("--curvatures", type=int, nargs="+", default=[1, 4], help="traits whose curvatures share a pass")
    parser.add_argument("--columns", type=int, default=151, help="the columns of a curvature's block over the people")
    given, began = parser.parse_args(), time.perf_counter()
    people, most, stream = given.people, max(given.traits), cupy.cuda.get_current_stream()
    made = simulated(cupy, people, most, given.fractions)
    codes, means, scales, covariates, weights, residuals, host, rng = made.codes, made.means, made.scales, made.covariates, made.weights, made.residuals, made.host, made.rng

    def laid(source: Source) -> tuple[Pieces, CardCodes]:
        pieces, records = Pieces([np.arange(*bound) for bound in source.bounds]), source.order.size
        return pieces, CardCodes(cupy, pieces, np.arange(records), np.ones(records), people)

    # The base's own x'Wx, which every copy of a record has.
    source = Source(cupy, codes, BASE, means, scales)
    _pieces, own = laid(source)
    genotypes_on_card, state = own.weighted(source, [own.covariates(covariates)] * most, weights)
    squares = np.empty((BASE, most))
    for here, found, _regressions in genotypes_on_card.squares(state):
        squares[own.members[here]] = found.get()
    del source, own, genotypes_on_card, state, found
    cupy.get_default_memory_pool().free_all_blocks()

    grid = np.linspace(-18.0, -2.0, NODES)
    density = np.exp(-0.5 * ((grid + 11.0) / 1.5) ** 2) + 0.03 * np.exp(-0.5 * (grid + 7.5) ** 2)
    log_density = np.log(density / density.sum())
    source = Source(cupy, codes, given.records, means, scales)
    classes = host.integers(0, CLASSES, given.records)
    name = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()
    print(f"# {name}; {people} people, {given.records} records, {given.fractions:.0%} of the codes no whole genotype, {NODES} nodes; the host holds {codes.nbytes / 1e9 / BASE * 1e6:.1f} GB and the card "
          f"{source.source.packed.nbytes / 1e9 / given.records * 1e6:.1f} GB a million records; prepared in {time.perf_counter() - began:.0f} s", file=sys.stderr, flush=True)
    print("card\trecords\ttraits\tbeside\tproducts\tcovariates\twhat\trepeat\tseconds\tobjective", flush=True)
    for beside, directly, arrays in itertools.product(given.beside, given.directly, given.covariates):
        wide_sweeps._BESIDE, card_sweep._DIRECTLY = beside, directly
        for traits in given.traits:
            products = "packed" if traits <= directly else "tile"

            def row(what: str, repeat: int, seconds: float, objective: str = "") -> None:
                print(f"{name}\t{given.records}\t{traits}\t{beside}\t{products}\t{arrays}\t{what}\t{repeat}\t{seconds:.4f}\t{objective}", flush=True)

            pieces, own = laid(source)
            zeros, some = np.zeros((given.records, traits)), slice(traits)
            # The models first: while they are built, two copies of their arrays are on the card, and the tables not yet.
            part = entering(
                own, pieces.turns, own.covariates(covariates), weights=weights[some], residuals=residuals[some], squares=squares[source.order][:, some], log_scale=zeros, mean=zeros, noise=np.ones(traits),
                log_density=np.broadcast_to(log_density, (traits, CLASSES, NODES)), grid=np.broadcast_to(grid, (traits, NODES)),
            )
            if arrays == "own":
                part = replace(part, covariates=[Covariates(cupy, own.on_card(covariates.T)) for _trait in range(traits)])
            kept = WideSweeps(own, classes, [part])
            del part
            cupy.get_default_memory_pool().free_all_blocks()
            started = time.perf_counter()
            own.seated(source, traits)
            stream.synchronize()
            row("load", 1, time.perf_counter() - started)

            def sweep(kept: WideSweeps) -> tuple[float, str]:
                started = time.perf_counter()
                left, totals = kept.sweep(source, np.ones(traits))[:2]
                return time.perf_counter() - started, f"{float((totals[:, 0] + 0.5 * (left + totals[:, 1])).sum()):.4f}"

            for repeat in range(1, given.sweeps + 1):
                row("sweep", repeat, *sweep(kept))
            spent: dict[str, float] = defaultdict(float)
            before = clocked(cupy, spent)
            seconds, objective = sweep(kept)
            for place, attribute, value in before:
                setattr(place, attribute, value)
            row("sweep, waited for", 1, seconds, objective)
            for what, own_seconds in sorted(spent.items(), key=lambda pair: -pair[1]):
                row(what, 1, own_seconds)
            row("everything else", 1, seconds - sum(spent.values()))
            shortened, rises = (int(values.sum()) for values in (own._sweeps.shortened, own._sweeps.rises))
            print(f"# {traits} traits, {beside} beside, {products}, {arrays} covariates: {shortened} shorter steps and {rises} refused in the last sweep; the pool holds {cupy.get_default_memory_pool().total_bytes() / 1e9:.1f} GB", file=sys.stderr, flush=True)
            del kept, own
            cupy.get_default_memory_pool().free_all_blocks()

    _pieces, own = laid(source)
    for traits in given.curvatures:
        products, arrays = "tile", "shared"
        asked = [(own, own.covariates(covariates), weights[trait % most], 1.0, host.random(given.records), rng.standard_normal((people, given.columns))) for trait in range(traits)]

        def step(asked: list[tuple]) -> float:
            started = time.perf_counter()
            made = card_back_and_there(source, asked).answers()
            stream.synchronize()
            seconds = time.perf_counter() - started
            assert all(bool(cupy.isfinite(image).all()) for image in made)
            return seconds

        for repeat in range(1, 4):
            row("curvature step", repeat, step(asked))
        spent = defaultdict(float)
        before = clocked(cupy, spent)
        seconds = step(asked)
        for place, attribute, value in before:
            setattr(place, attribute, value)
        row("curvature step, waited for", 1, seconds)
        for what, own_seconds in sorted(spent.items(), key=lambda pair: -pair[1]):
            row(f"curvature step, {what}", 1, own_seconds)
        del asked
        cupy.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    main()
