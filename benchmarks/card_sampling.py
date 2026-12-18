"""One read of the sampler for many traits on a card, and where its seconds go.

    uv run --extra gpu python -m benchmarks.card_sampling > sampling.tsv

People, genotypes and traits are those of ``benchmarks.card_sweeps``: every record is on the card, each a copy of one of ``BASE`` different ones. A row is the
seconds of one read of the genotypes, which draws every effect ``passes`` times, or, where the card is waited for after every launch, the seconds that one
kernel took in a read. ``to the card`` are the seconds until every record is packed and there. ``layouts`` are those that two layouts with other borders take after that, tables of
correlations and partners for trades included, waited for after every launch, with the kernels' own beside them as ``laying out``. ``size and noise`` are those between two reads. With several ``cards`` each has some of the people, and ``crossing`` are the seconds that a read spends on what they give
each other, the wait for the slowest included, and ``crossing, GB`` what comes to the first card in it. The traits have a yes/no trait's weights, or with ``--lacked`` they
are measured ones, each of which so large a share of the people lack, others for each. Each has tables of its own, made at the first
read of a layout and kept while the card has room, but where nobody lacks a measured one: those go by one for all."""
from __future__ import annotations

import argparse
import contextlib
import itertools
import sys
import time
from collections import defaultdict
from collections.abc import Iterator
from typing import Any

import numpy as np

from benchmarks.card_sweeps import CLASSES, Room, clocked, simulated
from sv_pgs import card_sampler, card_tables, effect_law
from sv_pgs.card_genotypes import Covariates, People
from sv_pgs.card_sampler import CardSampler, Prior, squares, two_layouts
from sv_pgs.card_shares import Share, Shares
from sv_pgs.compute_budget import _cupy, detect_compute_budget
from sv_pgs.memory_broker import memory_scope
from sv_pgs.packed_genotypes import PackedGenotypes
from sv_pgs.piece_sweeps import PIECE


def main() -> None:
    cupy, missing = _cupy()
    if cupy is None:
        raise SystemExit(missing)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--people", type=int, default=100_000)
    parser.add_argument("--records", type=int, nargs="+", default=[96 * PIECE, 976 * PIECE])
    parser.add_argument("--traits", type=int, nargs="+", default=[1, 100])
    parser.add_argument("--chains", type=int, default=1, help="of each trait")
    parser.add_argument("--beside", type=int, nargs="+", default=[1, 4], help="pieces from far apart that are drawn at once")
    parser.add_argument("--passes", type=int, nargs="+", default=[1, 10], help="inside a piece, for each read of the genotypes")
    parser.add_argument("--nodes", type=int, default=1 + effect_law.SPREAD.size, help="of the law, by default as many as a learned one has")
    parser.add_argument("--learning", action="store_true", help="with a chance to act for each record and trait, and the slopes in four numbers of the law")
    parser.add_argument("--lacked", type=float, help="the share of the people who lack a trait")
    parser.add_argument("--reads", type=int, default=4)
    parser.add_argument("--fractions", type=float, default=0.02)
    parser.add_argument("--cards", type=int, default=1, help="among which the people are shared")
    given = parser.parse_args()
    people = given.people
    made = simulated(cupy, people, max(given.traits), given.fractions)
    name = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()

    grid = np.linspace(-18.0, -2.0, given.nodes)
    density = np.exp(-0.5 * ((grid + 11.0) / 1.5) ** 2) + 0.03 * np.exp(-0.5 * (grid + 7.5) ** 2)
    print("card\tcards\trecords\ttraits\tchains\tbeside\tpasses\tlacked\twhat\trepeat\tseconds", flush=True)

    @contextlib.contextmanager
    def by_kernel() -> Iterator[dict[str, float]]:
        """The seconds of every kernel that is launched meanwhile."""
        spent: dict[str, float] = defaultdict(float)
        before = clocked(cupy, spent, card_sampler, card_tables)
        yield spent
        for place, attribute, value in before:
            setattr(place, attribute, value)

    weights = made.weights if given.lacked is None else (np.random.default_rng(4).random(made.weights.shape) >= given.lacked).astype(np.float32)

    def work(share: Share) -> None:
        for records in given.records:
            timed(share, records)

    def timed(share: Share, records: int) -> None:
        stream = cupy.cuda.get_current_stream()
        order, adjusting = np.arange(records) % made.codes.records, Covariates(cupy, share.placed(cupy, made.covariates.T))
        packed = PackedGenotypes(cupy, Room(), made.codes, order, np.array([0, records]), share.people)
        began, pieces = time.perf_counter(), packed.starts.size - 1
        for piece in range(pieces):
            packed.brought(piece, (piece + 1) % pieces)
        stream.synchronize()
        sent = time.perf_counter() - began
        means, scales, classes = made.means[order], made.scales[order], cupy.asarray(np.random.default_rng(3).integers(0, CLASSES, records), dtype=np.int32)
        for beside in given.beside:
            began = time.perf_counter()
            with by_kernel() if share.count == 1 else contextlib.nullcontext({}) as laying:
                layouts = two_layouts(
                    cupy, len(share.people), packed, means, scales, np.arange(records), np.ones(records), adjusting, max(given.traits) * given.chains, beside, share,
                )
                stream.synchronize()
            laid = time.perf_counter() - began
            for traits, passes in itertools.product(given.traits, given.passes):
                columns = traits * given.chains

                def row(what: str, repeat: int, seconds: float) -> None:
                    if share.number == 0:
                        print(f"{name}\t{share.count}\t{records}\t{traits}\t{given.chains}\t{beside}\t{passes}\t{given.lacked}\t{what}\t{repeat}\t{seconds:.4f}", flush=True)

                row("to the card", 1, sent)
                row("layouts", 1, laid)
                for what, own_seconds in sorted(laying.items(), key=lambda pair: -pair[1]):
                    row(f"laying out: {what}", 1, own_seconds)
                owner = np.repeat(np.arange(traits), given.chains)
                state = People(cupy, [adjusting] * traits, share.placed(cupy, weights[:traits]), share.placed(cupy, (np.sqrt(weights) * made.residuals)[owner]), owner, share)
                prior = Prior(
                    squares(cupy, layouts[0], state), cupy.zeros((records, traits), dtype=np.float32), classes, cupy.asarray(np.broadcast_to(density / density.sum(), (traits, CLASSES, given.nodes)), dtype=np.float32),
                    cupy.asarray(np.broadcast_to(np.exp(grid), (traits, given.nodes)), dtype=np.float32),
                    *((cupy.full((records, traits), 0.02, dtype=np.float32), cupy.asarray(np.tile(grid > -11.0, (traits, 1)), dtype=np.float32), *(2 * [cupy.ones((traits, 4, given.nodes), dtype=np.float32)]))
                      if given.learning else ()),
                )
                sampler = CardSampler(cupy, layouts, state, prior, cupy.zeros((records, columns), dtype=np.float32), names=np.column_stack([owner, np.tile(np.arange(given.chains), traits)]), sets=owner, passes=passes, seed=1, numbers=4 * given.learning)

                def read(sampler: CardSampler) -> float:
                    started = time.perf_counter()
                    sampler.read(np.ones(columns))
                    stream.synchronize()
                    return time.perf_counter() - started

                for number in range(given.reads):
                    row("read", number + 1, read(sampler))
                began, targets = time.perf_counter(), state.residuals[cupy.arange(0, columns, given.chains)]
                sampler.measured(targets)
                sampler.resize(np.full(columns, 1.01), targets)
                stream.synchronize()
                row("size and noise", 1, time.perf_counter() - began)
                if share.count == 1:
                    with by_kernel() as spent:
                        seconds = read(sampler)
                else:
                    spent, cross = defaultdict(float), share.swap

                    def crossing(values: list[Any]) -> list[Any]:
                        stream.synchronize()
                        started = time.perf_counter()
                        came = cross(values)
                        spent["crossing"] += time.perf_counter() - started
                        spent["crossing, GB"] += sum(own.nbytes for number, own in enumerate(came) if number != share.number and own is not None) / 1e9
                        return came

                    share.swap = crossing
                    seconds = read(sampler)
                    share.swap = cross
                row("read, waited for", 1, seconds)
                for what, own_seconds in sorted(spent.items(), key=lambda pair: -pair[1]):
                    row(what, 1, own_seconds)
                assert bool(cupy.isfinite(sampler.sums).all()), "a law is not finite"
                print(f"# {records} records, {columns} columns, {beside} beside: the pool holds {cupy.get_default_memory_pool().total_bytes() / 1e9:.1f} GB", file=sys.stderr, flush=True)
                del state, prior, sampler
                cupy.get_default_memory_pool().free_all_blocks()
            del layouts
            cupy.get_default_memory_pool().free_all_blocks()

    with memory_scope(detect_compute_budget()):
        Shares(cupy, range(given.cards), people).run(work)


if __name__ == "__main__":
    main()
