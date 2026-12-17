"""The solve of a curvature over the people on a card (``band_solve.inverse_form``), as a fit of many people and records asks for it.

    uv run --extra gpu python -m benchmarks.card_curvature > curvature.tsv

The people and genotypes are ``card_sweeps``', with ``--different`` records that differ. A trait is a quantitative one or a disease of half, a tenth or a
fiftieth of the people. Its records' effects are drawn from a mixture prior of heritability one half, and each record has the posterior that its own shift
gives it, as if no other were near. The columns are those that ``mean_field_curvature`` asks for there: the directions of the prior's coefficients that
move the records most, and the noise's. So the sizes are those of a fit, while the state isn't one that a fit has reached.

A row is one trait's solve: the records that their data tell more of than the prior does, the products back and there, the error it found, its seconds and those
in the products, and the most memory on the card beside the genotypes and what the sweeps keep there."""
from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Iterator
from typing import Any, NamedTuple

import numpy as np

from benchmarks.card_sweeps import BLOCK, CLASSES, COVARIATES, NODES, Source, genotypes
from sv_pgs import wide_sweeps
from sv_pgs.band_solve import RANK, inverse_form, strong_records
from sv_pgs.compute_budget import _cupy, detect_compute_budget
from sv_pgs.dual_solve import one_read
from sv_pgs.memory_broker import memory_scope
from sv_pgs.piece_sweeps import PIECE, Pieces
from sv_pgs.shared_codes import SharedCodes

HERITABILITY = 0.5
CASES = None, 0.5, 0.1, 0.02
"""The share of cases of one trait after another, None for a quantitative one."""
ASKED = 1.0 / 128.0 / (CLASSES * NODES)
"""The error that a fit asks for: its tolerance in nats over the prior's coefficients."""


class Trait(NamedTuple):
    """R = diag(``precision``) + X'WX / ``noise`` with the diagonal ``omega`` of its second part, and the columns ``right`` T [record][column] of T'R^-1 T."""

    cases: float | None
    weights: np.ndarray
    noise: float
    right: np.ndarray
    precision: np.ndarray
    omega: np.ndarray


def cohort(cupy: Any, broker: Any, people: int, records: int, different: int, fractions: float) -> Source:
    """The records on the card as far as the ledger has room for them."""
    rng, codes, means, scales = cupy.random.default_rng(2), SharedCodes(different, people), np.empty(different), np.empty(different)
    for first in range(0, different, BLOCK):
        made = genotypes(cupy, rng, people, fractions)
        for start in range(0, BLOCK, PIECE):
            part, here = made[start : start + PIECE].astype(cupy.float32), slice(first + start, first + start + PIECE)
            means[here], scales[here] = part.mean(axis=1, dtype=np.float64).get(), part.std(axis=1, dtype=np.float64).get()
        codes.put(first, (made.view(cupy.uint8) + cupy.uint8(127)).get(), np.arange(people))
    source = Source(cupy, codes, records, means, scales, broker)
    source.variant_count = records
    return source


def state(rng: np.random.Generator, omega: np.ndarray, classes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """T and t of a trait whose records have x'Wx / sigma^2 = ``omega``."""
    records, grid = omega.size, np.linspace(-18.0, -2.0, NODES)
    density = np.exp(-0.5 * ((grid + 11.0 - 0.3 * (np.arange(CLASSES)[:, None] - CLASSES // 2)) / 1.5) ** 2) + 0.03 * np.exp(-0.5 * (grid + 7.5) ** 2)
    density /= density.sum(axis=1, keepdims=True)
    variance = np.exp(grid)
    variance *= HERITABILITY / (records * float(np.mean(density @ variance)))
    moves, inverse, precision, right = np.empty((records, NODES)), np.empty(records), np.empty(records), np.empty((records, RANK + 1))
    products = np.zeros((CLASSES, NODES, NODES))
    for start in range(0, records, BLOCK):
        here = slice(start, start + BLOCK)
        kind, own = classes[here], omega[here, None]
        drawn = np.minimum((rng.random(kind.size)[:, None] > np.cumsum(density, axis=1)[kind]).sum(axis=1), NODES - 1)
        shift = np.sqrt(own[:, 0] + own[:, 0] ** 2 * variance[drawn]) * rng.standard_normal(kind.size)
        spread = variance / (1.0 + own * variance)
        level = np.log(density)[kind] - 0.5 * np.log1p(own * variance) + 0.5 * shift[:, None] ** 2 * spread
        share = np.exp(level - level.max(axis=1, keepdims=True))
        share /= share.sum(axis=1, keepdims=True)
        means = shift[:, None] * spread
        mean = np.sum(share * means, axis=1)
        inverse[here] = 1.0 / np.sum(share * (spread + (means - mean[:, None]) ** 2), axis=1)
        precision[here] = inverse[here] - own[:, 0]
        moves[here] = share * (means - mean[:, None])
        right[here, RANK] = shift - own[:, 0] * mean
        for number in range(CLASSES):
            rows = moves[here][kind == number] * np.sqrt(inverse[here][kind == number])[:, None]
            products[number] += rows.T @ rows
    values, axes = np.linalg.eigh(products)
    numbers, places = np.divmod(np.argsort(values, axis=None)[: -RANK - 1 : -1], NODES)
    right[:, :RANK] = 0.0
    for number in range(CLASSES):
        rows, columns = np.flatnonzero(classes == number), np.flatnonzero(numbers == number)
        right[np.ix_(rows, columns)] = (moves[rows] @ axes[number][:, places[columns]]) * inverse[rows, None]
    return right, precision


def traits(source: Source, codes: Any, covariates: np.ndarray, count: int) -> Iterator[Trait]:
    host = np.random.default_rng(1)
    classes = host.integers(0, CLASSES, source.variant_count)
    for number in range(count):
        cases, weights, noise = CASES[number % len(CASES)], np.ones(covariates.shape[0]), 1.0 - HERITABILITY
        if cases is not None:
            chance = 1.0 / (1.0 + np.exp(-(np.log(cases / (1.0 - cases)) + 0.5 * covariates[:, 1])))
            weights, noise = chance * (1.0 - chance), 1.0
        factor = np.linalg.inv(np.linalg.cholesky(covariates.T @ (weights[:, None] * covariates))).T
        omega = answered(source, wide_sweeps.card_squares, codes, weights, factor)[0] / noise
        yield Trait(cases, weights, noise, *state(host, omega, classes), omega)


def answered(source: Source, work: Any, *request: Any) -> Any:
    found = one_read(source, [(work, [request])])[0]
    if isinstance(found, Exception):
        raise found
    return found[0]


def most_of(cupy: Any) -> Any:
    """What notes the most bytes that arrays on the card have together while it is entered, in ``most``."""
    pool = cupy.get_default_memory_pool()

    class Most(cupy.cuda.MemoryHook):
        name, most = "most", 0

        def malloc_postprocess(self, **_given: Any) -> None:
            self.most = max(self.most, pool.used_bytes())

    return Most()


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--people", type=int, default=100_000)
    parser.add_argument("--records", type=int, default=976 * PIECE)
    parser.add_argument("--different", type=int, default=16 * BLOCK)
    parser.add_argument("--fractions", type=float, default=0.02)
    parser.add_argument("--traits", type=int, default=8)
    parser.add_argument("--asked", type=float, default=ASKED)
    return parser.parse_args()


def prepared(cupy: Any, broker: Any, given: argparse.Namespace) -> tuple[Source, Any, np.ndarray]:
    """The source, its codes with their genotypes on the card, and the covariates."""
    began, host = time.perf_counter(), np.random.default_rng(3)
    source = cohort(cupy, broker, given.people, given.records, given.different, given.fractions)
    covariates = np.column_stack([np.ones(given.people), host.normal(size=(given.people, COVARIATES - 1))])
    codes = wide_sweeps.CardCodes(cupy, Pieces([np.arange(*bound) for bound in source.bounds]), np.arange(given.records), np.ones(given.records), covariates)
    codes.weighted(source, np.ones((1, given.people)))
    print(f"# {cupy.cuda.runtime.getDeviceProperties(0)['name'].decode()}; {given.people} people, {given.records} records, {given.different} of them different, "
          f"asked for {given.asked:.1e}; prepared in {time.perf_counter() - began:.0f} s", file=sys.stderr, flush=True)
    return source, codes, covariates


def main() -> None:
    cupy, missing = _cupy()
    if cupy is None:
        raise SystemExit(missing)
    given = arguments()
    with memory_scope(detect_compute_budget()) as broker:
        source, codes, covariates = prepared(cupy, broker, given)
        pool, spent = cupy.get_default_memory_pool(), [0.0]

        def solved(trait: Trait, tolerance: float) -> Any:
            def asked(work: Any, *request: Any) -> Any:
                began = time.perf_counter()
                image = answered(source, work, codes, trait.weights, trait.noise, *request)
                cupy.cuda.get_current_stream().synchronize()
                spent[0] += time.perf_counter() - began
                return image

            return inverse_form(
                lambda *parts: asked(wide_sweeps.card_columns, trait.right, *parts), lambda weights, people: asked(wide_sweeps.card_back_and_there, weights, people),
                trait.right, trait.precision, trait.omega, tolerance, cupy, wide_sweeps.WHOLE,
            )

        print("cases\tcolumns\tstrong\tproducts\terror\tseconds\tproducts_seconds\tgigabytes", flush=True)
        for number, trait in enumerate(traits(source, codes, covariates, given.traits)):
            if not number:
                solved(trait, 1.0)  # the kernels are compiled in this one
            pool.free_all_blocks()
            before, began, spent[0] = pool.used_bytes(), time.perf_counter(), 0.0
            with most_of(cupy) as held:
                found = solved(trait, given.asked)
            print(f"{trait.cases or 'quantitative'}\t{trait.right.shape[1]}\t{strong_records(trait.precision, trait.omega).size}\t{found.products}\t{found.error:.2e}\t"
                  f"{time.perf_counter() - began:.2f}\t{spent[0]:.2f}\t{(held.most - before) / 1e9:.2f}", flush=True)


if __name__ == "__main__":
    main()
