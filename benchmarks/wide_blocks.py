"""How many passes over the genotypes a mean-field fit of yes/no traits needs, by the width of a block and by whose Gram corrects inside it.

    uv run --with msprime==1.4.5 python -m benchmarks.wide_blocks WORK > passes.tsv
    uv run --with msprime==1.4.5 python -m benchmarks.wide_blocks WORK --orders 8 > orders.tsv
    uv run --with msprime==1.4.5 python -m benchmarks.wide_blocks WORK --orders 3 --together > together.tsv
    uv run --with msprime==1.4.5 python -m benchmarks.wide_blocks WORK --orders 3 --few > few.tsv

A pass goes through the records in blocks. A block starts from exact products x'W e, updates its members in order for some rounds, each step
corrected by a Gram, and then moves e by the true genotypes. So the Gram has no part where every step is zero. ``own`` is each trait's X'WX;
``common`` is the genotypes' correlation without weights, one for all traits, scaled by each trait's exact x'Wx. The noise, the prior and the
weights are held: this is the inner problem of a fit. With ``together``, that many blocks from places far apart
step from the same e, each with its own Gram, before e moves once for all of them; where the true curvature is above the foreseen one, a trait's step
gets the length that is sure not to raise its objective (``shorter`` counts them). ``reference`` is the first method; the last, panels of 32 with their own Gram, is the package's.
Per block the exact change of the objective is known at no cost; ``rises`` counts the blocks that raised it. A fit has several solutions, and the
order of the records decides which one it reaches: with ``--orders`` the methods of ``ORDERED`` run over the same random orders (of the blocks, and
of the records in each), and ``test_r2`` is the squared correlation of each solution's scores with the genetic values of new people.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numba
import numpy as np

from benchmarks.simulate import CODES_PER_ALLELE, Size, simulate
from benchmarks.summarize import table_text
from sv_pgs.mean_field import law_moments, node_terms

SIZE = Size(training=20_000, test=1_000, records=20_000, chromosomes=1, megabases=7.0, causal=200, heritability=0.3)
CASES = (0.5, 0.1, 0.02, 0.005)
MANY, FEW = replace(SIZE, training=60_000), (0.01, 0.003, 0.001)
"""Diseases with few cases among more people: their weights leave few people that count, so blocks far apart correlate more by chance."""
ANCESTRY = (0.2, 1.5)
"""The standard deviation of the covariates' part of the liability: mild, and so strong that the weights follow ancestry and age."""
NODES = 138
METHODS = (
    (1_024, "common", 4, 1), (1_024, "common", 1, 1), (1_024, "common", 4, 8), (4_096, "common", 4, 1), (4_096, "common", 4, 32), (1_024, "own", 4, 1), (4_096, "common", 16, 1),
    (256, "common", 1, 1), (32, "own", 1, 1),
)
"""The records of a block, whose Gram, the rounds in a block, and how many members of it step at once, each from its own stretch."""
ORDERED = ((1_024, "common", 1, 1), (1_024, "common", 1, 8), (1_024, "common", 4, 1), (1_024, "common", 4, 8))
FAR = ((1_024, "common", 4, 1, 1), (1_024, "common", 4, 1, 2), (1_024, "common", 4, 1, 4), (1_024, "common", 4, 1, 8), (1_024, "common", 1, 1, 1), (1_024, "common", 1, 1, 4))
"""The same, and how many blocks from places far apart step before e moves."""
FAR_FEW = ((1_024, "common", 1, 1, 1), (1_024, "common", 1, 1, 2), (1_024, "common", 1, 1, 4))
MOST = 400
SETTLED = 3e-6
"""The change of the fitted values in a pass, as a share of them, that ends a run."""
NEAR = (1e-2, 1e-3, 1e-4)
COLUMNS = ("order", "cases", "covariates", "weights_cv", "block", "gram", "rounds", "beside", "together", "passes", "objective", "test_r2", *(f"passes_to_{near:g}" for near in NEAR), "objective_above_reference", "apart_from_reference", "rises", "shorter", "largest_curvature_ratio", "seconds")


def cohort(size: Size, work: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Standardized genotypes [record, person] in float32, covariates with a constant, and the genetic value; then new people's genotypes, on the
    same scale, and their genetic value."""
    simulate(size, 1, work)
    people = np.load(work / "people.npz")
    training = people["training"]
    codes = np.load(work / "codes.npy", mmap_mode="r")
    genotypes, fresh = np.empty((size.records, size.training), dtype=np.float32), np.empty((size.records, size.test), dtype=np.float32)
    for start in range(0, size.records, 1_000):
        rows = codes[start : start + 1_000].astype(np.float32) / CODES_PER_ALLELE
        rows -= rows[:, training].mean(axis=1, keepdims=True)
        rows /= np.maximum(rows[:, training].std(axis=1, keepdims=True), 1e-6)
        genotypes[start : start + 1_000], fresh[start : start + 1_000] = rows[:, training], rows[:, ~training]
    covariates = np.column_stack([np.ones(genotypes.shape[1]), people["covariates"][training]])
    genetic = np.load(work / "traits.npz")["genetic"]
    return genotypes, covariates, genetic[training], fresh, genetic[~training]


def traits(covariates: np.ndarray, genetic: np.ndarray, shares: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """Each trait's weights and working residual [trait, person] at the logistic fit of the covariates and the genetic value."""
    rng, names, weights, residuals = np.random.default_rng(3), [], [], []
    for spread in ANCESTRY:
        for share in shares:
            pull = covariates[:, 1:] @ rng.normal(size=covariates.shape[1] - 1)
            liability = genetic + spread * (pull - pull.mean()) / pull.std() + np.sqrt(1.0 - SIZE.heritability) * rng.normal(size=genetic.size)
            label = (liability > np.quantile(liability, 1.0 - share)).astype(float)
            design = np.column_stack([covariates, genetic])
            effect = np.zeros(design.shape[1])
            effect[0] = np.log(share / (1.0 - share))
            for _step in range(50):
                chance = 1.0 / (1.0 + np.exp(-design @ effect))
                weight = np.maximum(chance * (1.0 - chance), 1e-10)
                move = np.linalg.solve(design.T @ (design * weight[:, None]), design.T @ (label - chance))
                effect += move * min(1.0, 2.0 / np.abs(move).max())
            weights.append(weight)
            residuals.append(design[:, -1] * effect[-1] + (label - chance) / weight)
            names.append((share, spread))
    return np.array(weights), np.array(residuals), names


@numba.njit(parallel=True, cache=True)
def block_laws(products, root, gram, own, rounds, beside, base, conditional, mean, variance, divergence, shift, steps, foreseen):
    """Each trait's members in order, ``rounds`` times: ``products`` = x'We, ``root`` = sqrt(x'Wx), and gram[trait or 0] the correlation. The
    block is cut in ``beside`` stretches, and the members at one place of all of them step before any sees the others' steps."""
    for task in numba.prange(products.shape[0]):
        trait = np.int64(task)
        width = products.shape[1]
        stretch = -(-width // beside)
        left, weights, moved, now = np.empty(width), np.empty(base.shape[2]), np.zeros(width), np.empty(beside)
        table = gram[trait if own else 0]
        for member in range(width):
            left[member] = products[trait, member] / root[trait, member]
        for _round in range(rounds):
            for place in range(stretch):
                for number, member in enumerate(range(place, width, stretch)):
                    scale = root[trait, member]
                    h = scale * (left[member] + scale * mean[trait, member])
                    log_normalizer, m, v, _third, _fourth = law_moments(h, base[member, trait], conditional[member, trait], weights)
                    now[number] = scale * (m - mean[trait, member])
                    mean[trait, member], variance[trait, member], shift[trait, member] = m, v, h
                    divergence[trait, member] = h * m - 0.5 * scale * scale * (m * m + v) - log_normalizer
                    moved[member] += now[number]
                for number, member in enumerate(range(place, width, stretch)):
                    for other in range(width):
                        left[other] -= table[member, other] * now[number]
        total = 0.0
        for member in range(width):
            steps[trait, member] = moved[member] / root[trait, member]
            total += moved[member] * (products[trait, member] / root[trait, member] - left[member])
        foreseen[trait] = total


@numba.njit(parallel=True, cache=True)
def laws_at(shift, root, base, conditional, traits, mean, variance, divergence):
    """The laws of ``traits`` at ``shift``."""
    for place in numba.prange(traits.size):
        trait, weights = traits[place], np.empty(base.shape[2])
        for member in range(shift.shape[1]):
            h, scale = shift[trait, member], root[trait, member]
            log_normalizer, m, v, _third, _fourth = law_moments(h, base[member, trait], conditional[member, trait], weights)
            mean[trait, member], variance[trait, member] = m, v
            divergence[trait, member] = h * m - 0.5 * scale * scale * (m * m + v) - log_normalizer


class Problem:
    def __init__(self, genotypes: np.ndarray, covariates: np.ndarray, weights: np.ndarray, residuals: np.ndarray) -> None:
        self.genotypes, self.weights = genotypes, weights
        self.bases = []
        for weight in weights:
            design = covariates * np.sqrt(weight)[:, None]
            self.bases.append(np.linalg.qr(design)[0])
        self.start = self.projected(residuals)
        records = genotypes.shape[0]
        self.squares = np.empty((weights.shape[0], records))
        plain = np.linalg.qr(covariates)[0].astype(np.float32)
        self.plain = plain
        for first in range(0, records, 1_024):
            rows = genotypes[first : first + 1_024]
            for trait, weight in enumerate(weights):
                scaled = rows * np.sqrt(weight).astype(np.float32)
                cross = scaled @ self.bases[trait].astype(np.float32)
                self.squares[trait, first : first + 1_024] = np.einsum("ij,ij->i", scaled, scaled, dtype=np.float64) - np.einsum("ij,ij->i", cross, cross, dtype=np.float64)
        self.root = np.sqrt(np.maximum(self.squares, 1e-12))
        # Few large effects, and many so small that they hardly count.
        grid = np.linspace(-16.0, -2.0, NODES)[None]
        large = np.log(SIZE.heritability / SIZE.causal)
        density = np.exp(-0.5 * ((grid + 13.0) / 1.0) ** 2) + 0.01 * np.exp(-0.5 * ((grid - large) / 1.0) ** 2)
        log_density = np.log(density / density.sum())
        self.base, self.conditional = (np.empty((records, weights.shape[0], NODES)) for _ in range(2))
        rows, zeros = np.zeros(records, dtype=np.int64), np.zeros(records)
        for trait in range(weights.shape[0]):
            base, conditional = np.empty((records, NODES)), np.empty((records, NODES))
            node_terms(zeros, grid, self.squares[trait], rows, log_density, base, conditional)
            self.base[:, trait], self.conditional[:, trait] = base, conditional

    def projected(self, residuals: np.ndarray) -> np.ndarray:
        """W^1/2 e without the covariates' part, for e [trait, person] given unweighted."""
        scaled = residuals * np.sqrt(self.weights)
        return np.array([row - basis @ (basis.T @ row) for row, basis in zip(scaled, self.bases)])

    def reorder(self, order: np.ndarray) -> None:
        """The records in another order."""
        self.genotypes, self.squares, self.root = self.genotypes[order], self.squares[:, order], self.root[:, order]
        self.base, self.conditional = self.base[order], self.conditional[order]

    def gram(self, first: int, last: int, kind: str) -> np.ndarray:
        """The correlation of the block's members, each trait's or the common one, without the covariates' part."""
        rows, found = self.genotypes[first:last], []
        for weight, basis in zip(self.weights, self.bases) if kind == "own" else ((None, self.plain),):
            scaled = rows if weight is None else rows * np.sqrt(weight).astype(np.float32)
            cross = scaled @ basis.astype(np.float32)
            made = scaled @ scaled.T - cross @ cross.T
            size = np.sqrt(np.maximum(np.diag(made), 1e-12))
            made /= size[:, None] * size[None, :]
            np.fill_diagonal(made, 1.0)
            found.append(made)
        return np.array(found)

    def run(self, block: int, kind: str, rounds: int, beside: int, together: int = 1) -> dict[str, np.ndarray]:
        """Passes until the fitted values rest. The residual is kept in float64 and holds W^1/2 e."""
        count, records = self.weights.shape[0], self.genotypes.shape[0]
        roots = np.sqrt(self.weights)
        mean, variance, divergence, shift = (np.zeros((count, records)) for _ in range(4))
        residual, rises, shorter, ratio, fitted, objective = self.start.copy(), np.zeros(count, dtype=int), np.zeros(count, dtype=int), np.zeros(count), [], []
        bounds = [(first, min(first + block, records)) for first in range(0, records, block)]
        grams = [self.gram(first, last, kind) for first, last in bounds]
        apart = -(-len(bounds) // together)
        started = time.perf_counter()

        def moved(steps: np.ndarray, rows: np.ndarray) -> np.ndarray:
            move = (steps.astype(np.float32) @ rows) * roots
            for trait, basis in enumerate(self.bases):
                move[trait] -= basis @ (basis.T @ move[trait])
            return move

        for sweep in range(MOST):
            before = residual.copy()
            for group in range(apart):
                numbers = range(group, len(bounds), apart)
                here = np.concatenate([np.arange(*bounds[number]) for number in numbers])
                rows = self.genotypes[here] if together > 1 else self.genotypes[slice(*bounds[group])]
                products, squares = ((residual * roots).astype(np.float32) @ rows.T).astype(np.float64), self.squares[:, here]
                old = divergence[:, here] + 0.5 * squares * variance[:, here]
                m, v, kl, h = (values[:, here].copy() for values in (mean, variance, divergence, shift))
                steps, foreseen, start = np.empty((count, here.size)), np.zeros(count), 0
                for number in numbers:
                    first, last = bounds[number]
                    part, own = slice(start, start + last - first), np.empty(count)
                    laws = [np.ascontiguousarray(values[:, part]) for values in (m, v, kl, h, steps)]
                    block_laws(
                        np.ascontiguousarray(products[:, part]), np.ascontiguousarray(self.root[:, first:last]), grams[number], kind == "own", rounds, beside,
                        self.base[first:last], self.conditional[first:last], *laws, own,
                    )
                    for values, new in zip((m, v, kl, h, steps), laws):
                        values[:, part] = new
                    foreseen += own
                    start += last - first
                move = moved(steps, rows)
                exact = np.einsum("ij,ij->i", move, move)
                gain = -np.einsum("ij,ij->i", steps, products) + (kl + 0.5 * squares * v - old).sum(axis=1)
                if sweep:
                    ratio = np.maximum(ratio, np.where(foreseen > 1e-8, exact / np.maximum(foreseen, 1e-300), 0.0))
                    room, excess = -2.0 * gain - np.einsum("ij,ij->i", squares, steps**2), exact - foreseen
                    short = np.flatnonzero(excess > 1e-6 * exact + 1e-9)
                    if short.size:
                        length = np.where(room[short] > 0.0, room[short] / np.maximum(room[short] + excess[short], 1e-300), 0.0)
                        h[short] = shift[np.ix_(short, here)] + length[:, None] * (h[short] - shift[np.ix_(short, here)])
                        laws_at(h, np.ascontiguousarray(self.root[:, here]), self.base[here], self.conditional[here], short, m, v, kl)
                        steps[short] = m[short] - mean[np.ix_(short, here)]
                        shorter[short] += 1
                        move = moved(steps, rows)
                        exact = np.einsum("ij,ij->i", move, move)
                        gain = -np.einsum("ij,ij->i", steps, products) + (kl + 0.5 * squares * v - old).sum(axis=1)
                    rises += gain + 0.5 * exact > 1e-6 * exact + 1e-9
                for values, new in ((mean, m), (variance, v), (divergence, kl), (shift, h)):
                    values[:, here] = new
                residual -= move
            fitted.append((self.start - residual).astype(np.float32))
            objective.append(0.5 * (residual**2).sum(axis=1) + (divergence + 0.5 * self.squares * variance).sum(axis=1))
            size = np.linalg.norm(fitted[-1], axis=1)
            if not np.isfinite(size).all() or (np.linalg.norm(residual - before, axis=1) <= SETTLED * size).all():
                break
        return {
            "mean": mean, "fitted": np.array(fitted), "objective": np.array(objective), "rises": rises, "shorter": shorter, "ratio": ratio,
            "seconds": np.full(count, time.perf_counter() - started),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work", type=Path)
    parser.add_argument("--orders", type=int, default=0, help="random orders for the methods of ORDERED, instead of every method once")
    parser.add_argument("--together", action="store_true", help="the methods of FAR over the random orders")
    parser.add_argument("--few", action="store_true", help="the methods of FAR_FEW, for diseases with few cases among 60,000 people")
    given = parser.parse_args()
    genotypes, covariates, genetic, fresh, truth = cohort(MANY if given.few else SIZE, given.work)
    weights, residuals, names = traits(covariates, genetic, FEW if given.few else CASES)
    far = FAR_FEW if given.few else FAR if given.together else ()
    problem = Problem(genotypes, covariates, weights, residuals)
    print("\t".join(COLUMNS), flush=True)
    placed, rng = np.arange(SIZE.records), np.random.default_rng(7)
    for order in range(max(given.orders, 1)):
        if given.orders:
            blocks = [rng.permutation(np.arange(first, min(first + 1_024, SIZE.records))) for first in range(0, SIZE.records, 1_024)]
            # The short last block stays last, so that every block still holds neighbours; blocks that step together have to stay far apart.
            wanted = np.concatenate(blocks if far else [blocks[number] for number in (*rng.permutation(len(blocks) - 1), len(blocks) - 1)])
            back = np.empty_like(placed)
            back[placed] = np.arange(placed.size)
            problem.reorder(back[wanted])
            placed = wanted
        reference = None
        for method in far or (ORDERED if given.orders else METHODS):
            block, kind, rounds, beside, *_ = method
            found = problem.run(*method)
            reference = reference or found
            scores, rows = found["mean"] @ fresh[placed], []
            for trait, (share, spread) in enumerate(names):
                path, last = found["fitted"][:, trait], reference["fitted"][-1, trait]
                away = np.linalg.norm(path - path[-1], axis=1) / np.linalg.norm(path[-1])
                rows.append({
                    "order": order, "cases": share, "covariates": spread, "weights_cv": weights[trait].std() / weights[trait].mean(), "block": block, "gram": kind,
                    "rounds": rounds, "beside": beside, "together": method[4] if len(method) > 4 else 1, "passes": len(path), "objective": f"{found['objective'][-1, trait]:.3f}",
                    "test_r2": float(np.corrcoef(scores[trait], truth)[0, 1] ** 2), **{f"passes_to_{near:g}": int(np.argmax(away <= near)) + 1 for near in NEAR},
                    "objective_above_reference": found["objective"][-1, trait] - reference["objective"][-1, trait],
                    "apart_from_reference": np.linalg.norm(path[-1] - last) / np.linalg.norm(last), "rises": int(found["rises"][trait]), "shorter": int(found["shorter"][trait]),
                    "largest_curvature_ratio": found["ratio"][trait], "seconds": found["seconds"][trait],
                })
            print("\n".join(table_text(COLUMNS, rows).splitlines()[1:]), flush=True)
            print(f"order {order}, {method}: {len(found['fitted'])} passes in {found['seconds'][0]:.0f} s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
