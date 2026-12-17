"""What does a score lose if most of the genome gets one variance for every effect, and only the rest the full prior?

    uv run python -m benchmarks.quiet_ceiling COHORT TRAITS STATE --people N

COHORT is a folder of ``benchmarks.simulate``, TRAITS a file with ``quantitative`` and ``genetic`` for its people, STATE the pickled place of a fit's
search (its ``mean`` and ``noise``). Nothing is fitted anew but linear systems: g, the posterior mean where every effect has the variance h2 / records,
and for a share q of quiet cells of 256 neighbouring records the same for those alone, given the fit's effects in the others.

Cells are ranked in two ways: by what the first stage knows, the largest z^2 of a record in the cell (``z``), and by how far the fit moved from g
there, |X_b (m_b - g_b)|^2 (``moved``), which a rule can't know beforehand and no rule can beat by much. A row holds the r^2 with the genetic value of
the people held out, and the distance from the fit's own score in its standard deviations, where the quiet cells

``dropped``  have no effects at all,
``left``     keep g,
``linear``   are solved again with one variance, given the fit's effects in the other cells.

AVERAGE rows are the control: the plain average of the fit's score and g's, for all cells alike. The one variance is h2 / records with the h2 given, or
without one with what the fit itself finds, 1 - noise / variance of the trait.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CELL = 256
SPAN = 2 * CELL
SHARES = (0.5, 0.75, 0.9, 0.95, 0.98, 1.0)
SMALL = 1e-3


class Genotypes:
    """The standardized columns of the training people, less their covariates, and the same columns of the people held out."""

    def __init__(self, codes: np.ndarray, training: np.ndarray, test: np.ndarray, side: np.ndarray, threads: int) -> None:
        self.pool, self.size = ThreadPoolExecutor(threads), training.size
        people = np.concatenate([training, test])

        def read(start: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            part = codes[start : start + SPAN][:, people]
            known = part[:, : self.size].astype(np.float32)
            return part, known.mean(axis=1, dtype=np.float64), known.std(axis=1, dtype=np.float64)

        parts = list(self.pool.map(read, range(0, codes.shape[0], SPAN)))
        spread = np.concatenate([part[2] for part in parts])
        self.rows = np.flatnonzero(spread > 0)
        self.held = np.concatenate([part[0][part[2] > 0] for part in parts])
        self.mean, self.spread = np.concatenate([part[1] for part in parts])[self.rows].astype(np.float32), spread[self.rows].astype(np.float32)
        left, sizes, _right = np.linalg.svd(np.column_stack([np.ones(self.size), side[training]]), full_matrices=False)
        self.basis = left[:, sizes > 1e-8 * sizes[0]]
        self.starts = range(0, self.rows.size, SPAN)

    def part(self, start: int, held_out: bool = False) -> np.ndarray:
        rows = slice(start, start + SPAN)
        part = (self.held[rows, self.size :] if held_out else self.held[rows, : self.size]).astype(np.float32)
        part -= self.mean[rows, None]
        part /= self.spread[rows, None]
        return part

    def clean(self, values: np.ndarray) -> np.ndarray:
        return values - self.basis @ (self.basis.T @ values)

    def times(self, effects: np.ndarray, held_out: bool = False) -> np.ndarray:
        single = effects.astype(np.float32)
        total = np.zeros((self.held.shape[1] - self.size if held_out else self.size, effects.shape[1]))
        for image in self.pool.map(lambda start: self.part(start, held_out).T @ single[start : start + SPAN], self.starts):
            total += image
        return total if held_out else self.clean(total)

    def back(self, values: np.ndarray) -> np.ndarray:
        single = self.clean(values).astype(np.float32)
        return np.concatenate(list(self.pool.map(lambda start: self.part(start) @ single, self.starts))).astype(np.float64)

    def lengths(self, effects: np.ndarray) -> np.ndarray:
        """|X_b e_b|^2 for each cell b."""
        def of(start: int) -> list[float]:
            part, single = self.part(start), effects[start : start + SPAN].astype(np.float32)
            return [float(np.sum(self.clean((part[at : at + CELL].T @ single[at : at + CELL]).astype(np.float64)) ** 2)) for at in range(0, part.shape[0], CELL)]

        return np.array([length for lengths in self.pool.map(of, self.starts) for length in lengths])


def one_variance(genotypes: Genotypes, right: np.ndarray, open_: np.ndarray, ratio: np.ndarray) -> tuple[np.ndarray, int]:
    """For each column c the posterior mean of the records ``open_[:, c]``, the others held at 0: (X'X + ratio_c) g = right_c, by conjugate gradients
    until the error estimate is ``SMALL`` of its start."""
    right = right * open_
    diagonal = genotypes.size + ratio
    answer, residual = np.zeros_like(right), right.copy()
    direction = residual / diagonal
    square = np.sum(residual * direction, axis=0)
    first = np.where(square > 0, square, 1.0)
    for step in range(1, 200):
        image = (genotypes.back(genotypes.times(direction)) + ratio * direction) * open_
        length = square / np.where(square > 0, np.sum(direction * image, axis=0), 1.0)
        answer += length * direction
        residual -= length * image
        following = np.sum(residual * residual, axis=0) / diagonal
        if np.all(following <= SMALL**2 * first):
            return answer, step
        direction = residual / diagonal + following / np.where(square > 0, square, 1.0) * direction
        square = following
    raise ArithmeticError("the linear system did not settle")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("traits", type=Path)
    parser.add_argument("state", type=Path)
    parser.add_argument("--people", type=int, required=True)
    parser.add_argument("--heritability", type=float)
    parser.add_argument("--threads", type=int, default=15)
    given = parser.parse_args()
    begun = time.time()
    people, traits = np.load(given.cohort / "people.npz"), np.load(given.traits)
    training, test = np.flatnonzero(people["training"])[: given.people], np.flatnonzero(~people["training"])
    state = pickle.loads(given.state.read_bytes())
    fitted = np.asarray(state["mean"], dtype=np.float64).reshape(-1)
    genotypes = Genotypes(np.load(given.cohort / "codes.npy", mmap_mode="r"), training, test, people["covariates"], given.threads)
    count = genotypes.rows.size
    if fitted.size != count:
        raise ValueError(f"the state has {fitted.size} records and {count} vary in these people")
    print(f"read {count} records of {training.size} people in {time.time() - begun:.0f} s", flush=True)
    outcome = genotypes.clean(traits["quantitative"][training].astype(np.float64))
    total = float(outcome.var())
    heritability = given.heritability if given.heritability is not None else max(1 - float(state["noise"]) / total, 1e-4)
    # In the trait's own units: the variance of all effects together is heritability x total.
    noise, products = (1 - heritability) * total, genotypes.back(outcome[:, None])
    everywhere = np.ones((count, 1))
    plain, steps = one_variance(genotypes, products, everywhere, np.array([noise * count / (heritability * total)]))
    cells = np.arange(count) // CELL
    cell_count = int(cells[-1]) + 1
    z = products[:, 0] ** 2 / (training.size * outcome.var())
    largest = np.array([z[cells == cell].max() for cell in range(cell_count)])
    moved, own = genotypes.lengths((fitted - plain[:, 0])[:, None]), genotypes.lengths(fitted[:, None])
    print("STATE", json.dumps({
        "people": int(training.size), "records": int(count), "cells": cell_count, "noise": round(float(state["noise"]), 4), "heritability": round(heritability, 4), "steps_of_g": steps, "seconds": round(time.time() - begun),
        "cells_with_90%_of_the_fit": round(float(np.searchsorted(np.cumsum(np.sort(own)[::-1]), 0.9 * own.sum()) + 1) / cell_count, 3),
        "cells_with_90%_of_the_move": round(float(np.searchsorted(np.cumsum(np.sort(moved)[::-1]), 0.9 * moved.sum()) + 1) / cell_count, 3),
        "cells_moved_under_1/64_noise": round(float(np.mean(moved < state["noise"] / 64)), 3), "move_in_noises": round(float(moved.sum() / state["noise"]), 2),
    }), flush=True)
    settings, quiet = [], []
    for ranking, height in (("z", largest), ("moved", moved)):
        order = np.argsort(height, kind="stable")
        for share in SHARES:
            chosen = np.zeros(cell_count, dtype=bool)
            chosen[order[: round(share * cell_count)]] = True
            settings.append((ranking, share))
            quiet.append(chosen[cells])
    quiet = np.stack(quiet, axis=1).astype(np.float64)
    active = fitted[:, None] * (1 - quiet)
    images = genotypes.times(active)
    # What the active cells leave of the heritability, spread over the quiet records; never under a tenth of an even share.
    left = np.maximum(heritability * total - np.mean(images**2, axis=0), 0.1 * heritability * total) / quiet.sum(axis=0)
    linear, steps = one_variance(genotypes, genotypes.back(outcome[:, None] - images), quiet, noise / left)
    print("LINEAR", json.dumps({"steps": steps, "seconds": round(time.time() - begun)}), flush=True)
    scores = genotypes.times(np.column_stack([fitted, plain[:, 0], active, active + plain * quiet, active + linear]), held_out=True)
    design = np.column_stack([np.ones(test.size), people["covariates"][test]])
    cleaned = lambda values: values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    scores, truth = cleaned(scores), cleaned(traits["genetic"][test].astype(np.float64))
    spread, rng = scores[:, 0].std(), np.random.default_rng(1)
    draws = [rng.integers(0, test.size, test.size) for _draw in range(200)]
    r2 = lambda score, chosen=slice(None): float(np.corrcoef(score[chosen], truth[chosen])[0, 1] ** 2) if score.std() > 0 else 0.0
    whole, resampled = r2(scores[:, 0]), np.array([r2(scores[:, 0], draw) for draw in draws])

    def judged(score: np.ndarray) -> dict:
        differences = np.array([r2(score, draw) for draw in draws]) - resampled
        return {"r2": round(r2(score), 5), "less_fit": round(r2(score) - whole, 5), "se": round(float(differences.std()), 5), "off": round(float((score - scores[:, 0]).std() / spread), 4)}

    print("FIT", json.dumps({"r2_genetic": round(whole, 5), "one_variance_everywhere": judged(scores[:, 1])}), flush=True)
    for share in (1 / 3, 1 / 2, 2 / 3):
        print("AVERAGE", json.dumps({"share_of_g": round(share, 2), **judged((1 - share) * scores[:, 0] + share * scores[:, 1])}), flush=True)
    for column, (ranking, share) in enumerate(settings):
        print("CEILING", json.dumps({
            "ranked_by": ranking, "quiet": share, "largest_z2_in_quiet": round(float(z[quiet[:, column] > 0].max()), 1),
            **{way: judged(scores[:, 2 + place * len(settings) + column]) for place, way in enumerate(("dropped", "left", "linear"))},
        }), flush=True)
    print(f"done in {time.time() - begun:.0f} s", flush=True)


if __name__ == "__main__":
    main()
