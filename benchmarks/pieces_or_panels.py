"""Does it matter whether a sweep updates 1,024 records from shared products (pieces) or 32 at a time (panels)? From the same start and at the same prior: the
sweeps each takes, the objective where it ends, and r2 with the true genetic values of people who are in no fit.

    uv run python -m benchmarks.pieces_or_panels PEOPLE/codes_dense.npy OUT.tsv

The file is one of ``benchmarks.imputed_people`` with at least 100,000 people. One row per trait and way. Only commits up to 28f1fe1e have panels on the host;
later ones take ``--ways pieces``."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from sv_pgs.code_products import CodeBlockTile
from sv_pgs.dual_solve import covariate_whitener
from sv_pgs.host_kernels import one_processor_free
from sv_pgs.piece_sweeps import PieceSweeps, Pieces, entering

RECORDS, STRETCHES, SEEDS, MOST = 8192, 3, 4, 300
SIZES, NEW = (15_000, 40_000, 80_000), 20_000
KINDS = ("measured", "measured in 70%", "yes/no, 10% cases", "yes/no, 1% cases")
HERITABILITY, CAUSAL, CLASSES = 0.1, 0.01, 2
LOG_VARIANCES = np.linspace(-19.0, -4.0, 48)


class Source:
    """Keeps the pieces' tables from one sweep to the next, as a fit's source does."""

    def __init__(self) -> None:
        self._held: dict = {}

    def kept(self) -> dict:
        return self._held


def trait(kind: str, genetic: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float]:
    """The roots of the people's weights, the values and the noise; a yes/no trait is a step of its fit at the true predictor."""
    if kind.startswith("measured"):
        here = rng.random(genetic.size) < (0.7 if "70%" in kind else 1.0)
        return here.astype(float), np.sqrt(HERITABILITY) * genetic + np.sqrt(1.0 - HERITABILITY) * rng.standard_normal(genetic.size), 1.0 - HERITABILITY
    share = 0.1 if "10%" in kind else 0.01
    predictor = 0.8 * genetic + np.log(share / (1.0 - share))
    chance = 1.0 / (1.0 + np.exp(-predictor))
    weight = chance * (1.0 - chance)
    return np.sqrt(weight), predictor + ((rng.random(genetic.size) < chance) - chance) / weight, 1.0


def image(tile: CodeBlockTile, effects: np.ndarray) -> np.ndarray:
    found = np.zeros((tile.host_codes.samples, effects.shape[1]))
    tile.host_codes.accumulate(effects, found)
    return found


def solved(codes: np.ndarray, new: np.ndarray, seed: int, wanted: list[str]) -> list[dict]:
    """Every kind of trait SEEDS times, solved in each of the ``wanted`` ways in the people of ``codes`` and scored in those of ``new``, both [records, people]."""
    rng = np.random.default_rng(seed)
    varies = codes.max(axis=1) > codes.min(axis=1)
    codes, new = np.ascontiguousarray(codes[varies]), np.ascontiguousarray(new[varies])
    (records, people), means, scales = codes.shape, codes.mean(axis=1), codes.std(axis=1)
    tile, new_tile = (CodeBlockTile(own, means, scales, np, 1 << 26) for own in (codes, new))
    kinds = [kind for kind in KINDS for _seed in range(SEEDS)]
    effects = np.where(rng.random((records, len(kinds))) < CAUSAL, rng.standard_normal((records, len(kinds))), 0.0)
    genetic, truth = image(tile, effects), image(new_tile, effects)
    roots, values, noise = (np.stack(part) for part in zip(*(trait(kind, own / own.std(), rng) for kind, own in zip(kinds, genetic.T)), strict=True))
    covariates = np.column_stack([np.ones(people), rng.normal(size=(people, 9))])
    factors = [covariate_whitener(np, covariates * root[:, None]) for root in roots]
    residuals, regressions = roots * values, []
    for own, root, factor in zip(residuals, roots, factors, strict=True):
        basis = (covariates * root[:, None]) @ factor
        own -= basis @ (basis.T @ own)
        regressions.append(tile.host_codes.back(np.square(root)[:, None] * (covariates @ factor)))
    whole = tile.host_codes.back_squared(np.square(roots).T)
    left_over = whole - np.stack([np.square(own).sum(axis=1) for own in regressions], axis=1)
    # The fit's own bound (dual_solve): a record without carriers among a trait's people has the norm 0, not its rounding.
    squares = np.where(left_over > (people + covariates.shape[1]) * np.finfo(np.float64).eps * whole, left_over, 0.0)
    log_density = -0.6 * (LOG_VARIANCES - LOG_VARIANCES[0])
    log_density -= np.log(np.exp(log_density).sum())
    density, grid = (np.tile(own, (len(kinds), CLASSES, 1)) for own in (log_density, LOG_VARIANCES))
    zeros, classes = np.zeros((records, len(kinds))), rng.integers(0, CLASSES, records)
    members, blocks = (np.arange(records), np.ones(records)), [np.arange(records)]
    shared = {"masks": roots, "log_density": density, "grid": grid, "log_scale": zeros, "squares": squares, "mean": zeros}
    ways = {}
    if "pieces" in wanted:
        part = entering(Pieces(blocks), residuals=residuals.copy(), factors=factors, shift=zeros, **shared)
        ways["pieces"] = PieceSweeps(Source(), *members, classes, covariates, [part])
    if "panels" in wanted:
        from sv_pgs.device_sweep import PanelGrams, PanelSweeps, SweepLayout
        from sv_pgs.host_sweep import CpuPanelKernels

        layout = SweepLayout(np, [0], blocks, [(0, records)], *members, classes, lambda count: iter([(0, count)]), covariates)
        ways["panels"] = PanelSweeps(
            np, CpuPanelKernels(), layout, grams=[PanelGrams()] * len(kinds), names=range(len(kinds)), residuals=residuals.copy(), covariate_factors=factors,
            regressions=regressions, gram_columns=lambda: 2048, **shared,
        )
    courses, scores, seconds = {}, {}, {}
    for way, sweeps in ways.items():
        course, started = [], time.perf_counter()
        while len(course) < MOST and (len(course) < 2 or np.any(np.abs(course[-2] - course[-1]) > 1e-4)):
            sweeps.begin(noise)
            sweeps.step(0, tile)
            left, totals = sweeps.end()
            course.append((np.square(left).sum(axis=1) + totals[:, 1]) / (2.0 * noise) + totals[:, 0])
        seconds[way], courses[way] = time.perf_counter() - started, np.stack(course)
        predicted = image(new_tile, sweeps.moments()["mean"])
        scores[way] = [np.corrcoef(own, true)[0, 1] ** 2 if own.std() > 0.0 else 0.0 for own, true in zip(predicted.T, truth.T, strict=True)]
    best = np.min([course[-1] for course in courses.values()], axis=0)
    rows = []
    for way, course in courses.items():
        for place, kind in enumerate(kinds):
            own = course[:, place]
            row = {"people": people, "records": records, "seed": seed, "trait": place, "kind": kind, "way": way, "r2": round(scores[way][place], 6), "objective": round(own[-1], 4)}
            row |= {f"sweeps to {near} of its own end": int(np.argmax(own < own[-1] + near)) + 1 for near in (1.0, 0.1)}
            row |= {"sweeps to 1.0 of the better end": int(np.argmax(own < best[place] + 1.0)) + 1 if own.min() < best[place] + 1.0 else ""}
            row |= {"norms of 0": int((squares[:, place] == 0.0).sum()), "norms below 0 by rounding": int((left_over[:, place] < 0.0).sum())}
            rows.append(row | {"sweeps": len(own), "settled": bool(abs(own[-2] - own[-1]) <= 1e-4), "seconds for all traits": round(seconds[way], 2)})
    return rows


def differences(rows: list[dict]) -> None:
    """Prints pieces minus panels by size and kind of trait."""
    def column(name: str, way: str) -> np.ndarray:
        return np.array([row[name] for row in rows if (row["people"], row["kind"], row["way"]) == (people, kind, way)], dtype=float)

    print("people\tkind\ttraits\tno number, pieces\tpanels\tr2 of panels\tr2, pieces - panels\t+-\tobjective, pieces - panels\t+-\tpieces lower by .1\thigher by .1\tmedian sweeps to .1 of the own end, panels\tpieces")
    for people in SIZES:
        for kind in KINDS:
            score, height = (column(name, "pieces") - column(name, "panels") for name in ("r2", "objective"))
            root = np.sqrt(score.size)
            print(
                people, kind, score.size, *(int(np.isnan(column("objective", way)).sum()) for way in ("pieces", "panels")), f"{column('r2', 'panels').mean():.4f}", f"{score.mean():+.5f}", f"{score.std(ddof=1) / root:.5f}", f"{height.mean():+.3f}", f"{height.std(ddof=1) / root:.3f}",
                int((height < -0.1).sum()), int((height > 0.1).sum()), *(np.median(column("sweeps to 0.1 of its own end", way)) for way in ("panels", "pieces")), sep="\t", flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("codes", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ways", nargs="+", choices=("pieces", "panels"), default=["pieces", "panels"])
    arguments = parser.parse_args()
    file, rows = np.load(arguments.codes, mmap_mode="r"), []
    if file.shape[1] < max(SIZES) + NEW:
        parser.error(f"{arguments.codes} has {file.shape[1]} people; this needs {max(SIZES) + NEW}")
    with one_processor_free():
        for stretch, first in enumerate(np.linspace(0, file.shape[0] - RECORDS, STRETCHES).astype(int)):
            signed = (np.array(file[first:first + RECORDS]) - np.uint8(127)).view(np.int8)
            for size, people in enumerate(SIZES):
                rows += solved(signed[:, :people], signed[:, -NEW:], len(SIZES) * stretch + size, arguments.ways)
                print(f"stretch {stretch}, {people} people, s:", {row["way"]: row["seconds for all traits"] for row in rows if row["seed"] == rows[-1]["seed"]}, flush=True)
                with open(arguments.out, "w", newline="") as out:
                    table = csv.DictWriter(out, rows[0], delimiter="\t", lineterminator="\n")
                    table.writeheader()
                    table.writerows(rows)
    if len(arguments.ways) == 2:
        differences(rows)


if __name__ == "__main__":
    main()
