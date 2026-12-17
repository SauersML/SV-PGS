"""Where can the genome be cut, and what does a cut cost? The rows of ``results/ld_pieces``.

    uv run python -m benchmarks.ld_pieces COHORT GROUP [--people N] [--first RECORD] [--records M] [--widths W ...] [--directions R ...] [--only-cuts]

COHORT is a folder of ``benchmarks.simulate`` (codes.npy) or of ``benchmarks.prior_study.cohort`` (observed_truth.npy), GROUP one of
``mixed``, ``EUR`` and ``AFR``. M neighbouring records are cut in three ways at each mean width w, all with M w stored pairs:

``equal``     every w records;
``natural``   where the least LD lies between the pieces: the least sum of C(k) + price x (width)^2, C(k) the summed r^2 across cut k less what
              chance gives, with the price at which the pieces hold M w pairs;
``map``       the same with the r^2 that the recombination map predicts, 1 / (1 + 4 N c), in place of the measured one;

and ``capped``, the engine's own rule: the least sum of C(k) with no piece wider than w (up to M w pairs).

A row holds the share of the LD that lies between pieces and beyond neighbouring pieces, and the strongest correlation of two records across a
cut (``across``: that of each cut, in rising order, and the share of the cuts with one above .5, .9 and .97), and the share of the records that have a
partner in another piece with a correlation above .5, .7 and .9 (``partners``). But with ``--only-cuts`` it also holds,
for each prior, the products with all the genotypes that conjugate gradients take when each piece's matrix (``alone``), or each piece's with its
neighbours' (``linked``), prepares them; and how far the scores of the pieces solved alone are from the exact ones, as they are and after 1, 2 and 4
steps of conjugate gradients, beside the bound that one more product gives. With ``--directions`` the products are counted for the package's own
preparation too: that many directions of the people (``sv_pgs.thin_factors``) for all the records, in blocks of up to REACH; ``left`` is the share of
the records' variance that they don't hold.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import numba
import numpy as np
from scipy.linalg import blas, lapack
from scipy.stats import spearmanr

WIDTHS = (512, 2048, 8192, 256, 1024, 4096)
REACH = 8192
"""Pairs further apart are taken as unlinked: their mean r^2 is what chance and ancestry give."""
CHUNK = 4096
FOUNDERS = 10_000
"""N of the map's predicted r^2."""
SMALL = 1e-3, 1e-6
PRIORS = {"even .05": (0.05, 0.0), "even .5": (0.5, 0.0), "strong 1% .05": (0.05, 0.01), "strong 1% .5": (0.5, 0.01)}
"""Heritability of 100,000 records, and the share of them whose prior variance is a hundred times the others'."""


def read_cohort(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Codes [records, people], position, map position, covariates and each person's group."""
    if (folder / "codes.npy").exists():
        records, people = np.load(folder / "records.npz"), np.load(folder / "people.npz")
        side = people["covariates"]
        # The simulator keeps no ancestry: three clusters of the first two components, by size (.60, .25, .15).
        places = side[:, 2:4]
        centres = places[[int(np.argmax(places[:, 0])), int(np.argmin(places[:, 0])), int(np.argmax(np.abs(places[:, 1])))]]
        for _round in range(50):
            nearest = np.argmin(((places[:, None] - centres[None]) ** 2).sum(axis=2), axis=1)
            centres = np.array([places[nearest == cluster].mean(axis=0) for cluster in range(3)])
        sizes = np.argsort(np.bincount(nearest, minlength=3))[::-1]
        names = np.empty(3, dtype="U3")
        names[sizes] = ["EUR", "AFR", "EAS"]
        print("clusters", np.bincount(nearest).tolist(), flush=True)
        return np.load(folder / "codes.npy", mmap_mode="r"), records["position"], records["centimorgans"], side, names[nearest]
    records, people = np.load(folder / "variants.npz"), np.load(folder / "samples.npz")
    shares = people["realized_proportions"]
    side = np.column_stack([people["age"], people["sex"], shares[:, 1:]])
    names = np.array([str(name)[:3] for name in people["group_names"]])[people["group"]]
    return np.load(folder / "observed_truth.npy", mmap_mode="r"), records["pos"], records["cm"], side, names


@numba.njit(cache=True)
def least_cost(costs: np.ndarray, price: float, widest: int) -> np.ndarray:
    """The cuts with the least sum of costs[k] + price (width)^2, no piece wider than ``widest``."""
    count = costs.shape[0] - 1
    best, before = np.full(count + 1, np.inf), np.zeros(count + 1, dtype=np.int64)
    best[0] = 0.0
    for end in range(1, count + 1):
        for start in range(max(0, end - widest), end):
            value = best[start] + price * float(end - start) ** 2
            if value < best[end]:
                best[end], before[end] = value, start
        best[end] += costs[end] if end < count else 0.0
    cuts, place = [count], count
    while place > 0:
        place = before[place]
        cuts.append(place)
    return np.array(cuts[::-1])


def priced(costs: np.ndarray, pairs: float, widest: int = REACH) -> tuple[np.ndarray, float]:
    """The cuts at the lowest price that keeps the pieces within ``pairs`` stored pairs."""
    low, high = -14.0, 4.0
    for _step in range(24):
        middle = 0.5 * (low + high)
        cuts = least_cost(costs, 10.0**middle, widest)
        low, high = (middle, high) if np.sum(np.diff(cuts).astype(float) ** 2) > pairs else (low, middle)
    return least_cost(costs, 10.0**high, widest), 10.0**high


def cut_costs(excess: np.ndarray) -> np.ndarray:
    """C(k) for each cut k: the summed excess of the pairs i < k <= j at most REACH apart. Pair (i, j) opens at cut i + 1 and closes at j + 1."""
    count = excess.shape[0]
    change = np.zeros(count + 1)
    for start in range(0, count, CHUNK):
        stop = min(start + CHUNK, count)
        lag = np.arange(count)[None, :] - np.arange(start, stop)[:, None]
        part = np.where((lag > 0) & (lag <= REACH), excess[start:stop], np.float32(0.0))
        change[start + 1 : stop + 1] += part.sum(axis=1, dtype=np.float64)
        change[1:] -= part.sum(axis=0, dtype=np.float64)
    return np.maximum(np.cumsum(change), 0.0)


def strongest(excess: np.ndarray, background: float, cuts: np.ndarray) -> dict:
    """The largest |r| between two records on either side of each cut, at most REACH apart."""
    squares = [float(excess[max(0, cut - REACH) : cut, cut : cut + REACH].max()) + background for cut in cuts[1:-1]]
    across = np.sort(np.sqrt(np.clip(squares, 0.0, 1.0)))
    return {"each": across.round(2).tolist()} | {f"over {limit:g}": round(float(np.mean(across > limit)), 3) for limit in (0.5, 0.9, 0.97)}


class System:
    """R = diag(1 / prior) + G / noise."""

    def __init__(self, gram: np.ndarray, prior: np.ndarray, noise: float) -> None:
        self.gram, self.prior, self.noise = gram, prior, noise
        self.diagonal = np.diag(gram) / noise + 1.0 / prior

    def __matmul__(self, values: np.ndarray) -> np.ndarray:
        return self.gram @ values / self.noise + values / self.prior[:, None]


class Pieces:
    """R within the pieces, with that between neighbours where ``linked``, factored. Leaving out LD can cost positive definiteness: the
    part off the diagonal is then halved until the factor exists, as the engine does."""

    def __init__(self, system: System, cuts: np.ndarray, linked: bool) -> None:
        self.spans = [slice(int(start), int(stop)) for start, stop in zip(cuts[:-1], cuts[1:])]
        self.scale = 1.0 / np.sqrt(system.diagonal)
        self.coupling = 1.0
        while not self.factored(system, linked):
            self.coupling *= 0.5

    def factored(self, system: System, linked: bool) -> bool:
        self.lower: list[np.ndarray] = []
        self.across: list[np.ndarray | None] = []
        share = self.scale * np.sqrt(self.coupling / system.noise)
        for place, own in enumerate(self.spans):
            core = np.asfortranarray(system.gram[own, own] * share[own][:, None] * share[own][None, :], dtype=np.float32)
            np.fill_diagonal(core, 1.0)
            across = None
            if linked and place:
                above = self.spans[place - 1]
                across = np.asfortranarray(system.gram[above, own] * share[above][:, None] * share[own][None, :], dtype=np.float32)
                across = blas.strsm(1.0, self.lower[-1], across, lower=1, overwrite_b=1)
                core = blas.ssyrk(-1.0, across, beta=1.0, c=core, trans=1, lower=1, overwrite_c=1)
            lower, failed = lapack.spotrf(core, lower=1, overwrite_a=1)
            if failed:
                return False
            self.lower.append(lower)
            self.across.append(across)
        return True

    def __call__(self, right: np.ndarray) -> np.ndarray:
        values = (self.scale[:, None] * right).astype(np.float32)
        for place, own in enumerate(self.spans):
            across = self.across[place]
            if across is not None:
                values[own] -= across.T @ values[self.spans[place - 1]]
            values[own] = blas.strsm(1.0, self.lower[place], values[own], lower=1)
        for place in reversed(range(len(self.spans))):
            own = self.spans[place]
            if place + 1 < len(self.spans) and self.across[place + 1] is not None:
                values[own] -= self.across[place + 1] @ values[self.spans[place + 1]]
            values[own] = blas.strsm(1.0, self.lower[place], values[own], lower=1, trans_a=1)
        return self.scale[:, None] * values.astype(np.float64)


def partners(excess: np.ndarray, background: float, cuts: np.ndarray) -> dict:
    """The share of the records with a partner in another piece, at most REACH apart, by the least |r|."""
    best = np.zeros(excess.shape[0], dtype=np.float32)
    for start, stop in zip(cuts[:-1], cuts[1:]):
        for beside in (slice(max(0, start - REACH), start), slice(stop, stop + REACH)):
            if excess[start:stop, beside].size:
                best[start:stop] = np.maximum(best[start:stop], excess[start:stop, beside].max(axis=1))
    return {f"over {limit:g}": round(float(np.mean(best > limit**2 - background)), 4) for limit in (0.5, 0.7, 0.9)}


class Tile:
    def __init__(self, columns: np.ndarray) -> None:
        self.columns = columns

    def matmat(self, right: np.ndarray) -> np.ndarray:
        return (self.columns @ right.astype(np.float32)).astype(np.float64)

    def rmatmat(self, left: np.ndarray) -> np.ndarray:
        return (self.columns.T @ left.astype(np.float32)).astype(np.float64)


class Dense:
    """Standardized genotypes [people, records] as the source that ``thin_factors.cohort_directions`` reads."""

    array_module = np

    def __init__(self, genotypes: np.ndarray, cuts: np.ndarray) -> None:
        self.genotypes, self.block_bounds = genotypes, [(int(start), int(stop)) for start, stop in zip(cuts[:-1], cuts[1:])]
        self.sample_count, self.variant_count = genotypes.shape

    def blocks(self):
        for start, stop in self.block_bounds:
            yield start, stop, Tile(self.genotypes[:, start:stop])


def directed(genotypes: np.ndarray, basis: np.ndarray, cuts: np.ndarray, wanted: int, systems: dict, rights: np.ndarray, seed: int) -> dict:
    """The products that conjugate gradients take when ``wanted`` directions of the people prepare them, as in a fit."""
    from sv_pgs import band_solve, thin_factors

    begun, own = time.time(), thin_factors.direction_count
    thin_factors.direction_count = lambda samples, variants: wanted
    try:
        found = thin_factors.cohort_directions(Dense(genotypes, cuts), basis.astype(np.float64), [0], seed)
    finally:
        thin_factors.direction_count = own
    row = {"directions": found.count, "blocks": len(found.loadings), "seconds": round(time.time() - begun, 1)}
    for name, (system, _shift, _exact, _sizes) in systems.items():
        diagonal = np.diag(system.gram)
        row["left"] = round(1 - sum(float(np.sum(part.astype(np.float64) ** 2)) for part in found.loadings) / float(diagonal.sum()), 4)
        prepared = band_solve.ThinPreparation(found.loadings, [(blocks, middle / system.noise) for blocks, middle in found.middles], 1.0 / system.prior, diagonal / system.noise)
        row[name] = products_needed(system, rights, prepared.solve)
    return row


def products_needed(matrix: System, right: np.ndarray, prepared, limit: int = 300) -> list[int]:
    """Products with ``matrix`` until every column's error estimate, in the preconditioner's norm, is under each of SMALL times its start."""
    residual, answer = right.copy(), np.zeros_like(right)
    turned = prepared(residual)
    direction, square = turned.copy(), np.sum(residual * turned, axis=0)
    first, reached = square.copy(), []
    for step in range(1, limit + 1):
        image = matrix @ direction
        length = square / np.sum(direction * image, axis=0)
        answer += length * direction
        residual -= length * image
        turned = prepared(residual)
        following = np.sum(residual * turned, axis=0)
        while len(reached) < len(SMALL) and np.all(following <= SMALL[len(reached)] ** 2 * first):
            reached.append(step)
        if len(reached) == len(SMALL):
            return reached
        direction = turned + (following / square) * direction
        square = following
    return reached + [limit + 1] * (len(SMALL) - len(reached))


def corrected(matrix: System, right: np.ndarray, prepared, kept: tuple[int, ...] = (0, 1, 2, 4)):
    """The pieces' own answer and those after ``kept`` steps of conjugate gradients from it, each with its residual and the prepared residual."""
    answer = prepared(right)
    residual = right - matrix @ answer
    turned = prepared(residual)
    direction, square = turned.copy(), np.sum(residual * turned, axis=0)
    for step in range(kept[-1] + 1):
        if step in kept:
            yield answer, residual, turned
        image = matrix @ direction
        length = square / np.sum(direction * image, axis=0)
        answer, residual = answer + length * direction, residual - length * image
        turned = prepared(residual)
        following = np.sum(residual * turned, axis=0)
        direction, square = turned + (following / square) * direction, following


def study(folder: Path, group: str, people: int | None, first: int, count: int, widths_asked: list[int], seed: int, only_cuts: bool = False, directions: Sequence[int] = ()) -> list[dict]:
    begun = time.time()
    rng = np.random.default_rng(seed)
    codes, position, morgans, side, ancestry = read_cohort(folder)
    chosen = np.flatnonzero(np.isin(ancestry, ["EUR", "CEU"]) if group == "EUR" else ancestry == "AFR" if group == "AFR" else np.ones(ancestry.size, dtype=bool))
    if people is not None and people < chosen.size:
        chosen = np.sort(rng.choice(chosen, people, replace=False))
    count = min(count, codes.shape[0] - first)
    held = np.array(codes[first : first + count][:, chosen])
    position, morgans = position[first : first + count], morgans[first : first + count]
    mean, spread = np.empty(count), np.empty(count)
    for start in range(0, count, 1024):
        part = held[start : start + 1024].astype(np.float32)
        mean[start : start + 1024], spread[start : start + 1024] = part.mean(axis=1, dtype=np.float64), part.std(axis=1, dtype=np.float64)
    live = spread > 0
    held, mean, spread, position, morgans = held[live], mean[live], spread[live], position[live], morgans[live]
    count, size = int(live.sum()), chosen.size
    side = np.column_stack([np.ones(size), side[chosen]])
    left, sizes, _right = np.linalg.svd(side / np.linalg.norm(side, axis=0).clip(1e-30), full_matrices=False)
    basis = left[:, sizes > 1e-8 * sizes[0]].astype(np.float32)
    print(f"{folder.name} {group}: {size} people, {count} records, {(position[-1] - position[0]) / 1e6:.1f} Mb, {morgans[-1] - morgans[0]:.1f} cM; read in {time.time() - begun:.0f} s", flush=True)
    # Four traits: 1% of the records causal or all of them, at both heritabilities of PRIORS.
    effects, noises = np.zeros((count, 4)), rng.standard_normal((size, 4))
    settings = [(heritability, share) for heritability in (0.05, 0.5) for share in (0.01, 1.0)]
    for column, (heritability, share) in enumerate(settings):
        causal = rng.choice(count, max(1, int(share * count)), replace=False)
        effects[causal, column] = rng.standard_normal(causal.size) * np.sqrt(heritability * count / 100_000 / causal.size)
        noises[:, column] *= np.sqrt(1 - heritability)
    gram, side_products, scores = np.zeros((count, count), dtype=np.float64, order="F"), np.zeros((count, basis.shape[1])), np.zeros((count, 4))
    target_side = np.zeros((basis.shape[1], 4))
    for start in range(0, size, CHUNK):
        part = ((held[:, start : start + CHUNK].T.astype(np.float32) - mean.astype(np.float32)) / spread.astype(np.float32))
        product = blas.ssyrk(1.0, np.asfortranarray(part), trans=1, lower=1)
        gram += product
        targets = part @ effects.astype(np.float32) + noises[start : start + CHUNK]
        side_products += part.T @ basis[start : start + CHUNK]
        target_side += basis[start : start + CHUNK].T @ targets
        scores += part.T @ targets
    for start in range(0, count, CHUNK):
        stop = min(start + CHUNK, count)
        gram[start:stop, stop:] = gram[stop:, start:stop].T
        block = np.tril(gram[start:stop, start:stop])
        gram[start:stop, start:stop] = block + np.tril(block, -1).T
    gram -= side_products @ side_products.T
    scores -= side_products @ target_side
    if directions:
        genotypes = np.empty((size, count), dtype=np.float32)
        for start in range(0, count, 1024):
            genotypes[:, start : start + 1024] = ((held[start : start + 1024] - mean[start : start + 1024, None]) / spread[start : start + 1024, None]).T
    del held
    root = np.sqrt(np.diag(gram))
    lag_far = np.arange(count)
    excess = (gram / root[:, None] / root[None, :]).astype(np.float32) ** 2
    far_sum = far_pairs = 0.0
    for start in range(0, count - REACH - 1, CHUNK):
        part = excess[start : min(start + CHUNK, count - REACH - 1)]
        apart = lag_far[None, :] - np.arange(start, start + part.shape[0])[:, None] > REACH
        far_sum += float(part[apart].sum(dtype=np.float64))
        far_pairs += float(apart.sum())
    # Subtracted is only what chance gives. The mean of far pairs is reported: in a stretch with long LD it holds some of that, and cuts would cost nothing.
    background, far = 1.0 / size, far_sum / far_pairs if far_pairs else np.nan
    excess -= np.float32(background)
    costs = cut_costs(excess)
    places = (0.04 * FOUNDERS * (morgans - morgans[0])).astype(np.float32)
    predicted = cut_costs(1.0 / (1.0 + np.abs(places[:, None] - places[None, :])))
    # Recombination within 1 kb on both sides of each gap between records, in cM per Mb.
    middle = 0.5 * (position[1:] + position[:-1])
    rate = (np.interp(middle + 1000, position, morgans) - np.interp(middle - 1000, position, morgans)) * 500.0
    total = 0.0
    for start in range(0, count, CHUNK):
        lag = lag_far[None, :] - np.arange(start, min(start + CHUNK, count))[:, None]
        total += float(excess[start : start + CHUNK][(lag > 0) & (lag <= REACH)].sum(dtype=np.float64))
    common = {
        "cohort": folder.parent.name if folder.name == "cohort" else folder.name, "group": group, "people": size, "records": count, "megabases": round(float(position[-1] - position[0]) / 1e6, 2),
        "centimorgans": round(float(morgans[-1] - morgans[0]), 2), "background_r2_n": round(far * size, 3), "ld_score": round(1 + 2 * total / count, 1),
        "rank_correlation_with_map": round(float(spearmanr(costs[1:count], predicted[1:count])[0]), 3), "gaps_in_hotspots": round(float(np.mean(rate > 5.0)), 3),
    }
    print("COHORT", json.dumps(common), f"{time.time() - begun:.0f} s", flush=True)
    rights, rows = rng.standard_normal((count, 8)), []
    systems = {}
    for name, (heritability, share) in ({} if only_cuts else PRIORS).items():
        prior = np.ones(count)
        prior[rng.choice(count, int(share * count), replace=False)] = 100.0 if share else 1.0
        prior *= heritability / 100_000 / prior.mean()
        system = System(gram, prior, 1.0 - heritability)
        plain = products_needed(system, rights, lambda values, diagonal=system.diagonal: values / diagonal[:, None])
        shift = scores[:, [column for column, setting in enumerate(settings) if setting[0] == heritability]] / system.noise
        whole = np.asfortranarray(gram / system.noise)
        whole[lag_far, lag_far] += 1.0 / prior
        factor, failed = lapack.dpotrf(whole, lower=1, overwrite_a=1)
        assert not failed
        exact = lapack.dpotrs(factor, shift, lower=1)[0]
        del factor, whole
        systems[name] = (system, shift, exact, np.sqrt(np.sum(exact * (gram @ exact), axis=0)))
        print("UNPREPARED", json.dumps({"prior": name, "products": plain}), f"{time.time() - begun:.0f} s", flush=True)
    for wanted in directions:
        print("DIRECTIONS", json.dumps(common | directed(genotypes, basis, least_cost(costs, 0.0, REACH), wanted, systems, rights, seed)), f"{time.time() - begun:.0f} s", flush=True)
    for width in widths_asked:
        if width > count // 2:
            continue
        ways = {"equal": (np.unique(np.append(np.arange(0, count, width), count)), None), "capped": (least_cost(costs, 0.0, width), None)}
        ways["natural"], ways["map"] = priced(costs, float(count) * width), priced(predicted, float(count) * width)
        for way, (cuts, price) in ways.items():
            widths = np.diff(cuts)
            inside = sum(float(np.triu(excess[start:stop, start:stop], 1).sum(dtype=np.float64)) for start, stop in zip(cuts[:-1], cuts[1:]))
            beside = sum(float(excess[start:middle_cut, middle_cut:stop].sum(dtype=np.float64)) for start, middle_cut, stop in zip(cuts[:-2], cuts[1:-1], cuts[2:]))
            row = common | {
                "way": way, "width": width, "pieces": widths.size, "median_width": float(np.median(widths)), "widest": int(widths.max()), "narrowest": int(widths.min()),
                "pairs": round(float(np.sum(widths.astype(float) ** 2)) / count / width, 3), "coupling_pairs": round(2 * float(np.sum(widths[1:].astype(float) * widths[:-1])) / count / width, 3),
                "price": price, "ld_between": round(1 - inside / total, 4), "ld_beyond_neighbours": round(1 - (inside + beside) / total, 4),
                "cuts_in_hotspots": round(float(np.mean(rate[cuts[1:-1] - 1] > 5.0)), 3) if widths.size > 1 else None,
                "across": strongest(excess, background, cuts) if widths.size > 1 else None,
                "partners": partners(excess, background, cuts) if widths.size > 1 else None,
            }
            for name, (system, shift, exact, sizes) in systems.items():
                alone, linked = Pieces(system, cuts, False), Pieces(system, cuts, True)
                row[f"alone {name}"], row[f"linked {name}"] = products_needed(system, rights, alone), products_needed(system, rights, linked)
                row[f"coupling kept {name}"] = linked.coupling
                off = []
                for state, left, turned in corrected(system, shift, alone):
                    miss = exact - state
                    off.append({
                        "scores_off": (np.sqrt(np.sum(miss * (gram @ miss), axis=0)) / sizes).round(5).tolist(),
                        "bound": (np.sqrt(system.noise * np.sum(left * system.prior[:, None] * left, axis=0)) / sizes).round(5).tolist(),
                        "estimate": (np.sqrt(system.noise * np.sum(left * turned, axis=0)) / sizes).round(5).tolist(),
                    })
                row[f"scores {name}"] = off
            rows.append(row)
            print("ROW", json.dumps(row), f"{time.time() - begun:.0f} s", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("group", choices=("mixed", "EUR", "AFR"))
    parser.add_argument("--people", type=int)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--records", type=int, default=32_768)
    parser.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--directions", type=int, nargs="+", default=[])
    parser.add_argument("--only-cuts", action="store_true")
    given = parser.parse_args()
    study(given.folder, given.group, given.people, given.first, given.records, given.widths, given.seed, given.only_cuts, given.directions)


if __name__ == "__main__":
    main()
