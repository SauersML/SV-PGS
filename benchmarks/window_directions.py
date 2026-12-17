"""How many directions of the people do windows of the genome need, cut at equal distances or where LD ends? The rows of ``results/window_directions``.

    uv run python -m benchmarks.window_directions COHORT [--people N ...] [--megabases W ...] [--spacings B ...] [--codes FILE]

COHORT is a folder of ``benchmarks.simulate``. FILE is another file of the same people there, such as their genotypes without the errors of imputation. A window's records are U L' + E: U holds the r leading directions of the people, E what each record
keeps for itself. Were a log determinant part of the evidence, it would need what the remainders have in common. With R the products of the remainders
of different records, omega the prior variance over the noise, f^2 = sum_{i != j} (omega R_ij)^2 and eta the largest eigenvalue of omega R, the evidence
is off by at most f^2 / (4 (1 - eta)) nats once the first-order term is measured. r is the smallest number of directions from which on that stays below
the window's share, by length, of what a fit can bear: its gain left at a state may be off by 1/128 nats in all. The part left out goes with the
variance squared, so this is f^2 / 4 <= sqrt(H) / 16 over the genome, H the curvature of the evidence in the log variance (``curvature``).
A prior of strength g spreads g times the noise evenly over the records of a genome of 3e9 bases: .3 is a yes/no trait with 10% cases and a heritability
of 1/2 of its liability, 1 a quantitative trait with a heritability of 1/2, 10 is ten times that.
``over chance`` counts only what f^2 has beyond (omega tr R)^2 / N, which unrelated records share by chance among N people and which can be added unseen.

``equal``    windows of W megabases;
``natural``  cut where the least LD lies between the windows, at the price at which the records hold as many partners in their windows as with equal
             ones (``ld_pieces.priced``), from the codes of 5,000 people.

A row holds, over the whole stretch, the sum of r (what the people cost), the sum of records x r (what the records cost), both together per record
as a share of its N genotypes, and the summed r^2 across the cuts, less what chance gives.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from benchmarks.ld_pieces import priced
from benchmarks.quiet_pieces import separated

GENOME, SOUNDED, PEOPLE_AT_ONCE = 3e9, 5000, 10_000
STRENGTHS = (0.3, 1.0, 10.0)
PIECES = 60_000
"""Independent pieces of the genome, for ``curvature``: assumed, not measured."""


def curvature(people: int, strength: float) -> float:
    """The evidence's second derivative in the log variance: of N^2 / 2 PIECES h^4 while each piece says little, and PIECES / 2 (w / (1 + w))^2, w = g N / PIECES, where they say much."""
    seen = 0.171 if strength == 0.3 else strength / (1 + strength)  # the yes/no trait's heritability on the scale of its labels
    each = strength * people / PIECES
    return min(people**2 / (2 * PIECES) * seen**2, PIECES / 2 * (each / (1 + each)) ** 2)


def bearable(people: int, strength: float) -> float:
    """Nats of f^2 / 4 for each megabase."""
    return float(np.sqrt(curvature(people, strength)) / 16 / (GENOME / 1e6))


def products(codes: np.ndarray) -> np.ndarray:
    """X X' of the standardized records [records, people]."""
    parts = [slice(first, first + PEOPLE_AT_ONCE) for first in range(0, codes.shape[1], PEOPLE_AT_ONCE)]
    mean = codes.sum(axis=1, keepdims=True, dtype=np.float64) / codes.shape[1]
    spread = np.sqrt(sum(((codes[:, part] - mean) ** 2).sum(axis=1, keepdims=True) for part in parts) / codes.shape[1])
    total = np.zeros((codes.shape[0],) * 2)
    for part in parts:
        standardized = ((codes[:, part] - mean) / spread).astype(np.float32)
        total += standardized @ standardized.T
    return total


def sounded(codes: np.ndarray) -> np.ndarray:
    """The records of a few people [people, records], centred. A record that doesn't vary among them is given to one of them, so it has no LD."""
    few = codes.astype(np.float32)
    flat = np.flatnonzero(few.min(axis=1) == few.max(axis=1))
    few[flat, flat % few.shape[1]] += 1
    return (few - few.mean(axis=1, keepdims=True)).T


def shared(gram: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For the remainders after the r leading directions, r = 0, 1, ...: sum_{i != j} R_ij^2, their trace, and a bound of the largest eigenvalue off the diagonal."""
    values, vectors = np.linalg.eigh(gram)
    values, vectors = np.maximum(values[::-1], 0.0), vectors[:, ::-1]
    beyond = np.append(np.cumsum((values**2)[::-1])[::-1], 0.0)
    own, left = np.empty(values.size + 1), np.diag(gram).copy()
    own[0], largest = left @ left, np.empty(values.size + 1)
    largest[0] = max(values[0], left.max())
    for direction in range(values.size):
        left -= values[direction] * vectors[:, direction] ** 2
        own[direction + 1] = left @ left
        largest[direction + 1] = max(values[direction + 1] if direction + 1 < values.size else 0.0, left.max())
    return np.maximum(beyond - own, 0.0), np.append(np.cumsum(values[::-1])[::-1], 0.0), largest


def needed(nats: np.ndarray, limit: float) -> int:
    """The smallest r from which on ``nats`` stays within ``limit``."""
    above = np.flatnonzero(nats > limit)
    return int(above[-1]) + 1 if above.size else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--people", type=int, nargs="+", default=[12_000, 100_000])
    parser.add_argument("--megabases", type=float, nargs="+", default=[0.5, 1.0, 2.4])
    parser.add_argument("--spacings", type=int, nargs="+", default=[600, 0])
    parser.add_argument("--records", type=int)
    parser.add_argument("--codes", default="codes.npy")
    given = parser.parse_args()
    stored, position = np.load(given.cohort / given.codes, mmap_mode="r"), np.load(given.cohort / "records.npz")["position"]
    training = np.flatnonzero(np.load(given.cohort / "people.npz")["training"])
    for people in given.people:
        begun = time.time()
        everything = np.empty((given.records or stored.shape[0], people), dtype=stored.dtype)
        for record in range(everything.shape[0]):
            everything[record] = stored[record][training[:people]]
        print(f"read {everything.shape} in {time.time() - begun:.0f} s", flush=True)
        varies = everything.min(axis=1) < everything.max(axis=1)
        for spacing in given.spacings:
            places = position[: everything.shape[0]]
            length = float(places[-1] - places[0])
            chosen = np.flatnonzero(varies)
            if spacing:
                chosen = np.sort(np.random.default_rng(1).choice(chosen, min(chosen.size, round(length / spacing)), replace=False))
            places = places[chosen]
            # At a heritability of 1/2 the noise is as large as all prior variances together.
            omega = length / (GENOME * chosen.size)
            between = separated(sounded(everything[:, :SOUNDED][chosen]), 8192)
            for size in given.megabases:
                width = chosen.size * size * 1e6 / length
                equal = np.unique(np.searchsorted(places, np.linspace(places[0], places[-1] + 1, max(1, round(length / (size * 1e6))) + 1)))
                for kind, cuts in (("equal", equal), ("natural", priced(between, float(np.sum(np.diff(equal).astype(float) ** 2)), int(1.5 * width))[0])):
                    begun, counts = time.time(), {}
                    widths = np.diff(cuts)
                    for first, last in zip(cuts[:-1], cuts[1:]):
                        common, trace, largest = shared(products(everything[chosen[first:last]]))
                        bases = float(places[last - 1] - places[first] + 1) / 1e6
                        for strength in STRENGTHS:
                            scale, most = strength * omega, bearable(people, strength) * bases
                            room = np.maximum(1 - scale * largest, 1e-9)
                            counts.setdefault(f"g {strength:g}", []).append(needed(scale**2 * common / 4 / room, most))
                            counts.setdefault(f"g {strength:g}, over chance", []).append(needed((scale**2 * common / room - (scale * trace) ** 2 / people) / 4, most))
                    row = {
                        "codes": given.codes, "people": people, "bases_a_record": round(length / chosen.size), "megabases": size, "cuts": kind, "windows": int(widths.size), "records": int(chosen.size),
                        "narrowest": int(widths.min()), "widest": int(widths.max()), "crossing": round(float(between[cuts[1:-1]].sum()), 1), "seconds": round(time.time() - begun),
                    }
                    for name, each in counts.items():
                        each = np.array(each)
                        row[name] = {"sum_r": int(each.sum()), "largest_r": int(each.max()), "records_x_r": int(each @ widths), "share": round(float((people * each.sum() + each @ widths) / (people * chosen.size)), 4)}
                    print("WINDOWS", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
