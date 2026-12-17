"""How many directions of the people do windows of the genome need, cut at equal distances or where LD ends? The rows of ``results/window_directions``.

    uv run python -m benchmarks.window_directions COHORT [--people N ...] [--megabases W ...] [--spacings B ...] [--codes FILE] [--without COLUMN]

COHORT is a folder of ``benchmarks.simulate``, or one with codes [records, people] and the records' ``position`` in records.npz. FILE is another file
of the same people there, such as their genotypes without the errors of imputation; COLUMN of records.npz marks records to leave out, such as those
that were typed and not imputed. A window's records are U L' + E: U holds the r leading directions of the people, E what each record keeps for itself.
Were a log determinant part of the evidence, it would need what the remainders have in common. With R the products of the remainders of different
records, omega the prior variance over the noise, f^2 = sum_{i != j} (omega R_ij)^2 and eta the largest eigenvalue of omega R, the evidence is off by at
most f^2 / (4 (1 - eta)) nats once the first-order term is measured. Of f^2, unrelated records share (omega tr R)^2 / N by chance among N people, in a
window as between windows; that is known and can be added for all the genome at once, so it is taken out here and left in under ``with chance``. r is
the smallest number of directions from which on the rest stays below the window's share, by length, of what a fit can bear: its gain left at a state
may be off by 1/128 nats in all. The part left out goes with the variance squared, so this is f^2 / 4 <= sqrt(H) / 16 over the genome, H the curvature
of the evidence in the log variance (``BEARABLE``).
A prior of strength g spreads g times the noise evenly over the records of a genome of 3e9 bases: .3 is a yes/no trait with 10% cases and a heritability
of 1/2 of its liability, 1 a quantitative trait with a heritability of 1/2.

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
STRENGTHS = (0.3, 1.0)
BEARABLE = {12_000: (8.7e-5, 1.8e-4), 100_000: (6.0e-4, 1.1e-3)}
"""Nats for each megabase that f^2 / 4 may have, by people and for each of STRENGTHS: sqrt(H) / 16 over the genome, H = sum_k (w_k / (T + w_k))^2 / 2 the
curvature of the evidence in the log variance. w_k = g N l_k / P, l_k the eigenvalues of the LD of the P records from 1% on in 2,590 unrelated people of
all ancestries (``independent_pieces``: 208,000 pieces); T = 1 + sum_k w_k / (1 + w_k / T) / N is the noise with what the other windows add to it."""


def bearable(people: int, strength: float) -> float:
    """The limit at the nearest number of people that was measured, in proportion to the people."""
    nearest = min(BEARABLE, key=lambda size: abs(np.log(size / people)))
    return BEARABLE[nearest][STRENGTHS.index(strength)] * people / nearest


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
    parser.add_argument("--without")
    given = parser.parse_args()
    stored, records = np.load(given.cohort / given.codes, mmap_mode="r"), np.load(given.cohort / "records.npz")
    rows = np.flatnonzero(~records[given.without].astype(bool)) if given.without else np.arange(stored.shape[0])
    rows = rows[: given.records]
    position = records["position"][rows]
    listed = given.cohort / "people.npz"
    training = np.flatnonzero(np.load(listed)["training"]) if listed.exists() else np.arange(stored.shape[1])
    for people in given.people:
        begun = time.time()
        everything = np.empty((rows.size, people), dtype=stored.dtype)
        for record in range(everything.shape[0]):
            everything[record] = stored[rows[record]][training[:people]]
        print(f"read {everything.shape} in {time.time() - begun:.0f} s", flush=True)
        varies = everything.min(axis=1) < everything.max(axis=1)
        for spacing in given.spacings:
            places = position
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
                            counts.setdefault(f"g {strength:g}", []).append(needed((scale**2 * common - (scale * trace) ** 2 / people) / 4 / room, most))
                            counts.setdefault(f"g {strength:g}, with chance", []).append(needed(scale**2 * common / 4 / room, most))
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
