"""Whether the exact evidence prefers one law of the effects to another, and where its slope points, from samples: regions of a large cohort.

    python -m benchmarks.averages.law_slopes regions COHORT OUT [--regions 64]
    python -m benchmarks.averages.law_slopes compare COHORT OUT PRIORS [--take 8] [--sweeps 1500] [--pairs main/true ...]

COHORT is a cohort of ``simulate.py`` with its own trait. ``regions`` writes what each region of as many records in a row says about the trait beyond the covariates: the records' products
with each other and with the trait, and the records of the people outside the fit. ``compare`` samples the effects of every ``--take``-th region with the law held.

Between the laws A and B lies the mixture (1 - l) A + l B. The slope of its exact log evidence in l is the posterior mean of the sum over the records of (B - A) / ((1 - l) A + l B) at their
effects; its integral from 0 to 1 is the difference of the two log evidences, and its values at 0 and 1 are the slopes with which either law points to the other. The same samples give the
slope for every record's log variance, 1/2 (E[effect^2 / variance] - 1), and so for whatever moves it: frequency, classes, annotations.

A slope has two errors: that of the sampling, from the halves of each chain, and that of the data, from how much the regions differ. A one-step estimate is the slope over the square of the
second, with one over the second as its standard error; it holds where the law is nearly right and the step small.

The laws: ``main`` and ``eighth`` are saved priors of the package (PRIORS/1-0.npz, learned on all records, and PRIORS/8-2.npz, on an eighth of them), ``true`` is what the trait was drawn from,
``act.3``, ``act1`` and ``act3`` let that percentage of the records act, all with one variance per standard deviation and with the true law's variance in all. ``normal:PLACE:WIDTH`` is a log-normal
with this middle and width of the log variance per standard deviation, on the nodes of ``main``. A name with ``*noise`` has the
variances of a fifth of the records, drawn at random, multiplied by 5, and all by what keeps their mean.

The noise of a region holds what the other regions explain. With ``--alone`` the true effects of all other regions are taken off first."""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks import simulate
from sv_pgs.compiled import compiled
from sv_pgs.scale_mixture_ep import class_log_density, prior_second_moment, scale_mixture_prior

TINY = 1e-7
"""A variance below this over a record's information is no effect."""
POINTS = 12
STRUCTURAL = 4
"""The first structural class of ``simulate.CLASSES``."""
LINK = 0.3
SEED = 20261217

Law = tuple[np.ndarray, np.ndarray]
"""Every record's variances and their weights [records, components]; the first component is no effect."""


@compiled(nogil=True, error_model="numpy")
def sampled(gram, products, omega, variance, weight, rate, pairs, effect, sweeps, burn, seed):
    """Gibbs sweeps over the effects, with exchanges between linked records after each: the mean effects, the mean of effect^2 over variance, and the two halves' means of the sum of ``rate`` over the components drawn. ``gram`` and ``products`` are over the noise."""
    np.random.seed(seed)
    count, size = variance.shape
    within, height, log_weight, inverse = np.empty((count, size)), np.empty((count, size)), np.empty((count, size)), np.empty((count, size))
    for j in range(count):
        for m in range(size):
            log = np.log(max(weight[j, m], 1e-300))
            within[j, m] = variance[j, m] / (1.0 + variance[j, m] * omega[j])
            height[j, m] = log - 0.5 * np.log1p(variance[j, m] * omega[j])
            log_weight[j, m], inverse[j, m] = log - 0.5 * np.log(variance[j, m]), 0.5 / variance[j, m]
    field, score = np.empty(count, np.float32), np.empty(size)
    mean, ratio, halves = np.zeros(count), np.zeros(count), np.zeros(2)
    kept = sweeps - burn
    for turn in range(sweeps):
        if turn % 100 == 0:
            exact = products.copy()
            for j in range(count):
                for i in range(count):
                    exact[i] -= gram[j, i] * effect[j]
            for i in range(count):
                field[i] = exact[i]
        slope = 0.0
        for j in range(count):
            shift = field[j] + omega[j] * effect[j]
            square, top = 0.5 * shift * shift, -1e300
            for m in range(size):
                score[m] = height[j, m] + within[j, m] * square
                top = max(top, score[m])
            total = 0.0
            for m in range(size):
                score[m] = np.exp(score[m] - top) if score[m] > top - 40.0 else 0.0
                total += score[m]
            if turn >= burn:
                centre, second = 0.0, 0.0
                for m in range(size):
                    part = score[m] / total
                    slope += part * rate[j, m]
                    centre += part * within[j, m]
                    second += part * (within[j, m] + (within[j, m] * shift) ** 2) * 2.0 * inverse[j, m]
                mean[j] += centre * shift
                ratio[j] += second
            reach, m = np.random.random() * total, 0
            while m < size - 1 and reach > score[m]:
                reach -= score[m]
                m += 1
            new = within[j, m] * shift + np.sqrt(within[j, m]) * np.random.standard_normal()
            step, row = np.float32(new - effect[j]), gram[j]
            effect[j] = new
            for i in range(count):
                field[i] -= row[i] * step
        if turn >= burn:
            halves[2 * (turn - burn) // kept] += slope
        for _proposal in range(count // 4 if pairs.shape[0] else 0):
            at = np.random.randint(pairs.shape[0])
            j, k = pairs[at, 0], pairs[at, 1]
            scale, sign = np.sqrt(omega[k] / omega[j]), 1.0 if gram[j, k] > 0 else -1.0
            new_j, new_k = sign * effect[k] * scale, sign * effect[j] / scale
            step_j, step_k = new_j - effect[j], new_k - effect[k]
            change = field[j] * step_j + field[k] * step_k - 0.5 * (omega[j] * step_j**2 + 2.0 * gram[j, k] * step_j * step_k + omega[k] * step_k**2)
            for r, value, way in ((j, new_j, 1.0), (k, new_k, 1.0), (j, effect[j], -1.0), (k, effect[k], -1.0)):
                top, total = -1e300, 0.0
                for m in range(size):
                    score[m] = log_weight[r, m] - inverse[r, m] * value * value
                    top = max(top, score[m])
                for m in range(size):
                    if score[m] > top - 40.0:
                        total += np.exp(score[m] - top)
                change += way * (top + np.log(total))
            if np.log(np.random.random()) < change:
                effect[j], effect[k] = new_j, new_k
                for i in range(count):
                    field[i] -= gram[j, i] * np.float32(step_j) + gram[k, i] * np.float32(step_k)
    return mean / kept, ratio / kept, 2.0 * halves / kept


@dataclass(frozen=True)
class Region:
    rows: np.ndarray
    gram: np.ndarray
    """Over the noise, as the products."""
    products: np.ndarray
    omega: np.ndarray
    pairs: np.ndarray
    held_out: np.ndarray
    """[records, people outside the fit], in the training people's standard deviations."""

    @classmethod
    def read(cls, file: Path, alone: bool) -> Region:
        kept = np.load(file)
        noise = float(kept["noise_alone" if alone else "noise"])
        gram = kept["gram"]
        diagonal = np.diag(gram).astype(np.float64)
        first, second = np.nonzero(np.triu(np.abs(gram) > LINK * np.sqrt(diagonal[:, None] * diagonal), 1))
        held_out = (kept["codes"].astype(np.float32) - kept["centre"][:, None]) / kept["deviation"][:, None]
        return cls(kept["rows"], np.ascontiguousarray(gram / noise, np.float32), kept["products_alone" if alone else "products"] / noise, diagonal / noise, np.stack([first, second], axis=1), held_out)


def training_basis(covariates: np.ndarray) -> np.ndarray:
    return np.linalg.qr(np.column_stack([np.ones(len(covariates)), covariates]))[0]


def beyond(basis: np.ndarray, values: np.ndarray) -> np.ndarray:
    return values - basis @ (basis.T @ values)


def write_regions(cohort: Path, out: Path, regions: int) -> None:
    codes, people, traits, records = np.load(cohort / "codes.npy", mmap_mode="r"), np.load(cohort / "people.npz"), np.load(cohort / "traits.npz"), np.load(cohort / "records.npz")
    training, test = np.flatnonzero(people["training"]), np.flatnonzero(~people["training"])
    basis, outside = training_basis(people["covariates"][training]), training_basis(people["covariates"][test])
    acting, own = np.flatnonzero(records["effect"]), np.zeros(test.size)
    for start in range(0, acting.size, 256):
        own += records["effect"][acting[start : start + 256]] @ (codes[acting[start : start + 256]][:, test].astype(np.float64) / simulate.CODES_PER_ALLELE)
    scale = float(np.polyfit(own, traits["genetic"][test], 1)[0])
    outcome, free = beyond(basis, traits["quantitative"][training].astype(np.float64)), training.size - basis.shape[1]
    others = traits["quantitative"][training] - traits["genetic"][training]
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "people.npz", genetic=beyond(outside, traits["genetic"][test].astype(np.float64)), basis=outside, scale=scale)
    basis32, spreads = basis.astype(np.float32), np.zeros(len(codes))
    for number, rows in enumerate(np.array_split(np.arange(len(codes)), regions)):
        raw = np.asarray(codes[rows[0] : rows[-1] + 1])
        values = raw[:, training].astype(np.float32)
        centre, deviation = values.mean(axis=1, dtype=np.float64), values.std(axis=1, dtype=np.float64)
        spreads[rows] = deviation
        used = deviation > 0
        rows, values, centre, deviation = rows[used], values[used], centre[used], deviation[used]
        values = (values - centre[:, None].astype(np.float32)) / deviation[:, None].astype(np.float32)
        effect = scale * records["effect"][rows] * deviation / simulate.CODES_PER_ALLELE
        alone = beyond(basis, others + effect @ values)
        values -= (values @ basis32) @ basis32.T
        np.savez(
            out / f"region{number}.npz", rows=rows, gram=values @ values.T, products=values @ outcome, products_alone=values @ alone, noise=outcome @ outcome / free,
            noise_alone=alone @ alone / free, centre=centre.astype(np.float32), deviation=deviation.astype(np.float32), codes=raw[used][:, test],
        )
        if number % 8 == 0:
            print("REGION", number, rows.size, int(np.count_nonzero(effect)), "acting", flush=True)
    np.savez(out / "records.npz", deviation=spreads / simulate.CODES_PER_ALLELE)


def true_law(records: dict[str, np.ndarray], deviation: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Every record's chance to act and its effect's variance per standard deviation if it does: what ``simulate.causal_effects`` draws from."""
    kind, weight = records["kind"], simulate.causal_weight(records["kind"], records["in_exon"])
    chance = np.minimum(np.count_nonzero(records["effect"]) * weight / weight.sum(), 1.0)
    power = (2.0 * records["frequency"] * (1.0 - records["frequency"])) ** simulate.FREQUENCY_POWER
    return chance, np.square(simulate.EFFECT_SCALE[kind] * scale * deviation) * power


def saved_law(file: Path, count: int) -> Law:
    """A saved prior of the package, over all records; one that it left out has no effect."""
    kept = np.load(file)
    prior = scale_mixture_prior(
        class_index=kept["class_index"], log_variance_offset=kept["offset"], annotation_design=np.zeros((kept["rows"].size, 0)), annotation_groups=(), nodes=kept["nodes"],
        floor=float(kept["reach"][0]), top=float(kept["reach"][1]),
    )
    density = np.exp(class_log_density(prior, kept["coefficients"][: prior.coefficient_size]))
    variance, weight = np.full((count, kept["nodes"].size), 1e-30), np.full((count, kept["nodes"].size), 1.0 / kept["nodes"].size)
    variance[kept["rows"]], weight[kept["rows"]] = np.exp(kept["offset"][:, None] + kept["nodes"]), density[kept["class_index"]]
    second = (variance * weight).sum(axis=1)[kept["rows"]]
    print("SAVED", file.name, json.dumps({"records": int(kept["rows"].size), "mean variance x records": float(second.sum()), "largest difference from the saved variance": float(np.abs(second / kept["variance"] - 1.0).max())}), flush=True)
    return variance, weight


def acting_law(chance: np.ndarray, variance: np.ndarray) -> Law:
    return np.stack([np.full(chance.size, 1e-30), variance], axis=1), np.stack([1.0 - chance, chance], axis=1)


def columns_of(records: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Columns of the records, centred: four that say nothing about any trait, exons, structural variants and frequency."""
    count, rng = records["kind"].size, np.random.default_rng([SEED, 8])
    spread = 2.0 * records["frequency"] * (1.0 - records["frequency"])
    columns = {
        "noise, a fifth": rng.random(count) < 0.2, "noise, 1 %": rng.random(count) < 0.01, "noise, normal": rng.standard_normal(count),
        "noise, smooth": np.convolve(rng.standard_normal(count + 199), np.ones(200) / np.sqrt(200), mode="valid"), "exon": records["in_exon"],
        "structural": records["kind"] >= STRUCTURAL, "log frequency": np.log(np.maximum(spread, 1e-12)),
    }
    return {name: values.astype(np.float64) - values.mean() for name, values in columns.items()}


def laws(cohort: Path, out: Path, priors: Path, asked: set[str]) -> tuple[dict[str, Law], dict[str, np.ndarray]]:
    """The laws over all records, and the columns whose slopes are asked for."""
    records, scale = dict(np.load(cohort / "records.npz")), float(np.load(out / "people.npz")["scale"])
    count, rng = records["kind"].size, np.random.default_rng([SEED, 7])
    chance, variance = true_law(records, np.load(out / "records.npz")["deviation"], scale)
    noise = rng.random(count) < 0.2
    found = {"main": saved_law(priors / "1-0.npz", count), "eighth": saved_law(priors / "8-2.npz", count), "true": acting_law(chance, np.maximum(variance, 1e-30))}
    whole = float(chance @ variance)
    print("TRUE", json.dumps({"expected variance": whole, "acting": float(chance.sum()), "scale": scale}), flush=True)
    for name, share in (("act.3", 0.003), ("act1", 0.01), ("act3", 0.03)):
        found[name] = acting_law(np.full(count, share), np.full(count, whole / count / share))
    nodes = np.load(priors / "1-0.npz")["nodes"]
    for name in asked:
        if name.startswith("normal:"):
            middle, width = map(float, name.split(":")[1:])
            weight = np.exp(-0.5 * np.square((nodes - middle) / width))
            found[name] = np.tile(np.exp(nodes), (count, 1)), np.tile(weight / weight.sum(), (count, 1))
    for name in ("main", "true"):
        found[f"{name}*noise"] = found[name][0] * np.where(noise, 5.0, 1.0)[:, None] / np.where(noise, 5.0, 1.0).mean(), found[name][1]
    return found, {"level": np.ones(count), **columns_of(records)}


def pooled(law: Law, rows: np.ndarray, omega: np.ndarray) -> Law:
    """``law`` for some records, with all components too small to be seen in one."""
    variance, weight = law[0][rows], law[1][rows]
    small, nothing = variance * omega[:, None] < TINY, TINY / omega[:, None]
    seen = np.any(~small & (weight > 1e-13), axis=0)
    return np.concatenate([nothing, np.maximum(variance[:, seen], nothing)], axis=1), np.concatenate([np.where(small, weight, 0.0).sum(axis=1, keepdims=True), np.where(small, 0.0, weight)[:, seen]], axis=1)


def between(first: Law, second: Law, at: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mixture at ``at`` strictly between two laws, and each component's d log weight / d at."""
    nothing = (1.0 - at) * first[1][:, :1] + at * second[1][:, :1]
    of_nothing = np.divide(second[1][:, :1] - first[1][:, :1], nothing, out=np.zeros_like(nothing), where=nothing > 0.0)
    rates = of_nothing, np.full(first[1][:, 1:].shape, -1.0 / (1.0 - at)), np.full(second[1][:, 1:].shape, 1.0 / at)
    return np.concatenate([first[0], second[0][:, 1:]], axis=1), np.concatenate([nothing, (1.0 - at) * first[1][:, 1:], at * second[1][:, 1:]], axis=1), np.concatenate(rates, axis=1)


def told(parts: np.ndarray) -> dict:
    """The regions' sum, its error from their scatter, and what one step makes of it."""
    total, error = float(parts.sum()), float(parts.std(ddof=1) * np.sqrt(parts.size))
    return {"slope": round(total, 2), "error": round(error, 2), "over it": round(total / error, 1), "step": round(total / error**2, 3), "step's error": round(1.0 / error, 3)}


def compare(cohort: Path, out: Path, priors: Path, take: int, sweeps: int, pairs: list[tuple[str, str]], alone: bool, workers: int) -> None:
    began = time.perf_counter()
    every, columns = laws(cohort, out, priors, {name for pair in pairs for name in pair})
    files = [out / f"region{number}.npz" for number in range(take // 2, sum(1 for _ in out.glob("region*.npz")), take)]
    regions = [Region.read(file, alone) for file in files]
    people = np.load(out / "people.npz")
    print("READ", len(regions), "regions,", sum(region.rows.size for region in regions), "records,", f"{time.perf_counter() - began:.0f} s", flush=True)
    middle = (np.arange(POINTS) + 0.5) / POINTS
    ladder = [(1e-9, 0.0), (1.0 - 1e-9, 0.0), *zip(3.0 * middle**2 - 2.0 * middle**3, 6.0 * middle * (1.0 - middle) / POINTS)]
    burn = sweeps // 5

    def one(work):
        number, a, b, at, copy = work
        region = regions[number]
        variance, weight, rate = between(pooled(every[a], region.rows, region.omega), pooled(every[b], region.rows, region.omega), ladder[at][0])
        effect = np.zeros(region.rows.size)
        return sampled(region.gram, region.products, region.omega, variance, weight, rate, region.pairs, effect, sweeps, burn, 100_000 * copy + 100 * number + at)

    def scored(means: list[np.ndarray]) -> float:
        score = beyond(people["basis"], sum(mean @ region.held_out for mean, region in zip(means, regions)))
        return round(float(np.corrcoef(score, people["genetic"])[0, 1] ** 2), 4)

    shown: set[str] = set()
    with ThreadPoolExecutor(workers) as pool:
        for a, b in pairs:
            work = [(number, a, b, at, copy) for number in range(len(regions)) for at in range(len(ladder)) for copy in range(2 if at < 2 else 1)]
            found = dict(zip(work, pool.map(one, work)))
            halves = np.array([[found[number, a, b, at, 0][2] for at in range(2, len(ladder))] for number in range(len(regions))])
            weights = np.array([weight for _at, weight in ladder[2:]])
            gains = halves.mean(axis=2) @ weights
            sampling = float(np.sqrt(np.square((halves[:, :, 0] - halves[:, :, 1]) / 2.0 * weights).sum()))
            row = {"log evidence": round(float(gains.sum()), 2), "its sampling error": round(sampling, 2), "its error from the regions": round(float(gains.std(ddof=1) * np.sqrt(gains.size)), 2), "regions above 0": int((gains > 0).sum())}
            for at, name in ((0, f"slope at {a}"), (1, f"slope at {b}")):
                ends = np.array([[found[number, a, b, at, copy][2].mean() for copy in (0, 1)] for number in range(len(regions))])
                row[name] = {**told(ends.mean(axis=1)), "sampling error": round(float(np.sqrt(np.square((ends[:, 0] - ends[:, 1]) / 2.0).sum())), 2)}
            print("PAIR", f"{a} to {b}", json.dumps(row), f"[{time.perf_counter() - began:.0f} s]", flush=True)
            for at, name in ((0, a), (1, b)):
                if name in shown:
                    continue
                shown.add(name)
                ends = [[found[number, a, b, at, copy] for number in range(len(regions))] for copy in (0, 1)]
                means = [[own[0] for own in chain] for chain in ends]
                size = [0.5 * (0.5 * (first[1] + second[1]) - 1.0) for first, second in zip(*ends)]
                slopes = {column: told(np.array([own @ values[region.rows] for own, region in zip(size, regions)])) for column, values in columns.items()}
                print("LAW", name, json.dumps({"r2": scored([0.5 * (x + y) for x, y in zip(*means)]), "of each chain": [scored(chain) for chain in means], "log variance": slopes}), flush=True)
    print("DONE", f"{time.perf_counter() - began:.0f} s", flush=True)


PAIRS = ("main/true", "main/act1", "main/act3", "main/act.3", "main/main*noise", "true/true*noise", "main/eighth")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("regions", "compare"))
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("priors", type=Path, nargs="?")
    parser.add_argument("--regions", type=int, default=64)
    parser.add_argument("--take", type=int, default=1)
    parser.add_argument("--sweeps", type=int, default=1500)
    parser.add_argument("--pairs", nargs="+", default=PAIRS)
    parser.add_argument("--alone", action="store_true")
    given = parser.parse_args()
    if given.step == "regions":
        write_regions(given.cohort, given.out, given.regions)
    else:
        compare(given.cohort, given.out, given.priors, given.take, given.sweeps, [tuple(pair.split("/")) for pair in given.pairs], given.alone, len(os.sched_getaffinity(0)))


if __name__ == "__main__":
    main()
