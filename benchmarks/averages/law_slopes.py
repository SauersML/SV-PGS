"""Whether the exact evidence prefers one law of the effects to another, and where its slope points, from samples: regions of a large cohort.

    python -m benchmarks.averages.law_slopes regions COHORT OUT [--regions 64]
    python -m benchmarks.averages.law_slopes compare COHORT OUT [--data all|alone|clean] [--take 8] [--sweeps 1500] [--pairs main/true ...]

COHORT is a cohort of ``simulate.py`` with its own trait. ``regions`` writes what each region of as many records in a row says about the trait beyond the covariates: the records' products
with each other and with the trait, and the records of the people outside the fit. ``compare`` samples the effects of every ``--take``-th region with the law held.

Between the laws A and B lies the mixture (1 - l) A + l B. The slope of its exact log evidence in the log odds of l is the sum over the records of the posterior probability that B gave the effect, less l;
its integral over all log odds is the difference of the two log evidences. A record that gains K nats does so between the log odds -K and 0, so the path goes as far as a region's largest product with the trait asks for (``path``).
Over l (1 - l) and at either end these are the slopes in l itself, with which either law points to the other. The same samples give the
slope for every record's log variance, 1/2 (E[effect^2 / variance] - 1), and so for whatever moves it: frequency, classes, annotations.

A slope has two errors: that of the sampling, from the halves of each chain, and that of the data, from how much the regions differ. A one-step estimate is the slope over the square of the
second, with one over the second as its standard error; it holds where the law is nearly right and the step small.

The laws: ``normal:PLACE:WIDTH`` is a log-normal with this middle and width where the package's prior has them: a record's log variance per standard deviation is that plus its ``placed``, so it is one law of the effects
per allele. ``main`` is the one that the package learned, ``true`` is what the trait was drawn from,
``act.3``, ``act1`` and ``act3`` let that percentage of the records act, all with one variance per standard deviation and with the true law's variance in all. A name with ``*noise`` has the
variances of a fifth of the records, drawn at random, multiplied by 5, and all by what keeps their mean.

The noise of a region holds what the other regions explain. ``--data alone``: the true genetic value less this region's own part is taken off first. ``--data clean``: the trait is drawn anew in each region from the
same effects of the same dosages, so that nothing but the model is in it: no other regions, no linked record outside, no genotype that a dosage misses."""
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
from sv_pgs.imputation_reliability import standardized_terms

TINY = 1e-7
"""A variance below this over a record's information is no effect."""
STEP = 2.0
"""Of a path, in the log odds."""
END = 20.0
"""The log odds that count as the end of a path."""
STRUCTURAL = 4
"""The first structural class of ``simulate.CLASSES``."""
LINK = 0.3
CLEAN_NOISE = 0.95
MAIN = (-21.4, 4.2)
NODES = np.arange(-44.0, 11.0, 1.0)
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
    def read(cls, file: Path, data: str, effects: np.ndarray) -> Region:
        """``effects``: every record's true one, per standard deviation."""
        kept = np.load(file)
        gram = kept["gram"]
        if data == "clean":
            noise, rows, whole = CLEAN_NOISE, kept["rows"], gram.astype(np.float64)
            root = np.linalg.cholesky(whole + 1e-4 * np.diag(np.diag(whole)))
            products = whole @ effects[rows] + np.sqrt(noise) * root @ np.random.default_rng([SEED, 9, int(rows[0])]).standard_normal(rows.size)
        else:
            products, noise = (kept[name + ("_alone" if data == "alone" else "")] for name in ("products", "noise"))
        diagonal = np.diag(gram).astype(np.float64)
        first, second = np.nonzero(np.triu(np.abs(gram) > LINK * np.sqrt(diagonal[:, None] * diagonal), 1))
        held_out = (kept["codes"].astype(np.float32) - kept["centre"][:, None]) / kept["deviation"][:, None]
        return cls(kept["rows"], np.ascontiguousarray(gram / np.float32(noise), np.float32), products / noise, diagonal / noise, np.stack([first, second], axis=1), held_out)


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


def placed(deviation: np.ndarray) -> np.ndarray:
    """The package's own offset of every record's log variance per standard deviation, from the records' standard deviations in alleles; a record that doesn't vary has none."""
    found, varies = np.zeros(deviation.size), deviation > 0.0
    found[varies] = standardized_terms(deviation[varies], np.ones(np.count_nonzero(varies)), np.zeros(np.count_nonzero(varies)))[0]
    return found


def normal_law(middle: float, width: float, offset: np.ndarray) -> Law:
    weight = np.exp(-0.5 * np.square((NODES - middle) / width))
    return np.exp(NODES + offset[:, None]), np.tile(weight / weight.sum(), (offset.size, 1))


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


def read_regions(records: dict[str, np.ndarray], out: Path, data: str, take: int, pool: ThreadPoolExecutor) -> list[Region]:
    effects = float(np.load(out / "people.npz")["scale"]) * records["effect"] * np.load(out / "records.npz")["deviation"]
    return list(pool.map(lambda number: Region.read(out / f"region{number}.npz", data, effects), range(take // 2, sum(1 for _ in out.glob("region*.npz")), take)))


def laws(cohort: Path, out: Path, asked: set[str]) -> tuple[dict[str, Law], dict[str, np.ndarray]]:
    """The laws over all records, and the columns whose slopes are asked for."""
    records, scale = dict(np.load(cohort / "records.npz")), float(np.load(out / "people.npz")["scale"])
    count, rng = records["kind"].size, np.random.default_rng([SEED, 7])
    deviation = np.load(out / "records.npz")["deviation"]
    chance, variance = true_law(records, deviation, scale)
    offset = placed(deviation)
    noise = rng.random(count) < 0.2
    found = {"main": normal_law(*MAIN, offset), "true": acting_law(chance, np.maximum(variance, 1e-30))}
    whole = float(chance @ variance)
    print("TRUE", json.dumps({"expected variance": whole, "acting": float(chance.sum()), "scale": scale}), flush=True)
    for name, share in (("act.3", 0.003), ("act1", 0.01), ("act3", 0.03)):
        found[name] = acting_law(np.full(count, share), np.full(count, whole / count / share))
    found |= {name: normal_law(*map(float, name.split(":")[1:]), offset) for name in asked if name.startswith("normal:")}
    for name in ("main", "true"):
        found[f"{name}*noise"] = found[name][0] * np.where(noise, 5.0, 1.0)[:, None] / np.where(noise, 5.0, 1.0).mean(), found[name][1]
    varies = deviation > 0.0
    print("EXPECTED variance in all", json.dumps({name: round(float((law[0] * law[1])[varies].sum()), 4) for name, law in found.items()}), flush=True)
    return found, {"level": np.ones(count), **columns_of(records)}


def pooled(law: Law, rows: np.ndarray, omega: np.ndarray) -> Law:
    """``law`` for some records, with all components too small to be seen in one."""
    variance, weight = law[0][rows], law[1][rows]
    small, nothing = variance * omega[:, None] < TINY, TINY / omega[:, None]
    seen = np.any(~small & (weight > 1e-13), axis=0)
    return np.concatenate([nothing, np.maximum(variance[:, seen], nothing)], axis=1), np.concatenate([np.where(small, weight, 0.0).sum(axis=1, keepdims=True), np.where(small, 0.0, weight)[:, seen]], axis=1)


def between(first: Law, second: Law, odds: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mixture of two laws at these log odds of the second, and each component's d log weight / d log odds."""
    share, rest = 1.0 / (1.0 + np.exp(-odds)), 1.0 / (1.0 + np.exp(odds))
    nothing = rest * first[1][:, :1] + share * second[1][:, :1]
    of_nothing = np.divide(share * rest * (second[1][:, :1] - first[1][:, :1]), nothing, out=np.zeros_like(nothing), where=nothing > 0.0)
    rates = of_nothing, np.full(first[1][:, 1:].shape, -share), np.full(second[1][:, 1:].shape, rest)
    return np.concatenate([first[0], second[0][:, 1:]], axis=1), np.concatenate([nothing, rest * first[1][:, 1:], share * second[1][:, 1:]], axis=1), np.concatenate(rates, axis=1)


def path(products: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Log odds ``STEP`` apart, as far to both sides as one record's log evidence can differ between two laws: at most half its squared product with the trait over its precision."""
    reach = 0.6 * float(np.max(np.square(products) / omega)) + 8.0
    return STEP * np.arange(-np.ceil(reach / STEP), np.ceil(reach / STEP) + 1.0)


def told(parts: np.ndarray) -> dict:
    """The regions' sum, its error from their scatter, and what one step makes of it."""
    total, error = float(parts.sum()), float(parts.std(ddof=1) * np.sqrt(parts.size))
    return {"slope": round(total, 2), "error": round(error, 2), "over it": round(total / error, 1), "step": round(total / error**2, 3), "step's error": round(1.0 / error, 3)}


def compare(cohort: Path, out: Path, data: str, take: int, sweeps: int, pairs: list[tuple[str, str]], workers: int) -> None:
    began = time.perf_counter()
    every, columns = laws(cohort, out, {name for pair in pairs for name in pair})
    with ThreadPoolExecutor(8) as pool:
        regions = read_regions(dict(np.load(cohort / "records.npz")), out, data, take, pool)
    people = np.load(out / "people.npz")
    print("READ", data, len(regions), "regions,", sum(region.rows.size for region in regions), "records,", f"{time.perf_counter() - began:.0f} s", flush=True)
    ladders = [np.concatenate([[-END, END], path(region.products, region.omega)]) for region in regions]
    end, burn = 1.0 / (1.0 + np.exp(END)), sweeps // 5

    def one(work):
        number, a, b, at, copy = work
        region = regions[number]
        variance, weight, rate = between(pooled(every[a], region.rows, region.omega), pooled(every[b], region.rows, region.omega), ladders[number][at])
        effect = np.zeros(region.rows.size)
        return sampled(region.gram, region.products, region.omega, variance, weight, rate, region.pairs, effect, sweeps, burn, 100_000 * copy + 100 * number + at)

    def scored(means: list[np.ndarray]) -> float:
        score = beyond(people["basis"], sum(mean @ region.held_out for mean, region in zip(means, regions)))
        return round(float(np.corrcoef(score, people["genetic"])[0, 1] ** 2), 4)

    shown: set[str] = set()
    with ThreadPoolExecutor(workers) as pool:
        for a, b in pairs:
            work = [(number, a, b, at, copy) for number in range(len(regions)) for at in range(len(ladders[number])) for copy in range(2 if at < 2 else 1)]
            found = dict(zip(work, pool.map(one, work)))
            halves = [STEP * np.array([found[number, a, b, at, 0][2] for at in range(2, len(ladder))]) for number, ladder in enumerate(ladders)]
            gains = np.array([own.mean(axis=1).sum() for own in halves])
            sampling = float(np.sqrt(sum(np.square((own[:, 0] - own[:, 1]) / 2.0).sum() for own in halves)))
            row = {"log evidence": round(float(gains.sum()), 2), "its sampling error": round(sampling, 2), "its error from the regions": round(float(gains.std(ddof=1) * np.sqrt(gains.size)), 2), "regions above 0": int((gains > 0).sum())}
            for at, name in ((0, f"slope at {a}"), (1, f"slope at {b}")):
                ends = np.array([[found[number, a, b, at, copy][2].mean() for copy in (0, 1)] for number in range(len(regions))]) / (end * (1.0 - end))
                row[name] = {**told(ends.mean(axis=1)), "sampling error": round(float(np.sqrt(np.square((ends[:, 0] - ends[:, 1]) / 2.0).sum())), 2)}
            row["each region"] = np.round(gains, 1).tolist()
            print("PAIR", data, f"{a} to {b}", json.dumps(row), f"[{time.perf_counter() - began:.0f} s]", flush=True)
            for at, name in ((0, a), (1, b)):
                if name in shown:
                    continue
                shown.add(name)
                ends = [[found[number, a, b, at, copy] for number in range(len(regions))] for copy in (0, 1)]
                means = [[own[0] for own in chain] for chain in ends]
                size = [0.5 * (0.5 * (first[1] + second[1]) - 1.0) for first, second in zip(*ends)]
                slopes = {column: told(np.array([own @ values[region.rows] for own, region in zip(size, regions)])) for column, values in columns.items()}
                print("LAW", data, name, json.dumps({"r2": scored([0.5 * (x + y) for x, y in zip(*means)]), "of each chain": [scored(chain) for chain in means], "log variance": slopes}), flush=True)
    print("DONE", f"{time.perf_counter() - began:.0f} s", flush=True)


PAIRS = ("main/true", "main/act1", "main/act3", "main/act.3", "main/main*noise", "true/true*noise", "main/normal:-17.1:3", "main/normal:-19.9:4.2", "main/normal:-18.4:4.2", "main/normal:-15.6:3", "main/normal:-18.6:3")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("regions", "compare"))
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--regions", type=int, default=64)
    parser.add_argument("--take", type=int, default=1)
    parser.add_argument("--sweeps", type=int, default=1500)
    parser.add_argument("--pairs", nargs="+", default=PAIRS)
    parser.add_argument("--data", nargs="+", choices=("all", "alone", "clean"), default=["all"])
    given = parser.parse_args()
    if given.step == "regions":
        write_regions(given.cohort, given.out, given.regions)
    else:
        for data in given.data:
            compare(given.cohort, given.out, data, given.take, given.sweeps, [tuple(pair.split("/")) for pair in given.pairs], len(os.sched_getaffinity(0)))


if __name__ == "__main__":
    main()
