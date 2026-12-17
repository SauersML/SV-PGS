"""What annotations and the structural variants' own variance bring at full size, against the best score anybody can make there.

    python -m benchmarks.full_size cohort SOURCE COHORT [--draws 3] [--people N --records M]
    python -m benchmarks.full_size perfect COHORT OUT.tsv [--traits NAME...] [--sweeps 2000] [--chains 2] [--workers 32]
    python -m benchmarks.full_size judge COHORT OUT.tsv TRAIT LABEL SCORES.npz
    python -m benchmarks.full_size table OUT.tsv...

SOURCE is a cohort of ``simulate.py``. COHORT has its people and genotypes, annotations of its own and new traits, in the form that ``run_commit.py``
stores, fits and scores.

A record acts with probability p_j, and its effect per allele is then N(0, v_j). The expected variance p_j v_j is a product of factors: ``SV_FACTOR``
for a structural variant (the median over 105 traits of Nguyen et al. 2026, a preprint), the genotype's variance to the power -.38 (Schoech et al. 2019), and one for each
annotation of ``USEFUL``. The square root of a factor raises p_j and the other root v_j; frequency is in v_j alone. The annotations of ``USELESS``
have no factor, though two of them go along with exons. One record in ``ONE_IN`` acts on average. Traits are drawn from exactly this prior, so
``perfect`` is the posterior mean under it: no score from the same people is better on average.

``perfect`` samples with exact zeros (``prior_study.ceiling``) under three states of knowledge:

- ``all``: every p_j and v_j.
- ``no annotation``: the factors of structural variants and frequency, with each kind's mean share and size.
- ``one law``: one share and one size per allele for all records.

``all`` less ``no annotation`` is what the annotations could bring, and ``no annotation`` less ``one law`` what the other two could. A disease is taken
as the linear model of 0 and 1, close to the logistic one for effects this small, but not exactly the best.

``r2`` and ``slope`` are with the true genetic value of the people outside the fit, beyond the covariates.
"""
from __future__ import annotations

import argparse
import csv
import json
import resource
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import norm

from benchmarks.compare_commits import beyond, score_beyond
from benchmarks.prior_study.ceiling import ALL_GIVEN, linked, posterior_mean
from benchmarks.prior_study.tagging import products
from benchmarks.simulate import CODES_PER_ALLELE, with_cases

SEED = 20261217
STRUCTURAL = 4
"""The first structural class of ``simulate.CLASSES``."""
SV_FACTOR, FREQUENCY_POWER, ONE_IN = 9.0, -0.38, 100
USEFUL = {"in_exon": 7.0, "conserved": 13.0, "activity": 2.0}
"""The factor of a record that has it; of ``activity``, a number, the factor per standard deviation."""
USELESS = ("in_gene", "log_tss_distance", "noise_smooth", "noise_normal", "noise_common", "noise_rare")
CONSERVED, COMMON, RARE = 0.026, 0.2, 0.01
"""The share of records that have each of the drawn yes/no annotations."""
REACH = 50_000
"""The distance in base pairs over which a smooth annotation's correlation falls to 1/e."""
TRAITS = {"measured": (0.05, None), "weak": (0.01, None), "cases5": (0.05, 0.05)}
"""Expected heritability beyond the covariates, on the liability scale for a disease, and the share of cases."""
KNOWN = ("all", "no annotation", "one law")
COLUMNS = ("trait", "seed", "people", "records", "method", "r2", "slope", "chains", "acting", "seconds")
ROUNDING = 1e-5
"""The share of a record's own sum of squares that single precision can't tell from zero."""


def smooth(position: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A stationary normal process along the genome."""
    kept, fresh = np.exp(-np.diff(position, prepend=position[0]) / REACH), rng.standard_normal(position.size)
    values = np.empty(position.size)
    last = 0.0
    for j in range(position.size):
        last = values[j] = fresh[j] if j == 0 else kept[j] * last + np.sqrt(1.0 - kept[j] ** 2) * fresh[j]
    return values


def annotated(records: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
    count, position = records["kind"].size, records["position"]
    drawn = {"conserved": rng.random(count) < CONSERVED, "activity": smooth(position, rng), "noise_smooth": smooth(position, rng), "noise_normal": rng.standard_normal(count),
             "noise_common": rng.random(count) < COMMON, "noise_rare": rng.random(count) < RARE}
    return {**records, **drawn, "annotation_names": np.array([*USEFUL, *USELESS])}


def law(records: dict[str, np.ndarray], known: str, spread: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every record's chance to act and the variance of its effect per allele if it does, before the trait's scale."""
    structural, count = records["kind"] >= STRUCTURAL, records["kind"].size
    factor = np.where(structural, SV_FACTOR, 1.0)
    for name, strength in USEFUL.items():
        factor = factor * strength ** records[name].astype(np.float64)
    root = np.sqrt(factor)
    chance = np.minimum(root * count / ONE_IN / root.sum(), 1.0)
    size, by_frequency = root.copy(), np.maximum(spread, 1e-12) ** FREQUENCY_POWER
    if known == "all":
        return chance, size * by_frequency
    groups = [structural, ~structural] if known == "no annotation" else [np.ones(count, dtype=bool)]
    if known == "one law":
        size, by_frequency = size * by_frequency, np.ones(count)
    for group in groups:
        mean = (chance[group] * size[group]).sum() / chance[group].sum()
        chance[group], size[group] = chance[group].mean(), mean
    return chance, size * by_frequency


def pieces(count: int, size: int = 512) -> Iterator[slice]:
    return (slice(start, min(start + size, count)) for start in range(0, count, size))


def spreads(codes: np.ndarray, covariates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each record's variance per allele over the people, and what the covariates leave of it."""
    root = np.linalg.qr(np.column_stack([np.ones(len(covariates)), covariates]))[0].astype(np.float32)
    plain, left = [], []
    for piece in pieces(len(codes)):
        values = codes[piece].astype(np.float32) / CODES_PER_ALLELE
        values -= values.mean(axis=1, keepdims=True)
        square = np.square(values).sum(axis=1, dtype=np.float64)
        plain.append(square / values.shape[1])
        left.append(np.maximum(square - np.square(values @ root).sum(axis=1, dtype=np.float64), 0.0) / values.shape[1])
    return np.concatenate(plain), np.concatenate(left)


def cohort(source: Path, out: Path, draws: int, people: int | None, count: int | None) -> None:
    records, crowd = dict(np.load(source / "records.npz")), dict(np.load(source / "people.npz"))
    codes, total = np.load(source / "codes.npy", mmap_mode="r"), records["kind"].size
    out.mkdir(parents=True)
    if people or count:
        kept = np.sort(np.concatenate([np.flatnonzero(crowd["training"])[:people], np.flatnonzero(~crowd["training"])]))
        codes = np.take(np.asarray(codes[:count]), kept, axis=1)
        np.save(out / "codes.npy", codes)
        records = {name: values[:count] if values.shape[:1] == (total,) else values for name, values in records.items()}
        crowd = {name: values[kept] if values.shape[:1] == crowd["training"].shape else values for name, values in crowd.items()}
    else:
        (out / "codes.npy").symlink_to((source / "codes.npy").resolve())
        codes = np.asarray(codes)
    records = annotated(records, np.random.default_rng([SEED, 0]))
    spread, left = spreads(codes, crowd["covariates"])
    chance, size = law(records, "all", spread)
    unit = 1.0 / float(chance @ (size * left))  # so that the genetic value's expected variance beyond the covariates is 1
    np.savez(out / "records.npz", **records)
    np.savez(out / "people.npz", **crowd)
    np.savez(out / "law.npz", spread=spread, left=left, unit=unit)
    traits, effects = {}, {}
    for index, (kind, (heritability, cases)) in enumerate(TRAITS.items()):
        for seed in range(draws):
            rng, name = np.random.default_rng([SEED, 1, index, seed]), f"{kind}_{seed}"
            acting = np.flatnonzero(rng.random(chance.size) < chance)
            effect = rng.standard_normal(acting.size) * np.sqrt(heritability * unit * size[acting])
            genetic = np.zeros(codes.shape[1])
            for piece in pieces(acting.size):
                genetic += effect[piece] @ (codes[acting[piece]].astype(np.float32) / CODES_PER_ALLELE)
            genetic -= genetic.mean()
            values = genetic + 0.2 * crowd["covariates"][:, 0] + 0.2 * (crowd["covariates"][:, 1] - 0.5) + np.sqrt(1.0 - heritability) * rng.standard_normal(genetic.size)
            traits |= {name: values if cases is None else with_cases(values, cases), f"genetic_{name}": genetic}
            effects |= {f"record_{name}": acting, f"effect_{name}": effect}
            shares = {what: float(np.square(effect[has]) @ left[acting[has]] / (np.square(effect) @ left[acting])) for what, has in
                      {"SVs": records["kind"][acting] >= STRUCTURAL, **{other: records[other][acting].astype(bool) for other in ("in_exon", "conserved")}}.items()}
            print("TRAIT", name, json.dumps({"acting": int(acting.size), "variance beyond the covariates": float(beyond(crowd["covariates"], genetic).var()), "share of": shares}), flush=True)
    np.savez(out / "traits.npz", **traits)
    np.savez(out / "effects.npz", **effects)


def judged(folder: Path, trait: str, score: np.ndarray) -> tuple[float, float]:
    """r2 and slope of the true genetic value on a score of the people outside the fit."""
    people = np.load(folder / "people.npz")
    test = ~people["training"]
    covariates, truth = people["covariates"][test], np.load(folder / "traits.npz")[f"genetic_{trait}"][test]
    truth, score = beyond(covariates, truth), score_beyond(covariates, score)
    square = float(score @ score)
    return (float(score @ truth) ** 2 / (square * float(truth @ truth)), float(score @ truth) / square) if square else (0.0, 0.0)


def write(out: Path, row: dict) -> None:
    fresh = not out.exists()
    with open(out, "a", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, delimiter="\t", lineterminator="\n")
        if fresh:
            writer.writeheader()
        writer.writerow(row)
    print(row, flush=True)


def perfect(folder: Path, out: Path, names: list[str] | None, sweeps: int, chains: int, workers: int) -> None:
    records, people, traits = dict(np.load(folder / "records.npz")), np.load(folder / "people.npz"), np.load(folder / "traits.npz")
    names = names or [name for name in traits.files if not name.startswith("genetic_")]
    training, given = np.flatnonzero(people["training"]), np.load(folder / "law.npz")
    codes = np.load(folder / "codes.npy")
    held = np.take(codes, np.flatnonzero(~people["training"]), axis=1).astype(np.float32) / CODES_PER_ALLELE
    codes = np.take(codes, training, axis=1)
    began = time.perf_counter()
    covariates = np.column_stack([np.ones(training.size), people["covariates"][training]])
    gram, scores = products(codes, np.array([traits[name][training] for name in names]), covariates, np.float32, ROUNDING)
    del codes
    print(f"products after {time.perf_counter() - began:.0f} s", flush=True)
    bounds, partners = linked(gram)
    print(f"{partners.size / len(gram):.1f} linked records each, after {time.perf_counter() - began:.0f} s", flush=True)

    def one(task: tuple[int, str, int]) -> tuple[np.ndarray, float, float]:
        (index, known, chain), started = task, time.perf_counter()
        heritability, cases = TRAITS[names[index].rsplit("_", 1)[0]]
        chance, size = law(records, known, given["spread"])
        # One law's size makes the same expected variance as the truth.
        size = heritability * size / float(chance @ (size * given["left"])) / CODES_PER_ALLELE**2
        noise = 1.0 - heritability
        if cases is not None:  # one unit of liability moves the chance of being a case by the normal density at the threshold
            density = float(norm.pdf(norm.isf(cases)))
            size, noise = size * density**2, cases * (1.0 - cases) - heritability * density**2
        mean, present, _learned = posterior_mean(gram, scores[:, index].copy(), noise, chance, size, bounds, partners, sweeps // 4, sweeps, 1_000 * index + chain, ALL_GIVEN)
        return mean * CODES_PER_ALLELE, float(present.sum()), time.perf_counter() - started

    tasks = [(index, known, chain) for index in range(len(names)) for known in KNOWN for chain in range(chains)]
    with ThreadPoolExecutor(workers) as pool:
        found = pool.map(one, tasks)
        for index, name in enumerate(names):
            for known in KNOWN:
                means, acting, seconds = zip(*(next(found) for _chain in range(chains)), strict=True)
                alone = [judged(folder, name, mean.astype(np.float32) @ held)[0] for mean in means]
                r2, slope = judged(folder, name, np.mean(means, axis=0).astype(np.float32) @ held)
                write(out, {"trait": name.rsplit("_", 1)[0], "seed": name.rsplit("_", 1)[1], "people": training.size, "records": len(gram), "method": f"perfect, {known} known",
                            "r2": r2, "slope": slope, "chains": " ".join(f"{value:.5f}" for value in alone), "acting": np.mean(acting), "seconds": sum(seconds)})
    print(f"most memory: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} GB", flush=True)


def judge(folder: Path, out: Path, trait: str, label: str, scores: Path) -> None:
    r2, slope = judged(folder, trait, np.load(scores)["genetic_mean"])
    kind, seed = trait.rsplit("_", 1)
    write(out, {"trait": kind, "seed": seed, "people": int(np.load(folder / "people.npz")["training"].sum()), "records": np.load(folder / "records.npz")["kind"].size, "method": label, "r2": r2, "slope": slope})


def table(paths: list[Path]) -> None:
    """r2 of every method in every trait, and how much of what the annotations could bring it reaches."""
    cells: dict[str, dict[str, dict[int, dict]]] = {}
    for path in paths:
        with open(path) as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                cells.setdefault(row["trait"], {}).setdefault(row["method"], {})[int(row["seed"])] = row
    for trait, methods in cells.items():
        seeds = sorted(set.intersection(*(set(rows) for rows in methods.values())))
        r2 = {method: np.array([float(rows[seed]["r2"]) for seed in seeds]) for method, rows in methods.items()}
        print(f"\n{trait}, draws {seeds} that every method has: mean r2, less `no annotation` (standard error), median slope")
        for method, values in r2.items():
            less = values - r2["perfect, no annotation known"]
            error = less.std(ddof=1) / np.sqrt(less.size) if less.size > 1 else float("nan")
            print(f"  {method:32s} {values.mean():.4f}  {less.mean():+.4f} ({error:.4f})  {np.median([float(methods[method][seed]['slope']) for seed in seeds]):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    make = steps.add_parser("cohort")
    make.add_argument("source", type=Path)
    make.add_argument("cohort", type=Path)
    make.add_argument("--draws", type=int, default=3)
    make.add_argument("--people", type=int, help="a trial on the first so many training people")
    make.add_argument("--records", type=int, help="and on the first so many records")
    best = steps.add_parser("perfect")
    best.add_argument("cohort", type=Path)
    best.add_argument("out", type=Path)
    best.add_argument("--traits", nargs="+")
    best.add_argument("--sweeps", type=int, default=2_000)
    best.add_argument("--chains", type=int, default=2)
    best.add_argument("--workers", type=int, default=32)
    of_fit = steps.add_parser("judge")
    of_fit.add_argument("cohort", type=Path)
    of_fit.add_argument("out", type=Path)
    of_fit.add_argument("trait")
    of_fit.add_argument("label")
    of_fit.add_argument("scores", type=Path)
    steps.add_parser("table").add_argument("rows", type=Path, nargs="+")
    args = parser.parse_args()
    if args.step == "cohort":
        cohort(args.source, args.cohort, args.draws, args.people, args.records)
    elif args.step == "perfect":
        perfect(args.cohort, args.out, args.traits, args.sweeps, args.chains, args.workers)
    elif args.step == "judge":
        judge(args.cohort, args.out, args.trait, args.label, args.scores)
    else:
        table(args.rows)


if __name__ == "__main__":
    main()
