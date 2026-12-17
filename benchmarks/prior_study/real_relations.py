"""A hundred yes/no traits that are related as published diseases are: what do the rare ones gain? The page is benchmarks/results/real_relations.

    python -m benchmarks.prior_study.real_relations table --downloads FOLDER
    python -m benchmarks.prior_study.real_relations part --cohort COHORT --parts PARTS --seeds 0
    python -m benchmarks.prior_study.real_relations sums --cohort COHORT --parts PARTS --seeds 0 --scenario share_50
    python -m benchmarks.prior_study.real_relations known --cohort COHORT --parts PARTS --seeds 0
    python -m benchmarks.prior_study.real_relations data_first --cohort COHORT --parts PARTS --seeds 0
    python -m benchmarks.prior_study.real_relations join --parts PARTS --out fits.tsv

``table`` picks the diseases from the public results of the UK Biobank (Neale lab, second round, 2018), estimates their genetic correlations by LD score regression and
writes ``real_relations.tsv`` beside this file. ``part`` simulates and fits one sixtieth of
a genome. ``known``, once all parts are there, does what MTAG does, ``data_first`` the same with our own relations, and ``join`` compares every way, wMT-SBLUP among them (``known_ways``). With ``--scenario``
the published ways see the traits of ``shared_effects``; ``sums`` makes what they need from its parts.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import re
import shutil
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.prior_study import known_ways, shared_effects
from benchmarks.prior_study.related_diseases import (
    HERITABILITY, Study, alone, combined, correlations, joined, matrices, observed, odds_per_liability, pairs_of, parts_of, posterior, report, scored)
from benchmarks.prior_study.shared_effects import CASES, SCENARIOS, TRAITS, Sources, told
from benchmarks.prior_study.shared_places import ACTIVE, COPIES, SEED, Region

NAME = "published"
TABLE = Path(__file__).with_suffix(".tsv")
PAGE = "https://nealelab.github.io/UKBB_ldsc/downloads.html"
HERITABILITIES = "https://www.dropbox.com/s/8vca84rsslgbsua/ukb31063_h2_topline.02Oct2019.tsv.gz?dl=1"
LD_SCORES = "https://zenodo.org/records/8182036/files/eur_w_ld_chr.tar.gz"
CANDIDATES = 250
"""So many diseases are looked at, the clearest heritability first."""
SAME = 0.9
"""Two diseases with a correlation above this count as one."""
FACTORS = 15
REST = 0.5
"""The rest of the liability has this part of the genetic correlation: diseases that share genes also share surroundings, though less."""
RARE = 0.01


def relations() -> tuple[list[str], np.ndarray]:
    with TABLE.open() as lines:
        rows = list(csv.reader(lines, delimiter="\t"))[1:]
    return [row[0] for row in rows], known_ways.positive(np.array([row[1:] for row in rows], dtype=np.float64))


def shares() -> np.ndarray:
    """Every disease's share of cases, ten diseases for each of ``shared_effects``' ten. Which disease gets which is drawn, and not its own: the published
    correlations are only known for diseases with many cases."""
    return np.repeat(CASES, TRAITS // len(CASES))[np.random.default_rng([SEED, 3]).permutation(TRAITS)]


def sources(correlation: np.ndarray) -> Sources:
    """Sources of effects that give the ``correlation`` [traits, traits]: ``FACTORS`` that several traits have, and one of each trait's own.

    Factor analysis: the own parts are what the factors leave of 1. A factor is at as many records as the trait that it matters most to needs, and the
    others have smaller effects there."""
    own = np.full(len(correlation), 0.5)
    for _round in range(2000):
        values, vectors = np.linalg.eigh(correlation - np.diag(own))
        loads = vectors[:, -FACTORS:] * np.sqrt(np.maximum(values[-FACTORS:], 0.0))
        own = np.clip(1.0 - np.square(loads).sum(axis=1), 0.02, 1.0)
    loads *= np.sqrt((1.0 - own) / np.maximum(np.square(loads).sum(axis=1), 1e-12))[:, None]
    loads = turned_to_few(loads)
    part = np.square(loads).max(axis=0)
    return Sources(np.concatenate([(loads / np.sqrt(part)).T, np.eye(len(own))]), np.concatenate([part, own]))


def turned_to_few(loads: np.ndarray, rounds: int = 500) -> np.ndarray:
    """Varimax: the same factors turned so that each matters much to few traits and little to the others."""
    turn, count = np.eye(loads.shape[1]), len(loads)
    for _round in range(rounds):
        now = loads @ turn
        left, _values, right = np.linalg.svd(loads.T @ (now**3 - now * np.square(now).sum(axis=0) / count))
        turn = left @ right
    return loads @ turn


def simulated(region: Region, seed: int) -> Study:
    rng, given = np.random.default_rng([SEED, 4, seed]), relations()[1]
    known = sources(given)
    effects = np.empty((COPIES, region.place.size, TRAITS))
    for copy in range(COPIES):
        shape = (region.place.size, len(known.part))
        there = rng.random(shape) < ACTIVE * np.outer(region.share, known.part)
        effects[copy] = np.where(there, rng.standard_normal(shape), 0.0) @ known.pattern
    effects *= np.sqrt(HERITABILITY * region.variance)[None, :, None]
    root = np.linalg.cholesky(REST * given + (1.0 - REST) * np.eye(TRAITS))
    return observed(region, effects, shares(), lambda rng, people: rng.standard_normal((people, TRAITS)) @ root.T, rng)


def part(region: Region, seed: int) -> dict[str, np.ndarray]:
    study, share = simulated(region, seed), shares()
    slope = odds_per_liability(share)
    best = told(region.gram, study, share * (1.0 - share), slope, np.zeros(TRAITS, dtype=np.int64), sources(relations()[1]), ACTIVE * region.share, HERITABILITY * region.variance, seed)
    return scored(region, study, {"told": best}) | matrices(region, study, alone(region, study, share, seed), study.score, study.errors, slope) | known_ways.regression_sums(region, study, slope)


def true_correlation(name: str) -> np.ndarray:
    if name == NAME:
        return relations()[1]
    family, shared = shared_effects.families(name), SCENARIOS[name][0]
    return np.where(np.equal.outer(family, family), shared, 0.0) + (1.0 - shared) * np.eye(TRAITS)


def measured(name: str, parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """The genetic correlations that the published ways may use: by LD score regression with a loose and a strict threshold, and the true ones."""
    return {"": known_ways.genetic_correlations(parts, 2.0), "_strict": known_ways.genetic_correlations(parts, 4.0), "_told": known_ways.positive(true_correlation(name))}


def known(region: Region, folder: Path, name: str, study: Study, share: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """MTAG's sums for every trait, each fitted like one trait, with every kind of correlation."""
    parts, result = list(parts_of(folder, name).values()), {}
    errors, tag = np.mean([values["errors"] for values in parts], axis=0), float(np.mean([values["ld_mean"] for values in parts]))
    for kind, correlation in measured(name, parts).items():
        weights, curvature = known_ways.added_associations(correlation, errors, odds_per_liability(share), tag)
        result[f"mtag{kind}"] = posterior(region.gram, study.score.astype(np.float64) @ weights.T, np.arange(TRAITS), np.diag(curvature), HERITABILITY * np.eye(TRAITS), curvature,
                                          ACTIVE * region.share, region.variance, seed)
    return scored(region, study, result)


def data_first(region: Region, folder: Path, name: str, study: Study, share: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """The traits' data are added up with MTAG's weights before anything is shrunk, and each sum is fitted like one trait. Who is related is taken from the finished scores of the first
    round (``correlations``), or told."""
    parts, slope, result = list(parts_of(folder, name).values()), odds_per_liability(share), {}
    errors, tag = np.mean([values["errors"] for values in parts], axis=0), float(np.mean(known_ways.tagged(region)))
    for kind, correlation in (("", correlations(pairs_of(parts))), ("_told", true_correlation(name))):
        given = known_ways.positive(correlation)
        weights, curvature = known_ways.added_associations(given, errors, slope, tag)
        noise, spread, passed = known_ways.of_the_sum(given, errors, slope, weights, curvature)
        result[f"data_first{kind}"] = passed[:, None] * posterior(region.gram, study.score.astype(np.float64) @ weights.T, np.arange(TRAITS), np.diag(noise), HERITABILITY * np.diag(spread), curvature,
                                                                  ACTIVE * region.share, region.variance, seed)
    return scored(region, study, result)


def further(name: str, share: np.ndarray, parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """wMT-SBLUP's weights, and ``relatives`` that may only be common or only be rare."""
    seen = pairs_of(parts)
    # A trait's genetic variance over all parts, in the units of the finished scores' variance: training people x heritability.
    whole = len(parts) * HERITABILITY * PEOPLE
    weights = {f"wmt{kind}": known_ways.index_weights(correlation, np.diag(seen.covariance), whole) for kind, correlation in measured(name, parts).items()}
    return weights | {arm: combined(seen, TRAITS, asked)[0] for arm, asked in (("from_common", share >= RARE), ("from_rare", share < RARE))}


PEOPLE = 99_999


def fetched(url: str, path: Path) -> Path:
    if not path.exists():
        part_of_it = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=300) as source, part_of_it.open("wb") as target:
            shutil.copyfileobj(source, target)
        part_of_it.rename(path)
    return path


def ld_scores(path: Path) -> dict[str, tuple[int, float]]:
    """Every record's place in the genome and its LD score, without the MHC."""
    found = []
    with tarfile.open(path) as archive:
        for member in archive:
            if member.name.endswith(".l2.ldscore.gz"):
                for row in csv.DictReader(io.TextIOWrapper(gzip.open(archive.extractfile(member))), delimiter="\t"):
                    chromosome, position = int(row["CHR"]), int(row["BP"])
                    if not (chromosome == 6 and 25_000_000 < position < 35_000_000):
                        found.append((chromosome, position, row["SNP"], float(row["L2"])))
    scores = {name: score for _chromosome, _position, name, score in sorted(found)}
    return {name: (place, score) for place, (name, score) in enumerate(scores.items())}


def table(folder: Path) -> None:
    """Diseases of both sexes together, the clearest heritability first, none the same as one before; their correlations shrunk by their errors."""
    folder.mkdir(parents=True, exist_ok=True)
    page = fetched(PAGE, folder / "downloads.html").read_text(errors="replace")
    links = {match[2]: match[1] for match in re.finditer(r"(https://www\.dropbox\.com/s/\w+/((?:[\w-]|\.(?!ldsc|imputed))+)\.(?:ldsc\.imputed_v3|imputed_v3\.ldsc)\.both_sexes[\w.]*\?dl=1)", page)}
    with gzip.open(fetched(HERITABILITIES, folder / "h2.tsv.gz"), "rt") as lines:
        every = [row for row in csv.DictReader(lines, delimiter="\t") if row["phenotype"] in links and row["sex"] == "both_sexes" and row["isBinary"] == "TRUE"
                 and (row["source"] in ("icd10", "finngen") or row["phenotype"].startswith("20002_")) and row["h2_z"] != "NA"]
    asked = sorted(every, key=lambda row: -float(row["h2_z"]))[:CANDIDATES]
    places = ld_scores(fetched(LD_SCORES, folder / "ld.tar.gz"))
    score = np.array([value for _place, value in places.values()])
    z = np.zeros((len(places), len(asked)), dtype=np.float32)

    def read(column: int) -> None:
        name = asked[column]["phenotype"]
        with gzip.open(fetched(links[name], folder / f"{name}.gz"), "rt") as lines:
            header = next(lines).split()
            record, value = header.index("SNP"), header.index("Z")
            for line in lines:
                fields = line.split()
                if fields[record] in places and len(fields) == len(header):
                    z[places[fields[record]][0], column] = float(fields[value])

    with ThreadPoolExecutor(8) as readers:
        list(readers.map(read, range(len(asked))))
    kept = np.all(np.isfinite(z), axis=1) & (np.sum(z == 0.0, axis=1) < 5) & (np.square(z).max(axis=1) < 80.0)
    z, score = z[kept].astype(np.float64), np.maximum(score[kept], 1.0)
    print(f"{len(z)} records, {len(asked)} diseases, heritability from {asked[0]['h2_z']} to {asked[-1]['h2_z']} standard errors", flush=True)
    steep = max(float(np.mean(np.square(z)) - 1.0) / score.mean(), 0.0)
    weight = 1.0 / (score * np.square(1.0 + steep * score))
    blocks = np.array_split(np.arange(len(z)), 200)
    powers = np.array([[np.sum(weight[block] * score[block] ** power) for power in range(3)] for block in blocks])
    products = np.array([[z[block].T @ (z[block] * (weight[block] * score[block] ** power)[:, None]) for power in range(2)] for block in blocks])

    def correlation(of: np.ndarray, along: np.ndarray) -> np.ndarray:
        cover = (of[0] * along[1] - of[1] * along[0]) / (of[0] * of[2] - of[1] ** 2)
        size = np.sqrt(np.maximum(np.diag(cover), 1e-12))
        return cover / np.outer(size, size)

    value = correlation(powers.sum(axis=0), products.sum(axis=0))
    left_out = np.array([correlation(powers.sum(axis=0) - one, products.sum(axis=0) - other) for one, other in zip(powers, products)])
    error = np.sqrt((len(blocks) - 1) * np.var(left_out, axis=0))
    chosen: list[int] = []
    for column in range(len(asked)):
        if len(chosen) < TRAITS and np.all(np.isfinite(value[column])) and all(value[column, other] < SAME for other in chosen):
            chosen.append(column)
    value, error = np.clip(value[np.ix_(chosen, chosen)], -1.0, 1.0), error[np.ix_(chosen, chosen)]
    pairs_ = np.triu_indices(len(chosen), 1)
    trust = 1.0 / np.square(error[pairs_])
    middle = float(np.sum(trust * value[pairs_]) / np.sum(trust))
    spread = max(float(np.sum(trust * (np.square(value[pairs_] - middle) - np.square(error[pairs_]))) / np.sum(trust)), 1e-6)
    shrunk = np.where(np.eye(len(chosen), dtype=bool), 1.0, middle + (value - middle) * spread / (spread + np.square(error)))
    with TABLE.open("w", newline="") as lines:
        writer = csv.writer(lines, delimiter="\t", lineterminator="\n")
        writer.writerow(["disease", *(asked[column]["phenotype"] for column in chosen)])
        writer.writerows([asked[column]["phenotype"], *(f"{number:.2f}" for number in row)] for column, row in zip(chosen, shrunk))
    size = np.abs(shrunk[pairs_])
    print(f"{len(chosen)} diseases, the last with a heritability of {asked[chosen[-1]]['h2_z']} standard errors; mean correlation {middle:.3f}, spread {np.sqrt(spread):.3f}, median error {np.median(error[pairs_]):.3f}; "
          f"above .1: {np.mean(size > 0.1):.2f}, above .3: {np.mean(size > 0.3):.2f}, above .5: {np.mean(size > 0.5):.3f}, below -.1: {np.mean(shrunk[pairs_] < -0.1):.3f}", flush=True)
    given = known_ways.positive(shrunk)
    known = sources(given)
    made = known.pattern.T @ (known.part[:, None] * known.pattern)
    print(f"changed by the positive form {np.sqrt(np.mean((given - shrunk)[pairs_] ** 2)):.3f}, by {FACTORS} factors {np.sqrt(np.mean((made - given)[pairs_] ** 2)):.3f} (root mean square); own parts {np.quantile(known.part[FACTORS:], [0, 0.5, 1])}", flush=True)
    for column in chosen:
        print(asked[column]["phenotype"], asked[column]["description"][:70], asked[column]["n_cases"], asked[column]["h2_z"][:4], sep="\t")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("table", "part", "sums", "known", "data_first", "join"))
    parser.add_argument("--scenario", choices=(NAME, *SCENARIOS), default=NAME)
    parser.add_argument("--parts", type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--commit", default="")
    parser.add_argument("--downloads", type=Path)
    args = parser.parse_args()
    if args.step == "table":
        table(args.downloads)
        return
    name = args.scenario
    share = shares() if name == NAME else shared_effects.SHARE
    if args.step == "join":
        related = np.abs(true_correlation(name)) - np.eye(TRAITS) > 0.1
        kinds = [(f"{100 * cases:.2g} %", share == cases) for cases in CASES]
        report(joined(args.parts, name, related, kinds, args.commit, lambda parts: further(name, share, parts)), args.out)
        return
    region = Region(args.cohort)
    args.parts.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        started, path = time.time(), args.parts / f"{name}_{seed}.npz"
        if args.step == "part":
            np.savez(path, **part(region, seed))
        else:
            study = simulated(region, seed) if name == NAME else shared_effects.simulated(region, name, seed)
            if args.step == "sums":
                np.savez(path, **dict(np.load(path)) | known_ways.regression_sums(region, study, odds_per_liability(share)))
            else:
                (args.parts / args.step).mkdir(exist_ok=True)
                np.savez(args.parts / args.step / path.name, **{"known": known, "data_first": data_first}[args.step](region, args.parts, name, study, share, seed))
        print(f"{name} {args.step} {seed}: {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
