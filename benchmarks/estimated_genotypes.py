"""What does a score lose where genotypes were estimated instead of measured, and does the fit treat the uncertain ones rightly?

The people, records and traits are those of ``prior_study`` (the cohort ``small``). Only the genotypes that the fit is given change:

- ``exact``: the true ones.
- ``svs_0.7``, ``small_0.7``, ``all_0.7``: the SVs, the other records or all of them with a quality of 0.7. The quality is the squared
  correlation of the estimate with the true genotype among people of one ancestry group. Every allele is read rightly with the square root
  of it as probability, else drawn from its frequency in the person's group, and the dosage is the mean of the genotype given that reading.
- ``mixed``: all records like that, the quality of each drawn evenly from 0.3 to 1. ``mixed_guesses``: the readings themselves, 0, 1 or 2.
- ``imputed``: an array has measured ARRAY_PER_MB common SNVs per megabase, and every other record is the mean of its genotype given
  those, from all the other haplotypes of the panel (``imputed_haplotypes``). Records with a quality below 0.3 are left out.
- ``imputed_alone``: the same qualities, with everybody's own reading errors.

    uv run python -m benchmarks.prior_study.cohort small FOLDER
    uv run python -m benchmarks.prior_study.traits --cohort FOLDER/small --scenarios sv_10_often infinitesimal sv_10_often_binary_10 \\
        --heritabilities 0.05 0.2 --first 40 --seeds 16
    uv run python -m benchmarks.estimated_genotypes impute FOLDER
    uv run python -m benchmarks.estimated_genotypes fit FOLDER --genotypes mixed --method told --trait sv_10_often_h0.2 --out FITS
    uv run python -m benchmarks.estimated_genotypes read FITS
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import resource
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numba
import numpy as np

from benchmarks.fetch import fetch
from benchmarks.prior_study import altered, arms, cohort, traits
from sv_pgs.dosage_store import CODES_PER_DOSAGE

RESULTS = Path(__file__).parent / "results" / "estimated_genotypes"
SEED = 20261217
TRAINED = 10_000
LOWEST = 0.3
ARRAY_PER_MB = 250
"""About what an array of 700,000 SNVs has."""
COMMON = 0.05
METHODS = {"told": "full", "one_prior": "one_density", "untold": "full", "annotated": "full", "true_prior": "oracle", "ridge": "exact_gaussian"}
"""``told``: the package, given every record's quality; ``one_prior``: the same with one learned density for all records; ``untold``: the same, every quality given as 1; ``annotated``: the quality is also an
annotation, whose effect on the prior's variance is learned. ``known_effects``, the last one, fits nothing."""
TOGETHER = 4
"""So many traits are fitted side by side; then their file is written."""
SIZES, THIRDS = ("SVs", "small"), ("lowest third", "middle third", "highest third", "measured")


@numba.njit(parallel=True, fastmath=True, cache=True)
def _imputed(panel: np.ndarray, typed: np.ndarray, switch: np.ndarray, error: float, left: np.ndarray, part: np.ndarray, out: np.ndarray) -> None:
    states, markers = panel.shape[1], typed.shape[0]
    for target in numba.prange(states):
        belief, state = np.empty((markers, states), dtype=np.float32), np.ones(states, dtype=np.float32)
        state[target] = 0.0
        state /= state.sum()
        for marker in range(markers):
            alleles, own = panel[typed[marker]], panel[typed[marker], target]
            total = np.float32(0.0)
            for other in range(states):
                state[other] = ((1.0 - switch[marker]) * state[other] + switch[marker] / (states - 1)) * (1.0 - error if alleles[other] == own else error)
                total += 0.0 if other == target else state[other]
            for other in range(states):
                state[other] /= total
            state[target] = 0.0
            belief[marker] = state
        state[:] = 1.0
        for marker in range(markers - 2, -1, -1):
            alleles, own = panel[typed[marker + 1]], panel[typed[marker + 1], target]
            total = np.float32(0.0)
            for other in range(states):
                state[other] *= 1.0 - error if alleles[other] == own else error
                total += 0.0 if other == target else state[other]
            for other in range(states):
                state[other] = (1.0 - switch[marker + 1]) * state[other] / total * (states - 1) + switch[marker + 1]
            total = np.float32(0.0)
            for other in range(states):
                belief[marker, other] *= state[other]
                total += belief[marker, other]
            for other in range(states):
                belief[marker, other] /= total
        for record in range(panel.shape[0]):
            before, after, share, value = belief[left[record]], belief[min(left[record] + 1, markers - 1)], part[record], np.float32(0.0)
            for other in range(states):
                value += ((1.0 - share) * before[other] + share * after[other]) * panel[record, other]
            out[target, record] = value


def imputed_haplotypes(haplotypes: np.ndarray, cm: np.ndarray, typed: np.ndarray) -> np.ndarray:
    """float32 [haplotypes, records]: the probability of each allele given the haplotype's own ``typed`` records and all other
    haplotypes, by the model of Li and Stephens (2003) with their error rate; between two typed records its copying probabilities are
    interpolated on the map. A typed record keeps its allele."""
    count, place = haplotypes.shape[0], cm[typed]
    theta = 1.0 / np.sum(1.0 / np.arange(1, count))
    switch = np.concatenate([[1.0], -np.expm1(-4.0 * cohort.EFFECTIVE_POPULATION_SIZE * np.diff(place) / 100.0 / count)]).astype(np.float32)
    left = np.clip(np.searchsorted(place, cm, side="right") - 1, 0, typed.size - 1)
    gap = place[np.minimum(left + 1, typed.size - 1)] - place[left]
    part = np.clip(np.divide(cm - place[left], gap, out=np.zeros(cm.size), where=gap > 0.0), 0.0, 1.0).astype(np.float32)
    out = np.empty(haplotypes.shape, dtype=np.float32)
    _imputed(np.ascontiguousarray(haplotypes.T).astype(np.float32), typed, switch, theta / (2.0 * (theta + count)), left, part, out)
    out[:, typed] = haplotypes[:, typed]
    return out


def impute(folder: Path) -> None:
    """``imputed.npz`` beside the cohort: every person's imputed codes, and which records the array has."""
    recipe = cohort.COHORTS["small"]
    records, donors, founders = cohort.recipe_records(fetch(folder / "public", list(cohort.FILES)), recipe, 8)
    haplotypes = np.ascontiguousarray(records["haplotypes"].T)
    frequency = haplotypes.mean(axis=0)
    common = np.flatnonzero((records["cls"] == 0) & (np.minimum(frequency, 1.0 - frequency) >= COMMON))
    size = round(ARRAY_PER_MB * (recipe.region[1] - recipe.region[0]) / 1e6)
    typed = np.sort(np.random.default_rng(SEED).choice(common, size=size, replace=False))
    _people, batches = cohort.mosaics(imputed_haplotypes(haplotypes, records["cm"], typed), records["cm"], donors, founders, recipe)
    codes = np.concatenate([np.rint(CODES_PER_DOSAGE * rows).astype(np.uint8) for _start, rows, _ancestry in batches]).T
    np.savez(folder / "small" / "imputed.npz", codes=codes, typed=typed)


def within(values: np.ndarray, group: np.ndarray) -> np.ndarray:
    """``values`` [records, people] less the mean of the person's group."""
    members = np.eye(group.max() + 1)[group]
    return values - (values @ members / members.sum(axis=0)) @ members.T


def agreement(first: np.ndarray, second: np.ndarray, group: np.ndarray) -> np.ndarray:
    """The squared correlation of each record's two genotypes among people of one group; 0 where one of them never varies."""
    found = np.empty(first.shape[0])
    for start in range(0, found.size, traits.BLOCK):
        rows = slice(start, start + traits.BLOCK)
        one, other = (within(values[rows].astype(np.float64), group) for values in (first, second))
        size = np.square(one).sum(axis=1) * np.square(other).sum(axis=1)
        found[rows] = np.divide(np.square(np.einsum("ij,ij->i", one, other)), size, out=np.zeros(size.size), where=size > 1e-6)
    return np.minimum(found, 1.0)


def qualities(name: str, is_sv: np.ndarray) -> np.ndarray:
    """The quality that each record is given by ``name``."""
    kind, _, number = name.partition("_")
    if kind == "mixed":
        return LOWEST + (1.0 - LOWEST) * np.random.default_rng(SEED + 1).random(is_sv.size)
    chosen = {"exact": np.zeros(is_sv.size, dtype=bool), "svs": is_sv, "small": ~is_sv, "all": np.ones(is_sv.size, dtype=bool)}[kind]
    return np.where(chosen, float(number or 1.0), 1.0)


def read_with_errors(codes: np.ndarray, quality: np.ndarray, group: np.ndarray, guesses: bool) -> np.ndarray:
    """The estimates of ``codes`` [records, people]. A record's errors come from the same random numbers at every quality."""
    found, people = np.empty_like(codes), np.bincount(group)
    for row, r2 in enumerate(quality):
        own = np.asarray(codes[row])
        if r2 in (0.0, 1.0):
            found[row] = own * np.uint8(r2)
            continue
        alleles = np.stack([own >= CODES_PER_DOSAGE, own == 2 * CODES_PER_DOSAGE])
        frequency = (np.bincount(group, weights=alleles.sum(axis=0)) / (2 * np.maximum(people, 1)))[group]
        reading = altered.read_alleles(alleles, frequency, "misread", np.full(group.size, r2), np.random.default_rng([SEED, row])).sum(axis=0)
        right = np.sqrt(r2)
        found[row] = np.rint(CODES_PER_DOSAGE * (reading if guesses else right * reading + 2.0 * (1.0 - right) * frequency))
    return found


def estimated(folder: Path, name: str, codes: np.ndarray, is_sv: np.ndarray, group: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What ``name`` gives of the genotypes ``codes``; every record's quality as it came out; and the third of the qualities it is in (3:
    measured). Where the quality is the same in all, the records are parted as in ``mixed``, to show what parting alone does."""
    if name.startswith("imputed"):
        found = np.load(folder / "small" / "imputed.npz")["codes"]
        quality = agreement(found, codes, group)
        quality[quality < LOWEST] = 0.0
        found[quality == 0.0] = 0
        if name == "imputed_alone":
            found = read_with_errors(codes, np.where(quality > 1.0 - 1e-9, 1.0, quality), group, False)
        parting = quality
    else:
        given = qualities(name, is_sv)
        found = read_with_errors(codes, given, group, name.endswith("guesses"))
        quality, parting = agreement(found, codes, group), qualities("mixed", is_sv)
    third = np.clip(((parting - LOWEST) / (1.0 - LOWEST) * 3.0).astype(np.int64), 0, 2)
    return found, quality, np.where(parting > 1.0 - 1e-9, 3, third)


def study(folder: Path, name: str, method: str) -> tuple[arms.Cohort, arms.Cohort, np.ndarray]:
    """The cohort with its true genotypes, as a fit gets it, and every record's quality. The second one's held-out people are there twice: with their estimated
    genotypes and, behind them, with the true ones. Both part the records by size and quality."""
    true = arms.Cohort.open(folder / "small", "truth", TRAINED)
    is_sv, group = true.table["is_sv"].astype(bool), np.load(folder / "small" / "samples.npz")["group"]
    codes, quality, third = estimated(folder, name, np.asarray(true.codes), is_sv, group)
    parts = {"class_index": np.where(is_sv, 0, len(THIRDS)) + third, "class_labels": np.array([f"{size}, {part}" for size in SIZES for part in THIRDS])}
    true = replace(true, table={**true.table, **parts})
    people = codes.shape[1]
    return true, replace(
        true, codes=np.hstack([codes, true.codes[:, true.test]]), quality=np.where(quality > 0.0, 1.0, 0.0) if method == "untold" else quality,
        covariates=np.vstack([true.covariates, true.covariates[true.test]]), test=np.concatenate([true.test, people + np.arange(true.test.size)]),
        annotations={**true.annotations, **({"measured_r2": quality} if method == "annotated" else {})},
    ), quality


def known_effects(given: arms.Cohort, truth: dict) -> np.ndarray:
    """[people, 1 + parts]: the score of someone who knows every effect, and the parts of it."""
    parts = np.zeros((given.test.size, 1 + given.table["class_labels"].size))
    for start in range(0, truth["causal"].size, traits.BLOCK):
        rows, effects = truth["causal"][start:start + traits.BLOCK], truth["per_allele"][start:start + traits.BLOCK]
        dosages, part = given.dosages(rows, given.test), given.table["class_index"][rows]
        for index in np.unique(part):
            parts[:, 1 + index] += effects[part == index] @ dosages[part == index]
    parts[:, 0] = parts[:, 1:].sum(axis=1)
    return parts


def fitted(given: arms.Cohort, folders: list[Path], method: str) -> Iterator[tuple[Path, np.ndarray | None, dict]]:
    if method == "known_effects":
        for folder in folders:
            yield folder, known_effects(given, arms.truth_of(folder)), {}
        return
    arm = METHODS[method]
    alone = not arm.startswith("exact") and any(arms.cases_of(folder.name.rsplit("_h", 1)[0]) for folder in folders)
    for group in [[folder] for folder in folders] if alone else [folders]:
        for result in arms.fit_exact(given, group, arm) if arm.startswith("exact") else arms.fit_arm(given, group, arm):
            yield result["folder"], None if result["scores"] is None else result["scores"][0], result["meta"]


def fit(folder: Path, name: str, method: str, trait: str, seeds: list[int], out: Path) -> None:
    """A file for every TOGETHER seeds of ``trait`` with a row for each. ``products``: the products, beyond the covariates and summed over
    the held-out people, of the true genetic value and its parts, the score of the estimated genotypes and its parts, and the same of the true ones."""
    true, given, quality = study(folder, name, method)
    is_sv, covariates = given.table["is_sv"].astype(bool), true.covariates[true.test]
    out.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(seeds), TOGETHER):
        rows = []
        for place, scores, meta in fitted(given, [folder / "small" / "study" / f"{trait}_s{seed}" for seed in seeds[start:start + TOGETHER]], method):
            parts = arms.class_genetic_values(true, arms.truth_of(place))
            both = np.zeros((parts.shape[0], 2 * parts.shape[1])) if scores is None else np.hstack(np.split(scores, 2))
            values = np.hstack([parts, both])
            values = values - covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0]
            rows.append({
                "genotypes": name, "method": method, "trait": trait, "seed": int(place.name.rsplit("_s", 1)[1]), "failed": scores is None,
                **{key: meta.get(key) for key in ("converged", "fit_seconds", "fitted_together", "learning_seconds", "remaining_gain", "passes")},
                "products": (values.T @ values).tolist(),
            })
            print(json.dumps({key: value for key, value in rows[-1].items() if key != "products"}), flush=True)
        (out / f"{name}-{method}-{trait}-{seeds[start]}.json").write_text(json.dumps({
            "people": int(true.training.size), "labels": given.table["class_labels"].tolist(), "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
            "cores": len(os.sched_getaffinity(0)), "left_out": [int(np.sum(quality[members] == 0.0)) for members in (is_sv, ~is_sv)],
            "mean_quality": [float(quality[members & (quality > 0.0)].mean()) for members in (is_sv, ~is_sv)], **arms.provenance(), "rows": rows,
        }))


def pooled(products: np.ndarray, parts: int, scored: int) -> np.ndarray:
    """[2, parts] from ``products`` summed over traits: the slope of the true value on each part of the score, all parts fitted together, and
    how much of the effects of a part's records the score gives to the same records. ``scored`` 0: estimated genotypes; 1: the true ones."""
    score, truth = 2 + parts + scored * (1 + parts) + np.arange(parts), 1 + np.arange(parts)
    found, size = np.full((2, parts), np.nan), np.diag(products)[score]
    there = size > 1e-9 * max(size.max(), 1e-300)
    found[0, there] = np.linalg.solve(products[np.ix_(score[there], score[there])], products[score[there], 0])
    measured, held = 3 + 2 * parts + np.arange(parts), np.diag(products)[truth] > 0.0
    found[1, held] = products[measured[held], truth[held]] / products[truth[held], truth[held]]
    return found


def read(fits: Path) -> None:
    """``fits.tsv`` and ``parts.tsv`` from the files of ``fit``. The errors in ``parts.tsv`` are a jackknife's over the traits."""
    rows, parted, products = [], [], {}
    for path in sorted(fits.glob("*.json")):
        record = json.loads(path.read_text())
        labels = record["labels"]
        for row in record["rows"]:
            scenario, heritability = row["trait"].rsplit("_h", 1)
            product = np.array(row["products"])
            products.setdefault((scenario, heritability, row["genotypes"], row["method"]), []).append(product)
            for scored, words in enumerate(("estimated", "measured")):
                score = (1 + scored) * (1 + len(labels))
                size, shared = product[score, score], product[score, 0]
                rows.append({
                    "scenario": scenario, "heritability": heritability, "seed": row["seed"], "trained": "all", "people": record["people"], "records": 10_000,
                    "variants": row["genotypes"], "method": row["method"], "scored": words, "r2": f"{shared**2 / (size * product[0, 0]) if size else 0.0:.5f}",
                    "slope": f"{shared / size:.4f}" if size else "", "converged": "failed" if row["failed"] else {True: "yes", False: "no", None: ""}[row["converged"]],
                    "seconds": "" if row["fit_seconds"] is None else f"{row['fit_seconds']:.1f}", "peak_gb": f"{record['peak_gb']:.2f}",
                    **{name: record[name] for name in ("cores", "commit", "python", "processor")}, "tool": "", "note": "", "fitted_together": row["fitted_together"] or "",
                })
    for (scenario, heritability, name, method), each in products.items():
        for scored, words in enumerate(("estimated", "measured")):
            whole = pooled(np.sum(each, axis=0), len(labels), scored)
            without = np.array([pooled(np.sum(np.delete(each, one, axis=0), axis=0), len(labels), scored) for one in range(len(each))])
            error = np.sqrt((len(each) - 1) * np.var(without, axis=0))
            parted += [
                {"scenario": scenario, "heritability": heritability, "variants": name, "method": method, "scored": words, "records": label, "seeds": len(each),
                 "slope": f"{whole[0, part]:.4f}", "slope_error": f"{error[0, part]:.4f}", "kept": f"{whole[1, part]:.4f}", "kept_error": f"{error[1, part]:.4f}"}
                for part, label in enumerate(labels) if np.isfinite(whole[0, part])
            ]
    for name, table in (("fits.tsv", rows), ("parts.tsv", parted)):
        (RESULTS / name).write_text(text_of(table))


def text_of(table: list[dict]) -> str:
    return "\n".join("\t".join(map(str, line)) for line in (table[0], *(row.values() for row in table))) + "\n"


def tables(folder: Path) -> dict[str, str]:
    """``loss.tsv``: the r2 of each method on each set of genotypes, scored in people with genotypes like those it was fitted on, and the
    share of its r2 with exact genotypes that is lost, trait by trait: the ratio of the two means and its jackknife error."""
    if not (folder / "fits.tsv").exists():
        return {}
    cells: dict[tuple[str, str, str, str], dict[str, float]] = {}
    with open(folder / "fits.tsv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["scored"] == "estimated":
                cells.setdefault((row["scenario"], row["heritability"], row["method"], row["variants"]), {})[row["seed"]] = float(row["r2"])
    found = []
    for (*trait, method, variants), values in cells.items():
        exact = cells.get((*trait, method, "exact"), {})
        seeds = sorted(values.keys() & exact.keys())
        r2 = np.array(list(values.values()))
        row = dict(zip(("scenario", "heritability"), trait)) | {"method": method, "variants": variants, "seeds": r2.size, "r2": f"{r2.mean():.4f}", "error": f"{r2.std(ddof=1) / np.sqrt(r2.size):.4f}"}
        if len(seeds) > 1:
            mine, whole = np.array([[values[seed], exact[seed]] for seed in seeds]).T
            left = np.array([1.0 - np.delete(mine, one).sum() / np.delete(whole, one).sum() for one in range(len(seeds))])
            row |= {"lost": f"{1.0 - mine.sum() / whole.sum():.4f}", "lost_error": f"{np.sqrt((left.size - 1) * left.var()):.4f}"}
        found.append({"lost": "", "lost_error": ""} | row)
    order = ("scenario", "heritability", "method", "variants", "seeds", "r2", "error", "lost", "lost_error")
    return {"loss.tsv": text_of([{name: row[name] for name in order} for row in found])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("impute").add_argument("folder", type=Path)
    one = commands.add_parser("fit")
    one.add_argument("folder", type=Path)
    for option in ("genotypes", "method", "trait"):
        one.add_argument(f"--{option}", required=True)
    one.add_argument("--seeds", nargs="+", type=int, default=list(range(40, 56)))
    one.add_argument("--out", type=Path, required=True)
    commands.add_parser("read").add_argument("fits", type=Path)
    args = parser.parse_args()
    if args.command == "impute":
        impute(args.folder)
    elif args.command == "read":
        read(args.fits)
    else:
        fit(args.folder, args.genotypes, args.method, args.trait, args.seeds, args.out)


if __name__ == "__main__":
    main()
