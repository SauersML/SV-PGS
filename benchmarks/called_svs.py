"""What do directly called SVs add to a score when only a quarter of the people were called, and do they invent effects?

    python -m benchmarks.called_svs --seeds 0 40 --workers 5 > fits.tsv

A biobank can have a call set of structural variants (SVs) for a part of its people only. ``sv_pgs.gatksv_store_rows`` makes
rows for everybody from it: who wasn't called gets a guess, and each row states its r^2 with the genotype. Here the
genotypes are simulated, so what the rows state and what they add can be held against the truth.

- **People:** five ancestry groups, two of them admixed. People of other than European ancestry are in the call set more
  often. The trait of the called people can be higher by ``DIFFERENCES`` standard deviations, as the age of the records or
  the place would make it: that is how a call set could invent effects.
- **Records:** blocks of ten SNVs and two SVs in linkage disequilibrium. The first SV of a block is also imputed, by a
  regression on the SNVs that ``PANEL`` people taught; the second is only called. A call misses 3% of the alleles, and 3% of
  the called people's calls are missing.
- **Traits:** a tenth of the SNVs is causal, and a fifth of the SVs where SVs have effects at all.
- **Fit:** the exact posterior of a Gaussian model with one variance for each kind of record and one for the noise, all by
  maximum likelihood. It isn't the package's own fit. ``METHODS`` says which records each method has.
"""
from __future__ import annotations

import argparse
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import NamedTuple

import numpy as np
from scipy.linalg import lapack
from scipy.optimize import minimize
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from benchmarks.compare_commits import git
from benchmarks.contest import processor
from benchmarks.summarize import FITS, table_text
from sv_pgs.config import VariantClass
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.gatksv_source import MISSING_QUALITY, GatksvBlock
from sv_pgs.gatksv_store_rows import ImputedSvRecords, gatksv_block_rows
from sv_pgs.measurement_model import group_measurement_model, pooled_measurement_model
from sv_pgs.sv_pairs import SvSites

METHODS = {
    "snvs": ("snv",),
    "imputed": ("snv", "imputed"),
    "naive": ("snv", "imputed", "naive"),
    "package": ("snv", "imputed", "package"),
    "true": ("snv", "true"),
}
"""The records of each method. ``naive`` and ``package`` are the rows of the call set: ``naive`` fills with the mean of all
called people and states an r^2 of 1, as the package did before commit 027c800a; ``package`` is the package today.
``true`` has every SV's true genotype in everybody."""
SCENARIOS = {"no_sv_effects": (0.0, 0.0), "no_sv_effects_shifted": (0.0, 0.1), "sv_fifth": (0.2, 0.0), "sv_fifth_shifted": (0.2, 0.1)}
"""The SVs' share of the heritability, and by how many standard deviations of the trait the called people are higher."""
HERITABILITIES = (0.007, 0.05)
"""What a chromosome of the size of 22 carries of a trait with heritability 0.5, and a strong one."""
OWN = ("sv_share", "sv_share_learned", "r2_trait", "clear", "stated_r2_paired", "true_r2_paired", "stated_r2_alone", "true_r2_alone", "membership_r2")

GROUP_SHARES = np.array([0.55, 0.21, 0.18, 0.04, 0.02])
"""European, admixed African, admixed American, East Asian and South Asian."""
CALLED = 97_061 / 414_830
"""The share of people with SV calls: the genomes of All of Us release 8, as published."""
CALLED_RATIO = np.array([1.0, 1.6, 1.5, 1.5, 1.5])
"""How often a group's people were called, against Europeans. An assumption: no public document says it."""
USUAL_OTHER = np.array([0.0, 0.8, 0.5, 1.0, 1.0])
"""The usual share of a group's ancestry that isn't European."""
DRIFT = np.array([0.05, 0.12, 0.15, 0.12, 0.07])[:, None]
"""F_ST of the five sources: European, African, native American, East Asian and South Asian."""
SNVS = 10
ORDER = (0, 1, 2, 3, 10, 4, 5, 6, 11, 7, 8, 9)
"""The records of a block along the chromosome: its SNVs are 0 to 9, its SVs 10 and 11."""
PANEL = 6_000
MISSED = 0.03


class Size(NamedTuple):
    people: int = 100_000
    tested: int = 20_000
    blocks: int = 100


class People(NamedTuple):
    group: np.ndarray
    ancestry: np.ndarray
    """[people, sources]."""
    called: np.ndarray


def simulate_people(rng: np.random.Generator, count: int) -> People:
    group = rng.choice(GROUP_SHARES.size, count, p=GROUP_SHARES)
    ancestry = np.eye(GROUP_SHARES.size)[group]
    african, american = group == 1, group == 2
    own = rng.beta(8, 2, african.sum())
    ancestry[np.ix_(african, [0, 1])] = np.column_stack([1.0 - own, own])
    ancestry[np.ix_(american, [0, 2, 1])] = rng.dirichlet([5, 4, 1], american.sum())
    weight = CALLED_RATIO[group] * np.exp(1.0 - ancestry[:, 0] - USUAL_OTHER[group])
    return People(group, ancestry, rng.random(count) < np.minimum(weight * CALLED / weight.mean(), 1.0))


def simulate_block(rng: np.random.Generator, ancestry: np.ndarray) -> np.ndarray:
    """uint8 [people, 12]. A haplotype carries a record's allele where a normal walk along the block falls below the quantile of
    its frequency in the person's ancestry."""
    base = np.exp(np.append(rng.uniform(np.log(0.01), np.log(0.5), SNVS), rng.uniform(np.log(0.002), np.log(0.5), 2)))
    frequency = np.clip(rng.beta(base * (1.0 - DRIFT) / DRIFT, (1.0 - base) * (1.0 - DRIFT) / DRIFT), 1e-4, 1.0 - 1e-4)
    quantile = ndtri(ancestry @ frequency)
    kept = rng.uniform(0.8, 0.98)
    genotypes = np.zeros((ancestry.shape[0], len(ORDER)), dtype=np.uint8)
    for _haplotype in range(2):
        walk = rng.standard_normal(ancestry.shape[0])
        for place, record in enumerate(ORDER):
            if place:
                walk = kept * walk + np.sqrt(1.0 - kept**2) * rng.standard_normal(walk.size)
            genotypes[:, record] += walk < quantile[:, record]
    return genotypes


def impute(snvs: np.ndarray, sv: np.ndarray, group: np.ndarray, panel: np.ndarray) -> np.ndarray:
    """The SV's dosage codes for everybody, from the block's SNVs and the group."""
    design = np.column_stack([np.eye(GROUP_SHARES.size)[group], snvs])
    weights = np.linalg.lstsq(design[panel], sv[panel].astype(np.float64), rcond=None)[0]
    return np.rint(np.clip(design @ weights, 0.0, 2.0) * CODES_PER_DOSAGE).astype(np.uint8)


def call(rng: np.random.Generator, svs: np.ndarray, called: np.ndarray) -> GatksvBlock:
    """The call set: the called people's SVs with their errors, one record every 100 kb."""
    count = svs.shape[1]
    start = np.arange(count) * 100_000 + 10_000
    no_call = ~called | (rng.random((count, called.size)) < MISSED)
    values = np.where(no_call, 0, rng.binomial(svs.T, 1.0 - MISSED)).astype(np.uint8)
    return GatksvBlock(
        chromosomes=("chr1",) * count, positions=start, ends=start + 2_000, lengths=np.full(count, 2_000.0), variant_ids=tuple(map(str, range(count))),
        refs=("N",) * count, alts=("<DEL>",) * count, svtypes=("DEL",) * count, variant_classes=(VariantClass.DELETION,) * count,
        is_copy_number=np.zeros(count, dtype=bool), values=values, no_call=no_call, quality=np.full(values.shape, MISSING_QUALITY, dtype=np.uint16),
    )


def package_rows(calls: GatksvBlock, imputed: np.ndarray, group: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The package's rows, codes [people, records], and the r^2 they state. The first records have an imputed partner."""
    count = imputed.shape[1]
    start = calls.positions[:count]
    sites = SvSites(np.full(count, "chr1"), start + 1, start + 2_001, np.full(count, 2_000), np.full(count, "DEL"), True)
    rows, _evidence = gatksv_block_rows(calls, ImputedSvRecords(sites, imputed.T.copy()), group)
    if rows.codes.shape[0] != calls.record_count:
        raise ValueError("a record without a call: simulate more people")
    return rows.codes.T, rows.reported_reliability


def naive_rows(calls: GatksvBlock, imputed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same with every no-call at the mean of all called people, moved along the imputed partner's dosage where there is
    one, and a stated r^2 of 1."""
    codes, stated = np.empty(calls.values.shape, dtype=np.uint8), np.zeros(calls.record_count)
    for record in range(calls.record_count):
        called = ~calls.no_call[record]
        values = calls.values[record].astype(np.float64)
        filled = np.full(values.size, values[called].mean())
        if record < imputed.shape[1]:
            dosage = imputed[:, record] / CODES_PER_DOSAGE
            along = dosage - dosage[called].mean()
            if along[called].any():
                filled += along * (along[called] @ values[called]) / (along[called] @ along[called])
        codes[record] = np.rint(np.clip(np.where(called, values, filled), 0.0, 2.0) * CODES_PER_DOSAGE)
        stated[record] = float(np.ptp(values[called]) > 0.0)
    return codes.T, stated


def squared_correlations(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Column by column; 0 where either is constant."""
    result = np.zeros(first.shape[1])
    for column in range(result.size):
        one, other = (values[:, column].astype(np.float64) for values in (first, second))
        one, other = one - one.mean(), other - other.mean()
        scale = (one @ one) * (other @ other)
        result[column] = (one @ other) ** 2 / scale if scale > 0.0 else 0.0
    return result


def pooled_r2(values: np.ndarray, stated: np.ndarray, group: np.ndarray) -> np.ndarray:
    """A record's r^2 over all people, from the r^2 stated within the groups, as the pipeline's measurement step pools it."""
    parts = [values[group == number].astype(np.float64) for number in range(GROUP_SHARES.size)]
    means, variances = (np.column_stack([moment(part, axis=0) for part in parts]) for moment in (np.mean, np.var))
    models = [group_measurement_model(variance, stated) for variance in variances.T]
    return np.exp(pooled_measurement_model(models, means, variances, np.bincount(group, minlength=GROUP_SHARES.size)).log_reliability)


class Fit(NamedTuple):
    mean: np.ndarray
    deviation: np.ndarray
    """The posterior standard deviation of each effect."""
    variance: np.ndarray
    """The prior variance of each effect."""
    converged: bool


def fit(gram: np.ndarray, cross: np.ndarray, square: float, people: int, scale: np.ndarray, kind: np.ndarray) -> Fit:
    """The posterior of y = X b + e, b_j ~ N(0, v_kind(j) scale_j) and e ~ N(0, s), from X'X, X'y and y'y, with every v and s at the
    largest marginal likelihood."""
    kinds = int(kind.max()) + 1

    def posterior(logs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        variance, noise = np.exp(logs[kind]) * scale, np.exp(logs[kinds])
        root = np.sqrt(variance)
        precision = gram * root[:, None] * root / noise
        precision[np.diag_indices_from(precision)] += 1.0
        lower, failed = lapack.dpotrf(precision, lower=1, clean=1)
        inverse, failed_too = lapack.dtrtri(lower, lower=1)
        if failed or failed_too:
            raise np.linalg.LinAlgError("the posterior's precision has no factor")
        mean = root * (inverse.T @ (inverse @ (root * cross))) / noise
        return mean, np.sum(inverse**2, axis=0) * variance, variance, 2.0 * float(np.log(np.diag(lower)).sum())

    def objective(logs: np.ndarray) -> tuple[float, np.ndarray]:
        mean, spread, variance, log_determinant = posterior(logs)
        noise = np.exp(logs[kinds])
        value = 0.5 * (people * logs[kinds] + log_determinant + (square - mean @ cross) / noise)
        left = square - 2.0 * mean @ cross + mean @ gram @ mean
        by_kind = np.bincount(kind, 0.5 * (mean**2 / variance + spread / variance - 1.0), kinds)
        by_noise = 0.5 * (left / noise + cross.size - np.sum(spread / variance) - people)
        return value / people * 1e3, -np.append(by_kind, by_noise) / people * 1e3

    start = np.log(np.append(square / people * 0.01 / kinds / np.bincount(kind, scale, kinds), square / people))
    bounds = [(value - 16.0, value + 7.0) for value in start[:kinds]] + [(start[kinds] - 1.0, start[kinds] + 1.0)]
    found = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200, "ftol": 1e-13, "gtol": 1e-9})
    mean, spread, variance, _log_determinant = posterior(found.x)
    return Fit(mean, np.sqrt(spread), variance, bool(found.success))


def genetic_value(rng: np.random.Generator, genotypes: np.ndarray, causal: float) -> np.ndarray:
    """A random share ``causal`` of the records has effects, whose variance falls with the root of the genotype's."""
    variance = genotypes.var(axis=0, dtype=np.float64)
    effects = np.where((rng.random(variance.size) < causal) & (variance > 0.0), rng.standard_normal(variance.size), 0.0)
    if not effects.any():
        effects[np.argmax(variance)] = 1.0
    effects *= np.maximum(variance, 1e-9) ** -0.25
    return (genotypes.astype(np.float32) @ effects.astype(np.float32)).astype(np.float64)


def replicate(seed: int, size: Size = Size()) -> list[dict[str, object]]:
    """The rows of ``fits.tsv`` of one seed: its own people, genotypes, calls and traits, with every method on each."""
    rng = np.random.default_rng([20261216, seed])
    everybody = size.people + size.tested
    people = simulate_people(rng, everybody)
    panel = rng.permutation(everybody)[: min(PANEL, everybody // 2)]
    snvs, svs = np.empty((everybody, SNVS * size.blocks), dtype=np.uint8), np.empty((everybody, 2 * size.blocks), dtype=np.uint8)
    imputed = np.empty((everybody, size.blocks), dtype=np.uint8)
    for block in range(size.blocks):
        genotypes = simulate_block(rng, people.ancestry)
        snvs[:, SNVS * block : SNVS * (block + 1)] = genotypes[:, :SNVS]
        svs[:, [block, size.blocks + block]] = genotypes[:, SNVS:]
        imputed[:, block] = impute(genotypes[:, :SNVS], genotypes[:, SNVS], people.group, panel)
    calls = call(rng, svs, people.called)
    exact, paired = np.ones, slice(size.blocks)
    records = {
        "snv": (snvs, exact(snvs.shape[1])), "imputed": (imputed, squared_correlations(imputed, svs[:, paired])), "true": (svs, exact(svs.shape[1])),
        "naive": naive_rows(calls, imputed), "package": package_rows(calls, imputed, people.group),
    }

    # The covariates: the groups, and the African and American ancestry of the admixed.
    admixed = np.isin(people.group, (1, 2))[:, None]
    covariates = np.column_stack([np.eye(GROUP_SHARES.size)[people.group], people.ancestry[:, 1:3] * admixed])
    training = np.arange(everybody) < size.people
    solve = np.linalg.pinv(covariates[training])

    def beyond(values: np.ndarray) -> np.ndarray:
        return values - covariates @ (solve @ values[training])

    columns, scales, kinds, quality = [], [], [], {}
    for number, (name, (codes, stated)) in enumerate(records.items()):
        values = codes.astype(np.float64) / (1 if name in ("snv", "true") else CODES_PER_DOSAGE)
        r2 = pooled_r2(values, stated, people.group)
        if name in ("naive", "package"):
            true = squared_correlations(codes, svs)
            quality[name] = {f"{word}_r2_{which}": float(np.median(some[part])) for word, some in (("stated", r2), ("true", true))
                             for which, part in (("paired", paired), ("alone", slice(size.blocks, None)))}
        variance = values[training].var(axis=0)
        values = beyond(values)
        deviation = values[training].std(axis=0)
        known = np.flatnonzero((deviation > 0.0) & (r2 > 0.0))
        columns.append((values[:, known] / deviation[known]).astype(np.float32))
        scales.append(deviation[known] ** 2 * (variance[known] / r2[known]) ** -0.5)
        kinds.append(np.full(known.size, number))
    design, scale, kind = np.concatenate(columns, axis=1), np.concatenate(scales), np.concatenate(kinds)
    del columns
    pieces = np.array_split(np.arange(size.people), max(size.people // 10_000, 1))
    gram = sum(piece.T @ piece for piece in (design[part].astype(np.float64) for part in pieces))

    def across(values: np.ndarray) -> np.ndarray:
        return sum(design[part].astype(np.float64).T @ values[part] for part in pieces)

    names = list(records)
    membership = beyond(people.called.astype(np.float64))
    told = across(membership)
    for name in quality:
        own = kind == names.index(name)
        weights = np.linalg.solve(gram[np.ix_(own, own)] + 1e-3 * size.people * np.eye(own.sum()), told[own])
        quality[name]["membership_r2"] = float(told[own] @ weights / (membership[training] @ membership[training]))

    ran = {"commit": git("rev-parse", "HEAD"), "python": platform.python_version(), "processor": processor()}
    rows = []
    for heritability in HERITABILITIES:
        for scenario, (share, difference) in SCENARIOS.items():
            genetic = np.zeros(everybody)
            for genotypes, part, causal in ((snvs, 1.0 - share, 0.1), (svs, share, 0.2)):
                if part:
                    value = beyond(genetic_value(rng, genotypes, causal))
                    genetic += value * np.sqrt(heritability * part / value[training].var())
            trait = beyond(genetic + rng.standard_normal(everybody) * np.sqrt(1.0 - heritability) + difference * people.called)
            cross, square = across(trait), float(trait[training] @ trait[training])
            for method, parts in METHODS.items():
                chosen = np.isin(kind, [names.index(part) for part in parts])
                own_kind = np.unique(kind[chosen], return_inverse=True)[1]
                began = time.perf_counter()
                result = fit(gram[np.ix_(chosen, chosen)], cross[chosen], square, size.people, scale[chosen], own_kind)
                seconds = time.perf_counter() - began
                score = design[~training][:, chosen] @ result.mean
                r2, r2_trait = (float(squared_correlations(score[:, None], truth[~training, None])[0]) for truth in (genetic, trait))
                centred = score - score.mean()
                row = {
                    "scenario": scenario, "heritability": heritability, "seed": seed, "trained": "all", "people": size.people, "records": int(chosen.sum()),
                    "variants": "all", "method": method, "scored": "all", "r2": r2, "slope": float(centred @ genetic[~training] / (centred @ centred)),
                    "converged": "yes" if result.converged else "no", "seconds": seconds, "sv_share": share,
                    "sv_share_learned": float(result.variance[own_kind > 0].sum() / result.variance.sum()), "r2_trait": r2_trait, **ran,
                }
                if method in quality:
                    called = kind[chosen] == names.index(method)
                    row |= quality[method] | {"clear": float(np.mean(np.abs(result.mean[called]) > 1.96 * result.deviation[called]))}
                rows.append(row)
    return rows


def limited(seed: int, cores: int) -> list[dict[str, object]]:
    with threadpool_limits(cores):
        return [row | {"cores": cores} for row in replicate(seed)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs=2, metavar=("FIRST", "END"), default=(0, 40), help="from FIRST up to, not including, END")
    parser.add_argument("--workers", type=int, default=5, help="seeds at once, each on --cores cores and in about 12 GB")
    parser.add_argument("--cores", type=int, default=3)
    arguments = parser.parse_args()
    with ProcessPoolExecutor(arguments.workers) as pool:
        done = pool.map(partial(limited, cores=arguments.cores), range(*arguments.seeds))
        print(table_text((*FITS, *OWN), [row for rows in done for row in rows]), end="")


if __name__ == "__main__":
    main()
