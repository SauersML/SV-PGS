"""What drives SV-PGS: small simulated fits with every setting moved at once.

    uv run --with msprime python -m benchmarks.drivers --points 0 1024 --workers 8 --out drivers.jsonl

Each point is one setting of all ``KNOBS``, evenly spread (a scrambled Sobol sequence), with people, traits and noise of its own
seed. Every trait gets four scores: the package's, the package's with the SVs hidden, ridge regression, and the best possible one,
the exact posterior mean under the prior the effects came from. The same seed with one knob moved keeps the rest as it was: the
people in training are the first of one list, and causal records, effects and noise come from random numbers of their own.

``--panel`` gives the same settings to people made of real haplotypes (``panel_people``), whose SVs are real ones with their real
neighbours. The knob ``density`` then sets the length of the stretch of chromosome 22, and thereby how many of its records are taken.

One JSON line per point is added to ``--out``, or printed. A fit that fails or reaches ``--limit`` is a result, with its reason.
Each fit also says how much of the variance the SVs and the other records carry, beside the truth (``by_side``).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gzip
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from queue import Queue

import numba
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from benchmarks import panel_people, profile_log
from benchmarks.drivers_map import APART
from benchmarks.prior_study.arms import accuracy, laws_learned, learned_with, provenance, replaced
from benchmarks.prior_study.ceiling import conditional_terms, linked, sweep_once
from benchmarks.prior_study.exact_reml import fit_exact_gaussian
from benchmarks.run_commit import store as write_store
from benchmarks.simulate import CLASS_SHARE, CODES_PER_ALLELE, CLASSES, chromosome, imputed, principal_components, records_of
from sv_pgs import law_learning
from sv_pgs.effect_law import Nodes, SavedLaw, nodes_of, second_moment
from sv_pgs.learned_fit import GivenLaw

SEED = 20261216
KNOBS = {
    "people": (1_000, 8_000, True),
    "records": (500, 6_000, True),
    "heritability": (0.01, 0.5, True),
    "causal": (0.005, 1.0, True),
    "sv_variance": (0.0, 0.8, False),
    "frequency_power": (-1.0, 0.25, False),
    "density": (150, 2_000, True),
    "cases": (0.005, 0.5, True),
    "annotation": (0.0, 1.5, False),
    "sv_error": (0.0, 0.6, False),
    "minority": (0.0, 0.67, False),
    "traits": (1, 4, True),
}
"""Lowest and highest value, and whether it is spread evenly in the logarithm: people in training; records; share of the
trait's variance that is genetic; share of the records that are causal (of the SVs at least ``SV_CAUSAL``); share of the
genetic variance in SVs; power of 2p(1 - p) in an effect's variance; records per megabase; share of cases; standard deviation
of the log effect variance that the distance to a gene explains; r2 the SVs' genotypes lose to errors (other records lose an
eighth of it); share of the people from the two smaller populations; traits fitted together."""
MEASURED, ALIKE = 0.4, 1 / 16
"""The share of the points whose traits are measured, not yes/no (their ``cases`` is 0), and of those whose SVs' effects are
drawn exactly like every other record's (their ``sv_variance`` is None)."""
TEST = 3_000
SV_SHARE, SV_CAUSAL = 0.05, 0.1
SVS = 4
"""The first class of ``simulate.CLASSES`` that is structural."""
COMPONENTS = 5
BURN, SWEEPS, CHAINS = 400, 1_600, 2
LONGER = 1, 4, 16
"""The sampler runs again with so many times the sweeps where the r2 of its chains still differ by more than ``APART``."""
EVERY = 8
"""Every so many sweeps (times ``LONGER``) the state of a chain is one draw of the truth."""
RIDGE_DRAWS = 20
MEMORY = 3_000_000_000
TOLD = ("records", "true", "seen", "posterior", "low", "high", "prior", "true_per_allele", "posterior_per_allele")
"""What ``by_side`` says of the SVs and of the others: their number; the sum of their squared effects, in units of the trait's variance per
standard deviation of the true genotype and of the observed one; what the fit says of the second (the posterior mean, the 5th
and 95th percentile of the draws, and the learned prior); and the sum per allele, true and by the posterior. A yes/no trait's
true effects are the liability's and its fit's are log odds, so only shares can be compared."""


def between(name: str, at: float) -> float:
    """The value of a knob the part ``at`` of the way through its range."""
    low, high, log = KNOBS[name]
    return low * (high / low) ** at if log else low + (high - low) * at


def setting(point: int) -> dict[str, float | None]:
    """The knobs of ``point``."""
    at = dict(zip(KNOBS, qmc.Sobol(len(KNOBS), rng=SEED).random(2 ** point.bit_length())[point].tolist()))
    measured, alike = at["cases"] < MEASURED, at["sv_variance"] < ALIKE
    at |= {"cases": (at["cases"] - MEASURED) / (1 - MEASURED), "sv_variance": (at["sv_variance"] - ALIKE) / (1 - ALIKE)}
    knobs = {name: between(name, at[name]) for name in KNOBS}
    return knobs | {
        "people": round(knobs["people"]), "records": round(knobs["records"]), "traits": [1, 2, 4][int(3 * at["traits"])],
        "cases": 0.0 if measured else knobs["cases"], "sv_variance": None if alike else knobs["sv_variance"],
    }


@dataclasses.dataclass(frozen=True)
class Study:
    """The simulated people and traits. The first ``training`` people train and the last ``TEST`` are held out."""

    codes: np.ndarray
    """uint8 [records, people]: the observed dosage x 127."""
    genotypes: np.ndarray
    """uint8 [records, people]: the true count of ALT alleles."""
    records: dict[str, np.ndarray]
    covariates: np.ndarray
    training: int
    traits: np.ndarray
    """[people, traits], 0 and 1 for a yes/no trait."""
    genetic: np.ndarray
    """[people, traits]: the true genetic values, of the liability for a yes/no trait."""
    risk: np.ndarray | None
    """[people, traits]: each person's true chance of being a case, given genotypes, age and sex; None for measured traits."""
    causal: np.ndarray
    variance: np.ndarray
    """The prior the effects per ALT allele came from: each is zero, or with probability ``causal`` normal with ``variance``."""
    spread: np.ndarray
    """The variance of each record's true genotype."""
    noise: float
    """The variance of what the observed genotypes and the prior leave unexplained."""
    effects: np.ndarray
    """[traits, records]"""
    likely: dict[int, np.ndarray] = dataclasses.field(default_factory=dict)
    """For each trait that ``references`` has been through: draws of the held-out people's genetic values from the exact posterior,
    beyond the covariates [people, draws]."""
    annotated: np.ndarray | None = None
    """What the distance to a gene adds to the log of each record's ``variance``."""


def simulate(knobs: Mapping[str, float | None], seed: int, panel: panel_people.Panel | None = None) -> Study:
    """The people and traits of one setting of ``KNOBS`` (a measured trait has ``cases`` 0), the people from the coalescent or of the
    haplotypes of ``panel``. A function of the arguments alone."""
    draws = [np.random.default_rng([SEED, seed, stream]) for stream in range(6)]
    most = int(KNOBS["people"][1]) + TEST
    small = round(knobs["minority"] * most / 2)
    counts = {name: count for name, count in (("YRI", small), ("CEU", most - 2 * small), ("CHB", small)) if count}
    length = int(1e6 * knobs["records"] / knobs["density"])
    order, own = draws[0].permutation(most), int(draws[0].integers(2**31))
    if panel is None:
        position, centimorgans, alleles = chromosome(counts, length, int(knobs["records"]), order, own, True)
    else:
        position, centimorgans, alleles, records = panel.people(counts, length, int(knobs["records"]), SV_SHARE, order, own)
    training, frequency = int(knobs["people"]), alleles.mean(axis=1)
    share = np.where(np.arange(CLASS_SHARE.size) >= SVS, SV_SHARE / CLASS_SHARE[SVS:].sum(), (1 - SV_SHARE) / CLASS_SHARE[:SVS].sum()) * CLASS_SHARE
    if panel is None:
        records = records_of(position, frequency, draws[1], share)
    structural = records["kind"] >= SVS
    lost = np.clip(knobs["sv_error"] * np.where(structural, 1.0, 0.125), 1e-3, None)
    records["quality"] = draws[2].beta(20 * (1 - lost), 20 * lost)
    codes = imputed(alleles, frequency, records["quality"], draws[2])
    genotypes = alleles[:, 0::2] + alleles[:, 1::2]
    kept = np.r_[:training, most - TEST:most]

    closeness = -records["log_tss_distance"]
    annotated = knobs["annotation"] * (closeness - closeness.mean()) / closeness.std()
    scale = np.exp(knobs["frequency_power"] * np.log(2 * frequency * (1 - frequency)) + annotated)
    causal, spread, variance = np.full(position.size, knobs["causal"]), genotypes.var(axis=1), np.zeros(position.size)
    parts = [(np.ones(position.size, dtype=bool), 1.0)]
    if knobs["sv_variance"] is not None:
        causal[structural] = max(knobs["causal"], SV_CAUSAL)
        parts = [(structural, knobs["sv_variance"]), (~structural, 1 - knobs["sv_variance"])]
    for members, part in parts:
        variance[members] = scale[members] * part * knobs["heritability"] / np.sum((causal * spread * scale)[members])
    most_traits = int(KNOBS["traits"][1])
    drawn = (draws[3].random((most_traits, position.size)) < causal) * draws[3].standard_normal((most_traits, position.size))
    effects = drawn[: int(knobs["traits"])] * np.sqrt(variance)
    genetic = np.column_stack([row @ genotypes for row in effects])
    genetic -= genetic.mean(axis=0)

    age, sex = draws[4].normal(size=most), draws[4].integers(0, 2, most).astype(float)
    rest = np.sqrt(1 - knobs["heritability"]) * draws[5].standard_normal((most_traits, most))[: genetic.shape[1]].T
    known, risk = genetic + (0.2 * age + 0.2 * (sex - 0.5))[:, None], None
    traits = known + rest
    if knobs["cases"]:
        level = np.quantile(traits, 1 - knobs["cases"], axis=0)
        traits, risk = (traits > level).astype(float), ndtr((known - level) / np.sqrt(1 - knobs["heritability"]))[kept]
    common = np.minimum(frequency, 1 - frequency) > 0.05
    components = principal_components(codes[common], COMPONENTS, draws[1])
    table = {
        **records, "chromosome": np.ones(position.size, dtype=np.int64), "position": position, "centimorgans": centimorgans, "frequency": frequency,
        "annotation_noise": draws[1].normal(size=position.size), "annotation_names": np.array(["log_tss_distance", "in_exon", "annotation_noise"]),
        "class_names": np.array(CLASSES if panel is None else panel_people.CLASSES),
    }
    return Study(codes[:, kept], genotypes[:, kept].astype(np.uint8), table, np.column_stack([age, sex, components])[kept], training, traits[kept], genetic[kept], risk, causal, variance, spread,
                 1 - knobs["heritability"] + float(np.sum(causal * variance * spread * (1 - records["quality"]))), effects, annotated=annotated)


@numba.njit(cache=True, nogil=True)
def _next(seed: int, *state) -> None:
    np.random.seed(seed)
    sweep_once(*state)


def walk(design: np.ndarray, basis: np.ndarray, outcome: np.ndarray, gram: np.ndarray, noise: float | None, causal: np.ndarray, variance: np.ndarray, near: tuple, burn: int, sweeps: int, seed: int,
         total: np.ndarray) -> Iterator[np.ndarray]:
    """The effects after each of the ``sweeps`` (one array, changed in place), whose exact conditional means are added to ``total``.
    Without ``noise``, ``outcome`` says whether covariates + ``design``' effects + N(0, 1) is above zero (Albert and Chib 1993).
    ``design`` [records, people] is free of the covariates, whose orthonormal ``basis`` has flat effects."""
    rng = np.random.default_rng(seed)
    records, yes_no = gram.shape[0], noise is None
    beta, present, linear = np.zeros(records), np.zeros(records), np.zeros(outcome.size)
    conditional, offset, room = np.zeros(records), np.full(records, -np.inf), int(np.diff(near[0]).max())
    conditional_terms(gram, 1.0 if yes_no else noise, causal, variance, conditional, offset)
    here, there = np.empty(room), np.empty(room)
    field = (design @ outcome.astype(np.float32)).astype(np.float64)
    for sweep in range(burn + sweeps):
        if yes_no:
            chance = rng.random(outcome.size)
            liability = linear + np.where(outcome > 0.5, -ndtri(chance * ndtr(linear)), ndtri(chance * ndtr(-linear)))
            field = (design @ (liability - linear).astype(np.float32)).astype(np.float64)  # the design is free of the covariates' part
        _next(int(rng.integers(2**31)), field, gram, 1.0 if yes_no else noise, offset, conditional, beta, *near, here, there, total, present, sweep >= burn)
        if yes_no:
            linear = basis @ (basis.T @ liability + rng.standard_normal(basis.shape[1])) + beta.astype(np.float32) @ design
        if sweep >= burn:
            yield beta


def probit_mean(design: np.ndarray, basis: np.ndarray, outcome: np.ndarray, gram: np.ndarray, causal: np.ndarray, variance: np.ndarray, near: tuple, burn: int, sweeps: int, seed: int) -> np.ndarray:
    """Each effect's posterior mean for a yes/no ``outcome`` (``walk``). ``variance`` and the result are on the scale where the noise
    has variance 1."""
    total = np.zeros(gram.shape[0])
    for _effects in walk(design, basis, outcome, gram, None, causal, variance, near, burn, sweeps, seed, total):
        pass
    return total / sweeps


def beyond_covariates(study: Study, values: np.ndarray) -> np.ndarray:
    """What the covariates leave of the held-out people's ``values`` [people, ...]."""
    covariates = np.column_stack([np.ones(TEST), study.covariates[-TEST:]])
    return values - covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0]


def judged(study: Study, trait: int, score: np.ndarray) -> dict[str, float]:
    """The held-out people's ``score`` against their true genetic value, both beyond the covariates. ``expected_r2`` is the mean over
    all truths that the data leave possible (``Study.likely``): the same on average as ``r2``, with less luck in it."""
    r2, slope = accuracy(study.genetic[-TEST:, trait], score, np.column_stack([np.ones(TEST), study.covariates[-TEST:]]))
    found = {"r2": r2, "slope": slope}
    if trait in study.likely:
        score, truths = beyond_covariates(study, np.asarray(score, dtype=np.float64)), study.likely[trait]
        size = (score @ score) * np.einsum("ij,ij->j", truths, truths)
        found["expected_r2"] = float(np.mean(np.divide((score @ truths) ** 2, size, out=np.zeros_like(size), where=size > 0)))
    return found


def risks(study: Study, trait: int, score: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """How good the held-out people's ``predicted`` risks are, against their true ones: with few cases the drawn ones say little.
    ``excess_log_loss`` is above that of the true risks."""
    from benchmarks.contest import against_the_risk
    from benchmarks.methods import covariates_alone

    training, true = study.training, study.risk[-TEST:, trait]
    held = study.covariates[-TEST:]
    alone = covariates_alone(study.covariates[:training], study.traits[:training, trait])
    found = against_the_risk(true, held, {"genetic_mean": score, "predictive_mean": predicted}, alone[0] + held @ alone[1:])
    return found | {"excess_log_loss": found["expected_log_loss"] + float(np.mean(true * np.log(true) + (1 - true) * np.log1p(-true)))}


def references(study: Study, keep: Path | None = None) -> dict[str, list[dict[str, float]]]:
    """The best possible score and ridge regression, for each trait. ``apart`` is how far the r2 of the sampler's two chains
    are from each other after ``sweeps`` each. The best score's draws of the effects [draws, records] go to the file ``keep``."""
    started, training = time.perf_counter(), study.training
    dosages = study.codes.astype(np.float32) / 127
    dosages -= dosages[:, :training].mean(axis=1, keepdims=True)
    covariates = np.column_stack([np.ones(training), study.covariates[:training]])
    basis = np.linalg.qr(covariates)[0].astype(np.float32)
    ridge = fit_exact_gaussian(dosages[:, :training], covariates, study.traits[:training], RIDGE_DRAWS, SEED)
    ridged, best, kept = time.perf_counter(), [], {"effects": study.effects.astype(np.float32)}
    design = dosages[:, :training] - (dosages[:, :training] @ basis) @ basis.T
    gram = design @ design.T
    near = linked(gram)

    def chain(trait: int, times: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """The effects' posterior mean, and draws of them [draws, records]."""
        outcome, total = study.traits[:training, trait], np.zeros(gram.shape[0])
        noise, scale = (None, study.noise) if np.unique(outcome).size == 2 else (study.noise, 1.0)
        visited = walk(design, basis, outcome, gram, noise, study.causal, study.variance / scale, near, times * BURN, times * SWEEPS, seed, total)
        draws = np.array([(np.sqrt(scale) * effects).astype(np.float32) for sweep, effects in enumerate(visited) if sweep % (times * EVERY) == 0])
        return np.sqrt(scale) * total / (times * SWEEPS), draws

    traits = range(study.traits.shape[1])
    with ThreadPoolExecutor(CHAINS) as pool:
        for trait in traits:
            for times in LONGER:
                chains = list(pool.map(partial(chain, trait, times), range(CHAINS)))
                means = np.array([mean for mean, _draws in chains], dtype=np.float32)
                apart = float(np.ptp([judged(study, trait, mean @ dosages[:, -TEST:])["r2"] for mean in means]))
                if apart <= APART:
                    break
            kept[f"trait{trait}_effects"] = np.concatenate([draws for _mean, draws in chains])
            study.likely[trait] = beyond_covariates(study, (kept[f"trait{trait}_effects"] @ study.genotypes[:, -TEST:].astype(np.float32)).T.astype(np.float64))
            best.append(judged(study, trait, means.mean(axis=0) @ dosages[:, -TEST:]) | {"apart": apart, "sweeps": times * SWEEPS})
    if keep is not None:
        np.savez_compressed(keep, **kept)
    found = {"ridge": [judged(study, trait, ridge.effects[:, trait, 0] @ dosages[:, -TEST:]) for trait in traits], "best": best}
    seconds = {"ridge": ridged - started, "best": time.perf_counter() - ridged}
    return {method: [row | {"seconds": seconds[method] / len(traits)} for row in rows] for method, rows in found.items()}


def by_side(study: Study, trait: int, scoring: object) -> dict[str, list[float]]:
    """``TOLD`` for the SVs and for the others."""
    from all_of_us.effects import variant_effects

    count, rows = study.causal.size, scoring.store_rows
    found = variant_effects(scoring, np.full(count, float(CODES_PER_ALLELE)))
    draws = np.zeros((count, scoring.draw_count))
    draws[rows] = np.square(scoring.posterior_draws.tile(0, rows.size))
    observed = (study.codes[:, : study.training] / CODES_PER_ALLELE).var(axis=1)
    columns = {"true": np.square(study.effects[trait]) * study.spread, "seen": np.square(study.effects[trait]) * observed, "true_per_allele": np.square(study.effects[trait])}
    for name, values in (("posterior", found.standardized_second_moment), ("prior", scoring.posterior_draws.prior_variance), ("posterior_per_allele", found.second_moment)):
        columns[name] = np.zeros(count)
        columns[name][rows] = values
    told, structural = {}, study.records["kind"] >= SVS
    for name, members in (("SVs", structural), ("others", ~structural)):
        low, high = np.quantile(draws[members].sum(axis=0), (0.05, 0.95))
        sums = {column: float(values[members].sum()) for column, values in columns.items()} | {"records": float(np.count_nonzero(members)), "low": float(low), "high": float(high)}
        told[name] = [float(f"{sums[column]:.4g}") for column in TOLD]
    return told


def keep_posterior(path: Path, study: Study, scorings: Sequence, laws: Sequence[Mapping[str, np.ndarray]]) -> None:
    """What a later question about the effects needs: each trait's posterior draws, the law and noise it learned, and the truth."""
    arrays = {name: study.records[name] for name in ("kind", "sv_length", "frequency", "quality")} | {name: getattr(study, name) for name in ("effects", "causal", "variance", "spread")}
    for trait, (scoring, learned) in enumerate(zip(scorings, laws, strict=True)):
        law = dict(learned) | scoring.posterior_draws.arrays() | {name: getattr(scoring, name) for name in ("store_rows", "signed_scales", "coefficients")}
        arrays |= {f"trait{trait}_{name}": values for name, values in law.items()}
    np.savez_compressed(path, **{name: values.astype(np.float32) if values.dtype == np.float64 else values for name, values in arrays.items()})


def peak_gb(start: bool = False) -> float:
    """This process's peak memory since the last call with ``start``."""
    if start:
        Path("/proc/self/clear_refs").write_text("5")
    return int(re.search(r"VmHWM:\s+(\d+)", Path("/proc/self/status").read_text())[1]) / 1e6


@contextlib.contextmanager
def logged(log: io.StringIO, keep: Path | None) -> Iterator[None]:
    """Puts the ``log`` of what runs inside beside ``keep``, and its last lines into the error of a fit that fails."""
    try:
        yield
    except (Exception, Stopped) as error:
        error.add_note("\n".join(log.getvalue().splitlines()[-3:]))
        raise
    finally:
        if keep is not None:
            keep.with_suffix(".log.gz").write_bytes(gzip.compress(log.getvalue().encode()))


LAWS = ("learned", "unannotated", "true", "flat")
"""What a fit is told of the law of its effects: nothing; nothing, and no annotation either; the law that drew them; that one without what the annotation does, for as much genetic variance."""


def drawn_law(study: Study, flat: bool) -> GivenLaw:
    """The law that drew the effects of a measured trait of ``study``, as ``fit_models`` takes one: a record acts with a chance of its own, and its effect is then normal."""
    chance, variance = np.clip(study.causal, 1e-12, 1 - 1e-12), study.variance
    if flat:
        variance = variance / np.exp(study.annotated)
        variance = variance * np.sum(study.causal * study.variance * study.spread) / np.sum(study.causal * variance * study.spread)
    # A log-normal without width, and next to nothing for a record that doesn't act. The one column is the record's own log odds of acting.
    numbers, odds = np.array([0.0, 0.0, -20.0, -30.0, 1.0, 0.0]), (np.log(chance) - np.log1p(-chance))[:, None]

    def law(rows: np.ndarray, scales: np.ndarray, left: np.ndarray) -> Nodes:
        return nodes_of(numbers, odds[rows], np.log(variance[rows]) + 2 * np.log(scales / CODES_PER_ALLELE) + np.log(np.maximum(left, np.finfo(np.float64).tiny)))

    return law


@contextlib.contextmanager
def laws_at_records() -> Iterator[list[dict[str, list]]]:
    """Of every law learned inside, by start: its ``numbers``; over the trait's own records the share that ``acts`` and the genetic variance ``expected``; and the part of that in the records that don't act, ``small``."""
    learn, seen = law_learning.learn, []

    def learning(main: object, moment: object, columns: object, base: np.ndarray, *arguments: object, **options: object) -> object:
        found = learn(main, moment, columns, base, *arguments, **options)
        own, rows = found.chains.trait.own, []
        for numbers in (law["numbers"] for law in found.laws):
            law = nodes_of(numbers, columns, base)
            whole, others = second_moment(law)[own].sum(), second_moment(dataclasses.replace(law, acting=np.zeros(own.size)))[own] @ (1 - law.acting[own])
            rows.append((numbers.tolist(), float(law.acting[own].mean()), float(whole), float(others / whole)))
        seen.append(dict(zip(("numbers", "acts", "expected", "small"), map(list, zip(*rows)))))
        return found

    with replaced(law_learning, required=False, learn=learning):
        yield seen


def told_law(law: object, seen: Sequence[Mapping[str, list]]) -> dict[str, list] | None:
    """What each start of a fit learned of its law, ``effect_law.SavedLaw``'s fields and those of the one of ``laws_at_records`` with its numbers; None for a fit that learned none from samples."""
    if not isinstance(law, SavedLaw) or not law.starts.size:
        return None
    fields = {name: getattr(law, name).tolist() for name in ("starts", "columns", "spreads", "numbers", "matters", "factors", "prior")}
    return fields | next(found for found in seen if found["numbers"] == fields["numbers"])


def package(study: Study, hidden: bool, keep: Path | None = None, law: str = "learned") -> list[dict[str, object]]:
    """The package's fit of all traits together, for each trait; ``hidden``: every SV has one value in everybody. A trait without a fit has
    an r2 of 0. Its seconds are those of all traits together. The posterior goes to the file ``keep``, the log beside it. ``law``: one of ``LAWS``."""
    from sv_pgs import fit_model
    from sv_pgs.artifact import predict, save_model
    from sv_pgs.compute_budget import detect_compute_budget
    from sv_pgs.config import TraitType
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.model_acceptance import ending_notes, found_nothing, subset_refusals

    people, count = study.traits.shape
    training, binary = np.arange(people) < study.training, np.unique(study.traits).size == 2
    codes = np.where((study.records["kind"] >= SVS)[:, None], 0, study.codes).astype(np.uint8) if hidden else study.codes
    names = ("age", "sex", *[f"pc{component + 1}" for component in range(COMPONENTS)])
    budget, log = dataclasses.replace(detect_compute_budget(), host_bytes=MEMORY), io.StringIO()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        root = Path(scratch)
        np.save(root / "codes.npy", codes)
        np.savez(root / "records.npz", **study.records)
        write_store(root, root)
        (root / "work").mkdir()
        peak_gb(start=True)
        started = time.perf_counter()
        given = contextlib.nullcontext() if law in ("learned", "unannotated") else replaced(fit_model, fit_models=partial(fit_model.fit_models, laws=[drawn_law(study, law == "flat")] * count))
        with DosageStore.open(root / "store") as store, logged(log, keep), contextlib.redirect_stderr(log), laws_learned() as learned, laws_at_records() as seen, given:
            model = fit_model.fit(fit_model.FitRequest(
                store=store, store_columns=np.arange(people), covariates=study.covariates, covariate_names=names, covariate_columns=np.ones((count, len(names)), dtype=bool),
                targets=np.where(training[:, None], study.traits, np.nan), training=np.repeat(training[:, None], count, axis=1), model_names=tuple(f"trait{trait}" for trait in range(count)),
                trait_types=(TraitType.BINARY if binary else TraitType.QUANTITATIVE,) * count, research_ids=tuple(f"p{person}" for person in range(people)),
                log_variance_offset=None, annotated_prior=law != "unannotated", budget=budget, work_dir=root / "work", seed=SEED,
            ))
            seconds, peak = time.perf_counter() - started, peak_gb()
            predicted = predict(model, store, np.flatnonzero(~training), study.covariates[~training], budget)
        save_model(root / "model", model)
        verdicts = [profile_log.verdict(root / "model", trait) for trait in range(count)]
    terms, column = model.certificate, {name: place for place, name in enumerate(predicted.model_names)}

    def score(trait: int) -> dict[str, float]:
        if f"trait{trait}" in predicted.failed:
            return {"r2": 0.0, "slope": np.nan}
        means, expected = (values[:, column[f"trait{trait}"]] for values in (predicted.genetic.means, predicted.predictive_mean))
        return judged(study, trait, means) | (risks(study, trait, means, expected) if binary else {})

    if keep is not None:
        laws = [learned_with(learned, np.asarray(scoring.coefficients))[1] or {} for scoring in model.scoring]
        keep_posterior(keep, study, model.scoring, [law | {"noise": np.array(noise)} for law, noise in zip(laws, model.noise_variance, strict=True)])
    return [{
        **score(trait), **verdicts[trait], "seconds": seconds, "peak_gb": peak,
        "log": profile_log.row(log.getvalue()), "open_stages": int(terms["open_stages"][trait]), "never_tried": int(terms["never_tried"][trait]),
        "found_nothing": "yes" if found_nothing(terms)[trait] else "no", "settled": "yes" if terms["prior_settled"][trait] else "no",
        "components": int(terms["mixture_components"][trait]), "endings": ending_notes(terms, trait),
        "refusals": subset_refusals(model.refusals, [trait]), "effects": by_side(study, trait, model.scoring[trait]), "law": told_law(model.hyperparameters[trait], seen),
    } for trait in range(count)]


class Stopped(BaseException):
    """A fit reached its limit. Not an ``Exception``, so nothing in the package takes it for a failed step."""


AGAIN = 10.0
"""Seconds after which a limit strikes again. One alone can get lost: a first fit went on past its limit while its loops were compiled."""


@contextlib.contextmanager
def at_most(seconds: int) -> Iterator[None]:
    def stop(*_: object) -> None:
        raise Stopped(f"at the limit of {seconds} s")

    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds, AGAIN)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


METHODS = {
    "reference": references,
    "package": lambda study, keep: {"package": package(study, False, keep)},
    "without_svs": lambda study, keep: {"without_svs": package(study, True, keep)},
}


def point(number: int, seed: int, moved: Mapping[str, float | None], methods: Sequence[str], limit: int, keep: Path | None, panel: panel_people.Panel | None) -> dict[str, object]:
    """One point's line: its knobs, some of them ``moved`` to other values, what its traits came out as, and every score."""
    knobs, started = setting(number) | moved, time.perf_counter()
    study = simulate(knobs, seed, panel)
    structural, expected = study.records["kind"] >= SVS, study.causal * study.variance * study.spread
    row: dict[str, object] = {
        "point": number, "seed": seed, "haplotypes": "simulated" if panel is None else "real", "knobs": knobs, "moved": sorted(moved), "seconds_to_simulate": time.perf_counter() - started,
        "sv_share": float(expected[structural].sum() / expected.sum()), "genetic_variance": study.genetic.var(axis=0).tolist(),
        "causal_records": np.count_nonzero(study.effects, axis=1).tolist(), "causal_svs": np.count_nonzero(study.effects[:, structural], axis=1).tolist(), "failed": {},
    }
    for name in methods:
        began = time.perf_counter()
        try:
            with at_most(limit):
                row |= METHODS[name](study, keep and keep / f"{number}_{seed}_{'_'.join([name, *(['real'] if panel else []), *sorted(moved)])}.npz")
        except (Exception, Stopped) as error:  # a fit that fails is a result
            row["failed"][name] = {"why": f"{type(error).__name__}: {error}"[:300], "where": traceback.format_exc().splitlines()[-3:-1], "log": getattr(error, "__notes__", []), "seconds": time.perf_counter() - began}
    return row


QUARTILES = {"lower": 0.25, "upper": 0.75}


def moved_knob(text: str) -> tuple[str, float | None]:
    """``KNOB=VALUE`` as the knob and its value: a number, ``none``, or the ``lower`` or ``upper`` quartile of its range."""
    name, _, value = text.partition("=")
    if name not in KNOBS:
        raise argparse.ArgumentTypeError(f"{name} is none of {', '.join(KNOBS)}")
    if value == "none":
        return name, None
    number = between(name, QUARTILES[value]) if value in QUARTILES else float(value)
    return name, round(number) if name in ("people", "records", "traits") else number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--points", type=int, nargs=2, required=True, metavar=("FIRST", "END"))
    parser.add_argument("--seed-from", type=int, default=0, help="a point's seed is its number plus this")
    parser.add_argument("--move", type=moved_knob, action="append", default=[], metavar="KNOB=VALUE", help="the same studies with this knob at a number, or at the lower or upper quartile of its range; sv_variance=none draws the SVs' effects like the others'")
    parser.add_argument("--panel", type=Path, help="the folder that panel_people prepared: people made of its real haplotypes instead of the coalescent's")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--workers", type=int, default=1, help="points at a time, each in a process and on processors of its own")
    parser.add_argument("--threads", type=int, default=2, help="processors for each")
    parser.add_argument("--limit", type=int, default=2_400, help="seconds after which a fit is stopped")
    parser.add_argument("--keep", type=Path, help="an existing folder that gets each fit's posterior, the truth and the log, two files for each")
    parser.add_argument("--out", type=Path, help="the file that gets the lines; without it they are printed")
    parser.add_argument("--here", action="store_true", help=argparse.SUPPRESS)  # a point's own process, on the processors it was given
    arguments = parser.parse_args()
    numbers = range(*arguments.points)
    if arguments.here:
        panel = panel_people.Panel(arguments.panel) if arguments.panel else None
        for number in numbers:
            print(json.dumps(point(number, number + arguments.seed_from, dict(arguments.move), arguments.methods, arguments.limit, arguments.keep, panel)), flush=True)
        return
    processors, free = sorted(os.sched_getaffinity(0)), Queue()
    for worker in range(arguments.workers):
        free.put(processors[worker * arguments.threads : (worker + 1) * arguments.threads])
    about = provenance()
    environment = os.environ | {name: str(arguments.threads) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")}
    once = ["--seed-from", str(arguments.seed_from), "--limit", str(arguments.limit), "--methods", *arguments.methods, *(["--keep", str(arguments.keep)] if arguments.keep else []), *(["--panel", str(arguments.panel)] if arguments.panel else []),
            *[f"--move={name}={'none' if value is None else value}" for name, value in arguments.move]]

    def one(number: int) -> None:
        mine = free.get()
        command = [sys.executable, "-m", "benchmarks.drivers", "--here", *once, "--points", str(number), str(number + 1)]
        ended = subprocess.run(command, capture_output=True, text=True, env=environment, preexec_fn=lambda: os.sched_setaffinity(0, mine))
        free.put(mine)
        lines = ended.stdout.splitlines()
        row = json.loads(lines[-1]) if ended.returncode == 0 and lines else {"point": number, "seed": number + arguments.seed_from, "haplotypes": "real" if arguments.panel else "simulated", "knobs": setting(number) | dict(arguments.move), "moved": sorted(dict(arguments.move)), "failed": {"point": {"why": f"status {ended.returncode}", "where": ended.stderr.splitlines()[-4:]}}}
        line = json.dumps(row | {"cores": arguments.threads} | about) + "\n"
        if arguments.out is None:
            print(line, end="", flush=True)
            return
        with arguments.out.open("a") as handle:
            handle.write(line)
        print(number, "failed:", row["failed"], *[f"{name} {[round(entry['r2'], 3) for entry in row[name]]}" for name in ("best", "ridge", "package", "without_svs") if name in row], flush=True)

    with ThreadPoolExecutor(arguments.workers) as pool:
        list(pool.map(one, sorted(numbers, key=lambda number: -setting(number)["people"] * setting(number)["records"])))


if __name__ == "__main__":
    main()
