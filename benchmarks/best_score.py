"""The best possible score of a study: the exact posterior mean under the law that drew its effects, by sampling. And ridge regression beside it."""
from __future__ import annotations

import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numba
import numpy as np
from scipy.special import ndtr, ndtri

from benchmarks import judge
from benchmarks.drivers_map import APART
from benchmarks.prior_study.ceiling import conditional_terms, linked, sweep_once
from benchmarks.prior_study.exact_reml import fit_exact_gaussian
from benchmarks.studies import Study, judged

BURN, SWEEPS, CHAINS = 400, 1_600, 2
LONGER = 1, 4, 16
"""The sampler runs again with so many times the sweeps where the r2 of its chains still differ by more than ``APART``."""
EVERY = 8
"""Every so many sweeps (times ``LONGER``) the state of a chain is one draw of the truth."""
RIDGE_DRAWS = 20


@numba.njit(cache=True, nogil=True)
def _next(seed: int, *state) -> None:
    np.random.seed(seed)
    sweep_once(*state)


def one_variance(gram: np.ndarray, noise: float | None, causal: np.ndarray, variance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The ``law`` of ``walk`` for effects that are normal with ``variance`` in the share ``causal`` and zero in the others."""
    conditional, offset = np.zeros((1, variance.size)), np.full((1, variance.size), -np.inf)
    conditional_terms(gram, 1.0 if noise is None else noise, causal, variance, conditional[0], offset[0])
    return offset, conditional


def walk(design: np.ndarray, basis: np.ndarray, outcome: np.ndarray, gram: np.ndarray, noise: float | None, law: tuple[np.ndarray, np.ndarray], near: tuple, burn: int, sweeps: int, seed: int,
         tally: np.ndarray) -> Iterator[np.ndarray]:
    """The effects after each of the ``sweeps`` (one array, changed in place), of which ``tally`` adds up what ``sweep_once`` says, whose
    ``offset`` and ``conditional`` are the ``law``. Without ``noise``, ``outcome`` says whether covariates + ``design``' effects + N(0, 1)
    is above zero (Albert and Chib 1993). ``design`` [records, people] is free of the covariates, whose orthonormal ``basis`` has flat effects."""
    rng = np.random.default_rng(seed)
    records, yes_no = gram.shape[0], noise is None
    beta, which, linear, room = np.zeros(records), np.zeros(records, dtype=np.int64), np.zeros(outcome.size), int(np.diff(near[0]).max())
    here, there = np.empty(room), np.empty(room)
    field = (design @ outcome.astype(np.float32)).astype(np.float64)
    for sweep in range(burn + sweeps):
        if yes_no:
            chance = rng.random(outcome.size)
            liability = linear + np.where(outcome > 0.5, -ndtri(chance * ndtr(linear)), ndtri(chance * ndtr(-linear)))
            field = (design @ (liability - linear).astype(np.float32)).astype(np.float64)  # the design is free of the covariates' part
        _next(int(rng.integers(2**31)), field, gram, 1.0 if yes_no else noise, *law, beta, which, *near, here, there, tally, sweep >= burn)
        if yes_no:
            linear = basis @ (basis.T @ liability + rng.standard_normal(basis.shape[1])) + beta.astype(np.float32) @ design
        if sweep >= burn:
            yield beta


def probit_mean(design: np.ndarray, basis: np.ndarray, outcome: np.ndarray, gram: np.ndarray, causal: np.ndarray, variance: np.ndarray, near: tuple, burn: int, sweeps: int, seed: int) -> np.ndarray:
    """Each effect's posterior mean for a yes/no ``outcome`` (``walk``). ``variance`` and the result are on the scale where the noise
    has variance 1."""
    tally = np.zeros((3, gram.shape[0]))
    for _effects in walk(design, basis, outcome, gram, None, one_variance(gram, None, causal, variance), near, burn, sweeps, seed, tally):
        pass
    return tally[0] / sweeps


def observed(study: Study) -> np.ndarray:
    """float32 [records, people]: the observed dosages, less their mean in training."""
    dosages = study.codes.astype(np.float32) / 127
    dosages -= dosages[:, : study.training].mean(axis=1, keepdims=True)
    return dosages


def with_constant(study: Study) -> np.ndarray:
    """The covariates of those who train, a constant before them."""
    return np.column_stack([np.ones(study.training), study.covariates[: study.training]])


def ridge(study: Study, seed: int) -> list[dict[str, float]]:
    """Ridge regression's score of each trait. ``seed`` is of its draws."""
    started, dosages, traits = time.perf_counter(), observed(study), range(study.traits.shape[1])
    fit = fit_exact_gaussian(dosages[:, : study.training], with_constant(study), study.traits[: study.training], RIDGE_DRAWS, seed)
    found = [judged(study, trait, fit.effects[:, trait, 0] @ dosages[:, study.held]) for trait in traits]
    seconds = (time.perf_counter() - started) / len(traits)
    return [score | {"seconds": seconds} for score in found]


def best(study: Study, keep: Path | None = None) -> list[dict[str, object]]:
    """The best possible score of each trait. ``apart`` is how far the r2 of the sampler's two chains are from each other after ``sweeps`` each, and it has ``converged`` where that is at
    most ``APART``. Its draws of the effects [draws, records] go to the file ``keep``. What it expects of the held-out people joins ``study.likely``."""
    started, training, dosages = time.perf_counter(), study.training, observed(study)
    basis = np.linalg.qr(with_constant(study))[0].astype(np.float32)
    found, kept = [], {"effects": study.effects.astype(np.float32)}
    design = dosages[:, :training] - (dosages[:, :training] @ basis) @ basis.T
    gram = design @ design.T
    near, causal = linked(gram), np.minimum(study.causal, 1 - 1e-9)  # the sampler's log odds are infinite at 1

    def chain(trait: int, times: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """The effects' posterior mean, and draws of them [draws, records]."""
        outcome, tally = study.traits[:training, trait], np.zeros((3, gram.shape[0]))
        noise, scale = (None, study.noise) if np.unique(outcome).size == 2 else (study.noise, 1.0)
        visited = walk(design, basis, outcome, gram, noise, one_variance(gram, noise, causal, study.variance / scale), near, times * BURN, times * SWEEPS, seed, tally)
        draws = np.array([(np.sqrt(scale) * effects).astype(np.float32) for sweep, effects in enumerate(visited) if sweep % (times * EVERY) == 0])
        return np.sqrt(scale) * tally[0] / (times * SWEEPS), draws

    traits = range(study.traits.shape[1])
    with ThreadPoolExecutor(CHAINS) as pool:
        for trait in traits:
            for times in LONGER:
                chains = list(pool.map(partial(chain, trait, times), range(CHAINS)))
                means = np.array([mean for mean, _draws in chains], dtype=np.float32)
                apart = float(np.ptp([judged(study, trait, mean @ dosages[:, study.held])["r2"] for mean in means]))
                if apart <= APART:
                    break
            kept[f"trait{trait}_effects"] = np.concatenate([draws for _mean, draws in chains])
            study.likely[trait] = judge.beyond(study.covariates[study.held], (kept[f"trait{trait}_effects"] @ study.genotypes[:, study.held].astype(np.float32)).T.astype(np.float64))
            score = judged(study, trait, means.mean(axis=0) @ dosages[:, study.held])
            found.append(score | {"apart": apart, "sweeps": times * SWEEPS, "converged": "yes" if apart <= APART else "no"})
    if keep is not None:
        np.savez_compressed(keep, **kept)
    seconds = (time.perf_counter() - started) / len(traits)
    return [score | {"seconds": seconds} for score in found]
