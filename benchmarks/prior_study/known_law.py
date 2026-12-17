"""A trait's law from what is published about other traits; the trait itself gives only its total variance.

    uv run python -m benchmarks.prior_study.known_law COHORT OUT TRAIT ... [--arms known middle plain]

COHORT is one of ``law_test.py`` with its products, and OUT gets a law's file for each trait and arm, for ``law_test test``.

**Published** (``published_prior.py`` and ``law_prior.py`` name the papers): the number of acting variants in a genome with its spread over traits, for measured traits, diseases, and diseases studied with fewer than 10,000 cases;
the power of the frequency, -.5, which flattens among rare records; enrichments of conserved places (13.3) and coding sequence (7 with the untranslated parts), nearly all of it in how many variants act. Structural
variants get nothing of their own: one preprint prints a factor of 9, and a law centred there loses where they are like all others.

**The spread over traits** becomes a spread over sizes. With weight w_k a trait has N_k acting records of equal expected size T / N_k. A record is then of size k with probability w_k N_k / M, and every k holds the
share w_k of the total T. So the law expects some large effects and many small ones, although each trait alone may have one size.

**The total T** is a moment estimate, no evidence and no bound. With K = sum over records of d_j x_j x_j' for the law's own relative variances d_j,

    E[y'K y] = T tr(K^2) + s^2 tr(K),   E[y'y] = T tr(K) + s^2 n,

and its standard error without any effect is s^2 (2 / (tr(K^2) - tr(K)^2 / n))^(1/2). T is the mean of the normal law with this centre and error above 0. It needs one product with K for each of a few random vectors at full
size; here the products are given.

**The traits** ``published``, ``faint``, ``disease`` and ``sparse`` of the common test were drawn from these same numbers. A good score there shows only that the total was found.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

from benchmarks.law_test import Trait, commit, pieces, write_law
from benchmarks.prior_study.law_prior import AUTOSOMES
from benchmarks.prior_study.published_prior import ACTING, POWER, SPREAD, TURN
from benchmarks.simulate import CODES_PER_ALLELE

ENRICHED = {"conserved": 13.3, "in_exon": 7.0}
"""Heritability per record that has it over that of all records."""
ROUNDS = 100
FEW = 10_000
"""Cases below which a disease counts as one with few."""
STEPS = np.linspace(-2, 2, 9)
"""The numbers of acting records looked at, in standard deviations of their log10."""
ARMS = {"known": (True, True), "middle": (False, True), "plain": (True, False)}
"""With the spread over traits or only its middle; with annotations or without."""


def factors(records: dict[str, np.ndarray]) -> np.ndarray:
    """How much more often each record acts than one without any annotation. Annotations overlap, so their factors are found together: each one alone then has the published enrichment against all records."""
    factor = np.ones(records["position"].size)
    for _ in range(ROUNDS):
        for name, enrichment in ENRICHED.items():
            has = records[name].astype(bool)
            if has.any() and not has.all():
                part = min(enrichment * has.mean(), 0.9)
                factor[has] *= part / (1 - part) * factor[~has].sum() / factor[has].sum()
    return factor


def relative_law(records: dict[str, np.ndarray], spread: np.ndarray, left: np.ndarray, kind: str, spreads: bool, annotated: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each record's chances of every size, the sizes, and its variance per allele at size 1, for a total of 1."""
    genome = np.ptp(records["position"]) / (AUTOSOMES * 1e6)
    counts = ACTING[kind] * genome * 10 ** (SPREAD[kind] * STEPS if spreads else np.zeros(1))
    weights = norm.pdf(STEPS) / norm.pdf(STEPS).sum() if spreads else np.ones(1)
    factor, scale = factors(records) if annotated else np.ones(spread.size), (spread + TURN) ** POWER
    chance = np.minimum(1.0, counts * (factor / factor.sum())[:, None])
    size = 1 / ((chance * (scale * left)[:, None]).sum(axis=0))
    acts = chance * weights
    return np.column_stack([1 - acts.sum(axis=1), acts]), np.concatenate([[0.0], size]), scale


def total(gram: np.ndarray, score: np.ndarray, expected: np.ndarray, square: float, people: int) -> tuple[float, float, float]:
    """The moment estimate of the factor on the variances ``expected`` (per allele), its standard error, and its mean above 0."""
    weight = expected / CODES_PER_ALLELE**2
    own = float(weight @ np.diag(gram).astype(np.float64))
    pairs = sum(float(weight[piece] @ (np.square(gram[piece], dtype=np.float64) @ weight)) for piece in pieces(len(gram)))
    inside = pairs - own**2 / people
    estimate, error = (float(weight @ np.square(score)) - own * square / people) / inside, square / people * np.sqrt(2 / inside)
    return estimate, error, float(estimate + error * np.exp(norm.logpdf(estimate / error) - norm.logcdf(estimate / error)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("traits", nargs="+")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    given = parser.parse_args()
    given.out.mkdir(parents=True, exist_ok=True)
    records, spreads, scores = dict(np.load(given.cohort / "records.npz")), np.load(given.cohort / "spreads.npz"), np.load(given.cohort / "scores.npz")
    gram = np.load(given.cohort / "gram.npy", mmap_mode="r")
    for name in given.traits:
        trait = Trait(given.cohort, name)
        people = int(trait.training.sum())
        kind = "measured" if trait.cases is None else "few cases" if trait.cases * people < FEW else "disease"
        for arm in given.arms:
            began = time.perf_counter()
            share, size, scale = relative_law(records, spreads["spread"], spreads["left"], kind, *ARMS[arm])
            estimate, error, used = total(gram, scores[name], share @ size * scale, trait.variance * people, people)
            write_law(given.out / f"{name}.{arm}.npz", share, np.arange(scale.size), size * used, scale, "trait", label=f"F, {arm}", commit=commit(), seconds=round(time.perf_counter() - began, 1), converged=True)
            print("TOTAL", name, arm, kind, f"estimate {estimate / trait.variance:.5f} error {error / trait.variance:.5f} used {used / trait.variance:.5f} true {1 - trait.noise / trait.variance:.5f} acting {share[:, 1:].sum():.0f}", flush=True)


if __name__ == "__main__":
    main()
