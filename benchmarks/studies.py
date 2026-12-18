"""A study: people and traits whose truth is known, who of them trains, and how a score of the others is judged."""
from __future__ import annotations

import dataclasses

import numpy as np

from benchmarks import judge


@dataclasses.dataclass(frozen=True)
class Study:
    """People and traits whose truth is known. The first ``training`` people train and all others are held out."""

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
    """For each trait that ``best_score.references`` has been through: draws of the held-out people's genetic values from the exact posterior,
    beyond the covariates [people, draws]."""
    annotated: np.ndarray | None = None
    """What the distance to a gene adds to the log of each record's ``variance``."""

    @property
    def held(self) -> slice:
        """The held-out people."""
        return slice(self.training, None)


def judged(study: Study, trait: int, score: np.ndarray) -> dict[str, float]:
    """The held-out people's ``score`` against their true genetic value, both beyond the covariates. ``expected_r2`` is the mean over
    all truths that the data leave possible (``Study.likely``): the same on average as ``r2``, with less luck in it."""
    covariates = study.covariates[study.held]
    found = dict(zip(("r2", "slope"), judge.accuracy_beyond(covariates, study.genetic[study.held, trait], score)))
    if trait in study.likely:
        score, truths = judge.beyond(covariates, np.asarray(score, dtype=np.float64)), study.likely[trait]
        along, size = score @ truths, (score @ score) * np.einsum("ij,ij->j", truths, truths)
        found["expected_r2"] = float(np.mean(np.divide(along * np.abs(along), size, out=np.zeros_like(size), where=size > 0)))
    return found


def risks(study: Study, trait: int, score: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """How good the held-out people's ``predicted`` risks are, against their true ones: with few cases the drawn ones say little.
    ``excess_log_loss`` is above that of the true risks."""
    from benchmarks.contest import against_the_risk
    from benchmarks.methods import covariates_alone

    training, true = study.training, study.risk[study.held, trait]
    held = study.covariates[study.held]
    alone = covariates_alone(study.covariates[:training], study.traits[:training, trait])
    found = against_the_risk(true, held, {"genetic_mean": score, "predictive_mean": predicted}, alone[0] + held @ alone[1:])
    return found | {"excess_log_loss": found["expected_log_loss"] + float(np.mean(true * np.log(true) + (1 - true) * np.log1p(-true)))}
