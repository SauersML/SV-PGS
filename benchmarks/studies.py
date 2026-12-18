"""A study: people and traits whose truth is known, who of them trains, and how a score of the others is judged."""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.special import expit

from benchmarks import judge

RISKS = "calibrated_saved", "calibrated_top", "auc_gain", "own_saved", "own_top"
"""What ``calibrated`` finds, for the columns of an experiment."""
TOP = 0.05
"""The share of people with the highest predicted risks, those a study would call first."""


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
    """For each trait that ``best_score.best`` has been through: draws of the held-out people's genetic values from the exact posterior,
    beyond the covariates [people, draws]."""
    annotated: np.ndarray | None = None
    """What the distance to a gene adds to the log of each record's ``variance``."""
    calibration: int = 0
    """So many of the held-out people, the first ones, calibrate a yes/no trait's prediction, which is then judged on the others (``calibrated``)."""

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


def without_the_score(study: Study, trait: int) -> np.ndarray:
    """The held-out people's log odds of being a case, from the covariates alone."""
    from benchmarks.methods import covariates_alone

    alone = covariates_alone(study.covariates[: study.training], study.traits[: study.training, trait])
    return alone[0] + study.covariates[study.held] @ alone[1:]


def risks(study: Study, trait: int, score: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """How good the held-out people's ``predicted`` risks are, against their true ones: with few cases the drawn ones say little.
    ``excess_log_loss`` is above that of the true risks."""
    from benchmarks.contest import against_the_risk

    true = study.risk[study.held, trait]
    found = against_the_risk(true, study.covariates[study.held], {"genetic_mean": score, "predictive_mean": predicted}, without_the_score(study, trait))
    return found | {"excess_log_loss": found["expected_log_loss"] + float(np.mean(true * np.log(true) + (1 - true) * np.log1p(-true)))}


def calibrated(study: Study, trait: int, prediction: np.ndarray, log_odds: bool) -> dict[str, float]:
    """What a ``prediction`` of a yes/no trait is worth to a study that calibrates it on people of its own, against the true risks of others: the log loss that it takes off the covariates
    alone (``saved``), its predicted over the true risk of the ``TOP`` (``top``), and what it adds to the covariates' AUC. If it is ``log_odds``, also both risks as they come (``own``).
    There is no calibration where the people for it are all controls, or all cases, or where the prediction separates them: then its two numbers are missing."""
    from all_of_us.held_out_comparison import RecalibrationSeparationError
    from all_of_us.probability_calibration import FrozenCalibration
    from benchmarks.contest import expected_auc, expected_log_loss

    if not study.calibration:
        return {}
    outcome, risk = study.traits[study.held, trait][: study.calibration], study.risk[study.held, trait][study.calibration :]
    alone, others = without_the_score(study, trait)[study.calibration :], prediction[study.calibration :]

    def worth(kind: str, predicted: np.ndarray) -> dict[str, float]:
        chance = expit(predicted)
        top = chance >= np.quantile(chance, 1 - TOP)
        return {f"{kind}_saved": expected_log_loss(alone, risk) - expected_log_loss(predicted, risk), f"{kind}_top": float(chance[top].mean() / risk[top].mean())}

    found = {"auc_gain": expected_auc(others, risk) - expected_auc(alone, risk)} | (worth("own", others) if log_odds else {})
    try:
        found |= worth("calibrated", FrozenCalibration.fit(prediction[: study.calibration], outcome).logits(others))
    except RecalibrationSeparationError:
        pass
    return found
