"""How good a score is for people outside the fit, written once for every benchmark.

First take the covariates off the truth (``beyond``) and off the score (``score_beyond``), then compare the two (``accuracy``). The truth
is a made-up trait's genetic value or, where nobody knows that, the trait itself.
"""
import numpy as np

from all_of_us.held_out_comparison import residualized


def beyond(covariates: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``values`` less their least-squares fit on the intercept and the covariates."""
    return residualized(values, np.column_stack([np.ones(values.size), covariates]))


def score_beyond(covariates: np.ndarray, score: np.ndarray) -> np.ndarray:
    """``score`` beyond the covariates; zero where what is left is only rounding, as for a constant score. A score that isn't a number for everybody is an error, not a score of nothing."""
    if not np.isfinite(score).all():
        raise ValueError(f"the score isn't a number for {np.count_nonzero(~np.isfinite(score))} of {score.size} people")
    left = beyond(covariates, score)
    return left if np.linalg.norm(left) > np.sqrt(np.finfo(np.float64).eps) * np.linalg.norm(score) else np.zeros(score.size)


def accuracy(truth: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """The r2 of the two, whose means are off, and the slope of the truth on the score, 1 for a posterior mean. The r2 is negative
    for a score that points the wrong way, so that chance alone gives 0 on average and not more. Without a score, or without
    a truth that varies, the r2 is 0 and there is no slope."""
    if not truth.any() or not score.any():
        return 0.0, float("nan")
    along, size = float(truth @ score), float(score @ score)
    return along * abs(along) / (size * float(truth @ truth)), along / size
