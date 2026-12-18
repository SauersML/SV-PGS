"""How good a score is for people outside the fit, written once for every benchmark.

The truth is a made-up trait's genetic value or, where nobody knows that, the trait itself. Where there are covariates, both the truth and
the score are taken beyond them first.
"""
import numpy as np


def beyond(covariates: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``values`` [people, ...] less their least-squares fit on the intercept and the covariates."""
    design = np.column_stack([np.ones(len(values)), covariates])
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def score_beyond(covariates: np.ndarray, score: np.ndarray) -> np.ndarray:
    """``score`` beyond the covariates; zero where what is left is only rounding, as for a constant score. A score that isn't a number for everybody is an error, not a score of nothing."""
    if not np.isfinite(score).all():
        raise ValueError(f"the score isn't a number for {np.count_nonzero(~np.isfinite(score))} of {score.size} people")
    left = beyond(covariates, score)
    return left if np.linalg.norm(left) > np.sqrt(np.finfo(np.float64).eps) * np.linalg.norm(score) else np.zeros(score.size)


def accuracy(truth: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """The squared correlation of the two, and the slope of the truth on the score, 1 for a posterior mean. The square is negative for a
    score that points the wrong way, so that chance alone gives 0 on average and not more. Where one of them is the same for
    everybody it is 0, and there is no slope."""
    if not np.ptp(truth) or not np.ptp(score):
        return 0.0, float("nan")
    truth, score = (values - values.mean() for values in (np.asarray(truth, dtype=np.float64), np.asarray(score, dtype=np.float64)))
    along, size = float(truth @ score), float(score @ score)
    return along * abs(along) / (size * float(truth @ truth)), along / size


def accuracy_beyond(covariates: np.ndarray, truth: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """``accuracy`` of what the covariates leave of both."""
    return accuracy(beyond(covariates, truth), score_beyond(covariates, score))
