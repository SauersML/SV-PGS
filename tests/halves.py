"""Yes/no traits' weights as a card has them: their roots are float16 numbers (``cuda/log_odds.cu``)."""
from __future__ import annotations

import numpy as np

from sv_pgs.covariates import covariate_whitener
from sv_pgs.yes_no_terms import Reference


def in_halves(weights: np.ndarray) -> np.ndarray:
    return np.square(np.sqrt(weights).astype(np.float16).astype(np.float64))


def weighing(reference: Reference, covariates: np.ndarray, weights: np.ndarray) -> Reference:
    """The ``reference`` with these ``weights``, and what the ``covariates`` [person][.] explain by them."""
    return reference._replace(weights=weights, factor=np.asarray(covariate_whitener(np, np.sqrt(weights)[:, None] * covariates), dtype=np.float64))
