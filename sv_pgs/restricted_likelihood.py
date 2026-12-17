"""Ridge's evidence at every variance, from one Lanczos run.

A model with one Gaussian prior beta_j ~ N(0, v u_j) and noise sigma^2 has, after its covariates, y ~ N(0, sigma^2 (I + d K))
with d = v / sigma^2 and K = Xt diag(u) Xt' (``dual_solve``'s operator S = I + K at unit noise). Its restricted likelihood is
made of two sums over K's spectrum, y'(I + d K)^-1 y and log|I + d K|, so the vectors that Lanczos builds from y and from random
probes give it for every d at once (Golub and Meurant 2010, chapters 6 and 11). The determinant is the probes' average: K probes
add a share of 1 / K to the variance that the estimated d has anyway.

Where the signal is weak or the cases are few, the likelihood hardly tells the variances apart, and the most likely one is often
none at all, although the direction of the score is as good as ever. So the variance is not the most likely one. The share of the
outcome's variance that is genetic is taken as equally likely anywhere from 0 to 1, and its average given the data is used. The
share is d k / (e + d k) for K's mean eigenvalue k, where e is a person's own noise in units of sigma^2: 1, and for a yes/no trait,
whose noise is 1 in the metric of its weights w, the mean of w times pi^2 / 3, the logistic distribution's variance. No fixed point,
no search, and never nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import expit

from sv_pgs._typing import F64Array
from sv_pgs.dual_solve import DualGaussian, DualModels, apply_operator, mean_right_hand_side
from sv_pgs.memory_broker import to_host


LOGISTIC_VARIANCE = np.pi**2 / 3.0


@dataclass(frozen=True)
class RidgeEvidence:
    """The one variance ``variance`` (v) at the average genetic share given the data, the ``noise`` there, and ``gain``, the log of the
    restricted likelihood's average over the shares over its value without any effect. ``apart`` is the largest relative residual of
    the run's solves, averaged over the shares given the data."""

    variance: float
    noise: float
    gain: float
    apart: float


@dataclass(frozen=True)
class _Spectrum:
    """One start's Gauss rule for K: its squared length, the nodes and weights, and what its solves' residuals are made of."""

    square: float
    nodes: F64Array
    weights: F64Array
    last: F64Array


def _spectrum(square: float, diagonal: F64Array, beside: F64Array) -> _Spectrum:
    nodes, vectors = eigh_tridiagonal(diagonal, beside[:-1])
    # The operator is I + K, and K has no negative eigenvalue.
    return _Spectrum(square, np.maximum(nodes - 1.0, 0.0), vectors[0] ** 2, beside[-1] * vectors[0] * vectors[-1])


def ridge_evidence(gaussian: DualGaussian, relative_variances: F64Array, draw_count: int, seed: int, known_noise: bool = False) -> RidgeEvidence:
    """``RidgeEvidence`` of the one model of ``gaussian``, whose columns' prior variances are v ``relative_variances``.

    ``draw_count`` probes. The run ends where every start's solves have an average relative residual of at most 1 / sqrt(K r), r the
    residual degrees of freedom: a quadratic form is then off by at most about 1 / K nats. It ends after r steps at the latest,
    where Lanczos is complete. ``known_noise``: a binary model's, 1 in the metric of its sites."""
    xp = gaussian.array_module
    models = DualModels(gaussian.sample_weights, xp.asarray(relative_variances, dtype=xp.float64)[:, None], gaussian.covariates, xp)
    columns = xp.zeros(1 + draw_count, dtype=xp.int64)
    probes = np.random.default_rng(seed).standard_normal((gaussian.source.sample_count, draw_count))
    probes[to_host(gaussian.training)[:, 0] == 0.0] = 0.0
    current = xp.concatenate([mean_right_hand_side(models, gaussian.targets, 0.0), models.complement(xp.asarray(probes), columns[1:])], axis=1)
    rank = int(np.count_nonzero(np.any(to_host(models.covariate_factor[0]) != 0.0, axis=0)))
    freedom = int(gaussian.training_counts[0]) - rank
    lengths = xp.linalg.norm(current, axis=0)
    squares = to_host(lengths) ** 2
    if squares[0] == 0.0:
        raise FloatingPointError("the covariates leave nothing of the outcome")
    own_noise = float(xp.sum(gaussian.sample_weights)) / int(gaussian.training_counts[0]) * LOGISTIC_VARIANCE
    current /= lengths
    previous, coupling = xp.zeros_like(current), xp.zeros_like(lengths)
    diagonal: list[F64Array] = []
    beside: list[F64Array] = []
    while True:
        image = apply_operator(gaussian.source, models, current, columns, 0.0, gaussian.count, "ridge-evidence")
        along = xp.sum(image * current, axis=0)
        image -= along * current + coupling * previous
        coupling = xp.linalg.norm(image, axis=0)
        diagonal.append(to_host(along))
        beside.append(to_host(coupling))
        steps = len(diagonal)
        if steps & (steps - 1) == 0 or steps >= freedom:
            spectra = [_spectrum(squares[column], np.array(diagonal)[:, column], np.array(beside)[:, column]) for column in range(1 + draw_count)]
            found = _average(spectra[0], spectra[1:], freedom, draw_count, own_noise if known_noise else None)
            if found.apart <= 1.0 / np.sqrt(draw_count * freedom) or steps >= freedom:
                return found
        # A start whose Krylov space is complete goes on as zero.
        previous, current = current, image / xp.where(coupling > 0.0, coupling, 1.0)


def _average(outcome: _Spectrum, probes: list[_Spectrum], freedom: int, draw_count: int, own_noise: float | None) -> RidgeEvidence:
    """``RidgeEvidence`` from the outcome's and the probes' spectra: the trapezoid rule over the share's log odds, from a share of 1 / (K r) to
    one of K / (1 + K). ``own_noise``: e of a yes/no trait, None for a quantitative one."""
    known_noise = own_noise is not None
    scale = freedom / sum(probe.square for probe in probes)
    # K is known to the resolution of I + K.
    mean_node = max(scale * sum(probe.square * float(probe.weights @ probe.nodes) for probe in probes) / freedom, float(np.finfo(np.float64).eps))
    # The likelihood's information about log d is at most r / 2: steps of one standard error at the least, where the rule is exact to 1e-8.
    step = np.sqrt(2.0 / freedom)
    odds = np.arange(-np.log(draw_count * freedom), np.log(draw_count) + step, step)
    unit = (own_noise if known_noise else 1.0) / mean_node
    shares, ratios = expit(odds), np.exp(odds)[:, None] * unit
    square = outcome.square * ((1.0 / (1.0 + ratios * outcome.nodes)) @ outcome.weights)
    determinant = scale * sum(probe.square * (np.log1p(ratios * probe.nodes) @ probe.weights) for probe in probes)
    gains = -0.5 * (determinant + (square - outcome.square if known_noise else freedom * np.log(square / outcome.square)))
    density = gains + np.log(shares * expit(-odds))
    chance = np.exp(density - density.max())
    total = float(chance.sum())
    chance /= total
    share = float(chance @ shares)
    ratio = share / (1.0 - share) * unit
    noise = 1.0 if known_noise else outcome.square * float(outcome.weights @ (1.0 / (1.0 + ratio * outcome.nodes))) / freedom
    residuals = [np.abs((ratios / (1.0 + ratios * part.nodes)) @ part.last) for part in (outcome, *probes)]
    return RidgeEvidence(variance=ratio * noise, noise=noise, gain=float(density.max() + np.log(total * step)), apart=float(chance @ np.max(residuals, axis=0)))
