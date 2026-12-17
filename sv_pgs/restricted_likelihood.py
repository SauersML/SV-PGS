"""Ridge's evidence at every variance, from one Lanczos run.

A model with one Gaussian prior beta_j ~ N(0, v u_j) and noise sigma^2 has, after its covariates, y ~ N(0, sigma^2 (I + d K))
with d = v / sigma^2 and K = Xt diag(u) Xt' (``dual_solve``'s operator S = I + K at unit noise). Its restricted likelihood, its
residual and how many of the people's degrees of freedom it uses are all sums over K's spectrum,

    y'(I + d K)^-1 y,    log|I + d K|,    |(I + d K)^-1 y|^2,    tr (I + d K)^-1,

so the vectors that Lanczos builds from y and from random probes give them for every d at once (Golub and Meurant 2010, chapters
6 and 11). The two traces are the probes' averages: K probes add a share of 1 / K to the variance that the estimated d has
anyway. No fixed point, no search over more than one number, and nothing that can fail on finite data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize_scalar

from sv_pgs._typing import F64Array
from sv_pgs.dual_solve import DualGaussian, DualModels, apply_operator, mean_right_hand_side
from sv_pgs.memory_broker import to_host


@dataclass(frozen=True)
class RidgeEvidence:
    """The one variance ``variance`` (v) with the highest restricted likelihood, the ``noise`` there, and ``gain``, that
    likelihood's log over its value without any effect. ``residual_square`` is |y - f|^2 of ridge's prediction f of the training
    people and ``free`` = tr (I - df/dy). ``apart`` is the largest relative residual of the run's solves there."""

    variance: float
    noise: float
    gain: float
    residual_square: float
    free: float
    apart: float


@dataclass(frozen=True)
class _Spectrum:
    """One start's Gauss rule for K: its squared length, the nodes and weights, and what its solves' residuals are made of."""

    square: float
    nodes: F64Array
    weights: F64Array
    last: F64Array

    def total(self, values: F64Array) -> float:
        return self.square * float(self.weights @ values)


def _spectrum(square: float, diagonal: F64Array, beside: F64Array) -> _Spectrum:
    nodes, vectors = eigh_tridiagonal(diagonal, beside[:-1])
    # The operator is I + K, and K has no negative eigenvalue.
    return _Spectrum(square, np.maximum(nodes - 1.0, 0.0), vectors[0] ** 2, beside[-1] * vectors[0] * vectors[-1])


def ridge_evidence(
    gaussian: DualGaussian, relative_variances: F64Array, draw_count: int, seed: int, model: int = 0, known_noise: bool = False,
) -> RidgeEvidence:
    """``RidgeEvidence`` of one ``model`` of ``gaussian``, whose columns' prior variances are v ``relative_variances``.

    ``draw_count`` probes. The run ends where every start's solve at the best d has a relative residual of at most
    1 / sqrt(K r), r the residual degrees of freedom: a quadratic form is then off by at most about 1 / K nats. It ends after r
    steps at the latest, where Lanczos is complete. ``known_noise``: a binary model's, 1 in the metric of its sites."""
    xp = gaussian.array_module
    own = slice(model, model + 1)
    models = DualModels(gaussian.sample_weights[:, own], xp.asarray(relative_variances, dtype=xp.float64)[:, None], gaussian.covariates, xp)
    columns = xp.zeros(1 + draw_count, dtype=xp.int64)
    probes = np.random.default_rng(seed).standard_normal((gaussian.source.sample_count, draw_count))
    probes[to_host(gaussian.training)[:, model] == 0.0] = 0.0
    current = xp.concatenate([mean_right_hand_side(models, gaussian.targets[:, own], 0.0), models.complement(xp.asarray(probes), columns[1:])], axis=1)
    rank = int(np.count_nonzero(np.any(to_host(models.covariate_factor[0]) != 0.0, axis=0)))
    freedom = int(gaussian.training_counts[model]) - rank
    lengths = xp.linalg.norm(current, axis=0)
    squares = to_host(lengths) ** 2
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
            found = _best(spectra[0], spectra[1:], freedom, draw_count, known_noise)
            if found.apart <= 1.0 / np.sqrt(draw_count * freedom) or steps >= freedom:
                return found
        # A start whose Krylov space is complete goes on as zero.
        previous, current = current, image / xp.where(coupling > 0.0, coupling, 1.0)


def _best(outcome: _Spectrum, probes: list[_Spectrum], freedom: int, draw_count: int, known_noise: bool) -> RidgeEvidence:
    """``RidgeEvidence`` from the outcome's and the probes' spectra: the maximum over log d by a grid of doublings, from where the
    effects' variance is 1 / (K r) of the noise's to where it is K times it, and then between the best one's neighbours."""
    scale = freedom / sum(probe.square for probe in probes)
    # K is known to the resolution of I + K: below it, as where the covariates predict every record, no variance has an effect.
    mean_node = max(scale * sum(probe.total(probe.nodes) for probe in probes) / freedom, float(np.finfo(np.float64).eps))

    def noise_at(ratio: float) -> float:
        return 1.0 if known_noise else outcome.total(1.0 / (1.0 + ratio * outcome.nodes)) / freedom

    def value(log_ratio: float) -> float:
        ratio = float(np.exp(log_ratio))
        determinant = scale * sum(probe.total(np.log1p(ratio * probe.nodes)) for probe in probes)
        square = outcome.total(1.0 / (1.0 + ratio * outcome.nodes))
        return -0.5 * (determinant + (square if known_noise else freedom * np.log(square / freedom) + freedom))

    lowest, highest = -np.log(draw_count * freedom * mean_node), np.log(draw_count / mean_node)
    grid = np.linspace(lowest, highest, 1 + int(np.ceil((highest - lowest) / np.log(2.0))))
    top = int(np.argmax([value(point) for point in grid]))
    inside = minimize_scalar(lambda point: -value(point), bounds=(grid[max(top - 1, 0)], grid[min(top + 1, grid.size - 1)]), method="bounded")
    log_ratio = float(inside.x) if -inside.fun > value(grid[top]) else float(grid[top])
    ratio, noise = float(np.exp(log_ratio)), noise_at(float(np.exp(log_ratio)))
    nothing = -0.5 * (outcome.square if known_noise else freedom * np.log(outcome.square / freedom) + freedom)
    return RidgeEvidence(
        variance=ratio * noise, noise=noise, gain=value(log_ratio) - nothing,
        residual_square=outcome.total(1.0 / (1.0 + ratio * outcome.nodes) ** 2),
        free=scale * sum(probe.total(1.0 / (1.0 + ratio * probe.nodes)) for probe in probes),
        apart=max(ratio * abs(float(np.sum(part.last / (1.0 + ratio * part.nodes)))) for part in (outcome, *probes)),
    )
