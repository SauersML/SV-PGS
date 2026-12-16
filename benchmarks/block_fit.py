"""The engine's empirical Bayes on orthogonal LD blocks held as Gram matrices, with three posterior approximations.

``BlockPoints`` answers ``scale_mixture_ep.fit_hyperparameters`` like the engine's own fixed points. "bound" is its
mean-field coordinate ascent (the engine's sweep kernel) with the evidence lower bound as evidence; "ep" is expectation
propagation with every block's exact covariance. The noise is known or, for "bound", re-estimated as the engine does.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import numba
import numpy as np
from scipy import linalg

from sv_pgs.gram_space import _gram_sweep
from sv_pgs.scale_mixture_ep import (
    Cavity, FixedPoint, GaussianPosterior, MixtureHyperparameters, ScaleMixturePrior, _data_value, class_log_density, log_scale, prior_second_moment, tilted_cumulants,
)

BYTES = 1 << 32
# The engine's kernel, compiled again without the interpreter's lock so that blocks run side by side.
_sweep_block = numba.njit(nogil=True, fastmath={"reassoc", "contract"})(_gram_sweep.py_func)
EP_SWEEPS = 150


@numba.njit(nogil=True, fastmath={"reassoc", "contract"})
def _tilt(precision, shift, log_density, variance, weights):
    """(log normalizer, mean, variance) of the lattice prior times exp(shift b - precision b^2 / 2), precision > 0."""
    peak, half = -np.inf, 0.5 * shift * shift
    for k in range(variance.shape[0]):
        ratio = 1.0 + variance[k] * precision
        weights[k] = log_density[k] - 0.5 * np.log(ratio) + half * variance[k] / ratio
        peak = max(peak, weights[k])
    total = first = second = 0.0
    for k in range(variance.shape[0]):
        weight, c = np.exp(weights[k] - peak), variance[k] / (1.0 + variance[k] * precision)
        total += weight
        first += weight * c
        second += weight * c * c
    first, second = first / total, second / total
    return peak + np.log(total), shift * first, first + shift * shift * (second - first * first)


@numba.njit(nogil=True)
def _site_gaps(cavity, mean, marginal, class_index, log_density, node_variance):
    """Each effect's log normalizer, and the summed KL between its tilted law's Gaussian and q's marginal; infinite where
    a cavity is improper."""
    weights, normalizer, gap = np.empty(log_density.shape[1]), np.empty(mean.shape[0]), 0.0
    for j in range(mean.shape[0]):
        if cavity[0, j] <= 0.0:
            return normalizer, np.inf
        normalizer[j], tilted_mean, tilted_variance = _tilt(cavity[0, j], cavity[1, j], log_density[class_index[j]], node_variance[j], weights)
        ratio = tilted_variance / marginal[j]
        gap += 0.5 * ((tilted_mean - mean[j]) ** 2 / marginal[j] + ratio - 1.0 - np.log(ratio))
    return normalizer, gap


@numba.njit(nogil=True, fastmath={"reassoc", "contract"})
def _ep_sweep(covariance, mean, precision, shift, class_index, log_density, node_variance, damping):
    """One pass of sequential EP in place: each site from its current cavity, then a rank-one update of q. A site whose
    cavity is improper waits for the others to move."""
    size = mean.shape[0]
    weights, column = np.empty(log_density.shape[1]), np.empty(size)
    for j in range(size):
        marginal = covariance[j, j]
        cavity_precision, cavity_shift = 1.0 / marginal - precision[j], mean[j] / marginal - shift[j]
        if cavity_precision <= 0.0:
            continue
        _normalizer, tilted_mean, tilted_variance = _tilt(cavity_precision, cavity_shift, log_density[class_index[j]], node_variance[j], weights)
        step = damping * (1.0 / tilted_variance - cavity_precision - precision[j])
        shift_step = damping * (tilted_mean / tilted_variance - cavity_shift - shift[j])
        precision[j] += step
        shift[j] += shift_step
        column[:] = covariance[j]
        scale = step / (1.0 + step * marginal)
        move = (shift_step - step * mean[j]) / (1.0 + step * marginal)
        for i in range(size):
            mean[i] += column[i] * move
            factor = scale * column[i]
            for k in range(size):
                covariance[i, k] -= factor * column[k]


class BlockPoints:
    def __init__(self, prior: ScaleMixturePrior, grams, scores, noise: float, inference: str, pool: ThreadPoolExecutor, square: float = 0.0, degrees: float = 0.0,
                 learn_noise: bool = False, tolerance: float = 1e-5) -> None:
        self.prior, self.grams, self.scores, self.noise, self.inference, self.pool = prior, grams, scores, float(noise), inference, pool
        self.square, self.degrees, self.learn_noise, self.tolerance = square, degrees, learn_noise, tolerance
        ends = np.cumsum([gram.shape[0] for gram in grams])
        self.spans = [slice(int(end - gram.shape[0]), int(end)) for end, gram in zip(ends, grams)]
        self.squares = np.concatenate([np.diag(gram) for gram in grams]).copy()
        count = prior.variant_count
        self.mean, self.variance, self.shift, self.third, self.fourth = (np.zeros(count) for _ in range(5))
        self.site_precision: np.ndarray | None = None
        self.site_shift = np.zeros(count)
        self.iterations = 0
        self.log: list[str] = []

    def blocks(self, function) -> list:
        return list(self.pool.map(function, range(len(self.grams))))

    # mean field

    def sweep(self, log_density, log_node_variance, node_variance) -> float:
        def one(block):
            span, gram = self.spans[block], self.grams[block]
            size = gram.shape[0]
            state = [getattr(self, name)[span] for name in ("mean", "variance", "shift", "third", "fourth")]
            field = self.scores[block] - gram @ state[0]
            divergence, spread, _sizes = _sweep_block(
                gram, field, np.arange(size), np.ones(size), self.squares[span], self.prior.class_index[span], log_density, node_variance[span], log_node_variance[span],
                self.noise, *state, np.zeros(size), 0.0, np.zeros(size),
            )
            fitted = float(state[0] @ (gram @ state[0])) - 2.0 * float(state[0] @ self.scores[block])
            return divergence, spread + fitted

        parts = np.array(self.blocks(one)).sum(axis=0)
        self.residual = self.square + parts[1]
        return -0.5 * self.degrees * np.log(2.0 * np.pi * self.noise) - 0.5 * self.residual / self.noise - parts[0]

    def solve_bound(self, hyperparameters) -> float:
        log_density = np.ascontiguousarray(class_log_density(self.prior, hyperparameters.coefficients))
        log_node_variance = log_scale(self.prior, hyperparameters.coefficients)[:, None] + self.prior.log_variance_grid[None, :]
        node_variance = np.exp(log_node_variance)
        value, last = self.sweep(log_density, log_node_variance, node_variance), np.inf
        while True:
            self.iterations += 1
            if self.learn_noise:
                self.noise = self.residual / self.degrees
            new = self.sweep(log_density, log_node_variance, node_variance)
            gain, value = new - value, new
            rate = min(max(gain, 0.0) / last, 0.999) if last > 0.0 else 0.0
            last = max(gain, 1e-300)
            if gain <= self.tolerance and gain * rate / (1.0 - rate) <= self.tolerance:
                return value

    def bound(self, hyperparameters) -> float:
        """The bound at its fixed point and the cavities there, without the response that the engine's outer loop asks for."""
        if getattr(hyperparameters, "noise", None) is not None:
            self.noise = float(hyperparameters.noise)
        self.evidence = self.solve_bound(hyperparameters)
        self.cavity = Cavity(precision=self.squares / self.noise, shift=self.shift.copy())
        return self.evidence

    def bound_response(self):
        omega, squares, noise = self.squares / self.noise, self.squares, self.noise
        mean, variance, shift, third, fourth = (getattr(self, name).copy() for name in ("mean", "variance", "shift", "third", "fourth"))
        factors = self.blocks(lambda b: linalg.lu_factor(self.grams[b] / noise + np.diag(1.0 / variance[self.spans[b]] - omega[self.spans[b]]), check_finite=False))

        def by_block(function, values):
            return np.concatenate(self.blocks(lambda b: function(b, values[self.spans[b]])))

        def solve(values):
            return by_block(lambda b, part: linalg.lu_solve(factors[b], part, check_finite=False), values)

        def off_diagonal(values):
            return by_block(lambda b, part: self.grams[b] @ part, values) - squares[:, None] * values

        mean_by_omega, variance_by_omega = -0.5 * (third + 2.0 * mean * variance), -0.5 * (fourth - variance**2) - mean * third
        if self.learn_noise:
            residual = np.concatenate([score - gram @ mean[span] for score, gram, span in zip(self.scores, self.grams, self.spans)])
            mean_one = solve((shift + mean_by_omega * omega / variance)[:, None])
            shift_one = off_diagonal(mean_one) / noise - shift[:, None]
            scalar = self.degrees - (2.0 * float(residual @ mean_one[:, 0]) + float(squares @ (third * shift_one[:, 0] - variance_by_omega * omega))) / noise

        def cavity_response(mean_by_z, variance_by_z, _tolerance=0.0):
            mean_step = solve(mean_by_z / variance[:, None])
            shift_step = -off_diagonal(mean_step) / noise
            if not self.learn_noise:
                return shift_step, np.zeros_like(shift_step)
            relative = ((-2.0 * (residual @ mean_step) + squares @ (variance_by_z + third[:, None] * shift_step)) / scalar / noise)[None, :]
            return shift_step + shift_one * relative, -omega[:, None] * relative

        return GaussianPosterior(cavity_response=cavity_response)

    # expectation propagation

    def solve_ep(self, hyperparameters):
        if self.site_precision is None:
            self.site_precision = 1.0 / prior_second_moment(self.prior, hyperparameters)
        log_density = np.ascontiguousarray(class_log_density(self.prior, hyperparameters.coefficients))
        node_variance = np.exp(log_scale(self.prior, hyperparameters.coefficients)[:, None] + self.prior.log_variance_grid[None, :])

        def one(block):
            """The block's fixed point: a sweep updates one site at a time, and the Gaussian is then formed afresh."""
            span = self.spans[block]
            precision, shift = self.site_precision[span].copy(), self.site_shift[span].copy()
            for sweep in range(EP_SWEEPS + 1):
                try:
                    upper = linalg.cholesky(self.grams[block] / self.noise + np.diag(precision), lower=False, overwrite_a=True, check_finite=False)
                except np.linalg.LinAlgError:  # negative sites have left the Gaussian improper: no fixed point from here
                    return precision, shift, shift, np.eye(shift.shape[0]), np.zeros((2, shift.shape[0])), np.nan, sweep, np.inf
                covariance = linalg.lapack.dpotri(upper, lower=0)[0]
                covariance = np.ascontiguousarray(np.triu(covariance) + np.triu(covariance, 1).T)
                mean = covariance @ (self.scores[block] / self.noise + shift)
                marginal = np.diag(covariance).copy()
                cavity = np.vstack([1.0 / marginal - precision, mean / marginal - shift])
                log_normalizer, gap = _site_gaps(cavity, mean, marginal, self.prior.class_index[span], log_density, node_variance[span])
                if gap <= self.tolerance / len(self.grams):
                    value = 0.5 * float((self.scores[block] / self.noise + shift) @ mean) - float(np.sum(np.log(np.diag(upper)))) + float(
                        np.sum(log_normalizer - 0.5 * mean**2 / marginal - 0.5 * np.log(marginal)))
                    return precision, shift, mean, covariance, cavity, value, sweep, gap
                # Sites that chase each other settle under shorter steps.
                _ep_sweep(covariance, mean, precision, shift, self.prior.class_index[span], log_density, node_variance[span], 0.5 ** (sweep // 25))
            return precision, shift, mean, covariance, cavity, np.nan, sweep, gap

        parts = self.blocks(one)
        self.iterations += max(part[6] for part in parts)
        if any(np.isnan(part[5]) for part in parts):
            self.log.append(f"EP did not converge in {sum(np.isnan(part[5]) for part in parts)} of {len(parts)} blocks after {EP_SWEEPS} sweeps: up to {max(part[7] for part in parts):.3g} nats left")
            return None
        self.site_precision, self.site_shift, self.mean = (np.concatenate([part[index] for part in parts]) for index in range(3))
        self.covariances = [part[3] for part in parts]
        self.variance = np.concatenate([np.diag(covariance) for covariance in self.covariances])
        self.cavity = Cavity(*np.hstack([part[4] for part in parts]))
        # With the mean field's constant, so that the two evidences compare.
        return sum(part[5] for part in parts) - 0.5 * self.degrees * np.log(2.0 * np.pi * self.noise) - 0.5 * self.square / self.noise

    def ep_response(self):
        covariances = self.covariances
        return GaussianPosterior(
            solve=lambda right, _tolerance: np.concatenate(self.blocks(lambda b: covariances[b] @ right[self.spans[b]])),
            variance_jvp=lambda weights: -np.concatenate(self.blocks(lambda b: covariances[b] ** 2 @ weights[self.spans[b]])),
        )

    # the empirical Bayes' view

    def __call__(self, hyperparameters: Sequence[MixtureHyperparameters]) -> list[FixedPoint | None]:
        (values,) = hyperparameters
        if getattr(values, "noise", None) is not None:  # a prior that comes with its own noise variance
            self.noise = float(values.noise)
        if self.inference == "ep":
            evidence = self.solve_ep(values)
            if evidence is None:
                return [None]
            cavity, posterior = self.cavity, self.ep_response()
            covariances = self.covariances

            def norm(direction):
                return float(sum(direction[span] @ np.linalg.solve(covariance, direction[span]) for span, covariance in zip(self.spans, covariances)))
        else:
            evidence = self.solve_bound(values)
            cavity = Cavity(precision=self.squares / self.noise, shift=self.shift.copy())
            self.third, excess = tilted_cumulants(self.prior, values, cavity, BYTES)
            self.fourth = excess + 3.0 * self.variance**2
            posterior, variance = self.bound_response(), self.variance.copy()

            def norm(direction):
                return float(np.sum(direction**2 / variance))
        self.evidence = evidence
        names = ("mean", "variance", "shift", "third", "fourth", "site_precision", "site_shift", "noise")
        held = {name: np.copy(getattr(self, name)) if getattr(self, name) is not None else None for name in names}

        def restore():
            for name, value in held.items():
                setattr(self, name, None if value is None else float(value) if name == "noise" else value.copy())

        return [FixedPoint(
            cavity=cavity, posterior=posterior, mean=self.mean.copy(), precision_norm=norm, effective_effects=float(np.sum(cavity.precision * self.variance)),
            restore=restore, evidence_offset=evidence - _data_value(self.prior, values.coefficients, cavity, BYTES),
        )]
