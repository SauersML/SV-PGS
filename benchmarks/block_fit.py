"""The engine's empirical Bayes on orthogonal LD blocks held as Gram matrices, with three posterior approximations.

``BlockPoints`` answers ``empirical_bayes.fit_hyperparameters`` like the engine's own fixed points. "bound" is its
mean-field coordinate ascent (the engine's sweep kernel) with the evidence lower bound as evidence; "ep" is expectation
propagation with every block's exact covariance. The noise is known or, for "bound", re-estimated as the engine does.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import numba
import numpy as np
from scipy import linalg

from sv_pgs.empirical_bayes import FixedPoint
from sv_pgs.gram_space import _gram_sweep
from sv_pgs.prior_curvature import GaussianPosterior
from sv_pgs.scale_mixture_ep import Cavity, MixtureHyperparameters, ScaleMixturePrior, class_log_density, log_scale, prior_second_moment
from sv_pgs.tilted_moments import _data_value, tilted_cumulants, tilted_moments

BYTES = 1 << 32
# The engine's kernel, compiled again without the interpreter's lock so that blocks run side by side.
_sweep_block = numba.njit(nogil=True, fastmath={"reassoc", "contract"})(_gram_sweep.py_func)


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

    def gaussian(self, block):
        """(mean, covariance, log|A|) of the block's Gaussian at its sites."""
        span = self.spans[block]
        precision = self.grams[block] / self.noise + np.diag(self.site_precision[span])
        upper = linalg.cholesky(precision, lower=False, overwrite_a=True, check_finite=False)
        log_determinant = 2.0 * float(np.sum(np.log(np.diag(upper))))
        covariance = linalg.lapack.dpotri(upper, lower=0)[0]
        covariance = np.triu(covariance) + np.triu(covariance, 1).T
        shift = self.scores[block] / self.noise + self.site_shift[span]
        return covariance @ shift, covariance, log_determinant

    def solve_ep(self, hyperparameters):
        if self.site_precision is None:
            self.site_precision = 1.0 / prior_second_moment(self.prior, hyperparameters)
        damping, last = 1.0, np.inf
        kept = self.site_precision.copy(), self.site_shift.copy()
        for _iteration in range(2_000):
            self.iterations += 1
            try:
                parts = self.blocks(self.gaussian)
                mean = np.concatenate([part[0] for part in parts])
                marginal = np.concatenate([np.diag(part[1]) for part in parts])
                precision, shift = 1.0 / marginal - self.site_precision, mean / marginal - self.site_shift
                if np.any(precision <= 0.0):
                    raise np.linalg.LinAlgError("a cavity is not proper")
            except np.linalg.LinAlgError:
                # The last step left the domain: half of it is tried, from where it began.
                damping *= 0.5
                self.site_precision, self.site_shift = kept[0] + damping * step[0], kept[1] + damping * step[1]
                continue
            moments = tilted_moments(self.prior, hyperparameters, Cavity(precision=precision, shift=shift), BYTES)
            # Half the KL between q's marginals and the tilted laws' Gaussians, summed.
            ratio = moments.variance / marginal
            gap = 0.5 * float(np.sum((moments.mean - mean) ** 2 / marginal + ratio - 1.0 - np.log(ratio)))
            if gap <= self.tolerance:
                self.covariances = [part[1] for part in parts]
                self.mean, self.variance = mean, marginal
                self.cavity = Cavity(precision=precision, shift=shift)
                shifts = np.concatenate([score / self.noise for score in self.scores]) + self.site_shift
                value = 0.5 * float(shifts @ mean) - 0.5 * sum(part[2] for part in parts) + float(np.sum(moments.log_normalizer - 0.5 * mean**2 / marginal - 0.5 * np.log(marginal)))
                # The mean field's constant, so that the two evidences compare.
                return value - 0.5 * self.degrees * np.log(2.0 * np.pi * self.noise) - 0.5 * self.square / self.noise
            damping = min(1.0, 1.2 * damping) if gap < last else 0.5 * damping
            last = gap
            step = 1.0 / moments.variance - precision - self.site_precision, moments.mean / moments.variance - shift - self.site_shift
            kept = self.site_precision, self.site_shift
            self.site_precision, self.site_shift = kept[0] + damping * step[0], kept[1] + damping * step[1]
        self.log.append(f"EP did not converge: {gap:.3g} nats left, damping {damping:.3g}")
        return None

    def ep_response(self):
        covariances = self.covariances
        return GaussianPosterior(
            solve=lambda right, _tolerance: np.concatenate(self.blocks(lambda b: covariances[b] @ right[self.spans[b]])),
            variance_jvp=lambda weights: -np.concatenate(self.blocks(lambda b: covariances[b] ** 2 @ weights[self.spans[b]])),
        )

    # the empirical Bayes' view

    def __call__(self, hyperparameters: Sequence[MixtureHyperparameters]) -> list[FixedPoint | None]:
        (values,) = hyperparameters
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
