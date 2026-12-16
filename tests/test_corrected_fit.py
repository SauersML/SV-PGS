"""The mean-field oracle on ELBO + C (``evidence``): its value's slope and curvature in the prior's coefficients, the noise or a binary
trait's sites solved again, and a binary trait's value under a Gaussian prior."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs.binary_likelihood import BernoulliSites, covariate_evidence
from sv_pgs.full_data_fit import DivisorSearch, _FullDataMeanField, moment_starts
from sv_pgs.scale_mixture_ep import MixtureHyperparameters, _data_objective, curvature_correction, initial_hyperparameters
from tests.test_binary_streamed import _problem
from tests.test_full_data_fit import _two_trait_oracle


@pytest.mark.parametrize(("gap", "start", "end"), [
    # The gap grows from the start to 510, as at a start where ELBO + C is convex in log sigma^2, and then falls to 0.
    (lambda held: 20.0 * np.sin(np.pi * (held - 480.0) / 60.0), 481.0, 540.0),
    # The full step lands three times as far on the other side.
    (lambda held: -4.0 * (held - 540.0), 530.0, 540.0),
    # The fixed point jumps to another solution at 520: no divisor there is its own, and the search ends at the jump.
    (lambda held: 6.0 if held < 520.0 else -9.0, 500.0, 520.0),
])
def test_the_noises_divisor_is_found_where_its_gap_grows_or_turns(gap, start: float, end: float) -> None:
    search, held, tolerance = DivisorSearch(), start, 1e-8
    for _step in range(100):
        following, gain = search.following(held, held + gap(held))
        if gain <= tolerance:
            break
        held = following
    assert gain <= tolerance and abs(held - end) < 0.01


def test_the_oracle_reports_the_slope_and_the_curvature_of_the_corrected_elbo(tmp_path: Path) -> None:
    oracle_of, starts, _statistics, prior = _two_trait_oracle(tmp_path)
    oracle, start, mapping = oracle_of([0]), starts[0], prior.coefficient_map
    # C is not stationary in q as the ELBO is, so its error is of first order in what the sweeps leave: they go to rounding,
    # and the steps are wide against what is left then.
    oracle.draw_count = 2**40

    def at(coefficients):
        (point,) = oracle([MixtureHyperparameters(coefficients=coefficients, log_smoothing=start.log_smoothing)])
        assert point is not None and point.evidence_term is not None, oracle.refusals
        own = _data_objective(prior, coefficients, point.cavity, 1 << 22)
        return point, own, float(oracle.elbo[0]), mapping.T @ (own.gradient + point.evidence_term.slope())

    point, own, _value, slope = at(start.coefficients)
    assert oracle.corrections[0] is not None and oracle.corrections[0].value > 0.1
    # The noise is ELBO + C's own: its divisor is not n'.
    assert abs(oracle.noise_dimension[0] - oracle.residual_dimension[0]) > 1.0
    objective = _data_objective(prior, start.coefficients, point.followed, 1 << 22)
    hessian = mapping.T @ objective.hessian @ mapping
    whole, bare = (
        curvature_correction(prior, start.coefficients, point.cavity, point.posterior, 1 << 22, 1e-6, term).on(mapping) - mapping.T @ data.hessian @ mapping
        for term, data in ((point.evidence_term, objective), (None, own))
    )
    directions = np.random.default_rng(0).standard_normal((prior.coefficient_size, 4))
    directions /= np.linalg.norm(directions, axis=0)
    # Asked for a part of the directions first, the curvature is the same.
    partly = curvature_correction(prior, start.coefficients, point.cavity, point.posterior, 1 << 22, 1e-6, point.evidence_term)
    np.testing.assert_allclose(partly.on(mapping[:, :2] if mapping.shape[1] > 2 else mapping), (whole + hessian)[:2, :2], rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(partly.on(mapping), whole + hessian, rtol=1e-3, atol=1e-6)
    # The local model has the evidence's slope, and its followed cavity carries most of C's.
    beyond = partly.gradient(mapping)
    np.testing.assert_allclose(mapping.T @ objective.gradient + beyond, slope, atol=1e-10 * np.max(np.abs(slope)))
    assert np.linalg.norm(beyond) < 0.5 * np.linalg.norm(slope - mapping.T @ own.gradient)
    for direction in directions.T:
        ends = {step: at(start.coefficients + step * direction)[2:4] for step in (-0.2, -0.1, 0.1, 0.2)}
        difference, bend = (
            (4.0 * (ends[0.1][part] - ends[-0.1][part]) / 0.2 - (ends[0.2][part] - ends[-0.2][part]) / 0.4) / 3.0 for part in (0, 1)
        )
        print(f"\nslope {slope @ direction:+.6f} against {difference:+.6f}, without C {(mapping.T @ own.gradient) @ direction:+.6f}")
        print(f"curvature {np.round(directions.T @ whole @ direction, 5)} against {np.round(-directions.T @ bend, 5)}, without C {np.round(directions.T @ bare @ direction, 5)}")
        np.testing.assert_allclose(slope @ direction, difference, rtol=2e-3, atol=2e-4)
        np.testing.assert_allclose(directions.T @ whole @ direction, -directions.T @ bend, rtol=1e-2, atol=1e-3)


def _joint_bound(design: np.ndarray, covariates: np.ndarray, sites: BernoulliSites, variance: float) -> tuple[float, BernoulliSites]:
    """The binary objective's maximum over one Gaussian for all effects, each N(0, ``variance``) a priori, by dense algebra."""
    rows, bound, before = sites.training, 0.0, np.inf
    while abs(bound - before) > 1e-9:
        before, weights = bound, sites.weights[rows]
        root = np.sqrt(weights)
        basis = np.linalg.qr(root[:, None] * covariates)[0]
        columns, target = (values - basis @ (basis.T @ values) for values in (root[:, None] * design, root * sites.response[rows]))
        response = columns.T @ columns + np.eye(design.shape[1]) / variance
        fitted = columns @ np.linalg.solve(response, columns.T @ target)
        value = sites.constant() + covariate_evidence(sites.weights, np.pad(covariates, ((0, rows.size - rows.sum()), (0, 0))))
        value -= 0.5 * (target @ (target - fitted) + np.linalg.slogdet(variance * response)[1])
        moments = np.zeros((2, rows.size))
        moments[0, rows] = sites.response[rows] - (target - fitted) / root
        moments[1, rows] = (np.sum(columns * np.linalg.solve(response, columns.T).T, axis=1) + np.sum(basis**2, axis=1)) / weights
        sites, correction, _gain = sites.updated(*moments)
        bound = value + float(np.sum(correction))
    return bound, sites


def test_a_binary_trait_has_the_joint_gaussians_value_and_its_own_slope(tmp_path: Path) -> None:
    """With C the product form's value is that of one Gaussian for all effects, where the prior is Gaussian; its slope in any prior is its
    own central difference, the sites' moves included."""
    _store, _covariate, _labels, sites, statistics, prior, gaussian, standardized, covariates = _problem(tmp_path, 5)
    start, mapping, rows = initial_hyperparameters(prior, moment_starts(statistics, prior)[0].mean_variance), prior.coefficient_map, sites.training
    grid = np.exp(np.asarray(prior.log_variance_grid))
    node = int(np.argmin(np.abs(np.log(grid * standardized.shape[1]))))
    spike = np.zeros(prior.coefficient_size)
    spike[: prior.pooled_size] = 40.0 * mapping[node, : prior.pooled_size]

    def oracle_of(draws: int) -> _FullDataMeanField:
        return _FullDataMeanField(gaussian, statistics, prior, draws, 1 << 22, 13, np.ones(1), sites=[sites])

    oracle = oracle_of(2**14)
    (point,) = oracle([MixtureHyperparameters(coefficients=spike, log_smoothing=start.log_smoothing)])
    assert point is not None and oracle.corrections[0].value > 5.0, oracle.refusals
    joint, at_joint = _joint_bound(standardized[rows], covariates[rows], sites, float(grid[node]))
    np.testing.assert_allclose(float(oracle.elbo[0]), joint, atol=0.02 * oracle.corrections[0].value)
    np.testing.assert_allclose(oracle.sites[0].weights[rows], at_joint.weights[rows], rtol=0.05)

    oracle = oracle_of(2**40)

    def at(coefficients: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        (point,) = oracle([MixtureHyperparameters(coefficients=coefficients, log_smoothing=start.log_smoothing)])
        assert point is not None and point.evidence_term is not None, oracle.refusals
        own = mapping.T @ _data_objective(prior, coefficients, point.cavity, 1 << 22).gradient
        return float(oracle.elbo[0]), own + mapping.T @ point.evidence_term.slope(), own

    _value, slope, without = at(start.coefficients)
    for direction in np.random.default_rng(0).standard_normal((2, prior.coefficient_size)) / np.sqrt(prior.coefficient_size):
        near, far = (at(start.coefficients + step * direction)[0] - at(start.coefficients - step * direction)[0] for step in (0.1, 0.2))
        difference = (8.0 * near - far) / 1.2
        assert abs(without @ direction - difference) > 0.01
        np.testing.assert_allclose(slope @ direction, difference, atol=1e-5)
