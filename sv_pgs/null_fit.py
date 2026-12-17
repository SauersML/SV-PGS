"""The models without a genetic column: the covariates alone, for a measured and for a yes/no trait, and the place of a model whose fit failed."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from sv_pgs._typing import F64Array
from sv_pgs.binary_likelihood import fit_binary_covariates, predictive_intercept_shift
from sv_pgs.column_space import column_space, covariance_root
from sv_pgs.config import TraitType
from sv_pgs.draw_laws import ProductMixtureDraws
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.full_data_fit import FitCertificate, state_digest
from sv_pgs.model_acceptance import FIT_FAILED
from sv_pgs.progress import log
from sv_pgs.saved_fit import ModelFit, prior_schema_digest
from sv_pgs.scale_mixture import MixtureHyperparameters

_EPSILON = float(np.finfo(np.float64).eps)


@dataclass(frozen=True)
class CovariateFit:
    """The covariates' own least squares on one model's training rows.

    ``degrees`` is n - rank(C), by the rank of the covariates themselves rather than their column count, and
    ``noise`` the residual sum of squares over it. ``explained`` is whether the residual is zero to the covariates'
    own numerical rank tolerance, max(n, k) eps ||y||: nothing is then left for a genetic model to explain. ``spread`` S has
    S S' = (C'C)^+, the coefficients' covariance at unit noise."""

    alpha: F64Array
    noise: float
    degrees: int
    explained: bool
    spread: F64Array


def covariate_least_squares(covariates: F64Array, targets: F64Array) -> CovariateFit:
    left, singular, right = column_space(covariates)
    inverse = right / singular
    alpha = inverse @ (left.T @ targets)
    residual = targets - covariates @ alpha
    residual_sum = float(residual @ residual)
    degrees = int(targets.shape[0]) - singular.size
    resolution = max(covariates.shape) * _EPSILON * float(np.linalg.norm(targets))
    return CovariateFit(
        spread=inverse,
        alpha=alpha,
        noise=residual_sum / degrees if degrees > 0 else np.inf,
        degrees=degrees,
        explained=residual_sum <= resolution * resolution,
    )


def null_genetic_model(covariate_fit: CovariateFit, draw_count: int, reason: str) -> ModelFit:
    """The model of a training set with no genetic column to fit: the covariates alone, and no variant.

    It is the fit's answer, not a failure: every record's reliability can be zero, every candidate monomorphic on these
    rows, or the targets explained by the covariates to working precision; ``reason`` says which case it was. The noise
    variance is the covariates' residual variance as computed, 0 where they span the targets."""
    scoring = ScoringModel(
        store_rows=np.zeros(0, dtype=np.int64),
        signed_means=np.zeros(0),
        signed_scales=np.zeros(0),
        coefficients=np.zeros(0),
        posterior_draws=ProductMixtureDraws(
            class_index=np.zeros(0, dtype=np.int64), log_scale=np.zeros(0), log_density=np.zeros((0, 1)), log_variance_grid=np.zeros(1),
            shift=np.zeros((1, 0)), omega=np.zeros((1, 0)), weights=np.ones((1, 1)), place=np.zeros(0, dtype=np.int64), key=(0, 0), draw_count=draw_count,
        ),
        alpha=covariate_fit.alpha,
        trait_type=TraitType.QUANTITATIVE,
        predictive_intercept_shift=0.0,
        genetic_variance=0.0,
        # No genetic draw moves the covariates: every draw's conditional mean is alpha, and their covariance is the
        # least squares' own, sigma^2 (C'C)^+.
        covariate_draws=np.repeat(covariate_fit.alpha[:, None], draw_count, axis=1),
        covariate_spread=np.sqrt(covariate_fit.noise) * covariate_fit.spread if np.isfinite(covariate_fit.noise) else np.zeros((covariate_fit.alpha.size, 0)),
    )
    # Nothing is searched, and the covariate least squares is exact: no loop to stop, no fixed point to perturb.
    zero, none = np.zeros(1), np.zeros(1, dtype=np.int64)
    certificate = FitCertificate(
        remaining_gain=zero, newton_decrement=zero, smoothing_gradient=zero, stationarity_steps=(np.zeros(0),), stationarity_errors=(np.zeros(0),),
        mean_move=zero, draw_tolerance=np.full(1, 1.0 / draw_count), noise_gain=zero, effective_effects=zero, prediction_move=zero, prediction_tolerance=zero, fell=zero,
        outer_iterations=none, halvings=none, unresolved=none, budget_unresolved=none, mixture_components=none, open_stages=none, penalty_weights=none, never_tried=none,
        refused_releases=none, untried_weights=np.array([""]), refusals=(reason,), outer_history=((),), refreshes=0, passes=0,
        prior_settled=np.ones(1, dtype=bool), outer_criterion_met=np.ones(1, dtype=bool), sampled=np.zeros(1, dtype=bool), restored_best=np.zeros(1, dtype=bool),
        state_digest=state_digest([covariate_fit.alpha, np.array([covariate_fit.noise])])[None, :],
    )
    return ModelFit(
        scoring=scoring,
        noise=covariate_fit.noise,
        hyperparameters=MixtureHyperparameters(coefficients=np.zeros(0), log_smoothing=np.zeros(0)),
        certificate=certificate,
        prior_digest=prior_schema_digest(
            nodes=np.zeros(0), floor=np.zeros(0), top=np.zeros(0), class_index=np.zeros(0, np.int64),
            offsets=np.zeros(0), rows=np.zeros(0, np.int64),
        ),
    )


def null_binary_model(covariates: F64Array, labels: F64Array, draw_count: int, reason: str) -> ModelFit:
    """A binary training set with no genetic column to fit: the covariates alone
    (``binary_likelihood.fit_binary_covariates``: q(alpha) Gaussian at its fixed point), its predictive's
    intercept shift calibrated to the training prevalence. The certificate is the null genetic model's, with the sites'
    remaining gain as the likelihood's pending one."""
    state, ascent = fit_binary_covariates(covariates, labels, 0.5 / draw_count)
    alpha, covariance = state.detail
    spread = covariance_root(covariance)
    log(f"stage2 wiring: null binary genetic model ({reason}); the covariates alone, objective {ascent.bound:.6g}")
    base = null_genetic_model(
        CovariateFit(alpha=alpha, noise=1.0, degrees=labels.shape[0] - covariates.shape[1], explained=False, spread=spread),
        draw_count, reason,
    )
    scoring = dataclasses.replace(
        base.scoring, trait_type=TraitType.BINARY, covariate_spread=spread,
        predictive_intercept_shift=predictive_intercept_shift(state.mean, state.variance, labels),
    )
    certificate = dataclasses.replace(base.certificate, noise_gain=np.array([ascent.pending]))
    return dataclasses.replace(base, scoring=scoring, noise=1.0, certificate=certificate)


def failed_model(trait_type: TraitType, covariate_count: int, draw_count: int, cause: Exception | str) -> ModelFit:
    """The place of a model whose fit failed, so that the request still returns one fit per model: no effect, not even the
    covariates', its outer criterion unmet and ``cause`` as its refusal, by which ``model_acceptance`` knows it. It is saved
    and never scored."""
    reason = str(cause) or type(cause).__name__  # Python's own MemoryError says nothing
    log(f"stage2 wiring: {FIT_FAILED}{reason}")
    nothing = CovariateFit(alpha=np.zeros(covariate_count), noise=0.0, degrees=0, explained=False, spread=np.zeros((covariate_count, 0)))
    empty = null_genetic_model(nothing, draw_count, f"{FIT_FAILED}{reason}")
    return dataclasses.replace(
        empty, scoring=dataclasses.replace(empty.scoring, trait_type=trait_type),
        certificate=dataclasses.replace(empty.certificate, prior_settled=np.zeros(1, dtype=bool), outer_criterion_met=np.zeros(1, dtype=bool)),
    )
