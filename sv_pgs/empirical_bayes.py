"""The prior's empirical Bayes at a fixed point of the posterior approximation: coefficients x and penalty weights.

At a fixed point the evidence E(x) has the fixed-cavity gradient g and the negative Hessian B (``prior_curvature``). The
coefficients maximize E(x) - x'S_rho x / 2, S_rho = sum_i e^rho_i R_i'R_i, and the log weights rho maximize the Laplace
evidence of x under that Gaussian prior,

    V(rho) = E(x_rho) - x_rho'S x_rho / 2 + 1/2 log|S|_+ - 1/2 log|B + S| + 1/2 log|N'(B + S)N|,

with N the directions no block penalizes (the pooled log-normal's location and width), profiled as fixed effects: a flat
prior on them has no normalizer. Every weight lives in (0, infinity]; at infinity its block's penalized directions are
exactly zero. There is no lambda = 0 edge: dropping a block profiles its directions, an improper model whose value bounds
every proper V from above, while V falls without bound as lambda -> 0.

**One step** (``hyper_step``) works on E's quadratic model about the current x (``_WorkingModel``), the working linear
model of a penalized likelihood. Its evidence is a closed form in rho, a few small dense factorizations and no pass over
the variants. Two things make it V's own:
- Its curvature is B with negative eigenvalues taken as zero. With T the Schur complement of B onto the penalized
  directions and mu the eigenvalues of S^(-1/2) T S^(-1/2), V's determinants are -1/2 sum log(1 + mu). A normalized prior
  averages the likelihood, so no direction can add evidence: mu < 0 is a direction the Gaussian integral misstates, and
  1 + mu -> 0 would send V to infinity where B + S turns singular. Where B is positive semidefinite, as at any maximum of
  E, nothing changes.
- B moves with x. The determinants' slope in x at the current state, one pass over the third derivatives of log Z, enters
  the model linearly, so where a step no longer moves x and rho, the model's gradient in rho is V's exactly, with only the
  response part of B held.

**The loop** (``fit_hyperparameters``) solves the fixed point at each step's x and accepts it where E(x) - x'S x / 2 rises
at the step's weights, shortening it by the model's measured error otherwise. It never moves by the fixed-cavity
maximizer: that EM step solves with A + S and overshoots where (A + S)^-1 (B + S) exceeds 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generator, Sequence

import numpy as np
from scipy.linalg import null_space, solve_triangular
from scipy.optimize import minimize

from sv_pgs._typing import BoolArray, F64Array
from sv_pgs.prior_curvature import GaussianPosterior, LinearResponseError, TotalCurvature
from sv_pgs.progress import log
from sv_pgs.scale_mixture_ep import _EPSILON, _HALF_PRECISION, Cavity, MixtureHyperparameters, ScaleMixturePrior
from sv_pgs.tilted_moments import _curvature_trace_gradient, _data_objective

EB_STALL_TRIALS = 8
"""The fixed points a model's empirical Bayes may take in a row without progress before it ends where it is, uncertified:
progress is a rise of V by more than the tolerance, or the remaining gain at half its lowest so far. Both can happen only
finitely often, so every fit ends. The whole-genome arms walked for hours at about 45 minutes a trial [real]."""


@dataclass(frozen=True)
class FixedPoint:
    """A model's certified fixed point at a prior's hyperparameters: each variant's cavity, q's linear responses there
    (valid until the next fixed point is solved), q's mean, ``precision_norm(d)`` = d' Sigma^-1 d in q's posterior
    metric, and the effective number of effects p_eff = p - sum_j tau_j Sigma_jj.

    Where one fixed point holds several independently scored models sharing x (the pooled arm's genes),
    ``precision_norm`` returns one move per model, so no model uses another's budget."""

    cavity: Cavity
    posterior: GaussianPosterior
    mean: F64Array
    precision_norm: Callable[[F64Array], float | F64Array]
    effective_effects: float | F64Array
    # Puts the oracle back at this fixed point, where it offers that. The loop restores its state's point before every
    # trial, so a trial's fixed point is a function of its hyperparameters and the state, never of the refused trials
    # before it.
    restore: Callable[[], None] | None = None
    # E less the fixed-cavity sum_j log Z_j, where the oracle knows it (the mean-field ELBO's Gaussian part): E is then
    # one function across fixed points. NaN where it does not (EP's), and E's change is integrated from its gradient.
    evidence_offset: float = np.nan


FixedPoints = Callable[[Sequence[MixtureHyperparameters]], Sequence["FixedPoint | None"]]
"""Each model's certified fixed point at its hyperparameters, warm from the previous call (from the state's point where
the points offer ``restore``); None for a model where none exists."""


@dataclass(frozen=True)
class HyperStep:
    """One step of the empirical Bayes from a state's working model: where it goes, V there (``evidence``) and at the
    state's own x and weights (``state_evidence``), and what the model says is left, in nats: ``coefficient_gain`` for x at
    the state's weights, ``weight_gain`` for the weights, and ``stationarity_gain``, the most the search over the weights
    left behind where V is concave (|dV/drho_i| times the range left on its rising side). ``maximum`` is whether B + S is
    positive definite at the step's weights."""

    hyperparameters: MixtureHyperparameters
    evidence: float
    state_evidence: float
    coefficient_gain: float
    weight_gain: float
    stationarity_gain: float
    maximum: bool
    # g'd and d'Bd of the step d = x' - x, which give the model's gain at any fraction of it.
    slope: float
    curvature: float

    @property
    def remaining_gain(self) -> float:
        return self.coefficient_gain + self.weight_gain + self.stationarity_gain


@dataclass(frozen=True)
class OuterFit:
    """One model's empirical Bayes. ``evidence`` is V at ``hyperparameters``, ``remaining_gain`` (nats) is its last step's (``HyperStep``), ``newton_decrement`` that
    step's part for x, and ``prediction_move`` q's squared mean move over the last step in q's posterior metric, against
    ``prediction_tolerance`` = 2 tolerance = 1 / K, so KL(q || q') <= 1 / (2K) nats for K posterior draws. A certified fit's
    ``hyperparameters`` are the last step's, with the oracle at their fixed point. ``iterations`` counts accepted steps,
    ``halvings`` refused trials, ``unresolved`` those of them that had no fixed point, and ``history`` is the remaining gain
    at every step. An uncertified fit returns its last accepted state, with the reason in ``refusal``.

    ``fixed_point_term_measured`` is False: the fixed points' own error along the steps is charged as zero, so callers
    treat even a ``certified`` fit as uncertified."""

    hyperparameters: MixtureHyperparameters
    evidence: float
    newton_decrement: float
    remaining_gain: float
    prediction_move: float
    prediction_tolerance: float
    iterations: int
    halvings: int
    unresolved: int
    history: tuple[float, ...]
    certified: bool = True
    fixed_point_term_measured: bool = False
    refusal: str = ""


@dataclass(frozen=True)
class _State:
    """An accepted x with its fixed point: E there, its gradient in x, and its curvature, solved where it is asked."""

    hyperparameters: MixtureHyperparameters
    point: FixedPoint
    evidence: float
    gradient: F64Array
    curvature: TotalCurvature


def _state(
    prior: ScaleMixturePrior, hyperparameters: MixtureHyperparameters, point: FixedPoint, working_bytes: int, tolerance: float, previous: _State | None = None,
) -> _State:
    """The state at ``hyperparameters`` and their fixed point. Without the oracle's offset, E is its change from
    ``previous`` by the trapezoid rule of the two gradients, exact to third order in the step."""
    coefficients = hyperparameters.coefficients
    objective = _data_objective(prior, coefficients, point.cavity, working_bytes)
    gradient = prior.coefficient_map.T @ objective.gradient
    evidence = objective.value + point.evidence_offset
    if not np.isfinite(evidence):
        evidence = objective.value if previous is None else (
            previous.evidence + 0.5 * float((previous.gradient + gradient) @ (coefficients - previous.hyperparameters.coefficients))
        )
    curvature = TotalCurvature(prior, coefficients, point.cavity, point.posterior, working_bytes, tolerance, -objective.hessian)
    return _State(hyperparameters, point, evidence, gradient, curvature)


def _penalty(prior: ScaleMixturePrior, log_smoothing: F64Array, coefficients: F64Array) -> float:
    """x'S x / 2 over the finite weights; at an infinite one x has no penalized part."""
    return 0.5 * sum(
        float(np.exp(weight)) * float(np.sum(np.square(block.factor @ coefficients[block.coordinates])))
        for block, weight in zip(prior.smoothing_blocks, log_smoothing) if np.isfinite(weight)
    )


@dataclass(frozen=True)
class _Fit:
    """V's working model at one rho: its value (E at the state left out) and gradient, the maximizing coordinates, and
    the directions v_j with v'S v = 1 and v'B v = mu_j that diagonalize it, each with 1 / (1 + mu_j)."""

    value: float
    gradient: F64Array
    coordinates: F64Array
    directions: F64Array
    shrinkage: F64Array


@dataclass(frozen=True)
class _Reduction:
    """The working model with a set of blocks at infinity, its unpenalized directions eliminated: what every rho with
    those edges shares. ``embed`` carries the penalized coordinates, with the unpenalized ones at their maximum, to the
    model's; ``free`` is that maximum at zero penalized coordinates, and ``unpenalized`` the inverse curvature there."""

    embed: F64Array
    curvature: F64Array
    linear: F64Array
    free: F64Array
    constant: float
    unpenalized: F64Array
    factors: dict[int, F64Array]


class _WorkingModel:
    """E(x) = E_k + g'd - d'Bd / 2 about a state, d = x - x_k, in the coordinates of an orthonormal ``basis`` holding x_k,
    and V's closed form on it."""

    def __init__(self, prior: ScaleMixturePrior, state: _State, basis: F64Array, working_bytes: int) -> None:
        self.basis = basis
        self.origin = basis.T @ state.hyperparameters.coefficients
        self.gradient = basis.T @ state.gradient
        raw = state.curvature.on(basis)
        values, vectors = np.linalg.eigh(raw)
        self.resolution = _EPSILON * values.shape[0] * float(np.max(np.abs(values), initial=np.finfo(np.float64).tiny))
        negative = vectors[:, values < -self.resolution] * np.sqrt(-values[values < -self.resolution])
        self.null = basis.T @ prior.null_basis
        # The unpenalized directions have no prior to bound a step along a negative curvature: its magnitude does.
        unbounded = self.null @ (self.null.T @ negative)
        self.curvature = (vectors * np.maximum(values, 0.0)) @ vectors.T + unbounded @ unbounded.T
        # B is this curvature less the outer products of these columns.
        self.excess = np.column_stack([negative, unbounded])
        self.linear = self.gradient + self.curvature @ self.origin
        self.constant = -float(self.gradient @ self.origin) - 0.5 * float(self.origin @ self.curvature @ self.origin)
        self.factors = [block.factor @ basis[block.coordinates] for block in prior.smoothing_blocks]
        self.rows = [_penalized_rows(block.factor) @ basis[block.coordinates] for block in prior.smoothing_blocks]
        self._reductions: dict[frozenset[int], _Reduction] = {}
        self.lower, self.upper = self._ranges(prior)
        self.start = np.clip(state.hyperparameters.log_smoothing, self.lower, np.where(np.isinf(state.hyperparameters.log_smoothing), np.inf, self.upper))
        self.slope = np.zeros(basis.shape[1])
        first = self.fit(self.start)
        if first.directions.shape[1]:
            # d tr(W B+) = tr(W' dB) with W' = V (L o V'WV) V', L the divided differences of max(., 0) at B's eigenvalues.
            positive = np.maximum(values, 0.0)
            gaps = values[:, None] - values[None, :]
            divided = np.where(gaps == 0.0, values > 0.0, (positive[:, None] - positive[None, :]) / np.where(gaps == 0.0, 1.0, gaps))
            rotated = vectors.T @ first.directions
            weight = basis @ vectors @ (divided * ((rotated * first.shrinkage) @ rotated.T)) @ vectors.T @ basis.T
            self.slope = basis.T @ _curvature_trace_gradient(prior, state.hyperparameters.coefficients, state.point.cavity, weight, working_bytes)

    def _ranges(self, prior: ScaleMixturePrior) -> tuple[F64Array, F64Array]:
        """The range of each log weight double precision resolves: below the lower end the weakest penalized direction is
        under sqrt(eps) of the data's curvature on the block, above the upper end the data's is under sqrt(eps) of the
        strongest one's, and V is the edge's."""
        floor = max(_EPSILON * float(np.linalg.norm(self.curvature, 2)), np.finfo(np.float64).tiny)
        ends = []
        for block, rows in zip(prior.smoothing_blocks, self.rows):
            sizes = np.square(np.linalg.svd(block.factor, compute_uv=False)[: rows.shape[0]])
            data = max(float(np.linalg.norm(rows @ self.curvature @ rows.T, 2)), floor)
            # A penalty whose spectrum spans more than 1 / eps resolves no weight whole: the ends then cross.
            ends.append(sorted((np.log(_HALF_PRECISION * data / sizes[-1]), np.log(data / (_HALF_PRECISION * sizes[0])))))
        return np.array([end[0] for end in ends]), np.array([end[1] for end in ends])

    def _reduction(self, edges: frozenset[int]) -> _Reduction:
        if edges not in self._reductions:
            allowed = _allowed_basis([self.rows[position] for position in edges], self.origin.shape[0])
            null = allowed.T @ self.null
            penalized = null_space(null.T) if null.shape[1] else np.eye(allowed.shape[1])
            curvature, linear = allowed.T @ self.curvature @ allowed, allowed.T @ self.linear
            values, vectors = np.linalg.eigh(null.T @ curvature @ null)
            seen = values > self.resolution
            inverse = (vectors[:, seen] / values[seen]) @ vectors[:, seen].T
            unpenalized = null @ inverse @ null.T
            local = penalized - unpenalized @ curvature @ penalized
            reduced = penalized.T @ curvature @ local
            self._reductions[edges] = _Reduction(
                embed=allowed @ local, curvature=0.5 * (reduced + reduced.T), linear=local.T @ linear, free=allowed @ (unpenalized @ linear),
                constant=self.constant + 0.5 * float(linear @ unpenalized @ linear), unpenalized=allowed @ unpenalized @ allowed.T,
                factors={position: factor @ allowed @ penalized for position, factor in enumerate(self.factors) if position not in edges},
            )
        return self._reductions[edges]

    def fit(self, log_smoothing: F64Array) -> _Fit:
        """V at rho. With S = R'R and the eigenpairs (mu, u) of R'^-1 T R^-1, v = R^-1 u diagonalizes both: the maximizer
        is sum_j v_j (v_j'b) / (1 + mu_j) and the determinants -1/2 sum log(1 + mu_j), whose slope in rho_i is
        1/2 sum_j mu_j / (1 + mu_j) e^rho_i |R_i v_j|^2."""
        reduction = self._reduction(frozenset(int(position) for position in np.flatnonzero(np.isinf(log_smoothing))))
        gradient = np.zeros(log_smoothing.shape[0])
        if not reduction.curvature.shape[0]:
            coordinates = reduction.free
            value = reduction.constant - 0.5 * float(self.slope @ (coordinates - self.origin))
            return _Fit(value, gradient, coordinates, np.zeros((self.origin.shape[0], 0)), np.zeros(0))
        weights = np.exp(log_smoothing)
        # Heaviest first, the row order in which a graded QR keeps the light blocks' digits.
        scaled = sorted((np.sqrt(weights[position]) * factor for position, factor in reduction.factors.items()), key=np.linalg.norm, reverse=True)
        root = np.linalg.qr(np.vstack(scaled), mode="r")
        half = solve_triangular(root, reduction.curvature, trans="T")
        whitened = solve_triangular(root, half.T, trans="T")
        ratios, vectors = np.linalg.eigh(0.5 * (whitened + whitened.T))
        ratios = np.maximum(ratios, 0.0)
        local = solve_triangular(root, vectors)
        shrinkage = 1.0 / (1.0 + ratios)
        projected = local.T @ reduction.linear
        interior = local @ (shrinkage * projected)
        directions = reduction.embed @ local
        coordinates = reduction.embed @ interior + reduction.free
        pull = shrinkage * (directions.T @ self.slope)
        for position, factor in reduction.factors.items():
            image, residual = factor @ local, factor @ interior
            gradient[position] = 0.5 * weights[position] * (
                float(np.sum(ratios * shrinkage * np.sum(np.square(image), axis=0))) - float(residual @ residual) + float(pull @ (image.T @ residual))
            )
        value = (
            reduction.constant + 0.5 * float(np.sum(shrinkage * np.square(projected))) - 0.5 * float(np.sum(np.log1p(ratios)))
            - 0.5 * float(self.slope @ (coordinates - self.origin))
        )
        return _Fit(value, gradient, coordinates, directions, shrinkage)

    def is_maximum(self, log_smoothing: F64Array, fit: _Fit) -> bool:
        """Whether B + S itself is positive definite: H - nn' is, for H positive definite, exactly where n'H^-1 n has no
        eigenvalue at or above one."""
        if not self.excess.shape[1]:
            return True
        reduction = self._reduction(frozenset(int(position) for position in np.flatnonzero(np.isinf(log_smoothing))))
        inverse = (fit.directions * fit.shrinkage) @ fit.directions.T + reduction.unpenalized
        return bool(np.linalg.eigvalsh(self.excess.T @ inverse @ self.excess)[-1] < 1.0)

    def ascend(self, start: F64Array, tolerance: float) -> tuple[F64Array, _Fit, float]:
        """V's maximum over the finite weights of ``start`` inside their ranges, and the gain left there where V is
        concave: at most a third of ``tolerance``, as the certificate has three parts."""
        finite = np.isfinite(start)
        lower, upper = self.lower[finite], self.upper[finite]
        weights = start.copy()

        def negative(values: F64Array) -> tuple[float, F64Array]:
            weights[finite] = values
            fit = self.fit(weights)
            return -fit.value, -fit.gradient[finite]

        if np.any(finite):
            result = minimize(
                negative, np.clip(start[finite], lower, upper), jac=True, method="L-BFGS-B", bounds=np.column_stack([lower, upper]),
                options={"ftol": 0.0, "gtol": tolerance / (3.0 * float(np.sum(upper - lower)))},
            )
            weights[finite] = result.x
        fit = self.fit(weights)
        slope = fit.gradient[finite]
        return weights, fit, float(np.sum(np.where(slope > 0.0, slope * (upper - weights[finite]), slope * (lower - weights[finite]))))


def _penalized_rows(factor: F64Array) -> F64Array:
    """An orthonormal basis (rows) of the directions a block penalizes."""
    _left, singular, right = np.linalg.svd(factor, full_matrices=False)
    return right[singular > _EPSILON * max(factor.shape) * float(singular[0])]


def _allowed_basis(rows: Sequence[F64Array], size: int) -> F64Array:
    """An orthonormal basis of what every one of ``rows`` (orthonormal row sets, or their images in a subspace) leaves free."""
    stacked = np.vstack([np.zeros((0, size)), *rows])
    if not stacked.shape[0]:
        return np.eye(size)
    _left, singular, right = np.linalg.svd(stacked)
    return right[int(np.sum(singular > _HALF_PRECISION)) :].T


def _edge_basis(prior: ScaleMixturePrior, edges: BoolArray) -> F64Array:
    """The coefficients the blocks at infinity leave free."""
    embedded = []
    for block in (block for block, edge in zip(prior.smoothing_blocks, edges) if edge):
        rows = _penalized_rows(block.factor)
        embedded.append(np.zeros((rows.shape[0], prior.coefficient_size)))
        embedded[-1][:, block.coordinates] = rows
    return _allowed_basis(embedded, prior.coefficient_size)


def hyper_step(
    prior: ScaleMixturePrior, state: _State, working_bytes: int, tolerance: float, held_finite: frozenset[int] = frozenset(), release: bool = False,
) -> HyperStep:
    """The maximum of V's working model over x and every weight in (0, infinity], from the state's weights: a quasi-Newton
    ascent over the finite ones, and each finite weight's edge taken where V is no lower there (never for
    ``held_finite``). With ``release`` the weights at infinity are searched too, each from the middle of its range, where
    its penalty and the data are commensurate, and freed where that raises V by more than ``tolerance``; it needs B on
    every coefficient, so the loop asks for it only where nothing else is left to gain."""
    begun = state.hyperparameters.log_smoothing
    model = _WorkingModel(prior, state, np.eye(prior.coefficient_size) if release else _edge_basis(prior, np.isinf(begun)), working_bytes)
    first = model.fit(model.start)
    log_smoothing, fit, left = model.ascend(model.start, tolerance)
    while True:
        best = None
        for position in np.flatnonzero(np.isfinite(log_smoothing)):
            if int(position) not in held_finite:
                trial = log_smoothing.copy()
                trial[position] = np.inf
                value = model.fit(trial).value
                if value >= (fit.value if best is None else best[0]):
                    best = value, trial
        if best is None and release:
            for position in np.flatnonzero(np.isinf(log_smoothing)):
                trial = log_smoothing.copy()
                trial[position] = 0.5 * (model.lower[position] + model.upper[position])
                trial, freed, _left = model.ascend(trial, tolerance)
                if freed.value > (fit.value + tolerance if best is None else best[0]):
                    best = freed.value, trial
        if best is None:
            break
        log_smoothing, fit, left = model.ascend(best[1], tolerance)
    coefficients = model.basis @ fit.coordinates
    move = fit.coordinates - model.origin
    at_start = first.coordinates - model.origin
    return HyperStep(
        hyperparameters=MixtureHyperparameters(coefficients=coefficients, log_smoothing=log_smoothing),
        evidence=state.evidence + fit.value,
        state_evidence=state.evidence + first.value,
        coefficient_gain=max(0.0, float(model.gradient @ at_start) - 0.5 * float(at_start @ model.curvature @ at_start)
                             - _penalty(prior, model.start, model.basis @ first.coordinates) + _penalty(prior, model.start, state.hyperparameters.coefficients)),
        weight_gain=max(0.0, fit.value - first.value), stationarity_gain=left, maximum=model.is_maximum(log_smoothing, fit),
        slope=float(model.gradient @ move), curvature=float(move @ model.curvature @ move),
    )


def _ascent(
    prior: ScaleMixturePrior, start: MixtureHyperparameters, point: FixedPoint, working_bytes: int, tolerance: float, name: int,
) -> Generator[tuple[MixtureHyperparameters, FixedPoint], FixedPoint | None, tuple[OuterFit, FixedPoint]]:
    """One model's ascent from its start's fixed point: yields each trial with the state it leaves, takes the trial's fixed
    point (None where there is none), and returns the fit with its fixed point."""
    held_finite: frozenset[int] = frozenset()
    history: list[float] = []
    iterations = halvings = unresolved = stalled = 0
    radius = best_remaining = np.inf
    best_evidence = -np.inf

    def propose(state: _State) -> HyperStep:
        step = hyper_step(prior, state, working_bytes, tolerance, held_finite)
        if step.remaining_gain <= tolerance and np.any(np.isinf(step.hyperparameters.log_smoothing)):
            step = hyper_step(prior, state, working_bytes, tolerance, held_finite, release=True)
        return step

    def fit(step: HyperStep, at: MixtureHyperparameters, move: float, refusal: str = "") -> OuterFit:
        log(
            f"eb outer: model {name} {f'returns uncertified ({refusal})' if refusal else 'certified'} after {iterations} accepted steps, "
            f"{halvings} refused trials, {unresolved} unresolved; remaining gain {step.remaining_gain:.4g}, prediction move {move:.4g}"
        )
        return OuterFit(
            hyperparameters=at, evidence=step.evidence if not refusal else step.state_evidence, newton_decrement=step.coefficient_gain, remaining_gain=step.remaining_gain, prediction_move=move,
            prediction_tolerance=2.0 * tolerance, iterations=iterations, halvings=halvings, unresolved=unresolved, history=tuple(history),
            certified=not refusal, refusal=f"model {name}: its empirical Bayes ended ({refusal}); it returns where it stood, uncertified" if refusal else "",
        )

    state = _state(prior, start, point, working_bytes, tolerance)
    step = propose(state)
    while True:
        history.append(step.remaining_gain)
        if step.state_evidence > best_evidence + tolerance or step.remaining_gain <= 0.5 * best_remaining:
            stalled = 0
        best_evidence, best_remaining = max(best_evidence, step.state_evidence), min(best_remaining, step.remaining_gain)
        coefficients, target = state.hyperparameters.coefficients, step.hyperparameters
        weights = target.log_smoothing
        direction = target.coefficients - coefficients
        length = float(np.linalg.norm(direction))
        # A block sent to infinity leaves x no fraction of the way: the whole step is taken or the block stays finite.
        entering = frozenset(int(position) for position in np.flatnonzero(np.isinf(weights) & np.isfinite(state.hyperparameters.log_smoothing)))
        fraction = 1.0 if entering or length <= radius else radius / length
        # E's model less x'S x / 2 along the step: its slope at the state, and its curvature.
        own = _penalty(prior, weights, direction)
        rise = step.slope - _penalty(prior, weights, target.coefficients) + _penalty(prior, weights, coefficients) + own
        bend = step.curvature + 2.0 * own
        log(
            f"eb outer: model {name} step {len(history)}: remaining gain {step.remaining_gain:.4g} (x {step.coefficient_gain:.3g}, weights "
            f"{step.weight_gain:.3g} + {step.stationarity_gain:.3g}), length {length:.3g}, V {step.state_evidence:.6g}, "
            f"{int(np.sum(np.isfinite(weights)))} of {weights.shape[0]} weights finite{'' if step.maximum else ', indefinite'}"
        )
        while True:
            if stalled >= EB_STALL_TRIALS:
                return fit(step, state.hyperparameters, np.inf, f"no progress in {stalled} fixed points, ``empirical_bayes.EB_STALL_TRIALS``"), state.point
            trial = target if fraction == 1.0 else MixtureHyperparameters(coefficients=coefficients + fraction * direction, log_smoothing=weights)
            answer = yield trial, state.point
            stalled += 1
            growth, following, outcome = 0.5, None, "no fixed point"
            if answer is not None:
                moved = _state(prior, trial, answer, working_bytes, tolerance, state)
                # E - x'S x / 2 at the step's weights, against the quadratic model's at this fraction.
                predicted = fraction * rise - 0.5 * fraction * fraction * bend
                realized = moved.evidence - state.evidence - _penalty(prior, weights, trial.coefficients) + _penalty(prior, weights, coefficients)
                try:
                    if entering:
                        # The two sides have different weights, so they are compared as V, each at its own curvature.
                        following = propose(moved)
                        predicted, realized = step.evidence - step.state_evidence, following.state_evidence - step.state_evidence
                    deviation = abs(realized - predicted)
                    if fraction == 1.0 and step.maximum and step.remaining_gain <= tolerance and deviation <= tolerance:
                        move = float(np.max(np.atleast_1d(state.point.precision_norm(answer.mean - state.point.mean))))
                        if move <= 2.0 * tolerance:
                            return fit(step, trial, move), answer
                    # The model's error is cubic in the step, so its share e of the gain grows with the length, and the
                    # gain L (1 - e L / L0) peaks at L0 / (2 e). An error below the tolerance measures no e.
                    growth = 2.0 if deviation <= tolerance else 0.5 * predicted / deviation if predicted > 0.0 else 0.5
                    outcome = f"realized {realized:.4g} of {predicted:.4g}"
                    # Within the tolerance the fixed points' own errors decide the sign of a gain, so the model's stands.
                    if not (realized > 0.0 or (deviation <= tolerance and predicted <= tolerance)):
                        following = None
                    elif following is None:
                        following = propose(moved)
                except LinearResponseError as error:
                    growth, following, outcome = 0.5, None, str(error)
            unresolved += answer is None
            log(f"eb outer: model {name} trial at {fraction:.3g} of the step {'refused' if following is None else 'accepted'}: {outcome}")
            if following is not None:
                iterations += 1
                radius = fraction * length * growth if fraction < 1.0 or growth < 1.0 else np.inf
                state, step, held_finite = moved, following, frozenset()
                break
            halvings += 1
            if entering:
                held_finite |= entering
                if state.point.restore is not None:
                    state.point.restore()
                step = propose(state)
                break
            fraction *= min(0.5, growth)


def fit_hyperparameters(
    prior: ScaleMixturePrior, starts: Sequence[MixtureHyperparameters], fixed_points: FixedPoints, working_bytes: int, tolerance: float
) -> list[OuterFit]:
    """Every model's empirical Bayes at its own fixed points (the module docstring), certified where the working model at a
    state leaves at most ``tolerance`` nats to gain, the evidence's realized change along its step agrees with the model's
    to that, and the step moves q's mean by at most 1 / K in q's metric (K = 1 / (2 tolerance) posterior draws). The
    tolerance is a convergence criterion on the computed V, not a bound on V's error.

    The models are asked side by side, one oracle call a round; one whose fit has ended is asked again where it stands. On
    return the oracle is at the returned fits' fixed points."""
    points = list(fixed_points(list(starts)))
    if any(point is None for point in points):
        raise FloatingPointError("a starting point has no certified fixed point")
    ascents = [_ascent(prior, start, point, working_bytes, tolerance, name) for name, (start, point) in enumerate(zip(starts, points))]
    fits: list[OuterFit | None] = [None] * len(starts)
    trials = list(starts)
    answers: list[FixedPoint | None] = [None] * len(starts)
    while True:
        asked = list(trials)
        for model, ascent in enumerate(ascents):
            if fits[model] is None:
                try:
                    trials[model], points[model] = ascent.send(answers[model])
                except StopIteration as end:
                    fits[model], points[model] = end.value
                    trials[model] = fits[model].hyperparameters
        settled = all(fit is not None for fit in fits)
        if settled and all(trial is last for trial, last in zip(trials, asked)):
            return [fit for fit in fits if fit is not None]
        for point in points:
            if point.restore is not None:
                point.restore()
        answers = list(fixed_points(trials))
        if settled:
            return [fit for fit in fits if fit is not None]
