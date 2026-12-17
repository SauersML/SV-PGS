"""What a yes/no trait's own likelihood adds to the curvature of its evidence, solved densely.

At a fixed point each record's law has the natural parameters h and omega, the likelihood's slopes in its mean m and variance v. Along a direction of the
prior's coefficients the records move by Y and W at fixed (h, omega), and then with them. With eta_i and s_i a person's predictor mean and variance,
g = E sigmoid(eta_i), a = dW_i / d eta_i = E sigmoid'' and b = dW_i / d s_i = E sigmoid''' / 2 for the weight W_i = E sigmoid':

    dW = a d eta + b d s,   force = -(a / 2) d s,   d omega_j = sum_i x_ij^2 dW_i,
    (diag(1 / v - omega) + X'WX) dm = Y / v + X' force - (k3 / 2 v) d omega,
    dv = W + (k3 / v) (dm - Y) - (k4 - v^2 - k3^2 / v) d omega / 2,
    d eta = X dm + U U' force,   d s = X^2 dv - (U U')^2 dW,

X the genotypes less their weighted regression on the covariates, U U' = C (C'WC)^+ C', k3 and k4 the laws' third and fourth central moments. The curvature
beyond that at fixed (h, omega) is then U'(Y - dm) + (W - (k3 / v) Y)' d omega / 2 with U = Y / v. It is symmetric where the equations hold, so its
asymmetry is their error. With dW = force = 0 it is ``band_solve.mean_field_curvature``'s."""

from __future__ import annotations

import numpy as np
from scipy import linalg
from scipy.sparse.linalg import LinearOperator, gmres

from sv_pgs.binary_likelihood import logistic_expectations


def weight_slopes(mean: np.ndarray, variance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """E sigmoid'' and half of E sigmoid''' at N(``mean``, ``variance``), by central differences of E sigmoid' in the mean and, the heat equation's
    identity d / ds = (1 / 2) d^2 / d eta^2, in the variance."""
    up, wide = 1e-3, 0.1 * np.minimum(variance, 1e-2)
    by_mean = (logistic_expectations(mean + up, variance)[1] - logistic_expectations(mean - up, variance)[1]) / (2.0 * up)
    by_variance = (logistic_expectations(mean, variance + wide)[1] - logistic_expectations(mean, variance - wide)[1]) / (2.0 * wide)
    return by_mean, by_variance


def site_response(
    by_mean: np.ndarray, by_variance: np.ndarray, moments: tuple[np.ndarray, np.ndarray, np.ndarray], omega: np.ndarray, columns: np.ndarray,
    basis: np.ndarray, predictor: tuple[np.ndarray, np.ndarray], root: np.ndarray, tolerance: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """The curvature beyond the fixed cavities' with the likelihood's weights held and with them free, each r x r, and what the solve reached.

    ``by_mean`` and ``by_variance`` Y and W (records x r); ``moments`` v, k3, k4; ``columns`` W^1/2 X (people x records) and ``root`` W^1/2; ``basis`` U;
    ``predictor`` eta and s."""
    variance, third, fourth = moments
    live = variance > 0.0
    variance, third, fourth, omega = variance[live], third[live], fourth[live], omega[live]
    by_mean, by_variance, columns = by_mean[live], by_variance[live], columns[:, live]
    people, count = columns.shape[0], by_mean.shape[1]
    # On the people's side, of whom there are fewer: with D = (1 / v - omega)^-1, of either sign, R^-1 = D - D X'(I + X D X')^-1 X D.
    own = (1.0 / variance - omega)[:, None]
    system = (columns / own[:, 0]) @ columns.T
    system[np.diag_indices_from(system)] += 1.0
    factor = linalg.lu_factor(system, overwrite_a=True, check_finite=False)

    def once(right: np.ndarray) -> np.ndarray:
        return (right - columns.T @ linalg.lu_solve(factor, columns @ (right / own), check_finite=False)) / own

    def solved(right: np.ndarray) -> np.ndarray:
        """R^-1 ``right``, refined once: where a record's own part is near 0 the two terms cancel."""
        answer = once(right)
        return answer + once(right - own * answer - columns.T @ (columns @ answer))

    raw = columns / root[:, None]
    squares = np.square(raw)
    overlap = np.square(basis @ basis.T)
    slope, half = weight_slopes(*predictor)
    start, skew, bend = by_mean / variance[:, None], (third / variance)[:, None], (0.5 * (fourth - np.square(variance) - np.square(third) / variance))[:, None]

    def moved(means: np.ndarray, spreads: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """dm, d omega, and the people's moves again, from the people's moves."""
        weights = slope[:, None] * means + half[:, None] * spreads
        force = -0.5 * slope[:, None] * spreads
        precision = squares.T @ weights
        effects = solved(start + raw.T @ force - 0.5 * skew * precision)
        variances = by_variance + skew * (effects - by_mean) - bend * precision
        return effects, precision, raw @ effects + basis @ (basis.T @ force), squares @ variances - overlap @ weights

    def part(effects: np.ndarray, precision: np.ndarray) -> np.ndarray:
        return start.T @ (by_mean - effects) + 0.5 * (by_variance - skew * by_mean).T @ precision

    nothing = np.zeros((people, count))
    effects, precision, means, spreads = moved(nothing, nothing)
    held = part(effects, precision)
    first = np.concatenate([means, spreads])
    # Each direction and each of the two kinds of moves in a scale of its own, so that one residual speaks for all of them.
    scale = np.concatenate([np.broadcast_to(np.maximum(np.linalg.norm(values, axis=0), np.finfo(np.float64).tiny), values.shape) for values in (means, spreads)])

    def left(flat: np.ndarray) -> np.ndarray:
        both = flat.reshape(first.shape) * scale
        *_, again, wider = moved(both[:people], both[people:])
        return ((both - (np.concatenate([again, wider]) - first)) / scale).ravel()

    steps = 0

    def counted(_residual: float) -> None:
        nonlocal steps
        steps += 1

    size = first.size
    found, code = gmres(
        LinearOperator((size, size), matvec=left, dtype=np.float64), (first / scale).ravel(), rtol=tolerance, restart=60, maxiter=3, callback=counted, callback_type="pr_norm",
    )
    both = found.reshape(first.shape) * scale
    effects, precision, *_ = moved(both[:people], both[people:])
    free = part(effects, precision)
    size_of = float(np.linalg.norm(free - held))
    return 0.5 * (held + held.T), 0.5 * (free + free.T), {
        "steps": steps, "code": code, "asymmetry": float(np.linalg.norm(free - free.T)) / max(size_of, np.finfo(np.float64).tiny), "added": size_of, "held": float(np.linalg.norm(held)),
    }
