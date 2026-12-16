"""The exact posterior under one Gaussian prior, its variance by restricted maximum likelihood.

    y = C a + X' b + e,   b_j ~ N(0, v) per allele,   e ~ N(0, d v),   a flat

The reference without variational error for ``prior_arms``: the same prior as its ``one_gaussian``. One Lanczos run on
K = P X' X P (P takes the covariates out), started from every trait and from the draws' random parts, gives the
restricted likelihood at every d, the posterior means and exact posterior draws. The likelihood's log determinant is
estimated from the draws' noise, which adds a share 1 / draws to the variance of the estimated d.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize_scalar

TOLERANCE = 1e-4
"""The largest residual of a linear system, relative to its right-hand side."""
CHECK_STEPS = 10
MOST_STEPS = 500
HERITABILITY_RANGE = (1e-6, 0.99)


@dataclass(frozen=True)
class ExactGaussian:
    variance: np.ndarray
    """v of each trait."""
    noise_variance: np.ndarray
    effects: np.ndarray
    """float32 [records, traits, 1 + draws]: the posterior mean, then the draws."""
    steps: int
    residual: float


def fit_exact_gaussian(genotypes: np.ndarray, covariates: np.ndarray, phenotypes: np.ndarray, draws: int, seed: int) -> ExactGaussian:
    """The posterior of every column of ``phenotypes`` [people, traits] given centred ``genotypes`` (float32 [records,
    people]). ``covariates`` hold the intercept."""
    records, people = genotypes.shape
    traits = phenotypes.shape[1]
    basis = np.linalg.qr(covariates)[0].astype(np.float32)
    freedom = people - basis.shape[1]

    def project(values: np.ndarray) -> np.ndarray:
        return values - basis @ (basis.T @ values)

    def product(values: np.ndarray) -> np.ndarray:
        return project(genotypes.T @ (genotypes @ values))

    rng = np.random.default_rng(seed)
    prior_draws = rng.standard_normal((records, draws), dtype=np.float32)
    start = project(np.hstack([phenotypes.astype(np.float32), genotypes.T @ prior_draws, rng.standard_normal((people, draws), dtype=np.float32)]))
    norms = np.linalg.norm(start.astype(np.float64), axis=0)
    total_variance = float(np.einsum("ij,ij->", genotypes, genotypes, dtype=np.float64)) / people
    log_range = [np.log(total_variance * (1.0 - share) / share) for share in reversed(HERITABILITY_RANGE)]
    vectors, diagonal, beside = [start / norms.astype(np.float32)], [], []

    def ratio(spectrum: list, column: int, log_noise: float) -> float:
        """y'(K / d + I)^-1 y for a column's start y."""
        values, first = spectrum[column]
        return norms[column] ** 2 * float(first**2 @ (1.0 / (1.0 + np.exp(-log_noise) * values)))

    def best_noise(spectrum: list, trait: int) -> float:
        probes = range(traits + draws, traits + 2 * draws)

        def objective(log_noise: float) -> float:
            log_determinant = sum(norms[probe] ** 2 * float(spectrum[probe][1] ** 2 @ np.log1p(np.exp(-log_noise) * spectrum[probe][0])) for probe in probes)
            log_determinant *= freedom / sum(norms[probe] ** 2 for probe in probes)
            return freedom * np.log(ratio(spectrum, trait, log_noise)) + log_determinant

        grid = np.linspace(*log_range, 60)
        lowest = int(np.argmin([objective(point) for point in grid]))
        return float(minimize_scalar(objective, bounds=(grid[max(lowest - 1, 0)], grid[min(lowest + 1, grid.size - 1)]), method="bounded").x)

    for step in range(1, MOST_STEPS + 1):
        fresh = product(vectors[-1])
        if beside:
            fresh -= vectors[-2] * beside[-1].astype(np.float32)
        diagonal.append(np.einsum("ij,ij->j", fresh, vectors[-1], dtype=np.float64))
        fresh -= vectors[-1] * diagonal[-1].astype(np.float32)
        beside.append(np.linalg.norm(fresh.astype(np.float64), axis=0))
        if step % CHECK_STEPS == 0:
            alpha, beta = np.array(diagonal), np.array(beside)
            systems = [eigh_tridiagonal(alpha[:, column], beta[:-1, column]) for column in range(start.shape[1])]
            spectrum = [(np.maximum(values, 0.0), rotation[0]) for values, rotation in systems]
            log_noise = np.array([best_noise(spectrum, trait) for trait in range(traits)])
            # Each start's solution of (K + d) u = start in the Krylov basis, [steps, columns, traits].
            solutions = np.stack([
                norms[column] * (systems[column][1] * systems[column][1][0]) @ (1.0 / (spectrum[column][0][:, None] + np.exp(log_noise)))
                for column in range(start.shape[1])
            ], axis=1)
            own = np.vstack([np.eye(traits, dtype=bool), np.ones((2 * draws, traits), dtype=bool)])  # a trait's start is solved at its own d
            residual = float(np.max((beta[-1][:, None] * np.abs(solutions[-1]) / norms[:, None])[own]))
            if residual < TOLERANCE:
                break
        vectors.append(fresh / np.maximum(beside[-1], 1e-300).astype(np.float32))
    else:
        raise FloatingPointError(f"{MOST_STEPS} Lanczos steps leave a relative residual of {residual:.1e}")

    noise = np.exp(log_noise)
    variance = np.array([ratio(spectrum, trait, log_noise[trait]) for trait in range(traits)]) / (noise * freedom)
    scale = np.sqrt(variance).astype(np.float32)
    own_solution = np.diagonal(solutions[:, :traits], axis1=1, axis2=2).astype(np.float32)
    drawn = solutions[:, traits:].astype(np.float32) * scale
    drawn[:, draws:] *= np.sqrt(noise).astype(np.float32)
    dual = np.zeros((people, traits, 1 + draws), dtype=np.float32)
    for vector, own_weight, weight in zip(vectors, own_solution, drawn):
        dual += (vector[:, :traits] * own_weight)[:, :, None]
        for columns, part in ((slice(traits, traits + draws), weight[:draws]), (slice(traits + draws, None), weight[draws:])):
            dual[:, :, 1:] -= vector[:, columns][:, None, :] * part.T
    # The systems' own residual, computed afresh: Lanczos vectors lose orthogonality, and the recurrence does not see it.
    means = dual[:, :, 0]
    measured = float(np.max(np.linalg.norm(product(means) + means * noise.astype(np.float32) - start[:, :traits], axis=0) / norms[:traits]))
    if measured > 10.0 * TOLERANCE:
        raise FloatingPointError(f"the posterior mean's relative residual is {measured:.1e}")
    effects = (genotypes @ project(dual.reshape(people, -1))).reshape(records, traits, 1 + draws)
    effects[:, :, 1:] += prior_draws[:, None, :] * scale[:, None]
    return ExactGaussian(variance=variance, noise_variance=variance * noise, effects=effects, steps=step, residual=measured)
