"""Can a few functions of the people, the same for every trait, stand in for each yes/no trait's own weights?

    uv run python -m benchmarks.weight_functions WORK

WORK is a cohort of ``benchmarks.many_traits``. A trait's weight is p (1 - p) at each person's own chance p. Nothing is fitted: the chances
follow from age, sex, ancestry and the trait's true genetic value, at stated strengths. Each set of functions gets the least squares
coefficients of the weights, and the sums over people it gives are compared with those at the true weights. One row a trait and set.
The second table asks less of a stand-in: every record's own norm is the true one, and only the correlations between records are those
without weights. How far off are then the posterior variances and the log determinant of a window?
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

from benchmarks.simulate import CODES_PER_ALLELE

WINDOW = 1_024
WINDOWS = 8
SHARES = (0.01, 0.05, 0.1, 0.2, 0.5)
STRENGTHS = ((0.2, 0.3), (0.2, 0.8), (1.0, 0.3), (1.0, 0.8))
"""The log odds that a standard deviation of age adds, and one of the genetic value."""
LARGE_EFFECT = 0.1
"""The prior's standard deviation of a large effect, in log odds: the weaker the prior, the more a step rests on the weights."""


def standardized(codes: np.ndarray) -> np.ndarray:
    dosage = codes.T.astype(np.float64) / CODES_PER_ALLELE
    dosage -= dosage.mean(axis=0)
    return dosage / dosage.std(axis=0)


def inverse(matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """The diagonal of its inverse, and half its log determinant."""
    values, vectors = np.linalg.eigh(matrix)
    return np.square(vectors) @ (1.0 / values), 0.5 * float(np.sum(np.log(values)))


def functions(age: np.ndarray, sex: np.ndarray, first: np.ndarray, second: np.ndarray) -> dict[str, np.ndarray]:
    ancestry = [np.ones(age.size), first, second, first**2, first * second, second**2]
    others = [age, age**2, age**3, sex, sex * age, age * first, age * second, sex * first, sex * second, age**2 * sex]
    return {"constant": np.column_stack(ancestry[:1]), "ancestry, 6": np.column_stack(ancestry), "all, 16": np.column_stack(ancestry + others)}


def main() -> None:
    work = Path(sys.argv[1])
    people, table = np.load(work / "people.npz"), np.load(work / "many.npz")
    training, codes = people["training"], np.load(work / "codes.npy", mmap_mode="r")
    covariates = people["covariates"][training]
    scaled = (covariates - covariates.mean(axis=0)) / covariates.std(axis=0)
    age, sex, first, second = scaled[:, :4].T
    genetic = table["genetic"][training]
    genetic = (genetic - genetic.mean(axis=0)) / genetic.std(axis=0)
    design, sets = np.column_stack([np.ones(age.size), scaled]), functions(age, sex, first, second)

    traits, weights = [], []
    for number, (share, (of_age, of_score)) in enumerate((share, strength) for share in SHARES for strength in STRENGTHS):
        known = of_age * age + 0.2 * sex + 0.3 * first
        for score in (of_score, 0.0):  # the trait's weights, then those its covariates alone would give
            slope = known + score * genetic[:, number]
            start = brentq(lambda level: np.mean(1.0 / (1.0 + np.exp(-level - slope))) - share, -30.0, 30.0)
            chance = 1.0 / (1.0 + np.exp(-start - slope))
            weights.append(chance * (1.0 - chance))
        traits.append((share, of_age, of_score))
    true, alone = weights[::2], weights[1::2]
    stands = {name: [basis @ np.linalg.lstsq(basis, own, rcond=None)[0] for own in true] for name, basis in sets.items()}
    stands["the covariates' own part"] = [part * (part @ own) / (part @ part) for own, part in zip(true, alone)]

    frequency = np.load(work / "records.npz")["frequency"]
    minor = np.minimum(frequency, 1.0 - frequency)
    errors: dict[tuple[str, int], list[np.ndarray]] = {}
    steps: dict[tuple[str, int], list[float]] = {}
    variances: dict[int, list[np.ndarray]] = {}
    determinants: dict[int, list[float]] = {}
    starts = np.linspace(0, codes.shape[0] - WINDOW, WINDOWS).astype(int)
    for begin in starts:
        columns = standardized(codes[begin : begin + WINDOW][:, training])

        def gram(own: np.ndarray) -> np.ndarray:
            """X'WX beyond the covariates."""
            weighted = own[:, None] * columns
            cross, inner = design.T @ weighted, design.T @ (own[:, None] * design)
            return columns.T @ weighted - cross.T @ np.linalg.solve(inner, cross)

        plain = gram(np.ones(age.size))
        lengths = np.sqrt(np.diag(plain))
        for number, own in enumerate(true):
            exact, prior = gram(own), np.eye(WINDOW) / LARGE_EFFECT**2
            scale = np.sqrt(np.diag(exact)) / lengths
            (known, known_size), (scaled, scaled_size) = (inverse(matrix + prior) for matrix in (exact, scale[:, None] * plain * scale))
            variances.setdefault(number, []).append(scaled / known - 1.0)
            determinants.setdefault(number, []).append(scaled_size - known_size)
            for name, stand in stands.items():
                near = gram(stand[number])
                errors.setdefault((name, number), []).append(np.diag(near) / np.diag(exact) - 1.0)
                values = eigh(near + prior, exact + prior, eigvals_only=True)
                steps.setdefault((name, number), []).append(float(np.max(np.abs(values - 1.0))))
    common = np.concatenate([minor[begin : begin + WINDOW] for begin in starts]) >= 0.01

    print("cases\tage\tscore\tfunctions\tr2_weights\tcommon_median\tcommon_99\trare_median\trare_99\tworst_step")
    for number, (share, of_age, of_score) in enumerate(traits):
        for name, stand in stands.items():
            error, own = np.abs(np.concatenate(errors[name, number])), true[number]
            told = 1.0 - np.var(own - stand[number]) / np.var(own)
            kinds = [f"{np.quantile(error[kind], level):.4f}" for kind in (common, ~common) for level in (0.5, 0.99)]
            print(share, of_age, of_score, name, f"{told:.3f}", *kinds, f"{max(steps[name, number]):.3f}", sep="\t")

    print("cases\tage\tscore\tvariance_common_median\tvariance_common_99\tvariance_rare_median\tvariance_rare_99\tworst\tlog_determinant_mean\tlog_determinant_worst")
    for number, (share, of_age, of_score) in enumerate(traits):
        error, sizes = np.abs(np.concatenate(variances[number])), determinants[number]
        kinds = [f"{np.quantile(error[kind], level):.4f}" for kind in (common, ~common) for level in (0.5, 0.99)]
        print(share, of_age, of_score, *kinds, f"{error.max():.4f}", f"{np.mean(sizes):.3f}", f"{max(sizes, key=abs):.3f}", sep="\t")

    # A person's part of the predictor's variance if every record has the same: how much of it do the functions know?
    total = np.zeros(age.size)
    for begin in range(0, codes.shape[0], WINDOW):
        total += np.sum(standardized(codes[begin : begin + WINDOW][:, training]) ** 2, axis=1)
    print("functions\tr2_variance\tspread_left")
    for name, basis in sets.items():
        rest = total - basis @ np.linalg.lstsq(basis, total, rcond=None)[0]
        print(name, f"{1.0 - np.var(rest) / np.var(total):.3f}", f"{rest.std() / total.mean():.4f}", sep="\t")


if __name__ == "__main__":
    main()
