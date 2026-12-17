"""The continuous mixing density of a trait's noise, held on a lattice (``phenotype_measurement``).

log g is a smooth function of t = log s, given by its values eta_k at evenly spaced nodes. Each node stands for a cell of equal width, so node k
carries the mass pi_k = softmax(eta)_k. The roughness of log g, the integral of eta'''(t)^2, has the lattice form h^-5 ||D3 eta||^2 at a spacing
h, so a weight on it means the same on every lattice. It leaves the quadratics free: as the weight grows, g tends to a normal density in t.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import make_interp_spline

from sv_pgs._typing import F64Array, I64Array

# Third order is derived: its null space, a normal density in t, is the only limit of a large weight that is proper on the real line.
ROUGHNESS_ORDER = 3


@dataclass(frozen=True)
class NoiseLattice:
    """The nodes t_k, and what log g is on them: ``coefficient_map`` takes the coefficients to its values. The penalty is ||R x||^2 over the
    ``penalized`` coefficients x, with R the ``roughness``; ``null_basis`` spans the coefficients that it leaves free."""

    log_variance_grid: F64Array
    coefficient_map: F64Array
    penalized: I64Array
    roughness: F64Array
    null_basis: F64Array

    @property
    def grid_size(self) -> int:
        return int(self.log_variance_grid.shape[0])

    @property
    def coefficient_size(self) -> int:
        return int(self.coefficient_map.shape[1])

    def log_masses(self, coefficients: F64Array) -> F64Array:
        """log pi. The largest value is taken out first: a log sum as large as the values is rounded at that size, and the masses then miss one by as much."""
        values = self.coefficient_map @ coefficients
        values = values - np.max(values)
        return values - np.log(np.sum(np.exp(values)))


@dataclass(frozen=True)
class NoiseDensity:
    """A density on a lattice: its coefficients, and the log weight of the roughness penalty it was fitted at."""

    coefficients: F64Array
    log_weight: float


def noise_lattice(nodes: F64Array) -> NoiseLattice:
    """The lattice of these evenly spaced nodes. The coefficients are the values' coordinates in the Helmert basis of the vectors that sum to zero: entry
    (i, k) is 1 / sqrt(k (k + 1)) for i < k, -k / sqrt(k (k + 1)) for i = k and 0 beyond."""
    spacing = np.diff(nodes)
    if nodes.shape[0] <= ROUGHNESS_ORDER or spacing[0] <= 0.0 or not np.allclose(spacing, spacing[0], rtol=float(np.finfo(np.float64).eps) ** 0.5, atol=0.0):
        raise ValueError("the lattice must be evenly spaced increasing nodes, more than the roughness order")
    size = nodes.shape[0]
    order = np.arange(1, size, dtype=np.float64)
    norm, row, column = 1.0 / np.sqrt(order * (order + 1.0)), np.arange(size)[:, None], np.arange(1, size)[None, :]
    basis = np.where(row < column, norm[None, :], np.where(row == column, -order[None, :] * norm[None, :], 0.0))
    differences = np.diff(np.eye(size), n=ROUGHNESS_ORDER, axis=0) / float(spacing[0]) ** (ROUGHNESS_ORDER - 0.5)
    polynomials = np.column_stack([np.linspace(-1.0, 1.0, size) ** degree for degree in range(1, ROUGHNESS_ORDER)])
    polynomials -= polynomials.mean(axis=0)
    null_basis = np.ascontiguousarray(np.linalg.qr(basis.T @ polynomials, mode="reduced")[0])
    return NoiseLattice(nodes, basis, np.arange(size - 1), differences @ basis, null_basis)


def spacing_bound(majorant_ratio_sum: float, tolerance: float) -> float:
    """h <= pi^2 / ln(1 + 2 sum_j M_j / Z_j / tolerance): the trapezoid error on the strip |Im t| < pi/2."""
    return float(np.pi**2 / np.log1p(2.0 * majorant_ratio_sum / tolerance))


def relattice(lattice: NoiseLattice, density: NoiseDensity, nodes: F64Array) -> tuple[NoiseLattice, NoiseDensity]:
    """The same density on new nodes: the natural spline of degree 2 m - 1 through the old ones, m the ``ROUGHNESS_ORDER``, which is the function of
    least integrated roughness there, and beyond the ends the polynomial of degree m - 1 that it ends in. At an infinite weight the
    density stays in the penalty's null space."""
    moved, old = noise_lattice(nodes), lattice.log_variance_grid
    natural = [(order, 0.0) for order in range(ROUGHNESS_ORDER, 2 * ROUGHNESS_ORDER - 1)]
    spline = make_interp_spline(old, density.coefficients @ lattice.coefficient_map.T, k=2 * ROUGHNESS_ORDER - 1, bc_type=(natural, natural))
    values = spline(np.clip(nodes, old[0], old[-1]))
    for end, outside in ((old[0], nodes < old[0]), (old[-1], nodes > old[-1])):
        if np.any(outside):
            distance = nodes[outside] - end
            values[outside] = sum(spline(end, nu=order) * distance**order / math.factorial(order) for order in range(ROUGHNESS_ORDER))
    coefficients = (values - values.mean()) @ moved.coefficient_map
    if density.log_weight == np.inf:
        coefficients = moved.null_basis @ (moved.null_basis.T @ coefficients)
    return moved, NoiseDensity(coefficients, density.log_weight)


def halved_lattice(lattice: NoiseLattice, density: NoiseDensity) -> tuple[NoiseLattice, NoiseDensity]:
    """Every cell cut in two. The cells still cover [t_0 - h/2, t_last + h/2], so what changes is the quadrature and never the density's range."""
    nodes = lattice.log_variance_grid
    spacing = float(nodes[1] - nodes[0])
    return relattice(lattice, density, nodes[0] - 0.25 * spacing + 0.5 * spacing * np.arange(2 * nodes.shape[0]))
