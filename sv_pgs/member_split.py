"""The members of tied columns given their group's sum, for ``band_solve`` (C is the members' covariance given the sum)."""

from __future__ import annotations

import numpy as np

from sv_pgs._typing import F64Array
from sv_pgs.tie_members import TieGroups


class MemberSplit:
    """How every tie group's members share their signed sum at one model's sites t (p_members,): the signed shares
    ``weight`` = s o w, the groups' precisions ``group_precision`` = 1 / D_g, and products with C.

    Everything is formed from the ratios a_j = t_r / t_j to the group's reference member r, the least |t_j|, so
    |a_j| <= 1 and nothing overflows. The reference holds nearly all of D_g where its site is nearly flat, and
    C_rr = D_r (1 - w_r) then cancels every digit; it is w_r sum_(k != r) D_k, which also holds for a flat site (t_r = 0,
    w_r = 1): one flat member takes whatever the others leave of the sum.

    The members given their sum are proper exactly when every D_j > 0 (one of them may be infinite), or when one
    D_j < 0 and D_g < 0 (Haynsworth's inertia of diag(t) on s-perp): other sites raise LinAlgError, as a precision that
    is not positive definite does, so EP halves its negative sites. ``algebraic`` (the mean-field route's) takes any
    signs, as the block elimination of diag(t) + B'KB needs: its sites t_j = 1/v_j - omega_j are a linear response's, not
    a Gaussian's, and are negative wherever a scale-mixture posterior is wider than its likelihood."""

    def __init__(self, ties: TieGroups, precision: F64Array, algebraic: bool = False) -> None:
        precision = np.asarray(precision, dtype=np.float64)
        members = np.flatnonzero(np.bincount(ties.group, minlength=ties.group_count)[ties.group] > 1)
        self._members = members[np.argsort(ties.group[members], kind="stable")]
        self._group = group = ties.group[self._members]
        opens = np.diff(group, prepend=-1) != 0
        self._starts, self._position = np.flatnonzero(opens), np.cumsum(opens) - 1
        site, self._sign = precision[self._members], ties.sign[self._members]
        smallest = np.minimum.reduceat(np.abs(site), self._starts)[self._position] if site.size else site
        least = np.flatnonzero(np.abs(site) == smallest)
        self._reference = np.zeros(site.size, dtype=bool)
        self._reference[least[np.unique(self._position[least], return_index=True)[1]]] = True
        if np.any((site == 0.0) & ~self._reference):
            raise np.linalg.LinAlgError("two flat sites in one tie group: the members' posterior is improper along their difference")
        # D over the members but the reference, whose own is never formed.
        self._variance = np.where(self._reference, 0.0, 1.0 / np.where(self._reference, 1.0, site))
        # A member with no variance (t_j infinite) takes nothing, in a group with none at all too.
        ratios = np.where(self._reference, np.where(site < 0.0, -1.0, 1.0), np.where(np.isinf(smallest), 0.0, smallest) * self._variance)
        total = self._sum(ratios)
        negative = self._sum((site < 0.0).astype(np.float64))
        if np.any(total == 0.0) or (not algebraic and np.any((negative > 1.0) | ((negative == 1.0) & (total > 0.0)))):
            raise np.linalg.LinAlgError("a tie group's member sites are not positive definite on their difference directions")
        self._share = ratios / total
        self._spread = np.where(self._reference, self._share * self._sum(self._variance), self._variance * (1.0 - self._share))
        self.weight = np.array(ties.sign, copy=True)
        self.weight[self._members] *= self._share
        self.group_precision = np.zeros(ties.group_count)
        self.group_precision[ties.group] = precision
        self.group_precision[group] = smallest / total

    def _sum(self, values: F64Array) -> F64Array:
        """Each tied member's group total of ``values`` (tied members, ...)."""
        return np.add.reduceat(values, self._starts, axis=0)[self._position] if values.shape[0] else values

    def _coupled(self, values: F64Array, power: int) -> F64Array:
        """sum_(k != j) (D_j D_k / D_g)^power values_k (tied members x columns): D_j w_k off the reference, w_r D_k on it."""
        reference, share, variance = (entry[:, None] for entry in (self._reference, self._share, self._variance))
        shared = share**power * values
        return np.where(
            reference, share**power * self._sum(variance**power * values), variance**power * (self._sum(shared) - shared)
        )

    def conditional(self, values: F64Array) -> F64Array:
        """C values, for values (p_members, columns)."""
        result = np.zeros_like(values)
        signed = self._sign[:, None] * values[self._members]
        result[self._members] = self._sign[:, None] * (self._spread[:, None] * signed - self._coupled(signed, 1))
        return result

    def conditional_variance(self) -> F64Array:
        """diag(C) (p_members,)."""
        result = np.zeros(self.weight.size)
        result[self._members] = self._spread
        return result

    def squared_covariance(self, values: F64Array, group_variance: F64Array) -> F64Array:
        """The within-group part of (Cov o Cov) values beyond (w w' Var(beta_g))^2: (C o C + 2 C o w w' Var(beta_g)) values."""
        result = np.zeros_like(values)
        share, spread = self._share[:, None], self._spread[:, None]
        held, marginal = values[self._members], group_variance[self._group][:, None]
        result[self._members] = (
            spread * (spread + 2.0 * marginal * share**2) * held + self._coupled(held, 2) - 2.0 * marginal * share * self._coupled(share * held, 1)
        )
        return result

    def noise(self, columns: int, generator: np.random.Generator) -> F64Array:
        """``columns`` draws from N(0, C) (p_members, columns), for proper sites. The members but the reference have
        covariance D - D s s'D / D_g, which is D^1/2 e - c D s (s'D^1/2 e) with c = 1 / (D_g (1 + w_r^1/2)); the reference
        closes the sum."""
        values = np.sqrt(self._variance)[:, None] * generator.standard_normal((self._members.size, columns))
        held = self._sum(np.where(self._reference, self._share, 0.0))
        values -= (self._variance * self.group_precision[self._group] / (1.0 + np.sqrt(held)))[:, None] * self._sum(values)
        values = np.where(self._reference[:, None], -self._sum(np.where(self._reference[:, None], 0.0, values)), values)
        result = np.zeros((self.weight.size, columns))
        result[self._members] = self._sign[:, None] * values
        return result
