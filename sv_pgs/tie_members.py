"""Tied columns keep their own effects: members of a tie group (columns exactly equal, or negated, on the training
samples) each carry their own effect, EP site and class prior, and only the solver sees their signed sum.

With independent member sites N(beta_j; mu_j, D_j) (D_j = 1 / t_j, mu_j = nu_j / t_j) and a group's column the
same x_g for every member up to its sign s_j, the likelihood sees beta_g = sum_j s_j beta_j only. So the solver takes
the group's site, the law of that sum under the member sites,
    D_g = sum_j D_j,    mu_g = sum_j s_j mu_j,
and each member's posterior follows from the group's by conditioning on the sum. With the shares w_j = D_j / D_g and
C = diag(D) - D s s'D / D_g, the members' covariance given their sum,
    E[beta] = C nu + (s o w) E[beta_g],    Cov(beta) = C + (s o w)(s o w)' Var(beta_g).
A singleton group is the identity (C = 0, w = 1). The effective number of effects sum_j (1 - t_j Var(beta_j)) over a
group equals the group's own 1 - t_g Var(beta_g), so the noise update is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.data import TieMap


@dataclass(frozen=True)
class TieGroups:
    """``group[j]`` is member j's reduced column and ``sign[j]`` its sign (+1 a copy, -1 a negated copy), over the
    active rows in their order; ``group_count`` reduced columns."""

    group: I64Array
    sign: F64Array
    group_count: int

    @classmethod
    def from_tie_map(cls, tie_map: TieMap) -> TieGroups:
        group = np.asarray(tie_map.original_to_reduced, dtype=np.int64)
        if np.any(group < 0):
            raise ValueError("every member must be active: the tie map covers the active rows")
        sign = np.asarray(tie_map.signs, dtype=np.float64)
        return cls(group=group, sign=sign, group_count=int(np.asarray(tie_map.kept_indices).shape[0]))

    @property
    def member_count(self) -> int:
        return int(self.group.shape[0])

    @property
    def tied(self) -> np.ndarray:
        """Whether each member shares its group with another."""
        return np.bincount(self.group, minlength=self.group_count)[self.group] > 1


class MemberSplit:
    """How every tie group's members share their signed sum at one model's sites t (p_members,): the signed shares
    ``weight`` = s o w, the groups' precisions ``group_precision`` = 1 / D_g, and products with C (module docstring).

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
        members = np.flatnonzero(ties.tied)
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


def prior_variance_weights(ties: TieGroups, prior_variance: F64Array) -> F64Array:
    """s_j v_j / sum_k v_k over each member's group: the share of its group's effect a member takes in proportion to the
    members' prior variances v (a singleton's is its sign), as a scoring model built from one effect per group
    (``fast_scoring.ScoringModel.from_reduced_fit``) splits it."""
    variances = np.asarray(prior_variance, dtype=np.float64)
    tied = ties.tied
    total = np.where(tied, np.bincount(ties.group, weights=variances, minlength=ties.group_count)[ties.group], 1.0)
    if not np.all(total > 0):
        raise ValueError("a tie group's member prior variances must have a positive sum.")
    return ties.sign * np.where(tied, variances / total, 1.0)


def group_sites(ties: TieGroups, precision: F64Array, shift: F64Array, algebraic: bool = False) -> tuple[F64Array, F64Array]:
    """The groups' sites (precision, shift) from the members' (p_members, models): the law of beta_g = sum_j s_j beta_j
    under them, t_g = 1 / sum_j D_j and nu_g = sum_j s_j w_j nu_j."""
    splits = [MemberSplit(ties, column, algebraic) for column in np.asarray(precision).T]
    shifts = [np.bincount(ties.group, weights=split.weight * column, minlength=ties.group_count) for split, column in zip(splits, np.asarray(shift).T)]
    return np.column_stack([split.group_precision for split in splits]), np.column_stack(shifts)


def member_moments(
    ties: TieGroups, precision: F64Array, shift: F64Array, group_mean: F64Array, group_variance: F64Array
) -> tuple[F64Array, F64Array]:
    """Each member's posterior mean and variance (p_members, models) from its group's (``group_mean``,
    ``group_variance``: the solver's posterior of beta_g), by conditioning on the sum (module docstring)."""
    mean, variance = np.empty(np.shape(precision)), np.empty(np.shape(precision))
    for model in range(mean.shape[1]):
        split = MemberSplit(ties, precision[:, model])
        mean[:, model] = split.conditional(shift[:, [model]])[:, 0] + split.weight * group_mean[ties.group, model]
        variance[:, model] = split.conditional_variance() + np.square(split.weight) * group_variance[ties.group, model]
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(variance))):
        raise np.linalg.LinAlgError("a tie group's member moments are not finite at these sites")
    return mean, variance


def member_draws(
    ties: TieGroups, precision: F64Array, shift: F64Array, group_draws: F64Array, generator: np.random.Generator
) -> F64Array:
    """Exact posterior draws of every member (p_members, K) at one model's sites from draws of the groups' effects
    (p_groups, K): the members given their sum are independent of the data (module docstring)."""
    split = MemberSplit(ties, precision)
    return split.conditional(shift[:, None]) + split.weight[:, None] * group_draws[ties.group] + split.noise(group_draws.shape[1], generator)
