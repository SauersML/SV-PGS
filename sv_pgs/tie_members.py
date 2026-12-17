"""Tied columns keep their own effects: members of a tie group (columns exactly equal, or negated, on the training
samples) each carry their own effect, site and class prior, and only the solver sees their signed sum.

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

import numba
import numpy as np

from sv_pgs._typing import F64Array, I64Array, NDArray
from sv_pgs.compiled import compiled
from sv_pgs.host_kernels import cross, launch, row_sums


@compiled(parallel=True, nogil=True)
def _gather(weight, group, kept, values):
    """The leading rows of ``values`` = the groups' weighted sums of its rows. A group's own member never stands before the group's place, so no row is
    written over before it has moved."""
    for member in numba.prange(values.shape[0]):
        for column in range(values.shape[1]):
            values[member, column] *= weight[member]
    if kept.shape[0] == values.shape[0]:
        return
    for member in range(values.shape[0]):
        own = kept[group[member]]
        if own != member:
            for column in range(values.shape[1]):
                values[own, column] += values[member, column]
    for place in range(kept.shape[0]):
        for column in range(values.shape[1]):
            values[place, column] = values[kept[place], column]


@dataclass(frozen=True)
class TieGroups:
    """``group[j]`` is member j's reduced column and ``sign[j]`` its sign (+1 a copy, -1 a negated copy), over the
    active rows in their order; ``kept[g]`` is the member whose codes stand for column g."""

    kept: I64Array
    group: I64Array
    sign: F64Array

    @classmethod
    def of_representatives(cls, representative: I64Array, sign: NDArray) -> TieGroups:
        """The groups of members that each name the one that stands for them, itself where it is that one, and their sign to it.
        Linear, in NumPy: a genome has nearly one group for every member."""
        stands = representative == np.arange(representative.shape[0])
        if np.any(representative < 0) or not np.all(stands[representative]):
            raise ValueError("every member needs a representative that represents itself (its group's own member)")
        column = np.cumsum(stands, dtype=np.int64) - 1
        return cls(kept=np.flatnonzero(stands), group=column[representative], sign=np.asarray(sign, dtype=np.float64))

    @property
    def group_count(self) -> int:
        return int(self.kept.shape[0])

    @property
    def member_count(self) -> int:
        return int(self.group.shape[0])

    @property
    def tied(self) -> np.ndarray:
        """Whether each member shares its group with another."""
        return np.bincount(self.group, minlength=self.group_count)[self.group] > 1

    def sums(self, weight: F64Array, values: F64Array) -> F64Array:
        """sum_j weight_j values_j over each group's members, for values (p_members, ...)."""
        rest = values.shape[1:]
        return row_sums(self.group, weight, values.reshape(values.shape[0], int(np.prod(rest))), self.group_count).reshape((self.group_count, *rest))

    def gathered(self, weight: F64Array, values: F64Array) -> F64Array:
        """``sums`` for values (p_members, columns) that are written over, in their own room."""
        launch(_gather, weight, self.group, self.kept, values)
        return values[: self.group_count]


class MemberSplit:
    """How every tie group's members share their signed sum at one model's sites t: the signed shares ``weight`` = s o w, the
    groups' precisions ``group_precision`` = 1 / D_g, and products with C (module docstring).

    All is formed from the ratios a_j = t_r / t_j to the member r of the least |t_j|, so nothing overflows, and C_rr = D_r (1 - w_r)
    as w_r sum_(k != r) D_k, which cancels nothing where the reference is nearly flat. The sites may be negative: a linear
    response's are, wherever a posterior is wider than its likelihood. Two flat members in one group raise LinAlgError."""

    def __init__(self, ties: TieGroups, precision: F64Array) -> None:
        precision = np.asarray(precision, dtype=np.float64)
        members = np.flatnonzero(ties.tied)
        self._members = members[np.argsort(ties.group[members], kind="stable")]
        group = ties.group[self._members]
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
        if np.any(total == 0.0):
            raise np.linalg.LinAlgError("a tie group's member variances sum to zero: the group has no site")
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

    def _coupled(self, values: F64Array) -> F64Array:
        """sum_(k != j) D_j D_k / D_g values_k (tied members x columns): D_j w_k off the reference, w_r D_k on it."""
        reference, share, variance = (entry[:, None] for entry in (self._reference, self._share, self._variance))
        shared = share * values
        return np.where(reference, share * self._sum(variance * values), variance * (self._sum(shared) - shared))

    def conditional(self, values: F64Array) -> F64Array:
        """C values, for values (p_members, columns)."""
        result = np.zeros_like(values)
        signed = self._sign[:, None] * values[self._members]
        result[self._members] = self._sign[:, None] * (self._spread[:, None] * signed - self._coupled(signed))
        return result

    def conditional_form(self, values: F64Array) -> F64Array:
        """values' C values, for values (p_members, columns): only tied members have a part in it."""
        signed = self._sign[:, None] * values[self._members]
        return cross(signed, self._spread[:, None] * signed - self._coupled(signed))

    def conditional_variance(self) -> F64Array:
        """diag(C) (p_members,)."""
        result = np.zeros(self.weight.size)
        result[self._members] = self._spread
        return result


def group_sites(ties: TieGroups, precision: F64Array, shift: F64Array) -> tuple[F64Array, F64Array]:
    """The groups' sites (precision, shift) from the members' (p_members, models): the law of beta_g = sum_j s_j beta_j
    under them, t_g = 1 / sum_j D_j and nu_g = sum_j s_j w_j nu_j."""
    splits = [MemberSplit(ties, column) for column in np.asarray(precision).T]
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
