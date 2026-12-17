"""The covariates of models that are fitted side by side: each model adjusts for its own."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.column_space import column_space, covariate_basis
from sv_pgs.memory_broker import to_host


@dataclass(frozen=True)
class Adjusted:
    """One model's covariates, ``values[:, columns]`` in its own order, among the ``values`` [people, columns] of all models that share its reads; and what they are for
    ``everybody`` [people, k], the intercept first, also for those who don't count for the model."""

    values: Any
    columns: I64Array
    everybody: Any

    @property
    def own(self) -> Any:
        return self.values[:, self.columns]

    @cached_property
    def directions(self) -> F64Array:
        """``directions_among`` everybody alike."""
        return self.directions_among(np.ones(self.everybody.shape[0]))

    def directions_among(self, weights: F64Array) -> F64Array:
        """An orthonormal basis [n, directions] of how the covariates vary between people who count by their ``weights`` [n]: each person's row has the root of theirs in it, and what the
        covariates are on average, by these weights, is taken off before. People without a weight have 0."""
        people = weights > 0.0
        columns, share = covariate_basis(np.asarray(to_host(self.everybody), dtype=np.float64)[people]).columns[:, 1:], weights[people] / weights.sum()
        basis = column_space(np.sqrt(share)[:, None] * (columns - share @ columns))[0]
        directions = np.zeros((people.shape[0], basis.shape[1]))
        directions[people] = basis
        return directions

    @classmethod
    def alone(cls, covariates: Any) -> Adjusted:
        """Those of a model that shares its covariates with nobody."""
        return cls(covariates, np.arange(covariates.shape[1]), covariates)


def shared_covariates(covariates: F64Array, chosen: BoolArray, training: BoolArray) -> tuple[tuple[Adjusted, F64Array], ...]:
    """Each model's covariates, the columns of ``covariates`` [people, k] that its row of ``chosen`` [models, k] names, the intercept first, for the people who
    count for it in ``training`` [people, models]: in the basis that these people give (``column_space.covariate_basis``), 0 for everybody else, and with that
    basis' coefficients. Nobody else has a part in it, so they have the same bits whichever models stand beside it."""
    values, everybody = list[F64Array](), dict[bytes, F64Array]()
    bases: dict[tuple[bytes, bytes], tuple[I64Array, F64Array]] = {}
    keys = [(own.tobytes(), row.tobytes()) for own, row in zip(training.T, chosen, strict=True)]
    for key, own, row in zip(keys, training.T, chosen, strict=True):
        if key[1] not in everybody:
            everybody[key[1]] = covariates[:, row]
        if key in bases:
            continue
        people = own if own.any() else ~own  # a model without people has no fit, whatever its basis
        basis, first = covariate_basis(covariates[people][:, row]), sum(columns.shape[1] for columns in values)
        values.append(np.zeros((covariates.shape[0], basis.columns.shape[1])))
        values[-1][people] = basis.columns
        bases[key] = np.arange(first, first + basis.columns.shape[1]), basis.coefficients
    together = np.column_stack(values)
    return tuple((Adjusted(together, columns, everybody[key[1]]), coefficients) for key, (columns, coefficients) in ((key, bases[key]) for key in keys))
