"""The covariates of models that are fitted side by side: each model adjusts for its own."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.column_space import covariate_basis


@dataclass(frozen=True)
class Adjusted:
    """One model's covariates, ``values[:, columns]`` in its own order, among the ``values`` [people, columns] of all models that share its reads."""

    values: Any
    columns: I64Array

    @property
    def own(self) -> Any:
        return self.values[:, self.columns]

    @classmethod
    def alone(cls, covariates: Any) -> Adjusted:
        """Those of a model that shares its covariates with nobody."""
        return cls(covariates, np.arange(covariates.shape[1]))


def shared_covariates(covariates: F64Array, chosen: BoolArray, training: BoolArray) -> tuple[tuple[Adjusted, F64Array], ...]:
    """Each model's covariates, the columns of ``covariates`` [people, k] that its row of ``chosen`` [models, k] names, the intercept first, for the people who
    count for it in ``training`` [people, models]: in the basis that these people give (``column_space.covariate_basis``), 0 for everybody else, and with that
    basis' coefficients. Nobody else has a part in it, so they have the same bits whichever models stand beside it."""
    values: list[F64Array] = []
    bases: dict[tuple[bytes, bytes], tuple[I64Array, F64Array]] = {}
    keys = [(own.tobytes(), row.tobytes()) for own, row in zip(training.T, chosen, strict=True)]
    for key, own, row in zip(keys, training.T, chosen, strict=True):
        if key in bases:
            continue
        people = own if own.any() else ~own  # a model without people has no fit, whatever its basis
        basis, first = covariate_basis(covariates[people][:, row]), sum(columns.shape[1] for columns in values)
        values.append(np.zeros((covariates.shape[0], basis.columns.shape[1])))
        values[-1][people] = basis.columns
        bases[key] = np.arange(first, first + basis.columns.shape[1]), basis.coefficients
    together = np.column_stack(values)
    return tuple((Adjusted(together, columns), coefficients) for columns, coefficients in (bases[key] for key in keys))
