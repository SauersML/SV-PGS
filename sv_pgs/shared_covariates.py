"""The covariates of models that are fitted side by side: each model adjusts for its own, and a column that several have is there once."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array


@dataclass(frozen=True)
class Adjusted:
    """One model's covariates, ``values[:, columns]``, among the ``values`` [people, columns] of all models that share its reads. ``common``: the
    columns that every one of these has."""

    values: Any
    columns: I64Array
    common: I64Array

    @property
    def own(self) -> Any:
        return self.values[:, self.columns]

    @classmethod
    def alone(cls, covariates: Any) -> Adjusted:
        """Those of a model that shares its covariates with nobody."""
        every = np.arange(covariates.shape[1])
        return cls(covariates, every, every)


def shared_covariates(covariates: F64Array, chosen: BoolArray, training: BoolArray) -> tuple[Adjusted, ...]:
    """Each model's covariates, the columns of ``covariates`` [people, k] that its row of ``chosen`` [models, k] names, for the people who count for it in
    ``training`` [people, models].

    A model reads its covariates at its own people alone. So two columns are one where they agree at everybody who counts for a model of each, and the
    one has at each person what the model that reads it there needs."""
    values: list[F64Array] = []
    readers: list[BoolArray] = []
    place = np.full(chosen.shape[1], -1, dtype=np.int64)
    for column in np.flatnonzero(chosen.any(axis=0)):
        read, own = training[:, chosen[:, column]].any(axis=1), covariates[:, column]
        for index, (held, held_read) in enumerate(zip(values, readers)):
            both = read & held_read
            first = int(np.argmax(both))
            if not both[first] or (held[first] == own[first] and np.array_equal(held[both], own[both])):
                held[read] = own[read]
                held_read |= read
                place[column] = index
                break
        else:
            place[column] = len(values)
            values.append(np.where(read, own, 0.0))
            readers.append(read)
    columns = [place[np.flatnonzero(row)] for row in chosen]
    everybody_s = np.array([index for index in range(len(values)) if all(index in own for own in columns)], dtype=np.int64)
    together = np.column_stack(values)
    return tuple(Adjusted(together, own, everybody_s) for own in columns)
