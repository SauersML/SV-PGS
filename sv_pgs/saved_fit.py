"""One finished model, which ``stage2_wiring.fit_models`` keeps as a unit (``units``) whose facts say which fit it is of."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray
from sv_pgs.binary_likelihood import BinaryComponent
from sv_pgs.effect_law import SavedLaw
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.finished import named_digest
from sv_pgs.full_data_fit import FitCertificate
from sv_pgs.scale_mixture import MixtureHyperparameters


@dataclass(frozen=True)
class FittedPeople:
    """What a yes/no trait's fit says about the people of its group, for ``related_traits``: the mean of each one's ``genetic`` score, and for those who count for the trait that of
    the whole ``predictor``, its ``variance`` and the likelihood's ``weights``, the last two 0 for the others."""

    genetic: F64Array
    predictor: F64Array
    variance: F64Array
    weights: F64Array

    @classmethod
    def of(cls, fitted: BinaryComponent, counted: BoolArray) -> FittedPeople:
        """Those of a ``fitted`` trait for which the ``counted`` among the group count."""
        predictor, variance = np.zeros((2, counted.size))
        predictor[counted], variance[counted] = fitted.predictor_mean, fitted.predictor_variance
        return cls(fitted.genetic, predictor, variance, fitted.weights)


@dataclass(frozen=True)
class ModelFit:
    """One model's finished fit, as ``stage2_wiring.fit_models`` collects them. ``people``: of a yes/no trait with a genetic column."""

    scoring: ScoringModel
    noise: float
    hyperparameters: MixtureHyperparameters | SavedLaw
    certificate: FitCertificate
    prior_digest: str
    people: FittedPeople | None = None


def prior_schema_digest(
    *, nodes: F64Array, floor: F64Array, top: F64Array, class_index: I64Array, offsets: F64Array, rows: I64Array,
    annotations: str = "", annotation_names: Sequence[str] = (), codes_per_unit: NDArray | None = None, log_reliability: F64Array | None = None,
) -> str:
    """The prior's schema, which its fitted coefficients do not carry: the lattice its density is written on, the
    variant class of each row the prior covers, those rows in the store, the offset each one was given, and the
    digest of the annotation design theta multiplies (its columns by name), and the covered rows' encoding scales and log
    reliabilities. Without it the saved hyperparameters name no density
    (``artifact.Provenance.prior_digest``). Empty arrays for a model with no prior at all (the null genetic model)."""
    return named_digest({
        "nodes": nodes, "floor": floor, "top": top, "class_index": class_index, "offsets": offsets, "rows": rows,
        "annotations": annotations,
        "annotation_names": np.array(list(annotation_names), dtype=str),
        **({} if codes_per_unit is None else {"codes_per_unit": codes_per_unit}),
        **({} if log_reliability is None else {"log_reliability": log_reliability}),
    })
