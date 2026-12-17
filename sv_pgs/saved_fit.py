"""One finished model, and it as two files, its draw law included: its form as JSON, and all its arrays one behind the other, never a pickle.
``stage2_wiring.fit_models`` keeps it as a unit (``units``), whose facts say which fit it is of."""
from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sv_pgs._typing import F64Array, I64Array, NDArray
from sv_pgs.config import TraitType
from sv_pgs.content_identity import named_digest
from sv_pgs.draw_laws import ProductMixtureDraws
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.full_data_fit import FitCertificate
from sv_pgs.scale_mixture import MixtureHyperparameters

FORM, ARRAYS = "model.json", "arrays.bin"


@dataclass(frozen=True)
class FittedPeople:
    """What a yes/no trait's fit says about the people of its group, for ``related_traits``: the mean of each one's ``genetic`` score, and for those who count for the trait that of
    the whole ``predictor``, its ``variance`` and the likelihood's ``weights``, the last two 0 for the others."""

    genetic: F64Array
    predictor: F64Array
    variance: F64Array
    weights: F64Array


@dataclass(frozen=True)
class ModelFit:
    """One model's finished fit, as ``stage2_wiring.fit_models`` collects them. ``people``: of a yes/no trait with a genetic column."""

    scoring: ScoringModel
    noise: float
    hyperparameters: MixtureHyperparameters
    certificate: FitCertificate
    prior_digest: str
    people: FittedPeople | None = None


def prior_schema_digest(
    *, nodes: F64Array, floor: F64Array, top: F64Array, class_index: I64Array, offsets: F64Array, rows: I64Array,
    annotations: F64Array | None = None, annotation_names: Sequence[str] = (), codes_per_unit: NDArray | None = None, log_reliability: F64Array | None = None,
) -> str:
    """The prior's schema, which its fitted coefficients do not carry: the lattice its density is written on, the
    variant class of each row the prior covers, those rows in the store, the offset each one was given, and the
    annotation design theta multiplies (its columns by name), and the covered rows' encoding scales and log
    reliabilities. Without it the saved hyperparameters name no density
    (``artifact.Provenance.prior_digest``). Empty arrays for a model with no prior at all (the null genetic model)."""
    return named_digest({
        "nodes": nodes, "floor": floor, "top": top, "class_index": class_index, "offsets": offsets, "rows": rows,
        "annotations": np.zeros((0, 0)) if annotations is None else annotations,
        "annotation_names": np.array(list(annotation_names), dtype=str),
        **({} if codes_per_unit is None else {"codes_per_unit": codes_per_unit}),
        **({} if log_reliability is None else {"log_reliability": log_reliability}),
    })


def save_fit(folder: Path, fit: ModelFit) -> None:
    with open(folder / ARRAYS, "wb") as arrays:

        def encode(value: Any) -> Any:
            if isinstance(value, TraitType):
                return {"trait_type": value.value}
            if isinstance(value, np.ndarray):
                if value.dtype.hasobject:
                    raise ValueError("a saved model's arrays cannot contain Python objects")
                arrays.write(bytes(-arrays.tell() % max(value.itemsize, 1)))  # a number begins at a multiple of its size
                start = arrays.tell()
                value.tofile(arrays)
                return {"array": [start, value.dtype.str, *value.shape]}
            if dataclasses.is_dataclass(value):
                return {"class": type(value).__name__, "fields": {field.name: encode(getattr(value, field.name)) for field in dataclasses.fields(value)}}
            if isinstance(value, tuple):
                return {"tuple": [encode(entry) for entry in value]}
            if isinstance(value, np.generic):
                return value.item()
            if value is None or isinstance(value, (str, int, float, bool)):
                return value
            raise TypeError(f"a model holds no {type(value).__name__}")

        (folder / FORM).write_text(json.dumps(encode(fit)), encoding="utf-8")


def load_fit(folder: Path) -> ModelFit:
    """The model ``save_fit`` wrote in ``folder``. Its arrays stay in their file and are read where they are looked at, so it takes no memory that another
    fit couldn't have. It is one map, since every map keeps a file open."""
    classes = {cls.__name__: cls for cls in (ModelFit, FittedPeople, ScoringModel, ProductMixtureDraws, FitCertificate, MixtureHyperparameters)}
    arrays = np.memmap(folder / ARRAYS, mode="r")

    def decode(value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        if "array" in value:
            start, kind, *shape = value["array"]
            return np.ndarray(shape, dtype=kind, buffer=arrays, offset=start)
        if "trait_type" in value:
            return TraitType(value["trait_type"])
        if "tuple" in value:
            return tuple(decode(entry) for entry in value["tuple"])
        return classes[value["class"]](**{name: decode(entry) for name, entry in value["fields"].items()})

    return decode(json.loads((folder / FORM).read_text(encoding="utf-8")))
