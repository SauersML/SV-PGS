"""One finished model as a file, its draw law included: JSON and arrays, never a pickle. ``stage2_wiring.fit_models`` keeps it as a
unit (``units``), whose facts say which fit it is of."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np

from sv_pgs.config import TraitType
from sv_pgs.draw_laws import DenseDraws, ProductMixtureDraws, law_from_arrays

MODEL = "model.npz"


def save_fit(folder: Path, fit: Any) -> None:
    arrays: dict[str, np.ndarray] = {}

    def encode(value: Any) -> Any:
        if isinstance(value, TraitType):
            return {"trait_type": value.value}
        if isinstance(value, np.ndarray):
            name = f"array{len(arrays)}"
            if value.dtype.hasobject:
                raise ValueError("a saved model's arrays cannot contain Python objects")
            arrays[name] = value
            return {"array": name}
        if isinstance(value, (DenseDraws, ProductMixtureDraws)):
            return {"law": value.kind, "arrays": {name: encode(array) for name, array in value.arrays().items()}}
        if dataclasses.is_dataclass(value):
            return {"class": type(value).__name__, "fields": {field.name: encode(getattr(value, field.name)) for field in dataclasses.fields(value)}}
        if isinstance(value, tuple):
            return {"tuple": [encode(entry) for entry in value]}
        if isinstance(value, np.generic):
            return value.item()
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError(f"a model holds no {type(value).__name__}")

    encoded = json.dumps(encode(fit))
    np.savez(folder / MODEL, fit=np.array(encoded), **arrays)


def load_fit(folder: Path) -> Any:
    """The model ``save_fit`` wrote in ``folder``."""
    from sv_pgs.fast_scoring import ScoringModel
    from sv_pgs.full_data_fit import FitCertificate
    from sv_pgs.scale_mixture_ep import MixtureHyperparameters
    from sv_pgs.stage2_wiring import _ModelFit

    classes = {cls.__name__: cls for cls in (_ModelFit, ScoringModel, FitCertificate, MixtureHyperparameters)}
    with np.load(folder / MODEL, allow_pickle=False) as archive:

        def decode(value: Any) -> Any:
            if not isinstance(value, dict):
                return value
            if "array" in value:
                return np.array(archive[value["array"]])
            if "trait_type" in value:
                return TraitType(value["trait_type"])
            if "tuple" in value:
                return tuple(decode(entry) for entry in value["tuple"])
            if "law" in value:
                return law_from_arrays(value["law"], {name: decode(array) for name, array in value["arrays"].items()})
            return classes[value["class"]](**{name: decode(entry) for name, entry in value["fields"].items()})

        return decode(json.loads(str(archive["fit"])))
