"""One finished model as two files, its draw law included: its form as JSON, and all its arrays one behind the other, never a pickle.
``stage2_wiring.fit_models`` keeps it as a unit (``units``), whose facts say which fit it is of."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np

from sv_pgs.config import TraitType
from sv_pgs.draw_laws import ProductMixtureDraws

FORM, ARRAYS = "model.json", "arrays.bin"


def save_fit(folder: Path, fit: Any) -> None:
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


def load_fit(folder: Path) -> Any:
    """The model ``save_fit`` wrote in ``folder``. Its arrays stay in their file and are read where they are looked at, so it takes no memory that another
    fit couldn't have. It is one map, since every map keeps a file open."""
    from sv_pgs.fast_scoring import ScoringModel
    from sv_pgs.full_data_fit import FitCertificate
    from sv_pgs.scale_mixture_ep import MixtureHyperparameters
    from sv_pgs.stage2_wiring import _ModelFit

    classes = {cls.__name__: cls for cls in (_ModelFit, ScoringModel, ProductMixtureDraws, FitCertificate, MixtureHyperparameters)}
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
