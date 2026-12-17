"""One finished model as two files, its draw law included: JSON and the arrays' bytes, never a pickle. ``stage2_wiring.fit_models`` keeps it as a
unit (``units``), whose facts say which fit it is of."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np

from sv_pgs.config import TraitType
from sv_pgs.draw_laws import ProductMixtureDraws

MODEL, ARRAYS = "model.json", "arrays.bin"


def save_fit(folder: Path, fit: Any) -> None:
    def encode(value: Any) -> Any:
        if isinstance(value, TraitType):
            return {"trait_type": value.value}
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise ValueError("a saved model's arrays cannot contain Python objects")
            handle.write(bytes(-handle.tell() % value.dtype.alignment))
            place = {"array": handle.tell(), "dtype": value.dtype.str, "shape": value.shape}
            np.ascontiguousarray(value).tofile(handle)
            return place
        if dataclasses.is_dataclass(value):
            return {"class": type(value).__name__, "fields": {field.name: encode(getattr(value, field.name)) for field in dataclasses.fields(value)}}
        if isinstance(value, tuple):
            return {"tuple": [encode(entry) for entry in value]}
        if isinstance(value, np.generic):
            return value.item()
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError(f"a model holds no {type(value).__name__}")

    with open(folder / ARRAYS, "wb") as handle:
        encoded = json.dumps(encode(fit))
    (folder / MODEL).write_text(encoded, encoding="utf-8")


def load_fit(folder: Path) -> Any:
    """The model ``save_fit`` wrote in ``folder``. Its arrays are parts of one map of their file, whose pages the system takes back when it needs the
    memory, so finished models take none from those still fitted. What is written to them stays in memory."""
    from sv_pgs.fast_scoring import ScoringModel
    from sv_pgs.full_data_fit import FitCertificate
    from sv_pgs.scale_mixture_ep import MixtureHyperparameters
    from sv_pgs.stage2_wiring import _ModelFit

    classes = {cls.__name__: cls for cls in (_ModelFit, ScoringModel, ProductMixtureDraws, FitCertificate, MixtureHyperparameters)}
    held = np.memmap(folder / ARRAYS, dtype=np.uint8, mode="c")

    def decode(value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        if "array" in value:
            return np.ndarray(tuple(value["shape"]), dtype=np.dtype(value["dtype"]), buffer=held, offset=value["array"])
        if "trait_type" in value:
            return TraitType(value["trait_type"])
        if "tuple" in value:
            return tuple(decode(entry) for entry in value["tuple"])
        return classes[value["class"]](**{name: decode(entry) for name, entry in value["fields"].items()})

    return decode(json.loads((folder / MODEL).read_text(encoding="utf-8")))
