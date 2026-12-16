from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sv_pgs._typing import F32Array, I32Array, NDArray


class InputError(ValueError):
    """Something wrong with what the user gave, which the message alone explains (``cli`` prints it without a traceback)."""


def read_arrays(path: str | Path, names: Sequence[str], optional: Sequence[str] = ()) -> dict[str, NDArray]:
    """The arrays of an NPZ file that must hold ``names``, may hold ``optional`` and holds nothing else."""
    known = {*names, *optional}
    try:
        with np.load(path, allow_pickle=False) as archive:
            held = set(archive.files)
            if set(names) <= held <= known:
                return {name: archive[name] for name in held}
    except (ValueError, AttributeError, TypeError) as error:
        raise InputError(f"{path} is not an NPZ file of plain arrays: {error}") from error
    also = f" and may hold {sorted(optional)}" if optional else ""
    raise InputError(f"{path} must hold {sorted(names)}{also}, nothing else; missing {sorted(set(names) - held)}, not expected {sorted(held - known)}.")


@dataclass(slots=True)
class TieMap:
    """Maps between the full variant set and the de-duplicated (reduced) set.

    Many variants can have identical genotype patterns across all samples
    (especially in LD or when multiple callers detect the same event).
    The tie map lets us fit the model on unique columns only, then expand
    the results back to all variants.

    kept_indices: which original variants were kept as representatives
    original_to_reduced: for each original variant, its reduced-space index
    signs: each original variant's sign, +1 for a copy of its group's representative and -1 for a negated copy
    """
    kept_indices: I32Array
    original_to_reduced: I32Array
    signs: F32Array
