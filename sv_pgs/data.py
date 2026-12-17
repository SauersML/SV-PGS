from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sv_pgs._typing import NDArray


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
