"""The kernels of a fit on a card, written by hand in CUDA: one file for each task, compiled at its first use.

Each file's head says what its arrays hold, how they are laid out, and how many bytes and operations one start takes. What several files share
stands in headers, ``#include "NAME.h"`` on a line of its own."""
from __future__ import annotations

import re
from importlib.resources import files
from typing import Any

from sv_pgs.compute_budget import _try_import_cupy

_KERNELS: dict[tuple[Any, ...], Any] = {}


def kernel(file: str, name: str, **constants: int) -> Any:
    """Kernel ``name`` of ``file``.cu for the current card, started as ``kernel(...)(grid, block, arguments)``. ``constants`` are the numbers it is
    compiled for (a block's records, the nodes); people, records and diseases are arguments, so that no fit compiles anew for its size.

    CuPy keeps what it compiled on disk under the text it was given, so the headers are put into that text here: a changed header compiles anew."""
    cupy = _try_import_cupy()
    key = (int(cupy.cuda.Device().id), file, name, *sorted(constants.items()))
    if key not in _KERNELS:

        def text(part: str) -> str:
            return (files(__name__) / part).read_text(encoding="utf-8")

        source = re.sub(r'^#include "(\w+\.h)"$', lambda found: text(found[1]), text(f"{file}.cu"), flags=re.MULTILINE)
        _KERNELS[key] = cupy.RawKernel(source, name, options=("--std=c++14", *(f"-D{constant}={value}" for constant, value in constants.items())))
    return _KERNELS[key]
