"""A test's own function or value in place of one of the engine's, and what the engine makes in pieces, whole."""
from __future__ import annotations

import numpy as np
import pytest

from benchmarks.engine_modules import ENGINE
from sv_pgs import prior_curvature


def patch_engine(monkeypatch: pytest.MonkeyPatch, name: str, value: object) -> None:
    """``value`` as ``name`` in the module that defines it and in every other that imports it."""
    modules = [module for module in ENGINE if hasattr(module, name)]
    assert modules, f"no module of the engine has {name}"
    for module in modules:
        monkeypatch.setattr(module, name, value)


def whole_derivatives(prior, coefficients, cavity, working_bytes):
    """``prior_curvature._derivative_pieces`` for all records at once: each of ``_DERIVATIVE_FIELDS`` by its name, m_eta and s2_eta."""
    fields = np.empty((prior.variant_count, len(prior_curvature._DERIVATIVE_FIELDS)))
    by_mean, by_second = np.empty((2, prior.variant_count, prior.grid_size))
    for _class, rows, *piece in prior_curvature._derivative_pieces(prior, coefficients, cavity, working_bytes):
        fields[rows], by_mean[rows], by_second[rows] = map(prior_curvature.to_host, piece)
        del piece
    return dict(zip(prior_curvature._DERIVATIVE_FIELDS, fields.T, strict=True)), by_mean, by_second
