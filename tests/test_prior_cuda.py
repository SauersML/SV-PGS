"""``cuda/prior.cu`` against the engine's own sums on the host."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs import prior_kernels, scale_mixture_ep as engine
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.prior_kernels import PIECE, Records, Shape
from tests.test_scale_mixture_ep import _WORKING_BYTES, _problem

cupy = _try_import_cupy()
on_card = pytest.mark.skipif(cupy is None, reason="needs a CUDA device")


def pairs(shape: Shape):
    """(thread, place, row, column) of every node pair a block adds up, as ``cuda/prior.cu`` divides them."""
    for thread in range(shape.side * shape.groups):
        own, group = thread % shape.side, thread // shape.side
        for step in range(shape.steps):
            offset = group * shape.steps + step
            if offset <= shape.side // 2:
                for a in range(4):
                    for b in range(4):
                        row, column = own + a * shape.side, (own + offset) % shape.side + b * shape.side
                        if row < shape.nodes and column < shape.nodes:
                            yield thread, 16 * step + 4 * a + b, row, column


def in_z(prior, curvature, task: int, xp=None):
    """One task's (value, gradient, Hessian, size) in z from ``Records.curvature``."""
    ends, slopes, within, between, square = ((cupy if xp is None else xp).asnumpy(values)[task] for values in curvature)
    scales, hessian = slice(prior.density_size, None), np.zeros((slopes.shape[0],) * 2)
    for c in range(prior.class_count):
        span = slice(c * prior.grid_size, (c + 1) * prior.grid_size)
        hessian[span, span], hessian[span, scales], hessian[scales, span] = within[c], between[c], between[c].T
    hessian[scales, scales] = square
    assert ends[2] == 0.0
    return ends[0], slopes, hessian, ends[1]


@pytest.mark.parametrize("nodes", [5, 12, 57, 98, 110, 135, 136, 171])
@pytest.mark.parametrize("scales", [0, 1, 2, 7, 20, 33])
def test_every_pair_of_nodes_and_of_columns_is_added_up_once(nodes, scales):
    shape = Shape(nodes, scales)
    held = [frozenset((row, column)) for _thread, _place, row, column in pairs(shape)]
    assert len(set(held)) == nodes * (nodes + 1) // 2
    assert shape.threads % shape.rows == 0 and shape.threads // shape.rows >= 3 and nodes <= shape.threads <= 1024
    if scales:
        assert shape.groups * shape.columns >= scales and scales <= shape.threads
        assert shape.squares * shape.threads >= (scales | 1) * ((scales | 1) // 2 + 1)


def trace_gradient(prior, x, records, waves, log_density, theta, weight, xp=None):
    """``engine._curvature_trace_gradient`` from the records' part on the card."""
    xp = cupy if xp is None else xp
    nodes, classes, scales = prior.grid_size, prior.class_count, slice(prior.density_size, None)
    covariance = prior.coefficient_map @ weight @ prior.coefficient_map.T
    spans = [slice(c * nodes, (c + 1) * nodes) for c in range(classes)]
    kind = np.float32 if prior_kernels.TRACE_TYPE == "float" else np.float64
    blocks = np.stack([covariance[span, span] for span in spans])[None]
    found = xp.asnumpy(records.trace(
        waves, log_density, theta, xp.asarray(blocks, dtype=kind), xp.asarray(np.stack([covariance[span, scales] for span in spans])[None]),
        xp.asarray(np.ascontiguousarray(covariance[scales, scales])[None]),
    ))[0]
    gradient = np.zeros(covariance.shape[0])
    gradient[scales] = -found[:, nodes:].sum(axis=0)
    density = np.exp(engine.class_log_density(prior, x))
    for c, span in enumerate(spans):
        inner = np.diag(blocks[0, c]) - 2.0 * blocks[0, c] @ density[c]
        gradient[span] = prior.class_rows[c].shape[0] * density[c] * (inner - density[c] @ inner) - found[c, :nodes]
    return prior.coefficient_map.T @ gradient


@on_card
@pytest.mark.parametrize("annotated", [False, True])
@pytest.mark.parametrize("node_count", [12, 98, 135])
def test_the_sums_are_the_engines(annotated, node_count):
    prior, cavity = _problem(variant_count=3 * PIECE + 11, seed=5, node_count=node_count)
    if not annotated:
        prior = engine.without_annotations(prior)
    rng = np.random.default_rng(3)
    points = 0.3 * rng.standard_normal((3, prior.coefficient_size))
    z = points @ prior.coefficient_map.T
    logs = np.stack([engine.class_log_density(prior, x) for x in points])
    records = Records(cupy, prior.class_rows, prior.log_variance_offset[None], cavity.precision[None], cavity.shift[None], prior.scale_design, prior.log_variance_grid)
    given = records.waves([0, 0, 0]), cupy.asarray(np.exp(logs)), cupy.asarray(logs), cupy.asarray(np.ascontiguousarray(z[:, prior.density_size :]))
    curvature, values = records.curvature(records.sums(*given), given[1]), cupy.asnumpy(records.values(*given)).sum(axis=1)
    for task, x in enumerate(points):
        value, gradient, hessian, size = in_z(prior, curvature, task)
        wanted = engine._data_objective(prior, x, cavity, _WORKING_BYTES, np)
        assert value == pytest.approx(wanted.value, abs=2.0 * wanted.rounding)
        assert values[task] == pytest.approx(wanted.value, abs=2.0 * wanted.rounding)
        assert size == pytest.approx(wanted.magnitude, rel=1e-12)
        np.testing.assert_allclose(gradient, wanted.gradient, atol=1e-12 * prior.variant_count)
        np.testing.assert_allclose(hessian, wanted.hessian, atol=1e-12 * prior.variant_count)
        root = rng.standard_normal((prior.coefficient_size, prior.coefficient_size)) / prior.coefficient_size
        weight = root @ root.T
        wanted_trace = engine._curvature_trace_gradient(prior, x, cavity, weight, _WORKING_BYTES)
        found_trace = trace_gradient(prior, x, records, records.waves([0]), given[2][task : task + 1], given[3][task : task + 1], weight)
        # single precision in the product: its rounding per record, all of one sign
        np.testing.assert_allclose(found_trace, wanted_trace, atol=1e-6 * float(np.max(np.abs(wanted_trace))))
