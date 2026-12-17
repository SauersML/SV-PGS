"""Compute budgets of a stated size, as detection would return them for a machine that has it, and the route of a fit that a
machine's timing would choose."""
import numpy as np
import pytest

from sv_pgs.compute_budget import ComputeBudget


def cpu_budget(host_bytes: int = 1 << 31, cpu_threads: int = 2) -> ComputeBudget:
    return ComputeBudget("cpu", (), (), (), (), host_bytes, cpu_threads)


def cuda_budget(*device_bytes: int, host_bytes: int = 1 << 34) -> ComputeBudget:
    """One device per entry, numbered from 0."""
    count = len(device_bytes)
    return ComputeBudget("cuda", tuple(range(count)), ("test",) * count, device_bytes, ((8, 0),) * count, host_bytes, 1)


def pin_route(monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    """What preconditions the curvature's solves of every fit: the band of the Gram matrix ("gram"), or nothing ("samples")."""
    costs = {"samples": (0.0, np.inf), "gram": (np.inf, 0.0)}[route]
    monkeypatch.setattr("sv_pgs.stage2_wiring.pass_costs", lambda band, source, xp: costs)
