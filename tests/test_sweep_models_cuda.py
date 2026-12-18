"""The batched mean-field sweep (``device_sweep.PanelSweeps``) on CUDA devices: its kernels against the dense sweep
(``dense_sweep.sweep``) and kernels in NumPy (``panel_kernels``) on the same problem, a model's sweep the same
to the bit whichever models share it, a layout over two devices (the residuals handed between them) the one-device
sweep's, and the oracle's batched sweeps and calls on a store's held codes against the host oracle's."""
from __future__ import annotations

from dataclasses import replace

import pytest


pytestmark = pytest.mark.cuda


def _cuda_budget(device_count: int):
    from sv_pgs.compute_budget import detect_compute_budget

    budget = detect_compute_budget()
    return replace(
        budget, device_ids=budget.device_ids[:device_count], device_names=budget.device_names[:device_count],
        device_bytes=budget.device_bytes[:device_count],
    )
