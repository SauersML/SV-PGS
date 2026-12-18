"""Compute budgets of a stated size, as detection would return them for a machine that has it."""
from dataclasses import replace

from sv_pgs.compute_budget import ComputeBudget


def cpu_budget(host_bytes: int = 1 << 31, cpu_threads: int = 2) -> ComputeBudget:
    return ComputeBudget("cpu", (), (), (), host_bytes, cpu_threads)


def cuda_budget(*device_bytes: int, host_bytes: int = 1 << 34) -> ComputeBudget:
    """One device per entry, numbered from 0."""
    count = len(device_bytes)
    return ComputeBudget("cuda", tuple(range(count)), ("test",) * count, device_bytes, host_bytes, 1)


def detected_cards(device_count: int):
    from sv_pgs.compute_budget import detect_compute_budget

    budget = detect_compute_budget()
    return replace(
        budget, device_ids=budget.device_ids[:device_count], device_names=budget.device_names[:device_count],
        device_bytes=budget.device_bytes[:device_count], measured_on_cards=True,
    )
