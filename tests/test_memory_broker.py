"""``memory_broker``: one ledger per pool, mandatory leases before caches, and the operating system's own cap.

The invariant (held bytes <= capacity at every moment) is checked on random sequences of leases, caches, releases and
evictions; the OS-level test runs a whole streamed fit (``stage2_wiring.fit_models``) and its scoring in a child whose
address space RLIMIT_AS caps at what it holds after a warm-up plus the budget the fit is given."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.memory_broker import HOST, MemoryBroker, each, memory_scope
from tests.budgets import cpu_budget


def test_the_held_bytes_never_exceed_the_capacity_over_random_leases_caches_and_releases():
    generator = np.random.default_rng(0)
    broker = MemoryBroker({HOST: 1000, "device0": 700})
    live: list = []
    evicted: list[int] = []
    for step in range(3000):
        action = generator.integers(0, 4)
        pool = [HOST, "device0"][int(generator.integers(0, 2))]
        size = int(generator.integers(0, 400))
        if action == 0:
            try:
                live.append(broker.reserve(pool, size, f"mandatory {step}"))
            except MemoryError:
                # Refused only where the mandatory leases alone leave no room (every idle cache was evicted first).
                assert sum(lease.nbytes for lease in broker.leases if lease.pool == pool and not lease.cache) + size > broker.capacities[pool]
        elif action == 1:
            lease = broker.admit(pool, size, f"cache {step}", lambda step=step: evicted.append(step))
            if lease is not None:
                live.append(lease)
        elif live:
            live.pop(int(generator.integers(0, len(live)))).release()
        for name, capacity in broker.capacities.items():
            assert broker.held(name) <= capacity
    assert evicted, "the random sequence should have evicted caches for mandatory leases"


def test_a_mandatory_lease_evicts_caches_newest_first():
    broker = MemoryBroker({HOST: 100})
    dropped: list[str] = []
    old = broker.admit(HOST, 40, "old", lambda: dropped.append("old"))
    new = broker.admit(HOST, 40, "new", lambda: dropped.append("new"))
    assert broker.admit(HOST, 30, "no room", lambda: dropped.append("never")) is None
    broker.reserve(HOST, 50, "needs one cache's bytes")
    assert dropped == ["new"] and not new.live and old.live
    broker.reserve(HOST, 10, "fits beside")
    assert broker.held(HOST) == 100 and old.live


def test_a_kept_block_is_charged_once_and_stays_charged_while_it_is_read():
    broker = MemoryBroker({HOST: 100})
    cache: dict[str, np.ndarray] = {}

    def read(name: str) -> np.ndarray:
        lease = broker.reserve(HOST, 50, name)
        values = np.empty(50, dtype=np.uint8)
        lease.release_with(values)
        cache[name] = values
        lease.keep(lambda: cache.pop(name))
        return values

    read("first")
    second = read("second")
    assert broker.held(HOST) == broker.reclaimable(HOST) == 100
    room = broker.reserve(HOST, 50, "both are evicted, and only the first one's bytes are free")
    assert not cache and broker.held(HOST) == 100 and broker.reclaimable(HOST) == 0
    room.release()
    assert broker.held(HOST) == 50
    del second
    assert broker.held(HOST) == 0


class _Refused(Exception):
    pass


# The fake device's unit: CuPy's allocation alignment, so every request is its own rounded size.
_UNIT = 512


def _fake_device(free: int):
    """A device of ``free`` units with CuPy's pool on it: ``used`` live units, ``cached`` free blocks it can return,
    ``fragments`` free parts of partly used blocks it cannot; lowering ``free`` is a library taking device bytes past
    the pool. Every count is in units of ``_UNIT`` bytes. ``devices`` is the process's device count, and ``order`` lists
    each device synchronize and each return of the pool's free blocks as they happen."""
    from types import SimpleNamespace

    state = {"free": free, "used": 0, "cached": 0, "fragments": 0, "calls": 0, "limit": 0, "devices": 1, "order": []}

    class Pool:
        def total_bytes(self):
            return (state["used"] + state["cached"] + state["fragments"]) * _UNIT

        def free_bytes(self):
            return (state["cached"] + state["fragments"]) * _UNIT

        def get_limit(self):
            return state["limit"]

        def set_limit(self, size):
            state["limit"] = size

        def free_all_blocks(self):
            state["order"].append("free")
            state["free"] += state["cached"]
            state["cached"] = 0

        def malloc(self, size):
            units = size // _UNIT
            state["calls"] += 1
            if state["cached"] >= units:
                state["cached"] -= units
            elif state["fragments"] >= units:
                state["fragments"] -= units
            elif units > state["free"] or (state["limit"] and self.total_bytes() + size > state["limit"]):
                raise _Refused(size)
            else:
                state["free"] -= units
            state["used"] += units
            return units

    class Device:
        def __init__(self, device_id):
            self.device_id = device_id

        def synchronize(self):
            state["order"].append(f"synchronize {self.device_id}")

    pool = Pool()
    runtime = SimpleNamespace(
        getDevice=lambda: 0, getDeviceCount=lambda: state["devices"], memGetInfo=lambda: (state["free"] * _UNIT, free * _UNIT)
    )
    cupy = SimpleNamespace(
        get_default_memory_pool=lambda: pool, cuda=SimpleNamespace(runtime=runtime, Device=Device, memory=SimpleNamespace(OutOfMemoryError=_Refused))
    )
    return cupy, state


def _metered_device(free: int):
    from sv_pgs.memory_broker import _LedgerAllocator, meter_device

    cupy, state = _fake_device(free)
    broker = MemoryBroker({"device0": free * _UNIT})
    meter_device(broker, cupy, 0)
    allocator = _LedgerAllocator(broker, cupy)
    return broker, lambda units: allocator(units * _UNIT), state


def test_the_device_meter_counts_the_pools_fragments_and_refuses_what_they_leave_no_room_for():
    # Chromosome 22 of 50,000 simulated people on a 40 GB A100: the pool's live bytes admitted 1.2 GB that the device, with 40.9 GB
    # reserved, refused after every cache was dropped. The reserved bytes the pool cannot return are held.
    broker, allocate, state = _metered_device(1000)
    allocate(400)
    # Most of the block freed, its rest still live: 300 units the pool keeps and cannot return.
    state.update(used=100, fragments=300)
    assert broker.held("device0") == 400 * _UNIT
    calls = state["calls"]
    with pytest.raises(_Refused):
        allocate(700)
    assert state["calls"] == calls, "the ledger refuses before the device is asked"
    assert allocate(600) == 600 and broker.held("device0") == 1000 * _UNIT == broker.peak("device0")


def test_the_dosage_ring_and_the_scorer_charge_one_ledger(tmp_path: Path):
    """The store reader's ring and the scorer's buffers are leases on the scope's ledger: a scope too small for both
    refuses before allocating, and one that holds them leaves the ledger empty afterwards."""
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.fast_scoring import ScoringModel, ScoringPlan, score_genetic
    from sv_pgs.config import TraitType
    from tests.oracles import normal_law
    from tests.test_dosage_store import _two_half_dosage
    from tests.stores import write_store

    write_store(tmp_path / "store", _two_half_dosage(), "zstd")
    with DosageStore.open(tmp_path / "store") as store:
        rows = np.arange(0, store.n_variants, 3, dtype=np.int64)
        model = ScoringModel(
            store_rows=rows, signed_means=np.zeros(rows.shape[0]), signed_scales=np.ones(rows.shape[0]), coefficients=np.full(rows.shape[0], 0.01),
            posterior_draws=normal_law(np.zeros(rows.shape[0]), np.ones(rows.shape[0]), 2), alpha=np.zeros(1), trait_type=TraitType.QUANTITATIVE, predictive_intercept_shift=0.0, genetic_variance=0.0,
            covariate_draws=np.zeros((1, 2)), covariate_spread=np.zeros((1, 1)),
        )
        plan = ScoringPlan.from_models([model])
        budget = cpu_budget(1 << 24)
        with memory_scope(budget) as broker:
            reference = score_genetic(store, plan, budget)
            assert broker.held(HOST) == 0 and broker.peak(HOST) > 0
            with pytest.raises(MemoryError):
                broker.reserve(HOST, (1 << 24) - store.n_samples, "most of the budget")
                score_genetic(store, plan, budget)
        signed = store.read_codes(0, store.n_variants)[rows].astype(np.float64) - 127.0
        np.testing.assert_allclose(reference.means[:, 0], signed.T @ model.coefficients, rtol=1e-12, atol=1e-12)


_CHILD = r"""
import resource, sys
from pathlib import Path
import numpy as np
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import TraitType
from sv_pgs.fast_scoring import ScoringPlan, score_genetic
from sv_pgs.fit_memory import PROCESS_BYTES
from sv_pgs.model_acceptance import failures
from sv_pgs.stage2_wiring import fit_models
from tests.stores import SAMPLES, trait_store, write_store

root, cap = Path(sys.argv[1]), int(sys.argv[2])
store, covariate, targets, _genetic = trait_store(root / "store", 7)
budget = ComputeBudget("cpu", (), (), (), PROCESS_BYTES + (1 << 30), 1)


def run(work, budget):
    work.mkdir()
    fitted = fit_models(
        store=store, store_columns=np.arange(SAMPLES), covariates=np.column_stack([np.ones(SAMPLES), covariate]),
        covariate_columns=np.ones((1, 2), dtype=bool), targets=targets[:, None], training=np.ones((SAMPLES, 1), dtype=bool),
        trait_types=[TraitType.QUANTITATIVE], log_variance_offset=None, budget=budget, work_dir=work, seed=3, draw_count=8,
    )
    failed, = failures(fitted.certificate.refusals, 1)
    return failed, None if failed else score_genetic(store, ScoringPlan.from_models(fitted.scoring), budget)


_failed, free = run(root / "warm", budget)  # every kernel compiled and every library loaded before the cap
with open("/proc/self/status") as status:
    held = next(int(line.split()[1]) * 1024 for line in status if line.startswith("VmSize:"))
soft, hard = resource.getrlimit(resource.RLIMIT_AS)
resource.setrlimit(resource.RLIMIT_AS, (held + cap, hard))
try:
    failed, scores = run(root / "capped", budget)
except MemoryError:
    print("memory-error")
    raise SystemExit(0)
if failed:
    print("trait-failed", failed)
    raise SystemExit(0)
assert np.all(np.isfinite(scores.means))
assert np.array_equal(scores.means, free.means), "another fit under the cap"
print("fitted-and-scored", held)
"""


def _capped_fit(tmp_path: Path, cap: int) -> str:
    environment = dict(os.environ)
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", MALLOC_ARENA_MAX="1")
    environment["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), environment.get("PYTHONPATH", "")])
    completed = subprocess.run([sys.executable, "-c", _CHILD, str(tmp_path), str(cap)], env=environment, capture_output=True, text=True)
    assert completed.returncode == 0, f"the capped fit ended with status {completed.returncode}:\n{completed.stderr[-4000:]}"
    return completed.stdout


def test_a_streamed_fit_and_its_scoring_stay_under_an_address_space_cap_of_their_budget(tmp_path: Path):
    """``ulimit -v`` in effect: the child's address space may grow by what the fit's budget has beside a process, beyond what it holds after an
    identical warm-up fit, and the kernel refuses any mapping past that. The capped fit completes and scores."""
    assert "fitted-and-scored" in _capped_fit(tmp_path, 1 << 30)


def test_a_budget_the_fit_hardly_runs_in_kills_nothing_and_changes_no_fit(tmp_path: Path):
    """Under a cap of a few megabytes the machine decides, by the threads it still has to start: the fit is the one without a cap, or the trait is
    failed for want of memory (the planners' or the allocator's MemoryError), or, where the shared passes have no room, the call ends in one.
    It never dies, and no other fit comes out."""
    ended = _capped_fit(tmp_path, 1 << 22)
    assert "fitted-and-scored" in ended or "trait-failed" in ended or "memory-error" in ended


def test_work_over_a_pool_whose_thread_has_no_room_is_a_memory_error(monkeypatch):
    with ThreadPoolExecutor(2) as pool:
        assert each(pool, pow, [2, 3], [3, 2]) == [8, 9]

    def refused(_thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", refused)
    with ThreadPoolExecutor(2) as pool, pytest.raises(MemoryError, match="thread"):
        each(pool, pow, [2, 3], [3, 2])
