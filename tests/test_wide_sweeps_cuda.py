"""The fit's sweeps over wide blocks on a card (``wide_sweeps``): a solve ends where the host's does, and a model's sweeps depend neither on who
joins nor on where the genotypes wait."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs import full_data_fit, wide_sweeps
from sv_pgs.card_genotypes import CardGenotypes
from sv_pgs.device_sweep import MOMENTS
from sv_pgs.dual_solve import one_read
from sv_pgs.memory_broker import device_pool, memory_scope
from sv_pgs.packed_genotypes import PackedGenotypes
from sv_pgs.wide_sweeps import WideSweeps
from tests.stores import TRAINING
from tests.test_sweep_models_cuda import _cuda_budget, _store_oracles

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("beside", (1, 3))
def test_a_solve_ends_at_the_host_s_fixed_point(beside: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(full_data_fit, "PanelSweeps", None)  # nothing goes in panels on the card
    monkeypatch.setattr(wide_sweeps, "_PEOPLE_A_BLOCK", TRAINING // beside)
    budget = _cuda_budget(1)
    with memory_scope(budget):
        oracle_of, starts = _store_oracles(tmp_path, budget)
        device = oracle_of("cuda")
        device.draw_count = 1 << 14  # a solve ends within 3e-5 nats of its optimum
        assert all(point is not None for point in device(list(starts)))
        assert max(len(group.blocks) for group in device._codes._sweeps.genotypes.groups) == beside
        monkeypatch.undo()
        host = oracle_of("host")
        host.draw_count = device.draw_count
        assert all(point is not None for point in host(list(starts)))
    assert "residual_check" in capsys.readouterr().err
    # Two states this close to one optimum are at most sqrt(8 x 3e-5) = .016 posterior standard deviations apart, all effects together.
    apart = np.sqrt(np.sum((device.mean - host.mean) ** 2 / host.variance, axis=0))
    assert np.all(apart < 0.02), apart
    np.testing.assert_allclose(device.elbo, host.elbo, atol=1e-3)
    # A noise that is off by the part d of itself costs (n - k) d^2 / 4 nats, and either solve may leave .5 / draw_count of them.
    np.testing.assert_allclose(device.noise, host.noise, rtol=4.0 * np.sqrt(0.5 / host.draw_count / host.residual_dimension.min()))
    for name in ("variance", "fourth"):
        np.testing.assert_allclose(getattr(device, name), getattr(host, name), rtol=0.05, err_msg=name)


def test_a_model_s_sweeps_are_the_same_whoever_joins_or_leaves(tmp_path: Path) -> None:
    budget = _cuda_budget(1)
    with memory_scope(budget):
        oracle_of, starts = _store_oracles(tmp_path, budget)
        alone, one, other = (oracle_of("cuda") for _oracle in range(3))
        source, own, their = alone.gaussian.source, {0: starts[0]}, {1: starts[1]}
        expected = [source.together(full_data_fit._sweep_each, (alone, own)) for _sweep in range(4)]
        found = [source.together(full_data_fit._sweep_each, (one, own))]
        for _sweep in range(2):
            found.append(one_read(source, [(full_data_fit._sweep_each, [(other, their), (one, own)])])[0][1])
        found.append(source.together(full_data_fit._sweep_each, (one, own)))
        assert isinstance(one._swept.sweeps, WideSweeps) and one._swept.sweeps.model_count == 1 and other._swept.sweeps.model_count == 2
        for wanted, got in zip(expected, found, strict=True):
            for values, others in zip(wanted, got, strict=True):
                np.testing.assert_allclose(others, values, rtol=1e-5)
        for oracle in (alone, one):
            oracle._fetch_moments()
        for name in MOMENTS:
            np.testing.assert_allclose(getattr(one, name)[:, 0], getattr(alone, name)[:, 0], rtol=1e-4, atol=1e-5 * np.abs(getattr(alone, name)[:, 0]).max(), err_msg=name)


def test_models_in_different_orders_share_the_genotypes_and_a_sweep(tmp_path: Path) -> None:
    budget = _cuda_budget(1)
    with memory_scope(budget):
        oracle_of, starts = _store_oracles(tmp_path, budget)
        orders = [oracle_of("cuda", order) for order in (None, 1, 2)]
        source, requests = orders[0].gaussian.source, {0: starts[0]}
        assert len({oracle.visits for oracle in orders}) == 3 and len({id(oracle.card_codes(source)) for oracle in orders}) == 1
        alone = []
        for order in (None, 1, 2):
            oracle = oracle_of("cuda", order)
            alone.append([source.together(full_data_fit._sweep_each, (oracle, requests)) for _sweep in range(2)][-1])
        for _sweep in range(2):
            beside = one_read(source, [(full_data_fit._sweep_each, [(oracle, requests) for oracle in orders])])[0]
        assert len({id(oracle._swept.sweeps) for oracle in orders}) == 1
        for wanted, got in zip(alone, beside, strict=True):
            for values, others in zip(wanted, got, strict=True):
                np.testing.assert_allclose(others, values, rtol=1e-5)
        assert alone[0][0] != alone[1][0] != alone[2][0]


def test_sweeps_are_the_same_with_genotypes_that_the_ledger_sends_away(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    budget = _cuda_budget(1)
    with memory_scope(budget) as broker:
        oracle_of, starts = _store_oracles(tmp_path, budget)
        oracle, requests = oracle_of("cuda"), {0: starts[0], 1: starts[1]}
        source = oracle.gaussian.source
        here = [source.together(full_data_fit._sweep_each, (oracle, requests)) for _sweep in range(2)]
        packed = source.source.packed
        assert packed.held == packed.nbytes
        oracle._fetch_moments()
        other = oracle_of("cuda")
        assert other.card_codes(source) is oracle.card_codes(source)
        with monkeypatch.context() as patched:
            patched.setattr(PackedGenotypes, "_stays", lambda _packed, _piece: False)
            broker.evict_idle(device_pool(budget.device_ids[0]))
            assert packed.held == 0
            there = [source.together(full_data_fit._sweep_each, (other, requests)) for _sweep in range(2)]
            assert packed.held == 0
        for wanted, got in zip(here, there, strict=True):
            for values, others in zip(wanted, got, strict=True):
                np.testing.assert_array_equal(others, values)
        source.together(full_data_fit._sweep_each, (other, requests))
        assert packed.held > 0  # what comes again stays again


@pytest.mark.parametrize("fault", ["products", "laws", "residual"])
def test_a_wrong_card_is_noticed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    """A percent more in the products with the genotypes, in the laws' variances or in one person's residual ends the work with what is wrong."""
    budget = _cuda_budget(1)
    with memory_scope(budget):
        oracle_of, starts = _store_oracles(tmp_path, budget)
        oracle, requests = oracle_of("cuda"), {0: starts[0], 1: starts[1]}
        if fault == "products":
            back = CardGenotypes.back

            def wrong(self, block, state, products, parts=2):
                back(self, block, state, products, parts)
                products *= 1.01

            monkeypatch.setattr(CardGenotypes, "back", wrong)
            with pytest.raises(RuntimeError, match="products with the genotypes of block 0"):
                oracle._sweeps(requests)
            return
        oracle._sweeps(requests)
        sweeps = oracle._swept.sweeps
        if fault == "laws":
            sweeps._laws.variance *= 1.01
        else:
            sweeps._residuals[1] *= 1.01
        with pytest.raises(RuntimeError, match={"laws": "variances that are not those of their laws", "residual": "model 1: .* residual that is not that"}[fault]):
            oracle._fetch_moments()
