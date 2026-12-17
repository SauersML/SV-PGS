"""The fit's sweeps over wide blocks on a card (``wide_sweeps``): a solve ends where the host's does, and a model's sweeps depend neither on who
joins nor on where the genotypes wait."""
from __future__ import annotations

import itertools
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import full_data_fit, wide_sweeps
from sv_pgs.card_genotypes import CardGenotypes
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.device_sweep import MOMENTS, CudaPanelKernels
from sv_pgs.dual_solve import DualModels, column_squares, one_read
from sv_pgs.linked_effects import linked_effects
from sv_pgs.memory_broker import device_pool, memory_scope
from sv_pgs.packed_genotypes import PackedGenotypes
from sv_pgs.piece_sweeps import Pieces
from sv_pgs.side_by_side import side_by_side
from sv_pgs.tie_members import MemberSplit
from sv_pgs.wide_sweeps import CardCodes, WideSweeps, card_back_and_there, card_columns, card_spreads, card_squares, entering
from tests.packed import packed_genotypes
from tests.stores import DRAWS, TRAINING
from tests.test_piece_sweeps import EFFECT, two_copies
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
    np.testing.assert_allclose(device.variance, host.variance, rtol=0.05)


def test_a_solve_on_the_card_ends_only_where_a_look_beyond_finds_nothing_more(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    looked, found, budget = WideSweeps.onward, [], _cuda_budget(1)
    monkeypatch.setattr(WideSweeps, "onward", lambda sweeps, *asked: (found.append(looked(sweeps, *asked)), found[-1])[1])
    with memory_scope(budget):
        oracle_of, starts = _store_oracles(tmp_path, budget)
        assert None not in oracle_of("cuda")(list(starts))
    assert sum(rise <= 0.5 / DRAWS for rise in found) == len(starts), "each trait's solve ends with one look that finds nothing"


@pytest.mark.parametrize("wide", [1_000.0, 0.1])
def test_a_look_leaves_the_place_where_two_copies_share_an_effect_on_the_card(wide: float) -> None:
    """The host's case (tests/test_piece_sweeps.py), to single precision's digits."""
    import cupy

    codes, means, scales, left, half, log_density, grid = two_copies(wide)
    (records, samples), pieces, noise = codes.shape, Pieces([np.arange(2)]), np.array([float(codes.shape[1])])

    def blocks():
        yield 0, records, CodeBlockTile(codes, means, scales, cupy, 1 << 24)

    source = SimpleNamespace(source=SimpleNamespace(packed=packed_genotypes(cupy, codes), means=means, scales=scales), blocks=blocks)
    card = CardCodes(cupy, pieces, np.arange(records), np.ones(records), samples)
    part = entering(
        card, pieces.turns, card.covariates(np.ones((samples, 1))), weights=np.ones((1, samples)), residuals=left[None],
        squares=np.full((records, 1), float(samples)), log_scale=np.zeros((records, 1)),
        mean=np.full((records, 1), half), noise=noise, log_density=log_density, grid=grid,
    )
    sweeps, kernels = WideSweeps(card, np.zeros(records, dtype=np.int64), [part]), CudaPanelKernels(cupy, grid.shape[-1])

    def sweep() -> float:
        (square,), (totals,), _rounding = sweeps.sweep(source, noise)
        return float(square + totals[1]) / (2.0 * samples) + float(totals[0])

    first, second = sweep(), sweep()
    assert abs(first - second) < 1e-4  # by its gains a solve would end here
    before, residual = sweeps.moments(kernels)[0]["mean"], sweeps.residuals()
    fell = sweeps.onward(0, 1.0 / 128.0)
    (after, totals), (carried,) = sweeps.moments(kernels), sweeps.residuals()
    if wide < 1.0:
        assert fell == 0.0 and np.array_equal(after["mean"], before) and np.array_equal(carried, residual[0])
        return
    now = float(carried @ carried + totals[0, 1]) / (2.0 * samples) + float(totals[0, 0])
    assert fell > 1.0 / 128.0 and now == pytest.approx(second - fell, abs=1e-4)
    exact = left - (codes[0] - means[0]) / scales[0] * float(np.sum(after["mean"][:, 0] - half))
    np.testing.assert_allclose(carried, exact, atol=1e-5 * EFFECT)  # r is that of the means
    assert sweep() <= now + 1e-4
    for _sweep in range(20):
        last = sweep()
    assert last < second - 1.0 and np.ptp(sweeps.moments(kernels)[0]["mean"][:, 0]) > 0.9 * EFFECT


def test_a_yes_no_trait_s_squares_and_predictor_variances_are_the_host_s(tmp_path: Path) -> None:
    """At any weights, for two traits at once that adjust for other covariates, from the sweeps' own genotypes on the card in single precision."""
    budget, rng = _cuda_budget(1), np.random.default_rng(4)
    with memory_scope(budget):
        oracle_of, _starts = _store_oracles(tmp_path, budget)
        host, device = oracle_of("host").gaussian, oracle_of("cuda")
        source, codes = device.gaussian.source, device.card_codes(device.gaussian.source)
        weights = device.training * rng.uniform(0.02, 0.25, device.training.shape) * (rng.random(device.training.shape) > 0.1)
        count, traits = source.variant_count, weights.shape[1]
        variances, given, wanted = rng.gamma(0.1, 0.01, count), [], []
        for trait in range(traits):
            covariates = host.covariates[:, : 1 + trait]
            models, across = DualModels(weights[:, [trait]], np.zeros((count, 1)), covariates, np), np.empty((count, 1, 1 + trait))
            squares = column_squares(host.source, models, host.count, across)[:, 0]
            given.append((codes, codes.covariates(covariates), weights[:, trait], models.covariate_factor[0]))
            wanted.append((squares, across[:, 0], covariates @ models.covariate_factor[0]))
        assert traits == 2 == host.covariates.shape[1]
        of_card = one_read(source, [(card_squares, given)])[0]
        spreads = one_read(source, [(card_spreads, [(*own, variances, across) for own, (_squares, across, _basis) in zip(given, wanted)])])[0]
        for trait, ((found, regressions), (squares, across, basis)) in enumerate(zip(of_card, wanted, strict=True)):
            np.testing.assert_allclose(found, squares, rtol=1e-4)
            assert np.linalg.norm(regressions - across) <= 1e-2 * np.linalg.norm(across)
            rows = weights[:, trait] > 0.0
            plain, image, _mean = host.source.together(full_data_fit._variance_sums, (variances, across, np.zeros(count)))
            moment = np.eye(basis.shape[1]) + (across.T * variances) @ across
            exact = plain + np.sum((basis @ moment - 2.0 * image) * basis, axis=1)
            np.testing.assert_allclose(spreads[trait][rows], exact[rows], rtol=1e-3)
            assert not spreads[trait][~rows].any()


def test_the_linked_effects_go_by_the_card_s_own_correlations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A piece's are the host's, times its members' signs, also where the blocks stand in another order on the card; and none of them stay on the host."""
    monkeypatch.setattr(wide_sweeps, "_PEOPLE_A_BLOCK", TRAINING // 2)
    budget = _cuda_budget(1)
    with memory_scope(budget):
        oracle_of, _starts = _store_oracles(tmp_path, budget)
        host, device = oracle_of("host"), oracle_of("cuda")
        pieces, sign, found = device.pieces, device.sign, device._correlations
        assert pieces.key == host.pieces.key and device._codes._order != sorted(device._codes._order)
        for piece, (first, last) in enumerate(itertools.pairwise(pieces.bounds)):
            signs, beside = sign[pieces.members[first:last]].astype(np.float64), ~np.eye(last - first, dtype=bool)
            np.testing.assert_allclose(found(piece)[beside], (signs[:, None] * host._correlations(piece) * signs)[beside], rtol=0.0, atol=2.0)
        shares = np.random.default_rng(6).uniform(0.0, 0.95, sign.size)
        terms = [linked_effects(oracle._correlations, pieces, shares, oracle._spanned_parts(0), TRAINING - 2, None, 1e-6).term for oracle in (device, host)]
        assert terms[1] > 1.0 and terms[0] == pytest.approx(terms[1], rel=1e-3)
        assert list(device.gaussian.source.kept()) == [wide_sweeps.CardCodes]


def test_a_card_s_curvature_is_the_host_s_whatever_is_asked_beside_it(tmp_path: Path) -> None:
    """Of two traits, beside two requests without a solution: a record's negative precision undoes what the data say of it, or the columns aren't finite."""
    budget = _cuda_budget(1)
    with memory_scope(budget):
        oracle_of, starts = _store_oracles(tmp_path, budget)
        host, device = oracle_of("host"), oracle_of("cuda")
        assert all(point is not None for point in host(list(starts)))
        given = []
        assert device.card_codes(device.gaussian.source) is not None  # held before the fits share the source, as a fit's sweeps leave them
        for model in (0, 1):
            omega, tau, _live = host._sites(model)
            right = np.random.default_rng(model).standard_normal((omega.size, 6)) / np.sqrt(host.variance[:, [model]])
            given.append((right, MemberSplit(host.ties, tau), omega, float(host.noise[model]), model))
        right, split, omega, noise, _model = given[0]
        tau, record = host._sites(0)[1].copy(), int(np.flatnonzero(~host.ties.tied & np.isfinite(host._sites(0)[1]))[0])
        alone = host._inverse_form(np.eye(omega.size)[:, [record]], split, omega, noise, 0, (host.models, host.root), 1e-12)[0]
        tau[record] -= 1.0 / float(alone[0, 0])
        given += [(right, MemberSplit(host.ties, tau), omega, noise, 0), (np.where(np.arange(omega.size)[:, None] == record, np.nan, right), split, omega, noise, 0)]

        def forms(oracle, tolerance: float, requests: int) -> list[tuple[np.ndarray, float] | np.linalg.LinAlgError]:
            """Of the first ``requests`` side by side, each less what its members have by themselves."""
            found = {}

            def solve(number: int, seat) -> None:
                right, split, *rest = given[number]
                beside, beside.gaussian = copy(oracle), copy(oracle.gaussian)
                beside.gaussian.source = seat
                try:
                    form, error, answers = beside._inverse_form(right.copy(), split, *rest, (oracle.models, oracle.root), tolerance, answers=2)
                except np.linalg.LinAlgError as refused:
                    found[number] = refused
                else:
                    found[number] = form - split.conditional_form(right.copy()), error
                    np.testing.assert_allclose(right.T @ answers, form[:, 4:], atol=1e-2 * np.abs(np.diagonal(form)).max())

            side_by_side(oracle.gaussian.source, range(requests), requests, solve, requests)
            return [found[number] for number in range(requests)]

        *solved, undone, wrong = forms(device, 1e-4, 4)
        for (form, claimed), (expected, _error) in zip(solved, forms(host, 1e-12, 2), strict=True):
            size = np.linalg.cholesky(expected)
            off = np.linalg.norm(np.linalg.solve(size, np.linalg.solve(size, form - expected).T), 2)
            print("off", off, "claimed", claimed)
            assert 0.0 < claimed <= 1e-3 and off <= 1e-3, (off, claimed)
        assert isinstance(undone, np.linalg.LinAlgError) and "singular" in str(undone), undone
        assert isinstance(wrong, np.linalg.LinAlgError) and "not finite" in str(wrong), wrong


def test_the_card_s_products_over_the_people_are_the_dense_ones(tmp_path: Path) -> None:
    """Two requests in one pass, of different widths, covariates and metrics, one without strong records."""
    import cupy

    budget, rng = _cuda_budget(1), np.random.default_rng(5)
    with memory_scope(budget):
        oracle_of, _starts = _store_oracles(tmp_path, budget)
        host, device = oracle_of("host").gaussian, oracle_of("cuda")
        source, codes = device.gaussian.source, device.card_codes(device.gaussian.source)
        dense = host.source.together(full_data_fit._weighed_columns, (np.eye(source.variant_count), np.ones(source.variant_count), np.eye(source.variant_count), np.zeros(0, dtype=np.int64), np.zeros(0)))
        columns, passes, expected = [], [], ([], [])
        for width, strong, noise in ((5, np.array([3, 40]), 0.7), (2, np.zeros(0, dtype=np.int64), 1.0)):
            weights = device.training[:, 0] * rng.uniform(0.02, 0.25, codes.people)
            root = np.sqrt(weights)[:, None]
            covariates = host.covariates[:, : 1 + strong.size // 2]
            basis = np.linalg.qr(root * covariates)[0]
            design = root * dense
            design = (design - basis @ (basis.T @ design)) / np.sqrt(noise)
            right, turn, sizes = rng.standard_normal((source.variant_count, 7)), rng.standard_normal((7, width)), rng.uniform(1.0, 2.0, strong.size)
            levels, people = rng.gamma(0.3, 1.0, source.variant_count), rng.standard_normal((codes.people, width))
            people = np.where(root > 0.0, people - basis @ (basis.T @ people), 0.0)
            own = codes, codes.covariates(covariates), weights, noise
            columns.append((*own, right, levels, turn, strong, sizes))
            passes.append((*own, levels, cupy.asarray(people)))
            expected[0].append(np.hstack([design @ (levels[:, None] * right @ turn), design[:, strong] * sizes]))
            expected[1].append(design @ (levels[:, None] * (design.T @ people)))
        for work, requests, wanted in ((card_columns, columns, expected[0]), (card_back_and_there, passes, expected[1])):
            for found, own in zip(one_read(source, [(work, requests)])[0], wanted, strict=True):
                assert np.all(np.linalg.norm(found.get() - own, axis=0) <= 1e-5 * np.linalg.norm(own, axis=0))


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
            back = CardGenotypes._back

            def wrong(self, block, state, pieces, products, parts):
                back(self, block, state, pieces, products, parts)
                products *= 1.01

            monkeypatch.setattr(CardGenotypes, "_back", wrong)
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
