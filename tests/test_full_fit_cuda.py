"""Small whole fits on CUDA devices give the host's scores: a yes/no trait's within its tolerance, measured traits' but for chance."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from sv_pgs import memory_broker, stage2_wiring
from sv_pgs.code_arrays import write_column
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import VARIANT_CLASS_LEGEND, DosageStore, variant_column_directory
from sv_pgs.fast_scoring import ScoringPlan, score_genetic
from sv_pgs.fit_model import DRAW_COUNT
from sv_pgs.wide_sweeps import CardCodes
from tests.budgets import cards_pay_at_any_size, cpu_budget, detected_cards
from tests.stores import SAMPLES, TRAINING, trait_store

pytestmark = pytest.mark.cuda


DRAWS = 256
LEFT = 0.5 / DRAWS  # nats that a fit may still have to gain when it ends


def _scores(store, covariates, targets, budget, work_dir: Path, trait_types=(TraitType.QUANTITATIVE, TraitType.BINARY), draws: int = DRAWS, covariate_columns=None):
    """Everybody's scores. Who has no target counts for no fit of that trait, and the people after the first ``TRAINING`` are held out from all."""
    if covariate_columns is None:
        covariate_columns = np.ones((len(trait_types), covariates.shape[1]), dtype=bool)
    training = np.isfinite(targets)
    training[TRAINING:] = False
    fitted = stage2_wiring.fit_models(
        store=store, store_columns=np.arange(SAMPLES), covariates=covariates, covariate_columns=covariate_columns, targets=targets,
        training=training, trait_types=trait_types, log_variance_offset=None, budget=budget, work_dir=work_dir,
        seed=1, draw_count=draws,
    )
    return score_genetic(store, ScoringPlan.from_models(fitted.scoring), cpu_budget())


@pytest.mark.slow
def test_traits_side_by_side_with_just_their_room_on_a_card_are_each_the_trait_they_are_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three yes/no traits, each by itself, and then together on a card with no more memory than was counted for three."""
    for module in (memory_broker, stage2_wiring):
        monkeypatch.setattr(module, "DEVICE_PIECE_BYTES", 1 << 24)  # so that what is counted decides, not the piece
    places, counted = stage2_wiring.fit_places, []
    monkeypatch.setattr(stage2_wiring, "fit_places", lambda memories, *others: counted.append(memories) or places(memories, *others))
    store, covariate, _quantitative, genetic = trait_store(tmp_path / "store", 7)
    odds = 0.3 * covariate + 2.0 * genetic
    traits = np.column_stack([np.random.default_rng(seed).random(SAMPLES) < expit(odds - rarer) for seed, rarer in ((8, 0.0), (9, 1.0), (10, 2.0))])
    covariates, budget = np.column_stack([np.ones(SAMPLES), covariate]), detected_cards(1)
    alone = [_scores(store, covariates, traits[:, [trait]], budget, tmp_path / f"alone{trait}", (TraitType.BINARY,), 16) for trait in range(3)]
    _host, card = counted[-1]
    # A piece more, since what is there before the count isn't the same to the byte in every fit.
    tight = replace(budget, device_bytes=(budget.device_bytes[0] - card.share + 3 * (card.turn + 2 * max(card.piece, card.model)) + card.piece,))
    loaded, load = [], CardCodes._loaded
    monkeypatch.setattr(CardCodes, "_loaded", lambda codes, source: loaded.append(id(codes)) or load(codes, source))
    capsys.readouterr()
    together = _scores(store, covariates, traits, tight, tmp_path / "together", (TraitType.BINARY,) * 3, 16)
    assert len(loaded) == 1
    log = capsys.readouterr().err
    assert "3 models to fit, 3 side by side, 1 orders of a mode search and 3 curvatures at a time" in log and "out of memory" not in log and "no room" not in log
    # Rounding alone moved the scores of such fits by up to 1.6e-4 posterior standard deviations.
    for trait, own in enumerate(alone):
        assert np.max(np.abs(together.means[:, trait] - own.means[:, 0]) / np.sqrt(own.variances[:, 0])) < 1e-3
        np.testing.assert_allclose(together.variances[:, trait], own.variances[:, 0], rtol=1e-3)


@pytest.mark.slow
def test_traits_with_their_own_people_and_covariates_are_each_on_a_card_the_trait_they_are_alone(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Two yes/no traits, each with a covariate that moves it strongly and that the other isn't adjusted for, and with people the other doesn't count. Nobody who counts for the
    second carries a record of the class between the two others, so its own classes have other numbers."""
    store, covariate, _quantitative, genetic = trait_store(tmp_path / "store", 7)
    codes = store.read_codes(0, store.n_variants)
    carried = codes != np.array([[np.bincount(record).argmax()] for record in codes])
    rare = np.argsort(np.where(carried.any(axis=1), carried.sum(axis=1), SAMPLES), kind="stable")[:3]
    classes = np.where(np.arange(store.n_variants) % 4 == 0, 2, 0).astype(np.uint8)
    classes[rare] = 1
    for chromosome, own in zip(("chr21", "chr22"), np.split(classes, [180])):
        write_column(variant_column_directory(tmp_path / "store", chromosome, "variant_class"), own, {"legend": VARIANT_CLASS_LEGEND})
    store = DosageStore.open(tmp_path / "store")
    generator = np.random.default_rng(11)
    covariates = np.column_stack([np.ones(SAMPLES), covariate, generator.standard_normal(SAMPLES)])
    own = np.array([[True, True, False], [True, False, True]])
    odds = 1.5 * covariates[:, 1:] + 2.0 * genetic[:, None] - [0.0, 1.0]
    traits = (generator.random(odds.shape) < expit(odds)).astype(np.float64)
    traits[:TRAINING][generator.random((TRAINING, 2)) > [0.9, 0.7]] = np.nan
    traits[:TRAINING, 1][carried[rare][:, :TRAINING].any(axis=0)] = np.nan
    kinds, card = (TraitType.BINARY,) * 2, detected_cards(1)
    capsys.readouterr()
    together = _scores(store, covariates, traits, card, tmp_path / "together", kinds, covariate_columns=own)
    log = capsys.readouterr().err
    assert "2 models to fit, 2 side by side" in log and "2 models on 2 sets of people and covariates" in log
    for trait in range(2):
        alone, host = (
            _scores(store, covariates, traits[:, [trait]], budget, tmp_path / f"{name}{trait}", (TraitType.BINARY,), covariate_columns=own[[trait]])
            for name, budget in (("alone", card), ("host", cpu_budget()))
        )
        # The host stops elsewhere within its tolerance, as in the next test, where the bound is derived.
        for other, near, near_variance in ((alone, 1e-3, 1e-3), (host, 2.0 * np.sqrt(2.0 * LEFT), 4.0 * np.sqrt(LEFT))):
            assert np.max(np.abs(together.means[:, trait] - other.means[:, 0]) / np.sqrt(other.variances[:, 0])) < near
            np.testing.assert_allclose(together.variances[:, trait], other.variances[:, 0], rtol=near_variance)


@pytest.mark.slow
@pytest.mark.parametrize("devices", [1, pytest.param(2, marks=pytest.mark.cuda(2))])
def test_a_fit_on_cuda_devices_gives_the_host_s_scores(tmp_path: Path, capsys: pytest.CaptureFixture[str], devices: int) -> None:
    """The host sweeps in pieces, one card in some pieces at once and two in panels: three ways to the same optimum, and each fit stops where its tolerance
    lets it."""
    store, covariate, _quantitative, genetic = trait_store(tmp_path / "store", 7)
    binary = np.random.default_rng(8).random(SAMPLES) < expit(0.3 * covariate + 2.0 * genetic)
    problem = store, np.column_stack([np.ones(SAMPLES), covariate]), binary[:, None].astype(np.float64)
    host = _scores(*problem, cpu_budget(), tmp_path / "host", (TraitType.BINARY,))
    capsys.readouterr()
    device = _scores(*problem, detected_cards(devices), tmp_path / "device", (TraitType.BINARY,))
    log = capsys.readouterr().err
    assert f"run on CUDA devices {', '.join(map(str, range(devices)))}\n" in log
    # The codes fit in the devices' memory, so no pass after the first may read the store.
    assert "resident genotype codes are held on every device" in log and "uploaded_read" not in log and "evicted" not in log
    assert np.all(host.means.std(axis=0) > 0.0)
    # A difference counts against what the fit itself leaves open: the posterior standard deviation of a person's score.
    # Each fit ends with at most g = LEFT nats to gain. That is half its squared distance to the optimum in posterior deviations, so no
    # score is further than 1 / sqrt(draws) from there, and about a quarter of the square of a variance's relative error. Two fits can be twice
    # as far from each other. Panels and one card's way were 0.0086 deviations apart on one processor, and 0.023 of a variance.
    assert np.max(np.abs(device.means - host.means) / np.sqrt(host.variances)) < 2.0 * np.sqrt(2.0 * LEFT)
    np.testing.assert_allclose(device.variances, host.variances, rtol=4.0 * np.sqrt(LEFT))


@pytest.mark.slow
@pytest.mark.parametrize("devices", [1, pytest.param(2, marks=pytest.mark.cuda(2))])
def test_measured_traits_that_learn_together_on_cuda_devices_have_the_host_s_scores_but_for_chance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], devices: int,
) -> None:
    """Some people lack the second trait. The chains on a card are others than the host's. If one in four of the 256 states that count tells something new, a score's mean is an eighth of its posterior
    deviation off by chance, on either side, and two of them .18 from each other."""
    cards_pay_at_any_size(monkeypatch)
    store, covariate, measured, genetic = trait_store(tmp_path / "store", 7)
    generator = np.random.default_rng(9)
    lacked = np.where(generator.random(SAMPLES) < 0.05, np.nan, 0.6 * genetic + 0.8 * generator.standard_normal(SAMPLES))
    problem = store, np.column_stack([np.ones(SAMPLES), covariate]), np.column_stack([measured, lacked])
    host = _scores(*problem, cpu_budget(), tmp_path / "host", (TraitType.QUANTITATIVE,) * 2, DRAW_COUNT)
    capsys.readouterr()
    device = _scores(*problem, detected_cards(devices), tmp_path / "device", (TraitType.QUANTITATIVE,) * 2, DRAW_COUNT)
    assert "2 models to fit, 2 side by side" in capsys.readouterr().err
    apart = (device.means - host.means) / np.sqrt(host.variances)
    apart, wider = np.sqrt(np.mean(np.square(apart), axis=0)), device.variances.mean(axis=0) / host.variances.mean(axis=0)
    with capsys.disabled():
        print(f"\n{devices} device(s): scores {apart} posterior deviations from the host's, their variances {wider} of the host's")
    assert np.all(apart < 0.25) and np.all(np.abs(wider - 1.0) < 0.25)
