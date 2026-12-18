"""The learner that reads the genotypes (``benchmarks/averages/learn_on_genotypes.py``), on a made-up store."""
from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.stats import norm

from benchmarks.averages import learn_on_genotypes
from benchmarks.judge import beyond
from sv_pgs import effect_law, law_learning
from sv_pgs.dosage_store import DosageStore
from sv_pgs.law_learning import PASSES, Starts, averaged, learn, one_read
from sv_pgs.posterior_chains import CHAINS
from sv_pgs.side_by_side import side_by_side
from sv_pgs.visits import SUMS
from tests.stores import SAMPLES, TRAINING, trait_store
from tests.test_fit_journal import _bits, stopped_at_every_save

ACTING = 15
"""How many records act in ``trait_store``'s trait."""


@pytest.fixture(scope="module")
def cohort(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("cohort")
    store, covariate, target, genetic = trait_store(folder / "store", 5)
    count = store.n_variants
    spread = np.concatenate([store.read_codes(0, count)]).astype(np.float64).std(axis=1) / 127.0
    store.close()
    np.savez(folder / "people.npz", training=np.arange(SAMPLES) < TRAINING, covariates=covariate[:, None])
    # Three people in ten have the disease, those with the largest values. An effect of 1 on the value moves the chance of it by the density of the value there.
    ill = target > np.quantile(target, 0.7)
    np.savez(folder / "traits.npz", made_up=target, genetic_made_up=genetic, ill=ill.astype(np.float64), genetic_ill=genetic, slope_ill=norm.pdf(norm.isf(0.3)) / target.std())
    np.savez(folder / "records.npz", kind=np.random.default_rng(6).integers(0, 7, count), sv_length=np.full(count, 60))
    (folder / "laws").mkdir()
    share = ACTING / count
    np.savez(
        folder / "laws" / "made_up.true.npz", unit="liability", share=np.array([[1.0 - share, share]]), kind=np.zeros(count, dtype=np.int64), variance=np.array([0.0, 1.0]),
        scale=np.full(count, 0.5 / (ACTING * np.square(spread).mean())),
    )
    shutil.copy(folder / "laws" / "made_up.true.npz", folder / "laws" / "ill.true.npz")
    return folder


@pytest.mark.parametrize("trait", ["made_up", "ill"])
def test_two_starts_learn_a_law_that_predicts_as_the_true_one(cohort: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], trait: str) -> None:
    learn_on_genotypes.main([str(cohort), str(cohort / "store"), str(tmp_path), trait, "--rounds", "25/2", "--truth"])
    found = [json.loads(line.split(maxsplit=3)[3]) for line in capsys.readouterr().out.splitlines() if line.startswith("LEARNED")]
    assert len(found) == 2 and all((tmp_path / f"{trait}.{name}.npz").exists() for name in ("few", "many"))
    for name, own in zip(("few", "many"), found):
        by_round = np.load(tmp_path / f"{trait}.{name}.npz")["by_round"]
        assert len(by_round) == own["rounds"] and np.allclose(by_round[own["way"][1]["round"] + 1, :4], own["way"][1]["numbers"], atol=0.01), own
        assert own["with the true law"]["r2"] > (0.5 if trait == "made_up" else 0.3), own
        for reached in (own, own["from the last rounds"]):
            assert abs(reached["r2"] - own["with the true law"]["r2"]) < 0.1, own
            assert 0.0 < reached["varies"] < 1.0, own
        assert abs(own["way"][-1]["noise"] - (0.5 if trait == "made_up" else 1.0)) < 0.15, own
        # Nobody's log odds go where no chance is left to tell apart: a chain that runs away gets there.
        assert all(at["farthest"] is None if trait == "made_up" else 0.0 < at["farthest"] < 20.0 for at in own["way"]), own
    with DosageStore.open(cohort / "store") as store:
        codes, people = store.read_codes(0, store.n_variants).astype(np.float64), np.load(cohort / "people.npz")
    outside = ~people["training"]
    genetic = beyond(people["covariates"][outside], np.load(cohort / "traits.npz")["genetic_made_up"][outside])
    # Both starts' chains are in the means under the true law, and each start's r2 is that of its own.
    for name, r2, bar in (("few", found[0]["r2"], 1e-3), ("many", found[1]["r2"], 1e-3), ("true", found[0]["with the true law"]["r2"], 0.03)):
        score = beyond(people["covariates"][outside], np.load(tmp_path / "means" / f"{trait}.{name}.npz")["mean"] @ codes[:, outside])
        assert abs(np.corrcoef(score, genetic)[0, 1] ** 2 - r2) < bar, name


@pytest.mark.parametrize("trait", ["made_up", "ill"])
def test_a_law_learned_after_another_is_the_one_learned_alone(cohort: Path, tmp_path: Path, trait: str) -> None:
    def learned(out: Path, *first: str) -> None:
        learn_on_genotypes.main([str(cohort), str(cohort / "store"), str(out), trait, "--rounds", "8/2", "--burn", "1", "--kept", "1", "--first", *first])

    learned(tmp_path / "both", "1/4", "1/6", "96")
    learned(tmp_path / "alone", "96")
    for name in ("few", "many"):
        for file, what in ((f"{trait}.{name}.npz", "by_round"), (f"means/{trait}.{name}.npz", "mean")):
            np.testing.assert_array_equal(np.load(tmp_path / "both" / "first-96-65" / file)[what], np.load(tmp_path / "alone" / file)[what])
        parts = [np.load(tmp_path / "both" / folder / f"{trait}.{name}.npz")["by_round"] for folder in ("first-1-4", "first-1-6")]
        assert [len(rounds) for rounds in parts] == [8 + 4, 8 + 6]  # with the first piece and then with all


def test_an_error_on_the_way_is_not_taken_for_a_trait_without_a_fit(cohort: Path) -> None:
    def fails(_engine: learn_on_genotypes.Engine) -> None:
        raise FloatingPointError("on the way")

    with learn_on_genotypes.opened(cohort, cohort / "store", "made_up") as problem, pytest.raises(FloatingPointError, match="on the way"):
        learn_on_genotypes.on_genotypes(problem, 1, fails)


def test_a_trait_starts_beside_others_as_it_does_alone(cohort: Path) -> None:
    found = []
    with learn_on_genotypes.opened(cohort, cohort / "store", "made_up") as problem:
        traits = np.stack([problem.values, problem.values[::-1]])
        for values in (traits, traits[:1], traits[1:]):
            learn_on_genotypes.on_genotypes(problem, 1, lambda engine: found.append((engine.levels, engine.noises)), values)
    for together, first, second in zip(*found, strict=True):
        assert together.shape == (2,) and together[0] != together[1]
        np.testing.assert_allclose(together, np.concatenate([first, second]), rtol=1e-6)


def test_the_slopes_and_means_of_a_piece_are_those_of_sums_by_record(cohort: Path) -> None:
    done = []

    def work(engine: learn_on_genotypes.Engine) -> None:
        _design, columns, base = learn_on_genotypes.columns_of(problem, engine, [])
        starts, beside = (Starts(engine.trait, columns, base, 2, 4, 10, 3) for _own in range(2))
        moved, parts = range(0, len(engine.stretches), 2), effect_law.pieces_of(len(engine.stretches))
        for own in (starts, beside):
            own.hold_at([effect_law.start(name, engine.levels[0], columns.shape[1]) for name in ("few", "wide")])
        starts.read(moved, keep=True)
        engine.trait.gaussian.source.together(one_read, (beside.moving, np.repeat(beside.noise, 4), moved, None))
        assert "sums" not in vars(starts.moving) and not starts.moving.visits.any()
        averages, slopes = beside.moving.averages().reshape(2, 2, -1, engine.rows.size), starts.slopes(moved, parts)
        for start in range(2):
            for place, rows in enumerate(engine.stretches[piece] for piece in moved):
                expected = averages[start][:, len(SUMS) :, rows]
                expected[:, 0] -= beside.moving.laws[start].acting[rows]
                np.testing.assert_array_equal(slopes[start][place], effect_law.slopes_of(expected, columns[rows], parts))
                np.testing.assert_array_equal(starts._total[start][:, rows], averages[start][:, SUMS.index("mean"), rows])
        done.append(True)

    with learn_on_genotypes.opened(cohort, cohort / "store", "made_up") as problem:
        learn_on_genotypes.on_genotypes(problem, 1, work)
    assert done


@pytest.mark.parametrize("trait", ["made_up", "ill"])
def test_a_record_that_is_not_the_traits_own_has_no_effect_and_nothing_said_of_it_counts(cohort: Path, trait: str) -> None:
    found = []

    def work(engine: learn_on_genotypes.Engine) -> None:
        _design, columns, base = learn_on_genotypes.columns_of(problem, engine, [])
        others = np.arange(engine.rows.size) % 3 == 1
        own = replace(engine.trait, own=engine.trait.own & ~others, left=np.where(others, 1.0, engine.trait.left))
        for unread, said in ((np.nan, 0.0), (50.0, 3.0)):
            noted = effect_law.OwnColumns(np.where(others, said, columns.frequency), np.where(others[:, None], said, columns.others))
            learnt = learn(own, noted, np.where(others, unread, base), seed=3, rounds=6, share=2)
            assert not learnt.means[:, :, others].any() and np.all(learnt.means[:, :, ~others].any(axis=(0, 1)))
            assert not learnt.chains.moving.effect[:, others].any()
            found.append((learnt.means, learnt.noise, np.array(learnt.verdict[3:]), *(law["numbers"] for law in learnt.laws)))

    with learn_on_genotypes.opened(cohort, cohort / "store", trait) as problem:
        learn_on_genotypes.on_genotypes(problem, 1, work)
    for first, second in zip(*found, strict=True):
        assert np.isfinite(first).all()
        np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(("trait", "first"), [("made_up", law_learning.FIRST), ("ill", law_learning.FIRST), ("made_up", 1), ("ill", 1)])
def test_a_learner_that_is_stopped_after_every_block_and_round_ends_as_one_that_never_was(cohort: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trait: str, first: int) -> None:
    """To the bit, also where more of the genome follows, and so do its chains where they go on with the last laws."""
    done, rounds = [], 12

    def work(engine: learn_on_genotypes.Engine) -> None:
        _design, columns, base = learn_on_genotypes.columns_of(problem, engine, [])

        def found() -> tuple:
            learnt = learn(engine.trait, columns, base, seed=3, rounds=rounds, share=2, first=first, later=4)
            laws = [{name: value for name, value in law.items() if name != "seconds"} for law in learnt.laws]
            learnt.chains.read(keep=True)
            return laws, learnt.means, learnt.noise, tuple(learnt.verdict), learnt.chains.means(), learnt.chains.noise

        expected = found()
        ended, stops = stopped_at_every_save(tmp_path, found, monkeypatch)
        # A read for the way to the first laws and one a round, a stop after each block that has pieces and after each read, and once more with all that they left.
        reads, blocks = rounds + 1, np.count_nonzero(engine.trait.pieces.of_block)
        assert blocks > 1 and _bits(ended) == _bits(expected) and (stops == reads * (blocks + 1) + 1 if first == law_learning.FIRST else stops > 2 * reads)
        done.append(True)

    with learn_on_genotypes.opened(cohort, cohort / "store", trait) as problem:
        learn_on_genotypes.on_genotypes(problem, 1, work)
    assert done


@pytest.mark.cuda
@pytest.mark.parametrize("trait", ["made_up", "ill"])
def test_a_card_learns_two_traits_at_once(cohort: Path, trait: str) -> None:
    found = {}
    with learn_on_genotypes.opened(cohort, cohort / "store", trait) as problem:

        def work(engine: learn_on_genotypes.Engine) -> None:
            _design, columns, base = learn_on_genotypes.columns_of(problem, engine, [])

            def fit(number: int, seat: Any) -> None:
                learnt = learn(engine.trait_of(number, seat), columns, base, seed=3, rounds=25, share=2)
                learnt.chains.hold_at([law["numbers"] for law in learnt.laws])
                held = averaged(learnt.chains, 2, 8)
                found[number] = learn_on_genotypes.judged(problem, engine, np.concatenate([held, learnt.means])), learnt.noise, learnt.chains.explained(), learnt.chains.copied(CHAINS, PASSES).states()

            side_by_side(engine.trait.gaussian.source, range(2), 2, fit)
            if trait == "ill":
                # What a chain's log odds have beside its effects is the covariates' alone, after three turns.
                codes = problem.store.read_codes(0, problem.store.n_variants)[engine.rows][:, problem.training].astype(np.float64)
                own, (_reached, _noise, odds, effects) = np.column_stack([np.ones(engine.people), problem.covariates[problem.training]]), found[0]
                left = (odds - effects[:: CHAINS // len(odds)].astype(np.float64) @ (codes / engine.scales[:, None])).T
                assert np.abs(left - own @ np.linalg.lstsq(own, left, rcond=None)[0]).max() < 1e-3

        learn_on_genotypes.on_genotypes(problem, 1, work, np.stack([problem.values, problem.values[::-1]]), on_card=True)
    reached, noise, *_rest = found[0]
    assert all(own["r2"] > (0.4 if trait == "made_up" else 0.2) for own in reached), reached  # as the processors' test above asks: at most .1 below more than .5, or .3
    assert np.all(np.abs(noise - (0.5 if trait == "made_up" else 1.0)) < 0.15), noise
