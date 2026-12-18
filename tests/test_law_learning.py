"""The learner in the package (``sv_pgs/law_learning.py``) for a trait that only some of a fit's people have: records that don't vary among these say nothing about its law."""
from __future__ import annotations

import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sv_pgs import effect_law, law_learning, product_statistics
from sv_pgs.dosage_store import DosageStore
from sv_pgs.dual_solve import DualGaussian, StreamedDualSource
from sv_pgs.full_data_fit import _FullDataMeanField, stage0_lattice
from sv_pgs.law_learning import CHAINS, NUMBERS, PASSES, STARTS, Learned, Starts, Trait, learn
from sv_pgs.memory_broker import memory_scope
from sv_pgs.piece_chains import SUMS, chains_bytes
from sv_pgs.scale_mixture import MomentStart, scale_mixture_prior
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from tests.budgets import cpu_budget
from tests.stage0_support import mosaic_codes
from tests.stores import BLOCK_CAP, DRAWS, SAMPLES, TRAINING, WORKSPACE_BYTES, all_codes, made_up_trait, write_store

OWN = {"chr19": 150, "chr20": 130}
"""The records that vary among the trait's people, by chromosome."""


class Made:
    """A trait of the first ``TRAINING`` people in a fit of everybody, as Stage 0 leaves it. ``foreign``: which of the fit's records only the other people carry."""

    def __init__(self, root: Path, where: str) -> None:
        generator = np.random.default_rng(7)
        milli = {name: np.rint(mosaic_codes(generator, SAMPLES, count) / 127.0 * 1000.0).astype(np.int64) for name, count in OWN.items()}
        covariate, target, _genetic = made_up_trait(generator, np.concatenate(list(milli.values())).T / 1000.0)
        foreign = {name: np.zeros(count, dtype=bool) for name, count in OWN.items()}
        if where == "in pieces of their own":
            milli["chr21"], foreign["chr21"] = self._carried_by_others(generator, 90), np.ones(90, dtype=bool)
        elif where == "among the others":
            for name, count in OWN.items():
                places = np.arange(3, count, 4)
                milli[name], foreign[name] = np.insert(milli[name], places, self._carried_by_others(generator, places.size), axis=0), np.insert(foreign[name], places, True)
        write_store(root, [milli])
        store, covariates = DosageStore.open(root), np.column_stack([np.ones(SAMPLES), covariate])
        self.target, self.training = target, np.arange(SAMPLES) < TRAINING
        statistics = product_statistics.compute_product_statistics(store, all_codes(store), covariates, target[:, None], 1, cpu_budget(), WORKSPACE_BYTES)
        everywhere, count = np.concatenate(list(foreign.values())), statistics.active_rows.size
        self.foreign = everywhere[statistics.active_rows]
        # A column that is the same for a record of the trait's own whatever stands beside it.
        turn = np.cumsum(~everywhere)[statistics.active_rows] % 2
        self.columns, self.base = effect_law.OwnColumns(np.where(self.foreign, 0.0, turn - 0.5), np.zeros((count, 0))), np.where(self.foreign, np.nan, 0.0)
        nodes, floor, top = stage0_lattice(statistics, 0, 0.5, np.zeros(count), 0.5 / DRAWS)
        prior = scale_mixture_prior(
            class_index=np.zeros(count, dtype=np.int64), log_variance_offset=np.zeros(count), annotation_design=np.zeros((count, 0)), annotation_groups=(), nodes=nodes, floor=floor, top=top,
        )
        source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(all_codes(store), statistics, cpu_budget(), WORKSPACE_BYTES))
        self.source = source
        self._of = lambda values: _FullDataMeanField(
            DualGaussian(source=source, training=self.training[:, None].astype(np.float64), targets=values[:, None], covariates=covariates), statistics, prior, DRAWS, WORKSPACE_BYTES, 1, np.array([0.5]),
        )

    @staticmethod
    def _carried_by_others(generator: np.random.Generator, count: int) -> np.ndarray:
        carried = 1000 * generator.integers(0, 3, (count, SAMPLES))
        carried[:, :TRAINING] = 0
        return carried

    def main(self, labels: np.ndarray | None = None) -> Any:
        return self._of(self.target if labels is None else np.where(self.training, labels, 0.0))

    def learnt(self, yes_no: bool, again: int = 0) -> Learned:
        labels = np.where(self.training, self.target > 0.0, np.nan) if yes_no else None
        moment = MomentStart(heritability=0.5, genetic_variance=0.5, noise=1.0 if yes_no else 0.5, mean_variance=0.5 / sum(OWN.values()), resolution=0.1)
        return learn(self.main(labels), moment, self.columns, self.base, np.flatnonzero(~self.foreign), labels, seed=3, rounds=8, share=2, again=again)


@pytest.mark.parametrize("yes_no", [False, True])
def test_a_law_is_the_same_to_the_bit_beside_pieces_that_only_other_people_carry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, yes_no: bool) -> None:
    monkeypatch.setattr(product_statistics, "BLOCK_RECORDS", BLOCK_CAP)
    alone, beside = Made(tmp_path / "alone", ""), Made(tmp_path / "beside", "in pieces of their own")
    assert not alone.foreign.any() and beside.foreign.sum() == 90
    one, other = alone.learnt(yes_no), beside.learnt(yes_no)
    assert len(one.chains.stretches) == len(other.chains.stretches) < len(beside.main().pieces.bounds) - 1
    np.testing.assert_array_equal(one.noise, other.noise)
    np.testing.assert_array_equal(one.means, other.means[:, :, ~beside.foreign])
    assert not other.means[:, :, beside.foreign].any() and np.isfinite(one.means).all() and one.verdict == other.verdict
    for law, same in zip(one.laws, other.laws, strict=True):
        for name in ("numbers", "draws", "matters", "matrix", "linear", "linear_error", "chance"):
            assert np.isfinite(law[name]).all()
            np.testing.assert_array_equal(law[name], same[name], err_msg=name)


@pytest.mark.parametrize(("yes_no", "settles_after"), [(False, 1), (False, 3), (True, 2), (True, 9)])
def test_a_trait_that_has_not_settled_gets_as_many_rounds_again_and_only_these_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, yes_no: bool, settles_after: int,
) -> None:
    judged, reads, given = law_learning.verdict, list[int](), 2

    def told(names: Any, explained: Any, laws: Any) -> Any:
        reads.append(explained.reads)
        assert all(law["near"] <= explained.reads for law in laws)
        return judged(names, explained, laws)._replace(settled=len(reads) >= settles_after)

    monkeypatch.setattr(law_learning, "verdict", told)
    found, stages = Made(tmp_path / "store", "").learnt(yes_no, again=given), min(settles_after, given + 1)
    # The first eight rounds count from the fifth on. The trait's own verdict is asked for once more at the end.
    assert reads == [4, 8, 16][:stages] + ([4, 8, 16][stages - 1 : stages] if settles_after <= given else [])
    assert [law["rounds"] for law in found.laws] == [8 * 2 ** (stages - 1)] * len(STARTS)
    assert [len(law["drops"]) for law in found.laws] == [8 * 2 ** (stages - 1) - 1] * len(STARTS) and np.isfinite(found.means).all()


def test_a_law_begins_with_the_moment_s_variance_in_the_mean_over_the_trait_s_own_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Begun(Exception):
        pass

    def learned(_starts: Starts, _names: Any, levels: list[float], *_rest: Any) -> None:
        raise Begun(*levels)

    monkeypatch.setattr(law_learning, "learned", learned)
    made = Made(tmp_path / "store", "among the others")
    own = ~made.foreign
    made.base[own] = np.log(np.linspace(1.0, 4.0, own.sum()))
    with pytest.raises(Begun) as begun:
        made.learnt(False)
    for level in begun.value.args:
        assert (level * np.exp(made.base[own])).mean() == pytest.approx(0.5 / sum(OWN.values()), rel=1e-12)


def test_the_slopes_of_a_piece_are_those_of_the_trait_s_own_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(product_statistics, "BLOCK_RECORDS", BLOCK_CAP)
    made, generator = Made(tmp_path / "store", "among the others"), np.random.default_rng(8)
    main, sets = made.main(), 2 * len(STARTS)
    starts = Starts(Trait.of(main, 0.5, np.flatnonzero(~made.foreign)), made.columns, made.base, len(STARTS), CHAINS, PASSES, 3)
    np.testing.assert_array_equal(np.sort(np.concatenate(starts.stretches)), np.flatnonzero(~made.foreign))
    starts.hold_at([effect_law.start(name, 0.5 / sum(OWN.values()), 1) for name in STARTS])
    parts = effect_law.pieces_of(len(starts.stretches))
    for piece, rows in enumerate(np.split(main.pieces.members, main.pieces.bounds[1:-1])):
        assert made.foreign[rows].any()
        sums = generator.standard_normal((sets, len(SUMS) + NUMBERS, rows.size))
        starts._gather(True, False, piece, rows, sums)
        mine = rows[~made.foreign[rows]]
        own = (sums[:, len(SUMS) :, ~made.foreign[rows]] / (PASSES * CHAINS // 2)).reshape(len(STARTS), 2, NUMBERS, mine.size)
        for start, found in enumerate(own):
            found[:, 0] -= starts.moving.laws[start].acting[mine]
            np.testing.assert_array_equal(starts._slopes[piece][start], effect_law.slopes_of(found, made.columns[mine], parts))


def test_chains_that_go_on_from_others_go_by_the_same_tables_and_draw_as_with_their_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(product_statistics, "BLOCK_RECORDS", BLOCK_CAP)
    made = Made(tmp_path / "store", "among the others")

    def learning() -> Starts:
        starts = Starts(Trait.of(made.main(), 0.5, np.flatnonzero(~made.foreign)), made.columns, made.base, len(STARTS), CHAINS, PASSES, 3)
        starts.hold_at([effect_law.start(name, 0.5 / sum(OWN.values()), 1) for name in STARTS])
        starts.read()
        return starts

    starts, others = learning(), learning()
    own, = starts.moving._weighed
    sampling, alone = (each.copied(len(STARTS) * CHAINS, PASSES, np.zeros(len(STARTS) * CHAINS)) for each in (starts, others))
    sampling.read(np.repeat(starts.noise, CHAINS))
    made.source.kept().clear()
    alone.weighed = [None] * len(STARTS)
    alone.read(np.repeat(starts.noise, CHAINS))
    assert own.tables is not sampling._tables and sampling._weighed == [own] and alone._weighed != [own]
    np.testing.assert_array_equal(sampling.effect, alone.effect)
    np.testing.assert_array_equal(sampling.residuals(), alone.residuals())


def test_a_chain_goes_on_under_the_law_of_its_own_numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Of the trait's own records and the others, which have no effect under any."""
    monkeypatch.setattr(product_statistics, "BLOCK_RECORDS", BLOCK_CAP)
    made, count = Made(tmp_path / "store", "among the others"), len(STARTS) * CHAINS
    starts = Starts(Trait.of(made.main(), 0.5, np.flatnonzero(~made.foreign)), made.columns, made.base, len(STARTS), CHAINS, PASSES, 3)
    starts.hold_at([effect_law.start(name, 0.5 / sum(OWN.values()), 1) for name in STARTS])
    starts.read()
    numbers = np.repeat(np.stack([effect_law.start(name, 0.5 / sum(OWN.values()), 1) for name in STARTS]), CHAINS, axis=0)
    numbers += np.random.default_rng(1).normal(0.0, 0.5, numbers.shape)
    trait, laws, rows = starts.trait, [starts.law_at(own) for own in numbers], np.arange(1, made.foreign.size, 3)
    sizes = np.linspace(-1.0, 1.0, count)
    moving = starts.copied(count, PASSES, sizes, numbers)
    np.testing.assert_array_equal(moving.sizes, sizes)
    log_scale, acting = moving._by_record(rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.stack([np.where(trait.own, law.log_scale - np.log(trait.left), law_learning.NO_EFFECT)[rows] for law in laws])
    np.testing.assert_allclose(log_scale, expected, rtol=1e-12)
    np.testing.assert_allclose(acting, np.stack([law.acting[rows] for law in laws]), rtol=1e-12)
    moving.read(np.repeat(starts.noise, CHAINS))
    assert np.all(np.isfinite(moving.effect)) and np.max(np.abs(moving.effect[:, made.foreign])) < 1e-6


def test_the_chains_that_learned_a_law_are_gone_before_others_go_on_from_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(product_statistics, "BLOCK_RECORDS", BLOCK_CAP)
    made, held, make = Made(tmp_path / "store", "among the others"), [], Starts._chains
    with memory_scope(cpu_budget()) as broker:
        starts = Starts(Trait.of(made.main(), 0.5, np.flatnonzero(~made.foreign)), made.columns, made.base, len(STARTS), CHAINS, PASSES, 3)
        starts.hold_at([effect_law.start(name, 0.5 / sum(OWN.values()), 1) for name in STARTS])
        starts.read()
        first, effect = weakref.ref(starts.moving), starts.moving.effect.copy()

        def beginning(*arguments: Any) -> Any:
            held.append((first(), [lease.nbytes for lease in broker.leases if lease.purpose == "the chains of effects"]))
            return make(*arguments)

        monkeypatch.setattr(Starts, "_chains", beginning)
        copies = 2
        count = copies * len(STARTS) * CHAINS
        sampling = starts.copied(count, PASSES, np.zeros(count))
        now = {purpose: [lease.nbytes for lease in broker.leases if lease.purpose == purpose] for purpose in ("the chains of effects", "the laws that are learned")}
        with pytest.raises(RuntimeError, match="gone on elsewhere already"):
            starts.copied(count, PASSES, np.zeros(count))
    assert held == [(None, [])]
    np.testing.assert_array_equal(sampling.effect, np.repeat(effect, copies, axis=0))
    people, records, nodes = SAMPLES, made.foreign.size, 1 + effect_law.SPREAD.size
    assert now == {
        "the chains of effects": [chains_bytes(count, records, people, nodes)],
        "the laws that are learned": [law_learning.laws_bytes(len(STARTS), records, learning=False)],
    }
