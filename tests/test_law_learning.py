"""The learner in the package (``sv_pgs/law_learning.py``) for a trait that only some of a fit's people have: records that don't vary among these say nothing about its law."""
from __future__ import annotations

import weakref
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sv_pgs import effect_law, law_learning, piece_chains, store_block_source
from sv_pgs.dosage_store import DosageStore
from sv_pgs.law_learning import CHAINS, FIRST, GROWS, NUMBERS, PASSES, RUN, STARTS, Learned, Starts, averaged, growing, learn
from sv_pgs.memory_broker import memory_scope
from sv_pgs.piece_chains import chains_bytes
from sv_pgs.progress import spelled
from sv_pgs.side_by_side import StreamedDualSource, side_by_side
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from sv_pgs.trait_data import DualGaussian, MomentStart, Trait
from sv_pgs.visits import SUMS
from tests.budgets import cpu_budget
from tests.stage0_support import mosaic_codes
from tests.stores import BLOCK_CAP, SAMPLES, TRAINING, WORKSPACE_BYTES, all_codes, made_up_trait, write_store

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
        store, self.covariates = DosageStore.open(root), np.column_stack([np.ones(SAMPLES), covariate])
        self.target, self.training = target, np.arange(SAMPLES) < TRAINING
        self.statistics = store_block_source.compute_product_statistics(store, all_codes(store), self.covariates, target[:, None], 1, cpu_budget(), WORKSPACE_BYTES)
        everywhere, rows = np.concatenate(list(foreign.values())), self.statistics.active_rows
        self.foreign = everywhere[rows]
        # A column that is the same for a record of the trait's own whatever stands beside it.
        turn = np.cumsum(~everywhere)[rows] % 2
        self.columns, self.base = effect_law.OwnColumns(np.where(self.foreign, 0.0, turn - 0.5), np.zeros((rows.size, 0))), np.where(self.foreign, np.nan, 0.0)
        self.source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(all_codes(store), self.statistics, cpu_budget(), WORKSPACE_BYTES))

    @staticmethod
    def _carried_by_others(generator: np.random.Generator, count: int) -> np.ndarray:
        carried = 1000 * generator.integers(0, 3, (count, SAMPLES))
        carried[:, :TRAINING] = 0
        return carried

    def trait(self, yes_no: bool = False, seat: Any = None, outside: np.ndarray | None = None) -> Trait:
        labels = np.where(self.training, self.target > 0.0, np.nan) if yes_no else None
        gaussian = DualGaussian(
            source=self.source if seat is None else seat, training=self.training[:, None].astype(np.float64), targets=(self.target if labels is None else np.where(self.training, labels, 0.0))[:, None],
            covariates=self.covariates,
        )
        moment = MomentStart(heritability=0.5, genetic_variance=0.5, noise=1.0 if yes_no else 0.5, mean_variance=0.5 / sum(OWN.values()), resolution=0.1)
        return Trait.of(gaussian, self.statistics, moment, np.flatnonzero(~self.foreign), labels, outside)

    def learnt(self, yes_no: bool, seat: Any = None, rounds: int = 8, **options: int) -> Learned:
        return learn(self.trait(yes_no, seat), self.columns, self.base, seed=3, rounds=rounds, share=2, later=4, **options)


@pytest.mark.parametrize("yes_no", [False, True])
def test_a_law_is_the_same_to_the_bit_beside_pieces_that_only_other_people_carry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, yes_no: bool) -> None:
    monkeypatch.setattr(store_block_source, "BLOCK_RECORDS", BLOCK_CAP)
    alone, beside = Made(tmp_path / "alone", ""), Made(tmp_path / "beside", "in pieces of their own")
    assert not alone.foreign.any() and beside.foreign.sum() == 90
    one, other = alone.learnt(yes_no), beside.learnt(yes_no)
    assert len(one.chains.stretches) == len(other.chains.stretches) < len(beside.trait().pieces.bounds) - 1
    np.testing.assert_array_equal(one.noise, other.noise)
    np.testing.assert_array_equal(one.chains.moving.effect, other.chains.moving.effect[:, ~beside.foreign])
    assert not other.chains.moving.effect[:, beside.foreign].any() and np.isfinite(one.chains.moving.effect).all() and one.verdict == other.verdict
    for law, same in zip(one.laws, other.laws, strict=True):
        for name in ("numbers", "draws", "matters", "matrix", "linear", "linear_error", "chance"):
            assert np.isfinite(law[name]).all()
            np.testing.assert_array_equal(law[name], same[name], err_msg=name)


def test_a_measured_and_a_yes_no_trait_in_the_same_reads_have_the_laws_that_each_has_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each in a set of its own."""
    made, beside, sets, alike = Made(tmp_path / "store", ""), dict[bool, Learned](), list[list[int]](), piece_chains._alike
    alone = {yes_no: made.learnt(yes_no) for yes_no in (False, True)}
    monkeypatch.setattr(piece_chains, "_alike", lambda wanted: sets.append([len(own) for own in alike(wanted)]) or alike(wanted))

    def fit(yes_no: bool, seat: Any) -> None:
        beside[yes_no] = made.learnt(yes_no, seat=seat)

    side_by_side(made.source, (False, True), 2, fit)
    assert [1, 1] in sets and all(set(own) == {1} for own in sets)
    # A yes/no trait's two classes of acting records are one, from the first round to the last.
    second = [effect_law.TRAIT.index("log odds of the second class"), effect_law.TRAIT.index("log ratio of its variance")]
    assert all(np.abs(np.stack(law["by_round"])[:, second]).max() < 0.01 for law in alone[True].laws)
    assert all(law["by_round"][0][second[1]] > 1.0 for law in alone[False].laws)
    for yes_no, own in alone.items():
        np.testing.assert_array_equal(own.noise, beside[yes_no].noise)
        np.testing.assert_array_equal(own.chains.moving.effect, beside[yes_no].chains.moving.effect)
        assert np.isfinite(own.chains.moving.effect).all() and own.verdict == beside[yes_no].verdict
        for law, same in zip(own.laws, beside[yes_no].laws, strict=True):
            for name in ("numbers", "draws", "matrix", "linear", "linear_error"):
                np.testing.assert_array_equal(law[name], same[name], err_msg=name)


@pytest.mark.parametrize("yes_no", [False, True])
@pytest.mark.parametrize("first", [FIRST, 1])
def test_a_trait_that_has_not_settled_keeps_the_law_of_its_rounds_and_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, yes_no: bool, first: int) -> None:
    monkeypatch.setattr(store_block_source, "BLOCK_RECORDS", BLOCK_CAP)
    judged, reads = law_learning.verdict, list[int]()

    def told(names: Any, explained: Any, laws: Any) -> Any:
        reads.append(int(explained.reads.sum()))
        assert all(law["near"] <= reads[-1] for law in laws)
        return judged(names, explained, laws)._replace(settled=False)

    monkeypatch.setattr(law_learning, "verdict", told)
    found = Made(tmp_path / "store", "").learnt(yes_no, first=first)
    # It is asked once, after its last round, and the last half of the rounds with all pieces counts: of eight, or of four after eight with one piece.
    rounds, counted = (8, 4) if first == FIRST else (12, 2)
    assert reads == [counted] and not found.verdict.settled
    assert [law["rounds"] for law in found.laws] == [rounds] * len(STARTS) and np.isfinite(found.chains.moving.effect).all()


@pytest.mark.parametrize("count", [1, 95, 191, 192, 977, 1535, 1536, 9766, 40_000])
def test_a_law_is_learned_from_more_and_more_of_the_genome_and_at_last_from_all_of_it(count: int) -> None:
    *before, last = growing(count, 96)
    assert list(last) == list(range(count)) and [len(part) for part in before] == [96 * GROWS**at for at in range(len(before))]
    assert all(2 * len(part) <= count for part in before) and 2 * 96 * GROWS ** len(before) > count
    for part in before:
        runs = np.array(part).reshape(-1, RUN)
        assert runs[0, 0] >= 0 and runs[-1, -1] < count and np.all(np.diff(runs, axis=1) == 1)
        # Evenly: no gap between two runs is longer than another by more than what the whole numbers make of it.
        assert np.all(np.diff(part) > 0) and np.ptp(np.diff(runs[:, 0])) <= 1


def test_the_time_left_leaves_out_what_only_the_first_read_and_the_first_step_take(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On a new machine both compile their loops, which takes minutes."""
    monkeypatch.setattr(store_block_source, "BLOCK_RECORDS", BLOCK_CAP)
    now, told, read, take = [0.0], list[str](), Starts.read, effect_law.Update.take

    def reading(starts: Starts, stretches: Any = None, keep: bool = False) -> None:
        now[0] += len(stretches) if now[0] else 1000.0
        read(starts, stretches, keep)

    def taking(update: effect_law.Update, moved: Any, slopes: Any) -> float:
        now[0] += 0.0 if update.by_round else 500.0
        return take(update, moved, slopes)

    monkeypatch.setattr(law_learning, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    monkeypatch.setattr(law_learning, "tell", told.append)
    monkeypatch.setattr(Starts, "read", reading)
    monkeypatch.setattr(effect_law.Update, "take", taking)
    count = len(Made(tmp_path / "store", "").learnt(False).chains.stretches)
    # A second a piece. The first of eight rounds moves all of them, each of the seven others half of them.
    assert told[0].startswith("learning how large effects are: round 1 of 8, ") and f"about {spelled(3.5 * count)} left" in told[0]


def test_a_measured_trait_s_law_begins_on_the_whole_genome_and_a_yes_no_one_s_on_a_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_block_source, "BLOCK_RECORDS", BLOCK_CAP)
    monkeypatch.setattr(law_learning, "FIRST", 1)
    made = Made(tmp_path / "store", "")
    for yes_no in (False, True):
        found = made.learnt(yes_no)
        count = len(found.chains.stretches)
        assert count >= 2 and [law["parts"] for law in found.laws] == [[(1, 8), (count, 4)] if yes_no else [(count, 8)]] * len(STARTS)


@pytest.mark.parametrize("yes_no", [False, True])
def test_a_law_goes_on_from_a_part_with_all_pieces_and_only_these_say_what_it_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, yes_no: bool) -> None:
    monkeypatch.setattr(store_block_source, "BLOCK_RECORDS", BLOCK_CAP)
    made, read, turn, reads, turns = Made(tmp_path / "store", ""), Starts.read, Starts.turn, list[list[int]](), list[int]()
    kind, counted = law_learning.OnLogOdds if yes_no else law_learning.Explained, list[int]()
    add = kind.add

    def reading(starts: Starts, stretches: Any = None, keep: bool = False) -> None:
        assert starts.moving.effect.any() == bool(reads)  # the chains go on from where they stand
        assert not keep  # a fit has no use for the effects' means
        reads.append(list(stretches))
        read(starts, stretches, keep)

    monkeypatch.setattr(Starts, "read", reading)
    monkeypatch.setattr(Starts, "turn", lambda starts: turns.append(len(reads)) or turn(starts))
    monkeypatch.setattr(kind, "add", lambda explained, *told: counted.append(len(reads)) or add(explained, *told))
    found = made.learnt(yes_no, first=1)
    count = len(found.chains.stretches)
    part, whole = growing(count, 1)
    assert count >= 2 and len(part) == 1 < len(whole)
    # Eight rounds with the part after the way there, then with all as few as move every piece in their last half, after a read of its own. The likelihood is written anew before each half.
    first, last = [part] * 9, [list(whole), list(whole), *([list(whole)[at % 2 :: 2] for at in (1, 2, 3)])]
    assert reads == first + last and counted == [6, 7, 8, 9, 13, 14]
    assert turns == [0, 5, 9, 12]
    for law in found.laws:
        assert law["parts"] == [(1, 8), (count, 4)] and law["rounds"] == len(law["by_round"]) == 12 and law["near"] <= 2 and np.isfinite(law["numbers"]).all()
        # The step from the last round with the part to the first with all is as long as any other at most.
        assert np.abs(np.diff(law["by_round"], axis=0)).max() < 1.0 + 1e-9
    monkeypatch.setattr(Starts, "read", read)
    means = averaged(found.chains, 0, 1)
    assert np.isfinite(means).all() and means.any(axis=(0, 1)).all()


@pytest.mark.parametrize("order", [("quick", "slow"), ("slow", "quick")])
def test_two_traits_on_different_parts_of_the_genome_have_the_laws_that_each_has_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: tuple[str, str]) -> None:
    monkeypatch.setattr(store_block_source, "BLOCK_RECORDS", BLOCK_CAP)
    one_set, apart, beside = piece_chains._OneSet, list[bool](), dict[str, Learned]()
    made = {"quick": Made(tmp_path / "store", "")}
    made["slow"] = copy(made["quick"])
    made["slow"].target = made["quick"].target[::-1].copy()

    def learnt(name: str, seat: Any = None) -> Learned:
        """One goes on from the first piece to all after eight rounds, the other after sixteen."""
        return made[name].learnt(False, seat, rounds=16 if name == "slow" else 8, first=1)

    def fit(name: str, seat: Any) -> None:
        beside[name] = learnt(name, seat)

    alone = {name: learnt(name) for name in order}

    def set_of(fits: list[Any]) -> Any:
        if len(fits) > 1:
            apart.append(len({own._moving for own in fits}) > 1)
        return one_set(fits)

    monkeypatch.setattr(piece_chains, "_OneSet", set_of)
    side_by_side(made["quick"].source, order, 2, fit)
    assert True in apart and False in apart
    assert [alone[name].laws[0]["parts"][0] for name in ("quick", "slow")] == [(1, 8), (1, 16)]
    for name, own in alone.items():
        np.testing.assert_array_equal(own.noise, beside[name].noise)
        np.testing.assert_array_equal(own.chains.moving.effect, beside[name].chains.moving.effect)
        assert np.isfinite(own.chains.moving.effect).all() and own.verdict == beside[name].verdict
        for law, same in zip(own.laws, beside[name].laws, strict=True):
            assert law["parts"] == same["parts"]
            for number in ("numbers", "draws", "matrix", "linear", "linear_error", "by_round"):
                np.testing.assert_array_equal(law[number], same[number], err_msg=number)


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
    monkeypatch.setattr(store_block_source, "BLOCK_RECORDS", BLOCK_CAP)
    made, generator = Made(tmp_path / "store", "among the others"), np.random.default_rng(8)
    trait, sets = made.trait(), 2 * len(STARTS)
    starts = Starts(trait, made.columns, made.base, len(STARTS), CHAINS, PASSES, 3)
    np.testing.assert_array_equal(np.sort(np.concatenate(starts.stretches)), np.flatnonzero(~made.foreign))
    starts.hold_at([effect_law.start(name, 0.5 / sum(OWN.values()), 1) for name in STARTS])
    parts = effect_law.pieces_of(len(starts.stretches))
    for piece, rows in enumerate(np.split(trait.pieces.members, trait.pieces.bounds[1:-1])):
        assert made.foreign[rows].any()
        sums = generator.standard_normal((sets, len(SUMS) + NUMBERS, rows.size))
        starts._gather(True, False, piece, rows, sums)
        mine = rows[~made.foreign[rows]]
        own = (sums[:, len(SUMS) :, ~made.foreign[rows]] / (PASSES * CHAINS // 2)).reshape(len(STARTS), 2, NUMBERS, mine.size)
        for start, found in enumerate(own):
            found[:, 0] -= starts.laws[start].acting[mine]
            np.testing.assert_array_equal(starts._slopes[piece][start], effect_law.slopes_of(found, made.columns[mine], parts))


def test_a_law_says_the_same_of_some_records_as_of_them_among_all() -> None:
    """To the bit: the chains have it piece by piece, and what comes after them at all records."""
    generator, records = np.random.default_rng(9), 5_003
    columns, base = effect_law.OwnColumns(generator.standard_normal(records), generator.standard_normal((records, 11))), generator.standard_normal(records)
    numbers = np.concatenate([effect_law.start("few", 1e-3, 0), generator.normal(0.0, 0.3, 24)])
    whole = effect_law.nodes_of(numbers, columns, base)
    for rows in (np.arange(1), np.arange(17, 1_041), np.sort(generator.choice(records, 999, replace=False))):
        own = effect_law.nodes_of(numbers, columns.at(rows), base[rows])
        np.testing.assert_array_equal(own.acting, whole.acting[rows])
        np.testing.assert_array_equal(own.log_scale, whole.log_scale[rows])


def test_a_round_works_out_its_laws_only_for_the_piece_that_moves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_block_source, "BLOCK_RECORDS", BLOCK_CAP)
    made, asked, nodes_of = Made(tmp_path / "store", "among the others"), [], effect_law.nodes_of
    starts = Starts(made.trait(), made.columns, made.base, len(STARTS), CHAINS, PASSES, 3)
    monkeypatch.setattr(effect_law, "nodes_of", lambda numbers, columns, base: asked.append(len(base)) or nodes_of(numbers, columns, base))
    starts.hold_at([effect_law.start(name, 0.5 / sum(OWN.values()), 1) for name in STARTS])
    starts.read([0])
    assert 0 < max(asked) <= np.diff(starts.trait.pieces.bounds).max() < made.foreign.size


def test_chains_that_go_on_from_others_go_by_the_same_tables_and_draw_as_with_their_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_block_source, "BLOCK_RECORDS", BLOCK_CAP)
    made = Made(tmp_path / "store", "among the others")

    def learning() -> Starts:
        starts = Starts(made.trait(), made.columns, made.base, len(STARTS), CHAINS, PASSES, 3)
        starts.hold_at([effect_law.start(name, 0.5 / sum(OWN.values()), 1) for name in STARTS])
        starts.read()
        return starts

    starts, others = learning(), learning()
    own, = set(starts.moving.weighed)
    sampling, alone = (each.copied(len(STARTS) * CHAINS, PASSES) for each in (starts, others))
    sampling.read(np.repeat(starts.noise, CHAINS))
    made.source.kept().clear()
    alone.weighed = [None] * len(STARTS)
    alone.read(np.repeat(starts.noise, CHAINS))
    assert set(sampling.weighed) == {own} and all(its is not own and its.tables is not own.tables for its in alone.weighed)
    np.testing.assert_array_equal(sampling.effect, alone.effect)
    np.testing.assert_array_equal(sampling.residuals(), alone.residuals())


def test_the_chains_that_learned_a_law_are_gone_before_others_go_on_from_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_block_source, "BLOCK_RECORDS", BLOCK_CAP)
    made, held, make = Made(tmp_path / "store", "among the others"), [], Starts._chains
    with memory_scope(cpu_budget()) as broker:
        starts = Starts(made.trait(), made.columns, made.base, len(STARTS), CHAINS, PASSES, 3)
        starts.hold_at([effect_law.start(name, 0.5 / sum(OWN.values()), 1) for name in STARTS])
        starts.read()
        first, effect = weakref.ref(starts.moving), starts.moving.effect.copy()

        def beginning(*arguments: Any, **options: Any) -> Any:
            held.append((first(), [lease.nbytes for lease in broker.leases if lease.purpose == "the chains of effects"]))
            return make(*arguments, **options)

        monkeypatch.setattr(Starts, "_chains", beginning)
        copies = 2
        sampling = starts.copied(copies * len(STARTS) * CHAINS, PASSES)
        now = {purpose: [lease.nbytes for lease in broker.leases if lease.purpose == purpose] for purpose in ("the chains of effects", "the laws that are learned")}
        with pytest.raises(RuntimeError, match="gone on elsewhere already"):
            starts.copied(copies * len(STARTS) * CHAINS, PASSES)
    assert held == [(None, [])]
    np.testing.assert_array_equal(sampling.effect, np.repeat(effect, copies, axis=0))
    people, records, nodes = SAMPLES, made.foreign.size, effect_law.NODES
    assert now == {
        "the chains of effects": [chains_bytes(copies * len(STARTS) * CHAINS, records, people, nodes)],
        "the laws that are learned": [],
    }
