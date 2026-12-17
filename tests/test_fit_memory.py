"""The count of a fit's memory: against the arrays it counts, and what it says and does on a machine that is too small."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import fit_memory
from sv_pgs.annotation_design import annotation_design, frequency_annotation, most_columns
from sv_pgs.cli import main
from sv_pgs.fit_memory import GB, FitSize, Learning, coming_bytes, kept_bytes, learned_bytes, learned_on_card_bytes, learned_within, once_bytes, peak_bytes, places_within, require, require_learned
from sv_pgs.memory_broker import TooLittleMemory
from sv_pgs.piece_sweeps import PIECE, own_table_bytes, table_bytes
from sv_pgs.product_statistics import BLOCK_RECORDS
from sv_pgs.shared_rows import sums_bytes
from tests.stores import trait_store

SIZE = FitSize(people=20_000, covariates=12, genotypes=5 * 10**9, table=10**9, annotations=20, chromosomes=(300_000, 200_000), threads=16)
LEARNING = Learning(starts=2, chains=4, columns=12, sampling=32)


@pytest.mark.parametrize("on_card", [False, True])
def test_more_of_anything_never_takes_less(on_card: bool) -> None:
    least = peak_bytes(SIZE, 16, on_card=on_card)
    larger = [
        SIZE._replace(people=40_000), SIZE._replace(genotypes=6 * 10**9), SIZE._replace(table=2 * 10**9), SIZE._replace(annotations=30),
        SIZE._replace(chromosomes=(300_000, 200_000, 100_000)), SIZE._replace(threads=32), SIZE._replace(traits=100),
        # The processors keep no regressions on the covariates, and a card has the curvature's solve.
        *([SIZE._replace(covariates=20)] if on_card else [SIZE._replace(columns=2 * SIZE.columns), SIZE._replace(strong=2 * SIZE.strong), SIZE._replace(products=2 * SIZE.products)]),
    ]
    assert all(peak_bytes(size, 16, on_card=on_card) > least for size in larger)
    assert peak_bytes(SIZE._replace(tables=False), 16, on_card=on_card) == least - table_bytes(SIZE.records, SIZE.people)
    # Another set's annotations are made while the first one's models are fitted.
    assert peak_bytes(SIZE._replace(sets=5), 16, on_card=on_card) > least
    assert peak_bytes(SIZE._replace(sets=5), 16, 2, on_card=on_card) > peak_bytes(SIZE, 16, 2, on_card=on_card) > least and peak_bytes(SIZE, 64, 1, 64, on_card) > peak_bytes(SIZE, 64, on_card=on_card)


def test_genotypes_take_memory_for_the_blocks_at_work_alone_unless_the_folder_is_memory_itself() -> None:
    size = SIZE._replace(places=10**8)
    twice, there = size._replace(genotypes=2 * size.genotypes), size._replace(on_memory=True)
    assert once_bytes(twice) - once_bytes(size) == pytest.approx(3 * BLOCK_RECORDS / size.records * size.genotypes, rel=1e-3)
    assert once_bytes(there) - once_bytes(size) == size.genotypes - coming_bytes(size) and coming_bytes(there) == 0
    assert once_bytes(size) - once_bytes(SIZE) == size.places
    few = size._replace(chromosomes=(BLOCK_RECORDS,))
    assert coming_bytes(few) == few.genotypes


def test_the_places_are_as_many_as_fit() -> None:
    roomy = peak_bytes(SIZE, 16, 5, 4)
    assert places_within(SIZE, roomy, 16, 5, 4) == (5, 4)
    seats, beside = places_within(SIZE, roomy - 1, 16, 5, 4)
    assert (seats, beside) != (5, 4) and peak_bytes(SIZE, 16, seats, beside) < roomy
    assert places_within(SIZE, 0, 16, 5, 4) == (1, 1)


@pytest.mark.parametrize("on_card", [False, True])
def test_the_refusal_names_a_machine_that_fits(on_card: bool) -> None:
    needed = peak_bytes(SIZE, 64, on_card=on_card)
    require(SIZE, 64, needed, on_card)
    with pytest.raises(TooLittleMemory, match=r"What would fit: a machine with \d+ GB free$") as refusal:
        require(SIZE, 64, needed - 1, on_card)
    assert ("beside the card" in str(refusal.value)) == on_card
    require(SIZE, 64, int(re.search(r"(\d+) GB free$", str(refusal.value))[1]) * GB, on_card)


def test_a_learned_law_s_memory_grows_with_all_that_it_holds_and_not_with_a_search() -> None:
    least = learned_bytes(SIZE, LEARNING)
    sizes = [
        SIZE._replace(people=40_000), SIZE._replace(genotypes=6 * 10**9), SIZE._replace(table=2 * 10**9), SIZE._replace(covariates=20), SIZE._replace(threads=32),
        SIZE._replace(chromosomes=(300_000, 200_000, 100_000)), SIZE._replace(sets=5),
    ]
    more = [LEARNING._replace(starts=3), LEARNING._replace(chains=32), LEARNING._replace(columns=20), LEARNING._replace(sampling=64), LEARNING.of(2)]
    assert all(learned_bytes(size, LEARNING) > least for size in sizes) and all(learned_bytes(SIZE, own) > least for own in more)
    assert learned_bytes(SIZE._replace(annotations=100, columns=2 * SIZE.columns), LEARNING) == least < peak_bytes(SIZE, 16)
    # The chains that learn are gone before those that sample stand, so twice as few of them take nothing more.
    assert learned_bytes(SIZE, LEARNING._replace(chains=8)) == least


def test_a_trait_has_no_tables_of_its_own_and_one_piece_s_at_a_time() -> None:
    beside_card = SIZE._replace(tables=False)  # one card has all tables
    for traits in (1, 3):
        less = learned_bytes(SIZE, LEARNING.of(traits)) - learned_bytes(beside_card, LEARNING.of(traits))
        assert less == table_bytes(SIZE.records, SIZE.people) + traits * 2 * PIECE**2


def test_the_sums_of_a_product_are_counted_for_the_widest_set_of_chains(monkeypatch: pytest.MonkeyPatch) -> None:
    size, cases = SIZE._replace(people=100_000), {LEARNING: 32, LEARNING.of(4): 128, LEARNING.of(100): 256, LEARNING.of(2)._replace(sampling=300): 300}
    counted = [learned_bytes(size, learning) for learning in cases]
    monkeypatch.setattr(fit_memory, "sums_bytes", lambda _people, _columns: 0)
    assert [whole - learned_bytes(size, learning) for whole, learning in zip(counted, cases, strict=True)] == [sums_bytes(size.people, chains) for chains in cases.values()]


def test_as_many_traits_learn_side_by_side_as_fit() -> None:
    fifteen = LEARNING.of(15)
    roomy = learned_bytes(SIZE, fifteen)
    assert learned_within(SIZE, roomy, fifteen) == fifteen
    fewer = learned_within(SIZE, roomy - 1, fifteen)
    assert fewer == fifteen.of(14) and learned_bytes(SIZE, fewer) < roomy
    assert learned_within(SIZE, 0, fifteen) == LEARNING


def test_traits_side_by_side_have_room_for_their_tables_and_one_by_itself_makes_them_again() -> None:
    fifteen, table = LEARNING.of(15), own_table_bytes(SIZE.records)
    assert table == SIZE.records * (PIECE + 1)
    assert [kept_bytes(SIZE, fifteen._replace(own=own)) for own in (0, 2, 15)] == [0, 2 * table, 15 * table]
    own = fifteen._replace(own=15)
    roomy = learned_bytes(SIZE, fifteen) + 15 * table
    assert learned_bytes(SIZE, own) == learned_bytes(SIZE, fifteen)
    assert learned_within(SIZE, roomy, own) == own and learned_within(SIZE, roomy - 1, own) == own.of(14)
    # Two would have room, but not for what is among their own people.
    alone = learned_within(SIZE, learned_bytes(SIZE, own.of(2)), own)
    assert alone == own.of(1)
    require_learned(SIZE, alone, learned_bytes(SIZE, LEARNING))


def test_a_law_that_has_no_room_is_refused_with_a_machine_that_fits() -> None:
    fifteen, needed = LEARNING.of(15), learned_bytes(SIZE, LEARNING)
    require_learned(SIZE, fifteen, needed)
    with pytest.raises(TooLittleMemory, match=r"20,000 people and 500,000 records need [\d.]+ GB of memory for a trait") as refusal:
        require_learned(SIZE, fifteen, needed - 1)
    require_learned(SIZE, fifteen, int(re.search(r"(\d+) GB free$", str(refusal.value))[1]) * GB)


def test_a_design_has_no_more_columns_than_counted() -> None:
    generator = np.random.default_rng(4)
    gaps = np.where(generator.random(4_000) < 0.1, np.nan, generator.gamma(2.0, size=4_000))
    annotations = {"kind": generator.integers(0, 5, 4_000).astype(np.int32), "length": gaps, "quality": generator.random(4_000)}
    legends = {"kind": ("a", "b", "c", "d", "e")}
    most = most_columns(annotations, legends, ("quality",))
    design = annotation_design(annotations | frequency_annotation(generator.normal(size=4_000)), legends, class_index=np.zeros(4_000, dtype=np.int64), exclude=("quality",))
    assert design.design.shape[1] <= most <= design.design.shape[1] + 2  # a factor and the frequency without missing values


def test_the_command_says_what_the_fit_asks_for(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    people = np.array([f"p{person}" for person in range(store.n_samples)])
    np.savez(
        tmp_path / "cohort.npz", research_ids=people, store_columns=np.arange(store.n_samples), covariates=covariate[:, None], covariate_names=np.array(["age"]),
        covariate_columns=np.ones((3, 1), dtype=bool), targets=np.column_stack([trait] * 3), training=np.ones((store.n_samples, 3), dtype=bool),
        model_names=np.array(["a", "b", "c"]), trait_types=np.array(["quantitative"] * 3),
    )
    assert main(["memory", str(store.root), str(tmp_path / "cohort.npz")]) == 0
    said = capsys.readouterr().out.splitlines()
    assert re.fullmatch(rf"{store.n_samples:,} people, [\d,]+ records, 3 measured traits; genotypes 0\.0 GB in the run's folder", said[0])
    assert re.search(r"[Oo]n \d+ processors?\b", said[1]) and said[3].endswith("That is room for all 3 at once.")
    assert fit_memory.PROCESS_BYTES / GB < float(re.match(r"one trait after the other, however many: (\d+\.\d) GB", said[2])[1])


@pytest.mark.parametrize("cards", [1, 4])
def test_as_many_traits_learn_at_once_as_the_host_and_the_smallest_card_have_room_for(cards: int) -> None:
    size, hundred, plenty = SIZE._replace(people=100_000, sets=100), LEARNING._replace(traits=100, own=100), 10**15
    there = [learned_on_card_bytes(size, hundred.of(traits), cards) + more for traits in (2, 37) for more in (-1, 0)]
    assert [learned_within(size, plenty, hundred, cards, free).traits for free in there] == [1, 2, 36, 37]
    assert learned_within(size, learned_bytes(size, hundred.of(5), on_card=True), hundred, cards, plenty).traits == 5
    # The chains and the tables are on the cards, and each of several has a part of them.
    assert learned_bytes(size, hundred, on_card=True) < learned_bytes(size, hundred) and learned_on_card_bytes(size, hundred, 4) < learned_on_card_bytes(size, hundred, 1)


def test_more_of_anything_never_takes_less_of_a_card_that_learns() -> None:
    size, three = SIZE._replace(sets=3), LEARNING.of(3)
    larger = [(size._replace(**more), three) for more in ({"people": 40_000}, {"covariates": 40}, {"chromosomes": (600_000,)})]
    larger += [(size, three._replace(**more)) for more in ({"starts": 4}, {"chains": 8}, {"columns": 20}, {"sampling": 64}, {"traits": 4}, {"own": 1})]
    assert all(learned_on_card_bytes(*case, 1) > learned_on_card_bytes(size, three, 1) for case in larger)
