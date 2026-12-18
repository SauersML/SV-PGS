"""The count of a fit's memory: against the arrays it counts, and what it says and does on a machine that is too small."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import fit_memory
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.fit_memory import GB, FitSize, Learning, learned_bytes, learned_on_card_bytes, learned_within, peak_bytes, require
from sv_pgs.fit_model import cohort_request, memory_report
from sv_pgs.memory_broker import TooLittleMemory
from sv_pgs.piece_sweeps import table_bytes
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
    assert peak_bytes(SIZE._replace(tables=False), 16, on_card=on_card) == least - table_bytes(SIZE.records)
    # Another set's annotations are made while the first one's models are fitted.
    assert peak_bytes(SIZE._replace(sets=5), 16, on_card=on_card) > least
    assert peak_bytes(SIZE._replace(sets=5), 16, 2, on_card=on_card) > peak_bytes(SIZE, 16, 2, on_card=on_card) > least and peak_bytes(SIZE, 64, 1, 64, on_card) > peak_bytes(SIZE, 64, on_card=on_card)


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


def test_as_many_traits_learn_side_by_side_as_fit() -> None:
    fifteen = LEARNING.of(15)
    roomy = learned_bytes(SIZE, fifteen)
    assert learned_within(SIZE, roomy, fifteen) == fifteen
    fewer = learned_within(SIZE, roomy - 1, fifteen)
    assert fewer == fifteen.of(14) and learned_bytes(SIZE, fewer) < roomy
    assert learned_within(SIZE, 0, fifteen) == LEARNING


def test_a_fit_says_beforehand_what_it_asks_for(tmp_path: Path) -> None:
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    people = np.array([f"p{person}" for person in range(store.n_samples)])
    np.savez(
        tmp_path / "cohort.npz", research_ids=people, store_columns=np.arange(store.n_samples), covariates=covariate[:, None], covariate_names=np.array(["age"]),
        covariate_columns=np.ones((3, 1), dtype=bool), targets=np.column_stack([trait, trait, trait > np.median(trait)]), training=np.ones((store.n_samples, 3), dtype=bool),
        model_names=np.array(["a", "b", "c"]), trait_types=np.array(["quantitative", "quantitative", "binary"]),
    )
    said = memory_report(cohort_request(store.root, tmp_path / "cohort.npz", tmp_path / "work", detect_compute_budget())).splitlines()
    assert re.fullmatch(rf"{store.n_samples:,} people, [\d,]+ records, 2 measured traits; genotypes 0\.0 GB in memory", said[0])
    assert re.fullmatch(rf"{store.n_samples:,} people, [\d,]+ records, 1 yes/no trait; genotypes 0\.0 GB in memory", said[4])
    assert re.search(r"[Oo]n \d+ processors?\b", said[1]) and said[3].endswith("That is room for all 2 at once.")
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
