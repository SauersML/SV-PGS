"""The count of a fit's memory: against the arrays it counts, and what it says and does on a machine that is too small."""
from __future__ import annotations

import contextlib
import dataclasses
import os
import re
import threading
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sv_pgs import fit_memory, learned_fit, stage2_wiring, trait_fit
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType
from sv_pgs.fit_memory import GB, SPARE, FitSize, Learning, held_genotypes_bytes, kept_bytes, learned_bytes, learned_on_card_bytes, learned_within, peak_bytes, placed, require
from sv_pgs.fit_model import cohort_request, fit, memory_report, needed_memory
from sv_pgs.memory_broker import TooLittleMemory
from sv_pgs.piece_sweeps import table_bytes
from tests.stores import trait_request, trait_store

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


@pytest.mark.parametrize("millions, people, genotypes, on_memory, traits, held", [
    (1, 100_000, 6.31, True, 1, 9.75), (1, 110_000, 6.92, True, 4, 12.15), (1, 100_000, 6.31, True, 15, 18.7), (1, 110_000, 6.92, False, 3, 5.52), (5, 100_000, 27.22, True, 1, 41.2),
])
def test_the_count_is_never_below_what_fits_held_nor_half_above(millions: int, people: int, genotypes: float, on_memory: bool, traits: int, held: float) -> None:
    """``held``: the GB of its own memory that a fit of measured traits had at most, mapped files left out, on 16 processors. ``genotypes``: the GB that they were packed into, with their places. With one trait
    there still was a second set of tables. The 15 were fitted by a benchmark, whose draws in memory are taken off here; its mapped files are in the number."""
    records = millions * 10**6
    places = 330 * records  # what 100,000 people's took a record
    size = FitSize(
        people=people, covariates=20, genotypes=round(genotypes * GB) - places, places=places, table=200 * records, annotations=20, chromosomes=(records // 20,) * 20, threads=16, on_memory=on_memory,
    )
    counted = learned_bytes(size, Learning(starts=2, chains=4, columns=8, sampling=16, traits=traits)) / GB
    assert held <= counted <= 1.5 * held


def test_as_many_traits_learn_side_by_side_as_fit() -> None:
    fifteen = LEARNING.of(15)
    roomy = learned_bytes(SIZE, fifteen)
    assert learned_within(SIZE, roomy, fifteen) == fifteen
    fewer = learned_within(SIZE, roomy - 1, fifteen)
    assert fewer == fifteen.of(14) and learned_bytes(SIZE, fewer) < roomy
    assert learned_within(SIZE, 0, fifteen) == LEARNING


def test_the_genotypes_leave_the_memory_only_where_no_trait_has_room_beside_them() -> None:
    size = FitSize(people=100_000, covariates=16, genotypes=60 * 10**9, table=2 * 10**9, annotations=20, chromosomes=(6_000_000, 4_000_000), threads=16)

    def needed(size: FitSize, learning: Learning) -> int:
        return learned_bytes(size, learning) + kept_bytes(size, learning)

    for learning in (LEARNING, LEARNING._replace(own=1)):  # a trait that everybody has, and one with tables of its own people
        found = {limit: placed(size, lambda size, learning=learning: needed(size, learning), limit * GB, 100 * GB) for limit in (64, 128, 240)}
        assert [found[limit].on_memory for limit in found] == [False, True, True]
        assert all(own._replace(on_memory=False) == size for own in found.values())
        assert needed(found[128], learning) * (1.0 + SPARE) <= 128 * GB < 2 * needed(found[128], learning)
        # What the file takes off the memory are the genotypes, but for those at work.
        assert 0.9 * size.genotypes < needed(found[128], learning) - needed(found[64], learning) < held_genotypes_bytes(found[128])
    least = needed(size._replace(on_memory=True), LEARNING)
    # A disk without room leaves them in memory as long as that holds them.
    for room, places in ((size.genotypes, [False, False, True]), (size.genotypes - 1, [False, True, True])):
        assert [placed(size, lambda size: needed(size, LEARNING), free, room).on_memory for free in (least - 1, least, round((1.0 + SPARE) * least) + 1)] == places


def test_a_fit_says_beforehand_what_it_asks_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    people = np.array([f"p{person}" for person in range(store.n_samples)])
    np.savez(
        tmp_path / "cohort.npz", research_ids=people, store_columns=np.arange(store.n_samples), covariates=covariate[:, None], covariate_names=np.array(["age"]),
        covariate_columns=np.ones((3, 1), dtype=bool), targets=np.column_stack([trait, trait, trait > np.median(trait)]), training=np.ones((store.n_samples, 3), dtype=bool),
        model_names=np.array(["a", "b", "c"]), trait_types=np.array(["quantitative", "quantitative", "binary"]),
    )
    request = cohort_request(store.root, tmp_path / "cohort.npz", tmp_path / "work", dataclasses.replace(detect_compute_budget(), host_bytes=64 * GB))
    said = memory_report(request).splitlines()
    assert re.fullmatch(rf"{store.n_samples:,} people, [\d,]+ records, 2 measured traits; genotypes 0\.0 GB in memory", said[0])
    assert re.fullmatch(rf"{store.n_samples:,} people, [\d,]+ records, 1 yes/no trait; genotypes 0\.0 GB in memory", said[4])
    assert re.search(r"[Oo]n \d+ processors?\b", said[1]) and said[3].endswith("That is room for all 2 at once.")
    assert fit_memory.PROCESS_BYTES / GB < float(re.match(r"one trait after the other, however many: (\d+\.\d) GB", said[2])[1])
    # With less than a tenth to spare the genotypes go to a file, but not where that would lie in memory too.
    least = needed_memory(request)
    assert least is not None
    tight = dataclasses.replace(request, budget=dataclasses.replace(request.budget, host_bytes=least))
    for in_memory, place in ((False, "a file, for memory has no room for them beside a trait; that takes about a tenth longer"), (True, "memory")):
        monkeypatch.setattr(stage2_wiring, "on_memory", lambda _folder, answer=in_memory: answer)
        assert [line.split(" GB in ")[1] for line in memory_report(tight).splitlines() if "genotypes" in line] == [place, place]


def test_a_folder_in_memory_is_counted_with_all_that_a_fit_writes_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The folder lies on a disk here, where its files can be told from the fit's own memory. A nameless one counts for as long as its array is there."""
    store, covariate, trait, genetic = trait_store(tmp_path / "store", 7, counts=(2_000, 1_000))
    work, nameless, counted, held, ended = tmp_path / "work", dict[int, int](), [0], [0], threading.Event()
    real, count = trait_fit._filed, fit_memory.folder_bytes

    def filed(*asked: Any) -> np.ndarray:
        array = real(*asked)
        file = array.base  # what every view of it holds
        nameless[id(file)] = array.nbytes
        weakref.finalize(file, nameless.pop, id(file))
        return array

    def written() -> int:
        total = sum(list(nameless.values()))
        for place, _folders, files in os.walk(work):
            for name in files:
                with contextlib.suppress(FileNotFoundError):
                    total += os.stat(Path(place) / name).st_size
        return total

    def watch() -> None:
        while not ended.wait(0.002):
            held.append(max(held.pop(), written()))

    for module in (trait_fit, learned_fit):
        monkeypatch.setattr(module, "_filed", filed)
    monkeypatch.setattr(stage2_wiring, "on_memory", lambda _folder: True)
    monkeypatch.setattr(fit_memory, "folder_bytes", lambda *asked: counted.append(max(counted.pop(), count(*asked))) or count(*asked))
    everybody = np.ones(store.n_samples, dtype=bool)
    values = np.column_stack([trait, genetic + np.random.default_rng(1).permutation(trait - genetic)])
    request = trait_request(
        store, covariate, trait, everybody, work, targets=values, training=np.ones(values.shape, dtype=bool), covariate_columns=np.ones((2, 1), dtype=bool), model_names=("a", "b"),
        trait_types=(TraitType.QUANTITATIVE,) * 2,
    )
    watching = threading.Thread(target=watch)
    watching.start()
    try:
        assert fit(request) is not None
    finally:
        ended.set()
        watching.join()
    assert "GB with the result's folder on a disk, for here that lies in memory" in capsys.readouterr().err
    print(f"in the folder at most {held[0]:,} bytes, counted {counted[0]:,}")
    assert 0 < held[0] <= counted[0]
    store.close()


def test_a_fit_from_the_file_is_the_one_from_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    training, found = np.arange(store.n_samples) % 5 != 0, {}
    for in_memory in (True, False):
        monkeypatch.setattr(stage2_wiring, "placed", lambda size, *_others, answer=in_memory: size._replace(on_memory=answer))
        monkeypatch.setattr(stage2_wiring, "on_memory", lambda _folder: False)
        found[in_memory] = fit(trait_request(store, covariate, trait, training, tmp_path / f"work{in_memory}"))
        assert ("genotypes 0.0 GB in memory" in capsys.readouterr().err) == in_memory
    np.testing.assert_array_equal(found[True].scoring[0].coefficients, found[False].scoring[0].coefficients)
    np.testing.assert_array_equal(found[True].noise_variance, found[False].noise_variance)
    store.close()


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
