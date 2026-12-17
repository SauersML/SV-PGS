"""The count of a fit's memory: against the arrays it counts, and what it says and does on a machine that is too small."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.card_sampler import laid_out_bytes, sampler_bytes, traits_within
from sv_pgs import fit_memory
from sv_pgs.annotation_design import annotation_design, frequency_annotation, most_columns
from sv_pgs.cli import main
from sv_pgs.fit_memory import GB, FitSize, peak_bytes, places_within, require
from sv_pgs.full_data_fit import MODE_ORDERS
from sv_pgs.memory_broker import TooLittleMemory
from sv_pgs.piece_sweeps import table_bytes
from tests.stores import trait_store

SIZE = FitSize(people=20_000, covariates=12, genotypes=5 * 10**9, table=10**9, annotations=20, chromosomes=(300_000, 200_000), threads=16)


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
    assert re.fullmatch(rf"{store.n_samples:,} people, [\d,]+ records, 3 traits, {MODE_ORDERS} orders each; genotypes 0\.0 GB", said[0])
    assert fit_memory.PROCESS_BYTES / GB < float(re.fullmatch(r"one trait after the other, however many: (\d+\.\d) GB", said[1])[1])


@pytest.mark.parametrize("cards", [1, 4])
def test_as_many_traits_are_sampled_at_once_as_the_smallest_card_has_room_for(cards: int) -> None:
    size = dict(people=100_000, records=1_000_000, covariates=12, chains=8, sets=1)
    needed = lambda traits: laid_out_bytes(100_000, 1_000_000, 12, 8 * traits, cards) + sampler_bytes(traits=traits, cards=cards, **size)
    assert [traits_within(needed(traits) + more, 100, cards=cards, **size) for traits in (1, 37) for more in (-1, 0)] == [0, 1, 36, 37]
    assert traits_within(needed(100), 5, cards=cards, **size) == 5
