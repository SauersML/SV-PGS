"""The count of a fit's memory: against the arrays it counts, and what it says and does on a machine that is too small."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import fit_memory
from sv_pgs.annotation_design import annotation_design, frequency_annotation, most_columns
from sv_pgs.cli import main
from sv_pgs.fit_memory import GB, FitSize, finished_bytes, once_bytes, peak_bytes, places_within, require
from sv_pgs.memory_broker import TooLittleMemory
from sv_pgs.thin_factors import cohort_directions, direction_bytes
from tests.oracles import DenseDualSource
from tests.stores import trait_store

SIZE = FitSize(people=20_000, covariates=12, genotypes=5 * 10**9, table=10**9, annotations=20, chromosomes=(300_000, 200_000), threads=16)


def test_more_of_anything_never_takes_less() -> None:
    least = peak_bytes(SIZE, 3, 16)
    larger = [
        SIZE._replace(people=40_000), SIZE._replace(covariates=20), SIZE._replace(genotypes=6 * 10**9), SIZE._replace(table=2 * 10**9), SIZE._replace(annotations=30),
        SIZE._replace(chromosomes=(300_000, 200_000, 100_000)), SIZE._replace(threads=32), SIZE._replace(nodes=2 * SIZE.nodes), SIZE._replace(curvature=2 * SIZE.curvature),
    ]
    assert all(peak_bytes(size, 3, 16) > least for size in larger)
    assert peak_bytes(SIZE, 4, 16) > least and peak_bytes(SIZE, 3, 16, 2) > least and peak_bytes(SIZE, 3, 64, 1, 64) > peak_bytes(SIZE, 3, 64)


def test_the_places_are_as_many_as_fit() -> None:
    roomy = peak_bytes(SIZE, 5, 16, 5, 4)
    assert places_within(SIZE, roomy, 5, 16, 5, 4) == (5, 4)
    seats, beside = places_within(SIZE, roomy - 1, 5, 16, 5, 4)
    assert (seats, beside) != (5, 4) and peak_bytes(SIZE, 5, 16, seats, beside) < roomy
    assert places_within(SIZE, 0, 5, 16, 5, 4) == (1, 1)


def test_the_refusal_names_a_number_of_traits_and_a_machine_that_fit() -> None:
    one, ten = (peak_bytes(SIZE, traits, 64) for traits in (1, 10))
    require(SIZE, 10, 64, ten)
    with pytest.raises(TooLittleMemory, match="for 10 traits, one after the other") as refusal:
        require(SIZE, 10, 64, one + 3 * finished_bytes(SIZE, 64))
    traits, machine = (int(number) for number in re.search(r"up to (\d+) traits in one run, or a machine with (\d+) GB free$", str(refusal.value)).groups())
    assert traits == 4 and machine * GB >= ten
    require(SIZE, traits, 64, one + 3 * finished_bytes(SIZE, 64))
    with pytest.raises(TooLittleMemory, match=r"What would fit: a machine with \d+ GB free$"):
        require(SIZE, 10, 64, one - 1)


def test_the_directions_take_no_more_than_counted() -> None:
    generator = np.random.default_rng(3)
    design, covariates = generator.standard_normal((90, 130)), np.ones((90, 1))
    found = cohort_directions(DenseDualSource(design, [(0, 40), (40, 75), (75, 130)]), covariates, [0, 75], 3)
    held = sum(loadings.nbytes for loadings in found.loadings) + sum(middle.nbytes for _blocks, middle in found.middles)
    assert held <= direction_bytes(90, (75, 55), 55) <= 2 * held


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
    assert re.fullmatch(rf"{store.n_samples:,} people, [\d,]+ records, 3 traits; genotypes 0\.0 GB", said[0])
    one, three = (float(re.search(r": (\d+\.\d) GB$", line)[1]) for line in said[1:3])
    assert fit_memory.PROCESS_BYTES / GB < one <= three
