"""The count of a fit's memory: against the arrays it counts, and what it says and does on a machine that is too small."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import fit_memory
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.fit_memory import GB, FitSize, Learning, learned_bytes, learned_within, require_learned
from sv_pgs.fit_model import cohort_request, memory_report
from sv_pgs.memory_broker import TooLittleMemory
from tests.stores import trait_store

SIZE = FitSize(people=20_000, covariates=12, genotypes=5 * 10**9, table=10**9, chromosomes=(300_000, 200_000), threads=16)
LEARNING = Learning(starts=2, chains=4, columns=12, sampling=32)


def test_a_machine_that_is_too_small_is_told_what_would_fit() -> None:
    needed = learned_bytes(SIZE, LEARNING)
    require_learned(SIZE, LEARNING, needed)
    with pytest.raises(TooLittleMemory, match=r"What would fit: a machine with \d+ GB free$") as refusal:
        require_learned(SIZE, LEARNING, needed - 1)
    require_learned(SIZE, LEARNING, int(re.search(r"(\d+) GB free$", str(refusal.value))[1]) * GB)


def test_the_memory_grows_with_all_that_a_fit_holds() -> None:
    least = learned_bytes(SIZE, LEARNING)
    sizes = [
        SIZE._replace(people=40_000), SIZE._replace(genotypes=6 * 10**9), SIZE._replace(table=2 * 10**9), SIZE._replace(covariates=20), SIZE._replace(threads=32),
        SIZE._replace(chromosomes=(300_000, 200_000, 100_000)), SIZE._replace(sets=5),
    ]
    more = [LEARNING._replace(starts=3), LEARNING._replace(chains=32), LEARNING._replace(columns=20), LEARNING._replace(sampling=64), LEARNING.of(2)]
    assert all(learned_bytes(size, LEARNING) > least for size in sizes) and all(learned_bytes(SIZE, own) > least for own in more)
    assert learned_bytes(SIZE._replace(tables=False), LEARNING) < least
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
        covariate_columns=np.ones((3, 1), dtype=bool), targets=np.column_stack([trait] * 3), training=np.ones((store.n_samples, 3), dtype=bool),
        model_names=np.array(["a", "b", "c"]), trait_types=np.array(["quantitative"] * 3),
    )
    said = memory_report(cohort_request(store.root, tmp_path / "cohort.npz", tmp_path / "work", detect_compute_budget())).splitlines()
    assert re.fullmatch(rf"{store.n_samples:,} people, [\d,]+ records, 3 measured traits; genotypes 0\.0 GB in the run's folder", said[0])
    assert re.fullmatch(r"all of it runs on \d+ processors?(, none of it on a graphics card)?", said[1])
    assert fit_memory.PROCESS_BYTES / GB < float(re.fullmatch(r"one trait after the other, however many: (\d+\.\d) GB", said[2])[1])
