"""A fit on everybody goes on from one on most of them: under its law, from where its chains ended."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import law_learning
from sv_pgs.annotation_design import LawColumns
from sv_pgs.artifact import load_model, save_model
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.effect_law import SavedLaw, nodes_of
from sv_pgs.first_fit import Ended, moved_law
from sv_pgs.fit_model import fit
from sv_pgs.posterior_chains import CHAINS
from tests.budgets import cards_pay_at_any_size, cpu_budget, detected_cards
from tests.stores import trait_request, trait_store
from tests.test_learned_fit import _r2, _scores


def test_a_law_says_the_same_of_every_record_in_the_numbers_of_other_people() -> None:
    rng, records = np.random.default_rng(5), 500
    structural, lengths = rng.random(records) < 0.2, np.exp(rng.normal(6.0, 1.0, records))
    kinds, annotations = {"indel": ~structural & (rng.random(records) < 0.3)}, {"distance": rng.normal(size=records)}
    frequency = rng.uniform(0.01, 0.5, records)

    def columns(variance: np.ndarray, people: int, these: np.ndarray) -> LawColumns:
        return LawColumns.of(
            variance[these], people, np.zeros(these.size), structural[these], lengths[these], {name: own[these] for name, own in kinds.items()}, {name: own[these] for name, own in annotations.items()}, {},
        )

    # The second fit has records that didn't vary in the first, and the others' variances among more people.
    everybody, some = np.arange(records), np.flatnonzero(rng.random(records) < 0.9)
    first_variance, variance = (2.0 * frequency * (1.0 - frequency) * np.exp(0.1 * rng.normal(size=records)) for _fit in range(2))
    first, second = columns(first_variance, 400, some), columns(variance, 500, everybody)
    numbers = rng.normal(size=(2, 4 + 2 * len(first.names)))
    none = np.zeros((2, len(first.names)))
    law = SavedLaw(
        starts=np.array(["few", "many"]), columns=np.array(first.names), means=first.means, spreads=first.spreads, level=np.array([first.level]), numbers=numbers, matters=none,
        factors=np.ones((*none.shape, 3)), prior=np.zeros((len(first.names), 3)), by_round=np.stack([numbers, numbers], axis=1),
    )
    moved = moved_law(law, second)
    # The same sums over an array of another shape, so up to the order they are added in.
    np.testing.assert_allclose(moved.by_round[:, 1], moved.numbers, rtol=1e-12)
    for own, its in zip(numbers, moved.numbers, strict=True):
        # The same people's variances in both, so that only the numbers differ.
        before, after = (nodes_of(told, *law_columns.at(rows, variance[some], 500)) for told, law_columns, rows in ((own, first, np.arange(some.size)), (its, second, some)))
        np.testing.assert_allclose(after.acting[some], before.acting, rtol=1e-9)
        np.testing.assert_allclose(after.log_scale[some, None] + after.log_variance, before.log_scale[:, None] + before.log_variance, atol=1e-9)


@pytest.mark.parametrize("budget", [cpu_budget, pytest.param(lambda: detected_cards(1), marks=pytest.mark.cuda)], ids=["processors", "card"])
def test_the_second_fit_learns_no_law_and_is_as_good_as_one_that_does(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget: Callable[[], ComputeBudget]) -> None:
    cards_pay_at_any_size(monkeypatch)
    store, covariate, trait, genetic = trait_store(tmp_path / "store", 7)
    outside = np.arange(store.n_samples) >= store.n_samples * 4 // 5
    everybody, most = ~outside, ~outside & (np.arange(store.n_samples) % 5 > 0)
    first = fit(trait_request(store, covariate, trait, most, tmp_path / "first", budget=budget()))
    first.certificate["prior_settled"][:] = True  # with so few people it may not have
    save_model(tmp_path / "first_model", first)
    alone = fit(trait_request(store, covariate, trait, everybody, tmp_path / "alone", budget=budget()))

    monkeypatch.setattr(law_learning, "learn", lambda *_arguments, **_options: pytest.fail("the law was learned again"))
    second = fit(trait_request(store, covariate, trait, everybody, tmp_path / "second", budget=budget(), begun=tmp_path / "first_model"))
    law, before = second.hyperparameters[0], first.hyperparameters[0]
    np.testing.assert_allclose(law.matters, before.matters)
    assert law.numbers.shape == before.numbers.shape and second.converged[0] and second.provenance.problem_digest == alone.provenance.problem_digest
    r2 = [_r2(_scores(store, model.scoring[0])[outside], genetic[outside]) for model in (first, alone, second)]
    assert r2[2] > 0.2 and abs(r2[2] - r2[1]) < 0.1, r2


def test_the_chains_begin_where_those_of_the_first_fit_ended_and_only_a_settled_measured_trait_has_that(tmp_path: Path) -> None:
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7)
    save_model(tmp_path / "model", fit(trait_request(store, covariate, trait, np.arange(store.n_samples) % 5 > 0, tmp_path / "work")))
    model = load_model(tmp_path / "model")
    (name,), scoring = model.model_names, model.scoring[0]
    settled = replace(model, certificate=model.certificate | {"prior_settled": np.array([True])})
    # One record of the first fit isn't there, and one that is there is new.
    rows = np.append(scoring.store_rows[1:], scoring.store_rows[-1] + 1)
    stood = Ended.of(settled, name).stood(rows, np.full(rows.size, 50.0))
    assert stood.effects.shape == (CHAINS, rows.size) and not stood.effects[:, -1].any() and stood.noise == model.noise_variance[0]
    last = scoring.posterior_draws.effects[1:, -CHAINS:] / scoring.signed_scales[1:, None]
    np.testing.assert_allclose(stood.effects[:, :-1].T / 50.0, last, rtol=1e-5)

    assert Ended.of(settled, "another trait") is None
    assert Ended.of(replace(model, certificate=model.certificate | {"prior_settled": np.array([False])}), name) is None
