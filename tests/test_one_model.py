"""Every step of the chain of ``benchmarks.prior_study.one_model`` leaves the posterior that its docstring says as it is: everything is drawn from the prior and the data from that, one step is then taken many times
over, and no mean may move, neither of what is unknown nor of how it fits the data. (Geweke 2004, Joint distribution tests of posterior simulators, but one step at a time: in a whole sweep the right steps
hide a wrong one.) A mistake that moves a mean by .01 shows; six were built in on purpose, and the one that stayed unseen, in the way back of the laws' step, moved none by more than .005."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from benchmarks import run, summarize
from benchmarks.prior_study import one_model
from benchmarks.prior_study.one_model import DIFFER, INHERITED, NODES, SHARES, TABLES, Chain, Data, laws, settings, table
from sv_pgs.effect_law import MATTERS, WIDTHS

BLOCKS, SIZE, TRAITS, COLUMNS = 2, 6, 3, 1
WIDE = np.array([1.0, 0.8, 0.4])


def _data(rng: np.random.Generator) -> Data:
    distance = np.abs(np.subtract.outer(np.arange(SIZE), np.arange(SIZE)))
    gram = np.stack([0.5**distance, 0.8**distance])
    columns = rng.standard_normal((BLOCKS * SIZE, COLUMNS))
    errors = np.array([[1.0, 0.4, 0.0], [0.4, 1.0, 0.3], [0.0, 0.3, 1.0]])
    return Data(gram, np.ones((BLOCKS * SIZE, TRAITS)), np.array([2.0, 1.5, 1.0]), errors, columns)


def _scores(data: Data, effects: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    noise = np.einsum("bij,bjt->bit", np.linalg.cholesky(data.gram), rng.standard_normal((BLOCKS, SIZE, TRAITS))) @ np.linalg.cholesky(data.errors).T
    return (np.einsum("bij,bjt->bit", data.gram, effects.reshape(BLOCKS, SIZE, TRAITS)) * data.reach + noise).reshape(-1, TRAITS)


def _beforehand(chain: Chain, rng: np.random.Generator) -> None:
    """Everything in the ``chain`` from the prior."""
    def width(column: bool, share: float) -> int:
        chances = MATTERS if column else MATTERS * DIFFER[1:] / MATTERS[DIFFER[1:]].sum()
        return 1 + int(rng.choice(MATTERS.size, p=chances)) if not column or rng.random() < share else 0

    traits, count = TRAITS, COLUMNS
    for own in chain.crowds:
        shares = rng.random(2)
        for i in range(3 + count):
            column, unit = i >= 3, 1.0 if i >= 3 else chain.wide[i]
            spread, around = width(column, shares[1]), width(column, shares[1])
            chain.spread[own, i], chain.odd[own, i] = spread, len(own) > 1 and rng.random(len(own)) < shares[0]
            if column:
                chain.width[own, i - 3] = around
            for d in ((i, i + count) if column else (i,)):
                middle = chain.alone[own[0], d] + (WIDTHS[around] if column else unit) * rng.standard_normal()
                chain.middle[own, d] = middle
                chain.numbers[own, d] = np.where(chain.odd[own, i], chain.alone[own, d] + unit * rng.standard_normal(len(own)), middle + WIDTHS[spread] * unit * rng.standard_normal(len(own)))
        chain.shares[own] = shares
    if chain.relations:
        chain.often, chain.square = rng.beta(1.0, traits - 1.0), 0.125 / rng.gamma(0.5)
        chain.centre = np.sqrt(chain.square) * rng.standard_normal()
        chain.weight = np.tril(np.where(rng.random((traits, traits)) < chain.often, chain.centre + np.sqrt(chain.square) * rng.standard_normal((traits, traits)), 0.0), -1)
        chain.inherited[:] = np.where(rng.random(traits) < 0.5, 0, rng.integers(1, INHERITED.size, traits))
        chain.inherited[0], chain.private[:] = 0, rng.random(traits)
    chances, variance, _factors = laws(chain.numbers, chain.data.columns)
    sizes = np.exp(np.exp(chain.numbers[:, 2]) * rng.choice(NODES, chances.shape, p=SHARES)) * variance
    new = np.where(rng.random(chances.shape) < chances * chain.parts, np.sqrt(sizes) * rng.standard_normal(chances.shape), 0.0)
    alone = rng.random(chances.shape) < chain.private
    chain.effect[:] = np.hstack([np.where(alone, 0.0, new), np.where(alone, new, 0.0)]) if chain.relations else new
    chain.field[:] = np.einsum("bij,bju->biu", chain.data.gram, chain.effect.reshape(BLOCKS, SIZE, -1)).reshape(chain.field.shape)


def _seen(chain: Chain) -> np.ndarray:
    """Bounded functions of the whole state, so that every mean exists."""
    effects = chain.effect @ chain.made.T
    return np.concatenate([
        np.tanh(0.5 * (chain.numbers - chain.alone)).ravel(), np.tanh(0.5 * (chain.middle - chain.alone)).ravel(), np.tanh(0.5 * (chain.numbers - chain.alone)).ravel() ** 2, chain.odd.mean(axis=0),
        chain.spread.mean(axis=0) / WIDTHS.size, chain.width.mean(axis=0) / WIDTHS.size, (chain.spread[:, 3:] > 0).mean(axis=0), (chain.width > 0).mean(axis=0), chain.shares.mean(axis=0),
        (chain.effect != 0.0).mean(axis=0), np.tanh(np.square(effects).sum(axis=0)), np.tanh((effects[:, 0] * effects[:, 1:].T).sum(axis=1)), np.tanh(chain.weight[np.tril_indices(TRAITS, -1)]),
        (chain.weight[np.tril_indices(TRAITS, -1)] != 0.0).astype(float), [chain.often, np.tanh(chain.centre), np.tanh(chain.square)], INHERITED[chain.inherited], chain.inherited > 0, chain.private,
    ])


def _fits(chain: Chain) -> np.ndarray:
    """How each trait's effects fit its score, and how two traits' residuals go together."""
    data, effects = chain.data, chain.effect @ chain.made.T
    left = (data.score - np.einsum("bij,bjt->bit", data.gram, effects.reshape(BLOCKS, SIZE, TRAITS)).reshape(-1, TRAITS) * data.reach).reshape(BLOCKS, SIZE, TRAITS)
    together = np.einsum("bit,bij,bju->tu", left, np.linalg.inv(data.gram), left) / (BLOCKS * SIZE)
    return np.concatenate([together[np.triu_indices(TRAITS)], np.tanh(np.einsum("jt,jt->t", effects, left.reshape(-1, TRAITS)) / 3.0)])


def _together(chain: Chain) -> np.ndarray:
    """Each trait's law and its effects together: a step that draws the one without looking at the other changes no average of either alone."""
    effect, columns = chain.new.T, chain.data.columns
    law, acts = np.tanh(0.5 * (chain.numbers - chain.alone)), (effect != 0.0).astype(float)
    share, large = acts.mean(axis=0), np.tanh(0.5 * np.log(np.square(effect).sum(axis=0) + 1e-6))
    lean, heavy = np.tanh(columns.T @ acts).T, np.tanh(columns.T @ np.square(effect)).T
    return np.concatenate([(law * share[:, None]).ravel(), (law * large[:, None]).ravel(), (law[:, 3 : 3 + COLUMNS] * lean).ravel(), (law[:, 3 + COLUMNS :] * heavy).ravel()])


@pytest.mark.slow
@pytest.mark.parametrize("relations", [True, False])
@pytest.mark.parametrize("step", ["draw_effects", "draw_sizes", "draw_relations", "draw_laws", "draw_crowds", "draw_carried"])
def test_a_step_leaves_the_posterior_as_it_is(step: str, relations: bool) -> None:
    if step == "draw_relations" and not relations:
        pytest.skip("no such step")
    rng, repeats, times = np.random.default_rng(5), 10_000, 12
    data = _data(rng)
    chain = Chain(data, np.zeros(TRAITS, dtype=int), relations, 3, wide=WIDE)
    chain.alone[:, 0], chain.alone[:, 1] = -0.5, -1.0  # the prior may not follow from data that change
    chain.seen[:], chain.times = np.eye(3 + 2 * COLUMNS) * 3.0, 1.0
    moved = []
    for _repeat in range(repeats):
        _beforehand(chain, rng)
        chain.data = replace(data, score=_scores(data, chain.effect @ chain.made.T, rng))
        before = np.concatenate([_seen(chain), _fits(chain), _together(chain)])
        for _time in range(times):
            getattr(chain, step)()
        moved.append(np.concatenate([_seen(chain), _fits(chain), _together(chain)]) - before)
    mean, error = np.mean(moved, axis=0), np.std(moved, axis=0) / np.sqrt(repeats)
    apart = mean / np.where(error > 1e-9, error, 1.0)
    worst = np.argsort(np.abs(apart))[-5:]
    print("largest differences in standard errors", apart[worst].round(2), "themselves", mean[worst].round(4), "at", worst, "of", apart.size, "moved", int((error > 1e-9).sum()))
    assert np.abs(apart).max() < 4.5


def test_one_steep_record_does_not_stop_the_laws() -> None:
    chain = Chain(_data(np.random.default_rng(6)), np.arange(TRAITS), False, 3, wide=WIDE)
    steep = np.array([1.0, -0.7, 0.3, 0.9, -0.4])
    chain.seen[:], chain.times = 1e20 * np.outer(steep, steep), 1.0  # one effect far too large for its law
    chain.draw_laws()
    assert np.isfinite(chain.numbers).all()


def test_what_rounding_left_does_not_grow_with_the_effects() -> None:
    chain = Chain(_data(np.random.default_rng(6)), np.arange(TRAITS), False, 3, wide=WIDE)
    chain.effect[0] = 1e-18
    chain.field[:] = 1e-17  # as after effects near 1 that are gone
    for _time in range(5):
        chain.draw_sizes()
    np.testing.assert_allclose(chain.field, np.einsum("bij,bju->biu", chain.data.gram, chain.effect.reshape(BLOCKS, SIZE, -1)).reshape(chain.field.shape), rtol=1e-12)


def test_the_table_counts_a_data_set_once_and_takes_the_slope_of_all_its_traits_together(tmp_path) -> None:
    """The second trait's score is nearly empty, so its own slope of 3 says nothing."""
    name, = settings("half shared records=1000")
    r2 = {"alone": [(0.2, 0.4), (0.4, 0.6)], "one model": [(0.3, 0.5), (0.7, 0.9)]}
    lines = [
        {"setting": name, "seed": seed, "traits": 2, "method": arm, "scores": [
            {"r2": value, "slope": slope, "varies": varies, "inside": 0.9, "apart": 0.01, "strength": 1.0, "seconds": 1.0} for value, slope, varies in zip(values, (1.0, 3.0), (0.999, 0.001))
        ]} for arm, each in r2.items() for seed, values in enumerate(each)
    ]
    lines.append({"setting": name, "seed": 1, "traits": 2, "method": "told", "why": "MemoryError: none left", "seconds": 1.0})
    (tmp_path / "fits.tsv").write_text(summarize.table_text((*run.FITS, *one_model.COLUMNS), run.rows(lines, one_model.COLUMNS)))
    (tmp_path / "columns.tsv").write_text(summarize.table_text(("scenario", "seed", "method", *TABLES["columns"]), ()))
    said = table(tmp_path)
    assert "2 data sets" in said and "| 1 | 0.4000 | 0.6000 |" in said
    assert "| 1 | +0.2000 (0.1000) | +0.0000 (0.0000) |" in said  # .1 and .3 in the two data sets
    assert "slope: alone 1.002; one model 1.002" in said
    assert "left out: told in data set 1" in said


def test_a_setting_that_nobody_has_is_refused() -> None:
    assert len(settings("every sweeps=10")) == len(one_model.SCENARIOS)
    for text in ("half", "half shared record=1000"):
        with pytest.raises(SystemExit):
            settings(text)
