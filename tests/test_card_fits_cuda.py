"""Traits fitted side by side on cards (``sv_pgs/card_fits.py``): each is the trait it is alone, and the processors' own within the chains' error."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.stats import mannwhitneyu

from sv_pgs import card_sampler, effect_law, law_learning, posterior_chains
from sv_pgs.binary_likelihood import BernoulliSites
from sv_pgs.card_sampler import CardSampler
from sv_pgs.covariates import shared_covariates
from sv_pgs.law_learning import CHAINS, PASSES, STARTS, CardStarts, Starts
from sv_pgs.memory_broker import memory_scope
from sv_pgs.shared_codes import TrainingCodes
from sv_pgs.side_by_side import StreamedDualSource, side_by_side
from sv_pgs.stage2_wiring import stage2_source
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from sv_pgs.trait_data import DualGaussian, Trait, moment_starts, moments_on_log_odds
from tests.budgets import cpu_budget, detected_cards
from tests.stores import SAMPLES, TRAINING, WORKSPACE_BYTES, trait_store, training_statistics

pytestmark = pytest.mark.cuda

RECORDS = 700, 500

AVERAGED = 2, 4
"""The reads that don't count and those that do for a yes/no trait's effects."""

ON_CARDS = pytest.mark.parametrize("cards", [1, pytest.param(2, marks=pytest.mark.cuda(2))])
YES_NO = pytest.mark.parametrize("yes_no", (False, True))


@pytest.fixture(autouse=True)
def _several_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(card_sampler, "PIECE", 256)


class Made:
    """Three measured traits, as Stage 0 leaves them, with their genotypes ``on`` the host or on cards. Everybody has the first, a twentieth of the people lack the second, and the third was measured
    in people of one kind only, whom a covariate tells apart, which is the same for all of them. As in a fit, each trait's covariates are in the basis that its own people give. ``yes_no``: those with the
    largest values have a disease each."""

    def __init__(self, root: Path, cards: int, yes_no: bool = False) -> None:
        store, covariate, target, self.genetic = trait_store(root, 7, counts=RECORDS)
        noise = np.random.default_rng(3).standard_normal((2, SAMPLES))
        traits = np.column_stack([target, 0.6 * self.genetic - 0.2 * covariate + 0.8 * noise[0], 0.3 * covariate + noise[1]])
        if yes_no:
            traits = (traits > np.diagonal(np.quantile(traits, (0.7, 0.9, 0.6), axis=0))).astype(np.float64)
        beside = np.column_stack([covariate, covariate < 0.3])
        self.statistics, self.traits = training_statistics(store, beside, traits), traits[:TRAINING]
        self.count = self.statistics.active_rows.size
        self.counted = np.column_stack([np.ones(TRAINING), noise[0, :TRAINING] < 1.64, beside[:TRAINING, 1]]).astype(np.float64)
        adjusted = shared_covariates(np.column_stack([np.ones(TRAINING), beside[:TRAINING]]), np.ones((3, 3), dtype=bool), self.counted > 0.0)
        self.adjusted = [own for own, _coefficients in adjusted]
        assert [own.columns.size for own in self.adjusted] == [3, 3, 2]
        assert np.all(self.counted.mean(axis=0) > [0.99, 0.9, 0.3]) and self.counted[:, 2].mean() < 0.8
        moments, codes = moment_starts(self.statistics, np.zeros(self.count)), TrainingCodes(store, np.arange(store.n_variants), np.arange(TRAINING))
        self.labels = traits[:TRAINING].T if yes_no else [None] * 3
        self.starting = [
            moment if own is None else moments_on_log_odds(moment, BernoulliSites.start(own, counted > 0.0))
            for moment, own, counted in zip(moments, self.labels, self.counted.T, strict=True)
        ]
        self.on = {
            "host": StreamedDualSource(StoreGenotypeBlockSource.from_statistics(codes, self.statistics, cpu_budget(), WORKSPACE_BYTES)),
            "cards": stage2_source(codes, self.statistics, detected_cards(cards), WORKSPACE_BYTES),
        }
        *frequencies, other = np.random.default_rng(4).choice([-0.5, 0.5], (4, self.count))
        self.columns, self.base = [effect_law.OwnColumns(own, other[:, None]) for own in frequencies], np.zeros(self.count)

    def trait(self, trait: int, source: Any) -> Trait:
        own = self.counted[:, [trait]]
        gaussian = DualGaussian(source=source, training=own, targets=self.traits[:, [trait]] * own, covariates=self.adjusted[trait])
        return Trait.of(gaussian, self.statistics, self.starting[trait], labels=self.labels[trait])

    def starts(self, trait: int, source: Any) -> Starts | CardStarts:
        return law_learning._begun(self.trait(trait, source), self.columns[trait], self.base, len(STARTS), CHAINS, PASSES, 3)

    def numbers(self, trait: int) -> list[np.ndarray]:
        return [effect_law.start(name, self.starting[trait].mean_variance, self.columns[trait].shape[1]) for name in STARTS]

    def learnt(self, trait: int, source: Any) -> dict[str, np.ndarray]:
        """The trait's fit as ``learned_fit`` has it, in few rounds; a yes/no trait's effects are averaged where they were learned."""
        learned = law_learning.learn(self.trait(trait, source), self.columns[trait], self.base, seed=3, rounds=12, share=2)
        found = {"numbers": np.stack([own["numbers"] for own in learned.laws]), "effects": learned.chains.held()["chains"]["effect"].copy()}
        if self.labels[trait] is None:
            return found | self._sampled(learned.chains)
        return found | {"averages": law_learning.averaged(learned.chains, *AVERAGED), "log odds": learned.chains.explained()}

    def given(self, trait: int, source: Any, seed: int = 3, draws: int = 64) -> dict[str, np.ndarray]:
        """The trait's posterior under a law that is given."""
        law = effect_law.nodes_of(self.numbers(trait)[0], self.columns[trait], self.base)
        return self._sampled(law_learning.under(self.trait(trait, source), law, seed=seed), seed, draws)

    def _sampled(self, chains: Any, seed: int = 3, count: int = 64) -> dict[str, np.ndarray]:
        draws = np.full((self.count, count), np.nan, dtype=np.float32)
        found = posterior_chains.sample_further(chains, draws, seed)
        return {"draws": draws, "noise": np.array(found.noise)} | {name: getattr(found, name) for name in ("mean", "variance", "positive")}

    def beside(self, traits: Sequence[int], fitted: Callable[[int, Any], dict[str, np.ndarray]], on: str = "cards") -> dict[int, dict[str, np.ndarray]]:
        found: dict[int, dict[str, np.ndarray]] = {}
        side_by_side(self.on[on], traits, len(traits), lambda trait, seat: found.update({trait: fitted(trait, seat)}))
        return found


def _same(one: dict[str, np.ndarray], other: dict[str, np.ndarray]) -> None:
    for name in one:
        assert np.isfinite(one[name]).all()
        np.testing.assert_array_equal(one[name], other[name], err_msg=name)


@ON_CARDS
@YES_NO
def test_a_trait_is_beside_others_the_trait_it_is_alone_and_they_are_read_together(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cards: int, yes_no: bool) -> None:
    reads, once = [], CardSampler.read
    monkeypatch.setattr(posterior_chains, "LONGEST", posterior_chains.READS_ON)  # so that every trait has as many
    monkeypatch.setattr(CardSampler, "read", lambda sampler, *asked, **more: (reads.append(sampler), once(sampler, *asked, **more))[1])
    with memory_scope(detected_cards(cards)):
        made = Made(tmp_path / "store", cards, yes_no)
        together = made.beside(range(3), made.learnt)
        count = len(reads)
        alone = made.learnt(1, made.on["cards"])
    assert count == len(reads) - count == cards * (1 + 12 + sum(AVERAGED if yes_no else (posterior_chains.READS_ON,)))
    _same(alone, together[1])


def _by_chain(trait: Trait, draws: np.ndarray) -> np.ndarray:
    """Four numbers of whole chains, averaged over their states [number][chain]: the log of the effects' squares added up, how much of these the largest have, the target's product with the score and
    what the score leaves of the target. Two chains in a row began at the same place and can share their random numbers, so only the first of them is here."""
    effects = draws.astype(np.float64)
    squares, scores = np.sum(effects**2, axis=0), np.asarray(trait.explained(effects))
    each = np.stack([np.log(squares), np.log(np.sum(effects**4, axis=0) / squares**2), scores @ trait.target, np.sum((trait.target - scores) ** 2, axis=1)])
    return each.reshape(len(each), -1, posterior_chains.CHAINS).mean(axis=1)[:, ::2]


@ON_CARDS
def test_the_posterior_under_a_given_law_is_the_processors_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cards: int) -> None:
    """Beside four of the processors' runs: by the ranks of its chains' own numbers, by each record's mean and by the noise. Measured on twelve of the processors' runs with other random numbers: chance
    breaks the ranks' bar in .75 % of comparisons, and a law under which records act twice as often in all of them. The farthest that a record's mean was from another run's is 1.52 posterior deviations, and a
    noise .015 in the log. The bar of 3 for a record was chosen by hand, after a card had been 5.1 off."""
    monkeypatch.setattr(posterior_chains, "READS_ON", 128)  # more than the longest stretch, so all have as many
    with memory_scope(detected_cards(cards)):
        made = Made(tmp_path / "store", cards)
        runs = [made.beside(range(3), partial(made.given, seed=seed, draws=1_024), "host" if seed < 7 else "cards") for seed in range(3, 8)]
        chains = [[_by_chain(made.trait(trait, made.on["host"]), run[trait]["draws"]) for run in runs] for trait in range(3)]
    found, good = [], []
    for trait, (*theirs, its) in enumerate(chains):
        ranks = mannwhitneyu(its, np.concatenate(theirs, axis=1), axis=1).pvalue
        means, variances, noises = (np.stack([run[trait][name] for run in runs]) for name in ("mean", "variance", "noise"))
        apart = np.abs(means[-1] - means[:-1].mean(axis=0)) / np.sqrt(variances[:-1].mean(axis=0))
        farthest, noise = int(apart.argmax()), abs(float(np.log(noises[-1] / noises[:-1].mean())))
        by_chain = runs[-1][trait]["draws"][farthest].reshape(-1, posterior_chains.CHAINS).mean(axis=0)
        found += [
            (trait, "chance of the ranks", *ranks.tolist()), (trait, "noise", noise), (trait, "root mean square of the means", float(np.sqrt(np.mean(apart**2)))),
            (trait, "farthest record", farthest, float(apart[farthest]), "each run's mean", means[:, farthest].tolist(), "variance", variances[:, farthest].tolist(), "the card's chains", by_chain.tolist()),
        ]
        good.append(ranks.min() >= 0.0005 and apart.max() <= 3.0 and noise <= 0.02)
    print("trait, what, and how far the card is from four of the processors' runs:", *found, sep="\n")
    assert all(good), found


@pytest.mark.parametrize(("trait", "yes_no"), [(0, False), (2, False), (0, True)])
def test_the_slopes_on_a_card_are_the_processors_own(tmp_path: Path, trait: int, yes_no: bool) -> None:
    """On average over many reads under the same laws, and by the whole genome: the two have other pieces."""
    with memory_scope(detected_cards(1)):
        made, reads, found = Made(tmp_path / "store", 1, yes_no), 200, {}
        for on, source in made.on.items():
            starts = made.starts(trait, source)
            starts.hold_at(made.numbers(trait))
            for _read in range(20):
                starts.read()
            starts.turn()
            whole, parts, slopes = range(len(starts.stretches)), effect_law.pieces_of(len(starts.stretches)), []
            for _read in range(reads):
                starts.read(whole)
                slopes.append([np.sum([stretch.sum(axis=1) for stretch in own], axis=0) for own in starts.slopes(whole, parts)])
            found[on] = np.array(slopes)  # [read, start, half, number]
    error = np.sqrt(sum(own.var(axis=0) for own in found.values()) / reads)
    apart = (found["cards"].mean(axis=0) - found["host"].mean(axis=0)) / error
    print("slopes apart in standard errors", apart)
    # One read is like the one before it to some extent, which these standard errors leave out.
    assert np.abs(apart).max() <= 8.0


@ON_CARDS
@YES_NO
def test_a_trait_goes_on_elsewhere_from_what_was_held(tmp_path: Path, cards: int, yes_no: bool) -> None:
    """While it learns and while it samples, also where the others there are a read behind. What it brings along changes nothing for them."""
    with memory_scope(detected_cards(cards)):
        made = Made(tmp_path / "store", cards, yes_no)
        first = made.starts(1, made.on["cards"])
        first.hold_at(made.numbers(1))
        first.read()
        first.turn()
        first.read(first.rounds(2, first.parts(1)[0])[1])
        learning = first.held()

        def ended(starts: CardStarts) -> dict[str, np.ndarray]:
            starts.hold_at(made.numbers(1))
            starts.read(starts.rounds(2, starts.parts(1)[0])[0])
            explained = starts.explained()
            starts.turn()
            effects, chains, noise = starts.held()["chains"]["effect"].copy(), starts.copied(posterior_chains.CHAINS, PASSES), np.full(posterior_chains.CHAINS, 1.0 if yes_no else 0.8)
            chains.read(noise)
            sampling = chains.held()
            chains.restart()
            chains.go_on(**sampling)
            chains.read(noise)
            found = {"noise": starts.noise, "explained": explained, "effects": effects, "averages": chains.averages(), "states": chains.states(), "above": chains.above()}
            return found if yes_no else found | {"measured": chains.measured([])}

        def beside(trait: int, seat: Any) -> dict[str, np.ndarray]:
            starts = made.starts(trait, seat)
            starts.hold_at(made.numbers(trait))
            if trait == 1:
                starts.go_on(**learning)
            else:
                starts.read(starts.rounds(2, starts.parts(1)[0])[1])
            return ended(starts)

        together = made.beside(range(3), beside)
        _same(ended(first), together[1])
        _same(made.beside([0], beside)[0], together[0])
