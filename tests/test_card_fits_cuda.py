"""Traits fitted side by side on cards (``sv_pgs/card_fits.py``): each is the trait it is alone, and the processors' own within the chains' error."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sv_pgs import card_sampler, effect_law, law_learning, posterior_chains
from sv_pgs.binary_likelihood import BernoulliSites
from sv_pgs.card_sampler import CardSampler
from sv_pgs.dual_solve import DualGaussian, StreamedDualSource
from sv_pgs.full_data_fit import _FullDataMeanField, moment_starts, moments_on_log_odds
from sv_pgs.law_learning import CHAINS, PASSES, STARTS, CardStarts, Starts, Trait
from sv_pgs.memory_broker import memory_scope
from sv_pgs.shared_covariates import shared_covariates
from sv_pgs.side_by_side import side_by_side
from sv_pgs.stage2_wiring import stage2_source
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from sv_pgs.training_codes import TrainingCodes
from tests.budgets import cpu_budget
from tests.stores import DRAWS, SAMPLES, TRAINING, WORKSPACE_BYTES, trait_store, training_statistics
from tests.test_sweep_models_cuda import _cuda_budget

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
        self.moments, codes = moment_starts(self.statistics, np.zeros(self.count)), TrainingCodes(store, np.arange(store.n_variants), np.arange(TRAINING))
        self.labels = traits[:TRAINING].T if yes_no else [None] * 3
        self.starting = [
            moment if own is None else moments_on_log_odds(moment, BernoulliSites.start(own, counted > 0.0))
            for moment, own, counted in zip(self.moments, self.labels, self.counted.T, strict=True)
        ]
        self.on = {
            "host": StreamedDualSource(StoreGenotypeBlockSource.from_statistics(codes, self.statistics, cpu_budget(), WORKSPACE_BYTES)),
            "cards": stage2_source(codes, self.statistics, _cuda_budget(cards), WORKSPACE_BYTES),
        }
        *frequencies, other = np.random.default_rng(4).choice([-0.5, 0.5], (4, self.count))
        self.columns, self.base = [effect_law.OwnColumns(own, other[:, None]) for own in frequencies], np.zeros(self.count)

    def main(self, trait: int, source: Any) -> Any:
        own = self.counted[:, [trait]]
        gaussian = DualGaussian(source=source, training=own, targets=self.traits[:, [trait]] * own, covariates=self.adjusted[trait])
        return _FullDataMeanField(gaussian, self.statistics, None, DRAWS, WORKSPACE_BYTES, 1, np.array([self.moments[trait].noise]))

    def starts(self, trait: int, source: Any) -> Starts | CardStarts:
        own = Trait.of(self.main(trait, source), self.starting[trait].noise, labels=self.labels[trait])
        return law_learning._begun(own, self.columns[trait], self.base, len(STARTS), CHAINS, PASSES, 3)

    def numbers(self, trait: int) -> list[np.ndarray]:
        return [effect_law.start(name, self.starting[trait].mean_variance, self.columns[trait].shape[1]) for name in STARTS]

    def learnt(self, trait: int, source: Any) -> dict[str, np.ndarray]:
        """The trait's fit as ``learned_fit`` has it, in few rounds; a yes/no trait's effects are averaged where they were learned."""
        learned = law_learning.learn(self.main(trait, source), self.starting[trait], self.columns[trait], self.base, labels=self.labels[trait], seed=3, rounds=12, share=2, again=0)
        found = {"numbers": np.stack([own["numbers"] for own in learned.laws]), "means": learned.means}
        if self.labels[trait] is None:
            return found | self._sampled(learned.chains)
        return found | {"averages": law_learning.averaged(learned.chains, *AVERAGED), "log odds": learned.chains.explained()}

    def given(self, trait: int, source: Any, seed: int = 3) -> dict[str, np.ndarray]:
        """The trait's posterior under a law that is given."""
        law = effect_law.nodes_of(self.numbers(trait)[0], self.columns[trait], self.base)
        return self._sampled(law_learning.under(self.main(trait, source), self.starting[trait], law, seed=seed), seed)

    def _sampled(self, chains: Any, seed: int = 3) -> dict[str, np.ndarray]:
        draws = np.full((self.count, 64), np.nan, dtype=np.float32)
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
    monkeypatch.setattr(CardSampler, "read", lambda sampler, *asked, **more: (reads.append(sampler), once(sampler, *asked, **more))[1])
    with memory_scope(_cuda_budget(cards)):
        made = Made(tmp_path / "store", cards, yes_no)
        together = made.beside(range(3), made.learnt)
        count = len(reads)
        alone = made.learnt(1, made.on["cards"])
    assert count == len(reads) - count == cards * (1 + 12 + sum(AVERAGED if yes_no else (posterior_chains.BURN, posterior_chains.READS)))
    _same(alone, together[1])


@ON_CARDS
def test_the_posterior_under_a_given_law_is_the_processors_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cards: int) -> None:
    """By root mean square, no further from it than twice what lies between the processors' own and that with other random numbers."""
    monkeypatch.setattr(posterior_chains, "READS", 128)
    with memory_scope(_cuda_budget(cards)):
        made = Made(tmp_path / "store", cards)
        host, card = (made.beside(range(3), made.given, on) for on in ("host", "cards"))
        again = made.beside(range(3), partial(made.given, seed=4), "host")
    off, units = [], {"mean": lambda own: np.sqrt(own["variance"]), "variance": lambda own: own["variance"], "positive": lambda own: 1.0}
    for trait, own in host.items():
        for name, unit in units.items():
            apart = [np.abs(other[trait][name] - own[name]) / unit(own) for other in (card, again)]
            off.append((trait, name, *(float(np.sqrt(np.mean(each**2))) for each in apart), *(float(each.max()) for each in apart)))
        off.append((trait, "noise", *(abs(float(np.log(other[trait]["noise"] / own["noise"]))) for other in (card, again))))
    print("trait, what, how far the card's and the processors' second are from their first, and the farthest record of each:", *off, sep="\n")
    assert all(apart <= (0.02 if name == "noise" else 2.0 * chance) for _trait, name, apart, chance, *_farthest in off), off


@pytest.mark.parametrize(("trait", "yes_no"), [(0, False), (2, False), (0, True)])
def test_the_slopes_on_a_card_are_the_processors_own(tmp_path: Path, trait: int, yes_no: bool) -> None:
    """On average over many reads under the same laws, and by the whole genome: the two have other pieces."""
    with memory_scope(_cuda_budget(1)):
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
    with memory_scope(_cuda_budget(cards)):
        made = Made(tmp_path / "store", cards, yes_no)
        first = made.starts(1, made.on["cards"])
        first.hold_at(made.numbers(1))
        first.read()
        first.turn()
        first.read(first.rounds(2, first.parts(1)[0])[1], keep=True)
        learning = first.held()

        def ended(starts: CardStarts) -> dict[str, np.ndarray]:
            starts.hold_at(made.numbers(1))
            starts.read(starts.rounds(2, starts.parts(1)[0])[0], keep=True)
            explained = starts.explained()
            starts.turn()
            means, chains, noise = starts.means(), starts.copied(posterior_chains.CHAINS, PASSES), np.full(posterior_chains.CHAINS, 1.0 if yes_no else 0.8)
            chains.read(noise)
            sampling = chains.held()
            chains.restart()
            chains.go_on(**sampling)
            chains.read(noise)
            found = {"noise": starts.noise, "explained": explained, "means": means, "averages": chains.averages(), "states": chains.states(), "above": chains.above()}
            return found if yes_no else found | {"measured": chains.measured([])}

        def beside(trait: int, seat: Any) -> dict[str, np.ndarray]:
            starts = made.starts(trait, seat)
            starts.hold_at(made.numbers(trait))
            if trait == 1:
                starts.go_on(**learning)
            else:
                starts.read(starts.rounds(2, starts.parts(1)[0])[1], keep=True)
            return ended(starts)

        together = made.beside(range(3), beside)
        _same(ended(first), together[1])
        _same(made.beside([0], beside)[0], together[0])
