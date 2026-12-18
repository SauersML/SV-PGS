"""A yes/no trait's posterior from its chains, against sums over every state it can have: two records without linkage, few cases and effects so large that people's log odds lie far from the mean."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from sv_pgs import effect_law, law_learning, learned_fit, posterior_chains, store_block_source
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE, BernoulliSites
from sv_pgs.dosage_store import DosageStore
from sv_pgs.posterior_chains import CHAINS, PASSES
from sv_pgs.prior_average import law_heritability, size_prior
from sv_pgs.side_by_side import StreamedDualSource
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from sv_pgs.trait_data import DualGaussian, Trait, moment_starts, moments_on_log_odds
from sv_pgs.yes_no_chains import YesNoChains
from sv_pgs.yes_no_terms import about, as_they_grow
from tests.budgets import cpu_budget
from tests.stores import WORKSPACE_BYTES, all_codes, write_store

EFFECTS = np.array([0.8, 0.6])
"""Per standard deviation: the log odds of two people lie 1.4 apart."""

WEAK = 0.05
"""How much of these effects a trait has whose cases say little of them. Its chains take long steps in the effects' overall size, which moves only together with all effects. Where these are known
well, as with all of ``EFFECTS``, hundreds of reads are one independent state of it."""


class Disease:
    """4,000 people with this share of ``cases``, a common and a rarer allele, and a covariate that half of them have. ``strength``: how much of ``EFFECTS`` they have."""

    def __init__(self, root: Path, cases: float, strength: float = 1.0) -> None:
        rng, people = np.random.default_rng(11), 4_000
        alleles, side = rng.binomial(2, np.array([[0.4], [0.08]]), (2, people)), np.arange(people) % 2
        score = strength * EFFECTS / alleles.std(axis=1) @ alleles + 0.5 * side
        order = np.argsort(rng.logistic(size=people) + score)
        self.labels, self.covariates = np.zeros(people), np.column_stack([np.ones(people), side])
        self.labels[order[-round(cases * people) :]] = 1.0
        write_store(root, [{"chr19": 1000 * alleles}])
        store = DosageStore.open(root)
        statistics = store_block_source.compute_product_statistics(store, all_codes(store), self.covariates, self.labels[:, None], 1, cpu_budget(), WORKSPACE_BYTES)
        source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(all_codes(store), statistics, cpu_budget(), WORKSPACE_BYTES))
        gaussian = DualGaussian(source=source, training=np.ones((people, 1)), targets=self.labels[:, None], covariates=self.covariates)
        moment, = moment_starts(statistics, np.zeros(2), gaussian.training_counts)
        self.trait = Trait.of(gaussian, statistics, moments_on_log_odds(moment, BernoulliSites.start(self.labels)), labels=self.labels)
        self.design = self.trait.scores(np.eye(2))
        self.law = effect_law.nodes_of(np.array([0.0, np.log(0.4), np.log(0.3), np.log(0.02)]), np.zeros((2, 0)), np.zeros(2))

    def exact(self) -> dict[str, np.ndarray]:
        """By both effects on a grid, with the covariates' best coefficients beside them, and by the size s of all effects' variances, which only their law goes by."""
        cells, which = np.unique(np.column_stack([self.design, self.covariates]), axis=0, return_inverse=True)
        people, cases = np.bincount(which.ravel()).astype(np.float64), np.bincount(which.ravel(), weights=self.labels)
        design, covariates, level = cells[:, :2], cells[:, 2:], np.log(cases.sum() / (people - cases).sum())
        turns, weak = np.linspace(-7.0, 7.0, 411), 1.0 / (people.sum() * LOGISTIC_VARIANCE)
        line, widths = np.sinh(turns) / 180.0, np.cosh(turns) * (turns[1] - turns[0]) / 180.0
        effects = np.stack(np.meshgrid(line, line, indexing="ij"), axis=-1).reshape(-1, 2)
        here, best = effects @ design.T, np.tile([level, 0.0], (len(effects), 1))
        for _step in range(200):
            odds = here + best @ covariates.T
            chance = expit(odds)
            slope = (cases - people * chance - people * weak * (odds - level)) @ covariates
            curve = np.einsum("ec,ck,cl->ekl", people * (chance * (1.0 - chance) + weak), covariates, covariates)
            step = np.linalg.solve(curve, slope[:, :, None])[:, :, 0]
            best += step * np.minimum(1.0, 1.0 / np.maximum(np.abs(step).max(axis=1), 1e-300))[:, None]
            if np.abs(step).max() < 1e-9:
                break
        odds = here + best @ covariates.T
        height = (cases * odds - people * np.logaddexp(0.0, odds) - 0.5 * weak * people * np.square(odds - level)).sum(axis=1)
        kept = np.column_stack([effects, np.square(effects), best, odds, np.square(odds)])
        chances = self.law.log_weight + np.log(np.where(self.law.acts, self.law.acting[:, None], 1.0 - self.law.acting[:, None]))
        prior, sizes, tops, found = size_prior(law_heritability(self.law, self.trait.own)), np.linspace(-10.0, 10.0, 101), [], []
        for size in sizes:
            variances = np.exp(self.law.log_variance + size) / self.trait.left[:, None]
            law = logsumexp(chances - 0.5 * np.log(2.0 * np.pi * variances) - 0.5 * np.square(line)[:, None, None] / variances, axis=2) + np.log(widths)[:, None]
            assert size > sizes[0] or np.abs(logsumexp(law, axis=0)).max() < 1e-6, "the effects' grid is too coarse for the narrowest part of their law"
            log_weight = height + np.add.outer(law[:, 0], law[:, 1]).ravel()
            top = logsumexp(log_weight)
            tops.append(top + prior(size - np.log(LOGISTIC_VARIANCE)))
            found.append(np.exp(log_weight - top) @ kept)
        share = np.exp(np.array(tops) - logsumexp(tops))
        mean, second, beside, odds, odds_second = np.split(share @ np.array(found), np.cumsum([2, 2, 2, len(cells)]))
        size, deviation = share @ sizes, np.sqrt(second - np.square(mean))
        assert share[[0, -1]].max() < 1e-4 and (np.abs(mean) + 6.0 * deviation).max() < line[-1]
        return {
            "size": np.array([size]), "its deviation": np.array([np.sqrt(share @ np.square(sizes) - size**2)]), "mean": mean, "deviation": deviation, "covariates": beside,
            "its spread": np.interp((np.arange(CHAINS) + 0.5) / CHAINS, np.cumsum(share) - 0.5 * share, sizes), "odds": odds[which.ravel()], "their variance": np.array([people @ (odds_second - np.square(odds)) / people.sum()]),
        }


@pytest.fixture(params=[0.3, 0.05, 0.015])
def disease(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Disease]:
    yield Disease(tmp_path / "store", request.param)


@pytest.mark.parametrize("strength", [1.0, WEAK])
@pytest.mark.parametrize("cases", [0.3, 0.05, 0.015])
def test_a_yes_no_trait_has_its_exact_posterior_under_a_given_law(tmp_path: Path, cases: float, strength: float, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its effects, their overall size, the covariates' coefficients and everybody's log odds."""
    disease = Disease(tmp_path / "store", cases, strength)
    walks, ended, copied, exact = [], posterior_chains._ended, law_learning.Starts.copied, disease.exact()

    def spread(starts: law_learning.Starts, *how: int) -> YesNoChains:
        """The chains' sizes begin as far apart as the posterior has them. From one place, that of the law, those of ``EFFECTS`` themselves need thousands of reads to forget it. A size that is drawn wrongly
        leaves here too."""
        chains = copied(starts, *how)
        chains.sizes[:] = np.random.default_rng(2).permutation(exact["its spread"])
        return chains

    monkeypatch.setattr(law_learning.Starts, "copied", spread)
    monkeypatch.setattr(posterior_chains, "READS", 400)
    monkeypatch.setattr(posterior_chains, "_ended", lambda trait, walk, *rest: walks.append(walk) or ended(trait, walk, *rest))
    found = posterior_chains.sample_further(law_learning.under(disease.trait, disease.law, seed=3), np.empty((2, 4 * CHAINS), dtype=np.float32), 5)
    people, sizes, unit = learned_fit._people(disease.trait, found), walks[0].sizes, exact["deviation"]
    # The chains' own errors, of the mean and, relative to it, of the deviation.
    squares = np.square(sizes - sizes.mean()).mean(axis=0)
    error, its_error = sizes.mean(axis=0).std(ddof=1) / np.sqrt(CHAINS), 0.5 * squares.std(ddof=1) / squares.mean() / np.sqrt(CHAINS)
    told = {
        "size": sizes.mean() - exact["size"][0], "its error": error, "its deviation": sizes.std() / exact["its deviation"][0] - 1.0, "with an error of": its_error, "mean": (found.mean - exact["mean"]) / unit,
        "deviation": np.sqrt(found.variance) / unit - 1.0, "covariates": people.alpha - exact["covariates"], "odds": np.abs(people.predictor_mean - exact["odds"]).max(),
        "their variance": (people.predictor_variance - people.covariate_variance).mean() / exact["their variance"][0] - 1.0,
    }
    print("TOLD", {name: np.round(value, 4).tolist() for name, value in told.items()}, {name: np.round(exact[name], 3).tolist() for name in exact if name != "odds"})
    assert abs(told["size"]) < 4.0 * error and abs(told["its deviation"]) < 4.0 * its_error, told
    assert strength == 1.0 or error < 0.05 and abs(told["its deviation"]) < 0.1, told
    assert np.abs(told["mean"]).max() < 0.1 and np.abs(told["deviation"]).max() < 0.1, told
    assert np.abs(told["covariates"]).max() < 0.05 and told["odds"] < 0.1 and abs(told["their variance"]) < 0.15, told


def test_the_chains_effects_grow_about_the_likelihood_as_it_is_written_now(disease: Disease) -> None:
    """After it is written anew and all effects have changed their size, the log odds that the residuals stand for are the effects', but for a part of the covariates."""
    starts = law_learning.under(disease.trait, disease.law, seed=3)
    chains = starts.copied(CHAINS, PASSES)
    for turn in range(3):
        starts.write_anew(chains)
        chains.read(np.ones(CHAINS))
        chains.resize(np.linspace(0.5, 2.0, CHAINS) ** (-1.0) ** turn)
        basis = np.linalg.qr(disease.covariates)[0]
        for start in chains.laws:
            left = chains.predictors(start) - chains.states()[chains._chains_of(start)[1]].astype(np.float64) @ disease.design.T
            left -= left @ basis @ basis.T
            assert np.abs(left).max() < 1e-4


@pytest.mark.parametrize("cases", [40, 4_000])
def test_a_size_s_likelihood_has_the_best_coefficients_and_as_many_cases_as_there_are(cases: int) -> None:
    """The people's log odds lie about the reference with a variance of 1. A constant that stayed would have a third more cases expected at 1 in 500."""
    rng, people = np.random.default_rng(2), 20_000
    covariates, moved = np.column_stack([np.ones(people), rng.normal(size=people), rng.random(people) < 0.3]), rng.normal(size=people)
    labels, everybody = np.zeros(people), np.ones(people, dtype=bool)
    labels[np.argsort(rng.logistic(size=people) + 0.3 * moved + 0.5 * covariates[:, 1])[-cases:]] = 1.0
    reference = about(labels, covariates, np.zeros(people), everybody)
    odds, level, weak = reference.predictors(reference.residuals(covariates, moved[None])), np.log(cases / (people - cases)), 1.0 / (people * LOGISTIC_VARIANCE)
    grown, = as_they_grow(labels, covariates, reference, reference.predictor, odds)

    def best(factor: float) -> tuple[float, np.ndarray]:
        def loss(own: np.ndarray) -> tuple[float, np.ndarray]:
            at = factor * moved + covariates @ own
            return (
                float(np.logaddexp(0.0, at).sum() - labels @ at + 0.5 * weak * np.square(at - level).sum()), covariates.T @ (expit(at) - labels + weak * (at - level)),
            )

        found = minimize(loss, [level, 0.0, 0.0], jac=True, method="BFGS", options={"gtol": 1e-4})
        return -found.fun, found.x

    here, own = best(1.0)
    for log_factor in (0.0, 1.0, -1.0, 0.3, 1.5, -4.0, 0.0):
        height, coefficients = best(np.exp(log_factor))
        assert abs(grown(log_factor) - (height - here)) < 1e-3, log_factor
        line = (1.0 - np.exp(log_factor)) * reference.predictor + np.exp(log_factor) * odds[0]
        np.testing.assert_allclose(line + covariates @ grown.beside, np.exp(log_factor) * moved + covariates @ coefficients, atol=5e-3)
    expected = expit(odds[0] + covariates @ grown.beside).sum(), expit(odds[0]).sum()
    assert abs(expected[0] / cases - 1.0) < 0.02 and (cases > 40 or expected[1] > 1.3 * cases), (expected, own)
