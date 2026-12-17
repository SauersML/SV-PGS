"""What the data don't say about how large a trait's effects are together (``prior_average``), and a yes/no trait's posterior, whose chains draw it.
Synthetic data only: machinery checks, never accuracy."""

from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit, ndtr

from sv_pgs.binary_likelihood import BernoulliSites, BinaryComponent
from sv_pgs.dual_solve import DualGaussian, StreamedDualSource
from sv_pgs.full_data_fit import _FullDataMeanField, moment_starts, stage0_lattice
from sv_pgs.posterior_chains import Posterior, sample_posterior
from sv_pgs.prior_average import HERITABILITY_MEDIAN_ODDS, expected_heritability, size_prior
from sv_pgs.scale_mixture import (
    AnnotationGroup, OwnPlaces, class_log_density, initial_hyperparameters, kind_log_density, log_normal_hyperparameters, over_more_records, prior_over, prior_records,
    scale_mixture_prior,
)
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from tests.budgets import cpu_budget
from tests.stores import DRAWS, SAMPLES, TRAINING, WORKSPACE_BYTES, all_codes, training_statistics, trait_store


def test_a_trait_among_others_expects_the_heritability_it_expects_alone() -> None:
    """To the last bit, and whatever its records' places and scales in the group: its result can't depend on which traits it is fitted beside."""
    generator, nodes = np.random.default_rng(8), np.linspace(-16.0, 12.0, 57)
    kinds, places = generator.integers(0, 3, 2_000), np.sort(generator.choice(2_000, 1_201, replace=False))
    offsets, design = generator.uniform(-1.0, 1.0, places.shape[0]), generator.normal(size=(places.shape[0], 7))
    alone = prior_records(kinds[places], design)
    given = {"annotation_groups": (AnnotationGroup(columns=np.arange(7), penalty=np.zeros((7, 7))),), "nodes": nodes, "floor": nodes[0], "top": nodes[-1]}
    own = prior_over(alone, log_variance_offset=offsets, **given)
    group = prior_over(over_more_records(alone, places, kinds), log_variance_offset=generator.normal(size=2_000), **given)
    coefficients = log_normal_hyperparameters(own, -7.0, 2.0).coefficients.copy()
    coefficients[-7:] = generator.normal(scale=0.3, size=7)
    expected, found = expected_heritability(own, coefficients), expected_heritability(group, coefficients, OwnPlaces(places, offsets))
    assert [found(at) for at in (-1.0, 0.0, 2.5)] == [expected(at) for at in (-1.0, 0.0, 2.5)]


def test_the_size_s_density_is_that_of_the_heritability_it_expects() -> None:
    """A stretch of sizes has the share of the heritability's prior, a probit-normal one on the log odds, between the heritabilities at its ends."""
    generator, nodes = np.random.default_rng(9), np.linspace(-20.0, 0.0, 41)
    own = prior_over(prior_records(generator.integers(0, 2, 3_000), np.zeros((3_000, 0))), log_variance_offset=np.zeros(3_000), annotation_groups=(), nodes=nodes, floor=nodes[0], top=nodes[-1])
    coefficients = log_normal_hyperparameters(own, -11.0, 2.0).coefficients
    expected, density = expected_heritability(own, coefficients), size_prior(own, coefficients)
    places = np.linspace(-30.0, 30.0, 6_001)
    share = np.exp([density(place) for place in places])
    share /= share.sum()
    for first, last in ((-6.0, -2.0), (-2.0, 0.0), (0.0, 1.5), (1.5, 6.0)):
        wanted = float(np.diff(ndtr(0.5 * (np.array([expected(first), expected(last)]) - np.log(HERITABILITY_MEDIAN_ODDS))))[0])
        assert share[(places > first) & (places <= last)].sum() == pytest.approx(wanted, abs=0.01), (first, last)


def test_a_trait_has_its_own_density_at_each_kind_of_the_group_also_where_it_has_no_record_of_one() -> None:
    """The traits of a group share a sweep on a card, and so one numbering of the records' classes."""
    generator, nodes = np.random.default_rng(9), np.linspace(-16.0, 12.0, 57)
    kinds = generator.integers(0, 4, 500)
    for lacking in range(4):
        places = np.flatnonzero((kinds != lacking) & (generator.random(kinds.shape[0]) < 0.7))
        alone = prior_records(np.unique(kinds[places], return_inverse=True)[1], np.zeros((places.shape[0], 0)))
        prior = prior_over(
            over_more_records(alone, places, kinds), log_variance_offset=np.zeros(kinds.shape[0]), annotation_groups=(), nodes=nodes, floor=nodes[0], top=nodes[-1],
        )
        assert prior.class_count == 3
        coefficients = generator.normal(size=prior.coefficient_size)
        expected = class_log_density(prior, coefficients)[alone.class_index]
        assert np.unique(expected[:, 0]).shape[0] == 3
        np.testing.assert_array_equal(kind_log_density(prior, coefficients)[kinds[places]], expected)


def test_a_prior_expects_the_heritability_its_draws_have_not_that_of_its_mean_variance() -> None:
    """The mean of W / (W + s) over draws of W = sum_j beta_j^2 from the prior. For one variance and many effects that is V / (V + s) at the
    mean V of W; for a density with a heavy tail it is far below."""
    generator = np.random.default_rng(5)
    nodes = np.linspace(-16.0, 12.0, 57)
    for count, centre, width in ((4_000, -8.0, 0.5), (60, -6.0, 3.0), (60, -3.0, 3.0)):
        offsets = generator.uniform(-1.0, 1.0, count)
        prior = scale_mixture_prior(
            class_index=np.arange(count) % 2, log_variance_offset=offsets, annotation_design=np.zeros((count, 0)), annotation_groups=(), nodes=nodes,
            floor=nodes[0], top=nodes[-1],
        )
        coefficients = log_normal_hyperparameters(prior, centre, width).coefficients
        density = np.exp(class_log_density(prior, coefficients)[0])
        for noise in (0.3, 2.0):
            draws = np.array([
                np.sum(np.exp(offsets + generator.choice(nodes, size=count, p=density / density.sum())) * np.square(generator.standard_normal(count)))
                for _draw in range(4_000)
            ])
            ratio = draws / (draws + noise)
            found = 1.0 / (1.0 + np.exp(-expected_heritability(prior, coefficients)(-np.log(noise))))
            mean = float(np.sum(np.exp(offsets)) * (density @ np.exp(nodes)))
            assert abs(found - ratio.mean()) < 4.0 * ratio.std() / np.sqrt(draws.size) + 0.002
            if width < 1.0:
                assert found == pytest.approx(mean / (mean + noise), abs=0.01)
            else:
                # Its odds, since both are close to 1 where the variance is far above the noise.
                assert found / (1.0 - found) < 0.5 * mean / noise


def _yes_no_traits(tmp_path: Path):
    """Two yes/no traits on the same training rows, one with a strong score and one of few cases drawn alike for everyone: a function building the
    oracle of either or both, Stage 0's statistics, and the prior."""
    store, covariate, _targets, genetic = trait_store(tmp_path / "store", 7)
    generator = np.random.default_rng(11)
    risks = np.column_stack([expit(-0.5 + 2.0 * genetic / np.std(genetic)), np.full(SAMPLES, 0.12)])
    labels = (generator.random((SAMPLES, 2)) < risks).astype(np.float64)
    mask = np.arange(SAMPLES) < TRAINING
    sites = [BernoulliSites.start(labels[:, trait], mask) for trait in range(2)]
    statistics = training_statistics(store, covariate, np.column_stack([one.response for one in sites]))
    members = statistics.active_rows.shape[0]
    nodes, floor, top = stage0_lattice(statistics, 0, 1.0 / sites[0].weights[0], np.zeros(members), 0.5 / DRAWS)
    prior = scale_mixture_prior(
        class_index=np.zeros(members, dtype=np.int64), log_variance_offset=np.zeros(members), annotation_design=np.zeros((members, 0)),
        annotation_groups=(), nodes=nodes, floor=floor, top=top,
    )
    covariates = np.column_stack([np.ones(SAMPLES), covariate])
    source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(all_codes(store), statistics, cpu_budget(), WORKSPACE_BYTES))

    def oracle(columns: list[int]) -> _FullDataMeanField:
        chosen = [sites[column] for column in columns]
        gaussian = DualGaussian(
            source=source, training=np.tile(mask[:, None].astype(float), (1, len(columns))), targets=np.column_stack([one.response for one in chosen]),
            covariates=covariates, sample_weights=np.column_stack([one.weights for one in chosen]),
        )
        return _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, np.ones(len(columns)), sites=chosen)

    return oracle, statistics, prior


def test_a_yes_no_trait_s_posterior_is_its_own_in_a_group_and_never_empty(tmp_path: Path) -> None:
    """A trait with a strong score and one with few cases, whose fitted prior is at no effect, sampled from one oracle and each from its own: the same
    draws. The weak one scores people where its fitted prior has nothing."""
    oracle_of, statistics, prior = _yes_no_traits(tmp_path)
    lattice = prior.log_variance_grid
    fitted = [
        initial_hyperparameters(prior, moment_starts(statistics, prior.log_variance_offset)[0].mean_variance), log_normal_hyperparameters(prior, float(lattice[0]), float(lattice[1] - lattice[0])),
    ]

    def sampled(columns: list[int]) -> tuple[_FullDataMeanField, list[Posterior]]:
        main = oracle_of(columns)
        assert all(point is not None for point in main([fitted[column] for column in columns]))
        return main, [sample_posterior(main, place, fitted[column], np.empty((prior.variant_count, DRAWS), dtype=np.float32), 13) for place, column in enumerate(columns)]

    main, together = sampled([0, 1])
    for column, own in enumerate(together):
        alone, (theirs,) = sampled([column])
        np.testing.assert_allclose(own.mean, theirs.mean, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(own.draws, theirs.draws, rtol=1e-4, atol=1e-6)
        assert np.std(own.mean) > 0.5 * np.std(alone.mean[:, 0])
    assert np.std(together[1].mean) > 10.0 * np.std(main.mean[:, 1])
    # The records of a group that say nothing about a trait have draws, those of the prior, and no part in anybody's risk.
    counted = np.arange(prior.variant_count) % 3 > 0
    inside = replace(together[0], mean=together[0].mean * counted, draws=together[0].draws * counted[:, None])
    among, by_itself = (main.binary_component(0, posterior, held) for posterior, held in ((replace(inside, draws=together[0].draws), counted), (inside, np.ones_like(counted))))
    for field in fields(BinaryComponent):
        np.testing.assert_array_equal(getattr(among, field.name), getattr(by_itself, field.name), err_msg=field.name)
