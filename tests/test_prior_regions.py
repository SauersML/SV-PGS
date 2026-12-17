"""The study of a prior learned on a sample of regions (``benchmarks/prior_regions.py``)."""

import numpy as np

from benchmarks import simulate
from benchmarks.prior_regions import (
    REGIONS,
    STRUCTURAL,
    Trait,
    Whole,
    log_odds_per_liability,
    sampled,
    true_law,
)
from sv_pgs.annotation_design import annotation_design
from sv_pgs.scale_mixture import class_log_density, log_scale, prior_second_moment, scale_mixture_prior


def test_a_sampled_record_has_the_prior_it_has_among_all():
    rng = np.random.default_rng(1)
    classes, rows = np.repeat([0, 1, 2], [300, 60, 40]), np.sort(rng.choice(1_000, 400, replace=False))
    annotations = annotation_design({"in_exon": rng.random(400) < 0.2, "log_tss_distance": rng.normal(size=400)}, {}, class_index=classes)
    prior = scale_mixture_prior(
        class_index=classes, log_variance_offset=-rng.random(400), annotation_design=annotations.design, annotation_groups=annotations.groups,
        nodes=np.linspace(-12.0, 0.0, 25), floor=-12.0, top=0.0,
    )
    chosen, coefficients = np.sort(rng.choice(400, 90, replace=False)), rng.normal(size=prior.coefficient_size)
    part = Whole(prior, rows, np.ones(400)).part(rows[chosen])
    assert np.array_equal(part.scale_design, prior.scale_design[chosen]) and np.array_equal(part.log_variance_offset, prior.log_variance_offset[chosen])
    # The product's last digits go by its number of rows.
    np.testing.assert_allclose(log_scale(part, coefficients), log_scale(prior, coefficients)[chosen], rtol=0.0, atol=1e-12)
    assert np.array_equal(part.class_index, prior.class_index[chosen])
    assert np.array_equal(np.sort(np.concatenate(part.class_rows)), np.arange(90))


def test_a_draw_holds_its_share_and_its_smaller_ones():
    kind = np.random.default_rng(2).integers(0, 7, 6_400)
    for svs in (False, True):
        half, eighth = (sampled(kind, share, 3, svs) for share in (2, 8))
        assert (half.size, eighth.size) == (3_200, 800) and np.isin(eighth, half).all()
    assert all(not np.intersect1d(sampled(kind, share, 1, False), sampled(kind, share, 2, False)).size for share in (2, 4, 8, 16))


def test_regions_with_more_structural_variants_are_drawn_more_often():
    kind = np.zeros(REGIONS * 100, dtype=np.int64)
    kind[: 100 * REGIONS // 2 : 5] = STRUCTURAL
    shares = [np.mean(sampled(kind, 8, draw, True) < kind.size // 2) for draw in range(40)]
    assert np.mean(shares) > 0.9


def test_the_true_law_has_the_variance_of_the_effects_that_are_drawn():
    rng = np.random.default_rng(3)
    kind, in_exon, frequency = rng.integers(0, 7, 4_000), rng.random(4_000) < 0.1, rng.uniform(0.05, 0.5, 4_000)
    trait, deviations = Trait(causal=40, structural=2.0), rng.uniform(0.3, 0.7, 4_000)
    squares = np.zeros(4_000)
    for _draw in range(6_000):
        chosen, effect = simulate.causal_effects(kind, in_exon, frequency, trait.causal, rng)
        squares[chosen] += np.square(np.where(kind[chosen] >= STRUCTURAL, 2.0, 1.0) * effect * 0.1 * deviations[chosen]) / 6_000
    whole = Whole(None, np.arange(4_000), deviations)
    for without in ("", "exons", "classes", "frequency", "flat"):
        prior, law = true_law(whole, kind, in_exon, frequency, trait, 0.1, without)
        variance = prior_second_moment(prior.prior, law)
        assert np.isclose(variance.sum(), squares.sum(), rtol=0.03)
        groups = {"": kind * 2 + in_exon, "frequency": kind * 2 + in_exon, "exons": kind}.get(without, np.zeros(4_000, dtype=np.int64))
        found, expected = np.bincount(groups, variance), np.bincount(groups, squares)
        assert np.allclose(found, expected, rtol=0.1)
    _prior, whole_law = true_law(whole, kind, in_exon, frequency, trait, 0.1, "")
    for acting in (0.003, 0.03):
        prior, law = true_law(whole, kind, in_exon, frequency, trait, 0.1, "flat", acting)
        # A record without an effect keeps exp(NO_EFFECT) of the variance of one with an effect: 4e-5 of the total where 3 in 1,000 act.
        assert np.isclose(prior_second_moment(prior.prior, law).sum(), prior_second_moment(_prior.prior, whole_law).sum(), rtol=1e-4)
        weights = np.exp(class_log_density(prior.prior, law.coefficients))
        assert np.allclose(weights[:, -1], acting) and np.allclose(weights.sum(axis=1), 1.0)


def test_numbers_learned_on_a_sample_give_its_records_the_variances_they_had_there():
    rng = np.random.default_rng(4)
    offsets, design, numbers, rows = -rng.random(300), rng.normal(size=(300, 2)), np.array([0.7, -1.3]), np.arange(300)
    offsets -= offsets.max()
    prior = scale_mixture_prior(
        class_index=np.repeat([0, 1], [250, 50]), log_variance_offset=offsets, annotation_design=np.zeros((300, 0)), annotation_groups=(),
        nodes=np.linspace(-12.0, 0.0, 25), floor=-12.0, top=0.0,
    )
    whole = Whole(prior, rows, np.ones(300), design)
    chosen = np.sort(rng.choice(300, 40, replace=False))
    # As the package has it on the sample alone: counted from the largest there, on a lattice of its own.
    alone = (offsets + design @ numbers)[chosen]
    nodes = np.linspace(-20.0, -8.0, 25)
    held = whole.with_numbers(numbers, chosen, nodes, -20.0, -8.0)
    moved = held.part(chosen)
    assert np.allclose(moved.log_variance_offset[:, None] + moved.log_variance_grid, (alone - alone.max())[:, None] + nodes)
    assert held.prior.log_variance_offset.max() == 0.0


def test_a_unit_of_liability_moves_the_log_odds_of_a_yes_no_trait_by_as_much_as_the_law_says():
    rng, people = np.random.default_rng(5), 2_000_000
    genetic = np.sqrt(0.05) * rng.normal(size=people)
    values = simulate.liability(genetic, rng.normal(size=people), rng.integers(0, 2, people).astype(float), 0.05, rng)
    for cases in (0.05, 0.15):
        slope = np.polyfit(genetic, simulate.with_cases(values, cases), 1)[0] / (cases * (1.0 - cases))
        assert np.isclose(slope, log_odds_per_liability(cases), rtol=0.05)
