"""The study of a prior learned on a sample of regions (``benchmarks/prior_regions.py``)."""
import numpy as np

from benchmarks.prior_regions import REGIONS, STRUCTURAL, Whole, sampled
from sv_pgs.annotation_design import annotation_design
from sv_pgs.scale_mixture_ep import log_scale, scale_mixture_prior


def test_a_sampled_record_has_the_prior_it_has_among_all():
    rng = np.random.default_rng(1)
    classes, rows = np.repeat([0, 1, 2], [300, 60, 40]), np.sort(rng.choice(1_000, 400, replace=False))
    annotations = annotation_design({"in_exon": rng.random(400) < 0.2, "log_tss_distance": rng.normal(size=400)}, {}, class_index=classes)
    prior = scale_mixture_prior(
        class_index=classes, log_variance_offset=-rng.random(400), annotation_design=annotations.design, annotation_groups=annotations.groups,
        nodes=np.linspace(-12.0, 0.0, 25), floor=-12.0, top=0.0,
    )
    chosen, coefficients = np.sort(rng.choice(400, 90, replace=False)), rng.normal(size=prior.coefficient_size)
    part = Whole(prior, rows).part(rows[chosen])
    assert np.array_equal(log_scale(part, coefficients), log_scale(prior, coefficients)[chosen])
    assert np.array_equal(part.class_index, prior.class_index[chosen])
    assert np.array_equal(np.sort(np.concatenate(part.class_rows)), np.arange(90))


def test_a_draw_holds_its_share_and_its_smaller_ones():
    kind = np.random.default_rng(2).integers(0, 7, 6_400)
    for svs in (False, True):
        half, eighth = (sampled(kind, share, 3, svs) for share in (2, 8))
        assert (half.size, eighth.size) == (3_200, 800) and np.isin(eighth, half).all()
    assert not np.array_equal(sampled(kind, 8, 1, False), sampled(kind, 8, 2, False))


def test_regions_with_more_structural_variants_are_drawn_more_often():
    kind = np.zeros(REGIONS * 100, dtype=np.int64)
    kind[: 100 * REGIONS // 2 : 5] = STRUCTURAL
    shares = [np.mean(sampled(kind, 8, draw, True) < kind.size // 2) for draw in range(40)]
    assert np.mean(shares) > 0.9
