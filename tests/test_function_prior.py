from types import SimpleNamespace

import numpy as np

from benchmarks.function_prior import CAUSAL, COLUMNS, ENRICHMENT, LATTICE, SV_CLASS, classes_for, columns_for, criterion_kept, fitted_mean, followed, law, merged, priors, shifted_density
from sv_pgs import full_data_fit


def test_merged_intervals_cover_the_same_bases_and_lie_apart() -> None:
    rng = np.random.default_rng(2)
    starts = rng.integers(0, 900, 40)
    intervals = np.column_stack([starts, starts + rng.integers(1, 60, 40)])
    joined, inside, again = merged(intervals), np.zeros(1_000, dtype=bool), np.zeros(1_000, dtype=int)
    for start, stop in intervals:
        inside[start:stop] = True
    for start, stop in joined:
        again[start:stop] += 1
    np.testing.assert_array_equal(again, inside)
    assert np.all(joined[1:, 0] > joined[:-1, 1])


def made() -> tuple[dict[str, np.ndarray], np.ndarray]:
    """20,000 small variants, 1% in a conserved exon and 10% in an enhancer, and SVs with none, one and twenty elements."""
    counts = {kind: np.zeros(20_003) for kind in ENRICHMENT}
    counts["conserved exons"][:200], counts["enhancers"][100:2_100] = 1, 1
    counts["conserved exons"][20_001], counts["enhancers"][20_002] = 1, 20
    return counts, np.arange(20_003) >= 20_000


def test_effects_follow_the_enrichments_and_an_sv_adds_up_what_it_removes() -> None:
    counts, structural = made()
    for name in ("share", "size"):
        share, size = law(counts, structural, name)
        expected = share * size
        np.testing.assert_allclose(expected[:20_000].mean(), CAUSAL)
        np.testing.assert_allclose(expected[[0, 150, 1_000]] / CAUSAL, [19.8, 19.8, 2.5])  # the strongest element counts
        np.testing.assert_allclose(expected[20_000:], [expected[10_000], expected[0], 20 * 2.5 * CAUSAL])
        np.testing.assert_allclose(law(counts, structural, "share, SVs tenfold")[1][20_000:], 10 * law(counts, structural, "share")[1][20_000:])
    share, size = law(counts, structural, "share")
    np.testing.assert_allclose(size[:20_000], 1.0)
    np.testing.assert_allclose(share[20_002], 1 - (1 - 2.5 * CAUSAL) ** 20)
    share, _size = law(counts, structural, "size")
    np.testing.assert_allclose(share[:20_000], CAUSAL)


def test_the_annotations_best_prior_finds_a_law_that_they_can_say() -> None:
    counts, structural = made()
    counts["enhancers"][100:200] = 0  # where two elements meet only the strongest counts, which no sum of annotations says
    share, size = law(counts, structural, "share")
    known = priors(share, size, structural, {"gene_change": np.where(counts["conserved exons"] > 0, 6, 0), "enhancers": np.log1p(counts["enhancers"])})
    small = ~structural
    np.testing.assert_allclose(known["annotations"][0][small], share[small], rtol=0.02)
    np.testing.assert_allclose(known["classes"][0][small], share[small].mean(), rtol=2e-3)  # the fit's small ridge moves it a little
    np.testing.assert_allclose(np.sum(known["classes"][0] * known["classes"][1]), np.sum(share * size), rtol=2e-3)
    for name, right in (("one", np.mean(share * size)), ("size, true", share * size), ("size, annotations", known["annotations"][0] * known["annotations"][1])):
        np.testing.assert_allclose(known[name][0], share.mean())
        np.testing.assert_allclose(known[name][0] * known[name][1], right)
    for name in ("true", "annotations"):
        in_classes = known[f"size in classes, {name}"]
        np.testing.assert_array_equal(in_classes[0], known["classes"][0])
        np.testing.assert_allclose(in_classes[0] * in_classes[1], known[name][0] * known[name][1])


def test_the_nearest_density_shrinks_an_estimate_as_a_truth_of_its_own_form_does() -> None:
    rng = np.random.default_rng(6)
    mark, classes = rng.integers(0, 2, 1_500).astype(float), (np.arange(1_500) >= 1_200).astype(np.int64)
    share, variance, error = np.array([0.02, 0.3])[classes], np.exp(1.5 * mark), np.full(1_500, 0.05)
    design = (mark - np.array([mark[classes == group].mean() for group in range(2)])[classes])[:, None]
    log_density, variances = shifted_density(design, classes, share, variance, np.ones(1_500), error)
    np.testing.assert_allclose(np.exp(log_density).sum(axis=1), 1.0)
    shift = np.log(variances[:, 0]) - LATTICE[0]
    assert abs((shift[(mark == 1) & (classes == 0)].mean() - shift[(mark == 0) & (classes == 0)].mean()) - 1.5) < 0.1
    np.testing.assert_allclose(np.sum(np.exp(log_density)[classes] * variances, axis=1), share * variance, rtol=0.1)
    # The shape itself is hardly told by one estimate per record; what the prior makes of an estimate is.
    estimate = np.linspace(0.0, 4.0, 21)[:, None]

    def mean(weights: np.ndarray, own: np.ndarray) -> np.ndarray:
        likely = weights * np.exp(-0.5 * estimate**2 / (own + 0.05)) / np.sqrt(own + 0.05)
        return estimate[:, 0] * (likely @ (own / (own + 0.05))) / likely.sum(axis=1)

    for record in (np.flatnonzero((mark == m) & (classes == group))[0] for m in (0, 1) for group in (0, 1)):
        truth = mean(np.array([1.0 - share[record], share[record]]), np.array([1e-9, variance[record]]))
        np.testing.assert_allclose(mean(np.exp(log_density[classes[record]]), variances[record]), truth, atol=0.05)


def test_useless_columns_are_those_of_another_variant_of_the_same_sort() -> None:
    counts, structural = made()
    annotations = {"gene_change": np.arange(20_003) % 7, "conservation": np.arange(20_003.0), "promoters": np.zeros(20_003), "enhancers": np.zeros(20_003)}
    expected = np.ones(20_003)
    sets = {name: columns_for(name, annotations, expected, structural, np.ones(20_003)) for name in COLUMNS}
    assert {name: len(columns) for name, (columns, _legends) in sets.items()} == {"none": 1, "true": 2, "few": 4, "few, useless": 4, "few and useless": 7, "all": 5, "all, useless": 5, "none, SV class": 1, "few, SV class": 4}
    columns, legends = sets["few and useless"]
    assert set(legends) == {"gene_change", "useless_gene_change"}
    other = columns["useless_conservation"].astype(int)
    assert np.array_equal(np.sort(other), np.arange(20_003)) and np.array_equal(structural[other], structural) and np.mean(other == np.arange(20_003)) < 0.01
    np.testing.assert_array_equal(columns["useless_gene_change"], annotations["gene_change"][other])


def test_the_svs_get_a_class_of_their_own_only_where_the_set_says_so() -> None:
    names, structural = np.array(["snv", "deletion", "deletion", "insertion"]), np.array([False, False, True, True])
    np.testing.assert_array_equal(classes_for("few", names, structural), names)
    np.testing.assert_array_equal(classes_for("few, SV class", names, structural), ["snv", "deletion", SV_CLASS, SV_CLASS])


def test_a_fits_record_has_the_criterion_of_every_search(monkeypatch) -> None:
    ends = iter([(-5.0, 0.1, True), (np.nan, np.nan, False)])
    monkeypatch.setattr(full_data_fit, "_timed_hyperparameters", lambda *_given: [SimpleNamespace(**dict(zip(("evidence", "evidence_error", "certified"), next(ends))))])
    with criterion_kept() as criterion:
        for groups in ((), ("sv_length",)):
            full_data_fit._timed_hyperparameters(SimpleNamespace(annotation_groups=groups), "starts")
    assert criterion == [{"annotations": 0, "value": -5.0, "error": 0.1, "certified": True}, {"annotations": 1, "value": None, "error": None, "certified": False}]


def test_a_learned_scale_follows_the_true_variance_as_far_as_it_was_told() -> None:
    rng = np.random.default_rng(8)
    expected, classes, spread = np.exp(rng.normal(size=400)), rng.integers(0, 3, 400), rng.uniform(0.02, 0.5, 400)
    np.testing.assert_allclose(followed(0.4 * np.log(expected) + classes - np.log(spread), expected, classes, spread), 0.4)


def test_a_fitted_mean_is_the_mean_of_each_group() -> None:
    group = np.arange(300) % 3
    values = np.random.default_rng(4).gamma(2.0, 1.0 + group)
    means = np.array([values[group == g].mean() for g in range(3)])
    np.testing.assert_allclose(fitted_mean(np.eye(3)[group], values), means[group], rtol=1e-4)
