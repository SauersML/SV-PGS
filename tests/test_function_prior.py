
import numpy as np

from benchmarks.function_prior import CAUSAL, ENRICHMENT, law, priors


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
