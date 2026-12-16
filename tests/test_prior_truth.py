"""The traits of the prior study come from the prior they claim, and the oracle's prior is that prior."""

import numpy as np
import pytest

from benchmarks.bench_sim import prior_truth


def _table(count: int, rng: np.random.Generator) -> dict:
    labels = ["deletion", "snv", "str_vntr_repeat"]
    index = rng.choice(3, size=count, p=[0.1, 0.85, 0.05])
    return {
        "class_labels": labels, "class_index": index, "sv_length": np.where(index == 1, 1, rng.integers(1, 5_000, count)),
        "frequency": rng.uniform(0.01, 0.5, count), "in_exon": (rng.random(count) < 0.05).astype(float),
        "log_tss_distance": np.log1p(rng.uniform(0, 1e5, count)),
    }


@pytest.mark.parametrize("scenario", [name for name in prior_truth.SCENARIOS if name != "null"])
def test_expected_genetic_variance_is_the_heritability(scenario):
    table = _table(400_000, np.random.default_rng(1))
    variance = 2.0 * table["frequency"] * (1.0 - table["frequency"])
    truth = prior_truth.draw_effects(scenario, 0, table, variance, 0.05)
    each = variance * np.exp(truth["log_scale"]) * (truth["weights"] @ np.exp(truth["nodes"]))[table["class_index"]]
    assert np.isclose(each.sum(), 0.05)
    if scenario != "wrong":  # its fourth moment is infinite, so one draw says little
        drawn = variance * np.square(truth["effects"])
        assert abs(drawn.sum() - 0.05) < 5.0 * np.sqrt(np.sum(np.square(drawn)))


def test_tail_nodes_give_a_t_distribution():
    from scipy import stats

    nodes, weights = prior_truth.tail_nodes(prior_truth.TAIL_FREEDOM, 0.5)
    for point in (0.5, 1.0, 2.0, 4.0):
        assert np.isclose(weights @ stats.norm.cdf(point / np.exp(0.5 * nodes)), stats.t.cdf(point, prior_truth.TAIL_FREEDOM), atol=2e-3)


def test_the_oracle_holds_the_true_density():
    from benchmarks.bench_sim.prior_arms import density_hyperparameters
    from sv_pgs.scale_mixture_ep import class_log_density, scale_mixture_prior

    table = _table(500, np.random.default_rng(2))
    nodes, weights, scale = prior_truth.architecture("classes", table)
    prior = scale_mixture_prior(
        class_index=table["class_index"], log_variance_offset=scale, annotation_design=np.zeros((500, 0)), annotation_groups=(),
        nodes=nodes, floor=nodes[0], top=nodes[-1],
    )
    density = np.exp(class_log_density(prior, density_hyperparameters(prior, weights).coefficients))
    np.testing.assert_allclose(density, weights, atol=1e-9)
