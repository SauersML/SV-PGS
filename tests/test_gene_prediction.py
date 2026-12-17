"""The calculated scores of the gene study are the posterior means they claim to be."""
from __future__ import annotations

import numpy as np
import pytest

from benchmarks.prior_study import gene_prediction


def test_with_normal_effects_the_scores_are_the_best_linear_ones():
    # Every effect is there: the posterior mean is C (C + E)^-1 y, C = own I + shared for two variants of one gene.
    rng = np.random.default_rng(0)
    column, precision = np.repeat(np.arange(3), 4), np.array([3.0, 0.0, 40.0, 7.0, 1.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    estimate, shared, own = np.where(precision > 0, rng.standard_normal(12), 0.0), 0.7, 0.3
    covariance = shared * (column[:, None] == column) + own * np.eye(12)
    seen = precision > 0
    expected = covariance[:, seen] @ np.linalg.solve(covariance[np.ix_(seen, seen)] + np.diag(1 / precision[seen]), estimate[seen])
    found = gene_prediction.together(column, precision, estimate, 3, shared, own, causal=1.0)
    np.testing.assert_allclose(found, expected, atol=2e-3)
    assert found[1] != 0.0 and np.all(found[8:] == pytest.approx(0.0, abs=1e-12))
    np.testing.assert_allclose(gene_prediction.alone(precision, estimate, [(1.0, own + shared)]), precision * estimate / (precision + 1.0))


def test_the_closed_form_of_unlinked_equally_frequent_variants():
    rng = np.random.default_rng(1)
    genes, variants, strength, rho = 20_000, 10, 1.0, 0.7
    column, precision = np.repeat(np.arange(genes), variants), np.full(genes * variants, strength)
    effect = np.sqrt(rho) * rng.standard_normal(genes)[column] + np.sqrt(1 - rho) * rng.standard_normal(column.size)
    estimate = effect + rng.standard_normal(column.size) / np.sqrt(strength)
    both = gene_prediction.together(column, precision, estimate, genes, rho, 1 - rho, causal=1.0, points=101)
    reach, learned = rho + (1 - rho) / variants, lambda x: x / (1 + x)
    expected = reach * learned(reach * variants * strength) + (1 - 1 / variants) * (1 - rho) * learned((1 - rho) * strength)
    assert (both @ effect) ** 2 / (both @ both) / (effect @ effect) == pytest.approx(expected, abs=0.01)


def test_a_case_has_every_row_and_only_shared_effects_reach_variants_without_a_carrier():
    rows = gene_prediction.case(("gene_70", 10.0, "EUR", 10_000, 50))
    value = {(row["scored"], row["measure"], row["what"]): row["predicted"] for row in rows}
    assert len(rows) == len(value) == 6 * 3 * 3
    whole = gene_prediction.PART
    assert value["AFR_admixed", whole, "own effects only"] == 0.0 < value["AFR_admixed", whole, "genes only"] < value["EUR", whole, "both"] < 1.0
    unseen = [value[place, f"{whole} from variants without a carrier in training", "own effects only"] for place in ("all", *gene_prediction.GROUPS)]
    assert unseen == [0.0] * 6


def test_the_spread_between_sets_of_genes_is_found_beside_that_between_traits():
    rows = {(row["scored"], row["what"]): row for row in gene_prediction.spread(("gene_70", 10.0, "all", 10_000, 30))}
    assert len(rows) == 6 * 5
    both, gain = rows["all", "both"], rows["all", "both less own"]
    assert 0.0 < both["between_sets"] < both["between_traits"] < 0.5
    assert gain["mean"] == pytest.approx(both["mean"] - rows["all", "own effects only"]["mean"], abs=2e-4)
