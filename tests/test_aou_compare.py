"""The arms and LDpred2 on the same held-out people, as the report reads each score."""
from types import SimpleNamespace

import numpy as np
import pytest

from all_of_us.effects import with_interval
from all_of_us.held_out_comparison import auc, auc_components, partial_r2s
from benchmarks.bench_real import aou_compare
from sv_pgs.config import TraitType
from tests.oracles import partial_r2


def _binary_cohort(generator: np.random.Generator, rows: int) -> tuple[SimpleNamespace, np.ndarray]:
    """A one-disease cohort of ``rows`` people in families of two, its covariates an intercept and one more, and three
    held-out scores [snv_indel, with_sv, ldpred2] that each carry some of the liability."""
    liability = generator.normal(size=rows)
    targets = (liability + generator.normal(size=rows) > 1.0).astype(np.float64)
    covariates = np.column_stack([np.ones(rows), generator.normal(size=rows)])
    genetic = np.vstack([liability * weight + generator.normal(size=rows) for weight in (0.4, 0.5, 0.3)])
    cohort = SimpleNamespace(
        trait_names=("disease",), trait_types=(TraitType.BINARY,), targets=targets[:, None], families=np.arange(rows) // 2,
        covariates=covariates, covariate_columns=np.array([[True, True]]), folds=np.zeros(rows, dtype=np.int64),
    )
    return cohort, genetic


def test_the_comparison_reads_each_score_as_the_report_does_on_the_same_people() -> None:
    cohort, genetic = _binary_cohort(np.random.default_rng(6), 3000)
    cohort.targets[:40, 0] = np.nan  # no outcome: in no score's rows
    rows = {(row[1], row[4]): row for row in aou_compare.trait_rows(cohort, genetic, 0)}
    kept = np.arange(40, 3000)
    outcome, covariates, families = cohort.targets[kept, 0], cohort.covariates[kept], cohort.families[kept]
    assert {row[2] for row in rows.values()} == {str(kept.shape[0])} and {row[3] for row in rows.values()} == {str(int(outcome.sum()))}
    for index, score in enumerate(aou_compare.SCORES):
        r2, area = rows[(score, "pgs_partial_r2")], rows[(score, "pgs_auc")]
        assert float(r2[5]) == pytest.approx(partial_r2(outcome, genetic[index, kept], covariates), rel=1e-5)
        assert float(area[5]) == pytest.approx(auc_components(outcome, genetic[index, kept]).auc, rel=1e-5)
        for row in (r2, area):
            estimate, error, lower, upper = (float(value) for value in row[5:])
            assert (lower, upper) == pytest.approx(with_interval(estimate, error)[2:], rel=1e-4, abs=1e-9)
        # The AUC's clustered DeLong error is close to the unclustered one in families of two unrelated scores' noise.
        components = auc_components(outcome, genetic[index, kept])
        delong = np.sqrt(np.var(components.positive, ddof=1) / components.positive.size + np.var(components.negative, ddof=1) / components.negative.size)
        assert float(area[6]) == pytest.approx(delong, rel=0.2)
    for first, second in aou_compare.PAIRS:
        candidate, baseline = genetic[aou_compare.SCORES.index(first), kept], genetic[aou_compare.SCORES.index(second), kept]
        first_r2, second_r2 = partial_r2s(outcome, np.vstack([candidate, baseline]), covariates, families)
        areas = auc(outcome, candidate, families) - auc(outcome, baseline, families)
        assert float(rows[(f"{first} - {second}", "delta_pgs_partial_r2")][5]) == pytest.approx(first_r2.estimate - second_r2.estimate, rel=1e-5)
        assert float(rows[(f"{first} - {second}", "delta_pgs_auc")][6]) == pytest.approx(areas.standard_error, rel=1e-5)


def test_the_partial_r2_error_is_the_delta_method_one() -> None:
    """For a bivariate normal pair, Var(r^2) is about 4 rho^2 (1 - rho^2)^2 / n."""
    generator = np.random.default_rng(8)
    count, rho = 20000, 0.3
    outcome = generator.normal(size=count)
    score = rho * outcome + np.sqrt(1.0 - rho**2) * generator.normal(size=count)
    (found,) = partial_r2s(outcome, score[None], np.ones((count, 1)), np.arange(count))
    assert found.estimate == pytest.approx(rho**2, abs=0.02)
    assert found.standard_error == pytest.approx(2.0 * rho * (1.0 - rho**2) / np.sqrt(count), rel=0.1)


def test_a_comparison_with_few_cases_shows_no_value() -> None:
    cohort, genetic = _binary_cohort(np.random.default_rng(7), 400)
    cohort.targets[:, 0] = 0.0
    cohort.targets[:15, 0] = 1.0
    rows = aou_compare.trait_rows(cohort, genetic, 0)
    assert len(rows) == 2 * (len(aou_compare.SCORES) + len(aou_compare.PAIRS))
    assert all(row[2] == "400" and row[3] == "suppressed" and row[5:] == ("", "", "", "") for row in rows)


def test_each_fold_is_read_on_its_own_people_and_the_folds_are_weighted_by_their_rows() -> None:
    cohort, genetic = _binary_cohort(np.random.default_rng(9), 3000)
    cohort.folds = np.arange(3000) % 3
    cohort.folds[cohort.folds == 2] = 1  # two folds of 1,000 and 2,000 people
    rows = {(row[1], row[4]): row for row in aou_compare.trait_rows(cohort, genetic, 0)}
    per_fold = [np.flatnonzero(cohort.folds == fold) for fold in (0, 1)]
    for index, score in enumerate(aou_compare.SCORES):
        small, large = (partial_r2s(cohort.targets[fold, 0], genetic[[index]][:, fold], cohort.covariates[fold], cohort.families[fold])[0] for fold in per_fold)
        estimate = (1000 * small.estimate + 2000 * large.estimate) / 3000
        error = np.sqrt((small.standard_error / 3) ** 2 + (2 * large.standard_error / 3) ** 2)
        assert float(rows[(score, "pgs_partial_r2")][5]) == pytest.approx(estimate, rel=1e-5)
        assert float(rows[(score, "pgs_partial_r2")][6]) == pytest.approx(error, rel=1e-5)
        # Not the one pooled correlation of both folds' scores.
        assert estimate != pytest.approx(partial_r2(cohort.targets[:, 0], genetic[index], cohort.covariates), rel=1e-6)


def test_scores_of_different_people_are_refused() -> None:
    cohort, genetic = _binary_cohort(np.random.default_rng(10), 3000)
    genetic[2, :5] = np.nan  # LDpred2 left out five people the arms scored
    with pytest.raises(ValueError, match="different held-out people"):
        aou_compare.trait_rows(cohort, genetic, 0)
