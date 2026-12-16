"""SV-PGS as a bench-sim method: the store the adapter writes from a harness view, and its scores.

The engine driver is the stub of tests/test_fit_model.py, so these tests pin the adapter, not the fit.
"""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks import svpgs_method
from benchmarks.bench_sim import harness as bench_sim
from sv_pgs import fit_model
from sv_pgs.config import VariantClass
from sv_pgs.fast_scoring import SIGNED_CODE_OFFSET, ScoringModel
from tests.test_fit_model import _StubDriver

_EPSILON = np.finfo(np.float64).eps
_CLASSES = tuple(VariantClass)


@pytest.fixture
def driver(monkeypatch: pytest.MonkeyPatch) -> _StubDriver:
    stub = _StubDriver()
    monkeypatch.setattr(fit_model, "fit_models", stub)
    return stub


def _scores(scoring: ScoringModel, signed: np.ndarray) -> tuple[np.ndarray, float]:
    """X beta over signed codes [rows, samples] in the model's store rows, and its fp64 rounding bound."""
    standardized = (signed - scoring.signed_means[:, None]) / scoring.signed_scales[:, None]
    score = standardized.T @ scoring.coefficients
    return score, float(np.max(_EPSILON * (np.abs(standardized.T) @ np.abs(scoring.coefficients)) * signed.shape[0]))


def _expected_class(code: int, ref_len: int, alt_len: int) -> VariantClass:
    if code == 2:
        return VariantClass.STR_VNTR_REPEAT
    if ref_len == alt_len == 1:
        return VariantClass.SNV
    if ref_len != alt_len:
        return VariantClass.DELETION if ref_len > alt_len else VariantClass.INSERTION
    return VariantClass.OTHER_COMPLEX_SV


_RECORDS = 40
_SIM_SAMPLES = 70


def _bench_sim_views(generator: np.random.Generator, trait_type: str) -> tuple[bench_sim.TrainData, bench_sim.ScoreData, dict]:
    observed = generator.integers(0, 255, size=(_RECORDS + 5, _SIM_SAMPLES), dtype=np.uint8)
    records = np.sort(generator.choice(_RECORDS + 5, size=_RECORDS, replace=False))
    cls = np.tile(np.arange(4, dtype=np.int8), _RECORDS // 4)
    ref_len = np.where(cls == 1, generator.integers(1, 4, size=_RECORDS), 1)
    alt_len = np.where(cls == 1, generator.integers(1, 4, size=_RECORDS), 1)
    alt_len = np.where(cls >= 2, generator.integers(2, 900, size=_RECORDS), alt_len)
    position = np.sort(generator.integers(10_000, 10_060, size=_RECORDS))
    quality = generator.uniform(size=_RECORDS)
    quality[[3, 17]] = 0.0
    variants = {
        "pos": position,
        "cm": position / 1e6,
        "cls": cls,
        "len_change": alt_len - ref_len,
        "ref_len": ref_len,
        "alt_len": alt_len,
        "in_gene": generator.uniform(size=_RECORDS) < 0.5,
        "in_exon": np.zeros(_RECORDS, dtype=bool),
        "log_tss_distance": generator.uniform(0, 12, size=_RECORDS),
        "in_repeat": generator.uniform(size=_RECORDS) < 0.3,
        "log_sv_length": np.where(cls == 3, np.log(alt_len), 0.0),
        "imputation_info": quality,
        "class_names": np.array(["SNV", "INDEL", "TR", "SV"]),
    }
    columns = generator.permutation(_SIM_SAMPLES)
    train_columns, test_columns = np.sort(columns[:50]), np.sort(columns[50:])
    covariates = generator.normal(size=(_SIM_SAMPLES, 3))
    phenotype = generator.normal(size=_SIM_SAMPLES) if trait_type == "quantitative" else (generator.uniform(size=_SIM_SAMPLES) < 0.3).astype(np.float64)
    names = ("sex", "age", "pc1")
    train = bench_sim.TrainData(
        variants=variants, covariates=covariates[train_columns], covariate_names=names, phenotype=phenotype[train_columns],
        trait_type=trait_type, prevalence=None if trait_type == "quantitative" else 0.3, cores=1,
        truth_half=np.zeros(train_columns.shape[0], dtype=bool), reads=None,
        _observed=observed, _columns=train_columns, _records=records,
    )
    test = bench_sim.ScoreData(variants=variants, covariates=covariates[test_columns], covariate_names=names, reads=None,
                               _observed=observed, _columns=test_columns, _records=records)
    return train, test, variants


def test_the_bench_sim_store_holds_the_training_codes_and_the_public_table(driver: _StubDriver) -> None:
    train, _test, variants = _bench_sim_views(np.random.default_rng(1), "quantitative")
    svpgs_method.fit(train)
    # The store as the fit saw it (the adapter closes and removes it once the fit returns).
    codes, table = driver.store_contents[0]
    kept = np.flatnonzero(variants["imputation_info"] > 0.0)
    np.testing.assert_array_equal(codes, train.codes(kept))
    np.testing.assert_array_equal(table.position, variants["pos"][kept])
    assert [_CLASSES[code] for code in table.variant_class] == [
        _expected_class(*row) for row in zip(variants["cls"][kept], variants["ref_len"][kept], variants["alt_len"][kept])
    ]
    # Records whose reference spans [pos, pos + ref_len) overlap, a same-POS set among them, are one group.
    firsts, first, reach = [], 0, -1
    for row, (position, length) in enumerate(zip(table.position.tolist(), table.ref_length.tolist())):
        first = first if position < reach else row
        reach = max(reach, position + max(length, 1)) if position < reach else position + max(length, 1)
        firsts.append(first)
    np.testing.assert_array_equal(table.group_first, firsts)
    assert sorted(table.annotations) == ["in_gene", "in_repeat", "len_change", "log_sv_length", "log_tss_distance", "quality"]
    np.testing.assert_array_equal(table.annotations["quality"], variants["imputation_info"][kept])
    np.testing.assert_array_equal(driver.calls[0]["covariates"][:, 1:], train.covariates)


@pytest.mark.parametrize("trait_type", ["quantitative", "binary"])
def test_bench_sim_scores_are_the_fitted_scores_of_the_test_codes(driver: _StubDriver, trait_type: str) -> None:
    train, test, variants = _bench_sim_views(np.random.default_rng(2), trait_type)
    prediction = svpgs_method.fit(train).score(test)
    scoring = driver.results[0].scoring[0]
    kept = np.flatnonzero(variants["imputation_info"] > 0.0)
    signed = test.codes(kept).astype(np.float64) - SIGNED_CODE_OFFSET
    total, rounding = _scores(scoring, signed[scoring.store_rows])
    np.testing.assert_allclose(prediction["total"], total, rtol=0.0, atol=rounding)
    structural_rows = np.isin(variants["cls"][kept][scoring.store_rows], (2, 3))
    structural, rounding = _scores(svpgs_method._restricted(scoring, structural_rows), signed[scoring.store_rows[structural_rows]])
    np.testing.assert_allclose(prediction["structural"], structural, rtol=0.0, atol=rounding)


def test_bench_sim_refuses_an_imputation_quality_outside_zero_one(driver: _StubDriver) -> None:
    train, _test, variants = _bench_sim_views(np.random.default_rng(3), "quantitative")
    variants["imputation_info"][0] = np.nan
    with pytest.raises(ValueError, match="r\\^2 in \\[0, 1\\]"):
        svpgs_method.fit(train)
    assert driver.calls == []


def test_the_harness_loads_the_method_file_its_own_way() -> None:
    assert callable(bench_sim.load_method(svpgs_method.__file__).fit)
