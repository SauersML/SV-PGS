"""benchmarks/bench_real/sv_gain_meta.py: the combined with_sv vs snv_indel test is calibrated where no trait gains,
finds a planted gain and bounds it, on small synthetic traits sharing people and families."""

from __future__ import annotations

import numpy as np
from scipy import stats

from benchmarks.bench_real import sv_gain_meta
from benchmarks.bench_real.sv_gain_meta import PairedTrait, cluster_bootstrap_counts, weighted_partial_r2


def _synthetic(generator: np.random.Generator, gain: float, people: int = 450, traits: int = 3) -> tuple[list[PairedTrait], np.ndarray, np.ndarray]:
    """Traits on overlapping held-out people in families of 1 to 3. The snv_indel arm scores g + e1 and the with_sv arm
    g + e2 + gain * h, h a part of the outcome the snv_indel arm misses: with gain 0 the arms are exchangeable."""
    sizes = generator.integers(1, 4, size=people)
    families = np.repeat(np.arange(people), sizes)[:people]
    family_count = int(families.max()) + 1
    ancestry = np.array(["eur", "afr", "amr"], dtype=object)[generator.integers(0, 3, size=family_count)][families].astype(str)
    components = generator.normal(size=(people, 2))
    shared = generator.normal(size=people)
    family_effect = generator.normal(size=family_count)[families] * 0.5
    result = []
    for index in range(traits):
        own = np.sort(generator.choice(people, size=int(people * 0.85), replace=False))
        g = 0.6 * shared[own] + 0.8 * generator.normal(size=own.shape[0])
        h = generator.normal(size=own.shape[0])
        target = g + 0.7 * h + 0.3 * components[own, 0] + family_effect[own] + 2.0 * generator.normal(size=own.shape[0])
        first, second = generator.normal(size=(2, own.shape[0]))
        covariates = np.column_stack([np.ones(own.shape[0]), components[own]])
        result.append(PairedTrait(f"trait{index}", False, own, target, covariates, g + first, g + second + gain * h))
    return result, families, ancestry


def test_the_gain_at_unit_weights_is_the_difference_of_partial_r2() -> None:
    traits, families, _ancestry = _synthetic(np.random.default_rng(1), 0.5, traits=1)
    trait = traits[0]
    gain, base = sv_gain_meta.gains(np.ones((1, families.shape[0])), trait)

    def partial(score: np.ndarray) -> float:
        projection = trait.covariates @ np.linalg.lstsq(trait.covariates, np.column_stack([trait.target, score]), rcond=None)[0]
        residual = np.column_stack([trait.target, score]) - projection
        return float(np.corrcoef(residual, rowvar=False)[0, 1] ** 2)

    assert np.isclose(gain[0], partial(trait.candidate) - partial(trait.baseline), rtol=1e-9, atol=1e-12)
    assert np.isclose(base[0], partial(trait.baseline), rtol=1e-9)
    # every person swapped turns the gain around exactly
    swapped, _ = sv_gain_meta.gains(np.ones((1, families.shape[0])), trait, np.ones(trait.people.shape[0], dtype=bool))
    assert np.isclose(swapped[0], -gain[0], rtol=1e-9)


def test_no_gain_is_found_where_none_was_planted_and_a_planted_gain_is_found_and_bounded() -> None:
    generator = np.random.default_rng(3)
    rejections, statistics, covered = [], [], []
    for _ in range(80):
        traits, families, ancestry = _synthetic(generator, 0.0)
        result = sv_gain_meta.analyse(traits, families, ancestry, int(generator.integers(1 << 30)), resamples=100, permutations=0)
        rejections.append(result["p_stouffer"] < 0.05)
        statistics.append(result["Z"])
        # the true gain is 0, so each one-sided upper bound lies above it 95% of the time
        covered.extend(result["upper_95"] >= 0.0)
    assert np.mean(rejections) <= 0.15
    assert abs(np.mean(statistics)) < 0.4 and 0.7 < np.std(statistics) < 1.4
    assert np.mean(covered) >= 0.88
    traits, families, ancestry = _synthetic(np.random.default_rng(4), 0.6)
    planted = sv_gain_meta.analyse(traits, families, ancestry, 5, resamples=100, permutations=20, permutation_resamples=40)
    assert planted["p_stouffer_one_sided"] < 0.01 and np.all(planted["estimate"] > 0)
    assert planted["common"]["p_one_sided"] < 0.01 and planted["common"]["upper_95"] > planted["common"]["estimate"] > 0
    assert calibration_ok(planted["calibration"])
    assert np.all(planted["upper_95"] > planted["estimate"]) and np.all(planted["relative_upper_95"] > planted["relative"])
    calibration = planted["calibration"]
    # swapped arms are exchangeable, so the observed Z lies above every swapped one
    assert calibration["permutations"] == 20 and calibration["p_permutation_Z_upper"] == 1 / 21
    assert abs(calibration["Z_mean"]) < 1.0 and np.all(np.isfinite(calibration["z_sd"]))
    lines = sv_gain_meta.report(planted, traits)
    assert any(line.startswith("PRIMARY common relative gain") for line in lines) and any("at most" in line for line in lines)
    assert any(line.startswith("original primary, now secondary: Stouffer") for line in lines)
    assert sv_gain_meta.report(planted, traits, "ablation")[0] == sv_gain_meta.ABLATION_LABEL and lines[0] != sv_gain_meta.ABLATION_LABEL


def calibration_ok(calibration: dict[str, object]) -> bool:
    # swapped arms are exchangeable, so the observed primary z lies above every swapped one
    return calibration["p_permutation_common_upper"] == 1 / 21 and abs(calibration["common_z_mean"]) < 1.0


def test_the_common_relative_gain_holds_its_level_and_its_interval_covers_0_without_a_gain() -> None:
    # 1,500 people per trait: at 450 every statistic here, the Stouffer Z too, spreads about 15% wider than its bootstrap
    # SE says, while the All of Us traits hold 4,000 to 8,000 held-out people each
    generator = np.random.default_rng(11)
    statistics, covered = [], []
    for _ in range(50):
        traits, families, ancestry = _synthetic(generator, 0.0, people=1500)
        result = sv_gain_meta.analyse(traits, families, ancestry, int(generator.integers(1 << 30)), resamples=100, permutations=0)
        statistics.append(result["common"]["z"])
        covered.append(result["common"]["upper_95"] >= 0.0)
    assert abs(np.mean(statistics)) < 0.4 and 0.7 < np.std(statistics) < 1.4
    assert np.mean(np.array(statistics) > stats.norm.isf(0.05)) <= 0.12 and np.mean(covered) >= 0.88


def test_the_permutation_p_ranks_the_observed_statistic_computed_on_the_swaps_resamples() -> None:
    traits, families, ancestry = _synthetic(np.random.default_rng(14), 0.2)
    seed, resamples, permutation_resamples = 15, 100, 30
    result = sv_gain_meta.analyse(traits, families, ancestry, seed, resamples=resamples, permutations=5,
                                  permutation_resamples=permutation_resamples)
    # the same resamples analyse draws: the first permutation_resamples of its joint bootstrap
    generator = np.random.default_rng(seed)
    counts = sv_gain_meta.cluster_bootstrap_counts(np.zeros(int(families.max()) + 1, dtype=np.int64), resamples, generator)
    weights = counts[:, families][:permutation_resamples]
    reference = sv_gain_meta.evaluated(traits, families, weights)
    calibration = result["calibration"]
    assert calibration["resamples"] == permutation_resamples
    assert calibration["reference"]["common_z"] == reference["common_z"] and calibration["reference"]["Z"] == reference["Z"]
    # coins that swap no family give the observed statistic, and coins that swap every family turn its gain around
    none = sv_gain_meta.evaluated(traits, families, weights, np.zeros(int(families.max()) + 1, dtype=bool))
    every = sv_gain_meta.evaluated(traits, families, weights, np.ones(int(families.max()) + 1, dtype=bool))
    assert np.isclose(none["common_z"], reference["common_z"]) and np.isclose(every["common_z"], -reference["common_z"])
    # the report names both nulls and g's denominator
    lines = sv_gain_meta.report(result, traits)
    assert any("of the arms' mean partial r^2" in line for line in lines)
    assert any(line.startswith("  weak null g = 0, family-clustered bootstrap test, one-sided") for line in lines)
    assert any(line.startswith("  PRIMARY sharp null, one-sided permutation p") for line in lines)
    common = result["common"]
    assert np.isclose(common["lower_95"], common["estimate"] - sv_gain_meta.UPPER * common["standard_error"])


def test_no_printed_count_gives_back_1_to_20_people_beside_an_exact_or_another_printed_one() -> None:
    counts = range(400)
    printed = {text: [count for count in counts if sv_gain_meta.shown(count) == text] for text in map(sv_gain_meta.shown, counts)}

    def gives_back(wholes: list[int], parts: list[int]) -> bool:
        # What a reader knows of whole less part, from every pair that prints so and has the part within the whole.
        rest = {whole - part for whole in wholes for part in parts if part <= whole}
        return bool(rest) and rest <= set(range(1, 21))

    assert gives_back([108], [100])
    for part in printed.values():
        assert not any(gives_back([whole], part) for whole in counts)
        assert not any(gives_back(whole, part) for whole in printed.values())


def test_a_null_arm_or_an_arm_fitted_under_another_key_or_seed_excludes_a_pair_and_uncertified_is_flagged(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sv_gain_meta, "OPS", str(tmp_path))
    for name, key, seed in (("aou-p1", "k", 1), ("aou-p2", "k", 1), ("aou-q1", "k", 1), ("aou-q2", "other", 2)):
        (tmp_path / name / "run" / ("fit" if name.endswith("1") else "fit.partial")).mkdir(parents=True)
        (tmp_path / name / "run" / ("fit" if name.endswith("1") else "fit.partial") / "_KEY").write_text(key + "\n", encoding="utf-8")
        (tmp_path / name / "run_config.json").write_text(f'{{"seed": {seed}}}', encoding="utf-8")
    summary = {"quarantined": {}, "uncertified": {"gout": ["with_sv (outer_criterion_met)"]}}
    assert sv_gain_meta.partners_of("aou-p1") == ["aou-p2"] and sv_gain_meta.partners_of("aou-wl15") == []
    reasons, uncertified = sv_gain_meta.validity("aou-p1", ["aou-p2"], "gout", {"snv_indel": 1e-4, "with_sv": 2e-4}, summary)
    assert reasons == [] and uncertified == ["with_sv (outer_criterion_met)"]
    reasons, _ = sv_gain_meta.validity("aou-p1", ["aou-p2"], "gout", {"snv_indel": 1.6e-35, "with_sv": float("nan")}, summary)
    assert len(reasons) == 2 and all("null" in reason for reason in reasons)
    reasons, _ = sv_gain_meta.validity("aou-q1", ["aou-q2"], "ldl", {"snv_indel": 1.0, "with_sv": 1.0}, {"quarantined": {"ldl": ["with_sv (nonfinite)"]}})
    assert len(reasons) == 3 and "cannot be scored" in reasons[0] and "fit step key" in reasons[1] and "seed" in reasons[2]
    (tmp_path / "aou-p2" / "run" / "NULL_COLLAPSE.json").write_text('{"trait": "gout", "null_collapse": true, "why": "mean |b| 1e-21"}', encoding="utf-8")
    reasons, _ = sv_gain_meta.validity("aou-p1", ["aou-p2"], "gout", {"snv_indel": 1e-4, "with_sv": 2e-4}, summary)
    assert len(reasons) == 1 and "no genetic signal" in reasons[0] and "1e-21" in reasons[0]


def _residual_r2(target: np.ndarray, score: np.ndarray, covariates: np.ndarray) -> float:
    """The partial r^2 by residualizing both on the covariates with least squares, row by row."""
    residuals = [values - covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0] for values in (target, score)]
    return float(np.corrcoef(*residuals)[0, 1] ** 2)


def _short_of_two_residual_dimensions(weights: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    """Per resample, whether its drawn rows exceed the rank of their covariates by fewer than two."""
    return np.array([drawn.sum() - np.linalg.matrix_rank(covariates[drawn]) < 2 for drawn in np.atleast_2d(weights) > 0.0])


def test_a_weighted_partial_r2_is_the_least_squares_one_on_the_repeated_rows_wherever_two_residual_dimensions_remain():
    rng = np.random.default_rng(6)
    rows = 30
    # Nine columns on 30 rows (an age-like column and its square, principal-component-like columns, a 0/1 column of
    # two rows) and resamples from all rows drawn to only a few: some drop the 0/1 column's rows, some saturate.
    age = rng.uniform(20.0, 80.0, rows)
    rare = np.zeros(rows)
    rare[:2] = 1.0
    covariates = np.column_stack([np.ones(rows), age, age**2, rng.normal(0.0, 0.01, (rows, 5)), rare])
    target = 0.02 * age + rare + rng.normal(size=rows)
    scores = np.vstack([target * 0.4 + rng.normal(size=rows), rng.normal(size=rows)])
    weights = rng.integers(0, 4, size=(400, rows)) * (rng.random((400, rows)) < rng.uniform(0.2, 1.0, (400, 1)))
    values = weighted_partial_r2(weights, covariates, target, scores)
    short = _short_of_two_residual_dimensions(weights, covariates)
    assert short.any() and (~short).sum() > 200 and np.any(weights[~short, :2].sum(axis=1) == 0.0)
    assert np.all(np.isnan(values[short]))
    for weight, value in zip(weights[~short], values[~short]):
        copies = np.repeat(np.arange(rows), weight)
        np.testing.assert_allclose(value, [_residual_r2(target[copies], score[copies], covariates[copies]) for score in scores], rtol=0.0, atol=1e-10)


def test_cluster_bootstrap_counts_draw_each_stratum_s_clusters_as_many_times_as_it_holds():
    strata = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 2])
    counts = cluster_bootstrap_counts(strata, 500, np.random.default_rng(5))
    assert counts.shape == (500, strata.shape[0]) and np.all(counts >= 0) and np.all(counts == np.round(counts))
    for stratum in range(3):
        np.testing.assert_array_equal(counts[:, strata == stratum].sum(axis=1), np.sum(strata == stratum))
    # Each cluster is drawn once per resample on average, and the same seed draws the same resamples.
    np.testing.assert_allclose(counts.mean(axis=0), 1.0, atol=0.15)
    np.testing.assert_array_equal(counts, cluster_bootstrap_counts(strata, 500, np.random.default_rng(5)))
