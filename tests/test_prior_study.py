"""The traits of the prior study come from the prior they claim, and the oracle's prior is that prior."""

import itertools
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import norm

from benchmarks.prior_study import arms, sv_gain, traits
from sv_pgs import line_integrals, scale_mixture, tilted_laws


def _table(count: int, rng: np.random.Generator) -> dict:
    labels = ["deletion", "snv", "str_vntr_repeat"]
    index = rng.choice(3, size=count, p=[0.1, 0.85, 0.05])
    return {
        "class_labels": labels, "class_index": index, "sv_length": np.where(index == 1, 1, rng.integers(1, 5_000, count)),
        "is_sv": (index == 0) & (rng.random(count) < 0.5), "frequency": rng.uniform(0.01, 0.5, count), "in_exon": (rng.random(count) < 0.05).astype(float),
        "log_tss_distance": np.log1p(rng.uniform(0, 1e5, count)),
    }


@pytest.mark.parametrize("scenario", [name for name in traits.SCENARIOS if name != "null"])
def test_expected_genetic_variance_is_the_heritability(scenario):
    table = _table(400_000, np.random.default_rng(1))
    variance = 2.0 * table["frequency"] * (1.0 - table["frequency"])
    truth, wanted = traits.draw_effects(scenario, 0, table, variance, 0.05), 0.05 * traits.own_heritability(scenario, table)
    each = variance * np.exp(truth["log_scale"]) * (truth["weights"] @ np.exp(truth["nodes"]))[truth["class_index"]]
    assert np.isclose(each.sum(), wanted)
    if scenario != "wrong":  # its fourth moment is infinite, so one draw says little
        drawn = variance * np.square(truth["effects"])
        assert abs(drawn.sum() - wanted) < 5.0 * np.sqrt(np.sum(np.square(drawn)))


@pytest.mark.parametrize("scenario", traits.REALISTIC)
def test_a_realistic_trait_has_the_published_numbers_for_each_independent_piece(scenario):
    table = _table(40_000, np.random.default_rng(2)) | {"frequency": np.random.default_rng(3).uniform(0.001, 0.5, 40_000)}
    variance = 2.0 * table["frequency"] * (1.0 - table["frequency"])
    acting, signal, cases = traits.REALISTIC[scenario]
    truth = traits.draw_effects(scenario, 0, table, variance, 1.0)
    each = variance * np.exp(truth["log_scale"]) * (truth["weights"] @ np.exp(truth["nodes"]))[truth["class_index"]]
    counted = table["frequency"] >= 0.01
    assert np.isclose(each[counted].sum() * 100_000 * (traits.information(cases) if cases else 1.0), signal * traits.PIECES)
    found = np.count_nonzero(truth["effects"][counted])
    assert abs(found - acting * traits.PIECES) < 5.0 * np.sqrt(acting * traits.PIECES)


def test_the_sv_traits_of_a_seed_differ_only_in_what_svs_do():
    table = _table(50_000, np.random.default_rng(8))
    variance, svs = 2.0 * table["frequency"] * (1.0 - table["frequency"]), table["is_sv"]
    effects = {name: traits.draw_effects(name, 3, table, variance, 0.05)["effects"] for name in traits.SV_SCENARIOS}
    one, ten = effects["sv_1"], effects["sv_10"]
    assert not np.any(effects["sv_0"][svs]) and np.any(one[svs])
    for name in ("sv_3", "sv_10", "sv_30"):
        assert np.array_equal(effects[name] != 0.0, one != 0.0)
    # One level for all other records, and the SVs' variance ten times theirs.
    causal = one != 0.0
    ratio = np.square(ten[causal] / one[causal])
    np.testing.assert_allclose(ratio[svs[causal]], 10.0 * ratio[~svs[causal]][0])
    np.testing.assert_allclose(ratio[~svs[causal]], ratio[~svs[causal]][0])
    often = effects["sv_10_often"] != 0.0
    assert np.array_equal(often[~svs], causal[~svs]) and np.all(often[causal]) and 0.08 < often[svs].mean() < 0.12


def test_the_yes_no_traits_have_the_effects_of_the_quantitative_one_behind_them():
    table = _table(5_000, np.random.default_rng(8))
    variance = 2.0 * table["frequency"] * (1.0 - table["frequency"])
    for name, (behind, _share) in traits.BEHIND.items():
        np.testing.assert_array_equal(traits.draw_effects(name, 3, table, variance, 0.05)["effects"], traits.draw_effects(behind, 3, table, variance, 0.05)["effects"])


@pytest.mark.parametrize("residual", [1.0, 0.7])
@pytest.mark.parametrize("cases", [0.5, 0.2, 0.05, 0.02])
def test_a_unit_of_liability_is_worth_what_one_variant_of_known_effect_shows(cases, residual):
    """The exact log odds ratios of one variant, everything else normal: 51, 38 and 11 of 100 people carry 0, 1 and 2 copies."""
    known = 0.05 * np.repeat([0, 1, 2], [51, 38, 11])
    threshold = brentq(lambda t: norm.sf((t - known) / residual).mean() - cases, -5.0, 5.0)
    ratios = np.diff(logit(norm.sf((threshold - 0.05 * np.arange(3)) / residual)))
    np.testing.assert_allclose(ratios, 0.05 * arms.log_odds_per_liability(known, residual, cases), rtol=0.03)


def test_what_a_unit_of_liability_is_worth_is_found_with_a_few_people_far_out():
    """Of such populations one in fourteen made whole Newton steps run away."""
    for seed in range(60):
        rng = np.random.default_rng([5, seed])
        known = 0.29 * rng.standard_normal(1_500)
        for carriers in rng.integers(1, 16, 12):  # rare variants, each with a large effect
            known[rng.choice(1_500, carriers, replace=False)] += rng.standard_normal() * np.sqrt(0.3 / 12 * 1_500 / carriers)
        slope = arms.log_odds_per_liability(known, np.sqrt(0.95), 0.02)
        threshold = brentq(lambda place, known=known: norm.sf((place - known) / np.sqrt(0.95)).mean() - 0.02, -20.0, 60.0)
        risk = norm.sf((threshold - known) / np.sqrt(0.95))
        level = brentq(lambda level, known=known, slope=slope: np.mean(expit(level + slope * known)) - 0.02, -300.0, 300.0)
        assert slope > 0.0 and np.mean((risk - expit(level + slope * known)) * known) == pytest.approx(0.0, abs=1e-9)


def test_tail_nodes_give_a_t_distribution():
    from scipy import stats

    nodes, weights = traits.tail_nodes(traits.TAIL_FREEDOM, 0.5)
    for point in (0.5, 1.0, 2.0, 4.0):
        assert np.isclose(weights @ stats.norm.cdf(point / np.exp(0.5 * nodes)), stats.t.cdf(point, traits.TAIL_FREEDOM), atol=2e-3)


def test_the_oracle_holds_the_true_density():
    from benchmarks.prior_study.arms import density_hyperparameters
    from sv_pgs.scale_mixture import class_log_density, scale_mixture_prior

    table = _table(500, np.random.default_rng(2))
    nodes, weights, scale, classes = traits.architecture("classes", table)
    prior = scale_mixture_prior(
        class_index=classes, log_variance_offset=scale, annotation_design=np.zeros((500, 0)), annotation_groups=(),
        nodes=nodes, floor=nodes[0], top=nodes[-1],
    )
    density = np.exp(class_log_density(prior, density_hyperparameters(prior, weights).coefficients))
    np.testing.assert_allclose(density, weights, atol=1e-9)


def test_exact_gaussian_is_the_dense_posterior():
    from scipy.optimize import minimize_scalar

    from benchmarks.prior_study.exact_reml import fit_exact_gaussian

    rng = np.random.default_rng(3)
    records, people, draws = 300, 500, 400
    genotypes = rng.binomial(2, rng.uniform(0.05, 0.5, records)[:, None], (records, people)).astype(np.float64)
    genotypes[1::2] = np.where(rng.random((records // 2, people)) < 0.9, genotypes[::2], genotypes[1::2])  # neighbours in LD
    genotypes -= genotypes.mean(axis=1, keepdims=True)
    covariates = np.column_stack([np.ones(people), rng.standard_normal((people, 2))])
    variance = np.array([0.6, 0.2]) / genotypes.var(axis=1).sum()
    phenotypes = genotypes.T @ (rng.standard_normal((records, 2)) * np.sqrt(variance)) + rng.standard_normal((people, 2)) + covariates[:, 1:]
    fitted = fit_exact_gaussian(genotypes.astype(np.float32), covariates, phenotypes, draws, 1)

    complement = np.linalg.svd(covariates)[0][:, 3:]
    values, vectors = np.linalg.eigh(complement.T @ genotypes.T @ genotypes @ complement)
    rotated = vectors.T @ complement.T @ phenotypes
    for trait in range(2):
        def objective(log_noise, trait=trait):
            spread = values + np.exp(log_noise)
            return values.size * np.log(np.sum(rotated[:, trait] ** 2 / spread)) + np.log(spread).sum()

        best = minimize_scalar(objective, bounds=(0.0, 12.0), method="bounded").x
        noise = fitted.noise_variance[trait] / fitted.variance[trait]
        assert objective(np.log(noise)) - objective(best) < 0.05  # twice the log likelihood; the determinant is an estimate
        assert np.isclose(fitted.variance[trait], np.sum(rotated[:, trait] ** 2 / (values + noise)) / values.size, rtol=1e-3)
        precision = genotypes @ complement @ complement.T @ genotypes.T + noise * np.eye(records)
        mean = np.linalg.solve(precision, genotypes @ complement @ complement.T @ phenotypes[:, trait])
        np.testing.assert_allclose(fitted.effects[:, trait, 0], mean, atol=2e-3 * np.abs(mean).max())
        covariance = fitted.noise_variance[trait] * np.linalg.inv(precision)
        sample = fitted.effects[:, trait, 1:].astype(np.float64) - mean[:, None]
        scaled = np.einsum("ij,ij->j", sample, np.linalg.solve(covariance, sample)) / records
        assert abs(scaled.mean() - 1.0) < 5.0 * np.sqrt(2.0 / (records * draws))
        assert np.linalg.norm(sample.mean(axis=1)) < 1.5 * np.sqrt(np.trace(covariance) / draws)


def test_the_sampler_under_a_given_gaussian_prior_is_the_dense_posterior():
    rng = np.random.default_rng(11)
    genotypes, covariates = rng.standard_normal((60, 300)).astype(np.float32), np.column_stack([np.ones(300), rng.standard_normal(300)])
    genotypes[1::2] = 0.9 * genotypes[::2] + 0.4 * genotypes[1::2]
    genotypes -= genotypes.mean(axis=1, keepdims=True)
    scale, noise = rng.uniform(-1.0, 1.0, 60), 0.8
    phenotype = genotypes.T @ (0.1 * rng.standard_normal(60)) + np.sqrt(noise) * rng.standard_normal(300) + covariates @ [1.0, 2.0]
    truth = {"weights": np.array([[0.0, 1.0]]), "nodes": np.array([-40.0, np.log(0.01)]), "log_scale": scale, "class_index": np.zeros(60, dtype=int)}
    found = arms.given_exactly(genotypes, covariates, phenotype, noise, truth)
    beyond = genotypes - genotypes @ covariates @ np.linalg.pinv(covariates)
    expected = np.linalg.solve(beyond @ beyond.T / noise + np.diag(np.exp(-scale) / 0.01), beyond @ phenotype / noise)
    np.testing.assert_allclose(found.effects[:, 0, 0], expected, atol=0.02 * np.abs(expected).max())
    np.testing.assert_allclose(found.variance[0], 0.01 * np.exp(scale))
    assert found.meta["converged"] and found.effects.shape[2] > 100


def test_the_highest_bound_is_that_of_the_best_factorized_posterior():
    from scipy.optimize import minimize

    from benchmarks.prior_study.bound import best_bounds

    rng = np.random.default_rng(4)
    people, records = 120, 60
    genotypes = rng.standard_normal((records, people)) + 0.7 * rng.standard_normal((1, people))
    covariates = np.column_stack([np.ones(people), rng.standard_normal(people)])
    phenotype = genotypes.T @ (0.15 * rng.standard_normal(records)) + rng.standard_normal(people) + covariates @ [2.0, -1.0]
    projection = np.eye(people) - covariates @ np.linalg.pinv(covariates)
    design, outcome, freedom = projection @ genotypes.T, projection @ phenotype, people - 2

    def bound(variance: float, noise: float) -> float:
        """Written out for the posterior itself: the expected log likelihood less the divergence from the prior."""
        mean = np.linalg.solve(design.T @ design + noise / variance * np.eye(records), design.T @ outcome)
        lengths = np.square(design).sum(axis=0)
        spread = 1.0 / (lengths / noise + 1.0 / variance)
        misfit = np.square(outcome - design @ mean).sum() + lengths @ spread
        divergence = 0.5 * np.sum((np.square(mean) + spread) / variance - 1.0 - np.log(spread / variance))
        return -0.5 * freedom * np.log(noise) - 0.5 * misfit / noise - divergence

    highest = minimize(lambda logs: -bound(*np.exp(logs)), np.log([0.02, 1.0]), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
    nothing = -0.5 * freedom * (np.log(np.square(outcome).sum() / freedom) + 1.0)
    (found,) = best_bounds(genotypes, covariates, phenotype[:, None])
    assert np.isclose(found.rise, -highest.fun - nothing, atol=1e-3) and found.rise > 1.0
    assert np.isclose(np.log(found.variance), highest.x[0], atol=0.03)  # the grid's step


def test_a_fit_found_nothing_if_its_score_is_far_too_small_whatever_its_prior_says():
    from benchmarks.prior_study import convergence

    def row(learned: float, slope: float | None, stages: list[str]) -> dict:
        record = {
            "arm": "full", "scenario": "sv_per_base_h0.05_s1", "train_count": 5_000, "records": 10_000, "cores": 4, "r2": 0.1, "slope": slope, "coverage": 0.9,
            "converged": stages[-1] == "certified", "stages": stages, "fit_seconds": 61.3, "peak_rss_gb": 2.7, "variance": {"true": 0.05, "learned": learned},
        }
        found = convergence.fit_row(record, "abc", "3.12", "some processor")
        assert set(found) <= set(convergence.FIELDS)
        return found

    for learned, slope in ((1e6, 40.0), (1e-12, -1e9), (0.0, None), (0.0, float("nan"))):
        assert row(learned, slope, ["certified"])["found_nothing"] == "yes"
    assert row(20.0, 1.1, ["certified"])["found_nothing"] == "no"  # a heavy tail beside a good prediction
    gave_up = row(1e6, 40.0, ["model 0: its empirical Bayes made no certified rise of V in 8 trials, its no-progress budget; uncertified", "certified"])
    assert (gave_up["scenario"], gave_up["heritability"], gave_up["seed"], gave_up["converged"]) == ("sv_per_base", "0.05", "1", "yes")
    assert gave_up["note"] == "its empirical Bayes made no certified rise of V in 8 trials; certified" and gave_up["last_stage_certified"] == "yes"


def test_measured_codes_are_calibrated_with_the_stated_reliability(tmp_path):
    rng = np.random.default_rng(4)
    records, people = 60, 40_000
    frequency = rng.uniform(0.1, 0.5, records)
    genotypes = rng.binomial(2, frequency[:, None], (records, people)).astype(np.uint8)
    names = np.array(["snv", "str_vntr_repeat", "deletion"])[np.arange(records) % 3]
    np.save(tmp_path / "observed_truth.npy", genotypes * np.uint8(127))
    np.savez(tmp_path / "study_table.npz", class_names=names, sv_length=np.where(names == "snv", 1, 200), frequency=frequency)
    traits.write_measured(tmp_path)
    r2 = np.load(tmp_path / "imputation_measured.npz")["info"]
    observed = np.load(tmp_path / "observed_measured.npy") / 127.0
    assert np.all(r2[names == "snv"] == 1.0) and np.array_equal(observed[names == "snv"], genotypes[names == "snv"])
    assert np.any(r2 == 0.0) and np.all(np.ptp(observed[r2 == 0.0], axis=1) == 0.0)
    for row in np.flatnonzero((r2 > 0.05) & (r2 < 1.0)):
        covariance = np.cov(observed[row], genotypes[row])
        assert np.isclose(covariance[0, 1] ** 2 / (covariance[0, 0] * covariance[1, 1]), r2[row], atol=0.02)
        assert np.isclose(covariance[0, 1] / covariance[0, 0], 1.0, atol=0.1)


def test_gene_annotations_match_a_search_over_every_gene(tmp_path):
    import gzip

    from benchmarks.prior_study import cohort

    rng = np.random.default_rng(6)
    start = rng.integers(0, 5_000, 12)
    end = start + rng.integers(1, 400, 12)
    forward = rng.random(12) < 0.5
    with gzip.open(tmp_path / "genes.gz", "wt") as handle:
        for gene in range(12):  # one exon each, the gene's first half
            strand, half = "+" if forward[gene] else "-", (start[gene] + end[gene] + 1) // 2
            handle.write("\t".join(["0", "name", "chr22", strand, str(start[gene]), str(end[gene]), "0", "0", "1", f"{start[gene]},", f"{half},"]) + "\n")
        handle.write("0\tname\tchr1\t+\t0\t9999\t0\t0\t1\t0,\t9999,\n")
    first = rng.integers(0, 6_000, 500)
    last = first + rng.integers(1, 300, 500)
    found = cohort.gene_annotations(tmp_path / "genes.gz", "chr22", first, last)
    sites = np.where(forward, start, end - 1)
    gap = np.maximum(np.maximum(first[:, None] - sites, sites - last[:, None] + 1), 0)
    np.testing.assert_allclose(found["log_tss_distance"], np.log1p(gap.min(axis=1)))
    for name, stop in (("in_gene", end), ("in_exon", (start + end + 1) // 2)):
        np.testing.assert_array_equal(found[name], np.any((start < last[:, None]) & (stop > first[:, None]), axis=1))


def test_a_replacement_nobody_calls_is_an_error():
    from types import SimpleNamespace

    from benchmarks.prior_study.arms import replaced

    module = SimpleNamespace(__name__="engine", prior=lambda: "production")
    with replaced(module, prior=lambda: "arm"):
        assert module.prior() == "arm"
    assert module.prior() == "production"
    with pytest.raises(RuntimeError, match="never called prior"), replaced(module, prior=lambda: "arm"):
        pass


@pytest.fixture(scope="module")
def small_cohort(tmp_path_factory):
    """900 people, 600 of them to train, and 200 records, every second one a near copy of the one before, with one trait."""
    root, rng = tmp_path_factory.mktemp("cohort"), np.random.default_rng(7)
    records, people = 200, 900
    genotypes = rng.binomial(2, rng.uniform(0.05, 0.5, records)[:, None], (records, people))
    genotypes[1::2] = np.where(rng.random((records // 2, people)) < 0.9, genotypes[::2], genotypes[1::2])
    np.save(root / "observed_truth.npy", (127 * genotypes).astype(np.uint8))
    length = np.where(rng.random(records) < 0.2, rng.integers(50, 5_000, records), 0)
    change = np.where(np.arange(records) % 4 < 2, -length, length)
    position = 10_000 * np.arange(1, records + 1)
    np.savez(
        root / "variants.npz", pos=position, cm=position / 1e6, ref_len=1 + np.maximum(-change, 0), alt_len=1 + np.maximum(change, 0), cls=np.where(length > 0, 3, 0),
        len_change=change, svtype=np.full(records, "."), in_exon=rng.random(records) < 0.1, in_gene=rng.random(records) < 0.5,
        log_tss_distance=np.log1p(rng.uniform(0, 1e5, records)),
    )
    np.savez(
        root / "samples.npz", is_test=np.arange(people) >= 600, sex=rng.integers(0, 2, people), age=rng.uniform(20, 80, people), batch=rng.integers(0, 2, people),
        group=rng.integers(0, 2, people), group_names=np.array(["first", "second"]), realized_proportions=rng.dirichlet(np.ones(5), people),
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", ["traits", "--cohort", str(root), "--seeds", "1", "--scenarios", "infinitesimal", "sv_30", "--heritabilities", "0.5"])
        traits.main()
    return root


def test_the_share_of_an_sv_that_a_score_recovers(small_cohort, tmp_path):
    # One causal record stands for the SV. A score with everything but what only that record carries recovers 0 of it, one
    # with half of it a half, the true genetic value all.
    cohort = arms.Cohort.open(small_cohort, "truth", 600)
    row = np.array([np.load(small_cohort / "study" / "infinitesimal_h0.5_s0" / "truth.npz")["causal"][3]])
    others = np.setdiff1d(np.arange(200), row)
    known, seen = (np.column_stack([np.ones(people.size), cohort.dosages(others, people).T]) for people in (cohort.training, cohort.test))
    predicted = seen @ np.linalg.lstsq(known, cohort.dosages(row, cohort.training)[0], rcond=None)[0]
    trait = sv_gain.Trait(cohort, row, predicted[None], np.zeros((1, cohort.test.size)), "all", "infinitesimal_h0.5_s0")
    everyone, unseen, _genetic, (count, whole, beyond) = trait.groups["all"]
    record = {
        "arm": "full", "measurement": "truth", "r2": 0.4, "slope": 1.1, "ancestry": {name: {"r2": 0.3, "slope": 0.9} for name in ("first", "second")},
        "converged": False, "records": 200, "fit_seconds": 1.0, "peak_rss_gb": 0.5, "cores": 1,
    }
    for share in (0.0, 0.5, 1.0):
        np.save(tmp_path / "scores.npy", trait.genetic_value - (1.0 - share) * unseen[:, 0])
        recovered = trait.recovered(tmp_path)
        assert recovered.shape == (3,) and recovered[0] == pytest.approx(share, abs=1e-5)
        # Of the SV's whole part it lacks (1 - share) times the regression of the unseen part on the whole.
        lacks = (1.0 - share) * trait.carried["all"][:, 0] @ unseen[:, 0] / np.square(trait.carried["all"][:, 0]).sum()
        assert trait.recovered(tmp_path, whole=True)[0] == pytest.approx(1.0 - lacks, abs=1e-5)
        rows = [dict(zip(sv_gain.FIT_COLUMNS, values, strict=True)) for values in trait.fit_rows(record, tmp_path)]
        # The score lacks (1 - share) of the unseen part and nothing else.
        assert rows[0]["error"] == pytest.approx((1.0 - share) ** 2 * beyond, abs=1e-9)
        assert rows[0]["variants"] == "all" and rows[0]["method"] == "full" and rows[0]["note"] is None
    assert [(one["scored"], one["r2"], one["converged"]) for one in rows] == [("all", 0.4, "no"), ("first", 0.3, "no"), ("second", 0.3, "no")]
    assert [rows[0][name] for name in sv_gain.TRAIT] == ["infinitesimal", "0.5", 0, "all", 600] and rows[0]["commit"] is None
    assert count == 1 and 0.0 < beyond < whole < 1.0
    # How much of a learned prior was tried; nothing is said of one that isn't learned.
    learned = {**record, "weights": {"roughness": 3.0, "length": None, "class": None}, "untried": ["class"]}
    tried = [dict(zip(sv_gain.FIT_COLUMNS, next(trait.fit_rows(one, tmp_path)), strict=True)) for one in (learned, record)]
    assert [[one[name] for name in sv_gain.WEIGHTS] for one in tried] == [[3, 2, 1], [None] * 3] and tried[0]["note"] == "never tried: class"
    assert [one["strength_per_causal"] for one in rows] == [trait.strength_per_causal] * 3 and trait.strength_per_causal == pytest.approx(600 * 0.5 / 200, rel=0.5)
    failed = [dict(zip(sv_gain.FIT_COLUMNS, values)) for values in trait.fit_rows({**record, "failed": True}, tmp_path / "no scores")]
    assert [(one["r2"], one["error"], one["note"]) for one in failed] == [(None, None, "ended without a score")] * 3
    assert [one[0] for one in trait.svs] == ["all", "first", "second"]
    for scored, record_row, _kind, _frequency, _strength, share, r2_trained, r2_all in trait.svs:
        assert record_row == row[0] and share == pytest.approx(trait.groups[scored][3][1]) and r2_trained < 1.0 and r2_all == pytest.approx(0.0)
    # Without the predictions what an SV holds is known all the same, and only what the others leave of it isn't.
    alone = sv_gain.Trait(cohort, row, None, None, "all", "infinitesimal_h0.5_s0")
    assert alone.groups["all"][3][:2] == trait.groups["all"][3][:2] and np.isnan(alone.groups["all"][3][2]) and np.isnan(alone.recovered(tmp_path)).all()
    assert [one[:6] for one in alone.svs] == [one[:6] for one in trait.svs] and all(np.isnan(one[6:]).all() for one in alone.svs)
    cohort.codes[1] = cohort.codes[0]  # this process's copy only
    expected = (np.square(np.corrcoef(trait.beyond(cohort.dosages(np.arange(200), cohort.test).T, everyone).T)) > 0.9).sum(axis=0) - 1
    np.testing.assert_array_equal(sv_gain.close_records(cohort, np.arange(200), everyone), expected)
    assert expected[0] == expected[1] == 1


def test_a_groups_gain_per_share_is_compared_with_the_training_groups_on_the_same_traits():
    r2 = {"all": (0.15, 0.37), "without SVs": (0.10, 0.30, 0.90)}
    fits = [
        {**dict.fromkeys(sv_gain.FIT_COLUMNS, ""), "scenario": "sv_10", "trained": "all", "method": "full", "variants": variants, "seed": str(seed), "scored": scored, "r2": str(factor * value), "sv_share": str(share)}
        for variants, values in r2.items() for seed, value in enumerate(values) for scored, factor, share in (("all", 1.0, 0.2), ("EUR", 2.0, 0.25))
    ]
    everyone, european = (dict(zip(sv_gain.GROUPS_COLUMNS, values, strict=True)) for values in sv_gain.group_rows([*fits, {**fits[0], "seed": "2", "r2": ""}]))
    names = "traits", "gain_per_sv_share", "se", "less_training_group", "less_training_group_se"
    assert [everyone[name] for name in names] == pytest.approx([2, 0.3, 0.05, 0.0, 0.0])
    # In Europeans the gain is .24 of .5; leaving a trait out gives .40 less .25 and .56 less .35.
    assert european["scored"] == "EUR" and [european[name] for name in names] == pytest.approx([2, 0.48, 0.08, 0.18, 0.03])


def test_the_recovered_part_is_pooled_over_the_svs_of_the_training_group():
    known = {"scenario": "sv_10", "heritability": "0.05", "trained": "all", "people": 100, "kind": "sv_deletion", "r2_all": 0.5, "close_records": 0}
    svs = [
        {name: str({**known, **dict(zip(("seed", "scored", "frequency", "strength", "r2_trained", "recovered full, all"), values))}.get(name, "")) for name in sv_gain.SV_COLUMNS}
        for values in ((0, "all", 0.2, 20.0, 0.5, 0.8), (0, "all", 0.995, 2.0, 0.0, 0.2), (1, "all", 0.3, 40.0, 0.75, 1.0), (1, "EUR", 0.3, 40.0, 0.75, 9.0))
    ]
    rows = {(row["group"], row["value"]): row for row in (dict(zip(sv_gain.RECOVERED_COLUMNS, values, strict=True)) for values in sv_gain.recovered_rows(svs))}
    every = rows["all", "all"]
    assert (every["method"], every["variants"], every["svs"]) == ("full", "all", 3)
    assert every["recovered"] == pytest.approx((10.0 * 0.8 + 2.0 * 0.2 + 10.0) / 22.0) and every["se"] == pytest.approx(0.5 * (1.0 - 8.4 / 12.0))
    assert rows["minor_allele_frequency", "below 0.01"]["recovered"] == pytest.approx(0.2) and rows["strength", "30 to 100"]["svs"] == 1
    assert {value for group, value in rows if group == "strength"} == {"1 to 3", "10 to 30", "30 to 100"}


def test_the_learned_share_doesnt_depend_on_the_weights_of_the_other_records():
    # Each trait has one SV that Europeans carry and one that they don't. Of the first the fits with SVs learned 80%. In East
    # Asians the other records' weights are worth less, and the fit without SVs holds half of what they leave.
    known = {"scenario": "sv_10_often", "heritability": "0.05", "trained": "EUR", "people": "100"}
    svs, fits = [], []
    for seed in ("0", "1"):
        for scored, carried, new in (("EUR", (0.2, 0.3, 0.6, 0.0, 0.8), (0.0, 0.0, "", "", "")), ("EAS", (0.1, 0.2, -1.0, 0.5, 0.9), (0.3, 0.6, 0.0, 0.0, 0.0))):
            for record, values in (("7", carried), ("9", new)):
                found = dict(zip(("frequency", "share", "r2_trained", "recovered full, without SVs", "recovered full, all"), values))
                svs.append({**dict.fromkeys(sv_gain.SV_COLUMNS, ""), **known, "seed": seed, "scored": scored, "record": record, **{name: str(value) for name, value in found.items()}})
            for variants, error in (("without SVs", 0.7), ("all", 0.5)):
                share = sum(float(row["share"]) for row in svs if (row["seed"], row["scored"]) == (seed, scored))
                fits.append({**dict.fromkeys(sv_gain.FIT_COLUMNS, ""), **known, "seed": seed, "scored": scored, "method": "full", "variants": variants, "error": str(error), "sv_share": str(share)})
    home, abroad = (dict(zip(sv_gain.LEARNED_COLUMNS, values, strict=True)) for values in sv_gain.learned_rows(svs, fits))
    assert (home["scored"], abroad["scored"], home["traits"], home["svs"], abroad["svs"]) == ("EUR", "EAS", 2, 2, 2)
    names = "recovered_without", "recovered_with", "learned_share", "se", "less_training_group", "uncarried_share"
    assert [home[name] for name in names] == pytest.approx([0.0, 0.8, 0.8, 0.0, 0.0, 0.0])
    assert [abroad[name] for name in names] == pytest.approx([0.5, 0.9, 0.8, 0.0, 0.0, 0.75])
    assert abroad["recovered_uncarried"] == pytest.approx(0.0) and np.isnan(home["recovered_uncarried"])
    # Its weights leave .4 of the carried SV in Europeans. In East Asians they leave 2, of an SV with a quarter of the SVs' variance.
    assert [one["forecast_per_share"] for one in (home, abroad)] == pytest.approx([0.8 * 0.4, 0.8 * 2.0 * 0.25])
    assert [one["error_per_share"] for one in (home, abroad)] == pytest.approx([0.2 / 0.3, 0.2 / 0.8])


@pytest.mark.parametrize("arm", [pytest.param(arm, marks=pytest.mark.slow) if arm.startswith("full") else arm for arm in arms.ARMS])
def test_every_part_of_the_engine_an_arm_replaces_is_there_and_is_called(arm, small_cohort, tmp_path, monkeypatch):
    # The arms replace parts of the engine by name. Each is fitted here, with every replacement required: one whose name is
    # gone, or that the engine no longer calls, fails. The line integrals
    # that ``svs_given`` replaces are taken only where the Laplace form fails, and two searches are compared only where the first one
    # misses its criterion, which this small problem may not need: they have tests of their own. So does ``_average_priors``, which only a
    # yes/no trait calls.
    replaced, names = arms.replaced, []

    def required(module, required=True, **values):
        names.extend(values)
        needed = not {"_lines", "take_better", "_average_priors"} & set(values)
        return replaced(module, required=needed, **values)

    monkeypatch.setattr(arms, "replaced", required)
    scenario = "sv_30" if arm == "svs_given" else "infinitesimal"
    options = ["--train", "600", "--scenarios", scenario, "--heritabilities", "0.5", "--seeds", "0"]
    monkeypatch.setattr(sys, "argv", ["arms", "fit", "--cohort", str(small_cohort), "--arm", arm, "--out", str(tmp_path), *options])
    arms.main()
    record = json.loads((tmp_path / f"{arm}_truth_all_n600" / f"{scenario}_h0.5_s0" / "result.json").read_text())
    assert not record.get("failed") and record["r2"] > 0.3
    assert 1 / 3 < record["variance"]["posterior"] / record["variance"]["realized"] < 3
    assert arm.startswith("exact") or (names and record["stages"])
    # Which weights the returned fit never tried is known of every prior that is learned.
    if arm in ("one_gaussian", "oracle") or arm.startswith("exact"):
        assert record.get("untried") is None
    else:
        assert set(record["untried"]) <= set(record["weights"])


def test_a_few_people_of_another_group_replace_as_many_at_home(small_cohort):
    group = np.load(small_cohort / "samples.npz")["group"]
    alone, few, more = (arms.Cohort.open(small_cohort, "truth", 200, name).training for name in ("first", "first+second:30", "first+second:60"))
    assert np.all(group[alone] == 0) and [few.size, more.size] == [200, 200]
    assert [int(np.sum(group[people] == 1)) for people in (few, more)] == [30, 60]
    assert set(more[group[more] == 0]) < set(few[group[few] == 0]) < set(alone) and set(few[group[few] == 1]) < set(more[group[more] == 1])


def test_changed_svs_are_changed_in_memory_only(small_cohort):
    before = (small_cohort / "observed_truth.npy").read_bytes()
    true, misread = (np.array(arms.Cohort.open(small_cohort, name, 200, "first").codes) for name in ("truth", "misread_0.5"))
    np.testing.assert_array_equal(np.flatnonzero((true != misread).any(axis=1)), np.flatnonzero(np.load(small_cohort / "study_table.npz")["is_sv"]))
    assert (small_cohort / "observed_truth.npy").read_bytes() == before


def test_a_line_past_a_held_density_is_the_objective_itself():
    # ``svs_given`` holds the SVs' density at the line's origin and lets no direction move it. The engine's lines must then be what
    # each record's own log normalizer and the penalty add up to at every step, as they are without a held density.
    rng = np.random.default_rng(3)
    classes = np.repeat([0, 1], [40, 10])
    effect = rng.normal(-1.0, 0.3, 50)
    cavity = tilted_laws.Cavity(precision=rng.uniform(5.0, 50.0, 50), shift=rng.normal(0.0, 10.0, 50))
    with arms.svs_given(lambda: effect, 0.1):
        prior = arms.stage2_wiring.scale_mixture_prior(
            class_index=classes, log_variance_offset=np.zeros(50), annotation_design=np.zeros((50, 0)), annotation_groups=[], nodes=np.linspace(-12.0, 2.0, 29), floor=-8.0, top=2.0,
        )
        origin, direction = rng.normal(0.0, 0.3, (2, prior.coefficient_size))
        weights, steps = np.zeros(len(prior.smoothing_blocks)), np.array([0.0, -1.0, 0.5, 2.0])
        line = line_integrals._lines(prior, weights, origin, direction[:, None], cavity, 1 << 24)({0: steps})[0]
        direct = []
        for step in steps:
            point = origin + step * direction
            moments = tilted_laws.tilted_moments(prior, scale_mixture.MixtureHyperparameters(coefficients=point, log_smoothing=weights), cavity, 1 << 24)
            direct.append(moments.log_normalizer.sum() - scale_mixture._penalty_value(prior, weights, point)[0])
        held = np.exp(scale_mixture.class_log_density(prior, origin + direction)[1])
    np.testing.assert_allclose(line - line[0], np.array(direct) - direct[0], rtol=1e-8, atol=1e-8)
    assert np.abs(np.diff(line)).min() > 0.01
    np.testing.assert_allclose(np.sort(held)[-2:], [0.1, 0.9])


@pytest.mark.parametrize("arm", ["one_gaussian", "oracle"])
def test_a_fit_without_the_svs_sees_none_of_them_and_is_judged_on_all(arm, small_cohort, tmp_path, monkeypatch):
    before, records = (small_cohort / "observed_truth.npy").read_bytes(), {}
    for measurement in ("truth", "without_svs"):
        options = ["--measurement", measurement, "--train", "250", "--train-group", "first", "--scenarios", "sv_30", "--heritabilities", "0.5", "--seeds", "0"]
        monkeypatch.setattr(sys, "argv", ["arms", "fit", "--cohort", str(small_cohort), "--arm", arm, "--out", str(tmp_path), *options])
        arms.main()
        records[measurement] = json.loads((tmp_path / f"{arm}_{measurement}_first_n250" / "sv_30_h0.5_s0" / "result.json").read_text())
    svs = int(np.sum(np.load(small_cohort / "variants.npz")["cls"] == 3))
    seen = {name: sum(part["records"] for part in record["class"].values()) for name, record in records.items()}
    assert seen["truth"] - seen["without_svs"] == svs > 0
    assert not any(record.get("failed") for record in records.values())
    assert (small_cohort / "observed_truth.npy").read_bytes() == before


def test_a_yes_no_score_is_judged_in_log_odds_and_an_svs_strength_on_the_liability(small_cohort, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["traits", "--cohort", str(small_cohort), "--seeds", "1", "--scenarios", "cases_10", "--heritabilities", "0.5"])
    traits.main()
    cohort, name = arms.Cohort.open(small_cohort, "truth", 600), "cases_10_h0.5_s0"
    drawn = dict(np.load(small_cohort / "study" / name / "truth.npz"))
    trait = sv_gain.Trait(cohort, drawn["causal"][:1], None, None, "all", name)
    unit = arms.log_odds_per_liability(drawn["genetic_value"] + traits.covariate_part(dict(np.load(small_cohort / "samples.npz"))), np.sqrt(0.5), 0.1)
    assert unit > 1.5
    np.save(tmp_path / "scores.npy", unit * drawn["genetic_value"][cohort.test])
    np.testing.assert_allclose(trait.error(tmp_path), 0.0, atol=1e-12)
    assert trait.recovered(tmp_path, whole=True)[0] == pytest.approx(1.0)
    held = trait.groups["all"][0]
    on_liability = trait.beyond(drawn["genetic_value"][cohort.test][held], held).var()
    assert trait.strength_per_causal == pytest.approx(600 * traits.information(0.1) * on_liability / drawn["causal"].size)


def test_the_true_prior_of_a_yes_no_trait_is_given_in_log_odds(small_cohort, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["traits", "--cohort", str(small_cohort), "--seeds", "1", "--scenarios", "cases_10", "--heritabilities", "0.5"])
    traits.main()
    options = ["--train", "600", "--scenarios", "cases_10", "--heritabilities", "0.5", "--seeds", "0"]
    monkeypatch.setattr(sys, "argv", ["arms", "fit", "--cohort", str(small_cohort), "--arm", "oracle", "--out", str(tmp_path), *options])
    arms.main()
    folder = tmp_path / "oracle_truth_all_n600" / "cases_10_h0.5_s0"
    record, prior = json.loads((folder / "result.json").read_text()), dict(np.load(folder / "prior.npz"))
    drawn = dict(np.load(small_cohort / "study" / "cases_10_h0.5_s0" / "truth.npz"))
    given = np.exp(prior["log_scale"]) * (np.exp(prior["log_density"]) @ np.exp(prior["nodes"]))[prior["class_index"]]
    on_liability = np.exp(drawn["log_scale"]) * (drawn["weights"] @ np.exp(drawn["nodes"]))[drawn["class_index"]]
    samples = dict(np.load(small_cohort / "samples.npz"))
    known = drawn["genetic_value"] + traits.covariate_part(samples)
    unit = arms.log_odds_per_liability(known, np.sqrt(0.5), 0.1)
    lost = minimize(lambda line: np.mean(np.logaddexp(0.0, line[0] + line[1] * known) - drawn["risk"] * (line[0] + line[1] * known)), [0.0, 1.0])
    assert np.isclose(unit, lost.x[1], rtol=0.05)  # the drawn threshold is that of 900 people's own liabilities
    expected = on_liability[prior["rows"]] * np.square(prior["deviation"] * unit)
    np.testing.assert_allclose(given, expected, rtol=1e-6)
    assert np.isclose(record["variance"]["true"], record["variance"]["learned"], rtol=1e-6)
    # The exact score under the same prior is in the same unit. Ridge regression's is that of the zeros and ones over their variance.
    from benchmarks.prior_study.exact_reml import fit_exact_gaussian
    from benchmarks.prior_study import medium_svs

    monkeypatch.setattr(sys, "argv", ["medium_svs", "exact", "--cohort", str(small_cohort), "--fits", str(tmp_path), "--people", "600", "--traits", "cases_10_h0.5", "--seeds", "0",
                                      "--methods", "exact_under_oracle", "exact_under_full", "--workers", "1"])
    medium_svs.main()
    assert not (tmp_path / "exact_under_full_truth_all_n600").exists()  # that fit wasn't made
    monkeypatch.setattr(sys, "argv", ["arms", "fit", "--cohort", str(small_cohort), "--arm", "exact_gaussian", "--out", str(tmp_path), *options])
    arms.main()
    package, exact, ridge = (np.load(tmp_path / f"{arm}_truth_all_n600" / folder.name / "scores.npy") for arm in ("oracle", "exact_under_oracle", "exact_gaussian"))
    assert np.corrcoef(package, exact)[0, 1] > 0.95 and 0.85 < np.std(exact) / np.std(package) < 1.18
    cohort = arms.Cohort.open(small_cohort, "truth", 600)
    trained, held = (cohort.dosages(np.arange(200), people) for people in (cohort.training, cohort.test))
    centre, covariates, cases = trained.mean(axis=1, keepdims=True), cohort.covariates[cohort.training], drawn["phenotype"][cohort.training]
    plain = fit_exact_gaussian((trained - centre).astype(np.float32), covariates, cases[:, None], arms.DRAW_COUNT, traits.STUDY_SEED).effects[:, 0, 0] @ (held - centre)
    left = np.sum(np.square(cases - covariates @ np.linalg.lstsq(covariates, cases, rcond=None)[0])) / (600 - covariates.shape[1])
    np.testing.assert_allclose(ridge, plain / left, atol=1e-3 * np.std(ridge))
    assert 0.05 < left < 0.1  # with 10% cases it is .09 less what the covariates say


def test_the_quadratic_of_a_yes_no_trait_gives_the_posterior_mean_of_its_log_odds_model():
    from benchmarks.prior_study.medium_svs import log_odds_products

    rng, people = np.random.default_rng(11), 600
    counts = rng.binomial(2, [[0.3], [0.1], [0.4]], (3, people)).astype(np.float32)
    counts[2] = 1.0  # the same in everybody
    covariates = np.column_stack([np.ones(people), rng.standard_normal(people)])
    cases = (rng.random(people) < expit(covariates @ [-2.6, 0.7] + [0.6, -0.5] @ (counts[:2] - counts[:2].mean(axis=1, keepdims=True)))).astype(np.float64)
    precision = 1.0 / np.array([0.2, 0.2])  # of the two effects' normal prior

    def mean_at(genetic: np.ndarray) -> np.ndarray:
        gram, score = log_odds_products(counts, covariates, cases, genetic)
        assert not gram[2].any() and score[2] == 0.0
        return np.linalg.solve(gram[:2, :2] + np.diag(precision), score[:2])

    first = mean_at(np.zeros(people))
    second = mean_at(first @ counts[:2])
    # The exact posterior, by draws from a wide normal around its mode, weighted.
    design, prior = np.column_stack([covariates, counts[:2].T]), np.concatenate([[0.0, 0.0], precision])
    cost = lambda x: np.logaddexp(0.0, x @ design.T).sum(axis=-1) - x @ design.T @ cases + 0.5 * np.square(x) @ prior
    mode = minimize(cost, np.zeros(4)).x
    risk = expit(design @ mode)
    root = np.linalg.inv(np.linalg.cholesky((design * (risk * (1.0 - risk))[:, None]).T @ design + np.diag(prior)))
    normal = rng.standard_normal((20_000, 4))
    draws = mode + 1.2 * normal @ root
    weight = 0.5 * np.square(normal).sum(axis=1) - cost(draws)
    weight = np.exp(weight - weight.max())
    mean = (weight @ draws / weight.sum())[2:]
    deviation = np.sqrt(weight @ np.square(draws[:, 2:] - mean) / weight.sum())
    assert np.all(np.abs(second - mean) < 0.25 * deviation), (first, second, mean, deviation)  # with about 50 cases
    assert np.all(np.abs(second - mode[2:]) < 0.05 * deviation), (second, mode, deviation)  # with a normal prior its mean is the mode


def test_the_svs_keep_the_prior_they_are_given_and_the_others_learn_theirs(small_cohort, tmp_path, monkeypatch):
    options = ["--train", "600", "--scenarios", "sv_30", "--heritabilities", "0.5", "--seeds", "0"]
    priors = {}
    for arm in ("svs_given", "one_density"):
        monkeypatch.setattr(sys, "argv", ["arms", "fit", "--cohort", str(small_cohort), "--arm", arm, "--out", str(tmp_path), *options])
        arms.main()
        priors[arm] = dict(np.load(tmp_path / f"{arm}_truth_all_n600" / "sv_30_h0.5_s0" / "prior.npz"))
    truth, given = np.load(small_cohort / "study" / "sv_30_h0.5_s0" / "truth.npz"), priors["svs_given"]
    svs, held = given["class_index"] == 1, np.exp(given["log_density"][1])
    np.testing.assert_array_equal(svs, truth["class_index"][given["rows"]] == 1)
    seen = np.flatnonzero(held > 1e-100)
    np.testing.assert_allclose(held[seen], [1.0 - truth["weights"][1, -1], truth["weights"][1, -1]])
    assert seen[0] == 0
    variance = np.exp(given["log_scale"][svs] + given["nodes"][seen[1]]) / given["deviation"][svs] ** 2
    np.testing.assert_allclose(variance, np.exp(truth["nodes"][-1] + truth["log_scale"][given["rows"][svs]]))
    # The other records' density is a learned one: it moved from the start and has no part of the SVs'.
    others = np.exp(given["log_density"][0])
    assert others.sum() == pytest.approx(1.0) and np.abs(np.interp(priors["one_density"]["nodes"], given["nodes"], others) - np.exp(priors["one_density"]["log_density"][0])).max() > 1e-4


def test_the_exact_scores_under_each_prior_and_what_each_part_closes_of_the_gap(small_cohort, tmp_path, monkeypatch):
    from benchmarks.prior_study import medium_svs

    fits, out, name = tmp_path / "fits", tmp_path / "table", "sv_30_h0.5_s0"
    for arm in ("one_density", "oracle"):
        options = ["--arm", arm, "--train", "600", "--scenarios", "sv_30", "--heritabilities", "0.5", "--seeds", "0", "--out", str(fits)]
        monkeypatch.setattr(sys, "argv", ["arms", "fit", "--cohort", str(small_cohort), *options])
        arms.main()
    methods = ["exact", "exact_under_oracle", "exact_under_one_density", "exact_under_svs_given", *medium_svs.LEARNING, *medium_svs.FAMILIES]
    options = ["--people", "600", "--traits", "sv_30_h0.5", "--seeds", "0", "--methods", *methods, "--sweeps", "4000", "--workers", "2"]
    monkeypatch.setattr(sys, "argv", ["medium_svs", "exact", "--cohort", str(small_cohort), "--fits", str(fits), *options])
    medium_svs.main()
    scores = {folder.parent.name.removesuffix("_truth_all_n600"): np.load(folder / "scores.npy") for folder in fits.glob(f"*/{name}")}
    assert set(scores) == {*methods, "one_density", "oracle"} - {"exact_under_svs_given"}  # that fit wasn't made
    # Two samplers, one prior: one keeps exact zeros and knows the noise, the other has the engine's lattice and its noise.
    assert np.std(scores["exact"] - scores["exact_under_oracle"]) < 0.05 * np.std(scores["exact"])
    learned = json.loads((fits / "exact_by_class_truth_all_n600" / name / "result.json").read_text())["learned"]
    assert np.shape(learned) == (2, 2) and all(0.0 < share < 0.2 for share, _size in learned)
    cohort, svs = arms.Cohort.open(small_cohort, "truth", 600), np.flatnonzero(np.load(small_cohort / "variants.npz")["cls"] == 3)
    others = np.setdiff1d(np.arange(200), svs)
    known, seen = (np.column_stack([np.ones(people.size), cohort.dosages(others, people).T]) for people in (cohort.training, cohort.test))
    np.savez(tmp_path / "tagging.npz", row=svs, predicted=(seen @ np.linalg.lstsq(known, cohort.dosages(svs, cohort.training).T, rcond=None)[0]).T)
    monkeypatch.setattr(sys, "argv", ["medium_svs", "table", "--cohort", str(small_cohort), "--fits", str(fits), "--people", "600", "--tagging", str(tmp_path / "tagging.npz"), "--commit", "none", "--out", str(out),
                                      "--beside", "again", str(fits / "oracle_truth_all_n600"), "other"])
    medium_svs.main()
    rows = [dict(zip(medium_svs.FITS, line.split("\t"))) for line in (out / "fits.tsv").read_text().splitlines()[1:]]
    assert {(row["method"], row["scored"]) for row in rows} == {(method, scored) for method in (*scores, "again") for scored in ("all", "first", "second")}
    assert {(row["method"], row["commit"]) for row in rows} == {("again", "other"), *((method, "none") for method in scores)}
    assert medium_svs.tables(out)["shares.tsv"] == (out / "shares.tsv").read_text()


def test_the_solved_posterior_of_normal_effects_is_the_sampled_one():
    from benchmarks.prior_study.ceiling import ALL_GIVEN, linked, posterior_mean
    from benchmarks.prior_study.medium_svs import normal_mean

    rng = np.random.default_rng(4)
    design = rng.standard_normal((400, 30))
    design[:, 1::2] = 0.8 * design[:, ::2] + 0.6 * design[:, 1::2]
    variance = np.where(np.arange(30) < 10, 0.02, 0.002)
    outcome = design @ (np.sqrt(variance) * rng.standard_normal(30)) + np.sqrt(0.7) * rng.standard_normal(400)
    gram, score = design.T @ design, design.T @ outcome
    solved = normal_mean(gram, score, 0.7, variance)
    np.testing.assert_allclose((gram / 0.7 + np.diag(1.0 / variance)) @ solved, score / 0.7)
    sampled = posterior_mean(gram.astype(np.float32), score, 0.7, np.ones(30), variance, *linked(gram), 2_000, 40_000, 3, ALL_GIVEN)[0]
    np.testing.assert_allclose(solved, sampled, atol=0.03 * np.sqrt(variance.min()))


def _two_classes(apart: bool):
    """1,500 unlinked records seen in 5,000 people, 200 of them in a class that is like the others or has many large effects."""
    rng, records = np.random.default_rng(8), 1_500
    group = (np.arange(records) < 200).astype(np.int64)
    share, spread = np.where(apart & (group == 1), 0.4, 0.05), np.where(apart & (group == 1), 0.1, 0.03)
    effects = np.where(rng.random(records) < share, spread * rng.standard_normal(records), 0.0)
    score = 5_000.0 * effects + np.sqrt(5_000.0) * rng.standard_normal(records)
    return np.diag(np.full(records, 5_000.0)).astype(np.float32), score, group, np.full(records, 0.002)


def test_a_class_learned_with_the_others_or_by_itself_is_what_the_sampler_of_the_best_score_gives():
    from benchmarks.prior_study.ceiling import CAUSAL, linked, posterior_mean
    from benchmarks.prior_study.own_class import RULES, learned_mean

    gram, score, group, level = _two_classes(True)
    for name, groups in (("together", np.zeros_like(group)), ("own", group)):
        known, _present, prior = posterior_mean(gram, score, 1.0, np.full(score.size, CAUSAL), level, *linked(gram), 100, 400, 5, groups)
        mean, learned, shared = learned_mean(gram, score, 1.0, level, group, RULES[name], *linked(gram), 100, 400, 5, CAUSAL)
        np.testing.assert_allclose(mean, known, rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(learned[: len(prior)], prior)
        assert shared == (name == "together")


def test_the_evidence_of_a_classs_effects_is_the_integral_over_its_share_and_variance():
    from benchmarks.prior_study.own_class import log_evidence

    share, variance = np.linspace(0.0, 1.0, 20_001)[1:-1], np.exp(np.linspace(-14.0, 25.0, 40_001))
    for members, effects, squares in ((11.0, 0.0, 0.0), (11.0, 3.0, 5.0), (200.0, 7.0, 0.3)):
        over_share = trapezoid(share**effects * (1.0 - share) ** (members - effects), share)
        # The variance's prior is a scaled inverse chi-square with 2 degrees of freedom at 1: exp(-1 / v) / v^2.
        over_variance = trapezoid(np.exp(-1.0 / variance - 0.5 * squares / variance) / variance**2 * (2.0 * np.pi * variance) ** (-0.5 * effects) * variance, np.log(variance))
        assert log_evidence(members, effects, squares) == pytest.approx(np.log(over_share * over_variance), abs=2e-3)


def test_a_class_leans_on_the_others_as_the_integral_over_the_width_says():
    """The means that ``lean`` draws, against sums over a grid of the class's two numbers, the others' known so well that they stand still."""
    from benchmarks.prior_study.own_class import WIDTHS, lean

    counted = np.array([[4e6, 4e4, 4e4], [40.0, 6.0, 30.0]])
    odds, size = np.log(0.01 / 0.99), 0.0
    grid_odds, grid_size = np.meshgrid(np.linspace(-14.0, 6.0, 801), np.linspace(-9.0, 12.0, 841), indexing="ij")
    likelihood = 6.0 * grid_odds - 40.0 * np.logaddexp(0.0, grid_odds) - 3.0 * grid_size - 15.0 * np.exp(-grid_size)
    apart = np.square(grid_odds - odds) + np.square(grid_size - size)
    weight = sum(np.exp(likelihood - likelihood.max() - 0.5 * apart / width**2) / width**2 for width in WIDTHS)
    expected = [np.sum(weight * grid_odds) / weight.sum(), np.sum(weight * grid_size) / weight.sum()]
    place, width, drawn = np.array([[odds, size], [odds, size]]), 1.0, []
    for step in range(60_000):
        width = lean(place, counted, width)
        if step >= 1_000:
            drawn.append(place[1].copy())
    np.testing.assert_allclose(np.mean(drawn, axis=0), expected, atol=0.05)


def test_the_evidence_decides_whether_a_class_has_a_prior_of_its_own():
    from benchmarks.prior_study.ceiling import CAUSAL, linked
    from benchmarks.prior_study.own_class import EITHER, FAR, learned_mean

    for begin in (CAUSAL, FAR):
        shared = {}
        for apart in (False, True):
            gram, score, group, level = _two_classes(apart)
            shared[apart] = learned_mean(gram, score, 1.0, level, group, EITHER, *linked(gram), 400, 2_000, 6, begin)[2]
        assert shared[True] < 0.01 and shared[False] > 0.5


def test_a_class_of_svs_is_drawn_learned_and_scored(small_cohort, tmp_path, monkeypatch):
    from benchmarks.prior_study import own_class

    options = ["--heritability", "0.5", "--people", "600", "--seeds", "2", "--sizes", "5", "20", "--sweeps", "300", "--workers", "2", "--out", str(tmp_path / "rows.jsonl")]
    monkeypatch.setattr(sys, "argv", ["own_class", "--cohort", str(small_cohort), *options])
    own_class.main()
    rows = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 2 * 2 * 4 * 5 and all(-0.05 <= row["r2"] <= 1.0 for row in rows)
    mean = {method: np.mean([row["r2"] for row in rows if row["method"] == method]) for method in ("best", *own_class.RULES)}
    assert mean["best"] > 0.2 and all(mean[method] > 0.5 * mean["best"] for method in own_class.RULES)
    table = dict(np.load(small_cohort / "study_table.npz"))
    codes = np.load(small_cohort / "observed_truth.npy")[:, :600]
    small, large = (own_class.drawn("apart", size, 3, np.load(small_cohort / "variants.npz")["cls"] == 3, codes.var(axis=1), table["frequency"], 0.5) for size in (5, 20))
    assert small["group"].sum() == 5 and large["group"].sum() == 20 and np.all(large["group"] >= small["group"])
    for trait in (small, large):
        assert np.sum(trait["causal"] * trait["variance"] * codes.var(axis=1)) == pytest.approx(0.5)


def test_a_trait_that_exists_is_learned_with_all_its_svs_as_the_class(small_cohort, tmp_path, monkeypatch):
    from benchmarks.prior_study import own_class
    from benchmarks.prior_study.ceiling import read_trait

    folder = small_cohort / "study" / "infinitesimal_h0.5_s0"
    options = ["--heritability", "0.5", "--people", "600", "--sweeps", "300", "--workers", "2", "--methods", "own", "together", "--traits", str(folder)]
    monkeypatch.setattr(sys, "argv", ["own_class", "--cohort", str(small_cohort), *options, "--out", str(tmp_path / "rows.jsonl")])
    own_class.main()
    own, together = (json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines())
    svs = np.load(small_cohort / "variants.npz")["cls"] == 3
    assert (own["kind"], own["seed"], own["method"], together["method"]) == ("infinitesimal", 0, "own", "together")
    assert own["size"] == svs.sum() and own["with_effect"] == np.count_nonzero(read_trait(folder)["effects"][svs]) == svs.sum()
    assert min(own["r2"], together["r2"]) > 0.3 and together["together"] == 1.0 and own["together"] == 0.0


def test_the_best_start_is_the_fit_that_ended_with_the_most_evidence(tmp_path):
    from benchmarks.prior_study.medium_svs import BEST_START, STARTS, fit_folder

    def ended(arm, *evidence):
        folder = tmp_path / f"{arm}_truth_all_n600" / "sv_30_h0.5_s0"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "result.json").write_text(json.dumps({"evidence": evidence}))
        np.savez(folder / "prior.npz")
        return folder

    first, second = ended(STARTS[0], 9.0, -5.0), ended(STARTS[1], 1.0, -4.0)
    assert fit_folder(tmp_path, BEST_START, 600, "sv_30_h0.5_s0") is None  # one start is missing
    assert fit_folder(tmp_path, STARTS[0], 600, "sv_30_h0.5_s0") == first
    ended(STARTS[2], 20.0, float("nan"))
    assert fit_folder(tmp_path, BEST_START, 600, "sv_30_h0.5_s0") == second
    ended(STARTS[0]), ended(STARTS[1], float("nan"))
    assert fit_folder(tmp_path, BEST_START, 600, "sv_30_h0.5_s0") is None


def test_the_four_steps_add_up_to_what_the_learned_prior_loses():
    from benchmarks.prior_study.medium_svs import BEST, PARTS, UNDER

    for family, start, end in (("one density", BEST, f"{UNDER}one_density"), ("SVs in their own class", BEST, f"{UNDER}full_sv_class")):
        steps = [scores for part, scores in PARTS.items() if part.startswith(f"{family}, step")]
        assert steps[0][0] == start and steps[-1][1] == end
        assert all(before[1] == after[0] for before, after in itertools.pairwise(steps))


@pytest.mark.parametrize("by_class", [False, True])
def test_the_best_prior_of_a_family_is_the_average_of_the_true_ones(by_class):
    from benchmarks.prior_study.medium_svs import best_in_family

    table = _table(4_000, np.random.default_rng(3))
    varies, weight = np.arange(4_000) % 7 > 0, 2.0 * table["frequency"] * (1.0 - table["frequency"])
    trait = {"causal": np.where(table["is_sv"], 0.1, 0.01), "variance": weight**traits.ALPHA * np.where(table["is_sv"], 10.0, 1.0)}
    prior = best_in_family(trait, varies, table["is_sv"], table["frequency"], by_class)
    density = np.exp(prior["log_density"])
    np.testing.assert_allclose(density.sum(axis=1), 1.0)
    given = np.exp(prior["log_scale"]) * (density @ np.exp(prior["nodes"]))[prior["class_index"]]
    for members in (varies & table["is_sv"], varies & ~table["is_sv"]) if by_class else (varies,):
        assert np.isclose(given[members].sum(), (trait["causal"] * trait["variance"])[members].sum(), rtol=0.01)
        assert np.isclose(1.0 - density[prior["class_index"][members][0], 0], trait["causal"][members].mean())


def test_the_shares_of_the_gap_are_those_of_the_same_traits_and_svs():
    from benchmarks.prior_study.medium_svs import shares

    same = {"scenario": "sv_10", "heritability": "0.05", "people": "10000"}
    values = {"exact": (0.7, 0.6), "one_density": (0.5, 0.5), "oracle": (0.65, 0.55), "svs_given": (0.6, "")}
    fits = [{**same, "seed": str(seed), "method": method, "scored": "all", "r2": str(r2[seed])} for method, r2 in values.items() for seed in (0, 1)]
    svs = [{**same, "trained": "all", "seed": str(seed), "record": "7", "people_x_h2": "5", "weight": weight, "exact": "0.8", "one_density": "0.2", "oracle": held, "svs_given": ""}
           for seed, weight, held in ((0, "3", "0.8"), (1, "1", "0.2"))]
    found = {(row["measure"], row["people_x_h2"], row["made_right"]): row for row in shares(fits, svs)}
    prior = found["r2", "", "the true prior instead of the learned one"]
    assert (prior["seeds"], prior["gap"], prior["closed"], prior["share"]) == (2, pytest.approx(0.15), pytest.approx(0.1), pytest.approx(2 / 3))
    given = found["r2", "", "the SVs' own prior given, the rest learned"]
    assert (given["seeds"], given["gap"], given["share"]) == (1, pytest.approx(0.2), pytest.approx(0.5))  # only the trait that has it
    held = found["held of an SV", "3 to 10", "the true prior instead of the learned one"]
    assert held["svs"] == 2 and held["share"] == pytest.approx(3 * 0.6 / (4 * 0.6))
    assert ("held of an SV", "10 to 30", "the true prior instead of the learned one") not in found


def test_the_one_gaussian_arm_keeps_a_start_that_is_a_density_already():
    start = arms.MixtureHyperparameters(coefficients=np.array([0.5, -0.5]), log_smoothing=np.zeros(1))

    def oracle(hyperparameters):
        return [object() for _model in hyperparameters]

    oracle.elbo = [-1.0]
    (fit,) = arms.best_gaussian(None, None, [start], oracle, 1 << 20, 0.01, [])
    assert fit.hyperparameters is start and fit.certified


def test_the_one_gaussian_arm_looks_above_the_moments_only_where_the_bound_rises():
    nodes = np.arange(-20.0, 5.0, arms.GAUSSIAN_SPACING)
    prior = arms.scale_mixture_prior(
        class_index=np.zeros(3, dtype=np.int64), log_variance_offset=np.zeros(3), annotation_design=np.zeros((3, 0)),
        annotation_groups=(), nodes=nodes, floor=nodes[0], top=nodes[-1],
    )
    best, asked = np.array([-12.0, -3.0]), []

    def oracle(hyperparameters):
        levels = np.log([arms.prior_second_moment(prior, entry)[0] for entry in hyperparameters])
        asked.append(levels)
        oracle.elbo = -np.square(levels - best)
        return [object() for _model in hyperparameters]

    start = arms.MixtureHyperparameters(coefficients=np.zeros(prior.coefficient_size), log_smoothing=np.zeros(len(prior.smoothing_blocks)))
    moments = np.array([-10.0, -10.0])
    fits = arms.best_gaussian(moments, prior, [start, start], oracle, 1 << 20, 0.01, [])
    found = np.log([arms.prior_second_moment(prior, fit.hyperparameters)[0] for fit in fits])
    np.testing.assert_allclose(found, best, atol=arms.GAUSSIAN_SPACING)
    highest = np.max(asked, axis=0)
    assert highest[0] < moments[0] + arms.GAUSSIAN_REACH and highest[1] < best[1] + 2.0 * arms.GAUSSIAN_REACH


def test_a_fits_stages_are_kept_without_the_fit(monkeypatch):
    import weakref
    from types import SimpleNamespace

    class Fit:
        certified, refusal, unresolved = False, "", 1

    made = []

    def learn(_prior, _starts, _oracle, _working_bytes, _tolerance):
        fits = [Fit(), Fit()]
        made.extend(map(weakref.ref, fits))
        return fits

    monkeypatch.setattr(arms.full_data_fit, "_timed_hyperparameters", learn)
    monkeypatch.setattr(arms.stage2_wiring, "fit_empirical_bayes", lambda **_arguments: None)
    # The second model goes back to its start.
    def back(oracle, fits, _tolerance):
        oracle.elbo = np.array([-5.0, -5.25])
        return fits

    monkeypatch.setattr(arms.full_data_fit._FullDataMeanField, "restore_best", back)
    oracle = SimpleNamespace(elbo=np.array([-5.0, -6.0]), restored=np.array([False, True]), ended_at=lambda model, _fit, tolerance: oracle.elbo[model] - tolerance)
    with arms.learning_watched() as seen:
        stages = seen.stages
        arms.full_data_fit._timed_hyperparameters("prior", ["a start"], oracle, 0, 0.5)
        arms.full_data_fit._timed_hyperparameters("prior", ["a start"], oracle, 0, 0.5)
        # A fit continued on another lattice keeps its stages; one begun again from the prior does not.
        arms.stage2_wiring.fit_empirical_bayes(starts=["a start"])
        assert len(stages) == 2
        arms.stage2_wiring.fit_empirical_bayes()
        assert not stages
        fits = arms.full_data_fit._timed_hyperparameters("prior", ["a start"], oracle, 0, 0.5)
        arms.full_data_fit._FullDataMeanField.restore_best(oracle, fits, 0.5)
        del fits
        # Another trait's fit runs in another thread: neither ends the other's record.
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(lambda: (arms.stage2_wiring.fit_empirical_bayes(), seen.stages)[1]).result() == []
    assert len(stages) == 1 and stages[0].outcomes == ["uncertified", "uncertified"] and stages[0].unresolved == [1, 1]
    assert stages[0].bounds == [-5.0, -6.0] and stages[0].evidence == [-5.5, -5.75]
    assert made and not any(fit() for fit in made), "the record keeps the fits, and with them the engine's mapped files"


def test_two_searches_of_one_stage_are_one_entry_with_the_ends_that_are_kept(monkeypatch):
    """The engine searches again from another start where a first search failed. A model that the second one saved has converged."""
    from types import SimpleNamespace

    ends = iter([(False, -9.0), (True, -7.0)])

    def learn(_prior, _starts, _oracle, _working_bytes, _tolerance):
        certified, evidence = next(ends)
        return [SimpleNamespace(certified=certified, refusal="", unresolved=0 if certified else 2, step=SimpleNamespace(evidence=evidence - model)) for model in range(2)]

    monkeypatch.setattr(arms.full_data_fit, "_timed_hyperparameters", learn)
    monkeypatch.setattr(arms.full_data_fit._FullDataMeanField, "take_better", lambda _oracle, _other, fits, others, _tolerance: ([others[0], fits[1]], np.array([True, False])))
    prior, ended_at = SimpleNamespace(smoothing_blocks=[]), lambda _model, fit, _tolerance: fit.step.evidence
    with arms.learning_watched() as seen:
        first = arms.full_data_fit._timed_hyperparameters(prior, [], SimpleNamespace(elbo=np.array([-9.5, -10.5]), ended_at=ended_at), 0, 0.01)
        second = arms.full_data_fit._timed_hyperparameters(prior, [], SimpleNamespace(elbo=np.array([-7.5, -8.5]), ended_at=ended_at), 0, 0.01)
        kept, _taken = arms.full_data_fit._FullDataMeanField.take_better(None, None, first, second, 0.01)
    stages = seen.stages
    assert kept == [second[0], first[1]] and len(stages) == 1
    assert stages[0].outcomes == ["certified", "uncertified"] and stages[0].unresolved == [0, 2]
    assert stages[0].bounds == [-7.5, -10.5] and stages[0].evidence == [-7.0, -10.0]


def test_traits_fitted_side_by_side_begin_at_their_own_moments(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(arms.full_data_fit, "moment_starts", lambda variance: [SimpleNamespace(mean_variance=variance)])
    monkeypatch.setattr(arms, "best_gaussian", lambda moments: float(moments[0]))
    both = threading.Barrier(2)

    def fit(variance: float) -> float:
        arms.full_data_fit.moment_starts(variance)
        both.wait(60)
        return arms.full_data_fit._timed_hyperparameters()

    # The arm also asks at its end for the parts of the engine that this test leaves out.
    with pytest.raises(RuntimeError, match="never called"), arms.arm_prior("one_gaussian", None, np.zeros(0)), ThreadPoolExecutor(2) as pool:
        assert list(pool.map(fit, (1.0, np.e))) == pytest.approx([0.0, 1.0])


def test_the_sparse_and_the_near_start_have_the_variance_asked_for_and_replace_the_first_stage():
    from benchmarks.prior_study.arms import SPARSE_SHARE, arm_prior, near_start, sparse_start
    from sv_pgs import full_data_fit
    from sv_pgs.scale_mixture import class_log_density, prior_second_moment, scale_mixture_prior

    table, nodes = _table(200, np.random.default_rng(5)), np.arange(-30.0, 5.0, 0.5)
    prior = scale_mixture_prior(
        class_index=table["class_index"], log_variance_offset=np.zeros(200), annotation_design=np.zeros((200, 0)), annotation_groups=(),
        nodes=nodes, floor=nodes[0], top=nodes[-1],
    )
    density = np.exp(class_log_density(prior, sparse_start(prior, 1e-6).coefficients))
    np.testing.assert_allclose(density @ np.exp(nodes), 1e-6, rtol=0.01)
    assert np.all(density[:, nodes > np.log(1e-6 / SPARSE_SHARE) - 5.0].sum(axis=1) < 1.1 * SPARSE_SHARE)
    near = near_start(prior, 2e-4)
    assert np.isclose(prior_second_moment(prior, near).sum(), 2e-4, rtol=1e-6) and np.all(near.log_smoothing == np.inf)
    assert np.all(np.exp(class_log_density(prior, near.coefficients))[:, np.abs(nodes - np.log(1e-6)) > 3.0].sum(axis=1) < 1e-3)
    first_stage = full_data_fit.fit_place
    with arm_prior("full_sparse_start", None, np.zeros(0)):
        begun = full_data_fit.fit_place(prior, [1e-6, 1e-4], None, 1 << 20, 1.0 / 128.0)
        own = full_data_fit.initial_hyperparameters(prior, 1e-6)
    assert full_data_fit.fit_place is first_stage
    np.testing.assert_array_equal(own.coefficients, begun[0].coefficients)
    for start, mean_variance in zip(begun, (1e-6, 1e-4), strict=True):
        np.testing.assert_array_equal(start.coefficients, sparse_start(prior, mean_variance).coefficients)


def test_the_true_start_is_the_average_of_the_true_densities():
    from benchmarks.prior_study.arms import true_start
    from sv_pgs.scale_mixture import class_log_density, scale_mixture_prior

    nodes, offset = np.arange(-30.0, 5.0, 0.5), np.linspace(-1.0, 0.0, 300)
    prior = scale_mixture_prior(
        class_index=np.zeros(300, dtype=np.int64), log_variance_offset=offset, annotation_design=np.zeros((300, 0)), annotation_groups=(), nodes=nodes, floor=nodes[0], top=nodes[-1],
    )
    strong = np.arange(300) < 30
    place, causal = np.where(strong, -5.0, -12.0), np.where(strong, 0.1, 0.02)
    (density,) = np.exp(class_log_density(prior, true_start(prior, place + offset, causal).coefficients))
    assert np.isclose(density[nodes > -8.5].sum(), 0.01, rtol=0.01) and np.isclose(density[(nodes > -15.5) & (nodes < -8.5)].sum(), 0.018, rtol=0.01)
    assert np.isclose(density[nodes < -15.5].sum(), 0.972, rtol=0.001)


def test_the_starts_of_one_density_lead_to_the_same_evidence(small_cohort, tmp_path, monkeypatch):
    ended = {}
    for arm in ("one_density", "one_density_true_start", "one_density_sparse_start"):
        options = ["--train", "600", "--scenarios", "sv_30", "--heritabilities", "0.5", "--seeds", "0"]
        monkeypatch.setattr(sys, "argv", ["arms", "fit", "--cohort", str(small_cohort), "--arm", arm, "--out", str(tmp_path), *options])
        arms.main()
        ended[arm] = json.loads((tmp_path / f"{arm}_truth_all_n600" / "sv_30_h0.5_s0" / "result.json").read_text())
    values = [record["evidence"][-1] for record in ended.values()]
    assert all(value is not None for value in values) and all(record["r2"] > 0.3 for record in ended.values())
    assert np.ptp(values) < 0.5 or not all(record["converged"] for record in ended.values()), values


@pytest.mark.parametrize(("chosen", "refused"), [
    (["--seeds", "10"], False), (["--seeds", "11"], True), (["--first", "20", "--seeds", "10"], False), (["--first", "30", "--seeds", "1"], True),
    (["--seeds", "32", "--scenarios", "null"], False), (["--seeds", "32", "--scenarios", "null", "sparse"], True),
])
def test_the_final_seeds_are_not_drawn_by_accident(tmp_path, monkeypatch, chosen, refused):
    monkeypatch.setattr("sys.argv", ["traits", "--cohort", str(tmp_path), *chosen])
    with pytest.raises(SystemExit if refused else FileNotFoundError):  # an allowed count goes on to the cohort's files, which are missing here
        traits.main()
    monkeypatch.setattr("sys.argv", ["traits", "--cohort", str(tmp_path), *chosen, "--final"])
    with pytest.raises(FileNotFoundError):
        traits.main()
