"""The traits of the prior study come from the prior they claim, and the oracle's prior is that prior."""

import json
import sys

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import norm

from benchmarks.prior_study import arms, traits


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


@pytest.mark.parametrize("residual", [1.0, 0.7])
@pytest.mark.parametrize("cases", [0.5, 0.2, 0.05, 0.02])
def test_a_unit_of_liability_is_worth_what_one_variant_of_known_effect_shows(cases, residual):
    """The exact log odds ratios of one variant, everything else normal: 51, 38 and 11 of 100 people carry 0, 1 and 2 copies."""
    known = 0.05 * np.repeat([0, 1, 2], [51, 38, 11])
    threshold = brentq(lambda t: norm.sf((t - known) / residual).mean() - cases, -5.0, 5.0)
    ratios = np.diff(logit(norm.sf((threshold - 0.05 * np.arange(3)) / residual)))
    np.testing.assert_allclose(ratios, 0.05 * arms.log_odds_per_liability(known, residual, cases), rtol=0.03)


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


@pytest.fixture(scope="module")
def small_cohort(tmp_path_factory):
    """900 people, 600 of them to train, and 200 records, every second one a near copy of the one before, with one trait of each scenario."""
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
        patch.setattr(sys, "argv", ["traits", "--cohort", str(root), "--seeds", "1", "--scenarios", "infinitesimal", "sv_30", "cases_10", "cases_50", "--heritabilities", "0.5"])
        traits.main()
    return root


@pytest.mark.parametrize("arm", [pytest.param(arm, marks=pytest.mark.slow) if arm.startswith("full") else arm for arm in arms.ARMS])
def test_every_part_of_the_engine_an_arm_replaces_is_there_and_is_called(arm, small_cohort, tmp_path, monkeypatch):
    # The arms replace parts of the engine by name. Each is fitted here, with every replacement required: one whose name is
    # gone, or that the engine no longer calls, fails. A measured trait's effects are sampled, so of all this only the scoring is called.
    replaced, names, measured = arms.replaced, [], arm in arms.OF_MEASURED

    def required(module, required=True, **values):
        names.extend(values)
        return replaced(module, required=not measured or "scoring_models" in values, **values)

    monkeypatch.setattr(arms, "replaced", required)
    scenario = "infinitesimal" if measured else "cases_50"
    options = ["--train", "600", "--scenarios", scenario, "--heritabilities", "0.5", "--seeds", "0"]
    monkeypatch.setattr(sys, "argv", ["arms", "fit", "--cohort", str(small_cohort), "--arm", arm, "--out", str(tmp_path), *options])
    arms.main()
    record = json.loads((tmp_path / f"{arm}_truth_all_n600" / f"{scenario}_h0.5_s0" / "result.json").read_text())
    assert not record.get("failed") and record["r2"] > 0.25
    assert 1 / 3 < record["variance"]["posterior"] / record["variance"]["realized"] < 3
    assert arm.startswith("exact") or (names and bool(record["stages"]) != measured)
    if arm == "oracle":
        # The chains take the given law times one number for all records, which they draw.
        times = [found["variance"]["learned"] / found["variance"]["true"] for found in record["class"].values()]
        assert times == pytest.approx([times[0]] * len(times), rel=0.05) and all(found["curve_error"] < 0.05 for found in record["class"].values())
    # Which weights the returned fit never tried is known of every prior that is searched for.
    if measured or arm == "one_gaussian":
        assert record.get("untried") is None
    else:
        assert set(record["untried"]) <= set(record["weights"])


def test_the_true_prior_of_a_yes_no_trait_is_given_in_log_odds(small_cohort, tmp_path, monkeypatch):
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


def test_the_exact_scores_under_each_prior_and_what_each_part_closes_of_the_gap(small_cohort, tmp_path, monkeypatch):
    from benchmarks.prior_study import medium_svs

    fits, out, name = tmp_path / "fits", tmp_path / "table", "sv_30_h0.5_s0"
    options = ["--arm", "oracle", "--train", "600", "--scenarios", "sv_30", "--heritabilities", "0.5", "--seeds", "0", "--out", str(fits)]
    monkeypatch.setattr(sys, "argv", ["arms", "fit", "--cohort", str(small_cohort), *options])
    arms.main()
    methods = ["exact", "exact_under_oracle", "exact_under_one_density", *medium_svs.LEARNING, *medium_svs.FAMILIES]
    options = ["--people", "600", "--traits", "sv_30_h0.5", "--seeds", "0", "--methods", *methods, "--sweeps", "4000", "--workers", "2"]
    monkeypatch.setattr(sys, "argv", ["medium_svs", "exact", "--cohort", str(small_cohort), "--fits", str(fits), *options])
    medium_svs.main()
    scores = {folder.parent.name.removesuffix("_truth_all_n600"): np.load(folder / "scores.npy") for folder in fits.glob(f"*/{name}")}
    assert set(scores) == {*methods, "oracle"} - {"exact_under_one_density"}  # that fit wasn't made
    # Three samplers, one prior: the first keeps exact zeros and knows the noise, the second has the engine's noise, and the third is the engine's own,
    # which also draws one size for all variances.
    assert np.std(scores["exact"] - scores["exact_under_oracle"]) < 0.05 * np.std(scores["exact"])
    assert np.std(scores["exact"] - scores["oracle"]) < 0.2 * np.std(scores["exact"])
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


def test_the_evidence_of_a_classs_effects_is_the_integral_over_its_share_and_variance():
    from benchmarks.prior_study.own_class import log_evidence

    share, variance = np.linspace(0.0, 1.0, 20_001)[1:-1], np.exp(np.linspace(-14.0, 25.0, 40_001))
    for members, effects, squares in ((11.0, 0.0, 0.0), (11.0, 3.0, 5.0), (200.0, 7.0, 0.3)):
        over_share = trapezoid(share**effects * (1.0 - share) ** (members - effects), share)
        # The variance's prior is a scaled inverse chi-square with 2 degrees of freedom at 1: exp(-1 / v) / v^2.
        over_variance = trapezoid(np.exp(-1.0 / variance - 0.5 * squares / variance) / variance**2 * (2.0 * np.pi * variance) ** (-0.5 * effects) * variance, np.log(variance))
        assert log_evidence(members, effects, squares) == pytest.approx(np.log(over_share * over_variance), abs=2e-3)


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
