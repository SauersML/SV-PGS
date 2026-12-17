"""The gene cohort of the prior study: its records add up, its traits come from the priors they name, and a fit that sees both
parts of an effect scores a variant nobody in training carried."""

import json
import sys

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import norm

from benchmarks.prior_study import arms, gene_gain, gene_prediction, genes, traits
from benchmarks.prior_study.sv_gain import read


@pytest.fixture(scope="module")
def gene_cohort(tmp_path_factory):
    """1,500 people in two groups, 1,000 of them to train, 60 common records and 30 genes."""
    base, rng = tmp_path_factory.mktemp("base"), np.random.default_rng(11)
    records, people = 60, 1_500
    np.save(base / "observed_truth.npy", (127 * rng.binomial(2, rng.uniform(0.05, 0.5, records)[:, None], (records, people))).astype(np.uint8))
    position = 10_000 * np.arange(1, records + 1)
    change = np.where(np.arange(records) % 6 == 0, -300, 0)
    np.savez(
        base / "variants.npz", pos=position, end=position + 1, cm=position / 1e6, ref_len=1 - change, alt_len=np.ones(records, dtype=np.int64), cls=np.where(change < 0, 3, 0),
        len_change=change, svtype=np.where(change < 0, "DEL", ""), in_exon=rng.random(records) < 0.1, in_gene=rng.random(records) < 0.5, log_tss_distance=np.log1p(rng.uniform(0, 1e5, records)),
    )
    np.savez(
        base / "samples.npz", is_test=np.arange(people) >= 1_000, sex=rng.integers(0, 2, people), age=rng.uniform(20, 80, people), batch=rng.integers(0, 2, people),
        group=rng.integers(0, 2, people), group_names=np.array(["first", "second"]), realized_proportions=rng.dirichlet(np.ones(5), people),
    )
    out = tmp_path_factory.mktemp("genes") / "chr22"
    with pytest.MonkeyPatch.context() as patch:
        # Few people need more frequent variants for the same number of carriers.
        patch.setattr(genes, "FREQUENCY", (3e-4, 5e-3))
        patch.setattr(sys, "argv", ["traits", "--cohort", str(base), "--seeds", "2", "--scenarios", genes.BASE_SCENARIO, "--heritabilities", str(genes.BASE_HERITABILITY)])
        traits.main()
        patch.setattr(sys, "argv", ["genes", "--base", str(base), "--out", str(out), "--genes", "30", "--variants", "12", "--seeds", "2", "--heritabilities", "0.3"])
        genes.main()
    return base, out


def test_a_genes_records_count_the_copies_its_variants_take_or_add(gene_cohort):
    base, out = gene_cohort
    codes, table, variants = np.load(out / "observed_truth.npy"), dict(np.load(out / "study_table.npz")), dict(np.load(out / "variants.npz"))
    first = len(np.load(base / "observed_truth.npy"))
    assert np.array_equal(codes[:first], np.load(base / "observed_truth.npy")) and np.all(np.diff(variants["pos"]) >= 0)
    records = np.flatnonzero(table["part"] == genes.GENE)
    assert records.size > 30 and np.any(table["adds"][records])
    for row in records:
        members = (table["part"] == genes.VARIANT) & (table["gene"] == table["gene"][row]) & (table["adds"] == table["adds"][row])
        assert np.array_equal(codes[row], codes[members].sum(axis=0)) and codes[row].any()
    assert set(table["class_names"][records]) == {genes.GENE_CLASS}
    assert np.array_equal(table["adds"][table["part"] == genes.VARIANT], variants["svtype"][table["part"] == genes.VARIANT] == "DUP")


def test_the_parts_of_an_effect_have_the_variance_they_are_drawn_with():
    count = 200_000
    table = {"part": np.repeat([genes.GENE, genes.VARIANT], count), "gene": np.tile(np.arange(count), 2), "adds": np.zeros(2 * count, dtype=bool)}
    drawn = {rho: genes.added_effects(rho, None, table, 5) for rho in (0.0, 0.3, 1.0)}
    for rho, effects in drawn.items():
        shared, own = effects[:count], effects[count:]
        assert np.mean(np.square(shared)) == pytest.approx(rho * genes.CAUSAL, rel=0.05) and np.mean(np.square(own)) == pytest.approx((1 - rho) * genes.CAUSAL, rel=0.05)
        assert np.mean(np.square(shared + own)) == pytest.approx(genes.CAUSAL, rel=0.05)
    np.testing.assert_allclose(drawn[0.3][:count], np.sqrt(0.3) * drawn[1.0][:count])
    both = {name: np.concatenate([values, values]) for name, values in table.items()}
    both["adds"] = np.repeat([False, True], 2 * count)
    opposed = genes.added_effects(0.7, "against", both, 5)
    assert np.array_equal(opposed[:count], -opposed[2 * count:3 * count]) and opposed[:count].any()
    same = genes.added_effects(0.7, "same_genes", table, 5)
    assert np.array_equal(same[:count] != 0.0, same[count:] != 0.0) and np.mean(np.square(same[count:])) == pytest.approx(0.3 * genes.CAUSAL, rel=0.05)


def test_the_true_priors_have_the_variance_of_what_each_fit_sees(gene_cohort):
    _base, out = gene_cohort
    table = dict(np.load(out / "study_table.npz"))
    for scenario, (rho, _case, _cases) in genes.SCENARIOS.items():
        folder = out / "study" / f"{scenario}_h0.3_s1"
        second = {}
        for name in ("truth", "own", "genes"):
            prior = dict(np.load(folder / f"prior_{name}.npz"))
            np.testing.assert_allclose(prior["weights"].sum(axis=1), 1.0)
            np.testing.assert_allclose(np.diff(prior["nodes"]), np.diff(prior["nodes"])[0])
            second[name] = np.exp(prior["log_scale"]) * (prior["weights"] @ np.exp(prior["nodes"]))[prior["class_index"]]
        variant, gene, base = (table["part"] == part for part in (genes.VARIANT, genes.GENE, genes.BASE))
        whole = second["own"][variant][0]
        # The lattice's nodes stand 5% beside the variances of the two parts.
        np.testing.assert_allclose(second["truth"][variant], (1 - rho) * whole, rtol=0.05, atol=1e-9)
        np.testing.assert_allclose(second["truth"][gene], rho * whole, rtol=0.05, atol=1e-9)
        assert np.all(second["genes"][gene] <= 1.05 * whole) and np.all(second["genes"][gene] >= 0.95 * rho * whole)
        assert max(second["own"][gene].max(), second["genes"][variant].max()) < 1e-9
        for name in ("own", "genes"):
            np.testing.assert_allclose(second[name][base], second["truth"][base])


def test_both_parts_together_score_carriers_of_unseen_variants(gene_cohort, tmp_path, monkeypatch):
    _base, out = gene_cohort
    records = {}
    for measurement in ("truth", "own", "genes"):
        options = ["--measurement", measurement, "--train", "1000", "--scenarios", "gene_100", "--heritabilities", "0.3", "--seeds", "0", "1"]
        monkeypatch.setattr(sys, "argv", ["arms", "fit", "--cohort", str(out), "--arm", "oracle", "--out", str(tmp_path), *options])
        arms.main()
        records[measurement] = [json.loads((tmp_path / f"oracle_{measurement}_all_n1000" / f"gene_100_h0.3_s{seed}" / "result.json").read_text()) for seed in (0, 1)]
    assert not any(record.get("failed") for each in records.values() for record in each)
    unseen = {name: [record["genes"]["unseen all"] for record in each] for name, each in records.items()}
    assert unseen["truth"][0]["people"] > 0
    # Without the genes' records nothing is known of a variant that nobody in training carries.
    assert all(one["moved"] < 1e-9 for one in unseen["own"]) and all(one["moved"] > 1e-3 for one in unseen["truth"])
    assert sum(one["error_squares"] for one in unseen["truth"]) < 0.8 * sum(one["true_squares"] for one in unseen["truth"])
    # At rho = 1 a variant has nothing of its own: the genes' records alone are the same score.
    for both, alone in zip(records["truth"], records["genes"]):
        assert both["r2"] == pytest.approx(alone["r2"], abs=1e-3)
    assert np.mean([record["r2"] for record in records["truth"]]) > np.mean([record["r2"] for record in records["own"]])
    # The tables hold the same numbers, a second draw of genes under a name of its own.
    folder = tmp_path / "tables"
    folder.mkdir()
    (folder / "compare.tsv").write_text("first\tsecond\tmeasure\tper\noracle\toracle, own effects only\tpart_r2\t\n")
    monkeypatch.setattr(sys, "argv", ["gene_gain", "--results", str(tmp_path), f"second genes={tmp_path}", "--out", str(folder)])
    gene_gain.main()
    fits = read(folder / "fits.tsv")
    assert len(fits) == 2 * 3 * 2 and {row["scenario"] for row in fits} == {"gene_100", "gene_100, second genes"}
    row = next(row for row in read(folder / "carriers.tsv") if (row["scored"], row["who"], row["variants"]) == ("all", "unseen", "all"))
    squares = {name: [sum(one[part] for one in each) for part in ("true_squares", "error_squares")] for name, each in unseen.items()}
    true, error = squares["truth"]
    assert float(row["kept"]) == pytest.approx(1.0 - error / true, rel=1e-3) and int(row["traits"]) == 2
    assert float(row["more_than_own"]) == pytest.approx((squares["own"][1] - error) / true, rel=1e-3)
    assert float(row["true_size"]) == pytest.approx(np.sqrt(true / sum(one["people"] for one in unseen["truth"])), rel=1e-3)
    parts = [row for row in read(folder / "summary.tsv") if (row["fits"], row["measure"], row["what"], row["scenario"]) == ("all", "part_r2", "oracle", "gene_100")]
    assert [row["scored"] for row in parts] == ["all"]
    assert float(parts[0]["mean"]) == pytest.approx(np.mean([record["class"]["breaking"]["r2"] for record in records["truth"]]), rel=1e-3)
    # The second draw is the first one here: both agree, and twice the traits have the error over the root of 2.
    sets = {(row["scored"], row["measure"]): row for row in read(folder / "sets.tsv") if row["what"] == "oracle - oracle, own effects only"}
    for one, gain in (("all", "part_r2"), None), (("all", "unseen kept"), row["more_than_own"]):
        assert sets[one]["first"] == sets[one]["second"] == sets[one]["together"] == (gain or sets[one]["first"]) and sets[one]["agree"] == "yes"
        assert float(sets[one]["together_se"]) == pytest.approx(float(sets[one]["first_se"]) / np.sqrt(2.0), rel=1e-3)


def test_two_sets_of_genes_that_disagree_have_half_their_distance_as_the_error():
    def gain(scenario, mean):
        return {"scenario": scenario, "fits": "all", "measure": "r2", "what": "full - full, own effects only", "mean": mean, "se": 0.3}

    summary = [{**dict.fromkeys(gene_gain.CELL), **gain(*one)} for one in (("gene_70, new traits", 1.0), ("gene_70, second genes, new traits", 3.0), ("gene_0, new traits", 5.0))]
    # Another set of genes has other carriers, and another number of them.
    carriers = [[{"scenario": scenario, "who": "carriers", "method": "full", "variants": "all", "people_scored": people, "more_than_own": 0.1, "more_than_own_se": 0.03}.get(name)
                 for name in gene_gain.CARRIERS_COLUMNS] for scenario, people in (("gene_70", 2085.0), ("gene_70, second genes", 2303.0))]
    apart, carried = (dict(zip(gene_gain.SETS_COLUMNS, values)) for values in gene_gain.sets_rows(summary, carriers))
    assert (apart["scenario"], apart["agree"], apart["together"], apart["together_se"]) == ("gene_70, new traits", "no", 2.0, 1.0)
    assert (carried["scenario"], carried["measure"], carried["agree"], carried["together"]) == ("gene_70", "carriers kept", "yes", 0.1)


@pytest.mark.parametrize("measurement", ["truth", "own", "genes"])
def test_the_prior_of_a_yes_no_gene_trait_is_given_in_log_odds(gene_cohort, measurement):
    base, out = gene_cohort
    found = {folder: genes.SCENARIOS[folder.name.rsplit("_h", 1)[0]][2] for folder in (out / "study").iterdir()}
    assert any(found.values())
    covariates = traits.covariate_part(dict(np.load(out / "samples.npz")))
    noise = 1.0 - genes.BASE_HERITABILITY
    for seed in (0, 1):  # what nobody knows of a liability is what is left of the base trait
        drawn = np.load(base / "study" / f"{genes.BASE_SCENARIO}_h{genes.BASE_HERITABILITY}_s{seed}" / "truth.npz")
        assert np.var(drawn["phenotype"] - drawn["genetic_value"] - covariates) == pytest.approx(noise, rel=0.15)
    for folder, cases in found.items():
        drawn, given = dict(np.load(folder / f"prior_{measurement}.npz")), arms.truth_of(folder, measurement)
        unit = given["per_allele"][0] / np.load(folder / "truth.npz")["per_allele"][0]
        np.testing.assert_allclose(given["log_scale"], drawn["log_scale"] + 2.0 * np.log(unit))
        if not cases:
            assert unit == 1.0
            continue
        # The slope of the log odds model that loses least against the risks at the threshold where so many are cases.
        known = np.load(folder / "truth.npz")["genetic_value"] + covariates
        places = np.linspace(-6.0, 6.0, 4_001)
        shares = np.array([norm.sf((place - known) / np.sqrt(noise)).mean() for place in places])
        risk = norm.sf((np.interp(-cases, -shares, places) - known) / np.sqrt(noise))
        best = minimize(lambda line, known=known, risk=risk: np.mean(np.logaddexp(0.0, line[0] + line[1] * known) - risk * (line[0] + line[1] * known)), [-2.0, 2.0], tol=1e-12)
        assert unit == pytest.approx(best.x[1], rel=2e-3)


def test_the_best_scores_of_these_very_genes_are_calculated_without_a_fit(gene_cohort):
    _base, out = gene_cohort
    rows = gene_prediction.of_cohort(((", second genes", out, 0, 2), "gene_70", 0.3, "all", 800, 200))
    value = {(row["scored"], row["measure"], row["what"]): row for row in rows}
    assert len(rows) == len(value) == 5 + 3 * 2 * 5 and {row["scenario"] for row in rows} == {"gene_70, second genes"}
    middle = {what: (row["low"] + row["high"]) / 2 for (_scored, measure, what), row in value.items() if measure == "part_r2"}
    assert 0.0 < max(middle["oracle, own effects only"], middle["oracle, genes only"]) < middle["oracle"] < 1.0
    assert value["all", "unseen kept", "oracle, own effects only"]["predicted"] == 0.0
    both, own, gain = (value["all", "part_r2", what]["predicted"] for what in ("oracle", "oracle, own effects only", "oracle - oracle, own effects only"))
    assert gain == pytest.approx(both - own, abs=2e-4) and 0.0 < both < 1.0
    kept, kept_own, kept_more = (value["first", "carriers kept", what]["predicted"] for what in ("oracle", "oracle, own effects only", "oracle - oracle, own effects only"))
    assert kept_more == pytest.approx(kept - kept_own, abs=2e-4)
    # Of two traits the standard error is half of their difference.
    single = [gene_prediction.of_cohort((("", out, seed, 1), "gene_70", 0.3, "all", 800, 50))[0]["predicted"] for seed in (0, 1)]
    assert rows[0]["se"] == pytest.approx(abs(single[0] - single[1]) / 2, abs=2e-4)
    # Posterior means shrink by the right amount, so what is kept of the squares is about the r2.
    assert value["all", "carriers kept", "oracle"]["predicted"] == pytest.approx(both, abs=0.15)
    assert gene_prediction.of_cohort((("", out, 5, 2), "gene_70", 0.3, "all", 800, 50)) == []
