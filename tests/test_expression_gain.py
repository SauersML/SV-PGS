"""What SVs add on measured expression: known gains are found, and a gene's rows say what its fits did."""
import io
import json

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
from benchmarks import expression, expression_gain


def test_a_known_gain_is_found_where_the_other_records_do_not_predict_the_svs():
    """280 families and 60 genes in 15 stretches. The gain is the unpredicted part of the SVs, and nothing comes from the predicted one."""
    rng = np.random.default_rng(1)
    unpredicted, predicted = rng.exponential(0.02, 60), rng.exponential(0.02, 60)
    signal, noise = np.sqrt(unpredicted) * rng.standard_normal((280, 60)), np.sqrt(0.8 - unpredicted) * rng.standard_normal((280, 60))
    base = (np.sqrt(0.2) * rng.standard_normal((280, 60)) + signal + noise) ** 2
    said = expression_gain.judged(base, (signal + noise) ** 2 - noise**2, np.repeat(np.arange(15), 4), np.column_stack([unpredicted, predicted]))
    low, high = np.percentile(said["means"][1:], [2.5, 97.5])
    assert 0 < low < unpredicted.mean() < high
    (on_unpredicted, on_predicted), = said["slopes"][0][:1]
    assert abs(on_unpredicted - 1) < 0.35 and abs(on_predicted) < 0.35
    nothing = expression_gain.judged(base, rng.standard_normal((280, 60)) * 0.1, np.repeat(np.arange(15), 4))
    low, high = np.percentile(nothing["means"][1:], [2.5, 97.5])
    assert low < 0 < high and expression_gain.discoveries(nothing["p"]).sum() <= 2


def test_the_false_discovery_rate_takes_every_test_up_to_the_last_that_passes():
    assert expression_gain.discoveries(np.array([0.04, 0.9, 0.045, 0.06])).tolist() == [True, False, True, True]
    assert not expression_gain.discoveries(np.array([0.2, 0.9])).any()


def test_the_genes_read_later_are_also_told_apart(tmp_path, monkeypatch):
    """Five genes with 20 families each. The third has no gain because a fit failed; the last two are read later, and one of their fits did not converge."""
    monkeypatch.setattr(expression_gain, "READ_FIRST", 3)
    names, gains, whole = [f"ENSG{number}.1" for number in (4, 2, 5, 1, 3)], {"ENSG4.1": 0.0, "ENSG2.1": 0.02, "ENSG1.1": 0.1, "ENSG3.1": 0.04}, np.linspace(0.5, 1.5, 20)
    fits = [{"scenario": name, "variants": arm, "converged": "no" if (name, arm) == ("ENSG1.1", "all") else "yes", "explained": 0.1 + gains.get(name, np.nan) * (arm == "all"), "r2": 0.1}
            for name in names for arm in ("without SVs", "all")]
    found = [{"gene": name, "fifth": 0, "center": place * 3_000_000, "predicted": 0.0, "unpredicted": gain, "unpredicted_sv_deletion": gain} for place, (name, gain) in enumerate(gains.items())]
    errors = [{"gene": name, "quantity": quantity} | {f"family_{number}": value * scale for number, value in enumerate(whole)}
              for name, gain in gains.items() for quantity, scale in (("covariates", 1.0), ("gain", gain))]
    for name, rows in (("fits", fits), ("genes", found), ("errors", errors)):
        pd.DataFrame(rows).to_csv(tmp_path / f"{name}.tsv", sep="\t", index=False)
    (tmp_path / "predicted.tsv").write_text("quantity\texpected\tlow\thigh\nthe other 2 genes: gain from SVs, mean over genes\t0.05\t\t\n")
    summary, by_gene = (pd.read_csv(io.StringIO(text), sep="\t") for text in expression_gain.tables(tmp_path).values())
    value = summary.set_index("quantity")["value"]
    assert np.isclose(value["gain from SVs, mean over genes"], 0.04) and value["genes left out because a fit failed or took more than its time"] == 1
    assert np.isclose(value["gain from SVs, mean over the genes whose fits both converged"], 0.02)
    assert np.isclose(value["the other 2 genes: gain from SVs, mean over genes"], 0.07) and np.isclose(value["the other 2 genes: gain from SVs, mean over the genes whose fits both converged"], 0.04)
    assert value["the other 2 genes: genes whose SV part that the other records do not predict passes 0.01"] == 2 and value["the other 2 genes: genes with both fits"] == 2
    assert summary["quantity"].is_unique and summary["predicted"].notna().sum() == 1 and len(by_gene) == 4


def test_the_rows_of_a_gene(tmp_path):
    """Two SVs with an effect: one is a copy of another record, the other has no partner."""
    rng = np.random.default_rng(2)
    family = np.repeat([f"family{number:03}" for number in range(150)], 2)
    held_out = expression.fifths(family, np.full(300, "EUR"))
    order = np.argsort(held_out == 1, kind="stable")
    training, codes = held_out[order] != 1, rng.binomial(2, 0.3, (40, 300)) * 127
    codes[38] = codes[0]
    effects = np.zeros(40)
    effects[[5, 38, 39]] = np.array([0.5, 0.4, 0.4]) / 127
    covariates = rng.standard_normal((300, 2))
    outcome = effects @ codes + covariates @ [0.3, 0.2] + rng.standard_normal(300)
    records = {"kind": np.r_[np.zeros(38, int), 1, 1], "class_names": np.array(["snv", "sv_deletion"]), "position": np.arange(40) * 50_000, "sv_length": np.r_[np.ones(38), 80, 90]}
    for arm, ending in expression_gain.ARMS.items():
        cohort, target = tmp_path / f"ENSG1.1{ending}", tmp_path / "fits" / f"ENSG1.1{ending}" / "expression_s1"
        target.mkdir(parents=True)
        cohort.mkdir()
        np.save(cohort / "codes.npy", codes)
        np.savez(cohort / "records.npz", **records)
        np.savez(cohort / "people.npz", training=training, covariates=covariates)
        np.savez(cohort / "traits.npz", expression_s1=outcome)
        used = effects * (records["kind"] == 0) if arm == "without" else effects
        score = used @ codes[:, ~training]
        np.savez(target / "svpgs.npz", effects=used, genetic_mean=score - 1.0, predictive_mean=score + covariates[~training] @ [0.3, 0.2])
        (target / "svpgs.json").write_text(json.dumps({"commit": "0" * 40, "seconds": 1.0, "peak_gb": 1.0, "converged": arm == "with", "cores": 1, "python": "3.12", "processor": "any"}))
    rows, found, errors = expression_gain.read_gene(tmp_path / "ENSG1.1", tmp_path / "fits", family, held_out)
    assert rows["scenario"].tolist() == ["ENSG1.1"] * 2 and rows["converged"].tolist() == ["no", "yes"]
    without, with_svs = rows["explained"].astype(float)
    covariate_errors, drop = errors.drop(columns=["gene", "quantity"]).to_numpy()
    assert np.isclose(drop.sum() / covariate_errors.sum(), with_svs - without, atol=1e-5) and with_svs > without and drop.size == 30
    # Each SV carries 0.4^2 x 2 x 0.3 x 0.7 = 0.067 of an outcome with variance 1.24.
    assert found["svs"] == 2 and abs(found["predicted"] - 0.054) < 0.02 and abs(found["unpredicted"] - 0.054) < 0.02
    assert found["largest_position"] in (38 * 50_000, 39 * 50_000) and found["center"] == 39 * 25_000

    assert expression_gain.tables(tmp_path) == {}
    expression_gain.write([(rows, found, errors)], tmp_path)
    (tmp_path / "predicted.tsv").write_text("quantity\texpected\tlow\thigh\ngain from SVs, mean over genes\t0.1\t\t\nanother\t2\t1\t3\n")
    summary, gains = (pd.read_csv(io.StringIO(text), sep="\t") for text in expression_gain.tables(tmp_path).values())
    summary = summary.set_index("quantity")
    assert np.isclose(summary.loc["gain from SVs, mean over genes", "value"], with_svs - without, atol=1e-4) and summary.loc["gain from SVs, mean over genes", "predicted"] == 0.1
    assert summary.loc["fits without SVs that ended without having converged", "value"] == 1 and summary.loc["fits with SVs that ended without having converged", "value"] == 0
    assert summary.loc["another", "predicted_high"] == 3 and np.isnan(summary.loc["another", "value"]) and gains["gene"].tolist() == ["ENSG1.1"]

    (tmp_path / "fits" / "ENSG1.1" / "expression_s1" / "svpgs.npz").unlink()
    (tmp_path / "fits" / "ENSG1.1" / "expression_s1" / "svpgs.json").write_text(json.dumps({"commit": "0" * 40, "failed": "fit did not finish in 2400 s. Its last lines:\nx", "python": "3.12", "processor": "any"}))
    rows, found, errors = expression_gain.read_gene(tmp_path / "ENSG1.1", tmp_path / "fits", family, held_out)
    assert len(rows) == 2 and rows["note"].tolist()[1] and not found and errors.empty
