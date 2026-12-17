"""People of real haplotypes, and the bias of the report by how strongly variants are linked: made-up haplotypes and numbers."""
import dataclasses
import io
import json

import numpy as np
import pandas as pd
import pytest

from benchmarks import drivers, panel_people, sv_grid, variant_effects
from benchmarks.prior_study.cohort import SUPERPOPS


@pytest.fixture
def panel(tmp_path):
    """4,000 records over 8 Mb in 60 haplotypes of each superpopulation. Every twentieth is an SV that the record before it tells exactly, and
    records 10, 30, 50, ... are only there in Africans."""
    rng, count, each = np.random.default_rng(3), 4_000, 60
    ancestry = np.repeat(np.arange(len(SUPERPOPS)), each)
    haplotypes = (rng.random((count, ancestry.size)) < rng.uniform(0.1, 0.5, count)[:, None]).astype(np.uint8)
    haplotypes[10::20] = (rng.random((count // 20, ancestry.size)) < 0.5) & (ancestry == SUPERPOPS.index("AFR"))
    haplotypes[19::20] = haplotypes[18::20]
    kind = np.where(np.arange(count) % 20 == 19, len(panel_people.CLASSES) - 2, 0)
    np.save(tmp_path / "haplotypes.npy", np.packbits(haplotypes, axis=1))
    np.savez(
        tmp_path / "records.npz", position=1 + 2_000 * np.arange(count), centimorgans=0.0024 * np.arange(count), kind=kind, ref_length=np.ones(count, int), alt_length=np.where(kind > 0, 301, 1),
        sv_length=np.where(kind > 0, 300, 1), log_tss_distance=rng.random(count), in_gene=rng.random(count) < 0.5, in_exon=rng.random(count) < 0.1, ancestry=ancestry,
        frequency=np.column_stack([haplotypes[:, ancestry == place].mean(axis=1) for place in range(len(SUPERPOPS))]),
    )
    return panel_people.Panel(tmp_path)


def test_real_svs_keep_their_kind_and_their_neighbours(panel):
    order = np.random.default_rng(1).permutation(500)
    position, centimorgans, alleles, records = panel.people({"YRI": 100, "CEU": 400}, 4_000_000, 1_000, 0.05, order, 7)
    assert alleles.shape == (position.size, 1_000) and position.size <= 1_000 and np.ptp(position) <= 4_000_000 and np.all(np.diff(position) > 0) and np.all(np.diff(centimorgans) > 0)
    structural, record = records["kind"] >= panel_people.SVS, (position - 1) // 2_000
    assert structural.sum() == 50 and np.all(record[structural] % 20 == 19) and np.all(records["sv_length"][structural] == 300)
    told = [place for place in np.flatnonzero(structural) if place and record[place - 1] == record[place] - 1]
    assert len(told) > 5
    for place in told:  # exact but where a haplotype changes its donor between the two
        assert np.mean(alleles[place] == alleles[place - 1]) > 0.96
    african = np.repeat(order < 100, 2)
    only = record % 20 == 10
    assert only.any() and not alleles[only][:, ~african].any() and alleles[only][:, african].any()
    again = panel.people({"YRI": 100, "CEU": 400}, 4_000_000, 1_000, 0.05, order, 7)
    np.testing.assert_array_equal(again[2], alleles)


def test_a_study_takes_the_panels_people(panel):
    knobs = drivers.setting(0) | {"records": 600, "people": 1_000, "density": 200, "sv_variance": 0.3, "heritability": 0.2, "minority": 0.0}
    study = drivers.simulate(knobs, 1, panel)
    structural = study.records["kind"] >= drivers.SVS
    assert set(study.records["class_names"][study.records["kind"][structural]]) == {"sv_other_insertion"} and study.codes.shape[1] == 1_000 + drivers.TEST
    expected = study.causal * study.variance * study.spread
    assert expected.sum() == pytest.approx(0.2) and expected[structural].sum() == pytest.approx(0.06)


def test_each_types_share_is_split_by_how_strongly_its_variants_are_linked():
    rng = np.random.default_rng(5)
    types = np.array(["snv", "snv", "deletion", "deletion", "short_indel"], dtype=object)
    layout = variant_effects.Layout.of(types, np.ones(5, int), np.arange(5) * 1_000, np.full(5, 0.3), np.array([1.0, 1.0, 300.0, 80.0, 1.0]))
    split, groups = variant_effects.linked(layout, np.array([0.1, 0.9, 0.9, 0.3, 0.6]))
    values = rng.standard_normal((5, 400)) * np.array([1.0, 2.0, 3.0, 1.5, 0.5])[:, None]
    of_sets = np.array([values[split.index == place].sum(axis=0) for place in range(len(split.types))])
    found = variant_effects.carried(of_sets[:, :, None], groups, 2.0)
    centred = values - values.mean(axis=1, keepdims=True)
    whole = centred.sum(axis=0)
    assert found["deletion", 3, "variance"][0] == pytest.approx(4 * np.mean(centred[2] * whole))
    assert found["small", 0, "share"][0] == pytest.approx(np.mean(centred[0] * whole) / np.mean(whole**2))
    assert found["small", -1, "share"][0] + found[variant_effects.ALL_STRUCTURAL, -1, "share"][0] == pytest.approx(1.0) and found[variant_effects.ALL, -1, "share"][0] == pytest.approx(1.0)
    assert ("deletion", 0, "share") not in found


def test_a_bias_is_the_ratio_of_the_means_and_traits_of_one_study_count_together():
    rng = np.random.default_rng(6)
    truth = rng.uniform(0.1, 0.3, 400)

    def parts(factor, noise):
        return [variant_effects.Part(place // 2, place // 2, "", "package", place % 2, True, "deletion", 1, "share", factor * value + noise * rng.standard_normal(), value) for place, value in enumerate(truth)]

    value, low, high, says = variant_effects.bias(parts(0.7, 0.01))
    assert value == pytest.approx(-0.3, abs=0.01) and low < value < high and says == "beyond"
    assert variant_effects.bias(parts(1.02, 0.01))[3] == "within" and variant_effects.bias(parts(0.95, 0.4))[3] == "not clear"
    twice = [part._replace(trait=trait) for part in parts(0.9, 0.05) for trait in (0, 1)]
    alone = variant_effects.bias([part for part in twice if part.trait == 0])
    assert variant_effects.bias(twice)[1:3] == pytest.approx(alone[1:3])  # the same trait twice says nothing new
    (row,) = variant_effects.by_links(parts(0.7, 0.01))
    assert (row["r2_from"], row["r2_to"], row["traits"], row["studies"]) == (0.2, 0.5, 400, 200)


def test_a_grid_studys_traits_differ_only_in_what_its_svs_do(panel, tmp_path, monkeypatch):
    for name, value in (("TRAINING", 600), ("HELD_OUT", 300), ("RECORDS", 400), ("PLACES", 10), ("ACTING", 20), ("NEAREST", 5)):
        monkeypatch.setattr(sv_grid, name, value)
    monkeypatch.setattr(drivers, "TEST", 300)
    svs = sv_grid.places(tmp_path)
    assert svs.shape[0] == 200 and np.all(svs["row"] % 20 == 19) and set(svs["carried"]) == {"over .8"} and set(svs["frequency_bin"]) == {"over 5%"}
    number = sv_grid.CELLS.index(("over 5%", "over .8")) * sv_grid.SETS + 1
    studies, structural = sv_grid.simulate(panel, svs, number)
    assert structural.sum() == 10 and len(studies) == len(sv_grid.traits())
    noise, before = studies[0].traits - studies[0].genetic, None
    for study, (share, times, count) in zip(studies, sv_grid.traits()):
        acting = np.flatnonzero(study.effects[0] * structural)
        assert acting.size == count and np.array_equal(study.effects[0] != 0, (studies[0].effects[0] != 0) | (study.effects[0] * structural != 0))
        assert np.var((study.effects[0] * structural) @ study.genotypes) == pytest.approx(sv_grid.SMALL * share / (1 - share))
        np.testing.assert_allclose(study.traits - study.genetic, noise, atol=1e-12)
        assert np.sum(study.causal * study.variance * study.spread) == pytest.approx(sv_grid.SMALL / (1 - share), rel=0.01)
        assert before is None or set(before) <= set(acting) or acting.size < before.size
        before = acting
    listed, acting, links = sv_grid.truth(number, tmp_path, svs)
    of_svs = acting[acting["kind"] == "SV"]
    assert listed.shape[0] == len(studies) and of_svs["best_r2"].min() > 0.8 and of_svs["neighbours_r2"].min() > 0.7
    np.testing.assert_allclose(of_svs.groupby("trait").size(), listed.set_index("trait")["acting_svs"].iloc[1:])
    assert links["sv"].nunique() == 10 and links["training"].abs().max() > 0.9
    assert listed["pieces"].between(10, 400).all() and 0 < listed["acting_a_piece"].iloc[0] <= 20 / listed["pieces"].iloc[0] * (1 + 1e-9)
    alone = np.random.default_rng(4).binomial(2, 0.3, (50, 600))
    copies = dataclasses.replace(studies[0], genotypes=np.repeat(alone, 4, axis=0))
    assert sv_grid.pieces(copies, np.ones(200, bool)) == pytest.approx(50, rel=0.02)  # copies add nothing
    best = sv_grid.best_scores(studies[:2], structural, 2)
    assert all(-1 <= row["slope"] <= 5 and 0 <= row["r2"] <= 1 for rows in best.values() for row in rows)


def test_the_grid_is_judged_by_the_pages_rules(tmp_path):
    rng, lines, said = np.random.default_rng(2), [], []
    for study in range(8):
        entries = {name: [] for name in ("package", "without_svs", "best", "best_without")}
        for trait, (share, _times, _acting) in enumerate(sv_grid.traits()):
            without = 0.4 + rng.normal(0, 0.02)
            for name, r2 in (("without_svs", without), ("package", without + 0.5 * share + rng.normal(0, 0.0005)), ("best_without", without), ("best", without + 0.7 * share)):
                entries[name].append({"r2": r2, "slope": 1.0, "converged": "yes", "seconds": 5.0, "peak_gb": 1.0, "log": {"rounds": 3}})
            said += [{"score": score, "study": study, "trait": trait, "rule": rule, "gain": part * share} for score in ("package", "best") for rule, part in (("simple", 0.5), ("neighbour", 0.72))]
            said.append({"score": "best", "study": study, "trait": trait, "rule": "calculated", "gain": 0.7 * share})
        lines.append(json.dumps({"study": study, "cell": sv_grid.CELLS[0], "set": study, "traits": sv_grid.traits(), "records": 100, "svs": 24, "failed": {}, "cores": 8, "commit": "c", "python": "3", "processor": "p", **entries}))
    lines[0] = json.dumps({key: value for key, value in json.loads(lines[0]).items() if key != "package"} | {"failed": {"package": {"why": "Stopped: at the limit"}}})
    (tmp_path / "fits.jsonl").write_text("\n".join(lines))
    for name, table in sv_grid.read(tmp_path / "fits.jsonl").items():
        table.to_csv(tmp_path / name, sep="\t", index=False)
    pd.DataFrame(said).to_csv(tmp_path / "predicted.tsv", sep="\t", index=False)
    summary, rules = (pd.read_csv(io.StringIO(text), sep="\t").set_index(keys) for text, keys in zip(sv_grid.tables(tmp_path).values(), (["score", "share", "times"], ["score", "rule"])))
    one, cells = summary.loc[("package", 0.4, 10)], len(sv_grid.traits()) - 2
    assert ("package", 0.2, 1) not in summary.index  # it wants 25 SVs
    assert (one["sets"], one["left_out"], one["unconverged"]) == (7, 1, 0) and summary.loc[("best", 0.4, 10), "sets"] == 8
    assert one["per_share"] == pytest.approx(0.5, abs=0.01) and summary.loc[("package", 0.0, 0), "simple is"] == "right"
    assert rules.loc[("package", "simple"), "right"] == cells and rules.loc[("package", "neighbour"), "wrong"] == cells and ("package", "calculated") not in rules.index
    assert rules.loc[("best", "neighbour"), "right"] == rules.loc[("best", "calculated"), "right"] == cells and rules.loc[("best", "neighbour"), "more_than_simple"] < 0
    assert np.isnan(rules.loc[("best", "calculated"), "more_than_simple"])
    same = pd.read_csv(io.StringIO(sv_grid.tables(tmp_path)["compare.tsv"]), sep="\t").query("share == '0.4' and times == '10' and carried == 'all'").iloc[0]
    assert same["studies"] == 7 and same["package_gain"] == pytest.approx(0.2, abs=0.001) and same["best_gain"] == pytest.approx(0.28) and same["best_per_share"] == pytest.approx(0.7)
