"""People of real haplotypes, and the bias of the report by how strongly variants are linked: made-up haplotypes and numbers."""

import numpy as np
import pytest

from benchmarks import panel_people, variant_effects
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
