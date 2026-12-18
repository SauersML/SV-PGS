"""Further records around a cohort of real haplotypes: what the first cohort had stays. The panel is made up."""

import json

import numpy as np
import pytest

from benchmarks import panel_cohort
from benchmarks.prior_study.cohort import SUPERPOPS
from benchmarks.run_commit import overlap_group_first
from sv_pgs.dosage_store import DosageStore

TRAINING, TEST, FIRST = 300, 60, 400


@pytest.fixture
def parts(tmp_path):
    """Two chromosomes of 600 records in 40 haplotypes of each superpopulation; every tenth record is a repeat and every fiftieth an SV."""
    rng, count, ancestry = np.random.default_rng(5), 600, np.repeat(np.arange(len(SUPERPOPS)), 40)
    for number in (21, 22):
        kind = np.where(np.arange(count) % 50 == 7, 3, np.where(np.arange(count) % 10 == 3, 2, 0))
        haplotypes = rng.random((count, ancestry.size)) < rng.uniform(0.1, 0.5, count)[:, None]
        np.savez(
            tmp_path / f"chr{number}.npz", haplotypes=np.packbits(haplotypes, axis=1), ancestry=ancestry, founders=np.full(len(SUPERPOPS), 20), pos=1_000 * np.arange(1, count + 1),
            ref_len=np.ones(count, int), alt_len=np.where(kind > 0, 301, 1), len_change=np.where(kind > 0, 300, 0), cm=0.05 * np.arange(count), cls=kind,
            svtype=np.where(kind == 3, "INS", ""), in_gene=rng.random(count) < 0.5, in_exon=rng.random(count) < 0.1, log_tss_distance=rng.random(count),
        )
    return sorted(tmp_path.glob("chr*.npz"))


def test_records_whose_reference_spans_overlap_are_in_the_group_of_the_first_of_them():
    rng = np.random.default_rng(6)
    for _ in range(50):
        starts = np.sort(rng.integers(0, 60, 20))
        ends = starts + rng.integers(0, 6, 20)
        expected = []
        for record, start in enumerate(starts):
            before = [earlier for earlier in range(record) if max(ends[earlier], starts[earlier] + 1) > start]
            expected.append(expected[before[0]] if before else record)
        assert overlap_group_first(starts, ends).tolist() == expected
    assert overlap_group_first(np.array([], dtype=int), np.array([], dtype=int)).size == 0


def codes_and_table(folder):
    with DosageStore.open(folder / "store") as store:
        table = store.variant_table
        return np.array(store.read_codes(0, table.position.size)), list(zip(table.chromosome.tolist(), table.position.tolist()))


def test_further_records_leave_the_first_cohort_as_it_is(parts, tmp_path):
    first, larger, largest = (tmp_path / name for name in ("first", "larger", "largest"))
    panel_cohort.build(parts, first, TRAINING, TEST, FIRST, 2, [0.3], [0.1], 11)
    panel_cohort.extend(parts, larger, first, 700)
    panel_cohort.extend(parts, largest, first, 1_000)
    (own, places), (wide, wide_places), (_widest, widest_places) = map(codes_and_table, (first, larger, largest))
    assert (len(places), len(wide_places), len(widest_places)) == (FIRST, 700, 1_000)
    assert set(places) < set(wide_places) < set(widest_places)
    at = [wide_places.index(place) for place in places]
    np.testing.assert_array_equal(wide[at], own)
    for name in ("people.npz", "traits.npz"):
        assert (larger / "cohort" / name).read_bytes() == (first / "cohort" / name).read_bytes()
    before, after = (np.load(folder / "cohort" / "records.npz") for folder in (first, larger))
    np.testing.assert_array_equal(after["effect"][at], before["effect"])
    assert np.count_nonzero(after["effect"]) == np.count_nonzero(before["effect"]) > 0
    assert json.loads((larger / "cohort" / "summary.json").read_text())["of_the_first_cohort"] == FIRST


def test_a_cohort_of_other_dosages_gets_no_further_records(parts, tmp_path):
    panel_cohort.build(parts, tmp_path / "first", TRAINING, TEST, FIRST, 2, [0.3], [0.1], 11)
    summary = tmp_path / "first" / "cohort" / "summary.json"
    summary.write_text(json.dumps(json.loads(summary.read_text()) | {"seed": 12}))
    with pytest.raises(SystemExit, match="don't have its dosages"):
        panel_cohort.extend(parts, tmp_path / "larger", tmp_path / "first", 700)
