"""The prior's annotation design from a variant table's annotation columns."""

import numpy as np
import pytest

from sv_pgs.annotation_design import checked_log_reliability, LawColumns, most_law_columns, small_kinds, structural_records
from sv_pgs.effect_law import CODING, FREQUENCY_SLOPE, Update, factors, posterior
from sv_pgs.effects_by_type import REPEAT, SHORT_INDEL, variant_types
from sv_pgs.function_annotations import GENE_CHANGES


# ------------------------------------------------------------------ missingness (review F19)


# ------------------------------------------------------------------ the roughness penalty (review F20)


# ------------------------------------------------------------------ the frequency function and the level bases


def test_structural_records_are_long_or_symbolic_and_never_repeats() -> None:
    labels, index = ["snv", "deletion", "str_vntr_repeat", "inversion", "copy_number"], np.array([0, 1, 1, 2, 3, 4, 4])
    lengths = np.array([1.0, 49.0, 50.0, 400.0, np.nan, 40.0, 5_000.0])
    assert structural_records(labels, index, lengths).tolist() == [False, False, True, False, True, False, True]


def test_small_kinds_are_repeats_and_the_short_indels_of_the_effect_report() -> None:
    labels, index = ["snv", "deletion", "str_vntr_repeat", "inversion", "copy_number"], np.array([0, 1, 1, 2, 2, 3, 4, 4])
    lengths = np.array([1.0, 49.0, 50.0, 400.0, 3.0, np.nan, 40.0, 5_000.0])
    kinds, types = small_kinds(labels, index, lengths), variant_types(np.array(labels, dtype=object)[index], lengths)
    assert np.flatnonzero(kinds["repeat"]).tolist() == [3, 4] and np.flatnonzero(kinds["indel"]).tolist() == [1]
    for name, own in (("repeat", REPEAT), ("indel", SHORT_INDEL)):
        assert np.array_equal(kinds[name], types == own) and not (kinds[name] & structural_records(labels, index, lengths)).any()


def test_a_law_has_a_step_for_repeats_and_indels_where_the_cohort_has_them_and_nothing_else_says_it() -> None:
    count, none = 12, np.zeros(12, dtype=bool)
    variance, place = np.linspace(0.1, 0.4, count), np.arange(count)
    structural, repeat, indel = place < 3, (place >= 3) & (place < 5), (place >= 5) & (place < 9)

    def law(structural: np.ndarray, repeat: np.ndarray, indel: np.ndarray, annotations: dict[str, np.ndarray]) -> LawColumns:
        return LawColumns.of(variance, 1000, np.zeros(count), structural, np.where(structural, 100.0 + place, 1.0), {"repeat": repeat, "indel": indel}, annotations, {})

    always = ("frequency", "SV", "SV length")
    found = law(structural, repeat, indel, {"coding": (place % 2).astype(np.float64), "again": indel.astype(np.float64)})
    assert found.names == (*always, "repeat", "indel", "coding")
    np.testing.assert_allclose(found.others[:, 2], repeat - 2.0 / count)
    np.testing.assert_allclose(found.others[:, 3], indel - 4.0 / count)
    np.testing.assert_array_equal(found.spreads, 1.0)
    # No record of a kind, or none of another: no column.
    assert law(structural, none, none, {}).names == law(none, ~none, none, {}).names == always
    assert law(structural, none, indel, {}).names == (*always, "indel")
    # Where every record is a structural variant or a repeat, the one step is the other's opposite.
    assert law(structural, ~structural, none, {}).names == always


def test_a_law_s_scale_has_the_stored_variance_and_its_frequency_the_true_genotype_s() -> None:
    variance, half = np.array([0.4, 0.02, 0.1, 0.1]), np.log([1.0, 1.0, 1.0, 0.5])
    structural, lengths = np.array([False, True, True, True]), np.array([1.0, 100.0, np.nan, 10_000.0])
    law = LawColumns.of(variance, 1000, half, structural, lengths, {}, {}, {})
    own, scale = law.at(slice(None), variance, 1000)
    columns = own[:]
    assert law.names == ("frequency", "SV", "SV length")
    np.testing.assert_allclose(columns.mean(axis=0), 0.0, atol=1e-15)
    np.testing.assert_allclose(np.exp(scale).mean(), 1.0)
    # The last record is the third one's equal but for r^2 = .5: its true genotype varies twice as much, its stored one as much.
    true = np.array([0.4, 0.02, 0.1, 0.2])
    np.testing.assert_allclose(np.diff(columns[:, 0]), np.diff(np.log(true)))
    np.testing.assert_allclose(np.diff(scale), np.diff(np.log(variance) + FREQUENCY_SLOPE[0] * np.log(true)))
    # A length that isn't known is the mean of those that are.
    np.testing.assert_allclose(columns[:, 2], np.log([1.0, 0.1, 1.0, 10.0]), atol=1e-12)
    np.testing.assert_allclose(law.means, [np.log(true).mean(), 0.75, np.log(1000.0)])
    # A trait with fewer records has the same values for them, but for what its own people say of the variance, and all columns but the frequency are the very same array.
    rows, elsewhere = np.array([3, 1]), np.array([0, 2])
    some, its_scale = law.at(rows, variance[rows], 1000)
    assert some.others is own.others and some.shape == (4, 3) and not some.frequency[elsewhere].any() and not its_scale[elsewhere].any()
    np.testing.assert_array_equal(some[rows], columns[rows])
    np.testing.assert_array_equal(its_scale[rows], scale[rows])
    numbers = np.array([0.5, -1.0, 2.0])
    np.testing.assert_allclose((some @ numbers)[rows], columns[rows] @ numbers, rtol=1e-12)
    some, its_scale = law.at(rows, 2.0 * variance[rows], 1000)
    np.testing.assert_allclose(some[rows] - columns[rows], np.tile([np.log(2.0), 0.0, 0.0], (2, 1)), atol=1e-12)
    np.testing.assert_allclose(its_scale[rows] - scale[rows], (1.0 + FREQUENCY_SLOPE[0]) * np.log(2.0))


def test_no_record_counts_as_rarer_than_one_allele_among_the_people_of_the_fit() -> None:
    """One carrier among 2,000 people, a dosage of a few hundredths in one of them, and an imputed record whose true genotype is more frequent than that."""
    people, one = 2000, (1.0 - 1.0 / 2000) / 2000
    variance, reliability = np.array([0.3, one, 1e-3 * one, 0.8 * one]), np.log([1.0, 1.0, 1.0, 0.5])
    law = LawColumns.of(variance, people, reliability, np.zeros(4, dtype=bool), np.ones(4), {}, {}, {})
    columns, scale = law.at(slice(None), variance, people)
    np.testing.assert_allclose(np.diff(columns.frequency), np.diff(np.log([0.3, one, one, 1.6 * one])), atol=1e-12)
    # So per allele the faint one has the variance of one carrier under every law.
    np.testing.assert_allclose(np.diff(scale - np.log(variance)), FREQUENCY_SLOPE[0] * np.diff(columns.frequency), atol=1e-12)


def test_a_learned_law_takes_a_store_s_annotations_as_they_are() -> None:
    count, no = 16, np.nan
    variance, structural = np.linspace(0.1, 0.4, count), np.arange(count) % 3 == 0
    distance = np.array([1e6, 3e6, no, 5e6, 2e6, no, 4e6, 9e6, 1e6, 6e6, 7e6, no, 2e6, 8e6, 3e6, 5e6])
    annotations = {
        "tissue": np.array([0, 1, 1, 1, 2, -1, 1, 0, 1, 1, 0, 2, 1, -1, 1, 1], dtype=np.int32), "distance": distance, "same_places": np.where(np.isnan(distance), no, 7.0),
        "twice": 2.0 * distance + 1.0, "constant": np.full(count, 0.1), "never_known": np.full(count, no), "sv_length": np.full(count, 60.0),
        "coding": (np.arange(count) == 1).astype(np.float64),
    }
    lengths = np.where(structural, np.arange(count) + 50.0, 1.0)
    legends = {"tissue": ("brain", "liver", "skin", "gut")}
    law = LawColumns.of(variance, 1000, np.zeros(count), structural, lengths, {}, annotations, legends)
    names, columns = law.names, law.at(slice(None), variance, 1000)[0][:]
    # The liver is most common and no record is of the gut. What is missing in one annotation is missing in the others, and is said once.
    assert names == ("frequency", "SV", "SV length", "tissue brain", "tissue skin", "tissue missing", "distance", "distance missing", "coding")
    assert np.all(np.isfinite(columns))
    of = dict(zip(names, columns.T))
    np.testing.assert_allclose(of["tissue missing"], np.isin(np.arange(count), (5, 13)) - 2.0 / count)
    # A quantity counts in standard deviations of its known values, so its unit doesn't matter. A yes or no stays as it is, however rare.
    np.testing.assert_allclose(of["distance"], np.nan_to_num((distance - np.nanmean(distance)) / np.nanstd(distance)), atol=1e-12)
    place = names.index("distance")
    np.testing.assert_allclose([law.means[place], law.spreads[place]], [np.nanmean(distance), np.nanstd(distance)])
    np.testing.assert_array_equal(np.delete(law.spreads, place), 1.0)
    np.testing.assert_allclose(of["coding"], (np.arange(count) == 1) - 1.0 / count)
    in_megabases = LawColumns.of(variance, 1000, np.zeros(count), structural, lengths, {}, {**annotations, "distance": 1e-6 * distance}, legends)
    np.testing.assert_allclose(in_megabases.at(slice(None), variance, 1000)[0][:], columns, atol=1e-12)
    np.testing.assert_allclose(of["distance missing"], np.isnan(distance) - 3.0 / count)
    assert len(names) <= most_law_columns(annotations, {"tissue": ("brain", "liver", "skin", "gut")})
    # All levels and missing values that can be are there.
    some, legend = {name: annotations[name] for name in ("tissue", "distance")}, {"tissue": ("brain", "liver", "skin")}
    kinds = {"repeat": np.arange(count) == 4, "indel": np.isin(np.arange(count), (7, 8))}
    assert len(LawColumns.of(variance, 1000, np.zeros(count), structural, lengths, kinds, some, legend).names) == most_law_columns(some, legend)
    # A trait whose records lack a level or a missing value has their columns all the same.
    rows = np.array([0, 7, 10, 1, 4, 12])
    np.testing.assert_array_equal(law.at(rows, variance[rows], 1000)[0][rows], columns[rows])
    assert np.ptp(columns[rows, names.index("tissue missing")]) == 0.0
    # A cohort without structural variants has their two columns all the same, so that a number stands at the same place in every law.
    law = LawColumns.of(variance, 1000, np.zeros(count), np.zeros(count, dtype=bool), lengths, {}, {}, {})
    assert law.names == ("frequency", "SV", "SV length") and not law.others.any()


def test_a_law_expects_the_published_factor_of_coding_variants_and_of_no_others() -> None:
    count = 40
    variance, none, outside, coding = np.linspace(0.1, 0.4, count), np.zeros(count, dtype=bool), GENE_CHANGES.index("outside exons"), ("synonymous", "coding base", "amino acids")
    changes = np.full(count, outside, dtype=np.int32)
    changes[: 2 * len(GENE_CHANGES)] = np.tile(np.arange(len(GENE_CHANGES)), 2)
    distance = np.random.default_rng(3).exponential(1.0, count)

    def law(changes: np.ndarray, name: str = "gene_change") -> LawColumns:
        return LawColumns.of(variance, 1000, np.zeros(count), none, np.ones(count), {}, {name: changes, "distance": distance}, {name: GENE_CHANGES})

    found = law(changes)
    published = np.isin(found.names, [f"gene_change {kind}" for kind in coding])
    assert published.sum() == 3 and np.isnan(found.known[:, :4]).all()
    odds, sizes = np.split(found.known[:, 4:], 2, axis=1)
    np.testing.assert_array_equal(np.isnan(odds), np.tile(~published, (2, 1)))
    np.testing.assert_array_equal(odds, sizes)
    np.testing.assert_allclose((odds + sizes)[0, published], np.log(7.8), atol=0.01)
    np.testing.assert_allclose(np.hypot(*np.stack([odds, sizes])[:, 1, published]), CODING[1])
    # A trait that says nothing keeps the published factor, and the others stay at none.
    update, size = Update("few", 1e-6, len(found.names), 1, 1, 1, found.known), found.known.shape[1]
    silent = posterior(np.zeros((size, size)), np.zeros(size), update.centre, 20_000, 1, update.spread)
    middle = factors({"draws": silent.draws, "matters": silent.matters})[0]
    np.testing.assert_allclose(middle[published], CODING[0], atol=0.1)
    np.testing.assert_allclose(middle[~published], 0.0, atol=0.1)
    # Where most records are coding, the steps are from those, and nothing published says how large they are; nor under another name.
    assert np.isnan(law(np.where(changes == outside, GENE_CHANGES.index("amino acids"), changes)).known).all() and np.isnan(law(changes, "tissue").known).all()


def test_a_reliability_above_one_is_refused():
    with pytest.raises(ValueError, match="log reliability"):
        checked_log_reliability(np.array([0.1, 0.0]), "a source")
