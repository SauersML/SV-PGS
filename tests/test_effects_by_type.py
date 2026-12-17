"""``effects_by_type``: every quantity against its definition, written out plainly on the same draws."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs.dosage_store import VARIANT_CLASS_LEGEND
from sv_pgs.draw_laws import ProductMixtureDraws, seed_key
from sv_pgs.effects_by_type import (
    ALL, ALL_STRUCTURAL, COPY_NUMBER, FREQUENCY_EDGES, HELD, PARTNERS, REPEAT, SHORT_INDEL, SIZES, SMALL, SNV, UNKNOWN, Layout, Tally, drawn_tally, drawn_values, finding,
    partners, quantities, record_lengths, variant_types, verdict,
)

DRAWS, PEOPLE, RECORDS = 40, 300, 900


@pytest.fixture(scope="module")
def study() -> dict[str, np.ndarray]:
    """Records of six types on two chromosomes, with genotypes in LD, and a law of two modes over their effects."""
    rng = np.random.default_rng(20261216)
    classes = rng.choice([SNV, "deletion", "insertion", "duplication", REPEAT, COPY_NUMBER], size=RECORDS, p=[0.6, 0.15, 0.1, 0.05, 0.06, 0.04])
    length = np.where(classes == SNV, 1.0, np.exp(rng.uniform(0, 9, RECORDS)).round())
    walk = np.cumsum(rng.normal(size=(RECORDS, PEOPLE)), axis=0)
    codes = walk - np.vstack([np.zeros((5, PEOPLE)), walk[:-5]])
    codes -= codes.mean(axis=1, keepdims=True)
    law = ProductMixtureDraws(
        class_index=rng.integers(0, 2, RECORDS), log_scale=rng.normal(size=RECORDS), log_density=np.log(np.array([[0.7, 0.2, 0.1], [0.3, 0.3, 0.4]])),
        log_variance_grid=np.array([-8.0, -5.0, -2.0]), shift=rng.normal(scale=20, size=(2, RECORDS)), omega=np.full((2, RECORDS), 300.0), weights=np.array([0.7, 0.3]),
        key=seed_key(5), draw_count=DRAWS,
    )
    return {
        "types": variant_types(classes, length), "chromosome": np.repeat([1, 2], RECORDS // 2), "position": np.concatenate([np.sort(rng.integers(0, 10**6, RECORDS // 2)) for _ in range(2)]),
        "frequency": rng.uniform(0.001, 0.999, RECORDS), "length": length, "codes": codes / codes.std(axis=1, keepdims=True), "unit": rng.uniform(1, 5, RECORDS),
        "reliability": rng.uniform(0.3, 1.0, RECORDS), "law": law,
    }


def layout(study: dict[str, np.ndarray]) -> Layout:
    return Layout.of(*(study[name] for name in ("types", "chromosome", "position", "frequency", "length")))


def drawn(study: dict[str, np.ndarray], reliability: np.ndarray | None = None, working_bytes: int = 10**9) -> dict[tuple[str, str], np.ndarray]:
    plan, codes = layout(study), study["codes"]
    values = drawn_values(study["law"], plan, lambda start, stop: codes[start:stop], PEOPLE, working_bytes)
    return quantities(drawn_tally(study["law"], study["unit"], plan, reliability, working_bytes), values)


def near(study: dict[str, np.ndarray], record: int) -> np.ndarray:
    """The partners of ``record`` by looking at every record."""
    level = np.digitize(np.minimum(study["frequency"], 1 - study["frequency"]), FREQUENCY_EDGES[1:-1], right=True)
    fits = np.flatnonzero(np.isin(study["types"], SMALL) & (level == level[record]) & (study["chromosome"] == study["chromosome"][record]))
    return fits[np.argsort(np.abs(study["position"][fits] - study["position"][record]), kind="stable")[:PARTNERS]]


def test_types_by_class_and_length() -> None:
    classes, lengths = np.array([SNV, "deletion", "deletion", "insertion", REPEAT, COPY_NUMBER, "inversion"]), np.array([1, 49, 50, np.nan, 10, 3_000, 700])
    assert variant_types(classes, lengths).tolist() == [SNV, SHORT_INDEL, "deletion", "insertion", REPEAT, COPY_NUMBER, "inversion"]


def test_lengths_come_from_the_store_or_from_the_alleles() -> None:
    kinds = [VARIANT_CLASS_LEGEND.index(name) for name in (SNV, "deletion", "insertion", "inversion", "deletion")]
    table = SimpleNamespace(ref_length=np.array([1, 80, 1, 600, 1]), alt_length=np.array([1, 1, 5, 600, 1]), variant_class=np.array(kinds, dtype=np.uint8), annotations={})
    np.testing.assert_array_equal(record_lengths(table), [0, 79, 4, np.nan, np.nan])
    table.annotations["sv_length"] = np.array([np.nan, np.nan, 4, 600, 3_000])
    np.testing.assert_array_equal(record_lengths(table), [0, 79, 4, 600, 3_000])


def test_partners_are_the_nearest_small_variants_of_the_same_frequency(study) -> None:
    level = np.digitize(np.minimum(study["frequency"], 1 - study["frequency"]), FREQUENCY_EDGES[1:-1], right=True)
    small = np.isin(study["types"], SMALL)
    found = dict(partners(study["chromosome"], study["position"], level, small, ~small))
    for record in np.flatnonzero(~small):
        expected = np.abs(study["position"][near(study, record)] - study["position"][record])
        assert record not in found if expected.size == 0 else np.array_equal(np.sort(np.abs(study["position"][found[record]] - study["position"][record])), expected)


def test_shares_are_covariances_and_add_up_to_one(study) -> None:
    law, codes = study["law"], study["codes"]
    found = drawn(study)
    effects = law.tile(0, RECORDS)
    whole = codes.T @ effects
    total = 0.0
    for name in np.unique(study["types"]):
        members = study["types"] == name
        part = codes[members].T @ effects[members]
        expected = np.array([np.cov(part[:, draw], whole[:, draw], bias=True)[0, 1] / whole[:, draw].var() for draw in range(DRAWS)])
        np.testing.assert_allclose(found[name, "share"], expected, rtol=1e-9)
        np.testing.assert_allclose(found[name, "share_per_variant"], expected / members.mean(), rtol=1e-9)
        np.testing.assert_allclose(found[name, "share"] - found[name, "share_with_others"], part.var(axis=0) / whole.var(axis=0), rtol=1e-9)
        total = total + found[name, "share"]
    np.testing.assert_allclose(total, 1.0, rtol=1e-12)
    np.testing.assert_allclose(found[ALL, "genetic_variance"], whole.var(axis=0), rtol=1e-9)
    small = sum(found[name, "share"] for name in (*SMALL, REPEAT))
    np.testing.assert_allclose(found[ALL_STRUCTURAL, "share"], 1.0 - small, rtol=1e-9)


def test_an_unreliable_genotype_hides_variance(study) -> None:
    law, codes, reliability = study["law"], study["codes"], study["reliability"]
    found = drawn(study, reliability)
    effects = law.tile(0, RECORDS)
    whole, hidden, members = codes.T @ effects, effects**2 * (1 / reliability - 1)[:, None], study["types"] == "deletion"
    part = codes[members].T @ effects[members]
    expected = (np.mean(part * (whole - whole.mean(axis=0)), axis=0) + hidden[members].sum(axis=0)) / (whole.var(axis=0) + hidden.sum(axis=0))
    np.testing.assert_allclose(found["deletion", "share"], expected, rtol=1e-9)


def test_ratio_and_slopes_by_their_definitions(study) -> None:
    law, types = study["law"], study["types"]
    found = drawn(study)
    square, weights = (law.tile(0, RECORDS) * study["unit"][:, None]) ** 2, law.random_weights(0, RECORDS)
    members = [record for record in np.flatnonzero(types == "deletion") if near(study, record).size]
    own = (square * weights)[members].sum(axis=0) / weights[members].sum(axis=0)
    beside = sum((square * weights)[near(study, record)].mean(axis=0) for record in members) / sum(weights[near(study, record)].mean(axis=0) for record in members)
    np.testing.assert_allclose(found["deletion", "ratio_to_small"], own / beside, rtol=1e-9)

    mixed, minor = 2 * study["frequency"] * (1 - study["frequency"]), np.minimum(study["frequency"], 1 - study["frequency"])
    for draw in range(3):
        x, y, held = [], [], []
        for low, high in zip(FREQUENCY_EDGES, FREQUENCY_EDGES[1:]):
            here = (types == SNV) & (minor > low) & (minor <= high)
            if here.any():
                weight = weights[here, draw]
                x.append(np.log(weight @ mixed[here] / weight.sum()))
                y.append(np.log(weight @ square[here, draw] / weight.sum()))
                held.append(weight.sum())
        assert found[SNV, "slope_with_frequency"][draw] == pytest.approx(np.polyfit(x, y, 1, w=np.sqrt(held))[0], rel=1e-7)


def test_the_fewest_variants_and_those_above_a_size(study) -> None:
    law, types = study["law"], study["types"]
    found = drawn(study)
    effects = law.tile(0, RECORDS)
    for name in (SNV, "deletion", REPEAT):
        members = types == name
        for part in HELD:
            ordered = np.sort(effects[members] ** 2, axis=0)[::-1]
            expected = np.argmax(np.cumsum(ordered, axis=0) >= part * ordered.sum(axis=0), axis=0) + 1
            assert np.abs(found[name, f"variants_with_{part:.0%}"] - expected).max() <= 1  # variants within 2% count as equal
        for size in SIZES:
            np.testing.assert_allclose(found[name, f"above_{size:g}"], (np.abs(effects[members] * study["unit"][members, None]) > size).mean(axis=0))


def test_the_tiles_change_nothing(study) -> None:
    whole, tiled = (drawn(study, study["reliability"], size) for size in (10**9, 200_000))
    assert whole.keys() == tiled.keys()
    for key in whole:
        np.testing.assert_allclose(tiled[key], whole[key], rtol=1e-9, err_msg=str(key))


def test_the_ratios_interval_holds_the_luck_of_the_draw(study) -> None:
    """Every effect from one source and known exactly: the ratio differs from 1 by luck alone, and nine intervals in ten hold 1."""
    rng = np.random.default_rng(7)
    records = 2_000
    types = np.where(np.arange(records) % 10 == 0, "deletion", SNV)
    plan = Layout.of(types, np.ones(records, dtype=np.int64), np.arange(records), np.full(records, 0.3), np.where(types == SNV, 1.0, 500.0))
    held = 0
    for repeat in range(200):
        law = dataclasses.replace(study["law"], key=seed_key(repeat), row_ids=None, class_index=np.zeros(records, dtype=np.int64), log_scale=np.zeros(records), shift=np.zeros((2, records)), omega=np.ones((2, records)), draw_count=64)
        square = np.repeat(rng.normal(size=(records, 1)) ** 2, 64, axis=1)
        tally = Tally(plan, 64)
        tally.add(0, square, square, law.random_weights(0, records), None)
        found = finding("ratio_to_small", quantities(tally, np.ones((2, 3, 64)) * np.arange(3)[None, :, None])["deletion", "ratio_to_small"])
        held += found.low <= 1.0 <= found.high
    assert 0.82 <= held / 200 <= 0.96


def test_verdicts() -> None:
    assert verdict("ratio_to_small", 1.1, 9.0) == "above" and verdict("share_per_variant", 0.1, 0.9) == "below"
    assert verdict("ratio_to_small", 0.4, 2.5) == UNKNOWN and verdict("ratio_to_small", 0.6, 1.9) == "about the same" and verdict("ratio_to_small", 0.4, 1.5) == "not clear"
    assert verdict("slope_with_length", -0.6, 0.7) == UNKNOWN and verdict("slope_with_frequency", -0.9, -0.1) == "below"
    assert verdict("variants_with_50%", 10, 41) == UNKNOWN and verdict("variants_with_50%", 10, 39) == "" and verdict("share", 0.1, 0.9) == ""
    assert finding("share", np.array([0.1, np.nan])).verdict == ""
