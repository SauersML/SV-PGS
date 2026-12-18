"""``effects_by_type``: every quantity against its definition, written out plainly on the same draws."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs.dosage_store import VARIANT_CLASS_LEGEND, record_lengths
from sv_pgs.draw_laws import ProductMixtureDraws, SampledDraws, seed_key
from sv_pgs.effect_law import SavedLaw
from sv_pgs.effects_by_type import (
    ALL, ALL_SMALL, ALL_STRUCTURAL, COPY_NUMBER, FREQUENCY_EDGES, HELD, PARTNERS, REPEAT, SHORT_INDEL, SIZES, SMALL, SNV, UNKNOWN, Finding, Layout, Tally, covariances, drawn, finding,
    partners, quantities, taught, undetermined, variant_types, verdict, without_trend,
)
from tests.oracles import draws_of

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
        log_variance_grid=np.array([-8.0, -5.0, -2.0]), shift=rng.normal(scale=20, size=(2, RECORDS)), omega=np.full((2, RECORDS), 300.0), weights=np.array([[0.7, 0.2], [0.3, 0.8]]), place=np.arange(RECORDS) * 2 // RECORDS,
        key=seed_key(5), draw_count=DRAWS,
    )
    return {
        "types": variant_types(classes, length), "chromosome": np.repeat([1, 2], RECORDS // 2), "position": np.concatenate([np.sort(rng.integers(0, 10**6, RECORDS // 2)) for _ in range(2)]),
        "frequency": rng.uniform(0.001, 0.999, RECORDS), "length": length, "codes": codes / codes.std(axis=1, keepdims=True), "unit": rng.uniform(1, 5, RECORDS),
        "law": draws_of(law),
    }


def layout(study: dict[str, np.ndarray]) -> Layout:
    return Layout.of(*(study[name] for name in ("types", "chromosome", "position", "frequency", "length")))


def read(study: dict[str, np.ndarray], working_bytes: int = 10**9) -> dict[tuple[str, str], np.ndarray]:
    tally, values = drawn(study["law"], study["unit"], layout(study), lambda start, stop: study["codes"][start:stop], PEOPLE, working_bytes, 3)
    return quantities(tally, covariances(values))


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
    np.testing.assert_array_equal(record_lengths(table), [np.nan, np.nan, 4, 600, 3_000])  # where the store doesn't know, a symbolic allele's name doesn't either


def test_partners_are_the_nearest_small_variants_of_the_same_frequency(study) -> None:
    level = np.digitize(np.minimum(study["frequency"], 1 - study["frequency"]), FREQUENCY_EDGES[1:-1], right=True)
    small = np.isin(study["types"], SMALL)
    found = dict(partners(study["chromosome"], study["position"], level, small, ~small))
    for record in np.flatnonzero(~small):
        expected = np.abs(study["position"][near(study, record)] - study["position"][record])
        assert record not in found if expected.size == 0 else np.array_equal(np.sort(np.abs(study["position"][found[record]] - study["position"][record])), expected)


def test_shares_are_covariances_and_add_up_to_one(study) -> None:
    law, codes = study["law"], study["codes"]
    found = read(study)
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
    np.testing.assert_allclose(found[ALL_SMALL, "share"], sum(found[name, "share"] for name in SMALL), rtol=1e-9)
    small = sum(found[name, "share"] for name in (*SMALL, REPEAT))
    np.testing.assert_allclose(found[ALL_STRUCTURAL, "share"], 1.0 - small, rtol=1e-9)


def test_ratio_and_slopes_by_their_definitions(study) -> None:
    law, types = study["law"], study["types"]
    found = read(study)
    square, weights = (law.tile(0, RECORDS) * study["unit"][:, None]) ** 2, law.random_weights(0, RECORDS)
    members = [record for record in np.flatnonzero(types == "deletion") if near(study, record).size]
    own = (square * weights)[members].sum(axis=0) / weights[members].sum(axis=0)
    beside = sum((square * weights)[near(study, record)].mean(axis=0) for record in members) / sum(weights[near(study, record)].mean(axis=0) for record in members)
    np.testing.assert_allclose(found["deletion", "ratio_to_small"], own / beside, rtol=1e-9)
    variance = law.tile(0, RECORDS) ** 2 * weights
    own = variance[members].sum(axis=0) / weights[members].sum(axis=0)
    beside = sum(variance[near(study, record)].mean(axis=0) for record in members) / sum(weights[near(study, record)].mean(axis=0) for record in members)
    np.testing.assert_allclose(found["deletion", "variance_beyond_small"], (own - beside) * np.sum(types == "deletion"), rtol=1e-9)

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
        flat = np.array(held) * np.exp(np.array(y) - found[SNV, "slope_with_frequency"][draw] * np.array(x))
        assert np.average(x, weights=flat) == pytest.approx(np.average(x, weights=held), abs=1e-9)


def test_a_slope_is_exact_for_a_power_and_has_a_value_where_a_bin_is_empty() -> None:
    x, held = np.array([-3.0, -1.0, 0.5, 2.0]), np.array([4.0, 1.0, 6.0, 5.0])
    x = x - np.average(x, weights=held)
    for power in (-1.3, 0.0, 0.7):
        assert without_trend(held * np.exp(power * x), x) == pytest.approx(power, abs=1e-9)
    assert np.isfinite(without_trend(held * np.exp(-x) * [1, 0, 1, 1], x))
    assert without_trend(held * [0, 0, 0, 1], x) == np.inf and without_trend(held * [1, 0, 0, 0], x) == -np.inf and np.isnan(without_trend(0 * held, x))


def test_the_slopes_interval_holds_the_luck_of_the_draw() -> None:
    """Three effects in a hundred, known exactly, with variance (2p(1 - p))^-.4: nine intervals in ten hold the power."""
    rng, records, draws, held = np.random.default_rng(8), 1_000, 64, 0
    for _repeat in range(200):
        frequency = np.exp(rng.uniform(np.log(0.002), np.log(0.5), records))
        mixed = 2 * frequency * (1 - frequency)
        plan = Layout.of(np.full(records, SNV), np.ones(records, dtype=np.int64), np.arange(records), frequency, np.ones(records))
        square = np.where(rng.random(records) < 0.03, rng.standard_normal(records) ** 2 * mixed**-0.4, 0.0)
        tally = Tally(plan, draws)
        tally.add(0, np.repeat((square * mixed)[:, None], draws, axis=1), np.repeat(square[:, None], draws, axis=1), rng.exponential(size=(records, draws)))
        found = finding("slope_with_frequency", tally.slope("frequency", [0]))
        held += found.low <= -0.4 <= found.high
    assert 0.8 <= held / 200 <= 0.96


def test_the_fewest_variants_and_those_above_a_size(study) -> None:
    law, types = study["law"], study["types"]
    found = read(study)
    effects = law.tile(0, RECORDS)
    for name in (SNV, "deletion", REPEAT):
        members = types == name
        for part in HELD:
            ordered = np.sort(effects[members] ** 2, axis=0)[::-1]
            expected = np.argmax(np.cumsum(ordered, axis=0) >= part * ordered.sum(axis=0), axis=0) + 1
            assert np.abs(found[name, f"variants_with_{part:.0%}"] - expected).max() <= 1  # variants within 2% count as equal
        variance = effects[members] ** 2
        np.testing.assert_allclose(found[name, "effective_variants"], 3 * variance.sum(axis=0) ** 2 / (variance**2).sum(axis=0), rtol=1e-3)
        for size in SIZES:
            np.testing.assert_allclose(found[name, f"above_{size:g}"], (np.abs(effects[members] * study["unit"][members, None]) > size).mean(axis=0), atol=5 / members.sum())


def test_the_tiles_change_nothing(study) -> None:
    whole, tiled = (read(study, size) for size in (10**9, 400_000))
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
        law = SampledDraws(effects=np.zeros((records, 64), dtype=np.float32), **{name: np.zeros(records) for name in ("mean", "variance", "positive", "prior_variance")}, key=seed_key(repeat))
        square = np.repeat(rng.normal(size=(records, 1)) ** 2, 64, axis=1)
        tally = Tally(plan, 64)
        tally.add(0, square, square, law.random_weights(0, records))
        found = finding("ratio_to_small", quantities(tally, np.ones((2, 2, 64)))["deletion", "ratio_to_small"])
        held += found.low <= 1.0 <= found.high
    assert 0.82 <= held / 200 <= 0.96


def test_verdicts() -> None:
    assert verdict("ratio_to_small", 1.1, 9.0) == "above" and verdict("share_per_variant", 0.1, 0.9) == "below"
    assert verdict("ratio_to_small", 0.4, 2.5) == UNKNOWN and verdict("ratio_to_small", 0.6, 1.9) == "about the same" and verdict("ratio_to_small", 0.4, 1.5) == "not clear"
    assert verdict("slope_with_length", -0.6, 0.7) == UNKNOWN and verdict("slope_with_frequency", -0.9, -0.1) == "below"
    assert [verdict("variance_beyond_small", *ends) for ends in ((0.1, 0.2), (-0.2, -0.1), (-0.1, 0.2))] == ["above", "below", "not clear"]
    assert [undetermined(Finding(1.0, *ends, "")) for ends in ((0.02, 9105.0), (0.0, 1.0), (np.nan, np.nan), (0.6, 21.0))] == [True, True, True, False]
    assert verdict("variants_with_50%", 10, 41) == UNKNOWN and verdict("variants_with_50%", 10, 39) == "" and verdict("share", 0.1, 0.9) == ""
    assert finding("share", np.array([0.1, np.nan])).verdict == ""


def test_what_a_trait_taught_its_law_is_told_by_column() -> None:
    """Two starts, whose intervals count together; the columns in another order than the quantities, and one that no quantity stands for."""
    low, high = np.array([[-1.0, -0.1, 0.0, -9.0], [-0.5, -0.3, 0.2, -9.0]]), np.array([[1.0, 0.1, 1.0, 9.0], [1.5, 0.2, 0.9, 9.0]])
    law = SavedLaw(
        starts=np.array(["few", "many"]), columns=np.array(["frequency", "SV", "SV length", "coding"]), means=np.zeros(4), spreads=np.ones(4), level=np.zeros(1), numbers=np.zeros((2, 12)),
        matters=np.array([[0.4, 0.1, 1.0, 0.5], [0.6, 0.3, 0.8, 0.5]]), factors=np.stack([(low + high) / 2.0, low, high], axis=2), prior=np.array([[0.0, -2.5, 2.5]] * 4), by_round=np.zeros((2, 5, 12)),
    )
    said = taught(law)
    assert set(said) == {"slope_with_frequency", "slope_with_length", "ratio_to_small"}
    for quantity, expected in (("slope_with_frequency", (0.5, 0.5)), ("ratio_to_small", (0.1, 0.2)), ("slope_with_length", (0.2, 0.9))):
        np.testing.assert_allclose(said[quantity], expected)
    assert taught(SavedLaw.none()) == {} == taught(None)


def test_a_lopsided_share_is_estimated_by_its_mean_and_a_ratio_by_its_median() -> None:
    lopsided = np.array([0.0] * 9 + [1.0])
    assert np.isclose(finding("share", lopsided).estimate, 0.1) and finding("ratio_to_small", lopsided).estimate == 0.0
