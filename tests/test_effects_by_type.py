"""``effects_by_type``: every quantity against its definition, written out plainly on the same draws."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs.dosage_store import VARIANT_CLASS_LEGEND, record_lengths
from sv_pgs.draw_laws import SampledDraws, ThroughGenes, seed_key
from sv_pgs.effect_law import SavedLaw
from sv_pgs.effects_by_type import (
    ALL, ALL_SMALL, ALL_STRUCTURAL, COPY_NUMBER, FREQUENCY_EDGES, LEARNED, OF_REPEATS, PARTNERS, REPEAT, SHARED, SHORT_INDEL, SMALL, SNV, Fitted, Layout,
    Tally, covariances, drawn, finding, partners, quantities, taught, variant_types, without_trend,
)
from tests.oracles import normal_law

DRAWS, PEOPLE, RECORDS = 40, 300, 900


@pytest.fixture(scope="module")
def study() -> dict[str, np.ndarray]:
    """Records of six types on two chromosomes, with genotypes in LD, and draws of their effects."""
    rng = np.random.default_rng(20261216)
    classes = rng.choice([SNV, "deletion", "insertion", "duplication", REPEAT, COPY_NUMBER], size=RECORDS, p=[0.6, 0.15, 0.1, 0.05, 0.06, 0.04])
    length = np.where(classes == SNV, 1.0, np.exp(rng.uniform(0, 9, RECORDS)).round())
    walk = np.cumsum(rng.normal(size=(RECORDS, PEOPLE)), axis=0)
    codes = walk - np.vstack([np.zeros((5, PEOPLE)), walk[:-5]])
    codes -= codes.mean(axis=1, keepdims=True)
    return {
        "types": variant_types(classes, length), "chromosome": np.repeat([1, 2], RECORDS // 2), "position": np.concatenate([np.sort(rng.integers(0, 10**6, RECORDS // 2)) for _ in range(2)]),
        "frequency": rng.uniform(0.001, 0.999, RECORDS), "length": length, "codes": codes / codes.std(axis=1, keepdims=True), "unit": rng.uniform(1, 5, RECORDS),
        "law": normal_law(rng.normal(scale=0.05, size=RECORDS), np.exp(rng.uniform(-6, -2, RECORDS)), DRAWS),
    }


def layout(study: dict[str, np.ndarray]) -> Layout:
    return Layout.of(*(study[name] for name in ("types", "chromosome", "position", "frequency", "length")))


def read(study: dict[str, np.ndarray], working_bytes: int = 10**9) -> dict[tuple[str, str], np.ndarray]:
    (tally, values), = drawn([Fitted(study["law"], np.arange(RECORDS), np.ones(RECORDS), layout(study))], study["codes"].__getitem__, study["unit"], PEOPLE, working_bytes, 3)
    return quantities(tally, covariances(values))


def with_genes(study: dict[str, np.ndarray]) -> SampledDraws:
    """The law of ``study`` with a part of some effects that comes through three genes; record 17 changes two of them."""
    rng = np.random.default_rng(8)
    effects = rng.normal(scale=0.05, size=(3, DRAWS)).astype(np.float32)
    return dataclasses.replace(study["law"], genes=ThroughGenes(np.array([4, 17, 17, 350, 351, 899]), np.array([0, 0, 1, 1, 2, 2]), np.array([1.0, 0.5, 2.0, -1.0, 0.7, 1.5]), effects, effects.mean(axis=1, dtype=np.float64)))


def near(study: dict[str, np.ndarray], record: int) -> np.ndarray:
    """The partners of ``record`` by looking at every record."""
    level = np.digitize(np.minimum(study["frequency"], 1 - study["frequency"]), FREQUENCY_EDGES[1:-1], right=True)
    fits = np.flatnonzero(np.isin(study["types"], SMALL) & (level == level[record]) & (study["chromosome"] == study["chromosome"][record]))
    return fits[np.argsort(np.abs(study["position"][fits] - study["position"][record]), kind="stable")[:PARTNERS]]


def test_what_comes_through_genes_is_a_part_of_each_type_s_share(study) -> None:
    law, codes, types = with_genes(study), study["codes"], study["types"]
    of_records = np.zeros((RECORDS, DRAWS))
    for record, gene, weight in zip(law.genes.member, law.genes.gene, law.genes.weight):
        of_records[record] += weight * law.genes.effects[gene]
    np.testing.assert_allclose(law.through_genes, of_records.mean(axis=1), atol=1e-8)
    chosen = np.array([899, 17, 5, 351])
    kept = law.subset(chosen)
    np.testing.assert_allclose(kept.through_genes, law.through_genes[chosen], atol=1e-12)
    np.testing.assert_allclose(SampledDraws.from_arrays(kept.arrays()).through_genes, kept.through_genes)
    plain, found = read(study), read(study | {"law": law}, 10**8)
    whole, part = codes.T @ law.tile(0, RECORDS), {name: codes[types == name].T @ of_records[types == name] for name in np.unique(types)}

    def share(values: np.ndarray) -> np.ndarray:
        return ((values - values.mean(axis=0)) * (whole - whole.mean(axis=0))).mean(axis=0) / whole.var(axis=0)

    for name, values in part.items():
        np.testing.assert_allclose(found[name, "share_through_genes"], share(values), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(found[ALL, "share_through_genes"], share(sum(part.values())), rtol=1e-6)
    assert not any(quantity == "share_through_genes" for _group, quantity in plain)
    assert all(np.allclose(found[key], values, equal_nan=True) for key, values in plain.items())


def test_a_record_s_type_goes_by_its_class_and_length() -> None:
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


@pytest.mark.parametrize(("working_bytes", "passes"), [(10**9, 1), (10**8, 2)])
def test_models_read_together_are_what_each_is_alone(study, working_bytes: int, passes: int) -> None:
    """Two models of different records: one pass reads none of them twice, and where the memory holds only one model there are two."""
    kept, seen = np.flatnonzero(np.arange(RECORDS) % 3 > 0), []
    other = layout({name: study[name][kept] for name in ("types", "chromosome", "position", "frequency", "length")})
    models = [Fitted(study["law"], np.arange(RECORDS), np.ones(RECORDS), layout(study)), Fitted(study["law"].subset(kept), kept, np.random.default_rng(3).uniform(0.5, 2.0, kept.size), other)]

    def centred(rows: np.ndarray) -> np.ndarray:
        seen.append(rows)
        return study["codes"][rows]

    def found(asked: list[Fitted]) -> list[dict[tuple[str, str], np.ndarray]]:
        return [quantities(tally, covariances(values)) for tally, values in drawn(asked, centred, study["unit"], PEOPLE, working_bytes, 3)]

    alone = [found([model])[0] for model in models]
    seen.clear()
    together = found(models)
    assert np.array_equal(np.sort(np.concatenate(seen)), np.sort(np.concatenate([np.arange(RECORDS), kept])) if passes == 2 else np.arange(RECORDS))
    for one, both in zip(alone, together, strict=True):
        assert one.keys() == both.keys()
        for key in one:
            np.testing.assert_allclose(both[key], one[key], rtol=1e-7, atol=1e-9)
    # A model's scale turns its effects into those of a code: the same records at another scale are another model.
    assert not np.allclose(together[0][ALL, "genetic_variance"], together[1][ALL, "genetic_variance"])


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


def test_what_a_trait_taught_its_law_is_told_by_column() -> None:
    """Two starts, whose intervals count together."""
    low, high = np.array([[-1.0, -0.1, 0.0, -9.0], [-0.5, -0.3, 0.2, -9.0]]), np.array([[1.0, 0.1, 1.0, 9.0], [1.5, 0.2, 0.9, 9.0]])
    law = SavedLaw(
        starts=np.array(["few", "many"]), columns=np.array(["frequency", "SV", "SV length", "repeat"]), means=np.zeros(4), spreads=np.ones(4), level=np.zeros(1), numbers=np.zeros((2, 12)),
        matters=np.array([[0.4, 0.1, 1.0, 0.5], [0.6, 0.3, 0.8, 0.5]]), factors=np.stack([(low + high) / 2.0, low, high], axis=2), prior=np.array([[0.0, -2.5, 2.5]] * 4), by_round=np.zeros((2, 5, 12)),
    )
    said = taught(law)
    assert set(said) == set(law.columns.tolist()) and set(LEARNED.values()) | set(OF_REPEATS.values()) == set(said)
    for column, expected in (("frequency", (0.5, 0.5)), ("SV", (0.1, 0.2)), ("SV length", (0.2, 0.9)), ("repeat", (3.6, 0.5))):
        np.testing.assert_allclose(said[column], (-2.5, 2.5, *expected))
    assert set(SHARED) == set(said)
    # In the report's units: a ratio, the published slope and what comes on top of it, and a slope per factor of 10.
    ends = {column: shared.in_unit(np.array([-2.5, 2.5])) for column, shared in SHARED.items()}
    for column, expected in (("SV", (0.0820850, 12.1824940)), ("repeat", (0.0820850, 12.1824940)), ("frequency", (-3.0, 2.0)), ("SV length", (-5.7564627, 5.7564627))):
        np.testing.assert_allclose(ends[column], expected, rtol=1e-6)
    assert "SVs to have 0.082 to 12 times the effect variance of SNVs" in SHARED["SV"].expected(*ends["SV"]) and "a slope of -3 to 2 (95%)" in SHARED["frequency"].expected(*ends["frequency"])
    assert LEARNED["ratio_to_small"] == "SV" and OF_REPEATS["ratio_to_small"] == "repeat"
    np.testing.assert_allclose(taught(dataclasses.replace(law, columns=np.array(["frequency", "repeat", "SV length", "repeat"])))["repeat"], (-2.5, 2.5, 0.1, 0.2))
    assert taught(SavedLaw.none()) == {} == taught(None)


def test_a_lopsided_share_is_estimated_by_its_mean_and_a_ratio_by_its_median() -> None:
    lopsided = np.array([0.0] * 9 + [1.0])
    assert np.isclose(finding("share", lopsided).estimate, 0.1) and finding("ratio_to_small", lopsided).estimate == 0.0


def test_the_summary_says_that_badly_typed_svs_show_too_little():
    from sv_pgs.results import _said_of_types

    row = lambda kind, share: ("height", "", kind, 10, "share", share)  # noqa: E731
    small = [row(ALL, 1.0), row(SNV, 1.0)]
    assert not any("typed with errors" in line for line in _said_of_types(small))
    assert sum("typed with errors" in line for line in _said_of_types([*small, row("deletion", 0.1), row(ALL_STRUCTURAL, 0.1)])) == 1
