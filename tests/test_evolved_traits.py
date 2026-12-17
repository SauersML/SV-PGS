"""What ``benchmarks/evolve.py`` and ``benchmarks/evolved_traits.py`` compute from the regions that evolved."""
import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.evolve import GROUPS, SAMPLE, power_of, shape
from benchmarks.evolved_traits import FREQUENCY_BINS, Design, People, Relation, bar_rows, by_type, finished, interval_rows, law_of, relation_of, reported, with_svs
from benchmarks.simulate import CODES_PER_ALLELE
from benchmarks.variant_effects import Drawn


def test_power_of_finds_the_power_of_the_effects_it_was_given():
    rng = np.random.default_rng(0)
    frequency = np.exp(rng.uniform(np.log(0.001), np.log(0.5), 200_000))
    acts = rng.random(frequency.size) < 0.1
    effects = acts * rng.standard_normal(frequency.size) * (2 * frequency * (1 - frequency)) ** -0.3
    assert power_of(effects, frequency) == pytest.approx(-0.6, abs=0.03)


def test_law_of_finds_the_share_and_the_variances_of_a_mixture():
    rng = np.random.default_rng(1)
    nodes = np.array([-4.0, 0.0])
    effects = np.where(rng.random(100_000) < 0.2, np.exp(nodes / 2)[rng.integers(0, 2, 100_000)] * rng.standard_normal(100_000), 0.0)
    np.testing.assert_allclose(law_of(effects, nodes), [0.8, 0.1, 0.1], atol=0.01)


def test_the_sampler_agrees_with_every_configuration_summed():
    rng = np.random.default_rng(2)
    people, first = 400, rng.integers(0, 3, 400)
    genotypes = np.stack([first, np.where(rng.random(people) < 0.8, first, rng.integers(0, 3, people)), rng.integers(0, 3, people)]).astype(np.uint8)
    group = People(genotypes, {}, {}, {}, {}, np.zeros(people), people, rng.standard_normal((people, 2)), {})
    design = Design.of(group)
    outcome = 0.15 * genotypes[0] + rng.standard_normal(people)
    weights, variances = np.array([[0.6, 0.3, 0.1], [0.8, 0.1, 0.1], [0.5, 0.25, 0.25]]), np.array([0.01, 0.09])
    pull, whole, mean = design.dosages.astype(float) @ outcome, 0.0, np.zeros(3)
    for picked in product(range(3), repeat=3):
        acting = np.flatnonzero(picked)
        chance = np.prod(weights[np.arange(3), picked])
        effects = np.zeros(3)
        if acting.size:
            prior = np.diag(variances[np.array(picked)[acting] - 1])
            gram = design.gram[np.ix_(acting, acting)]
            effects[acting] = np.linalg.solve(gram + np.linalg.inv(prior), pull[acting])
            chance *= np.exp(0.5 * pull[acting] @ effects[acting]) / np.sqrt(np.linalg.det(np.eye(acting.size) + gram @ prior))
        whole, mean = whole + chance, mean + chance * effects
    found = np.mean([design.posterior(outcome, 1.0, weights, variances, seed)[0] for seed in range(4)], axis=0)
    np.testing.assert_allclose(found, mean / whole, atol=0.004)


def test_squared_effects_are_added_up_by_type_and_frequency():
    records = {"kind": np.array([0, 0, 2, 4]), "frequency": np.array([0.4, 0.6, 0.002, 0.05])}
    people = People(np.zeros((4, 1), dtype=np.uint8), records, {"trait": np.array([1.0, 2.0, 3.0, 4.0])}, {}, {}, np.zeros(1), 1, np.zeros((1, 2)), {})
    found = by_type(people, "trait", {"mean": np.zeros(4), "square": np.ones(4)})
    bins = len(FREQUENCY_BINS) + 1
    assert set(found) == {"records", "true", "square", "true_variance", "square_variance"}
    assert (found["records"][bins - 1], found["true"][bins - 1], found["true_variance"][bins - 1]) == (2, 5, pytest.approx(5 * 0.48))
    assert (found["true"][bins], found["square"][2 * bins + 3], sum(found["records"])) == (9, 1, 4)


def test_the_shape_tells_a_flat_relation_from_a_bent_one():
    # The small variants' effects don't depend on the frequency; the variance of the structural ones' falls as 1 / (1 + h / .05).
    rng = np.random.default_rng(3)
    regions = []
    for _ in range(8):
        copies, kind = np.zeros((60_000, len(GROUPS)), dtype=int), np.repeat([0, 4], 30_000)
        copies[:, GROUPS.index("European")] = np.exp(rng.uniform(np.log(60), np.log(35_000), kind.size)).astype(int)
        frequency = copies[:, GROUPS.index("European")] / (2 * SAMPLE["European"])
        bent = 1 / np.sqrt(1 + 2 * frequency * (1 - frequency) / 0.05)
        regions.append({"copies": copies, "kind": kind, "some": rng.standard_normal(kind.size) * np.where(kind == 4, bent, 1.0)})
    found = {(kind, measure): (value, error) for kind, measure, value, error in shape(regions, ("some",))}
    assert abs(found["small", "power"][0]) < 0.03 and abs(found["small", "square"][0]) < 0.02
    assert all(abs(value - 1) < 0.08 for (kind, measure), (value, _) in found.items() if kind == "small" and measure.startswith("variance"))
    assert found["SVs", "square"][0] < -5 * found["SVs", "square"][1]
    assert found["SVs", "bend"][0] == pytest.approx(0.05, rel=0.2)
    assert found["SVs", "gain"][0] > 50
    assert found["SVs", "exponent"][0] == pytest.approx(1, rel=0.2) and found["SVs", "turn"][0] == pytest.approx(0.05, rel=0.5)
    assert found["SVs less small", "power"][0] == pytest.approx(found["SVs", "power"][0] - found["small", "power"][0])
    assert sum(value for (kind, measure), (value, _) in found.items() if kind == "SVs" and measure.startswith("causal")) == 240_000


def test_the_bar_counts_losses_against_the_better_run_and_a_failed_fit_as_zero():
    def line(seed, method, r2, failed=None):
        return {"plan": "main", "strength": "weak", "seed": seed, "trait": "some_evolved", "method": method} | ({"failed": failed} if failed else {"scored": {"European": {"r2": r2}}})

    scores = {0: (0.50, 0.52, 0.10), 1: (0.40, 0.10, 0.44), 2: (0.30, 0.20, 0.10)}
    lines = [line(seed, method, r2) for seed, values in scores.items() for method, r2 in zip(("svpgs", "megaprs", "megaprs_rare"), values)]
    lines += [line(3, "svpgs", None, failed="ValueError"), line(3, "megaprs", 0.2), line(3, "megaprs_rare", 0.1), line(3, "ridge", 0.1)]
    rows = {row["against"]: row for row in bar_rows(lines)}
    better = rows["megaprs_better"]
    assert (better["traits"], better["regions"], better["losses"]) == (4, 4, 2)  # .02 behind isn't a loss, .04 is, and so is the fit that failed
    assert abs(better["difference"] - (-0.02 - 0.04 + 0.10 - 0.20) / 4) < 1e-12
    assert better["worst"] == "some 3: -0.200"
    assert rows["ridge"]["traits"] == 1 and rows["ridge"]["se"] is None


def test_the_report_is_judged_on_the_records_and_people_of_the_fit():
    rng = np.random.default_rng(6)
    training, kind = 400, np.array([0, 0, 0, 0, 2, 4])
    genotypes = rng.binomial(2, 0.3, (kind.size, 500)).astype(np.uint8)
    records = {
        "kind": kind, "frequency": genotypes[:, :training].mean(axis=1) / 2, "sv_length": np.array([1, 1, 1, 1, 3, 900]), "chromosome": np.ones(kind.size, dtype=np.int64),
        "position": np.arange(1, kind.size + 1),
    }
    people = People(genotypes, records, {}, {}, {}, np.zeros(500), training, np.zeros((500, 2)), {})
    effects, fitted = np.array([0.5, 0.0, 9.0, 0.2, 0.3, -0.4]), np.array([0, 1, 3, 4, 5])  # the third record wasn't fitted, so its effect isn't in the truth
    scales = CODES_PER_ALLELE * genotypes[fitted, :training].std(axis=1)
    law = Drawn((effects[fitted] * scales / CODES_PER_ALLELE)[:, None] * np.array([0.9, 1.0, 1.1]))
    found = reported(people, effects, SimpleNamespace(store_rows=fitted, signed_scales=scales, posterior_draws=law))
    whole = effects[fitted] @ genotypes[fitted, :training]
    part = effects[5] * genotypes[5, :training]
    assert found["all variance"][-1] == pytest.approx(whole.var(), rel=1e-4) and found["all variance"][1] == pytest.approx(whole.var(), rel=1e-3)
    assert found["deletion share"][1] == pytest.approx(np.cov(part, whole, bias=True)[0, 1] / whole.var(), rel=1e-3) == found["deletion share"][-1]
    assert found["short_indel apart"][-1] == pytest.approx(0.09 * 2 * records["frequency"][4] * (1 - records["frequency"][4]), rel=1e-4)
    assert found["all variance"][0] == pytest.approx(0.81 * whole.var(), rel=1e-3) and found["all variance"][2] == pytest.approx(1.21 * whole.var(), rel=1e-3)


def test_intervals_are_counted_where_something_acts():
    def line(seed, values, trait="few_evolved"):
        return {"strength": "weak", "seed": seed, "trait": trait, "method": "svpgs", "by_type": {"prior": [1.0, seed], "square": [1.0, 0.0]}, "report": values and {"deletion share": values}}

    lines = [line(0, [0.1, 0.2, 0.3, 0.25, 0.25]), line(0, [0.1, 0.2, 0.3, 0.2, 0.4], "some_evolved"), line(1, [0.1, 0.2, 0.3, 0.2, 0.05]), line(2, [0.0, 0.1, 0.2, 0.1, 0.0]), line(3, None)]
    every_row = list(interval_rows(lines))
    assert {(row["prior"], row["traits"]) for row in every_row if row["traits_of"] == "all"} == {("learned", 3), ("learned, one width", 2), ("learned, several widths", 1)}
    rows = {row["traits_of"]: row for row in every_row if row["prior"] == "learned"}
    every = rows["all"]
    assert (every["traits"], every["regions"], every["prior"]) == (3, 2, "learned")
    assert (every["held"], every["truth_above"], every["truth_below"]) == (pytest.approx(1 / 3),) * 3
    assert (every["estimate_over_truth"], every["average_over_truth"]) == (pytest.approx(0.6 / 0.7), pytest.approx(0.65 / 0.7))
    assert rows["some_evolved"]["held"] == 0 and rows["some_evolved"]["held_se"] is None


def test_fits_of_earlier_runs_are_found_by_plan_and_region(tmp_path):
    lines = [("main", "weak_1", "some_evolved", "svpgs"), ("main", "weak_2", "some_evolved", "ridge"), ("small", "weak_1", "some_evolved", "given")]
    path = tmp_path / "fits.jsonl"
    path.write_text("".join(json.dumps(dict(zip(("plan", "region", "trait", "method"), line))) + "\n" for line in lines))
    assert finished([path], "main", "weak_1") == {("some_evolved", "svpgs")}
    assert finished([], "main", "weak_1") == set()


def test_the_relation_of_drawn_effects_is_the_one_they_were_drawn_from(tmp_path):
    rng = np.random.default_rng(5)
    for seed in range(3):
        (tmp_path / f"weak_{seed}").mkdir()
        kind = np.repeat([0, 4], [40_000, 8_000])
        copies = np.tile(rng.integers(3_000, 35_000, kind.size)[:, None], (1, len(GROUPS)))
        np.savez(tmp_path / f"weak_{seed}" / "sites.npz", kind=kind, copies=copies, some=np.zeros(kind.size))
    relation = Relation.of(sorted(tmp_path.iterdir()), *relation_of("drawn", True))
    rows = relation.at({"kind": np.array([0, 4]), "frequency": np.array([0.3, 0.3])})
    acting, variance = 1 - relation.weights[rows, 0], relation.weights[rows, 1:] @ relation.variances(1.0)
    np.testing.assert_allclose(acting, [0.01, 0.1], rtol=0.1)
    np.testing.assert_allclose(variance, [0.01 * 0.42**-0.38, 0.1 * 10 * 0.42**-0.38], rtol=0.2)


def test_dealt_out_effects_follow_the_relation_without_frequency():
    assert relation_of("few_shuffled", True) == relation_of("few_evolved", False) == ("few", False)
    assert relation_of("few_evolved", True) == ("few", True)


def test_svs_get_the_law_of_the_other_records() -> None:
    spread = np.concatenate([np.full(300, 0.01), np.full(300, 0.4), [0.01, 0.4, 0.0, 0.2]])
    structural, kind, variance = np.arange(604) >= 600, np.zeros(604, dtype=np.int64), np.array([0.0, 2.0])
    kind[:600:2] = 1  # half of the small variants at either frequency act more often
    kind[5], scale = 0, np.where(structural, 0.0, np.where(spread < 0.1, 3.0, 1.0))
    scale[5] = 0.0  # not in the fit
    share, kinds, scales = with_svs(np.array([[0.9, 0.1], [0.5, 0.5]]), kind, variance, scale, structural, spread)
    expected = (share @ variance)[kinds] * scales
    inside = np.delete(np.arange(600), 5)
    np.testing.assert_array_equal(kinds[inside], kind[inside])
    np.testing.assert_array_equal(scales[:600], scale[:600])
    np.testing.assert_allclose(share.sum(axis=1), 1.0)
    assert expected[600] == pytest.approx(expected[inside[inside < 300]].mean())
    assert expected[601] == pytest.approx(expected[300:600].mean())
    assert expected[602] == 0.0 and expected[603] == pytest.approx(expected[601])
