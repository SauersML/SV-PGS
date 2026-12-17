"""What ``benchmarks/evolve.py`` and ``benchmarks/evolved_traits.py`` compute from the regions that evolved."""
from itertools import product

import numpy as np
import pytest

from benchmarks.evolve import GROUPS, power_of, shape
from benchmarks.evolved_traits import FREQUENCY_BINS, Design, People, bar_rows, by_type, law_of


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


def test_the_shape_is_flat_where_effects_do_not_depend_on_the_frequency():
    rng = np.random.default_rng(3)
    regions = []
    for _ in range(6):
        copies = np.zeros((40_000, len(GROUPS)), dtype=int)
        copies[:, GROUPS.index("European")] = np.exp(rng.uniform(np.log(60), np.log(35_000), 40_000)).astype(int)
        regions.append({"copies": copies, "kind": np.zeros(40_000, dtype=int), "some": rng.standard_normal(40_000)})
    (power, _), *classes = shape(regions, "some", structural=False)
    assert abs(power) < 0.03
    assert all(abs(value - 1) < max(5 * error, 0.05) for value, error in classes)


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
