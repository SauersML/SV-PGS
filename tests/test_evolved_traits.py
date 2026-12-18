"""What ``benchmarks/evolve.py`` and ``benchmarks/evolved_traits.py`` compute from the regions that evolved."""
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.evolved_traits import Design, People, bar_rows, reported
from benchmarks.simulate import CODES_PER_ALLELE
from benchmarks.variant_effects import Drawn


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


def test_the_bar_counts_losses_against_the_better_run_and_a_failed_fit_as_zero():
    def line(seed, method, r2, failed=None):
        return {"plan": "main", "strength": "weak", "seed": seed, "trait": "some_evolved", "method": method} | ({"failed": failed} if failed else {"scored": {"European": {"r2": r2}}})

    scores = {0: (0.50, 0.52, 0.10), 1: (0.40, 0.10, 0.44), 2: (0.30, 0.20, 0.10)}
    lines = [line(seed, method, r2) for seed, values in scores.items() for method, r2 in zip(("svpgs", "megaprs", "megaprs_rare"), values)]
    lines += [line(3, "svpgs", None, failed="ValueError"), line(3, "megaprs", 0.2), line(3, "megaprs_rare", 0.1), line(3, "ridge", 0.1), line(3, "ridge", 0.3)]
    rows = {row["against"]: row for row in bar_rows(lines)}
    better = rows["megaprs_better"]
    assert (better["traits"], better["regions"], better["losses"]) == (4, 4, 2)  # .02 behind isn't a loss, .04 is, and so is the fit that failed
    assert abs(better["difference"] - (-0.02 - 0.04 + 0.10 - 0.20) / 4) < 1e-12
    assert better["worst"] == "some 3: -0.200"
    assert rows["ridge"]["traits"] == 1 and rows["ridge"]["se"] is None
    assert abs(rows["ridge"]["difference"] + 0.2) < 1e-12  # two fits of one trait count as their mean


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
