"""The judge's ceiling against integration over a grid, and its ridge against the one of ``methods``."""
import csv
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import log_ndtr, logsumexp

from benchmarks import methods, yes_no_judge


@pytest.mark.parametrize(("link", "copy"), [("probit", False), ("logistic", False), ("probit", True)])
def test_the_ceiling_is_the_integral(link, copy):
    """A common record, and a rare one that goes along with it or a near copy with another unit, with few cases and an unknown constant."""
    rng, people = np.random.default_rng(5), 300
    first = rng.binomial(2, 0.3, people)
    second = np.zeros(people, dtype=int)
    second[rng.choice(np.flatnonzero(first), 12, replace=False)] = 1
    if copy:
        second = np.where(rng.random(people) < 0.06, 1, np.minimum(first, 1))
    values = (-1.5 + 0.15 * first + 0.9 * second + rng.standard_normal(people) > 0).astype(float)
    shares, variances = np.array([[0.6, 0.3, 0.1], [0.5, 0.1, 0.4]]), np.array([0.0, 0.03, 0.8])
    grid, constants = np.linspace(-4, 4, 161), np.linspace(-5, 0, 126)
    cells, counts = np.unique(np.column_stack([values, first, second]), axis=0, return_counts=True)
    logs, height = np.zeros((grid.size, grid.size, constants.size)), log_ndtr if link == "probit" else lambda x: -np.logaddexp(0, -x)
    for (value, one, two), count in zip(cells, counts, strict=True):
        logs += count * height((2 * value - 1) * (grid[:, None, None] * one + grid[None, :, None] * two + constants))
    logs, zero, step = logsumexp(logs, axis=2), np.argmin(np.abs(grid)), grid[1] - grid[0]

    def prior(record: int, part: int) -> np.ndarray:
        """The weights on the grid of one part of a record's law."""
        if part == 0:
            return np.where(np.arange(grid.size) == zero, np.log(shares[record, 0]), -np.inf)
        return np.log(shares[record, part] * step) - 0.5 * np.log(2 * np.pi * variances[part]) - 0.5 * grid**2 / variances[part]

    weight = logsumexp([logs + prior(0, one)[:, None] + prior(1, two) for one, two in product(range(3), repeat=2)], axis=0)
    weight = np.exp(weight - logsumexp(weight))
    exact = np.array([weight.sum(axis=1) @ grid, weight.sum(axis=0) @ grid])
    square = np.array([weight.sum(axis=1) @ grid**2, weight.sum(axis=0) @ grid**2]) - exact**2
    codes = np.stack([first, second]).astype(np.uint8) * np.uint8(127)
    law = SimpleNamespace(share=shares, kind=np.arange(2), variance=variances, scale=np.ones(2))
    ceiling = yes_no_judge.Ceiling(codes, codes.astype(np.float32) / 127, np.zeros((people, 0)), values, law, 1.0, 4, link)
    assert np.diff(ceiling.begins).tolist() == [0, 0 if copy else 12]
    means, draws, chains = ceiling.posterior(4, 400, 1_000, 30_000, 1, lambda means: 0.0, 2)
    print(exact, means.mean(axis=0), means.std(axis=0) / 2, square, draws.var(axis=0), chains)
    assert (chains["accepted"]["moves"] > 0.02) == copy
    np.testing.assert_allclose(means.mean(axis=0), exact, atol=0.012)
    np.testing.assert_allclose(draws.var(axis=0), square, rtol=0.1)


def test_the_ridge_is_that_of_the_other_methods():
    rng, people, count = np.random.default_rng(6), 600, 800  # with fewer people than records ``methods`` has a solver of its own
    codes = (rng.binomial(2, rng.uniform(0.05, 0.5, (count, 1)), (count, people)) * 127).astype(np.uint8)
    dosages, covariates = codes.astype(np.float32) / 127, rng.standard_normal((people, 2))
    values = (0.06 * rng.standard_normal(count) @ dosages + 0.4 * covariates[:, 0] + rng.logistic(size=people) > 2.0).astype(float)
    _, effects, _ = methods.logistic_ridge(codes, covariates, values)
    found, variance, _ = yes_no_judge.ridge(dosages, covariates, values, 1e-6, 0.05)
    print(variance, np.corrcoef(found, effects)[0, 1], found @ effects / (effects @ effects))
    assert np.corrcoef(found, effects)[0, 1] > 0.999 and abs(found @ effects / (effects @ effects) - 1) < 0.1  # each finds the variance's logarithm to 0.05


def test_two_methods_are_compared_with_and_without_the_traits_that_have_no_score(tmp_path):
    names = list(yes_no_judge.TRAITS)
    unfinished = [name for name, (_kind, share, _heritability) in yes_no_judge.TRAITS.items() if share == 0.01][:2]
    rows = [(name, "new", 0.5 + 0.001 * at, 1.1, 1.5) for at, name in enumerate(names)] + [(name, "old", *((0.0, "") if name in unfinished else (0.4 + 0.001 * at, 0.9)), "") for at, name in enumerate(names)]
    (tmp_path / "traits.tsv").write_text("\n".join("\t".join(map(str, row)) for row in [("trait", "score", "r2", "slope", "expects"), *rows]) + "\n")
    yes_no_judge.compare(tmp_path, ["new"], "old")
    with (tmp_path / "compare.tsv").open() as handle:
        found = {(row["counted"], row["cases"]): row for row in csv.DictReader(handle, delimiter="\t")}
    assert len(found) == 10
    assert int(found["all", "0.01"]["traits"]) == 10 and int(found["with a score", "0.01"]["traits"]) == 8
    assert float(found["all", "0.01"]["difference"]) > 0.17
    assert float(found["with a score", "0.01"]["difference"]) == 0.1 and float(found["with a score", "above .001"]["difference"]) == 0.1
    assert int(found["with a score", "above .001"]["traits"]) == 28 and float(found["all", "0.2"]["difference"]) == 0.1
    # The first twelve alone: each kind once at each share above .1 %.
    yes_no_judge.compare(tmp_path, ["new"], "old", yes_no_judge.TWELVE)
    with (tmp_path / "compare.tsv").open() as handle:
        assert {(row["counted"], row["cases"]): int(row["traits"]) for row in csv.DictReader(handle, delimiter="\t") if row["counted"] == "all"} == {("all", "0.2"): 4, ("all", "0.05"): 4, ("all", "0.01"): 4, ("all", "above .001"): 12}
    assert sorted(yes_no_judge.TRAITS[name][:2] for name in yes_no_judge.TWELVE) == sorted((kind, share) for kind in yes_no_judge.KINDS for share in yes_no_judge.SHARES[:3])


def test_an_interval_without_a_variance_is_missing_and_not_missed():
    truth, score = np.array([0.0, 0.0, 0.0, 3.0]), np.zeros(4)
    assert yes_no_judge.share_inside(truth, score, np.ones(4)) == 0.75
    assert yes_no_judge.share_inside(truth, score, np.full(4, np.nan)) is None
    assert yes_no_judge.share_inside(truth, score, np.array([1.0, 1.0, np.nan, 1.0])) is None
