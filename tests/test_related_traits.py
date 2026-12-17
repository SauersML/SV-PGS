"""``benchmarks.related_traits``: what the labels and the finished scores of the training people say about relatives."""
import numpy as np

from benchmarks import related_traits
from benchmarks.prior_study.related_diseases import combined, odds_per_liability


def _finished(traits: int, people: int, records: int, relatives: float, together: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Labels and ridge scores on the log odds [people, traits] of independent records; half of the people are new. Traits 0 and 1 have effects of correlation ``relatives``, and every
    even trait has ``together`` of the rest of its liability in common with the next."""
    genotypes = rng.standard_normal((2 * people, records))
    effects = rng.standard_normal((records, traits))
    effects[:, 1] = relatives * effects[:, 0] + np.sqrt(1.0 - relatives**2) * effects[:, 1]
    genetic = genotypes @ effects * np.sqrt(0.4 / records)
    common = np.repeat(rng.standard_normal((2 * people, traits // 2)), 2, axis=1)
    liability = genetic + np.sqrt(0.6) * (np.sqrt(together) * common + np.sqrt(1.0 - together) * rng.standard_normal(genetic.shape))
    share = np.where(np.arange(traits) % 2 == 0, 0.04, 0.4)
    labels = np.column_stack([values > np.quantile(values, 1.0 - part) for values, part in zip(liability.T, share)]).astype(np.float64)
    slope, curvature = odds_per_liability(share), share * (1.0 - share)
    training = genotypes[:people]
    scores = np.empty_like(genetic)
    for trait in range(traits):
        spread = 0.4 / records * slope[trait] ** 2
        kernel = spread * training @ training.T + np.eye(people) / curvature[trait]
        scores[:, trait] = spread * genotypes @ (training.T @ np.linalg.solve(kernel, (labels[:people, trait] - share[trait]) / curvature[trait]))
    return labels, scores, genetic


def test_a_relative_is_found_and_traits_of_the_same_people_are_not() -> None:
    rng, traits, people = np.random.default_rng(1), 30, 2_000
    labels, scores, genetic = _finished(traits, people, 400, 0.9, 0.8, rng)
    design = np.ones((people, 1))
    weights, chances = combined(related_traits.seen(labels[:people], scores[:people], design), traits)
    assert chances[0, 1] > 0.95
    others = ~np.eye(traits, dtype=bool)
    others[0, 1] = others[1, 0] = False
    assert chances[others].max() < 0.5
    slope = odds_per_liability(labels[:people].mean(axis=0))
    new = scores[people:] / slope

    def r2(values: np.ndarray) -> np.ndarray:
        return np.array([np.corrcoef(value, truth)[0, 1] ** 2 for value, truth in zip(values.T, genetic[people:].T)])

    alone, added = r2(new), r2(new @ weights.T)
    assert added[0] > alone[0] + 0.1
    assert np.all(added[2:] > alone[2:] - 0.01)
    # Without the correction, being ill together looks like shared effects.
    couples = np.arange(2, traits)

    def shared(corrected: bool) -> float:
        seen = related_traits.seen(labels[:people], scores[:people], design, corrected)
        return float(np.mean(seen.met[couples ^ 1, couples] / np.diag(seen.covariance)[couples ^ 1]))

    assert abs(shared(True)) < 0.05 < 0.1 < shared(False)


def test_the_covariates_part_is_fitted_beside_the_score() -> None:
    rng = np.random.default_rng(2)
    design = np.column_stack([np.ones(3_000), rng.standard_normal(3_000)])
    score = rng.standard_normal((3_000, 2))
    labels = (rng.random((3_000, 2)) < 1.0 / (1.0 + np.exp(2.0 - design[:, 1:] - score))).astype(np.float64)
    chance = related_traits.without_covariates(labels, score, design)
    assert np.abs(design.T @ (labels - chance)).max() < 1e-6
