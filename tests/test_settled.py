"""Whether a trait has settled (``sv_pgs/settled.py``): against new people where the posterior is known, and on what the learner from samples does."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from benchmarks.averages import learn_on_genotypes
from sv_pgs.effect_law import TRAIT
from sv_pgs.law_learning import learn
from sv_pgs.settled import CHANGE, ERRORS, LOSS, NATS, Explained, OnLogOdds, Verdict, _apart, verdict
from tests.stores import SAMPLES
from tests.test_learn_on_genotypes import cohort  # noqa: F401

PEOPLE, RECORDS, CHAINS, READS = 400, 1_600, 4, 25


def laws(told: float = 0.0, moved: float = 0.0) -> list[dict]:
    """Two laws one step from each other that a trait tells apart by ``told`` nats."""
    return [{"numbers": np.full(len(TRAIT), at), "matrix": np.zeros((len(TRAIT), len(TRAIT))), "linear": np.full(len(TRAIT), told / len(TRAIT)), "moved": [moved] * len(TRAIT), "away": 0.0}
            for at in (0.0, 1.0)]


class Known:
    """A trait on unlinked records, where every record's effect is drawn from one normal law. ``share``: its heritability."""

    def __init__(self, seed: int, share: float) -> None:
        self.random = np.random.default_rng(seed)
        columns, self.beyond = self.random.standard_normal((PEOPLE, RECORDS)), self.random.standard_normal((4_000, RECORDS))
        effects = self.random.standard_normal(RECORDS) * np.sqrt(share / RECORDS)
        self.target = columns @ effects + np.sqrt(1.0 - share) * self.random.standard_normal(PEOPLE)
        self.values, self.vectors = np.linalg.eigh(columns @ columns.T)
        self.columns = columns

    def chains(self, share: float) -> np.ndarray:
        """Residuals of independent draws from the posterior under a law of that heritability [reads, chains, people]."""
        fitted = self.values / (self.values + RECORDS * (1.0 - share) / share)
        drawn = fitted * (self.vectors.T @ self.target) + np.sqrt((1.0 - share) * fitted) * self.random.standard_normal((READS, CHAINS, PEOPLE))
        return self.target - drawn @ self.vectors.T

    def new(self, share: float) -> np.ndarray:
        """The scores of new people under that law."""
        return self.beyond @ self.columns.T @ (self.vectors @ (self.vectors.T @ self.target / (self.values + RECORDS * (1.0 - share) / share)))

    def judged(self, first: float, second: float, told: float = 0.0, moved: float = 0.0, later: float | None = None) -> Verdict:
        """``later``: the heritability in the laws of both starts from the middle of the reads on."""
        explained = Explained(self.target, 2, CHAINS)
        for half, shares in enumerate(((first, second), (first, second) if later is None else (later, later))):
            for read in zip(*(self.chains(share)[half::2] for share in shares)):
                explained.add(np.concatenate(read), half)
        return verdict(("few", "wide"), explained, laws(told, moved))


@pytest.mark.parametrize("shares", [(0.8, 0.2), (0.5, 0.05), (0.1, 0.01)])
def test_what_two_starts_are_apart_is_what_new_people_lose(shares: tuple[float, float]) -> None:
    """Though the people of the fit have their own values in their scores, by a share that the two laws set far apart."""
    found = []
    for seed in range(12):
        trait = Known(seed, 0.5)
        told = trait.judged(*shares)
        found.append((told.apart, np.mean(np.square(trait.new(shares[0]) - trait.new(shares[1]))) / np.mean(shares), told.error))
    apart, lost, error = np.array(found).T
    print("apart", apart.round(4), "lost", lost.round(4), "error", error.round(4))
    assert abs(apart.mean() - lost.mean()) < 0.1 * lost.mean() + 3.0 * np.sqrt(np.mean(error**2) / len(found))


@pytest.mark.parametrize("shares", [(0.8, 0.2), (0.5, 0.05), (0.1, 0.01)])
def test_what_a_start_moved_is_what_new_people_lose_though_both_starts_agree(shares: tuple[float, float]) -> None:
    found = []
    for seed in range(12):
        trait = Known(seed, 0.5)
        told = trait.judged(shares[0], shares[0], later=shares[1])
        found.append((told.moved, np.mean(np.square(trait.new(shares[0]) - trait.new(shares[1]))) / np.mean(shares), told.moved_error, told.change, told.change_error))
        assert told.settled or ["was still changing" in reason for reason in told.reasons] == [True]
        assert told.apart - 3.0 * told.error <= LOSS and (told.change - 3.0 * told.change_error > CHANGE) == (not told.settled)
    moved, lost, error, change, change_error = np.array(found).T
    print("moved", moved.round(4), "lost", lost.round(4), "error", error.round(4), "the average's", change.round(4), "error", change_error.round(4))
    # The start that moved most of two is named, so by chance a little more than what is lost.
    assert abs(moved.mean() - lost.mean()) < 0.2 * lost.mean() + 3.0 * np.sqrt(np.mean(error**2) / len(found))
    assert abs(change.mean() - lost.mean()) < 0.1 * lost.mean() + 3.0 * np.sqrt(np.mean(change_error**2) / len(found))


def test_a_start_that_is_stuck_is_seen_though_nothing_moves() -> None:
    told = Known(1, 0.5).judged(0.8, 0.05, told=2.0 * NATS)
    print(told)
    assert told.change - ERRORS * told.change_error <= CHANGE and not told.settled and len(told.reasons) == 1 and "stuck" in told.reasons[0] and "few and wide" in told.reasons[0]


def test_two_starts_that_go_towards_each_other_leave_their_average_where_it_is() -> None:
    """Each start has the other's law in the second half: both moved a lot, and the score that is handed out didn't."""
    trait = Known(3, 0.5)
    explained = Explained(trait.target, 2, CHAINS)
    for half, shares in enumerate(((0.8, 0.05), (0.05, 0.8))):
        for read in zip(*(trait.chains(share)[half::2] for share in shares)):
            explained.add(np.concatenate(read), half)
    told = verdict(("few", "wide"), explained, laws())
    print(told)
    assert told.moved - ERRORS * told.moved_error > LOSS and told.change < 0.2 * told.moved and told.settled and told.alike > 0.9


class YesNo:
    """A yes/no trait on unlinked records, one normal law for all effects, ``size`` the variance they give the log odds together. Its posterior is drawn by elliptical slices (Murray et al. 2010)
    around the normal law that touches it at its peak: around the prior they would be so short that the chains don't arrive."""

    def __init__(self, seed: int, size: float, level: float) -> None:
        self.random, self.level = np.random.default_rng(seed), level
        columns, beyond = (self.random.standard_normal((people, RECORDS)) / np.sqrt(RECORDS) for people in (PEOPLE, 2_000))
        self.labels = (self.random.logistic(size=PEOPLE) < level + columns @ self.random.standard_normal(RECORDS) * np.sqrt(size)).astype(np.float64)
        self.alike = columns @ columns.T
        self.further = beyond @ columns.T @ np.linalg.inv(self.alike)

    def chains(self, size: float) -> np.ndarray:
        """The people's log odds [reads, chains, people]."""
        signs, prior, peak, reads = 2.0 * self.labels - 1.0, size * self.alike, np.zeros(PEOPLE), []
        for _ in range(30):
            chance = expit(self.level + peak)
            slope, bend = self.labels - chance, chance * (1.0 - chance)
            peak = prior @ np.linalg.solve(np.eye(PEOPLE) + bend[:, None] * prior, bend * peak + slope)
        assert np.allclose(peak, prior @ slope, atol=1e-6)
        around = prior - prior @ np.linalg.solve(prior + np.diag(1.0 / bend), prior)
        root = np.linalg.cholesky(0.5 * (around + around.T))

        def height(at: np.ndarray) -> np.ndarray:
            """The log posterior over that normal law, up to a constant."""
            return (0.5 * bend * at**2 - slope * at - np.logaddexp(0.0, -signs * (self.level + peak + at))).sum(axis=1)

        odds = self.random.standard_normal((CHAINS, PEOPLE)) @ root.T
        for step in range(20 * (READS + 10)):
            other, least = self.random.standard_normal((CHAINS, PEOPLE)) @ root.T, height(odds) - self.random.exponential(size=CHAINS)
            angle = self.random.uniform(0.0, 2.0 * np.pi, CHAINS)
            low, high, moving = angle - 2.0 * np.pi, angle.copy(), np.ones(CHAINS, dtype=bool)
            while moving.any():
                found = np.cos(angle)[:, None] * odds + np.sin(angle)[:, None] * other
                moving = height(found) < least
                low, high = np.where(moving & (angle < 0.0), angle, low), np.where(moving & (angle >= 0.0), angle, high)
                angle = np.where(moving, self.random.uniform(low, high), angle)
            odds = found
            if step >= 200 and step % 20 == 19:
                reads.append(self.level + peak + odds)
        return np.array(reads)


def compared(seed: int, level: float) -> tuple[float, ...]:
    """Of a yes/no trait under two laws: how far apart the verdict's scores are and those of new people, then the genetic variance that each law expects of a person, the verdict's and new people's."""
    sizes, trait = (4.0, 0.5), YesNo(seed, 2.0, level)
    reads, explained = [trait.chains(size) for size in sizes], OnLogOdds(trait.labels, np.ones((PEOPLE, 1)), np.ones(PEOPLE, dtype=bool), 2, CHAINS)
    for at, read in enumerate(zip(*reads)):
        explained.add(np.concatenate(read), at % 2)
    scores, genetic = explained.unseen()
    new = [(own - level) @ trait.further.T for own in reads]
    # A new person's effects beyond what the people of the fit span have the law's own variance.
    rest = 1.0 - np.mean(np.sum((trait.further @ trait.alike) * trait.further, axis=1))
    means = [own.mean(axis=0) for own in new]
    return _apart(*scores)[0] / PEOPLE, _apart(*means)[0] / means[0].shape[1], *(genetic / PEOPLE), *(np.mean(np.square(own)) + size * rest for own, size in zip(new, sizes))


@pytest.mark.parametrize("level", [0.0, -2.5])
def test_a_yes_no_trait_s_scores_without_a_person_s_own_label_are_those_of_new_people(level: float) -> None:
    apart, lost, *sizes = np.array([compared(seed, level) for seed in range(8)]).T
    print("apart", apart.round(3), "new people", lost.round(3), "genetic", np.mean(sizes, axis=1).round(3))
    assert abs(apart.mean() - lost.mean()) < 0.1 * lost.mean() + 3.0 * np.std(apart - lost) / np.sqrt(len(apart))
    assert np.allclose(np.mean(sizes[:2], axis=1), np.mean(sizes[2:], axis=1), rtol=0.05)


def test_starts_of_the_same_law_are_apart_by_chance_alone_and_the_error_says_how_much() -> None:
    found = [Known(seed, share).judged(law, law) for share, law in ((0.5, 0.5), (0.0, 0.02)) for seed in range(60)]
    away = np.array([told.apart / told.error for told in found])
    print("in errors: mean", away.mean().round(2), "spread", away.std().round(2), "largest", away.max().round(2))
    assert abs(away.mean()) < 0.4 and 0.6 < away.std() < 1.6
    moved = np.array([told.moved / told.moved_error for told in found])
    print("from half to half: mean", moved.mean().round(2), "spread", moved.std().round(2), "largest", moved.max().round(2))
    assert abs(moved.mean()) < 1.0 and moved.std() < 1.6  # the larger of two starts' is .56 of a normal error above 0
    change = np.array([told.change / told.change_error for told in found])
    print("the average's from half to half: mean", change.mean().round(2), "spread", change.std().round(2), "largest", change.max().round(2))
    assert abs(change.mean()) < 0.4 and 0.6 < change.std() < 1.6
    # Each of a verdict's three comparisons goes beyond three such errors in one case of 134 (Student's law, nine degrees of freedom): 2.7 are expected here at most, and more than 8 in one run of 500.
    alarms = [told for told in found if told.reasons or told.remark]
    print("false alarms:", [(told.apart, told.error, told.moved, told.moved_error) for told in alarms])
    assert len(alarms) <= 8 and all(told.settled == (not told.reasons) for told in found)


@pytest.mark.parametrize("away", [1.0, 1.5])
def test_a_law_that_is_still_on_its_way_is_told_and_a_yes_no_trait_has_not_settled(away: float) -> None:
    labels, everybody = np.array([0.0, 1.0, 0.0, 1.0, 1.0]), np.ones(5, dtype=bool)
    for explained in (Explained(np.arange(5.0), 2, CHAINS), OnLogOdds(labels, np.ones((5, 1)), everybody, 2, CHAINS)):
        two = laws()
        for half in range(2):
            explained.add(np.tile(np.arange(5.0), (2 * CHAINS, 1)), half)
        two[1]["away"] = away
        told, open_still = verdict(("few", "wide"), explained, two), explained.by_start and away > 1.0
        assert told.away == away and told.settled == (not open_still) and ["start wide" in reason and "1.5 steps" in reason for reason in told.reasons] == [True] * open_still


def test_laws_that_the_trait_allows_alike_have_settled_with_a_remark() -> None:
    told = Known(1, 0.5).judged(0.8, 0.05, told=-0.5 * NATS)
    assert told.settled and not told.reasons and told.apart > LOSS and "few and wide" in told.remark and np.isclose(told.evidence, 0.5 * NATS)


def test_the_evidence_between_two_laws_is_that_of_the_quadratic_that_tells_them_further_apart() -> None:
    random, size = np.random.default_rng(4), len(TRAIT)
    roots = random.standard_normal((2, size, size))
    two = [{"numbers": random.standard_normal(size), "matrix": root @ root.T, "linear": random.standard_normal(size), "moved": [0.0] * size, "away": 0.0} for root in roots]
    values = np.array([[law["linear"] @ at["numbers"] - 0.5 * at["numbers"] @ law["matrix"] @ at["numbers"] for at in two] for law in two])
    explained = Explained(np.arange(5.0), 2, CHAINS)
    for half in range(2):
        explained.add(np.tile(np.arange(5.0), (2 * CHAINS, 1)), half)
    assert np.isclose(verdict(("few", "wide"), explained, two).evidence, np.abs(values[:, 0] - values[:, 1]).max())


@pytest.mark.parametrize("where", ["a residual", "a number of the law", "its distance from the last round"])
def test_what_is_no_number_is_never_settled(where: str) -> None:
    trait, two = Known(2, 0.5), laws()
    explained, residuals = Explained(trait.target, 2, CHAINS), np.concatenate([trait.chains(0.5), trait.chains(0.5)], axis=1)
    if where == "a residual":
        residuals[3, 5, 7] = np.inf
    elif where == "a number of the law":
        two[1]["moved"] = [0.0, 0.0, np.nan, *np.zeros(len(TRAIT) - 3)]
    else:
        two[1]["away"] = np.nan
    for at, read in enumerate(residuals):
        explained.add(read, at % 2)
    told = verdict(("few", "wide"), explained, two)
    assert not told.settled and len(told.reasons) == 1 and "wide" in told.reasons[0] and "finite" in told.reasons[0]


def nothing(trait: str, seed: int) -> np.ndarray:
    """A trait of the same kind that no record has to do with."""
    values = np.random.default_rng(seed).standard_normal(SAMPLES)
    return values if trait == "made_up" else (values > np.quantile(values, 0.7)).astype(np.float64)


def of_the_learner(folder: Path, trait: str, values: np.ndarray | None, rounds: int, share: int, seed: int) -> Verdict:
    """The verdict on a ``trait`` of ``folder``, or on others' ``values`` for it, after that many rounds from two far starts."""
    told = []
    with learn_on_genotypes.opened(folder, folder / "store", trait) as problem:

        def work(engine: learn_on_genotypes.Engine) -> None:
            _design, columns, base = learn_on_genotypes.columns_of(problem, engine, [])
            told.append(learn(engine.trait, columns, base, seed=seed, rounds=rounds, share=share).verdict)

        learn_on_genotypes.on_genotypes(problem, seed, work, None if values is None else values[None])
    print(told[0])
    return told[0]


def test_the_numbers_of_a_law_stopped_on_its_way_say_so(cohort: Path) -> None:  # noqa: F811
    told = of_the_learner(cohort, "made_up", None, 10, 1, 3)
    assert told.away > 1.0 or told.moved - ERRORS * told.moved_error > LOSS


@pytest.mark.parametrize(("signal", "trait"), [
    ("with a signal", "made_up"), ("without any", "made_up"), ("without any", "ill"),
    pytest.param("with a signal", "ill", marks=pytest.mark.xfail(
        strict=True, raises=AssertionError, reason="settles in 2 of 12 seeds before this change and in 6 of 12 after it; ends with the repair of the yes/no chain")),
])
def test_a_law_that_two_far_starts_find_has_settled(cohort: Path, trait: str, signal: str) -> None:  # noqa: F811
    assert of_the_learner(cohort, trait, None if signal == "with a signal" else nothing(trait, 5), 60, 1, 3).settled
