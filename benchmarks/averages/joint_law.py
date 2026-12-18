"""A trait's effects and the numbers of their law drawn in turn in one chain, so that the effects' means are over all laws that the data allow, each as often as they allow it.

    python -m benchmarks.averages.joint_law COHORT OUT TRAIT... [--rounds 300] [--chains 16] [--acting 0.0013] [--limit] [--one LAWS]

``learn_law`` finds one law, and takes how far others are allowed from a quadratic of the log evidence. In a small study that is no quadratic: more variance than the data have is soon ruled out, and less
of it hardly ever. Here nothing is taken from it. The law and its prior are ``sv_pgs.effect_law``'s, the draws of the effects ``learn_law.sampled``'s, and the target is the exact posterior of both
together but for the noise, which is what the effects leave of the trait.

A round draws all effects a few times with the law held, and then the law with the effects held:

- all numbers at once, along their slope and scattered as the effects and the columns' prior widths let them (what the effects say is measured on the way and fixed before anything is kept),
- each column's prior width given its two numbers, and one column's together with them, which takes it in one step to where it doesn't matter,
- the share of the columns that matter,
- in a measured trait the overall size of all effects together with both of the law's variances.

The first third of the rounds counts for nothing. Every second chain starts from ``wide``, the others from ``few``, and the r2 of each half stands beside that of both.

What is known of the law before the data is a ``Prior``: a normal density for each number, and any further log densities of all of them. ``--limit`` adds one that rules out laws which expect more variance
than a trait can have.

``inside``: the share of the people outside the fit whose genetic value lies in the 95 % interval of their score, from whole states of the chains. ``--one`` holds each trait's law at the one that
``learn_law`` left in the folder LAWS from ``few``: what one law gives with the same draws of the effects."""
from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from benchmarks.averages.learn_law import Products, columns_of, each, spread_of, swept
from benchmarks.averages.same_people import noiseless
from benchmarks.judge import score_beyond
from benchmarks.law_test import Trait, commit
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE
from sv_pgs.compiled import compiled
from sv_pgs.effect_law import ACTING, FREQUENCY_SLOPE, MATTERS, PRIOR_SPREAD, SHARES, SPREAD, TRAIT, WIDTHS, OwnColumns, Update, factors, farthest_of, nodes_of, second_moment
from sv_pgs.prior_average import HERITABILITY_MEDIAN_ODDS, law_heritability

SWEEPS = 5
STEPS = (1.2, 0.4)
"""The scatter of a step of all numbers, over what the effects and the prior leave them: about the best where that is all there is to know, and a small one for where it isn't."""
STATES = 8
"""How many whole states each chain leaves for the intervals, evenly over the rounds that count."""
FADES = 0.95
"""What a round's information counts of what it did one round later: the first rounds of a far start say nothing about where the chain ends."""
SIZES = (0.02, 0.1, 0.5)
"""The scatter of the steps in the log of the effects' overall size, small and large in turn."""


class Alone:
    """A pool of the thread that asks: every chain has one."""

    map = staticmethod(map)


@compiled(nogil=True, error_model="numpy")
def said_of(square, odds, scale, middle, width, small, slopes):
    """The log density of the effects under a law, and in ``slopes`` [4, records] each record's slope of it in the numbers of ``TRAIT``. ``square``: each effect's square per standard deviation."""
    count, size, total = square.shape[0], SPREAD.shape[0], 0.0
    inverse, constant, part = np.empty(size), np.empty(size), np.empty(size)
    for m in range(size):
        place = middle + width * SPREAD[m]
        inverse[m], constant[m] = np.exp(-place), np.log(SHARES[m]) - 0.5 * place
    inverse_small = np.exp(-small)
    for j in range(count):
        own = square[j] * np.exp(-scale[j])
        act, rest = -np.log1p(np.exp(-odds[j])), -np.log1p(np.exp(odds[j]))
        other, top = rest - 0.5 * (small + own * inverse_small), -1e300
        for m in range(size):
            part[m] = act + constant[m] - 0.5 * own * inverse[m]
            top = max(top, part[m])
        top, whole = max(top, other), 0.0
        for m in range(size):
            part[m] = np.exp(part[m] - top)
            whole += part[m]
        acting, other = whole, np.exp(other - top)
        whole += other
        total += top + np.log(whole) - 0.5 * scale[j]
        slopes[0, j], slopes[1, j], slopes[2, j] = acting / whole - 1.0 / (1.0 + np.exp(-odds[j])), 0.0, 0.0
        for m in range(size):
            slope = 0.5 * part[m] / whole * (own * inverse[m] - 1.0)
            slopes[1, j] += slope
            slopes[2, j] += slope * SPREAD[m] * width
        slopes[3, j] = 0.5 * other / whole * (own * inverse_small - 1.0)
    return total


@dataclass(frozen=True)
class Prior:
    """What is known of a law's numbers before the data, but for the columns' widths, which are learned."""

    centre: np.ndarray
    """[numbers]"""
    spread: np.ndarray = field(default_factory=PRIOR_SPREAD.copy)
    """The normal density's standard deviations of the four numbers of ``TRAIT``."""
    others: Sequence[Callable[[np.ndarray], float]] = ()
    """Log densities of all the numbers beside the normal ones, up to a constant; -inf is allowed. A step only has to weigh them, so none needs a slope."""

    def of(self, numbers: np.ndarray) -> float:
        return float(-0.5 * np.square((numbers[:4] - self.centre[:4]) / self.spread).sum()) + sum(other(numbers) for other in self.others)


def limit(columns: np.ndarray, base: np.ndarray, unexplained: float) -> Callable[[np.ndarray], float]:
    """No law expects much more variance than a trait can have: the upper half of the package's prior of the heritability (``prior_average.heritability_prior``) for the one that a law expects, and even
    below its median, for a trait may well have none. ``unexplained``: the variance that nothing explains, in the unit of the law's variances."""
    own, middle = np.ones(len(base), dtype=bool), np.log(HERITABILITY_MEDIAN_ODDS)

    def log_density(numbers: np.ndarray) -> float:
        with np.errstate(all="ignore"):  # a law whose variances are too large to be numbers has no chance
            law = nodes_of(numbers, columns, base)
            # The mean of W / (W + s) is never above that at the mean of W, so mostly nothing more has to be known.
            if second_moment(law).sum() <= HERITABILITY_MEDIAN_ODDS * unexplained:
                return 0.0
            try:
                odds = law_heritability(law, own)(-np.log(unexplained))
            except (FloatingPointError, ValueError, OverflowError, MemoryError):
                return -np.inf
        return -0.5 * (0.5 * max(odds - middle, 0.0)) ** 2 if np.isfinite(odds) else -np.inf

    return log_density


def limited(products: Products, columns: np.ndarray | OwnColumns, base: np.ndarray, acting: float = ACTING) -> Prior:
    """``effect_law``'s prior with the ``limit`` for the trait of these ``products``."""
    there, whole = np.diag(products.gram) > 0.0, products.noise(np.zeros(1))
    # A yes/no trait's effects are counted on 0 and 1: those on the log odds times the mean weight, which is its noise.
    unexplained = whole if type(products) is Products else LOGISTIC_VARIANCE * whole**2
    centre = Update("few", products.level(), farthest_of(columns), len(products.stretches), 1, 11, acting).centre
    return Prior(centre, others=(limit(columns[there], base[there], unexplained),))


class LawChain:
    """The law's side of a chain."""

    def __init__(self, first: np.ndarray, before: Prior, columns: np.ndarray, base: np.ndarray, rng: np.random.Generator) -> None:
        self.numbers, self.before, self.columns, self.base, self.rng = first.copy(), before, columns, base, rng
        self.count = columns.shape[1]
        self.width, self.share = np.full(self.count, WIDTHS.size // 2), 0.5
        """Each column's place in ``WIDTHS``, and the share of the columns that matter."""
        self.seen, self.times = np.zeros((first.size, first.size)), 0.0
        """The sum of the information that the effects had about the numbers, and of how many rounds, older ones for less."""
        self.taken, self.tried = 0, 0
        self.weighed: dict[bytes, float] = {}
        """The prior of the last few numbers, for it may take long."""

    def density(self, numbers: np.ndarray, square: np.ndarray) -> tuple[float, np.ndarray]:
        """The log density of the effects, and each record's slope of it [4, records]."""
        slopes = np.empty((4, square.size))
        return said_of(square, numbers[0] + self.columns @ numbers[4 : 4 + self.count], self.base + self.columns @ numbers[4 + self.count :], numbers[1], np.exp(numbers[2]), numbers[3], slopes), slopes

    def prior(self, numbers: np.ndarray, width: np.ndarray) -> float:
        """Of the numbers at the columns' ``width``, up to what changes with neither."""
        pairs = np.square(numbers[4:].reshape(2, -1)).sum(axis=0)
        return self.known(numbers) - float((0.5 * pairs / np.square(WIDTHS[width]) + 2.0 * np.log(WIDTHS[width])).sum())

    def known(self, numbers: np.ndarray) -> float:
        """``before`` of the numbers, asked once."""
        key = numbers.tobytes()
        if key not in self.weighed:
            if len(self.weighed) > 3:
                self.weighed.pop(next(iter(self.weighed)))
            self.weighed[key] = self.before.of(numbers)
        return self.weighed[key]

    def precision(self) -> np.ndarray:
        """Of the numbers' prior at the columns' widths."""
        return np.concatenate([self.before.spread, np.tile(WIDTHS[self.width], 2)]) ** -2.0

    def pull(self, numbers: np.ndarray, slopes: np.ndarray) -> np.ndarray:
        """The slope of the log posterior given the effects, but for the prior's ``others``."""
        data = np.concatenate([slopes.sum(axis=1), slopes[0] @ self.columns, (slopes[1] + slopes[3]) @ self.columns])
        return data - self.precision() * (numbers - self.before.centre)

    def chances(self) -> np.ndarray:
        """The log prior chance of each width."""
        return np.log(np.concatenate([[1.0 - self.share], self.share * MATTERS]))

    def look(self, square: np.ndarray) -> None:
        """Takes the effects' information about the numbers from the records' slopes at this law. Not called any more once something is kept."""
        _density, slopes = self.density(self.numbers, square)
        every = np.column_stack([slopes.T, slopes[0][:, None] * self.columns, (slopes[1] + slopes[3])[:, None] * self.columns])
        self.seen, self.times = FADES * self.seen + every.T @ every, FADES * self.times + 1.0

    def move(self, square: np.ndarray) -> None:
        rng, whole = self.rng, self.seen / self.times + np.diag(self.precision())
        root = np.linalg.cholesky(whole)
        here, slopes = self.density(self.numbers, square)
        pull = self.pull(self.numbers, slopes)
        for scatter in STEPS:
            along = 0.5 * scatter**2 * np.linalg.solve(whole, pull)
            step = along + scatter * np.linalg.solve(root.T, rng.standard_normal(pull.size))
            there = self.numbers + step
            found, slopes = self.density(there, square)
            its_pull = self.pull(there, slopes)
            back = -step - 0.5 * scatter**2 * np.linalg.solve(whole, its_pull)
            gain = found - here + self.prior(there, self.width) - self.prior(self.numbers, self.width)
            gain += 0.5 * float((step - along) @ whole @ (step - along) - back @ whole @ back) / scatter**2
            self.tried += 1
            if np.log(rng.random()) < gain:
                self.numbers, here, pull, self.taken = there, found, its_pull, self.taken + 1
        chances = self.chances()
        for column in range(self.count):
            log = chances - 0.5 * np.square(self.numbers[[4 + column, 4 + self.count + column]]).sum() / np.square(WIDTHS) - 2.0 * np.log(WIDTHS)
            reach = np.cumsum(np.exp(log - log.max()))
            self.width[column] = min(int(np.searchsorted(reach, rng.random() * reach[-1])), WIDTHS.size - 1)
        # The pair in units of its width stays, so that its own prior does: what counts are the effects and the width's chance.
        column, to, there = int(rng.integers(self.count)), int(rng.integers(WIDTHS.size)), self.numbers.copy()
        there[[4 + column, 4 + self.count + column]] *= WIDTHS[to] / WIDTHS[self.width[column]]
        others = self.known(there) - self.known(self.numbers)
        if np.log(rng.random()) < self.density(there, square)[0] - here + others + chances[to] - chances[self.width[column]]:
            self.numbers, self.width[column] = there, to
        mattering = int((self.width > 0).sum())
        self.share = float(np.clip(rng.beta(1.0 + mattering, 1.0 + self.count - mattering), 1e-9, 1.0 - 1e-9))

    def size(self, product: float, square: float) -> float:
        """The factor of all effects, for the log likelihood ``product`` c - 1/2 ``square`` c^2. With both variances times c^2 the effects' own density stays, and only the numbers' prior changes."""
        whole = 1.0
        for scatter in SIZES:
            step = scatter * self.rng.standard_normal()
            factor, there = np.exp(step), self.numbers.copy()
            there[[1, 3]] += 2.0 * step
            gain = product * (factor - 1.0) - 0.5 * square * (factor**2 - 1.0) + self.prior(there, self.width) - self.prior(self.numbers, self.width)
            if np.log(self.rng.random()) < gain:
                self.numbers, product, square, whole = there, product * factor, square * factor**2, whole * factor
        return float(whole)


def chain(products: Products, columns: np.ndarray, base: np.ndarray, name: str, rounds: int, seed: int, acting: float = ACTING, one: np.ndarray | None = None, before: Prior | None = None) -> dict:
    """The effects' means per code over the last two thirds of the rounds, ``STATES`` of their draws, and the laws there: ``draws`` [rounds, numbers] and ``matters`` [columns]. With the numbers of ``one``
    law that one is held. ``before``: in place of the learner's prior with its middle at the share ``acting``."""
    count, measured = len(products.gram), type(products) is Products
    update = Update(name, products.level(), farthest_of(columns), len(products.stretches), 1, seed, acting)
    varies = np.flatnonzero(np.diag(products.gram) > 0.0)
    law = LawChain(update.numbers if one is None else one, Prior(update.centre) if before is None else before, np.ascontiguousarray(columns[varies]), np.ascontiguousarray(base[varies]), np.random.default_rng(seed))
    effect, explained, borders, burn = np.zeros(count), np.zeros(len(products.stretches)), [rows[0] for rows in products.stretches], rounds // 3
    total, early, squares, draws, matters, states = np.zeros(count), np.zeros(count), [], [], np.zeros(columns.shape[1]), []
    chosen = set(np.linspace(rounds - 1, burn, STATES).astype(int).tolist())
    for turn in range(rounds):
        if turn in (burn // 5, burn) and not measured:
            products, effect = products.about(early / max(len(squares), 1), effect, float(np.mean(squares or [0.0])))
            early, squares = np.zeros(count), []
        try:
            _slopes, means = swept(products, products.priors(each(law.numbers, columns, base)), effect, explained, 0, SWEEPS, seed + 1000 * turn, Alone())
        except ValueError as error:
            raise ValueError(f"round {turn} from {name}, under the law {np.round(law.numbers, 2).tolist()}, the largest effect {np.abs(effect).max():.3g}: {error}") from error
        if measured:
            shared = products.gram @ effect.astype(np.float32)
            noise = products.noise(np.array([effect @ (2.0 * products.scores - shared)]))
            factor = law.size(float(effect @ products.scores) / noise, float(effect @ shared) / noise) if one is None else 1.0
            effect *= factor
            explained = np.add.reduceat(effect * (2.0 * products.scores - factor * shared), borders)
        if one is None:
            square = np.square(effect[varies]) * np.exp(-products.per_deviation()[varies])
            if turn < burn:
                law.look(square)
            law.move(square)
        if turn in chosen:
            states.append(products.per_code(effect).astype(np.float32))
        if turn >= burn:
            total += products.per_code(means)
            draws.append(law.numbers.copy())
            matters += law.width > 0
        else:
            early += products.per_code(means)
            squares.append(products.apart(effect, explained).sum())
    kept = rounds - burn
    return {"mean": total / kept, "states": np.array(states), "draws": np.array(draws), "matters": matters / kept, "taken": law.taken / max(law.tried, 1), "noise": products.noise(explained)}


def apart(draws: np.ndarray) -> np.ndarray:
    """Of each number [chains, rounds, numbers]: how much wider all chains together are than each of them alone. 1 where they have been everywhere."""
    within = draws.var(axis=1).mean(axis=0)
    return np.sqrt(1.0 + draws.mean(axis=1).var(axis=0, ddof=1) / np.maximum(within, 1e-300))


def inside(scores: np.ndarray, truth: np.ndarray) -> float:
    """The share of the people whose ``truth`` lies in the 95 % interval of their score, from draws of it [draws, people]: Student's, for the scatter comes from as many draws."""
    count = len(scores)
    reach = student.ppf(0.975, count - 1) * np.sqrt(1.0 + 1.0 / count) * scores.std(axis=0, ddof=1)
    return float((np.abs(truth - scores.mean(axis=0)) <= reach).mean())


def together(found: Iterable[dict]) -> dict:
    found = list(found)
    draws = np.stack([own["draws"] for own in found])
    return {"means": np.stack([own["mean"] for own in found]), "states": np.concatenate([own["states"] for own in found]), "apart": apart(draws), "draws": draws.reshape(-1, draws.shape[2]), "matters": np.mean([own["matters"] for own in found], axis=0),
            "taken": float(np.mean([own["taken"] for own in found])), "noise": float(np.mean([own["noise"] for own in found]))}


def joint(products: Products, columns: np.ndarray | OwnColumns, base: np.ndarray, rounds: int, chains: int, pool: ThreadPoolExecutor, acting: float = ACTING, seed: int = 11, one: np.ndarray | None = None, before: Prior | None = None) -> dict:
    whole = np.ascontiguousarray(columns[:])
    return together(pool.map(lambda at: chain(products, whole, base, ("few", "wide")[at % 2], rounds, seed + 1_000_000 * (at + 1), acting, one, before), range(chains)))


def main() -> None:
    from benchmarks.averages.yes_no import YesNo

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("traits", nargs="+")
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--chains", type=int, default=16)
    parser.add_argument("--acting", type=float, default=ACTING, help="the prior's middle for the share of records that act")
    parser.add_argument("--limit", action="store_true", help="no law expects more variance than a trait can have")
    parser.add_argument("--one", type=Path, help="a folder of learned laws, TRAIT.few.npz, each held")
    given = parser.parse_args()
    given.out.mkdir(parents=True, exist_ok=True)
    records, scores, training = dict(np.load(given.cohort / "records.npz")), np.load(given.cohort / "scores.npz"), np.load(given.cohort / "people.npz")["training"]
    gram = np.load(given.cohort / "gram.npy")
    design, columns, base = columns_of(records, spread_of(gram, int(training.sum())), int(training.sum()))
    held = np.take(np.load(given.cohort / "codes.npy", mmap_mode="r"), np.flatnonzero(~training), axis=1).astype(np.float32)
    # A yes/no chain reads the genotypes on its way, which takes threads that no chain has.
    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool, ThreadPoolExecutor(4) as reading:
        for name in given.traits:
            began, trait = time.perf_counter(), Trait(given.cohort, name)
            people = int(trait.training.sum())
            products = Products.of(gram, scores[name], trait.variance * people, people, 1) if trait.cases is None else YesNo.read(given.cohort, trait, gram, 1, reading)
            before = limited(products, columns, base, given.acting) if given.limit else None
            found = joint(products, columns, base, given.rounds, given.chains, pool, given.acting, before=before, one=np.load(given.one / f"{name}.few.npz")["numbers"] if given.one else None)
            each_one = np.stack([score_beyond(trait.covariates, one) for one in found["means"].astype(np.float32) @ held])
            drawn = np.stack([score_beyond(trait.covariates, one) for one in found["states"] @ held])
            shares = np.exp(-np.logaddexp(0.0, -found["draws"][:, 0]))
            numbers = {word: [round(float(value), 2) for value in (own.mean(), *np.quantile(own, [0.025, 0.975]))] for word, own in zip(TRAIT, found["draws"].T)}
            of_columns = {word: {"factor": np.round(interval + FREQUENCY_SLOPE[0], 3).tolist() if word == "frequency" else [float(f"{value:.3g}") for value in np.exp(interval)], "matters": round(float(chance), 2)}
                          for word, interval, chance in zip(design.names, factors(found).T, found["matters"])}
            np.savez(given.out / f"{name}.npz", mean=found["means"].mean(axis=0), means=found["means"].astype(np.float32), draws=found["draws"], matters=found["matters"], names=np.array(design.names), commit=commit())
            print("ONE" if given.one else "JOINT", name, json.dumps({
                "commit": commit(), "rounds": given.rounds, "chains": given.chains, "r2": round(trait.judged(found["means"].mean(axis=0).astype(np.float32) @ held)[0], 5),
                "from few, from wide": [round(trait.judged(found["means"][first::2].mean(axis=0).astype(np.float32) @ held)[0], 5) for first in range(2)],
                "endless": round(noiseless(each_one, trait.truth), 5) if trait.truth.any() else None, "inside": round(inside(drawn, trait.truth), 4), "varies": round(float(each_one.mean(axis=0).var()) / trait.variance, 6),
                "acting": [float(f"{value * len(gram):.3g}") for value in (shares.mean(), *np.quantile(shares, [0.025, 0.975]))], **numbers, **of_columns,
                "apart": np.round(found["apart"], 2).tolist(), "taken": round(found["taken"], 2), "noise": round(found["noise"], 5), "seconds": round(time.perf_counter() - began, 1),
            }), flush=True)


if __name__ == "__main__":
    main()
