"""A yes/no trait for ``learn_law``: its effects drawn with everybody's own answer, so that nothing stands in for the likelihood.

Beside each answer stands a weight, drawn anew in every sweep (Polya-Gamma: Polson, Scott and Windle 2013, doi:10.1080/01621459.2013.829001). With the weights given, the log likelihood is a parabola in all
effects and in the covariates' slopes, so that each effect is drawn from exactly what the others leave of it, as in a measured trait. Averaged over the weights it is the logistic one. For every record
a sweep goes through all people twice.

A weight says more than the answer that it stands beside: three times as much at 5 % cases, eleven times at 1 %. So effects move in small steps, and one that may as well be none is hardly ever lost or found.
After every sweep the weights are therefore put away, and the answers alone decide on larger steps: effects drawn anew, given all others, for records that are chosen the more often the more they have to
do with the trait; exchanges between linked records; and the covariates' slopes. ``CHAINS`` chains run side by side and share the sweeps that count.

The effects are counted as a measured trait's, on 0 and 1: those on the log odds times the people's mean p(1 - p) under the covariates alone, which takes the place of the noise."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks.averages.learn_law import Law, Mixture, Products, numbers_only
from benchmarks.law_test import Trait, pieces
from benchmarks.simulate import CODES_PER_ALLELE
from sv_pgs.compiled import compiled
from sv_pgs.effect_law import SHARES, SPREAD

CHAINS = 8
SEEN = 1.0
"""Two linked records exchange their effects only where one of them has at least so many standard errors: smaller ones pass from one to the other by themselves."""
ANEW = 50
"""After a sweep one effect in so many is drawn anew."""
STEP = 2.4
"""The scatter of a step of the covariates' slopes, in standard errors of each given the others."""
CUT = 0.64
"""Where a weight's density goes from one series to the other (Devroye 2009, doi:10.1016/j.spl.2009.07.028)."""


@compiled(nogil=True, error_model="numpy")
def _log_below(value):
    """The log of the chance that a standard normal number is below ``value``."""
    return math.log(0.5 * math.erfc(-value / math.sqrt(2.0))) if value > -30.0 else -0.5 * value * value - math.log(-value) - 0.5 * math.log(2.0 * math.pi)


@compiled(nogil=True, error_model="numpy")
def _term(n, x):
    k = (n + 0.5) * math.pi
    return k * math.exp(-0.5 * k * k * x) if x > CUT else k * math.exp(-1.5 * math.log(0.5 * math.pi * x) - 2.0 * (n + 0.5) ** 2 / x)


@compiled(nogil=True, error_model="numpy")
def weight_of(odds):
    """A draw of an answer's weight at its log odds, whose mean is tanh(odds / 2) / (2 odds): from a density above its own, until one is taken."""
    z = 0.5 * abs(odds)
    rate, root = math.pi**2 / 8.0 + 0.5 * z * z, math.sqrt(1.0 / CUT)
    first = math.log(rate) + rate * CUT
    beyond = 1.0 / (1.0 + 4.0 / math.pi * (math.exp(first - z + _log_below(root * (CUT * z - 1.0))) + math.exp(first + z + _log_below(-root * (CUT * z + 1.0)))))
    while True:
        if np.random.random() < beyond:
            x = CUT + np.random.standard_exponential() / rate
        elif z * CUT < 1.0:
            while True:
                one, two = np.random.standard_exponential(), np.random.standard_exponential()
                if one * one <= 2.0 * two / CUT:
                    x = CUT / (1.0 + one * CUT) ** 2
                    if np.random.random() <= math.exp(-0.5 * z * z * x):
                        break
        else:
            x = 2.0 * CUT
            while x > CUT:
                y = np.random.standard_normal() ** 2 / z
                x = (1.0 + 0.5 * y - math.sqrt(y + 0.25 * y * y)) / z
                if np.random.random() * (1.0 + x * z) > 1.0:
                    x = 1.0 / (z * z * x)
        total, n = _term(0, x), 0
        limit = np.random.random() * total
        while True:
            n += 1
            if n % 2:
                total -= _term(n, x)
                if limit <= total:
                    return 0.25 * x
            else:
                total += _term(n, x)
                if limit > total:
                    break


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _height(odds, values):
    """The answers' log likelihood."""
    total = 0.0
    for i in range(odds.size):
        total += values[i] * odds[i] - max(odds[i], 0.0) - np.log1p(np.exp(-abs(odds[i])))
    return total


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _without(odds, codes, middle, effect, chance, other):
    """Everybody's ``chance`` to be a case, and the ``other`` one, without this effect per code."""
    for i in range(odds.size):
        here = odds[i] - effect * (codes[i] - middle)
        small = np.exp(-abs(here))
        large = 1.0 / (1.0 + small)
        small *= large
        chance[i], other[i] = (large, small) if here > 0.0 else (small, large)


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _gained(chance, other, codes, middle, cases, effect, more_codes, more_middle, more_cases, more):
    """What the answers' log likelihood gains from an effect per code of one record and ``more`` of another. ``cases``: the sum of the codes, less their ``middle``, over the cases. Eight people share a logarithm."""
    by, more_by, total = np.empty(256), np.empty(256), effect * cases + more * more_cases
    for code in range(256):
        by[code], more_by[code] = np.exp(effect * (code - middle)), np.exp(more * (code - more_middle))
    for first in range(0, chance.size, 8):
        last, whole = min(first + 8, chance.size), 1.0
        for i in range(first, last):
            whole *= other[i] + chance[i] * by[codes[i]] * more_by[more_codes[i]]
        if 1e-280 < whole < 1e280:
            total -= np.log(whole)
        else:
            for i in range(first, last):
                total -= np.log(other[i] + chance[i] * by[codes[i]] * more_by[more_codes[i]])
    return total


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _leaning(chance, other, codes, middle, cases, effect):
    """The slope of ``_gained`` in one record's effect, and how much it bends."""
    by, slope, bend = np.empty(256), 0.0, 0.0
    for code in range(256):
        by[code] = np.exp(effect * (code - middle))
    for i in range(chance.size):
        case, far = chance[i] * by[codes[i]], codes[i] - middle
        now = case / (other[i] + case)
        slope += far * now
        bend += far * far * now * (1.0 - now)
    return cases - slope, bend


@compiled(nogil=True, error_model="numpy")
def _log_density(value, variance, log_weight, height, slope, bend):
    """The log density of an effect under the law, times what the parabola of each part makes of it."""
    top, total = -np.inf, 0.0
    for m in range(variance.size):
        top = max(top, log_weight[m] - 0.5 * np.log(variance[m]) + height[m] + value * (slope[m] - 0.5 * value * (bend[m] + 1.0 / variance[m])))
    for m in range(variance.size):
        total += np.exp(log_weight[m] - 0.5 * np.log(variance[m]) + height[m] + value * (slope[m] - 0.5 * value * (bend[m] + 1.0 / variance[m])) - top)
    return top + np.log(total)


@compiled(nogil=True, error_model="numpy")
def _anew(codes, middle, cases, odds, effect, variance, log_weight, chance, other):
    """A record's effect per code drawn anew given all others: proposed from the law and a parabola in place of the likelihood, and taken or not by the likelihood itself. The parabola is that at no effect for
    the parts of the law that are narrow beside the standard error and beside half a log odd per allele, and the one at the best effect for the others. Neither knows the present effect."""
    size, widest = variance.size, variance.max()
    _without(odds, codes, middle, effect, chance, other)
    first, first_bend = _leaning(chance, other, codes, middle, cases, 0.0)
    place, slope, bend = 0.0, first, first_bend
    for _step in range(12 if first * first > 4.0 * first_bend else 0):
        step = min(max((slope - place / widest) / (bend + 1.0 / widest), -2.0 / CODES_PER_ALLELE), 2.0 / CODES_PER_ALLELE)
        if step * step * (bend + 1.0 / widest) < 1e-4:
            break
        place += step
        slope, bend = _leaning(chance, other, codes, middle, cases, place)
    best = _gained(chance, other, codes, middle, cases, place, codes, middle, 0.0, 0.0) - slope * place - 0.5 * bend * place * place if place != 0.0 else 0.0
    heights, slopes, bends, score = np.zeros(size), np.full(size, first), np.full(size, first_bend), np.empty(size)
    for m in range(size):
        if variance[m] * max(first_bend, CODES_PER_ALLELE**2) > 0.25:
            heights[m], slopes[m], bends[m] = best, slope + bend * place, bend
        within = variance[m] / (1.0 + variance[m] * bends[m])
        score[m] = log_weight[m] + heights[m] - 0.5 * np.log1p(variance[m] * bends[m]) + 0.5 * slopes[m] ** 2 * within
    score = np.exp(score - score.max())
    reach, m = np.random.random() * score.sum(), 0
    while m < size - 1 and reach > score[m]:
        reach -= score[m]
        m += 1
    within = variance[m] / (1.0 + variance[m] * bends[m])
    new = within * slopes[m] + np.sqrt(within) * np.random.standard_normal()
    gain, none = 0.0, np.zeros(size)
    for value, way in ((new, 1.0), (effect, -1.0)):
        gain += way * (_gained(chance, other, codes, middle, cases, value, codes, middle, 0.0, 0.0) + _log_density(value, variance, log_weight, none, none, none) - _log_density(value, variance, log_weight, heights, slopes, bends))
    return new if np.log(np.random.random()) < gain else effect


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def sampled(codes, middle, cases, noise, design, values, gram, rows, pairs, chosen, variance, log_weight, along, effect, odds, sweeps, burn, seed):
    """Moves one chain, its ``effect`` and everybody's log odds ``odds``, through sweeps of the records ``rows``. The law, ``pairs`` and ``chosen``, the running sum of how often a record is drawn anew, go by the
    place in ``rows``.
    Gives for each of these the sums over the sweeps that count of ``learn_law.sampled``'s slopes, in both halves, and of its effect's mean given all else. At the first record where something isn't a
    number it stops, before that spreads to the others, and gives this record's mean as none."""
    np.random.seed(seed)
    count, people, size = rows.size, values.size, variance.shape[1]
    slopes, mean, weight, left, within, score, none = np.zeros((2, 4, count)), np.zeros(count), np.empty(people), np.empty(people), np.empty(size), np.empty(size), np.zeros(size)
    for turn in range(sweeps):
        half = 2 * max(turn - burn, 0) // (sweeps - burn)
        for i in range(people):
            weight[i] = weight_of(odds[i])
            left[i] = values[i] - 0.5 - weight[i] * odds[i]
        root = np.linalg.cholesky((design * weight.reshape(-1, 1)).T @ design)
        change = design @ np.linalg.solve(root.T, np.linalg.solve(root, design.T @ left) + np.random.standard_normal(design.shape[1]))
        whole = rest = 0.0
        for i in range(people):
            odds[i] += change[i]
            left[i] -= weight[i] * change[i]
            whole += weight[i]
            rest += left[i]
        for at in range(count):
            j = rows[at]
            pull = lean = square = 0.0
            for i in range(people):
                code = np.float64(codes[j, i])
                pull += code * left[i]
                lean += code * weight[i]
                square += code * code * weight[i]
            square = (square - middle[j] * (2.0 * lean - middle[j] * whole)) / noise**2
            lean -= middle[j] * whole
            pull = (pull - middle[j] * rest) / noise + square * effect[j]
            top, total = -np.inf, 0.0
            for m in range(size):
                within[m] = variance[at, m] / (1.0 + variance[at, m] * square)
                score[m] = log_weight[at, m] - 0.5 * np.log1p(variance[at, m] * square) + 0.5 * pull * pull * within[m]
                top = max(top, score[m])
            for m in range(size):
                score[m] = np.exp(score[m] - top)
                total += score[m]
            if turn >= burn:
                for m in range(size):
                    part = score[m] / total
                    mean[at] += part * within[m] * pull
                    slope = 0.5 * part * ((within[m] + (within[m] * pull) ** 2) / variance[at, m] - 1.0)
                    if m == 0:
                        slopes[half, 0, at] += np.exp(log_weight[at, 0]) - part
                        slopes[half, 3, at] += slope
                    else:
                        slopes[half, 1, at] += slope
                        slopes[half, 2, at] += slope * along[at, m]
            reach, m = np.random.random() * total, 0
            while m < size - 1 and reach > score[m]:
                reach -= score[m]
                m += 1
            new = within[m] * pull + np.sqrt(within[m]) * np.random.standard_normal()
            if not np.isfinite(new):
                mean[at] = np.nan
                return slopes, mean
            step = (new - effect[j]) / noise
            effect[j], constant = new, step * middle[j]
            for i in range(people):
                own = step * codes[j, i] - constant
                odds[i] += own
                left[i] -= weight[i] * own
            rest -= step * lean
        # From here on the weights count for nothing.
        for _draw in range(max(count // ANEW, 1)):
            at = min(np.searchsorted(chosen, np.random.random() * chosen[-1], side="right"), count - 1)
            j = rows[at]
            old = effect[j] / noise
            step = _anew(codes[j], middle[j], cases[j], odds, old, variance[at] / noise**2, log_weight[at], weight, left) - old
            if step != 0.0:
                effect[j] += step * noise
                for i in range(people):
                    odds[i] += step * (codes[j, i] - middle[j])
        for _proposal in range(count // 4 if pairs.shape[0] else 0):
            pair = np.random.randint(pairs.shape[0])
            at, other = pairs[pair, 0], pairs[pair, 1]
            j, k = rows[at], rows[other]
            size_j, size_k = np.sqrt(gram[j, j] / noise), np.sqrt(gram[k, k] / noise)
            if max(abs(effect[j]) * size_j, abs(effect[k]) * size_k) < SEEN:
                continue
            scale = size_k / size_j if gram[j, k] > 0.0 else -size_k / size_j
            new_j, new_k = effect[k] * scale, effect[j] / scale
            step_j, step_k = (new_j - effect[j]) / noise, (new_k - effect[k]) / noise
            _without(odds, codes[j], 0.0, 0.0, weight, left)
            gain = _gained(weight, left, codes[j], middle[j], cases[j], step_j, codes[k], middle[k], cases[k], step_k)
            for place, value, way in ((at, new_j, 1.0), (other, new_k, 1.0), (at, effect[j], -1.0), (other, effect[k], -1.0)):
                gain += way * _log_density(value, variance[place], log_weight[place], none, none, none)
            if np.log(np.random.random()) < gain:
                effect[j], effect[k] = new_j, new_k
                for i in range(people):
                    odds[i] += step_j * (codes[j, i] - middle[j]) + step_k * (codes[k, i] - middle[k])
        height = _height(odds, values)
        for column in range(design.shape[1]):
            there = odds + STEP * np.random.standard_normal() * design[:, column]
            found = _height(there, values)
            if np.log(np.random.random()) < found - height:
                odds[:] = there
                height = found
    return slopes, mean


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def constant_for(odds, cases):
    """What everybody's log odds need in common for ``cases`` to be the number of cases that they expect: Newton's steps, and halves of what is left where one of them leaves it."""
    share = np.log(cases / (odds.size - cases))
    low, high = share - odds.max(), share - odds.min()
    constant = 0.5 * (low + high)
    for _step in range(200):
        over, bend = -cases, 0.0
        for i in range(odds.size):
            chance = 1.0 / (1.0 + np.exp(-odds[i] - constant))
            over += chance
            bend += chance * (1.0 - chance)
        if over > 0.0:
            high = constant
        else:
            low = constant
        there = constant - over / bend
        if not low < there < high:
            there = 0.5 * (low + high)
        if abs(there - constant) < 1e-11 * (1.0 + abs(constant)):
            break
        constant = there
    return constant


def parts_of(chance: np.ndarray, middle: np.ndarray, width: float | np.ndarray, small: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``learn_law.Law`` as each part's variance and weight for every record, and how far its log variance goes with the log width. The first part is for records that don't act. ``width`` may be each
    record's own."""
    along = np.multiply.outer(np.broadcast_to(width, chance.shape), np.append(0.0, SPREAD))
    return np.exp(np.column_stack([small, middle[:, None] + along[:, 1:]])), np.column_stack([1.0 - chance, chance[:, None] * SHARES]), along


def without_records(values: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Everybody's log odds to be a case from the covariates alone, by maximum likelihood."""
    odds = np.full(values.size, np.log(values.mean() / (1.0 - values.mean())))
    height = values @ odds - np.logaddexp(0.0, odds).sum()
    for _step in range(100):
        chance = 1.0 / (1.0 + np.exp(-odds))
        slope = design.T @ (values - chance)
        step = np.linalg.solve((design * (chance * (1.0 - chance))[:, None]).T @ design, slope)
        if slope @ step < 1e-16 * values.size:
            return odds
        while (found := values @ (there := odds + design @ step) - np.logaddexp(0.0, there).sum()) < height - 1e-10 * abs(height):
            step *= 0.5
        odds, height = there, found
    raise ValueError("the covariates separate cases from controls")


@dataclass(frozen=True)
class YesNo(Products):
    """``scores``: what each record's products with the trait would be if its carriers' answers varied as everybody's do; only ``level`` asks for them."""

    codes: np.ndarray
    """[records, people in training]"""
    middle: np.ndarray
    """Each record's mean code."""
    cases: np.ndarray
    """Each record's sum over the cases of the codes less their mean."""
    design: np.ndarray
    """The covariates and a constant, orthogonal, each times its slope's standard error given the others."""
    values: np.ndarray
    odds: np.ndarray
    """Everybody's from the covariates alone, where the chains begin."""
    chains: int = CHAINS

    settling = 300
    """From no effects the log odds' variance is short by a seventh over the sweeps 80 to 160 with 1 % cases, and by nearly a half over those up to 320 with 20 cases of 10,000 people: so few need far more."""

    @classmethod
    def of(cls, codes: np.ndarray, covariates: np.ndarray, values: np.ndarray, gram: np.ndarray, take: int = 1, chains: int = CHAINS) -> YesNo:
        """All of people in training: their ``codes`` in one piece, as every sweep goes through them."""
        design = np.linalg.qr(np.column_stack([np.ones(values.size), covariates]))[0]
        odds, middle = without_records(values, design), codes.mean(axis=1)
        chance = 1.0 / (1.0 + np.exp(-odds))
        weight, diagonal = chance * (1.0 - chance), np.diag(gram).astype(np.float64)
        noise, scores, cases = float(weight.mean()), np.zeros(len(gram)), np.zeros(len(gram))
        design = design / np.sqrt(weight @ np.square(design))
        within = np.linalg.solve(np.linalg.cholesky((design * weight[:, None]).T @ design), (design * weight[:, None]).T).T
        for rows in pieces(len(gram)):
            here = codes[rows] - middle[rows, None]
            square = np.square(here) @ weight - np.square(here @ within).sum(axis=1)
            there = (diagonal[rows] > 0.0) & (square > 0.0)
            cases[rows] = here @ values
            scores[rows] = np.where(there, here @ (values - chance), 0.0) * np.sqrt(noise * diagonal[rows] / np.where(there, square, 1.0))
        return cls(**vars(Products.of(gram, scores, noise * values.size, values.size, take)), codes=codes, middle=middle, cases=cases, design=design, values=values, odds=odds, chains=chains)

    @classmethod
    def read(cls, folder: Path, trait: Trait, gram: np.ndarray, take: int = 1, chains: int = CHAINS) -> YesNo:
        inside = np.flatnonzero(trait.training)
        codes = np.take(np.load(folder / "codes.npy", mmap_mode="r"), inside, axis=1)
        return cls.of(codes, np.load(folder / "people.npz")["covariates"][inside], trait.values[inside].astype(np.float64), gram, take, chains)

    def noise(self, explained: np.ndarray) -> float:
        return self.square / self.people

    def start(self, effect: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The effects and everybody's log odds under them, [chains, records] and [chains, people], or without the chains where there is one."""
        effect = np.zeros(len(self.gram)) if effect is None else effect.astype(np.float64)
        odds = self.odds + self.given(effect)
        return (effect, odds) if self.chains == 1 else (np.tile(effect, (self.chains, 1)), np.tile(odds, (self.chains, 1)))

    def given(self, effect: np.ndarray) -> np.ndarray:
        """What the effects of all records give everybody on the log odds."""
        odds, noise = np.zeros(self.values.size), self.noise(np.zeros(1))
        for rows in pieces(effect.size):
            if effect[rows].any():
                odds += effect[rows] / noise @ (self.codes[rows] - self.middle[rows, None])
        return odds

    def priors(self, law: Law | Mixture) -> Callable[[int], tuple]:
        variance, weight, along = (law.variance, law.weight, np.zeros_like(law.weight)) if isinstance(law, Mixture) else parts_of(*law)
        variance, log_weight, rows = variance * np.exp(self.per_deviation())[:, None], np.log(np.maximum(weight, 1e-300)), self.stretches
        if not np.isfinite(variance).all():
            raise ValueError(f"the law gives {np.count_nonzero(~np.isfinite(variance).all(axis=1))} of {len(variance)} records an effect of no finite variance")
        return lambda at: (variance[rows[at]], log_weight[rows[at]], along[rows[at]])

    def swept(self, prior: Callable[[int], tuple], effect: np.ndarray, explained: np.ndarray, burn: int, sweeps: int, seed: int, pool: ThreadPoolExecutor, share: int = 1, first: int = 0) -> tuple[list[np.ndarray], np.ndarray]:
        """``explained`` holds everybody's log odds. Every chain makes ``burn`` sweeps of its own, and its part of the ``sweeps``. The halves of the slopes are those of the chains, or of one chain's sweeps."""
        moving = range(first, len(self.stretches), share)
        rows, borders = np.concatenate([self.stretches[at] for at in moving]), np.cumsum([0] + [self.stretches[at].size for at in moving])
        pairs, law = np.concatenate([self.pairs[at] + border for at, border in zip(moving, borders)]), [np.concatenate(part) for part in zip(*map(prior, moving))]
        effects, odds = np.atleast_2d(effect), np.atleast_2d(explained)  # views: the chains move in place
        chains, noise = len(effects), self.noise(explained)
        each, means = -(-sweeps // chains), np.zeros(len(self.gram))
        # Each by how far its product with the trait is beyond what chance gives, and every one now and then.
        chosen = np.cumsum(np.maximum(np.square(self.scores[rows]) / (noise * np.maximum(np.diag(self.gram)[rows].astype(np.float64), 1e-9)) - 2.0, 0.1))

        def one(chain: int) -> tuple[np.ndarray, np.ndarray]:
            return sampled(self.codes, self.middle, self.cases, noise, self.design, self.values, self.gram, rows, pairs, chosen, *law, effects[chain], odds[chain], burn + each, burn, seed + chain)

        slopes, found = zip(*pool.map(one, range(chains)))
        means[rows] = numbers_only(np.mean(found, axis=0) / each, rows)
        halves = 2.0 * slopes[0] / each if chains == 1 else np.stack([np.sum(part, axis=(0, 1)) / (len(part) * each) for part in (slopes[: chains // 2], slopes[chains // 2 :])])
        return np.split(halves, borders[1:-1], axis=2), means
