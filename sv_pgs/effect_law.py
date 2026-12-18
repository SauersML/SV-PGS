"""The law of a trait's effects, and how its numbers are learned from samples of the effects.

A record acts with chance p and its effect then has a variance per standard deviation that is log-normal; otherwise its variance is one small number. Four numbers say this for the trait: p,
the middle and the width of the log-normal, and the small variance. Every column of the records (frequency, structural variants, annotations) has two more: what it adds to the log odds of
acting and to the log variance.

A sampler of the effects with the law held gives the slope of the exact log evidence in all numbers: each record's own part is its conditional mean, given the effects of the others. The slopes of
pieces of the records' stretches scatter, and the sum of their products is the information about the numbers. For the errors and intervals one half of a sampler's sweeps is multiplied with the other,
which leaves the sampling error out of it. Slope and information make a quadratic, and a step goes towards the numbers' mean under it and the prior. A column either hardly matters or it does, and then
its two numbers have a normal prior around 0 of some width. That mean is over every column's width and over the share of columns that matter, so none is switched off, and none is held at a width that
one round happened to like. The numbers at the end, their intervals and each column's chance to matter come from one such posterior, whose quadratic is the average over the second half of the rounds.
The prior is the same for every start."""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import log_ndtr

from sv_pgs.compiled import compiled

TRAIT = ("log odds of acting", "log variance", "log width", "log small variance")
SPREAD = np.arange(-4.5, 4.51, 0.5)
"""The nodes of the log-normal, in its widths: fewer than one record in 100,000 lies beyond the last, though at a width of 4.2 it would have a quarter of the expected variance."""
SHARES = np.exp(-0.5 * SPREAD**2) / np.exp(-0.5 * SPREAD**2).sum()
# How finely a stretch of records is cut for the information, chosen by hand: cut so that the information's own error is smallest, which its scatter between
# stretches says.
PIECES, FEWEST = 6, 25
"""How many pieces of a stretch give a slope of their own for the information, and the fewest records in one. A small cohort has more pieces a stretch, so that there are ``ENOUGH`` in all."""
# The pieces of a whole cohort for the information, chosen by hand: as many as its own error asks for, as with PIECES.
ENOUGH = 400
# How far traits lie apart in their own four numbers, chosen by hand: learn it from the traits of a cohort.
PRIOR_SPREAD = np.array([2.5, 3.0, 0.7, 3.0])
# Chosen by hand: the middle of the prior for the share of records that act, from published numbers of real traits at one density of records: learn it from the
# traits of a cohort.
ACTING = 0.0013
"""The prior's middle for the share of records that act: the geometric mean of the numbers found for real traits from which ``benchmarks.law_test`` makes its realistic ones, at 100,000 records in 35 megabases."""
# The lattice of a column's prior widths, chosen by hand: take its ends from what the information can tell apart, and its step from the error of the sum over
# it.
WIDTHS = np.concatenate([[0.01], np.exp(np.linspace(np.log(0.05), np.log(4.0), 22))])
"""Of a column's prior: the first for a column that hardly matters, the others for one that does."""
MATTERS = WIDTHS[1:] * np.exp(-0.5 * np.square(WIDTHS[1:]))
MATTERS /= MATTERS.sum()
"""Half-normal beforehand, on the even steps of the logarithm."""
SMALL = 3
"""The place of the small variance among ``TRAIT``. It is learned as a share of the level, not as a logarithm: near none of it the evidence is a straight line in the variance itself, and the logarithm would
end wherever its prior or chance puts it. Its prior is that of a column: it hardly matters or it does, as likely as not, and then it is half-normal from 0 on, with a learned width."""
FREQUENCY_SLOPE = (-0.5, 0.15)
"""The Gaussian prior, mean and standard deviation, of the slope of an effect's log prior variance per allele over log Var(genotype), which the
search for a prior bends among rare variants (``annotation_design.RARE_VARIANCE``). Published means are -0.35 over 25 traits (Schoech et al. 2019, Nat Commun
10:790) and -0.58 over 44 (Zeng et al. 2021, Nat Commun 12:1164), with .08 between traits, and none of these traits lies near 0: the width holds
the methods' difference and the traits'."""
STRUCTURAL_SPREAD = 1.5
"""The standard deviation of the Gaussian prior, centred on 0, of the log ratio of a structural variant's prior effect variance to another
record's. Published ratios lie at 9 in the median of 105 traits and from 6.6 to 61.5 in the 31 where they are significant (Nguyen et al.
2026, a preprint), so 1.5 and up to 2.7 standard deviations from 0; centred on them, traits in which structural variants are nothing special lose accuracy."""


@dataclass(frozen=True)
class Nodes:
    """The law as a loop over nodes takes it, and what its four numbers do to a node. A record's weight of a node is the node's times the record's chance to act where the node belongs to acting,
    and times 1 less the chance elsewhere; its variance per standard deviation is the node's times its own scale.

    The slope of a record's log evidence in number r is the mean over its nodes, by their weight once the record is seen, of rate + stretch x 1/2 share ((1 - share) h^2 / omega - 1), with
    ``share`` = variance omega / (1 + variance omega). For the first number, the log odds of acting, the record's own chance still comes off."""

    acting: np.ndarray
    log_scale: np.ndarray
    """[records] both"""
    acts: np.ndarray
    log_weight: np.ndarray
    log_variance: np.ndarray
    """[nodes] all three"""
    rates: np.ndarray
    stretches: np.ndarray
    """[4, nodes]: how a node's log weight and log variance change with each number of ``TRAIT``."""

    def at(self, records: np.ndarray | slice) -> Nodes:
        """The law of these records alone."""
        return replace(self, acting=self.acting[records], log_scale=self.log_scale[records])


@dataclass(frozen=True, eq=False)
class OwnColumns:
    """A trait's columns [records, columns], with an entry for every record that any trait beside it has: first the ``frequency`` [records] among its own people, and then the ``others``
    [records, columns - 1], which say the same of a record in every trait and are one array for all of them."""

    frequency: np.ndarray
    others: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.others), 1 + self.others.shape[1]

    def at(self, records: np.ndarray | slice) -> OwnColumns:
        """Those of these records alone."""
        return OwnColumns(self.frequency[records], self.others[records])

    def __getitem__(self, rows: np.ndarray | slice) -> np.ndarray:
        """Those of some records side by side."""
        return np.column_stack([self.frequency[rows], self.others[rows]])

    def __matmul__(self, numbers: np.ndarray) -> np.ndarray:
        """Record by record, so that one has the same last digits whichever others are asked for with it."""
        return self.frequency * numbers[0] + np.einsum("ij,j->i", self.others, numbers[1:])


def nodes_of(numbers: np.ndarray, columns: np.ndarray | OwnColumns, base: np.ndarray) -> Nodes:
    """``base``: what of a record's log scale is not learned."""
    own, acts, along = columns.shape[1], np.arange(1 + SPREAD.size) > 0, np.concatenate([[0.0], np.exp(numbers[2]) * SPREAD])
    odds, none = numbers[0] + columns @ numbers[4 : 4 + own], np.zeros(acts.size)
    # Keeps the logarithms of a chance and of 1 less the chance finite; no data tell so small a chance from 0.
    return Nodes(np.clip(1.0 / (1.0 + np.exp(-odds)), 1e-12, 1.0 - 1e-12), base + columns @ numbers[4 + own :], acts, np.log(np.concatenate([[1.0], SHARES])), np.where(acts, numbers[1], numbers[3]) + along,
                 np.stack([acts, none, none, none]), np.stack([none, acts, along, ~acts]))


def second_moment(law: Nodes) -> np.ndarray:
    """What a law expects of an effect's square, per standard deviation that the covariates leave [records]."""
    acting, other = (float(np.exp(law.log_weight + law.log_variance)[nodes].sum()) for nodes in (law.acts, ~law.acts))
    return np.exp(law.log_scale) * (law.acting * acting + (1.0 - law.acting) * other)


def pieces_of(stretches: int) -> int:
    """How many pieces each of so many stretches gives slopes of its own."""
    return max(PIECES, int(np.ceil(ENOUGH / stretches)))


def borders_of(records: int, pieces: int) -> np.ndarray:
    """Where each of the ``pieces`` of a region's ``records`` begins, or of fewer where they are few, and the last one's end."""
    return np.linspace(0, records, max(1, min(pieces, records // FEWEST)) + 1).astype(int)


@compiled(nogil=True)
def _add_slopes(parts, columns, borders, found):
    """found[half, piece] += the slopes in the law's own numbers and, behind them, in those of the ``columns`` for the chance to act and for the scale."""
    own, width = parts.shape[1], columns.shape[1]
    for half in range(parts.shape[0]):
        for piece in range(borders.shape[0] - 1):
            total = found[half, piece]
            for record in range(borders[piece], borders[piece + 1]):
                acting, scale = parts[half, 0, record], parts[half, 1, record] + parts[half, 3, record]
                for number in range(own):
                    total[number] += parts[half, number, record]
                for column in range(width):
                    total[own + column] += acting * columns[record, column]
                    total[own + width + column] += scale * columns[record, column]


def slopes_of(parts: np.ndarray, columns: np.ndarray, pieces: int) -> np.ndarray:
    """[halves, pieces, numbers] from a sampler's slopes of one region's records, [halves, 4, records] in the order of ``TRAIT``."""
    borders = borders_of(len(columns), pieces)
    found = np.zeros((len(parts), borders.size - 1, len(TRAIT) + 2 * columns.shape[1]))
    _add_slopes(parts, columns, borders, found)
    return found


def information(slopes: list[np.ndarray]) -> np.ndarray:
    """From the pieces' slopes, neighbours in a region counted together; one half of the sweeps against the other, which leaves the sampling error out. Not always positive: ``positive``."""
    size = slopes[0].shape[2]
    found, pieces = np.zeros((size, size)), sum(own.shape[1] for own in slopes)
    middle = sum(own.sum(axis=1) for own in slopes) / pieces
    for own in slopes:
        first, second = own - middle[:, None]
        found += first.T @ second + first[1:].T @ second[:-1] + first[:-1].T @ second[1:]
    return 0.5 * (found + found.T)


def chance_error(slopes: list[np.ndarray]) -> np.ndarray:
    """The covariance of the whole slope's sampling error, from what the two halves of the sweeps differ by in each region."""
    apart = np.stack([(own[0] - own[1]).sum(axis=0) for own in slopes])
    # The mean of two independent halves has a quarter of the variance of their difference.
    return 0.25 * apart.T @ apart


def positive(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.maximum(values, 0.0)) @ vectors.T


@dataclass(frozen=True)
class Posterior:
    mean: np.ndarray
    draws: np.ndarray
    """[draws, numbers]"""
    matters: np.ndarray
    """Each column's chance to matter."""


@compiled(nogil=True, error_model="numpy")
def _log_above(at):
    """log(2 P(z < at) exp(at^2 / 2)) of a standard normal z: the integral of exp(at s - s^2 / 2) over s > 0, over its value at ``at`` = 0."""
    if at > -5.0:
        return 0.5 * at * at + np.log(math.erfc(-at / math.sqrt(2.0)))
    # Below -5 by the tail's series, right to 1e-4 of itself: the exact one runs out of numbers there.
    return np.log(2.0 / math.sqrt(2.0 * math.pi) / -at * (1.0 - 1.0 / at**2 + 3.0 / at**4))


@compiled(nogil=True, error_model="numpy")
def _above(at, rng):
    """The mean of a normal around ``at`` with standard deviation 1, given that it is above 0, and a draw of it."""
    mean = at + 2.0 / math.sqrt(2.0 * math.pi) * np.exp(-_log_above(at))
    if at > 0.0:
        value = -1.0
        while value <= 0.0:
            value = at + rng.standard_normal()
        return mean, value
    # From an exponential with the rate that is refused least often.
    rate = 0.5 * (np.sqrt(at * at + 4.0) - at)
    while True:
        value = -np.log(1.0 - rng.random()) / rate
        if rng.random() <= np.exp(-0.5 * (value - at - rate) ** 2):
            return mean, max(value, 1e-300)


@compiled(nogil=True, error_model="numpy")
def _over_widths(matrix, pull, precision, learned, of_small, widths, matters, rng, burn, total, chosen_often, draws):
    """``burn`` sweeps and one more for each of the ``draws`` [draws, numbers] over the widths of the ``learned`` columns, each drawn with all numbers integrated out. ``precision`` [numbers]:
    1 / variance of each number's prior, in place; ``of_small``: whether the small variance's width is learned too; ``total`` gets the sum of the numbers' means and ``chosen_often`` [columns] how often a column mattered."""
    size, columns, choices = pull.size, chosen_often.size, widths.size
    share, at, log = 0.5, np.full(columns, choices // 2), np.empty(choices)
    square, small = widths**2, choices // 2
    for turn in range(-burn, draws.shape[0]):
        if of_small:
            precision[SMALL] = 1.0 / square[small]
        within = matrix.copy()
        for number in range(size):
            within[number, number] += precision[number]
        covariance = np.linalg.inv(within)
        mean = covariance @ pull
        expected = mean[SMALL]
        if of_small:
            # What the evidence says of the small variance with all else integrated out, without its own prior: -1/2 bent s^2 + drawn_to s, for s above 0.
            bent, drawn_to = max(1.0 / covariance[SMALL, SMALL] - precision[SMALL], 0.0), mean[SMALL] / covariance[SMALL, SMALL]
            for choice in range(choices):
                variance = 1.0 / (bent + 1.0 / square[choice])
                log[choice] = 0.5 * np.log(variance / square[choice]) + _log_above(drawn_to * np.sqrt(variance)) + np.log(0.5 if choice == 0 else 0.5 * matters[choice - 1])
            chances = np.cumsum(np.exp(log - log.max()))
            small = min(int(np.searchsorted(chances, rng.random() * chances[-1])), choices - 1)
            spread = np.sqrt(1.0 / (bent + 1.0 / square[small]))
            expected, value = _above(drawn_to * spread, rng)
            expected, value = spread * expected, spread * value
            # All others given this value.
            along = covariance[:, SMALL] / covariance[SMALL, SMALL]
            mean += along * (value - mean[SMALL])
            covariance -= np.outer(along, covariance[SMALL])
            covariance[SMALL], covariance[:, SMALL], covariance[SMALL, SMALL] = 0.0, 0.0, 1e-24
        for column in learned:
            # 4, 1e-9: the four numbers of TRAIT that stand before the columns'; and 1e-9 keeps the logarithms of the share finite, which with a thousand
            # columns comes so near 0 or 1 once in a million draws.
            i, j = 4 + column, 4 + (size - 4) // 2 + column
            a, b, c = covariance[i, i], 0.5 * (covariance[i, j] + covariance[j, i]), covariance[j, j]
            det = a * c - b * b
            own = 1.0 / square[at[column]]
            # The pair's evidence without its prior: E = inside - own, as eigenvalues and the pull along each eigenvector.
            p, q, r = c / det, -b / det, a / det
            first, second = p * mean[i] + q * mean[j], q * mean[i] + r * mean[j]
            half, apart = 0.5 * (p + r), np.hypot(0.5 * (p - r), q)
            angle = 0.5 * np.arctan2(q, 0.5 * (p - r))
            cos, sin = np.cos(angle), np.sin(angle)
            high, low = max(half + apart - own, 0.0), max(half - apart - own, 0.0)
            along_high, along_low = (cos * first + sin * second) ** 2, (cos * second - sin * first) ** 2
            for choice in range(choices):
                of_high, of_low = 1.0 + square[choice] * high, 1.0 + square[choice] * low
                log[choice] = 0.5 * (along_high * square[choice] / of_high - np.log(of_high) + along_low * square[choice] / of_low - np.log(of_low))
                log[choice] += np.log(1.0 - share) if choice == 0 else np.log(share * matters[choice - 1])
            chances = np.cumsum(np.exp(log - log.max()))
            chosen = min(int(np.searchsorted(chances, rng.random() * chances[-1])), choices - 1)
            if chosen != at[column]:
                # The change of the pair's own precision as a step of rank two.
                change = 1.0 / square[chosen] - own
                e, f, g = 1.0 / change + a, b, 1.0 / change + c
                det = e * g - f * f
                left_i, left_j = covariance[:, i].copy(), covariance[:, j].copy()
                to_i, to_j = (g * mean[i] - f * mean[j]) / det, (e * mean[j] - f * mean[i]) / det
                for row in range(size):
                    by_i, by_j = (g * left_i[row] - f * left_j[row]) / det, (e * left_j[row] - f * left_i[row]) / det
                    for other in range(size):
                        covariance[row, other] -= by_i * left_i[other] + by_j * left_j[other]
                    mean[row] -= left_i[row] * to_i + left_j[row] * to_j
                precision[i] = precision[j] = 1.0 / square[chosen]
                at[column] = chosen
        mattering = 0
        for column in learned:
            mattering += at[column] > 0
        share = min(max(rng.beta(1.0 + mattering, 1.0 + learned.size - mattering), 1e-9), 1.0 - 1e-9)
        if turn >= 0:
            total += mean
            total[SMALL] += expected - mean[SMALL]
            for column in range(columns):
                chosen_often[column] += at[column] > 0
            draws[turn] = mean + np.linalg.cholesky(0.5 * (covariance + covariance.T)) @ rng.standard_normal(size)
            if of_small:
                draws[turn, SMALL] = value


def posterior(matrix: np.ndarray, linear: np.ndarray, centre: np.ndarray, count: int, seed: int, spread: np.ndarray | None = None) -> Posterior:
    """The numbers where the log evidence is -1/2 x'Mx + b'x, averaged over each column's width and over the share of columns that matter, uniform beforehand. ``count`` Gibbs sweeps over the
    widths, each drawn with all numbers integrated out. ``spread``, by number: the standard deviation of its prior around ``centre`` where that is known, NaN for ``PRIOR_SPREAD``
    or, in a column, a width that is learned. A column whose spread is known counts as one that matters, and not in the share."""
    # 4, 10: a tenth of the sweeps over the widths goes before those that count, chosen by hand: end both by the sampler's own error (the four numbers of TRAIT
    # stand before the columns').
    rng, columns = np.random.default_rng(seed), (centre.size - 4) // 2
    known = np.full(centre.size, np.nan) if spread is None else spread
    learned = np.flatnonzero(np.isnan(known[4 : 4 + columns]))
    precision = np.where(np.isnan(known), np.concatenate([PRIOR_SPREAD, np.full(2 * columns, WIDTHS[WIDTHS.size // 2])]), known) ** -2.0
    total, matters, draws = np.zeros(centre.size), np.zeros(columns), np.empty((count, centre.size))
    _over_widths(np.ascontiguousarray(matrix), linear - matrix @ centre, precision, learned, bool(np.isnan(known[SMALL])), WIDTHS, MATTERS, rng, max(count // 10, 10), total, matters, draws)
    return Posterior(centre + total / count, centre + draws, matters / count)


def level_of(above: float, squares: float, per_variance: float) -> float:
    """An effect's expected variance per standard deviation, from what the squares of the standardized products are ``above`` 1 in all, the sum of all ``squares`` of correlations and what that sum adds
    to ``above`` for each unit of variance. By chance ``above`` errs by sqrt(2 ``squares``), so it is often below zero for a trait with little signal, or with all of it in a few records. This is the
    mean of what it allows, given that no variance is negative: ``above`` itself where the signal is clear, and about the error where it isn't."""
    error = np.sqrt(2.0 * squares)
    return float((above + error * np.exp(-0.5 * (above / error) ** 2 - log_ndtr(above / error)) / np.sqrt(2.0 * np.pi)) / (squares * per_variance))


def start(name: str, mean: float, columns: int) -> np.ndarray:
    """``mean``: an effect's expected variance per standard deviation."""
    # 0.003, 0.2, 0.95, 4.2, 0.05: where the learning begins, three laws chosen by hand to lie on different sides of the answer: begin at one that the products'
    # own fourth powers give.
    chance, width = {"few": (0.003, 1.0), "many": (0.2, 1.0), "wide": (0.95, 4.2)}[name]
    first = np.array([np.log(chance / (1.0 - chance)), np.log(mean / chance) - 0.5 * width**2, np.log(width), np.log(0.05 * mean)])
    return np.concatenate([first, np.zeros(2 * columns)])


class Update:
    """The law's numbers from round to round, from slopes alone: it sees neither a genotype nor a product, so every way to sample the effects can use it.

    A round runs with the law of ``numbers``. ``take`` gets the slopes of the stretches that moved in it, for each [2, pieces, numbers] (``slopes_of``, with ``pieces``), the two sets free of each
    other's sampling error, and sets the next numbers. Between two visits a stretch counts with its last slopes, as the quadratic carries them to today's numbers, however far these have gone. A step
    that left some out for that and scaled up the rest would take its information from too few pieces, where some directions have none, and which ones it took would hang on what they said. After
    ``rounds`` of them ``found`` is the posterior."""

    def __init__(self, name: str, level: float, columns: int, stretches: int, rounds: int, seed: int, acting: float = ACTING, known: np.ndarray | None = None) -> None:
        """``name``: a start (``start``). ``level``: an effect's expected variance per standard deviation. ``acting``: the prior's middle for the share of records that act. ``known``
        [2, numbers]: the middle and the standard deviation of each number's prior, NaN for one that isn't given. Then a column's width is learned around 0, and the acting records' log variance has
        its middle where they have all of the expected variance, at the middles of their share and width."""
        self.numbers, self.seed, self._level = start(name, level, columns), seed, float(np.log(level))
        # Acting records with a log-normal of width 1 and all of the expected variance: the same for every start.
        given, self.spread = (np.full(self.numbers.size, np.nan), None) if known is None else known
        share, width = acting if np.isnan(given[0]) else 1.0 / (1.0 + np.exp(-given[0])), np.nan_to_num(given[2])
        middles = np.concatenate([[np.log(share / (1.0 - share)), np.log(level / share) - 0.5 * np.exp(2.0 * width), width, 0.0], np.zeros(2 * columns)])
        self.centre = np.where(np.isnan(given), middles, given)
        self.pieces = pieces_of(stretches)
        self.by_round: list[np.ndarray] = []
        """The numbers of the law that each round ran with."""
        self.drops: list[list[float]] = []
        """Of each step: by how much the slope along it fell, by how much the information said it would, and the standard error of the first by sampling. Where the first stays far below the second the
        information is too large there, and the steps too short."""
        self.begin(stretches, rounds)

    def begin(self, stretches: int, rounds: int) -> None:
        """The law goes on from where it is for so many ``rounds``, with so many stretches that haven't said anything yet. Each gives as many ``pieces`` as before."""
        self.rounds, self.turn = rounds, 0
        self.last, self.stood = [np.zeros(0)] * stretches, np.zeros((stretches, self.numbers.size))
        self.matrix: np.ndarray | None = None
        self.late: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
        """Of each round in the second half: where it was, its slope, its information, the slope's sampling error and how many stretches moved."""
        self.before: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def _place(self, numbers: np.ndarray) -> np.ndarray:
        """The numbers with the small variance over the level in place of its logarithm, as the steps have them."""
        place = numbers.copy()
        place[..., SMALL] = np.exp(numbers[..., SMALL] - self._level)
        return place

    def _numbers(self, place: np.ndarray) -> np.ndarray:
        numbers = place.copy()
        numbers[..., SMALL] = np.log(place[..., SMALL]) + self._level
        return numbers

    def take(self, moved: Iterable[int], slopes: Iterable[np.ndarray]) -> float:
        """Sets the next numbers and gives the log evidence that the whole step there promises. The first round has to move every stretch."""
        count = 0
        self.by_round.append(self.numbers)
        stands, unit = self._place(self.numbers), np.ones(self.numbers.size)
        unit[SMALL] = stands[SMALL]
        for at, own in zip(moved, slopes, strict=True):
            self.last[at], self.stood[at] = own / unit, stands
            count += 1
        place, fresh, slope = self.stood.mean(axis=0), information(self.last), sum(part.sum(axis=1).mean(axis=0) for part in self.last)
        # 0.7, 0.3, 60: how the information is averaged over rounds and how many sweeps over the widths a step takes, chosen by hand: weigh the rounds by their
        # own errors, and end the sweeps by theirs.
        self.matrix = fresh if self.matrix is None else 0.7 * self.matrix + 0.3 * fresh
        whole = positive(self.matrix)
        step = posterior(whole, slope + whole @ place, self.centre, 60, self.seed + self.turn, self.spread).mean - stands
        here, error = slope + whole @ (place - stands), chance_error(self.last)
        gain = float(here @ step - 0.5 * step @ whole @ step)
        if self.before is not None:
            stood, there, matrix, its_error = self.before
            went = stands - stood
            self.drops.append([round(float(value), 2) for value in ((there - here) @ went, went @ matrix @ went, np.sqrt(went @ (its_error + error) @ went))])
        self.before = stands, here, whole, error
        if self.turn >= self.rounds // 2:
            self.late.append((place, slope, fresh, error, count))
            step *= 0.5
        self.numbers = self._numbers(stands + step * min(1.0, 1.0 / np.abs(step).max()))
        self.turn += 1
        return gain

    def found(self) -> dict:
        """``matrix``, ``linear`` and ``linear_error`` have the small variance over the level, all else its logarithm. The mean of the ``numbers`` that the rounds of the second half ran with, draws of them around it and each column's chance to matter. How far they scatter is from a quadratic averaged over these
        rounds: the trait's log evidence without any prior is -1/2 x'Mx + b'x at the numbers x, with M the ``matrix`` and b ``linear``. A quadratic holds only near the place where its slopes were taken, so a
        round counts for it only if the evidence at the end wouldn't tell its place from the last one; ``near`` is how many do. For the same reason its own best place isn't handed out: where the trait
        says little about a number and the rounds still have a slope, that place is hundreds of steps from any law that a round has tried. ``linear_error`` is the covariance of b's sampling error, and ``chance`` what it does to each number, over the
        number's standard deviation, which leaves it out. ``moved``: how far the numbers' mean over the last
        quarter of the rounds is from that over the quarter before, in standard errors. ``away``: how far the quadratic's own best place is from the last round's, by the number that is farthest. Beyond one step the rounds aren't at their end. ``prior`` [3, columns]: ``factors`` of the same posterior where nothing has been seen, so what an interval as wide
        as its own says is that the trait was silent. ``by_round`` [rounds, numbers]: the law that each round ran with."""
        where, slopes, matrices, errors, counts = (np.stack(values) for values in zip(*self.late))
        apart, size = where - where[-1], where.shape[1]
        near = np.einsum("ri,ij,rj->r", apart, positive(self.matrix), apart) <= size + 2.0 * np.sqrt(2.0 * size)
        whole = positive(matrices[near].mean(axis=0))
        linear = slopes[near].mean(axis=0) + whole @ where[near].mean(axis=0)
        # The sweeps over the widths for the posterior at the end, chosen by hand: end them by their own error.
        found, unseen = (posterior(*seen, self.centre, 2000, self.seed, self.spread) for seen in ((whole, linear), (np.zeros_like(whole), np.zeros_like(linear))))
        numbers = np.mean([self._place(one) for one in self.by_round[-len(where) :]], axis=0)
        draws = found.draws + (numbers - found.mean)
        draws[:, SMALL] = found.draws[:, SMALL] * (numbers[SMALL] / found.mean[SMALL])
        half = len(where) // 2
        moved = (where[half:].mean(axis=0) - where[:half].mean(axis=0)) / found.draws.std(axis=0)
        error, around = errors[near].mean(axis=0) * len(self.last) / counts[near].sum(), np.cov(found.draws.T)
        chance = np.sqrt(np.maximum(np.diag(around @ error @ around), 0.0) / np.diag(around))
        return {"numbers": self._numbers(numbers), "by_round": np.array(self.by_round), "draws": self._numbers(draws), "matters": found.matters, "matrix": whole, "linear": linear, "linear_error": error, "chance": chance, "moved": np.round(moved[:4], 2).tolist(),
                "prior": factors({"draws": unseen.draws, "matters": unseen.matters}), "near": int(near.sum()), "away": round(float(np.abs(found.mean - where[-1]).max()), 2), "drops": self.drops}


@dataclass(frozen=True)
class SavedLaw:
    """What a fit keeps of its learned law, by start. ``numbers`` [starts, numbers] are ``TRAIT`` and then what each of the ``columns``, by name, adds to the log odds of acting and to the log
    variance; ``matters`` [starts, columns] is each column's chance to matter, and ``factors`` [starts, columns, 3] what it does to the log of the expected variance per unit, with the ends of its
    95 % interval. ``prior`` [columns, 3] is the same under the prior alone, for every start: a factor whose interval is as wide wasn't learned from the trait, and a middle other than 0 is from outside. ``by_round`` [starts, rounds, numbers] are the
    laws that the rounds ran with, from the start's own to the last, one step at most from each other: the ``numbers`` are the mean of the second half of the last ones, and here is where they went if the fit hasn't settled. The
    frequency's are what comes on top of the slope of ``FREQUENCY_SLOPE``. All hold for columns less these ``means`` over these ``spreads``, and for scales less this ``level`` (``annotation_design.LawColumns``)."""

    starts: np.ndarray
    columns: np.ndarray
    means: np.ndarray
    spreads: np.ndarray
    level: np.ndarray
    numbers: np.ndarray
    matters: np.ndarray
    factors: np.ndarray
    prior: np.ndarray
    by_round: np.ndarray

    @classmethod
    def none(cls) -> SavedLaw:
        """Of a fit whose law was given: no start."""
        none = np.zeros(0, dtype="U1")
        return cls(none, none, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros((0, len(TRAIT))), np.zeros((0, 0)), np.zeros((0, 0, 0)), np.zeros((0, 0)), np.zeros((0, 0, len(TRAIT))))


def factors(found: dict) -> np.ndarray:
    """What each column does to the log of the expected variance per unit: [mean, low, high] with the 95 % interval, by column."""
    draws, count = found["draws"], found["matters"].size
    logs = draws[:, 4 : 4 + count] / (1.0 + np.exp(draws[:, :1])) + draws[:, 4 + count :]
    # The ends of the 95% interval that is reported; no fit reads them.
    return np.stack([logs.mean(axis=0), *np.quantile(logs, [0.025, 0.975], axis=0)])
