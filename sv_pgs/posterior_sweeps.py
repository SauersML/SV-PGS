"""Draws of all effects together from their posterior, by Gibbs sampling that starts at a saved fit (docs/model.md).

A fit's own law is a product over the records (``draw_laws.ProductMixtureDraws``). Its draws know nothing of LD, and they take the
learned prior and the noise as known, so an interval for anything summed over records, a person's score or the variance of a type
of variants, comes out too narrow or too wide. The draws made here are from the posterior itself:

    y | b ~ exp(-(y - X b)' P (y - X b) / (2 s)),    P = W - W C (C'W C)^+ C'W,
    b_j | node k ~ N(0, e^{d_c} V_jk) with the fit's probability of node k, for a record j of type c,
    d ~ N(m 1, TOTAL_SPREAD^2 1 1' + TYPE_SPREAD^2 I),    p(s) ~ 1 / s.

C are the covariates, under a flat prior. A quantitative trait has W = 1 on its training rows; a yes/no trait has the weights and
the response of the quadratic that touches its likelihood at the fit's predictor, and s = 1. What stays fixed is the shape of the
fitted prior: which records it expects to be large, and how its variances are spread. Its level moves, for each type on its own.

**One read of the genotypes** takes the records in pieces. A piece's fields x_j'P(y - X b) come from the samples for all chains at
once, then ``_sweep_piece`` runs SWEEPS sweeps on the piece's own matrix X'P X, then the chains' predictors follow. Given the
effects outside a piece its law depends on no more than those two, so this is Gibbs sampling in another order. Between near
copies an effect would stay where it is for thousands of sweeps, so after each sweep pairs of them propose to trade places; a piece
ends where the records on either side of its end are least alike, so that few such pairs are cut.

**Between two reads** the levels and the noise move (``_move_levels``). A type's level moves twice: with its effects held in units
of their prior's standard deviation, so that they grow with it, and with the effects themselves held. The first is fast where the
data say little about each effect and the second where they say much. Both need only the inner products of the types' predictors.

The chains start at the fit's mean. ``Drawn.mixing`` compares the spread between chains with that within them.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

import numba
import numpy as np
from numpy.typing import NDArray

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.artifact import cohort_digest, load_model, save_model, store_digest
from sv_pgs.binary_likelihood import BernoulliSites, predictive_intercept_shift
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.data import InputError, read_arrays
from sv_pgs.dosage_store import VARIANT_CLASS_LEGEND, DosageStore, VariantTable
from sv_pgs.draw_laws import SweptDraws, tile_rows
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.fit_model import COHORT_ARRAYS, cohort_seed
from sv_pgs.genotype_buffers import SIGNED_CODE_OFFSET
from sv_pgs.host_kernels import HostCodes, _launch_blas, launch
from sv_pgs.phase_timer import GB
from sv_pgs.progress import log
from sv_pgs.store_rows import StoreRowReader, finish
from sv_pgs.variant_typing import COMMUNITY_SV_MINIMUM_LENGTH

CHAINS = 16
"""The chains of a trait. They share every product with the genotypes, whose cost for each more falls with their number."""
SWEEPS = 4
WIDTH = 512
"""The most records of a piece. Its matrix takes WIDTH / 2 products of a column and a residual for each of its records, as many as
WIDTH / 2 / (2 CHAINS) reads do."""
ALIKE = 0.5
"""The squared correlation from which two records propose to trade places."""
TOTAL_RATIO = 0.1
TOTAL_SPREAD = 2.0
"""The prior of the ratio of the genetic variance to the noise, or to the logistic's variance where the trait is yes or no: its median, and
the standard deviation of its logarithm, so that 95% of it lies between .002 and 5."""
TYPE_SPREAD = 1.0
"""The prior standard deviation of a type's log level about the common one: a type's variances are within e^2 = 7 times the others', as
the fit has them, with 95%."""
SETTLING = 20
APART = 5
"""The reads before a chain's first draw and between two of its draws."""
_LOGISTIC_VARIANCE = np.pi**2 / 3.0
ROUNDS = 4
"""The rounds of moves between two reads. They cost next to nothing."""
_PEOPLE_AT_ONCE = 2048
"""The samples whose standardized genotypes a worker holds at once for a piece's matrix, in single precision: 4 MB."""


@numba.njit(parallel=True, nogil=True, cache=True)
def _gram(codes, place, means, scales, root, parts, out):
    """out = X' diag(root^2) X for the variants in the rows ``place`` of the codes; ``parts`` [tasks, p, p] holds each task's sum."""
    samples, members, tasks = root.shape[0], place.shape[0], parts.shape[0]
    for task in numba.prange(tasks):
        parts[task] = 0.0
        held = np.empty((members, _PEOPLE_AT_ONCE), dtype=np.float32)
        for start in range(task * samples // tasks, (task + 1) * samples // tasks, _PEOPLE_AT_ONCE):
            stop = min(start + _PEOPLE_AT_ONCE, (task + 1) * samples // tasks)
            values = held if stop - start == _PEOPLE_AT_ONCE else np.empty((members, stop - start), dtype=np.float32)
            for member in range(members):
                row, mean, scale = place[member], means[member], 1.0 / scales[member]
                for sample in range(start, stop):
                    values[member, sample - start] = (codes[row, sample] - mean) * scale * root[sample]
            parts[task] += np.dot(values, values.T)
    for member in numba.prange(members):
        for other in range(members):
            total = 0.0
            for task in range(tasks):
                total += parts[task, member, other]
            out[member, other] = total


@numba.njit(parallel=True, nogil=True, cache=True)
def _carry(moved, weights, trait, image, residual):
    """image += moved and residual -= weights moved, for [samples, columns]; column q has the weights of its ``trait``."""
    for sample in numba.prange(moved.shape[0]):
        for column in range(moved.shape[1]):
            image[sample, column] += moved[sample, column]
            residual[sample, column] -= weights[trait[column], sample] * moved[sample, column]


@numba.njit(parallel=True, nogil=True, cache=True, fastmath={"reassoc", "contract"})
def _sweep_piece(gram, linked, partners, starts, log_density, variance, kind, level, noise, seeds, effect, node, score):
    """SWEEPS sweeps over a piece's records in order, each chain on its own, in place: each effect and its node are drawn given all
    the others, then pairs of near copies propose to trade both.

    ``variance`` and ``log_density`` are [records, nodes], ``level`` d and ``noise`` s are the chains', and ``score`` [chains,
    records] is x_j'P(y - X b). ``linked`` are the records with ``partners``, those of ``linked``'s i-th at ``starts``[i]..[i + 1].
    A pair is proposed as often from either side of a trade, so a trade is taken with the ratio of the posterior densities."""
    records, nodes = variance.shape
    for chain in numba.prange(effect.shape[0]):
        np.random.seed(seeds[chain])
        weight, conditional, wide = np.empty((records, nodes)), np.empty((records, nodes)), np.exp(level[chain])
        term, field_of, effect_of, node_of, s = np.empty(nodes), score[chain], effect[chain], node[chain], noise[chain]
        for record in range(records):
            factor = wide[kind[record]]
            for k in range(nodes):
                spread = variance[record, k] * factor
                loading = spread * gram[record, record] / s
                weight[record, k] = log_density[record, k] - 0.5 * np.log1p(loading)
                conditional[record, k] = spread / (1.0 + loading)
        for _sweep in range(SWEEPS):
            for record in range(records):
                old = effect_of[record]
                shift = (field_of[record] + gram[record, record] * old) / s
                half, peak = 0.5 * shift * shift, -np.inf
                for k in range(nodes):
                    term[k] = weight[record, k] + half * conditional[record, k]
                    peak = max(peak, term[k])
                total = 0.0
                for k in range(nodes):
                    term[k] = np.exp(term[k] - peak)
                    total += term[k]
                reach, chosen, passed = np.random.random() * total, 0, term[0]
                while passed < reach and chosen < nodes - 1:
                    chosen += 1
                    passed += term[chosen]
                c = conditional[record, chosen]
                new = shift * c + np.sqrt(c) * np.random.standard_normal()
                effect_of[record], node_of[record] = new, chosen
                row, step = gram[record], new - old
                for other in range(records):
                    field_of[other] -= row[other] * step
            for _proposal in range(linked.shape[0]):
                place = np.random.randint(linked.shape[0])
                i = linked[place]
                j = partners[starts[place] + np.random.randint(starts[place + 1] - starts[place])]
                sign = 1.0 if gram[i, j] > 0.0 else -1.0
                b, c, k, l = effect_of[i], effect_of[j], node_of[i], node_of[j]
                step_i, step_j = sign * c - b, sign * b - c
                gain = step_i * field_of[i] + step_j * field_of[j] - step_i * step_j * gram[i, j]
                gain = (gain - 0.5 * (step_i * step_i * gram[i, i] + step_j * step_j * gram[j, j])) / s
                here_i, here_j = variance[i, k] * wide[kind[i]], variance[j, l] * wide[kind[j]]
                there_i, there_j = variance[i, l] * wide[kind[i]], variance[j, k] * wide[kind[j]]
                gain += log_density[i, l] + log_density[j, k] - log_density[i, k] - log_density[j, l]
                gain -= 0.5 * (np.log(there_i) + np.log(there_j) - np.log(here_i) - np.log(here_j))
                gain -= 0.5 * (c * c * (1.0 / there_i - 1.0 / here_j) + b * b * (1.0 / there_j - 1.0 / here_i))
                if np.log(np.random.random()) < gain:
                    for other in range(records):
                        field_of[other] -= gram[i, other] * step_i + gram[j, other] * step_j
                    effect_of[i], effect_of[j], node_of[i], node_of[j] = b + step_i, c + step_j, l, k


@numba.njit(nogil=True, cache=True)
def _slice(linear, quadratic, count, energy, mean, variance, place):
    """The next state from ``place`` of a chain whose law has the log density
    linear e^(d / 2) - quadratic e^d / 2 - count d / 2 - energy e^-d / 2 - (d - mean)^2 / (2 variance): slice sampling with
    stepping out (Neal 2003), from an interval as wide as the last term's standard deviation."""
    def height(d):
        return linear * np.exp(0.5 * d) - 0.5 * (quadratic * np.exp(d) + count * d + energy * np.exp(-d) + (d - mean) ** 2 / variance)

    width = np.sqrt(variance)
    bar = height(place) + np.log(1.0 - np.random.random())
    low = place - width * np.random.random()
    high = low + width
    while height(low) > bar:
        low -= width
    while height(high) > bar:
        high += width
    while True:
        new = low + (high - low) * np.random.random()
        if height(new) > bar:
            return new
        if new < place:
            low = new
        else:
            high = new


@numba.njit(nogil=True, cache=True)
def _move_levels(inner, against, left, energy, count, level, noise, degrees, centre, precision, seed):
    """ROUNDS rounds of moves of one chain's levels d and, where ``degrees`` is positive, its noise, in place; returns the factors its
    types' effects have grown by, and the noise.

    ``inner`` holds g_c'P g_e for the types' predictors g, ``against`` g_c'P r and ``left`` r'P r for the residual r, ``energy``
    sum_j b_j^2 / V_j over a type's records at their nodes' fitted variances, ``count`` how many they are, and ``precision`` the
    prior's inverse covariance.

    With b_c e^(-d_c / 2) held, the residual at a new d is r + g_c - t g_c with t = e^((d - d_c) / 2). With b_c held, only its
    prior's density changes. The noise's law given r is r'P r over a chi square of ``degrees``."""
    np.random.seed(seed)
    factor = np.ones(count.shape[0])
    for _round in range(ROUNDS):
        for c in range(count.shape[0]):
            variance = 1.0 / precision[c, c]
            mean = level[c] - variance * np.sum(precision[c] * (level - centre))
            now = level[c]
            new = _slice((against[c] + inner[c, c]) * np.exp(-0.5 * now) / noise, inner[c, c] * np.exp(-now) / noise, 0.0, 0.0, mean, variance, now)
            t = np.exp(0.5 * (new - now))
            left += (t - 1.0) ** 2 * inner[c, c] - 2.0 * (t - 1.0) * against[c]
            against -= (t - 1.0) * inner[:, c]
            against[c] *= t
            inner[c] *= t
            inner[:, c] *= t
            energy[c] *= t * t
            factor[c] *= t
            level[c] = _slice(0.0, 0.0, count[c], energy[c], mean, variance, new)
        if degrees > 0.0:
            noise = left / np.random.chisquare(degrees)
    return factor, noise


@numba.njit(parallel=True, nogil=True, cache=True)
def _energies(effect, node, variance, kind, out):
    """out[chain, type] = sum_j b_j^2 / V_j over a type's records, V_j the fitted variance of the record's node."""
    for chain in numba.prange(effect.shape[0]):
        out[chain] = 0.0
        for record in range(effect.shape[1]):
            out[chain, kind[record]] += effect[chain, record] ** 2 / variance[record, node[chain, record]]


@dataclass
class Trait:
    """One trait to draw for, over the people of ``Sweeps``. ``weights`` W and ``response`` y are 0 off the training rows;
    ``degrees`` is n less the covariates' rank, or 0 where the noise is held at ``noise``. ``variance`` and ``log_density``
    [records, nodes] are the fitted prior's V_jk and log probabilities, and ``effects`` its posterior means."""

    weights: F64Array
    response: F64Array
    covariates: F64Array
    noise: float
    degrees: float
    log_density: F64Array
    variance: F64Array
    effects: F64Array
    inverse: F64Array = field(init=False)

    def __post_init__(self) -> None:
        self.inverse = np.linalg.pinv(self.covariates.T @ (self.weights[:, None] * self.covariates), hermitian=True)


@dataclass
class _Piece:
    """The records ``start``..``stop``, each type's own codes among them, and each metric's matrix and products with the covariates."""

    start: int
    stop: int
    codes: HostCodes
    kinds: list[tuple[int, I64Array, HostCodes]]
    grams: list[NDArray[np.float32]]
    crosses: list[F64Array]
    linked: I64Array
    partners: I64Array
    starts: I64Array


@dataclass(frozen=True)
class Drawn:
    """A trait's draws: ``effects`` [records, draws], the covariates' coefficients given each, ``covariates`` [k, draws], and every
    chain's course after each read: its types' log levels d [reads, chains, types], its noise and its people's genetic variance."""

    effects: NDArray[np.float32]
    covariates: F64Array
    levels: F64Array
    noise: F64Array
    genetic: F64Array
    settled: int

    @cached_property
    def mixing(self) -> float:
        """The potential scale reduction of the log genetic variance over the reads after settling, each chain's two halves apart (Gelman et
        al. 2013, section 11.4): 1 where the chains agree and none still drifts. All start at one place, so a drift they share shows
        between the halves alone."""
        course = np.log(self.genetic[self.settled :])
        half = course.shape[0] // 2
        course = np.concatenate([course[:half], course[-half:]], axis=1)
        within, between = course.var(axis=0, ddof=1).mean(), course.mean(axis=0).var(ddof=1)
        return float(np.sqrt((course.shape[0] - 1) / course.shape[0] + between / within))


class Sweeps:
    """The chains of some traits on one set of people and records.

    ``codes`` [records, people] are the signed dosage codes, ``means`` and ``scales`` standardize them, and ``kind`` numbers each
    record's type. Every trait has CHAINS columns of the predictors and the residuals."""

    def __init__(self, codes: NDArray[np.int8], means: F64Array, scales: F64Array, kind: I64Array, traits: Sequence[Trait], seed: int) -> None:
        self.codes, self.means, self.scales, self.traits, self.seed = codes, means, scales, list(traits), int(seed)
        self.kind = np.asarray(kind, dtype=np.int64)
        self.kinds, self.records, self.people = int(self.kind.max()) + 1, means.shape[0], codes.shape[1]
        self.trait_of = np.repeat(np.arange(len(self.traits)), CHAINS)
        self.weights = np.array([trait.weights for trait in self.traits])
        # Traits with the same weights and covariates share their pieces' matrices.
        named = [(trait.weights.tobytes(), trait.covariates.tobytes()) for trait in self.traits]
        first = {name: named.index(name) for name in named}
        self.metrics = sorted(set(first.values()))
        self.metric_of = [self.metrics.index(first[name]) for name in named]
        self.effect = [np.tile(trait.effects, (CHAINS, 1)) for trait in self.traits]
        self.node = [np.zeros((CHAINS, self.records), dtype=np.int64) for _trait in self.traits]
        self.level = [np.zeros((CHAINS, self.kinds)) for _trait in self.traits]
        self.noise = [np.full(CHAINS, trait.noise) for trait in self.traits]
        # [types][people, columns]: each type's part of the predictors.
        self.images = [np.zeros((self.people, self.trait_of.size)) for _kind in range(self.kinds)]
        for c in range(self.kinds):
            of_kind = np.flatnonzero(self.kind == c)
            start = np.zeros((self.people, len(self.traits)))
            HostCodes(codes, self.people, means[of_kind], scales[of_kind], of_kind).accumulate(np.column_stack([trait.effects[of_kind] for trait in self.traits]), start)
            self.images[c][:] = start[:, self.trait_of]
        self.residual = np.empty((self.people, self.trait_of.size))
        self.pieces: list[_Piece] = []
        self.reads = 0
        spread = TOTAL_SPREAD**2 * np.ones((self.kinds, self.kinds)) + TYPE_SPREAD**2 * np.eye(self.kinds)
        self.precision = np.linalg.inv(spread)
        self.count = np.bincount(self.kind, minlength=self.kinds).astype(np.float64)
        # At d = 0 the fitted prior expects this genetic variance.
        self.centre = [
            float(np.log(TOTAL_RATIO * (trait.noise if trait.degrees else _LOGISTIC_VARIANCE) / np.sum(np.exp(trait.log_density) * trait.variance))) for trait in self.traits
        ]

    def _seeds(self, *place: int) -> NDArray[np.uint32]:
        return np.random.SeedSequence([self.seed, *place]).generate_state(CHAINS, dtype=np.uint32)

    def _weigh(self) -> None:
        """The residuals W (y - X b) afresh from the types' predictors."""
        fitted = np.sum(self.images, axis=0)
        for t, trait in enumerate(self.traits):
            own = slice(t * CHAINS, (t + 1) * CHAINS)
            self.residual[:, own] = trait.weights[:, None] * (trait.response[:, None] - fitted[:, own])

    def _matrix(self, codes: HostCodes, metric: int) -> tuple[F64Array, F64Array]:
        """X'P X and C'W X of a piece in one trait's metric."""
        trait, members = self.traits[self.metrics[metric]], codes.means.shape[0]
        parts, gram = np.empty((min(4 * numba.get_num_threads(), -(-self.people // _PEOPLE_AT_ONCE)), members, members)), np.empty((members, members))
        _launch_blas(_gram, codes.codes, codes.place, codes.means, codes.scales, np.sqrt(trait.weights), parts, gram)
        cross = codes.back(trait.weights[:, None] * trait.covariates).T
        return gram - cross.T @ trait.inverse @ cross, cross

    def _codes(self, places: I64Array) -> HostCodes:
        return HostCodes(self.codes, self.people, self.means[places], self.scales[places], places)

    def _piece(self, start: int) -> _Piece:
        """The piece that begins at ``start``: of the ends that leave it between a half and three quarters of WIDTH records, the one across
        which the most alike pair is least alike."""
        stop = min(start + WIDTH, self.records)
        found = [self._matrix(self._codes(np.arange(start, stop)), metric) for metric in range(len(self.metrics))]
        root = np.sqrt(np.diag(found[0][0]))
        square = np.square(found[0][0] / root[:, None] / root)
        if stop < self.records:
            across = np.maximum.accumulate(np.maximum.accumulate(square[:, ::-1], axis=1)[:, ::-1], axis=0)
            ends = np.arange(WIDTH // 2, 3 * WIDTH // 4)
            stop = start + int(ends[np.argmin(across[ends - 1, ends])])
        inside = slice(0, stop - start)
        alike = square[inside, inside] > ALIKE
        np.fill_diagonal(alike, False)
        linked, places = np.flatnonzero(alike.any(axis=1)), np.arange(start, stop)
        kind = self.kind[start:stop]
        return _Piece(
            start, stop, self._codes(places), [(int(c), np.flatnonzero(kind == c), self._codes(places[kind == c])) for c in np.unique(kind)],
            [np.ascontiguousarray(gram[inside, inside], dtype=np.float32) for gram, _cross in found],
            [np.ascontiguousarray(cross[:, inside]) for _gram, cross in found],
            linked, np.flatnonzero(alike[linked]) % (stop - start), np.concatenate([[0], np.cumsum(alike[linked].sum(axis=1))]),
        )

    def read(self) -> None:
        """One read of the genotypes, with SWEEPS sweeps of every effect of every chain, and the moves after it."""
        self._weigh()
        sums = [trait.covariates.T @ self.residual[:, t * CHAINS : (t + 1) * CHAINS] for t, trait in enumerate(self.traits)]
        start = number = 0
        while start < self.records:
            if number == len(self.pieces):
                self.pieces.append(self._piece(start))
            piece = self.pieces[number]
            records = slice(piece.start, piece.stop)
            scores = piece.codes.back(self.residual)
            change = np.empty((piece.stop - piece.start, self.trait_of.size))
            for t, trait in enumerate(self.traits):
                own, metric = slice(t * CHAINS, (t + 1) * CHAINS), self.metric_of[t]
                cross = piece.crosses[metric]
                score = np.ascontiguousarray((scores[:, own] - cross.T @ (trait.inverse @ sums[t])).T)
                before, node = self.effect[t][:, records], np.ascontiguousarray(self.node[t][:, records])
                after = before.copy()
                launch(
                    _sweep_piece, piece.grams[metric], piece.linked, piece.partners, piece.starts, trait.log_density[records], trait.variance[records],
                    self.kind[records], self.level[t], self.noise[t], self._seeds(self.reads, number, t), after, node, score,
                )
                change[:, own] = (after - before).T
                self.effect[t][:, records], self.node[t][:, records] = after, node
                sums[t] -= cross @ change[:, own]
            for c, of_kind, codes in piece.kinds:
                moved = np.zeros_like(self.residual)
                codes.accumulate(change[of_kind], moved)
                launch(_carry, moved, self.weights, self.trait_of, self.images[c], self.residual)
            start, number = piece.stop, number + 1
        self._move()
        self.reads += 1

    def _move(self) -> None:
        """The moves between two reads (``_move_levels``), and the effects and the predictors after them."""
        for t, trait in enumerate(self.traits):
            energy, seeds = np.empty((CHAINS, self.kinds)), self._seeds(self.reads, self.records, t)
            launch(_energies, self.effect[t], self.node[t], trait.variance, self.kind, energy)
            for chain in range(CHAINS):
                column = t * CHAINS + chain
                images = np.column_stack([image[:, column] for image in self.images])
                parts = np.column_stack([images, trait.response - images.sum(axis=1)])
                weighted = trait.weights[:, None] * parts
                along = trait.covariates.T @ weighted
                products = parts.T @ weighted - along.T @ trait.inverse @ along
                factor, self.noise[t][chain] = _move_levels(
                    np.ascontiguousarray(products[:-1, :-1]), np.ascontiguousarray(products[:-1, -1]), float(products[-1, -1]), energy[chain],
                    self.count, self.level[t][chain], self.noise[t][chain], trait.degrees, self.centre[t], self.precision, seeds[chain],
                )
                self.effect[t][chain] *= factor[self.kind]
                for c in range(self.kinds):
                    self.images[c][:, column] *= factor[c]

    def draw(self, settling: int, apart: int, draws: int) -> list[Drawn]:
        """``settling`` reads, then every chain's state after each ``apart`` more until there are ``draws`` of each trait."""
        each = -(-draws // CHAINS)
        kept = [np.empty((self.records, each * CHAINS), dtype=np.float32) for _trait in self.traits]
        covariates = [np.empty((trait.covariates.shape[1], each * CHAINS)) for trait in self.traits]
        levels, noises, genetics = [], [], []
        for read in range(settling + each * apart):
            self.read()
            levels.append(np.array(self.level))
            noises.append(np.array(self.noise))
            fitted = np.sum(self.images, axis=0)
            genetics.append(np.array([fitted[trait.weights > 0.0][:, t * CHAINS : (t + 1) * CHAINS].var(axis=0) for t, trait in enumerate(self.traits)]))
            place, rest = divmod(read + 1 - settling, apart)
            if place > 0 and rest == 0:
                own = slice((place - 1) * CHAINS, place * CHAINS)
                self._weigh()
                for t, trait in enumerate(self.traits):
                    kept[t][:, own] = self.effect[t].T
                    covariates[t][:, own] = trait.inverse @ (trait.covariates.T @ self.residual[:, t * CHAINS : (t + 1) * CHAINS])
        return [
            Drawn(kept[t][:, :draws], covariates[t][:, :draws], *(np.array(course)[:, t] for course in (levels, noises, genetics)), settling)
            for t in range(len(self.traits))
        ]


def _trait(
    scoring: ScoringModel, noise: float, codes: HostCodes, covariates: F64Array, target: F64Array, training: BoolArray, working_bytes: int,
) -> Trait:
    """What a saved model was fitted to. A yes/no trait's weights and response are those at the predictor's moments under the model's law."""
    law = scoring.posterior_draws
    prior = np.ascontiguousarray(np.asarray(law.log_density)[np.asarray(law.class_index)]), np.exp(np.asarray(law.log_scale)[:, None] + np.asarray(law.log_variance_grid))
    # A covariate the model doesn't adjust for has the coefficient 0 in every draw.
    used = covariates * np.any(scoring.covariate_covariance != 0.0, axis=0)
    if scoring.trait_type == TraitType.QUANTITATIVE:
        rank = np.linalg.matrix_rank(used[training])
        return Trait(training.astype(np.float64), np.where(training, target, 0.0), used, noise, float(training.sum() - rank), *prior, scoring.coefficients)
    count, step, variance = scoring.store_rows.shape[0], tile_rows(law, working_bytes), np.empty(scoring.store_rows.shape[0])
    for first in range(0, count, step):
        last = min(first + step, count)
        variance[first:last] = law.marginal_summary(first, last, scoring.coefficients[first:last])[0]
    mean = np.zeros((codes.samples, 1))
    codes.accumulate(scoring.coefficients[:, None], mean)
    spread = codes.row_squares(variance) + np.einsum("ij,jk,ik->i", covariates, scoring.covariate_covariance, covariates)
    sites = BernoulliSites.at(target, training, mean[:, 0] + covariates @ scoring.alpha, spread)
    return Trait(sites.weights, sites.response, used, 1.0, 0.0, *prior, scoring.coefficients)


def swept_scoring(
    scorings: Sequence[ScoringModel], noise: F64Array, codes: NDArray[np.int8], covariates: F64Array, targets: F64Array, training: BoolArray, kind: I64Array,
    seed: int, working_bytes: int, settling: int = SETTLING, apart: int = APART,
) -> tuple[list[ScoringModel], list[Drawn]]:
    """The models with draws of all their effects together in the place of their own laws, and the chains' courses. The scores stay.

    The models share their records, whose signed ``codes`` [records, people] these are, and ``kind`` their types; ``covariates`` has
    the intercept first, and ``targets`` and ``training`` are [people, models]."""
    first = scorings[0]
    if any(not np.array_equal(getattr(first, name), getattr(other, name)) for other in scorings[1:] for name in ("store_rows", "signed_means", "signed_scales")):
        raise ValueError("models drawn for together have the same records and standardize them alike.")
    whole = HostCodes(codes, codes.shape[1], first.signed_means, first.signed_scales)
    traits = [
        _trait(scoring, float(noise[t]), whole, covariates, targets[:, t], training[:, t], working_bytes) for t, scoring in enumerate(scorings)
    ]
    drawn = Sweeps(codes, first.signed_means, first.signed_scales, kind, traits, seed).draw(settling, apart, first.draw_count)
    swept = []
    for t, (scoring, own) in enumerate(zip(scorings, drawn)):
        shift = scoring.predictive_intercept_shift
        if scoring.trait_type == TraitType.BINARY:
            rows = training[:, t]
            moved, mean = np.zeros((codes.shape[1], own.effects.shape[1])), np.zeros((codes.shape[1], 1))
            whole.accumulate(own.effects - scoring.coefficients[:, None], moved)
            whole.accumulate(scoring.coefficients[:, None], mean)
            moved += covariates @ (own.covariates - scoring.alpha[:, None])
            spread = np.mean(moved**2, axis=1) + np.einsum("ij,jk,ik->i", covariates, scoring.covariate_covariance, covariates)
            shift = predictive_intercept_shift((mean[:, 0] + covariates @ scoring.alpha)[rows], spread[rows], targets[rows, t])
        law = {name: value for name, value in vars(scoring.posterior_draws).items() if name != "effects"}
        swept.append(replace(scoring, posterior_draws=SweptDraws(**law, effects=own.effects), covariate_draws=own.covariates, predictive_intercept_shift=shift))
    return swept, drawn


def record_kinds(table: VariantTable) -> I64Array:
    """Each record's type, by number: its class, and one more for what is shorter than an SV and neither an SNV, a repeat nor a copy number."""
    classes, shortest = np.asarray(table.variant_class).astype(np.int64), np.full(len(table.variant_class), np.nan)
    lengths = np.asarray(table.annotations.get("sv_length", shortest), dtype=np.float64)
    changes = np.abs(np.asarray(table.ref_length, dtype=np.float64) - np.asarray(table.alt_length, dtype=np.float64))
    lengths = np.where(np.isfinite(lengths), lengths, np.where(changes > 0.0, changes, np.nan))
    whole = [VARIANT_CLASS_LEGEND.index(name.value) for name in (VariantClass.SNV, VariantClass.STR_VNTR_REPEAT, VariantClass.COPY_NUMBER)]
    return np.where(~np.isin(classes, whole) & (lengths < COMMUNITY_SV_MINIMUM_LENGTH), len(VARIANT_CLASS_LEGEND), classes)


def _traits_at_once(records: int, people: int, kinds: int, nodes: int, host_bytes: int) -> int:
    """How many traits the host has room for beside every person's code of every record: each has the predictors of its chains by type, their
    residual and the products' own two, its pieces' matrices, and each record's prior, effects and nodes."""
    codes = records * people
    trait = 8 * CHAINS * people * (kinds + 3) + records * (4 * WIDTH + 16 * (nodes + CHAINS))
    if codes + trait > host_bytes:
        raise InputError(
            f"the draws need {(codes + trait) / GB:.1f} GB for {records} records of {people} people, one byte a genotype of it for the codes, and the host has "
            f"{host_bytes / GB:.1f} GB."
        )
    return (host_bytes - codes) // trait


def write_draws(store_path: str | Path, cohort_path: str | Path, model_path: str | Path, output_path: str | Path, budget: ComputeBudget) -> None:
    """``sv-pgs draws``: the model ``model_path``, which ``sv-pgs fit`` made from this store and cohort file, with draws of all its effects
    together, as the new model ``output_path``. Its scores are the same; what is drawn for is their variances and all that is said
    about groups of variants."""
    target = Path(output_path)
    if target.exists():
        raise FileExistsError(f"{target} exists; a model is never overwritten.")
    arrays, store, model = read_arrays(cohort_path, COHORT_ARRAYS), DosageStore.open(store_path), load_model(model_path)
    training = np.asarray(arrays["training"], dtype=bool)
    trained = training.any(axis=1)
    if model.provenance.cohort_digest != cohort_digest([str(name) for name in arrays["research_ids"][trained]]) or model.provenance.store_digest != store_digest(store.root):
        raise InputError(f"{model_path} was not fitted on {store_path} and the training people of {cohort_path}.")
    order = np.flatnonzero(trained)[np.argsort(arrays["store_columns"][trained])]
    covariates = np.column_stack([np.ones(order.size), np.asarray(arrays["covariates"], dtype=np.float64)[order]])
    kinds, reader = record_kinds(store.variant_table), StoreRowReader(store, np.asarray(arrays["store_columns"], dtype=np.int64)[order])
    seed, swept = cohort_seed(store_path, [str(name) for name in arrays["research_ids"]]), list(model.scoring)
    groups: dict[tuple[bytes, ...], list[int]] = {}
    for index, scoring in enumerate(model.scoring):
        groups.setdefault(tuple(getattr(scoring, name).tobytes() for name in ("store_rows", "signed_means", "signed_scales")), []).append(index)
    for models in groups.values():
        rows = model.scoring[models[0]].store_rows
        if not rows.size:
            continue
        _names, kind = np.unique(kinds[rows], return_inverse=True)
        nodes = model.scoring[models[0]].posterior_draws.log_variance_grid.shape[0]
        together = _traits_at_once(rows.size, order.size, int(kind.max()) + 1, nodes, budget.host_bytes)
        codes = np.empty((rows.size, order.size), dtype=np.int8)
        finish(reader.start(rows, codes.view(np.uint8), SIGNED_CODE_OFFSET))
        for first in range(0, len(models), together):
            part = models[first : first + together]
            found, courses = swept_scoring(
                [model.scoring[index] for index in part], model.noise_variance[part], codes, covariates, np.asarray(arrays["targets"], dtype=np.float64)[order][:, part],
                training[order][:, part], kind, seed, budget.host_bytes,
            )
            for index, scoring, course in zip(part, found, courses):
                log(f"draws: {model.model_names[index]}: {course.effects.shape[1]} draws of {rows.size} effects, the chains' spread over one's own {course.mixing:.3f}")
                swept[index] = scoring
    save_model(target, replace(model, scoring=tuple(swept)))
