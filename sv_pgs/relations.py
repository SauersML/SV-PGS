"""Which of a group's yes/no traits have effects in common, drawn together with the effects themselves.

The traits stand in an order, the one that its people say most about first. At a record trait t's effect is

    b_t = sum_{e < t} a_te c_e + new_t,

c_e all that trait e passes on: what it has from others itself, and its new effects that aren't private (``piece_chains.Kin``). A relation a_te is 0, or normal around a middle with a spread. How often it isn't 0, the
middle and the spread are drawn too, so where no traits are alike next to nothing is related, and each has its own chain. What the relatives explain of a trait's expected variance is taken off its new effects, which
become rarer.

A chain of each trait makes one joint chain, with relations of its own. After every read they are drawn one after the other: from the parabola that the traits' likelihoods have about their references, and taken by the ratio
of what the likelihoods of all people really are. How many new effects of a trait act would say something about its relations too, since these leave them less room: that is left out, as in the study that the
step comes from (benchmarks/prior_study/chains_together.py)."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from sv_pgs._typing import BoolArray, F32Array, F64Array
from sv_pgs.compiled import compiled
from sv_pgs.piece_chains import PieceChains
from sv_pgs.yes_no_terms import Reference

LEAST_OWN = 1e-3
"""Of a trait's expected variance: relations that would explain more are not possible."""

PASSED_ON = 0.5
"""The chance that a new effect that acts is one that others may have too. It stays at one half: learned for each trait by itself it loses .003 (20 % cases) to .011 of r2 (.1 % cases) where a quarter of the
effects is shared, more than two standard errors in every kind of trait, and misses 3 of 10 families of relatives in place of 2 (benchmarks/results/shared_effects)."""


@compiled(nogil=True)
def _dot(first, second):
    found = 0.0
    for i in range(first.shape[0]):
        found += np.float64(first[i]) * second[i]
    return found


@compiled(nogil=True)
def _beside_covariates(score, weights, covariates, factor, out):
    """``out`` = ``score`` [people] less what the ``covariates`` [columns, people] explain of it with these ``weights``."""
    out[:] = score
    out -= (factor @ (factor.T @ (covariates @ (weights * out)))) @ covariates


@compiled(nogil=True)
def _asks(e, handed, response, weights, covariates, factors, pull, square, room):
    """What trait e passes on is final. The slope ``pull`` [e, u] and the curvature ``square`` [e, u] that the parabola of each later trait u has where it gets more of that."""
    for u in range(e + 1, handed.shape[0]):
        _beside_covariates(handed[e], weights[u], covariates, factors[u], room)
        pull[e, u], found = _dot(handed[e], response[u]), 0.0
        for i in range(room.shape[0]):
            found += weights[u, i] * room[i] * room[i]
        square[e, u] = found


@compiled(nogil=True, error_model="numpy")
def _gain(labels, weights, odds, along, step):
    """What the log likelihood of a trait's people gains where their log odds go by ``step`` times ``along``."""
    found = 0.0
    for i in range(odds.shape[0]):
        if weights[i] > 0.0:
            here, there = np.float64(odds[i]), np.float64(odds[i]) + step * along[i]
            found += labels[i] * (there - here) - max(there, 0.0) - np.log1p(np.exp(-abs(there))) + max(here, 0.0) + np.log1p(np.exp(-abs(here)))
    return found


@compiled(nogil=True, error_model="numpy")
def _explained(weight, private, likeness, own):
    """``likeness`` [traits, traits] of what traits can share, where the whole expected variance of each is 1, and the part ``own`` [traits] of it that its relatives leave to a trait's new effects."""
    for t in range(weight.shape[0]):
        inherited = 0.0
        for e in range(t):
            near = 0.0
            for other in range(t):
                near += likeness[e, other] * weight[t, other]
            likeness[t, e] = likeness[e, t] = near
        for e in range(t):
            inherited += likeness[t, e] * weight[t, e]
        own[t] = 1.0 - inherited
        likeness[t, t] = inherited + (1.0 - inherited) * (1.0 - private)


@compiled(nogil=True, error_model="numpy")
def _drawn(weight, handed, response, odds, labels, weights, covariates, factors, private, often, centre, spread, seed):
    """Draws the relations ``weight`` [traits, traits] in place, one after the other. ``handed`` [traits, people] are the scores of all that each trait passes on; they, the slopes ``response`` of the traits'
    log likelihoods in people's log odds and these ``odds`` [traits, people] follow. A trait's relations are all drawn before others can have what it passes on."""
    np.random.seed(seed)
    traits, people = odds.shape
    along, likeness, own, whole, trial = np.empty((traits, people)), np.zeros((traits, traits)), np.empty(traits), np.linalg.inv(np.eye(traits) - weight), weight.copy()
    pull, square = np.zeros((traits, traits)), np.zeros((traits, traits))
    base = np.log(often / (1.0 - often)) - 0.5 * centre * centre / spread
    for t in range(1, traits):
        _asks(t - 1, handed, response, weights, covariates, factors, pull, square, along[0])
        for e in range(t):
            now, slope, curvature = weight[t, e], 0.0, 0.0
            for u in range(t, traits):
                slope += whole[u, t] * pull[e, u]
                curvature += whole[u, t] ** 2 * square[e, u]
            shrunk = spread / (1.0 + spread * curvature)
            value = (slope + curvature * now + centre / spread) * shrunk
            chance = 1.0 / (1.0 + np.exp(min(-(base + 0.5 * np.log(shrunk / spread) + 0.5 * value * value / shrunk), 700.0)))
            there = value + np.sqrt(shrunk) * np.random.standard_normal() if np.random.random() < chance else 0.0
            step = there - now
            if step == 0.0:
                continue
            trial[t, e] = there
            _explained(trial, private, likeness, own)
            taken = own.min() >= LEAST_OWN
            if taken:
                gain = 0.5 * step * step * curvature - step * slope
                for u in range(t, traits):
                    if whole[u, t] != 0.0:
                        _beside_covariates(handed[e], weights[u], covariates, factors[u], along[u])
                        gain += _gain(labels[u], weights[u], odds[u], along[u], step * whole[u, t])
                taken = gain >= 0.0 or np.random.random() < np.exp(gain)
            if not taken:
                trial[t, e] = now
                continue
            weight[t, e] = there
            for u in range(t, traits):
                if whole[u, t] != 0.0:
                    size = step * whole[u, t]
                    for i in range(people):
                        odds[u, i] += size * along[u, i]
                        response[u, i] -= size * weights[u, i] * along[u, i]
                        handed[u, i] += np.float32(size) * handed[e, i]
                    for other in range(t):
                        pull[other, u] = _dot(handed[other], response[u])
            down = step * whole[:, t]
            for u in range(t, traits):
                if down[u] != 0.0:
                    whole[u] += down[u] * whole[e]


class Relations:
    """The relations of ``chains``' traits, all of them yes/no ones with these ``labels`` [traits, people], of whom those with a ``references`` weight count. Trait t's chain m is one of joint chain m."""

    def __init__(self, chains: PieceChains, labels: F64Array, references: dict[int, Reference], covariates: F64Array, seed: int) -> None:
        self._chains, self._seed, self._reads = chains, seed, 0
        self._traits = np.unique(chains.names[:, 0])
        information = np.array([references[int(trait)].weights.sum() for trait in self._traits])
        self.order = np.argsort(-information, kind="stable")
        """The traits by what their people say, as places in ``labels``."""
        self._of = np.array([np.flatnonzero(chains.names[:, 0] == trait) for trait in self._traits[self.order]])  # [traits, joint chains]
        count, traits = self._of.shape[1], self._traits.size
        self.weight, self._private = np.zeros((count, traits, traits)), 1.0 - PASSED_ON
        # Before the data each trait has about one relative, with a weight of .5.
        self.often, self.centre, self.spread = np.full(count, 1.0 / traits), np.zeros(count), np.full(count, 0.25)
        self._labels, self._covariates = labels[self.order], np.ascontiguousarray(covariates.T)
        self.about(references)
        self._tell()

    def about(self, references: dict[int, Reference]) -> None:
        """What the likelihoods are written about from now on, as ``PieceChains.write_about`` has it."""
        own = [references[int(trait)] for trait in self._traits[self.order]]
        self._weights, self._factors = np.stack([one.weights for one in own]), np.stack([one.factor for one in own])

    def _tell(self) -> None:
        """The chains have the relations as they stand."""
        chains, traits = self._chains.names.shape[0], self._traits.size
        follows, left, own, likeness = np.zeros((chains, chains)), np.empty(chains), np.empty(traits), np.empty((traits, traits))
        for m, weight in enumerate(self.weight):
            likeness[:] = 0.0
            _explained(weight, self._private, likeness, own)
            here = self._of[:, m]
            follows[np.ix_(here, here)] = np.linalg.inv(np.eye(traits) - weight) - np.eye(traits)
            left[here] = own
        self._chains.relate(follows, np.full(chains, PASSED_ON), left)

    def draw(self, learn: bool = True) -> None:
        """All relations once, given the effects as they stand. ``learn``: how often a relation isn't 0, the middle and the spread too."""
        traits = self._traits.size
        predictors = np.stack([self._chains.predictors(int(trait)) for trait in self._traits[self.order]])  # [traits, joint chains, people]
        counts: BoolArray = self._weights > 0.0

        def one(m: int) -> None:
            seeds, weight = np.random.SeedSequence([self._seed, self._reads, m]).generate_state(2), self.weight[m]
            handed: F32Array = np.ascontiguousarray(np.linalg.inv(np.eye(traits) - weight) @ self._chains.handed[:, self._of[:, m]].T, dtype=np.float32)
            response = np.where(counts, self._chains.pulls(self._of[:, m]), 0.0)
            _drawn(weight, handed, response, np.where(counts, predictors[:, m], 0.0), self._labels, self._weights, self._covariates, self._factors, self._private, self.often[m], self.centre[m], self.spread[m],
                   int(seeds[0]))
            if learn:
                self._learn(m, np.random.default_rng(seeds[1]))

        with threadpool_limits(1, user_api="blas"), ThreadPoolExecutor(min(len(os.sched_getaffinity(0)), self.weight.shape[0])) as pool:
            list(pool.map(one, range(self.weight.shape[0])))
        self._reads += 1
        self._tell()

    def _learn(self, m: int, random: np.random.Generator) -> None:
        related, traits = self.weight[m][self.weight[m] != 0.0], self._traits.size
        count, total = related.size, related.sum()
        self.often[m] = np.clip(random.beta(1.0 + count, traits - 1.0 + traits * (traits - 1) // 2 - count), 1e-12, 1.0 - 1e-12)
        self.spread[m] = 0.5 * (0.25 + np.square(related).sum() - total**2 / (1.0 + count)) / random.gamma(0.5 * (1.0 + count))
        self.centre[m] = total / (1.0 + count) + np.sqrt(self.spread[m] / (1.0 + count)) * random.standard_normal()
