"""The judge of yes/no traits: forty with a known law, the best score anybody can make of each, and ridge regression beside it.

    python -m benchmarks.yes_no_judge cohort SOURCE LAWS COHORT             the traits, on the people and records of a contest cohort; with --reference two others
    python -m benchmarks.yes_no_judge judge COHORT OUT [TRAIT ...]          the ceiling and the ridge, a json file for each trait; several jobs may share the list
    python -m benchmarks.yes_no_judge table COHORT OUT [NAME:UNIT=PLACE ...] both beside the scores of other methods, all judged alike
    python -m benchmarks.yes_no_judge compare OUT NEW[,NEW] OLD [--first]   two methods of that table, paired by trait; --first: the twelve that are fitted first

**The traits** (``TRAITS``) are fixed here, before any fit. LAWS holds the laws of evolved traits (``evolved_traits law_cohort``): how often a variant acts and how large its effect is, by its type and
frequency. Each trait has effects and noise of its own, on a liability of variance 1. COHORT has the format of ``law_test``, so whatever runs there runs here.

**The ceiling** is the exact posterior mean under the true law. A chain that fills in everybody's liability (Albert and Chib 1993) is of no use with few cases: with a share i of a measured liability's
information, a record at z looks like z / sqrt(i) once the liabilities are filled in, 19 for 5 at 1 % cases, and never lets go of its effect. This one looks at the people's answers in every step. A
record's new value is proposed from an approximation that depends on the other records alone, and accepted by the likelihood of all people, so the approximation costs time and no accuracy: for a common
record a parabola from products of records, for a rare one the likelihood of its own carriers. Effects also move between linked records.

**The ridge** is logistic, with one prior variance per dosage of Laplace's highest evidence, as ``methods.logistic_ridge``, which uses it.

**Whether the package's fit learns yes/no traits by samples** and no longer by its search is decided on these forty. The rule was written before the search had a score on any of them, by people who had seen the samples' on
twenty. At 01:20 (UTC-6) on 18 December 2026 it was changed, when 36 of the search's 40 fits had finished, by people who had read none of their accuracies: until then ``averages.learn_law`` stood for the samples. Its yes/no chains
shifted linked records wrongly at that time (``averages.yes_no`` before cefa466b), by more than a tenth for nearly every record of the two traits it was measured on, and the package's own didn't. So the package's fit decides, with the same limits, and the
rows of ``learn_law`` are shown and decide nothing.

- The fit by samples is one whose chains accept their steps by the likelihood of all people. Without that it can run away to laws far too wide.
- The samples go in if at 20, 5 and 1 % cases each their mean r2 isn't below the search's by more than one standard error of the paired difference, if over these thirty traits together their mean slope isn't further from 1, and if
  every fit gave a score and its learned law expects at most three times its trait's true variance. If they fall short at 1 % alone, that isn't decided by this rule but by the size and the cause. At .1 % the difference is shown and decides nothing.
- A search that isn't through after three hours on four processors, a limit set before its first fit, has r2 0 and is named: ``judged16_harsh``, ``judged26_sparse`` and ``judged28_sparse``, at 20, 5 and 1 % cases. The samples
  have to meet every limit with these three and without them. If the two counts disagree the verdict is open, and the three get a longer limit. This was added before anybody had read an accuracy.
- ``judged25_sparse`` stopped because 8 GB of memory were too few, which says nothing about the search. Fitted again with 27 GB it has a score.
- With ten traits a share a true loss of one standard error passes about every second time, so each difference is given with its error.

**Twelve of them come first** (``TWELVE``), because a fit by samples takes hours. This was added at 12:20 on 18 December 2026, before the package had fitted any of the forty by samples and before
anybody had read an accuracy of the search. Those of ``learn_law`` on twenty of them were known; the twelve go by kind, share and heritability alone.

- It is decided after these twelve if their mean difference in r2 is at least three times its standard error, for the samples or against them. It is decided for the samples as well if they are level: if two standard errors
  below the difference is still above -.005.
- The samples go in only if they also gave all twelve a score, their mean slope over the twelve isn't further from 1 than the search's, and no learned law expects more than three times its trait's true variance.
- Four traits are too few to judge 1 % of cases. If the samples' mean r2 is below the search's there by more than one standard error, the other traits of 1 % are fitted before anything is decided.
- In every other case the rest of the forty follow, and the rule above decides."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import resource
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr
from scipy.stats import norm

from benchmarks import contest, law_test, rare_disease, simulate
from benchmarks.evolved_traits import FREQUENCY_BINS, bins_of, types_of
from benchmarks.judge import accuracy, beyond, score_beyond
from benchmarks.law_test import CODES_PER_ALLELE, pieces

SEED = 20261218
KINDS = {"weak": "weak_20", "middle": "middle_2", "harsh": "harsh_27", "sparse": None}
"""The region whose law of the trait ``many`` a kind has: that of all other regions of its strength. ``sparse``: one record in 200 acts, with one variance per dosage."""
SHARES, HERITABILITIES = (0.2, 0.05, 0.01, 0.001), (0.05, 0.008)
CLASS = {"sv_inversion": "sv_duplication", "sv_complex": "sv_duplication", "sv_other_insertion": "sv_insertion"}
"""Classes that ``simulate`` doesn't have, and the one whose law they get."""


def traits() -> dict[str, tuple[str, float, float]]:
    """Each trait's kind, share of cases and heritability of the liability: ten of each share, five of them at each heritability, and ten of each kind."""
    drawn = [(kind, share, heritability) for kind in KINDS for share in SHARES for heritability in HERITABILITIES]
    drawn += [(kind, SHARES[(at + more) % 4], HERITABILITIES[more]) for at, kind in enumerate(KINDS) for more in range(2)]
    return {f"judged{number:02d}_{kind}": (kind, share, heritability) for number, (kind, share, heritability) in enumerate(drawn)}


TRAITS = traits()
TWELVE = tuple(f"judged{number:02d}_{kind}" for kind, numbers in (("weak", (0, 2, 4)), ("middle", (8, 10, 12)), ("harsh", (17, 18, 20)), ("sparse", (24, 27, 29))) for number in numbers)
"""Each kind once at 20, 5 and 1 % of cases, with the higher heritability, where effects are strong and a fit by samples can run away. Where the search ran out of time on that one (``judged16``, ``26`` and ``28``) it is the
one with the lower heritability, which leaves out three failures of the search."""
REFERENCE = {"reference0_middle": ("middle", 0.05, 0.05), "reference1_middle": ("middle", 0.01, 0.05)}
"""Two more, which are in no table: who builds a method may compare every record's mean with the exact one on them, with either link."""
CHAINS, FIRST, BURN, SWEEPS, THIN = 16, 200, 200, 500, 20
"""``FIRST`` sweeps find where the parabolas are drawn, which then stay; ``BURN`` more are thrown away."""
ALIKE, ROUNDS = 0.999, 6
"""Half of the chains begin without effects and half with drawn ones. They go on, ``SWEEPS`` at a time and at most ``ROUNDS`` times, until the two halves' scores have this squared correlation."""
RARE = 0.05
"""The share of people up to which a record's own carriers are asked."""
LINKED = 0.1
"""The squared correlation from which effects move."""
REACH, PER = 12.0, 128
"""Of the table of the normal distribution's logarithm: a parabola in each of ``PER`` pieces of a unit, right to 1e-8."""


# ---------------------------------------------------------------- the traits


def cohort(source: Path, laws: Path, out: Path, reference: bool) -> None:
    out.mkdir(parents=True)
    records, people = dict(np.load(source / "records.npz")), dict(np.load(source / "people.npz"))
    (out / "codes.npy").symlink_to((source / "codes.npy").resolve())
    codes, training, covariates = np.load(source / "codes.npy", mmap_mode="r"), people["training"], people["covariates"]
    names = [CLASS.get(str(name), str(name)) for name in records["class_names"]]
    records["kind"], records["class_names"] = np.array([simulate.CLASSES.index(name) for name in names])[records["kind"]], np.array(simulate.CLASSES)
    records["frequency"] = np.concatenate([codes[piece][:, training].mean(axis=1) for piece in pieces(len(codes))]) / (2 * CODES_PER_ALLELE)
    records = law_test.annotated(records, np.random.default_rng([SEED, 0]))
    spread, left = law_test.spreads(codes, covariates)
    np.savez(out / "records.npz", **records)
    np.savez(out / "people.npz", **people)
    np.savez(out / "spreads.npz", spread=spread, left=left)
    kept = {}
    for number, (name, (kind, share, heritability)) in enumerate((REFERENCE if reference else TRAITS).items()):
        rng = np.random.default_rng([SEED, 2 if reference else 1, number])
        if KINDS[kind] is None:
            weights, group, variances = np.array([[0.995, 0.005]]), np.zeros(len(codes), dtype=np.int64), np.array([0.0, 1.0])
        else:
            law = np.load(laws / KINDS[kind] / "laws" / f"{KINDS[kind]}_many.true.npz")
            weights, variances, group = law["share"], law["variance"], types_of(records["kind"]) * (len(FREQUENCY_BINS) + 1) + bins_of(records["frequency"])
        variances = variances * heritability / float((weights @ variances)[group] @ left)
        law_test.write_law(out / "laws" / f"{name}.true.npz", weights, group, variances, np.ones(len(codes)), "liability", label="true", commit="true")
        part = (np.cumsum(weights, axis=1)[group] < rng.random(len(codes))[:, None]).sum(axis=1).clip(max=variances.size - 1)
        effects = np.sqrt(variances[part]) * rng.standard_normal(len(codes))
        genetic = np.zeros(codes.shape[1])
        for piece in pieces(np.count_nonzero(effects)):
            rows = np.flatnonzero(effects)[piece]
            genetic += effects[rows] @ (codes[rows].astype(np.float32) / CODES_PER_ALLELE)
        genetic -= genetic.mean()
        values = genetic + 0.2 * covariates[:, 0] + 0.2 * covariates[:, 1] + np.sqrt(1.0 - heritability) * rng.standard_normal(genetic.size)
        kept |= {name: simulate.with_cases(values, share), f"genetic_{name}": genetic, f"slope_{name}": norm.pdf(norm.isf(share)) / values.std()}
        print("TRAIT", name, share, heritability, "acting", np.count_nonzero(effects), "cases", int(kept[name][training].sum()), f"variance {beyond(covariates, genetic).var():.4f}", flush=True)
    np.savez(out / "traits.npz", **kept)
    law_test.shared(out)


# ---------------------------------------------------------------- the ceiling

_middle = (np.arange(round(2 * REACH * PER)) + 0.5) / PER - REACH
_steep = -np.exp(norm.logpdf(_middle) - log_ndtr(-_middle))
_chance = 1.0 / (1.0 + np.exp(-_middle))
TABLES = {
    "probit": np.column_stack([log_ndtr(-_middle), _steep, 0.5 * _steep * (-_middle - _steep)]),
    "logistic": np.column_stack([-np.logaddexp(0.0, _middle), -_chance, -0.5 * _chance * (1.0 - _chance)]),
}
"""The logarithm of the chance to be a control at x, its slope and half its bend in the middle of each piece, for either link."""


@numba.njit(inline="always")
def _at(x, table):
    piece = min(max(int((x + REACH) * PER), 0), table.shape[0] - 1)
    return piece, x + REACH - (piece + 0.5) / PER


@numba.njit(nogil=True, fastmath={"reassoc", "contract", "nsz"})
def _everybody(state, height, sign, first, by_first, second, by_second, shift, table, new_state, new_height):
    """What all people's log likelihood gains if each one's liability changes by the two columns' sum and ``shift``. ``state`` is the liability less the threshold, negative for a case."""
    gain = 0.0
    for i in range(state.size):
        x = state[i] + sign[i] * (by_first * first[i] + by_second * second[i] + shift)
        piece, rest = _at(x, table)
        value = table[piece, 0] + rest * (table[piece, 1] + rest * table[piece, 2])
        new_state[i], new_height[i] = x, value
        gain += value - height[i]
    return gain


@numba.njit(nogil=True)
def _carriers(state, sign, who, much, step, table):
    """The log likelihood of a rare record's carriers with its effect changed by ``step``, its slope and its bend."""
    value = slope = bend = 0.0
    for at in range(who.size):
        i, x = who[at], sign[who[at]] * much[at]
        piece, rest = _at(state[i] + step * x, table)
        value += table[piece, 0] + rest * (table[piece, 1] + rest * table[piece, 2])
        slope += x * (table[piece, 1] + 2.0 * rest * table[piece, 2])
        bend -= 2.0 * x * x * table[piece, 2]
    return value, slope, bend


@numba.njit(nogil=True)
def _own(state, sign, who, much, effect, widest, table):
    """A rare record's likelihood as constant + a b - h b^2 / 2 beside that of no effect, around its highest place. It depends on the other records alone."""
    nothing, slope, bend = _carriers(state, sign, who, much, -effect, table)
    if slope * slope <= 4.0 * bend:
        return 0.0, slope, bend
    place, value = 0.0, nothing
    for _step in range(12):
        step = (slope - place / widest) / (bend + 1.0 / widest)
        step = min(max(step, -2.0), 2.0)
        place += step
        value, slope, bend = _carriers(state, sign, who, much, place - effect, table)
        if abs(step) < 1e-3:
            break
    return value - nothing - slope * place - 0.5 * bend * place * place, slope + bend * place, bend


@numba.njit(nogil=True)
def _change(field, column, step):
    for k in range(field.size):
        field[k] -= column[k] * step


@numba.njit(nogil=True)
def chain(codes, sign, state, effect, part, field, products, middles, axes, beside, begins, whom, muches, share, group, variance, link_begins, links, link_weights, table, sweeps, burn, thin, seed, total, draws):
    """One chain from ``state``, ``effect`` and ``part``, which it leaves at its end. ``field`` is each record's slope in the parabola of the reference, ``products`` the records' in the reference's weights,
    ``middles`` their weighted means, so that a common record moves without the constant. ``total`` gets the sum of the effects after ``burn``, ``draws`` those of every ``thin``-th sweep. Returns how many
    proposals were made and accepted: values, small steps, moves to a linked record, covariates."""
    np.random.seed(seed)
    count, people = codes.shape
    height, new_state, new_height, nobody, odds = np.empty(people), np.empty(people), np.empty(people), np.zeros(people, dtype=np.uint8), np.empty(variance.size)
    tried, taken = np.zeros(4), np.zeros(4)
    for i in range(people):
        piece, rest = _at(state[i], table)
        height[i] = table[piece, 0] + rest * (table[piece, 1] + rest * table[piece, 2])
    for sweep in range(burn + sweeps):
        for way in range(2):  # a new value given the others for every record, then a small step for each that acts
            for j in range(count):
                if products[j, j] <= 0.0 or (way == 1 and effect[j] == 0.0):
                    continue
                rare = begins[j + 1] > begins[j]
                who, much = whom[begins[j] : begins[j + 1]], muches[begins[j] : begins[j + 1]]
                old, shares, chosen = effect[j], share[group[j]], part[j]
                if way == 0:
                    if rare:
                        constant, pull, bend = _own(state, sign, who, much, old, variance[-1], table)
                    else:
                        constant, pull, bend = 0.0, field[j] + products[j, j] * old, products[j, j]
                    highest = -np.inf
                    for k in range(variance.size):
                        odds[k] = -np.inf
                        if shares[k] > 0.0:
                            odds[k] = np.log(shares[k])
                            if variance[k] > 0.0:
                                odds[k] += constant - 0.5 * np.log1p(variance[k] * bend) + 0.5 * pull * pull * variance[k] / (1.0 + variance[k] * bend)
                        highest = max(highest, odds[k])
                    whole = 0.0
                    for k in range(variance.size):
                        odds[k] = np.exp(odds[k] - highest)
                        whole += odds[k]
                    point, chosen = np.random.random() * whole, 0
                    while chosen < variance.size - 1 and point >= odds[chosen]:
                        point -= odds[chosen]
                        chosen += 1
                    new = 0.0
                    if variance[chosen] > 0.0:
                        width = variance[chosen] / (1.0 + variance[chosen] * bend)
                        new = width * pull + np.sqrt(width) * np.random.standard_normal()
                    if new == old:
                        continue
                    against = (constant + pull * new - 0.5 * bend * new * new if new != 0.0 else 0.0) - (constant + pull * old - 0.5 * bend * old * old if old != 0.0 else 0.0)
                else:
                    new = old + 1.5 * np.random.standard_normal() / np.sqrt(products[j, j] + 1.0 / variance[chosen])
                    against = 0.5 * (new * new - old * old) / variance[chosen]
                step = new - old
                if rare:
                    gain = _carriers(state, sign, who, much, step, table)[0] - _carriers(state, sign, who, much, 0.0, table)[0]
                else:
                    gain = _everybody(state, height, sign, codes[j], step / 127.0, nobody, 0.0, -step * middles[j], table, new_state, new_height)
                tried[way] += 1
                if np.log(np.random.random()) < gain - against:
                    taken[way] += 1
                    if rare:
                        for at in range(who.size):
                            i = who[at]
                            state[i] += step * sign[i] * much[at]
                            piece, rest = _at(state[i], table)
                            height[i] = table[piece, 0] + rest * (table[piece, 1] + rest * table[piece, 2])
                    else:
                        state, new_state, height, new_height = new_state, state, new_height, height
                    _change(field, products[j], step)
                    effect[j], part[j] = new, chosen
        acting = np.flatnonzero(effect)
        for _move in range(acting.size):
            place = np.random.randint(acting.size)
            j = acting[place]
            if effect[j] == 0.0 or link_begins[j + 1] == link_begins[j]:
                continue
            at = link_begins[j] + np.searchsorted(link_weights[link_begins[j] : link_begins[j + 1]], np.random.random() * link_weights[link_begins[j + 1] - 1], side="right")
            k = links[min(at, link_begins[j + 1] - 1)]
            ratio = np.sqrt(products[j, j] / products[k, k]) * (1.0 if products[j, k] > 0.0 else -1.0)
            to_k, to_j, part_j, part_k = effect[j] * ratio, effect[k] / ratio, part[j], part[k]
            if share[group[k], part_j] <= 0.0 or share[group[j], part_k] <= 0.0:
                continue
            balance = np.log(share[group[k], part_j] * share[group[j], part_k] / (share[group[j], part_j] * share[group[k], part_k])) + np.log(link_weights[link_begins[j + 1] - 1] / link_weights[link_begins[k + 1] - 1])
            balance -= 0.5 * (to_k * to_k - effect[j] ** 2) / variance[part_j]
            if effect[k] != 0.0:
                balance -= 0.5 * (to_j * to_j - effect[k] ** 2) / variance[part_k]
            else:  # the one effect there is gets a new unit
                balance += np.log(np.abs(ratio))
            by_j, by_k = to_j - effect[j], to_k - effect[k]
            tried[2] += 1
            gain = _everybody(state, height, sign, codes[j], by_j / 127.0, codes[k], by_k / 127.0, -by_j * middles[j] - by_k * middles[k], table, new_state, new_height)
            if np.log(np.random.random()) < gain + balance:
                taken[2] += 1
                state, new_state, height, new_height = new_state, state, new_height, height
                _change(field, products[j], by_j)
                _change(field, products[k], by_k)
                if effect[k] == 0.0:
                    acting[place] = k
                effect[j], effect[k], part[j], part[k] = to_j, to_k, part_k, part_j
        for axis in range(axes.shape[0]):
            step = 2.0 * np.random.standard_normal()
            tried[3] += 1
            if np.log(np.random.random()) < _everybody(state, height, sign, axes[axis], step, nobody, 0.0, 0.0, table, new_state, new_height):
                taken[3] += 1
                state, new_state, height, new_height = new_state, state, new_height, height
                _change(field, beside[axis], step)
        if sweep >= burn:
            total += effect
            if (sweep - burn) % thin == 0:
                draws[(sweep - burn) // thin] = effect
    return tried, taken, state


def weighted(dosages: np.ndarray, weight: np.ndarray, axes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The records' products in these weights of the people beside the constant, their weighted means, and their products with ``axes`` [axes, people]."""
    count, middles = len(dosages), (dosages @ weight.astype(np.float32)).astype(np.float64) / weight.sum()
    root, products, rows = np.sqrt(weight).astype(np.float32), np.empty((count, count), dtype=np.float32), list(pieces(count, 2048))
    for index, here in enumerate(rows):
        left = (dosages[here] - middles[here, None].astype(np.float32)) * root
        for there in rows[index:]:
            products[here, there] = left @ ((dosages[there] - middles[there, None].astype(np.float32)) * root).T
            products[there, here] = products[here, there].T
    beside = np.concatenate([(dosages[here] - middles[here, None].astype(np.float32)) @ (axes * weight).T.astype(np.float32) for here in rows]).T
    size = np.square(dosages[:, :: max(1, dosages.shape[1] // 2000)]).mean(axis=1) + 1e-12
    constant = np.diag(products) <= 1e-6 * weight.sum() * size
    products[constant] = products[:, constant] = 0.0
    return products, middles, beside


class Ceiling:
    """The exact posterior of one trait's effects per dosage. The chain has them times ``unit``: on a scale where the liability's noise is 1, or for the logistic link on the log odds."""

    def __init__(self, codes: np.ndarray, dosages: np.ndarray, covariates: np.ndarray, values: np.ndarray, law: law_test.Law, unit: float, workers: int, link: str = "probit") -> None:
        self.codes, self.dosages, self.workers, self.unit, self.link = codes, dosages, workers, unit, link
        self.sign, self.design = np.where(values > 0.5, -1.0, 1.0), np.column_stack([np.ones(values.size), covariates])
        order = np.argsort(law.variance)
        self.share, self.group, self.variance = np.ascontiguousarray(law.share[:, order]), law.kind, law.variance[order] * unit**2
        if not np.allclose(law.scale, law.scale[0]):
            raise ValueError("the records of a kind have one law here")
        self.variance = self.variance * law.scale[0]
        usual = np.array([np.bincount(row, minlength=256).argmax() for row in codes])
        lists = [np.flatnonzero(row != common) for row, common in zip(codes, usual, strict=True)]
        lists = [who if who.size <= RARE * values.size else who[:0] for who in lists]
        self.begins = np.cumsum([0, *map(len, lists)])
        self.whom = np.concatenate(lists).astype(np.int32)
        self.muches = np.concatenate([(codes[j, who].astype(np.float64) - usual[j]) / 127.0 for j, who in enumerate(lists)]).astype(np.float32)
        slopes = np.zeros(self.design.shape[1])
        slopes[0] = norm.ppf(values.mean()) if link == "probit" else np.log(values.mean() / (1.0 - values.mean()))
        for _step in range(50):
            slope, weight = self.answers(self.design @ slopes)
            step = np.linalg.solve((self.design * weight[:, None]).T @ self.design, self.design.T @ slope)
            slopes += step
            if np.abs(step).max() < 1e-10:
                break
        self.alone = self.design @ slopes

    def answers(self, liability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The slope of each person's log likelihood in the liability, and the bend one expects of it."""
        state = self.sign * liability
        if self.link == "logistic":
            return -self.sign / (1.0 + np.exp(-state)), 1.0 / (2.0 + np.exp(liability) + np.exp(-liability))
        return -self.sign * np.exp(norm.logpdf(state) - log_ndtr(-state)), np.exp(2 * norm.logpdf(liability) - log_ndtr(liability) - log_ndtr(-liability))

    def refer(self, liability: np.ndarray) -> None:
        """Draw the parabolas at this liability."""
        self.reference, (self.slope, self.weight) = liability, self.answers(liability)
        root = np.linalg.cholesky((self.design * self.weight[:, None]).T @ self.design)
        self.axes = np.linalg.solve(root, self.design.T)
        self.products, self.middles, self.beside = weighted(self.dosages, self.weight, self.axes)
        root = np.sqrt(np.maximum(np.diag(self.products), 1e-30))
        lists, weights = [], []
        for j, row in enumerate(self.products):
            square = np.square(row / (root * root[j]))
            square[j] = 0.0
            near = np.flatnonzero(square > LINKED)
            lists.append(near)
            weights.append(np.cumsum(np.square(square[near], dtype=np.float64)))
        self.links, self.link_weights, self.link_begins = np.concatenate(lists), np.concatenate(weights), np.cumsum([0, *map(len, lists)])

    def run(self, starts: list[tuple[np.ndarray, np.ndarray, np.ndarray]], sweeps: int, burn: int, seed: int) -> list[tuple]:
        """Every chain's sum of the effects, its draws, its counts and its end, from ``starts``: state, effects and parts."""
        def one(task: tuple[int, tuple]) -> tuple:
            number, (state, effect, part) = task
            liability = self.sign * state
            field = (self.dosages @ (self.slope - self.weight * (liability - self.reference)).astype(np.float32)).astype(np.float64)
            field -= self.middles * float(np.sum(self.slope - self.weight * (liability - self.reference)))
            total, draws = np.zeros(effect.size), np.zeros((max(1, -(-sweeps // THIN)), effect.size), dtype=np.float32)
            tried, taken, state = chain(self.codes, self.sign, state, effect, part, field, self.products, self.middles, self.axes, self.beside, self.begins, self.whom, self.muches, self.share, self.group,
                                        self.variance, self.link_begins, self.links, self.link_weights, TABLES[self.link], sweeps, burn, THIN, seed + number, total, draws)
            return total, draws, tried, taken, (state, effect, part)

        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(one, enumerate(starts)))

    def posterior(self, chains: int, first: int, burn: int, sweeps: int, seed: int, alike: Callable[[np.ndarray], float], rounds: int = 1) -> tuple[np.ndarray, np.ndarray, dict]:
        """Every chain's mean of the effects [chains, records], all their draws, and what there is to say of the chains. Every second one starts from
        effects drawn from the law. ``alike`` says from the chains' means how near the halves are."""
        rng, count, starts = np.random.default_rng(seed), self.group.size, []
        for number in range(chains):
            part, effect = np.argmin(self.variance) * np.ones(count, dtype=np.int64), np.zeros(count)
            if number % 2:
                part = (np.cumsum(self.share, axis=1)[self.group] < rng.random(count)[:, None]).sum(axis=1).clip(max=self.variance.size - 1)
                effect = np.sqrt(self.variance[part]) * rng.standard_normal(count)
            value = (effect.astype(np.float32) @ self.dosages).astype(np.float64)
            starts.append((self.sign * (self.alone + value - value.mean()), effect, part))
        self.refer(self.alone)
        found = self.run(starts, first // 2, first - first // 2, seed + 1)
        self.refer(np.mean([self.sign * end[0] for *_rest, end in found], axis=0))
        total, draws, tried, taken = np.zeros((chains, count)), [], np.zeros(4), np.zeros(4)
        for turn in range(rounds):
            found = self.run([end for *_rest, end in found], sweeps, 0 if turn else burn, seed + 1000 * (turn + 1))
            total += np.stack([one[0] for one in found])
            draws += [one[1] for one in found]
            tried, taken = tried + sum(one[2] for one in found), taken + sum(one[3] for one in found)
            near = alike(total / (sweeps * (turn + 1)))
            print(f"after {(turn + 1) * sweeps} sweeps the halves' squared correlation is {near:.5f}", flush=True)
            if near >= ALIKE:
                break
        accepted = dict(zip(("values", "steps", "moves", "covariates"), np.round(taken / np.maximum(tried, 1), 3).tolist(), strict=True))
        return total / (sweeps * (turn + 1)) / self.unit, np.concatenate(draws) / np.float32(self.unit), {"accepted": accepted, "sweeps": sweeps * (turn + 1), "best_halves_alike": near}


# ---------------------------------------------------------------- the ridge


def length(log_odds: np.ndarray, moved: np.ndarray, values: np.ndarray, slope: float, bend: float) -> float:
    """How far to go along ``moved`` to the highest logistic likelihood less ``slope`` and ``bend`` of the prior there."""
    low, high, at, first = 0.0, np.inf, 0.0, None
    for _step in range(60):
        chance = 1.0 / (1.0 + np.exp(-(log_odds + at * moved)))
        up = float(moved @ (values - chance)) - slope - at * bend
        first = up if first is None else first
        if abs(up) <= 1e-3 * abs(first) and at > 0:
            break
        low, high = (at, high) if up > 0 else (low, at)
        at += up / (float(np.square(moved) @ (chance * (1.0 - chance))) + bend)
        if not low < at < high:
            at = 0.5 * (low + high) if high < np.inf else 2.0 * low
    return at


def ridge(dosages: np.ndarray, covariates: np.ndarray, values: np.ndarray, lowest: float, highest: float) -> tuple[np.ndarray, float, np.ndarray]:
    """The effects per dosage on the log odds, their prior variance, and the constant with the covariates' effects. The variance is that of the highest evidence between ``lowest`` and ``highest``:
    Laplace's, over the covariates' effects too, with the weights of the people at each variance's own solution."""
    design, count = np.column_stack([np.ones(values.size), covariates]), len(dosages)

    def chances(log_odds: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-log_odds))

    slopes = np.zeros(design.shape[1])
    slopes[0] = np.log(values.mean() / (1 - values.mean()))
    for _step in range(50):
        chance = chances(design @ slopes)
        step = np.linalg.solve((design * (chance * (1 - chance))[:, None]).T @ design, design.T @ (values - chance))
        slopes += step
        if np.abs(step).max() < 1e-10:
            break

    def products_at(log_odds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The covariates' factor and axes in the weights at these log odds, the records' means and products with the axes, and what the covariates leave of their products."""
        weight = chances(log_odds) * (1 - chances(log_odds))
        root = np.linalg.cholesky((design * weight[:, None]).T @ design)
        axes = np.linalg.solve(root, design.T)
        products, middles, beside = weighted(dosages, weight, axes)
        products = products.astype(np.float64)
        products -= beside.T.astype(np.float64) @ beside
        return root, axes, middles, beside, products

    def factor_of(products: np.ndarray, variance: float) -> tuple[np.ndarray, bool]:
        system = products.copy().T  # as it is symmetric; this order is factored in place
        system[np.diag_indices(count)] += 1.0 / variance
        return cho_factor(system, lower=True, overwrite_a=True, check_finite=False)

    table, solved = products_at(design @ slopes), {}

    def evidence(log_variance: float) -> float:
        nonlocal table
        variance, nearest = np.exp(log_variance), min(solved, key=lambda known: abs(known - log_variance), default=None)
        effects, free = (np.zeros(count), slopes) if nearest is None else solved[nearest]
        (root, axes, middles, beside, products), last = table, None
        factor, log_odds = factor_of(products, variance), design @ free + (effects.astype(np.float32) @ dosages).astype(np.float64)
        for _step in range(200):
            left = values - chances(log_odds)
            constant, slope, rest = axes @ left, (dosages @ left.astype(np.float32)).astype(np.float64) - effects / variance, design.T @ left
            step = cho_solve(factor, slope - middles * left.sum() - beside.T @ constant, check_finite=False)
            # The products are those about the records' means, which the constant takes.
            along = np.linalg.solve(root.T, constant - beside @ step)
            along[0] -= middles @ step
            gain = float(step @ slope + along @ rest)
            if gain < 1e-5:
                break
            # The bend is that of another solution, and with few cases it grows with the effects: so each way leaves out the last one, and is gone to its highest point.
            if last is not None:
                more = max(0.0, (gain - float(step @ last[2] + along @ last[3])) / last[4])
                step, along = step + more * last[0], along + more * last[1]
            last = step, along, slope, rest, gain
            moved = design @ along + (step.astype(np.float32) @ dosages).astype(np.float64)
            far = length(log_odds, moved, values, float(effects @ step) / variance, float(step @ step) / variance)
            effects, free, log_odds = effects + far * step, free + far * along, log_odds + far * moved
        else:
            raise ValueError("the ridge's steps don't settle")
        solved[log_variance] = effects, free
        del factor, products  # each as large as the next ones
        table = None
        table = products_at(log_odds)
        volume = np.log(np.diag(table[0])).sum() + np.log(np.diag(factor_of(table[-1], variance)[0])).sum() + 0.5 * count * log_variance
        return float(volume + 0.5 * effects @ effects / variance + np.logaddexp(0, log_odds).sum() - values @ log_odds)

    best = minimize_scalar(evidence, bounds=(np.log(lowest), np.log(highest)), method="bounded", options={"xatol": 0.05}).x
    return solved[best][0], float(np.exp(best)), solved[best][1]


# ---------------------------------------------------------------- the judge


def judged(truth: np.ndarray, covariates: np.ndarray, score: np.ndarray) -> dict[str, float]:
    """``r2`` with the people's true genetic value beyond the covariates, and the slope of the truth on the score, 1 for a posterior mean and here 0 without a score."""
    r2, slope = accuracy(truth, score_beyond(covariates, score))
    return {"r2": r2, "slope": float(np.nan_to_num(slope))}


def judge(folder: Path, out: Path, names: list[str], workers: int, link: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    people, kept = np.load(folder / "people.npz"), np.load(folder / "traits.npz")
    training, covariates = people["training"], people["covariates"]
    whole = np.load(folder / "codes.npy", mmap_mode="r")
    codes, held = (np.ascontiguousarray(np.take(whole, np.flatnonzero(chosen), axis=1)) for chosen in (training, ~training))
    dosages, held, outside = codes.astype(np.float32) / CODES_PER_ALLELE, held.astype(np.float32) / CODES_PER_ALLELE, covariates[~training]
    for name in names or TRAITS:
        if (out / f"{name}.json").exists():
            continue
        try:
            (out / f"{name}.started").touch(exist_ok=False)
        except FileExistsError:  # another job has it
            continue
        (kind, share, heritability), values, began = (TRAITS | REFERENCE)[name], kept[name][training], time.perf_counter()
        truth = beyond(outside, kept[f"genetic_{name}"][~training])
        unit = 1.0 / np.sqrt(1.0 - heritability) if link == "probit" else float(kept[f"slope_{name}"]) / (share * (1.0 - share))
        row = {"trait": name, "kind": kind, "share": share, "heritability": heritability, "cases": int(values.sum()), "variance": float(truth.var())}
        effects, row["ridge_variance"], _ = ridge(dosages, covariates[training], values, 1e-6, 0.05)
        row |= {"ridge_r2": judged(truth, outside, effects @ held)["r2"], "ridge_seconds": time.perf_counter() - began}  # its slope needs the truth on the log odds: ``table``
        began, exact = time.perf_counter(), Ceiling(codes, dosages, covariates[training], values, law_test.Law(folder / "laws" / f"{name}.true.npz", None, 1.0), unit, workers, link)

        def halves(means: np.ndarray) -> list[np.ndarray]:
            return [score_beyond(outside, means[at::2].mean(axis=0) @ held) for at in (0, 1)]

        means, draws, chains = exact.posterior(CHAINS, FIRST, BURN, SWEEPS, SEED, lambda means: float(np.corrcoef(halves(means))[0, 1]) ** 2, ROUNDS)
        scores = draws @ held
        design = np.linalg.qr(np.column_stack([np.ones(len(outside)), outside]))[0].astype(np.float32)
        scores -= (scores @ design) @ design.T
        low, high = np.quantile(scores, (0.05, 0.95), axis=0)
        row |= {f"best_{key}": value for key, value in judged(truth, outside, means.mean(axis=0) @ held).items()}
        row |= {"best_halves": [judged(truth, outside, half)["r2"] for half in halves(means)], "best_expected_r2": float(np.mean(scores.mean(axis=0) ** 2) / np.mean(scores**2)), "best_in_interval": float(np.mean((low <= truth) & (truth <= high))),
                "acting": float(np.count_nonzero(draws, axis=1).mean()), **chains, "best_seconds": time.perf_counter() - began, "most_memory": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
        np.savez(out / f"{name}.npz", best=means.mean(axis=0), best_error=means.std(axis=0, ddof=1) / np.sqrt(CHAINS), ridge=effects)
        (out / f"{name}.json").write_text(json.dumps(row))
        print("ROW", json.dumps(row), flush=True)


def error_of(truth: np.ndarray, one: np.ndarray, other: np.ndarray, groups: int = 200) -> float:
    """The standard error, over the people, of the difference in r2 between two scores: by leaving out one group of people after the other."""
    sums = np.array([np.add.reduceat(both, np.arange(0, truth.size, -(-truth.size // groups))) for both in (truth**2, one**2, truth * one, other**2, truth * other)])
    left = sums.sum(axis=1, keepdims=True) - sums
    values = left[2] ** 2 / np.maximum(left[1] * left[0], 1e-300) - left[4] ** 2 / np.maximum(left[3] * left[0], 1e-300)
    return float(np.sqrt((values.size - 1) * values.var()))


def share_inside(truth: np.ndarray, score: np.ndarray, variance: np.ndarray) -> float | None:
    """``contest.in_interval``, or None if the fit left anybody without a finite variance: such an interval is missing, not missed."""
    return contest.in_interval(truth, score, variance) if np.isfinite(variance).all() else None


def table(folder: Path, out: Path, others: list[str], laws: list[str]) -> None:
    """``traits.tsv``: a row for each trait and score; a method without a score for a trait has r2 0 there and no slope, and ``expects`` is the variance that a learned law expects over the trait's true one.
    ``shares.tsv``: for each share of cases the mean r2 of each score, and its difference from the ceiling with a standard error over the traits. ``in_interval`` is the mean over the ``with_interval`` traits whose fit gave variances."""
    people, kept, ways, laws = np.load(folder / "people.npz"), np.load(folder / "traits.npz"), [other.split("=", 1) for other in others], dict(law.split("=", 1) for law in laws)
    left = np.load(folder / "spreads.npz")["left"]
    outside = ~people["training"]
    covariates, held = people["covariates"][outside], np.take(np.load(folder / "codes.npy", mmap_mode="r"), np.flatnonzero(outside), axis=1).astype(np.float32) / CODES_PER_ALLELE
    rows = []
    for name, (kind, share, heritability) in TRAITS.items():
        if not (out / f"{name}.json").exists():
            continue
        found, effects = json.loads((out / f"{name}.json").read_text()), np.load(out / f"{name}.npz")
        genetic = kept[f"genetic_{name}"]
        risk = rare_disease.risk(genetic + 0.2 * people["covariates"][:, 0] + 0.2 * people["covariates"][:, 1], np.sqrt(1.0 - heritability), share)[outside]
        truth = beyond(covariates, genetic[outside])
        sizes = {"liability": truth, "trait": truth * float(kept[f"slope_{name}"]), "log odds": beyond(covariates, np.log(risk) - np.log1p(-risk))}
        best = score_beyond(covariates, effects["best"] @ held)
        scores = {"ceiling": (best, "liability", found["best_in_interval"]), "logistic ridge": (score_beyond(covariates, effects["ridge"] @ held), "log odds", None)}
        for label, place in ways:
            way, unit, *mean = label.split(":")
            if not (path := Path(place.format(trait=name))).exists():
                print("NO SCORE", way, name)
                scores[way] = np.zeros(truth.size), unit, None
                continue
            stored = np.load(path)
            score = score_beyond(covariates, stored[mean[0] if mean else "genetic_mean"])
            inside = share_inside(sizes[unit], score, stored["genetic_variance"]) if "genetic_variance" in stored and not mean else None
            if "genetic_variance" in stored and not mean and inside is None:
                print("NO VARIANCE", way, name)
            scores[way] = score, unit, inside
        for way, (score, unit, inside) in scores.items():
            own, expects = judged(truth, covariates, score), ""
            if way in laws and (path := Path(laws[way].format(trait=name))).exists():
                slope = float(kept[f"slope_{name}"])
                expects = float(law_test.Law(path, float(kept[name][people["training"]].mean()), slope).expected @ left) / slope**2 / float(truth.var())
            rows.append({"trait": name, "kind": kind, "cases": share, "heritability": heritability, "score": way, "r2": own["r2"], "less_than_ceiling": found["best_r2"] - own["r2"], "error": error_of(truth, best, score),
                         "slope": judged(sizes[unit], covariates, score)["slope"] if score.any() else "", "in_interval": "" if inside is None else inside, "expects": expects})
    with (out / "traits.tsv").open("w") as handle:
        print(*rows[0], sep="\t", file=handle)
        for row in rows:
            print(*(f"{value:.4g}" if isinstance(value, float) else value for value in row.values()), sep="\t", file=handle)
    with (out / "shares.tsv").open("w") as handle:
        print("cases", "score", "traits", "r2", "less_than_ceiling", "error", "below_ceiling", "slope", "in_interval", "with_interval", sep="\t", file=handle)
        for share in (*SHARES, None):
            for way in dict.fromkeys(row["score"] for row in rows):
                own = [row for row in rows if row["score"] == way and share in (None, row["cases"])]
                if own:
                    gaps, inside = np.array([row["less_than_ceiling"] for row in own]), [row["in_interval"] for row in own if row["in_interval"] != ""]
                    print("all" if share is None else share, way, len(own), f"{np.mean([row['r2'] for row in own]):.4f}", f"{gaps.mean():.4f}", f"{gaps.std(ddof=1) / np.sqrt(gaps.size):.4f}" if gaps.size > 1 else "",
                          sum(row["less_than_ceiling"] > 0.005 + row["error"] for row in own), f"{np.mean([row['slope'] for row in own if row['slope'] != '']):.3f}", f"{np.mean(inside):.3f}" if inside else "", len(inside), sep="\t", file=handle)
    print((out / "shares.tsv").read_text())


def compare(out: Path, new: list[str], old: str, among: Iterable[str] = TRAITS) -> None:
    """``compare.tsv``: for each share of cases ``among`` these traits, and for all above .1 % together, the mean r2 of both, their difference with its standard error over the traits, and the mean slopes. Of several
    ``new`` ones a trait counts with their mean. ``new_expects`` is the most that a learned law expects, over the true variance. If a method gave a trait no score, the same rows follow without such traits."""
    with (out / "traits.tsv").open() as handle:
        rows = {(row["score"], row["trait"]): row for row in csv.DictReader(handle, delimiter="\t")}

    def mean(names: list[str], ways: list[str], field: str) -> np.ndarray:
        """Of the ways that have it, for each trait."""
        found = [[float(rows[way, name][field]) for way in ways if rows[way, name][field]] for name in names]
        return np.array([np.mean(values) for values in found if values])

    missing = {name for name in among if not all(rows[way, name]["slope"] for way in (*new, old))}
    with (out / "compare.tsv").open("w") as handle:
        print("counted", "cases", "traits", "new", "old", "difference", "error", "new_slope", "old_slope", "new_expects", sep="\t", file=handle)
        for left_out, share in itertools.product((set(), missing) if missing else (set(),), (*SHARES, None)):
            names = [name for name in among if name not in left_out and (TRAITS[name][1] > SHARES[-1] if share is None else TRAITS[name][1] == share)]
            if not names:
                continue
            gaps = mean(names, new, "r2") - mean(names, [old], "r2")
            print("with a score" if left_out else "all", "above .001" if share is None else share, len(names), f"{mean(names, new, 'r2').mean():.4f}", f"{mean(names, [old], 'r2').mean():.4f}", f"{gaps.mean():.4f}", f"{gaps.std(ddof=1) / np.sqrt(gaps.size):.4f}",
                  f"{mean(names, new, 'slope').mean():.3f}", f"{mean(names, [old], 'slope').mean():.3f}", f"{max((float(rows[way, name]['expects']) for way in new for name in names if rows[way, name]['expects']), default=np.nan):.3g}", sep="\t", file=handle)
    print((out / "compare.tsv").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("cohort")
    make.add_argument("--reference", action="store_true")
    for name in ("source", "laws", "out"):
        make.add_argument(name, type=Path)
    run = commands.add_parser("judge")
    run.add_argument("folder", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("traits", nargs="*")
    run.add_argument("--workers", type=int, default=16)
    run.add_argument("--link", choices=TABLES, default="probit")
    show = commands.add_parser("table")
    show.add_argument("folder", type=Path)
    show.add_argument("out", type=Path)
    show.add_argument("others", nargs="*", help="NAME:UNIT=PLACE of other methods' scores of the people outside, PLACE with {trait} in it and UNIT one of liability, log odds and trait; NAME:UNIT:MEAN=PLACE where the scores stand under MEAN and not under genetic_mean")
    show.add_argument("--laws", nargs="+", default=[], help="NAME=PLACE of the laws that a method in the table has learned")
    pair = commands.add_parser("compare")
    pair.add_argument("out", type=Path)
    pair.add_argument("new", help="a method of the table, or several with commas")
    pair.add_argument("old")
    pair.add_argument("--first", action="store_true", help="only the twelve traits that are fitted first")
    given = parser.parse_args()
    if given.command == "cohort":
        cohort(given.source, given.laws, given.out, given.reference)
    elif given.command == "judge":
        judge(given.folder, given.out, given.traits, given.workers, given.link)
    elif given.command == "table":
        table(given.folder, given.out, given.others, given.laws)
    else:
        compare(given.out, given.new.split(","), given.old, TWELVE if given.first else TRAITS)


if __name__ == "__main__":
    main()
