"""Scores for traits that evolved (``benchmarks/evolve.py``), beside the same traits with that history taken away.

    uv run --with msprime python -m benchmarks.evolved_traits fit --genomes GENOMES --strengths middle --seeds 0 8 --plan main --workers 8 --out fits.jsonl

A **trait** is one of ``evolve.TRAITS`` in one of three forms:

- ``evolved``: each variant has the effect that the simulation gave it.
- ``tiny10``, ``tiny30``, ``tiny60``, ``tiny30function``, ``tiny30flat``: the effects of ``evolved``, and beside them a tiny one in every record; together these carry that percentage of the genetic
  variance (``TINY``). The heritability, the people and the random numbers are those of ``evolved``, which is the same trait with 0%.
- ``shuffled``: the same effects dealt out again among the variants of the same type. Which effects there are stays, and that rare variants have
  the large ones goes.
- ``drawn``: effects as our other simulations set them. 1% of the variants and 10% of the structural ones are causal, normal, with a variance per
  allele of (2p(1 - p))^-0.38, ten times that for a structural one.

Every form is scaled to the same heritability in Europeans. The genetic value counts every variant, also those too rare to be given to a method.

The **scores**: SV-PGS as shipped, and without the structural variants (``without_svs``); ridge regression; the exact posterior mean under the true relation of size, frequency and type and the true noise
(``best``), that without the structural variants (``best_without_svs``), and under the same relation without frequency (``best_no_frequency``); LDpred2 and MegaPRS, each as it is usually run, on
variants with a frequency of 1% or more, and once on all (``ldpred2_rare``, ``megaprs_rare``). A yes/no trait also has SV-PGS with the true relation given (``given``, ``given_without_svs``). A measured
trait has not: a law given to its fit has one shape for all records, and the true relation has another for each type and frequency. The true relation is that of all other seeds' regions together (``Relation``), for ``shuffled`` traits the one
without frequency.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import gzip
import json
import os
import re
import tempfile
import time
import traceback
from collections.abc import Iterator, Mapping, Sequence, Set
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numba
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr, ndtri
from scipy.stats import norm

from benchmarks import judge, profile_log, side_by_side
from benchmarks.evolve import GROUPS, LENGTH, SAMPLE, SEED, STRENGTHS, TRAITS
from benchmarks.machine import peak_gb, provenance
from benchmarks.prior_study.ceiling import _change, _weigh, linked
from benchmarks.prior_study.exact_reml import fit_exact_gaussian
from benchmarks.run_commit import store as write_store
from benchmarks.simulate import CLASSES, CODES_PER_ALLELE

if TYPE_CHECKING:
    from sv_pgs.fast_scoring import ScoringModel

HOME = "European"
TEST = {"African": 3_000, "European": 5_000, "East Asian": 3_000, "admixed": 3_000}
"""People held out in each group: the last ones of its sample."""
FEWEST_COPIES = 20
"""A record is given to the methods if both its alleles have so many copies in the people in training."""
SVS = 4
"""The first of ``simulate.CLASSES`` that is structural."""
DRAWN_CAUSAL, DRAWN_SV_CAUSAL, DRAWN_SV_RATIO, DRAWN_POWER = 0.01, 0.1, 10.0, -0.38
TINY = {"tiny10": (0.1, "frequency"), "tiny30": (0.3, "frequency"), "tiny60": (0.6, "frequency"), "tiny30function": (0.3, "function"), "tiny30flat": (0.3, "flat")}
"""The forms with a tiny effect in every record: the share of the genetic variance that these carry together, and what their size goes by. ``frequency``: normal, with a variance per allele of
(2p(1 - p))^-0.38, as published for people (Schoech et al. 2019). ``function``: that, and ``EXON_FOLD`` times as much in exons. ``flat``: every record explains the same on average, however rare it is."""
EXON_FOLD = 7.5
"""How many times the average variant's heritability one in an exon has, about, by what is published for people."""
WORKS = ("nothing", "exon", "other")
"""What a place of the region does: nothing, coding, or any other work. The annotations tell exons alone; the distance to a gene says no more, because the other elements lie anywhere."""
KNOWN = {"best_exons": (1,), "best_elements": (1, 2)}
"""The exact posteriors that know more than type and frequency: whether a record lies in an exon, the most that a law can learn from the annotations here, and whether in any place that works,
the most that a perfect map could tell."""
SMALL_TYPES = 2
"""``types_of``: so many come before the structural ones."""
FREQUENCY_BINS = (0.003, 0.01, 0.03, 0.1)
"""Edges in the minor allele frequency. The relation has its own effect sizes in each, for each of five types."""
SPACING, NODES, BELOW = 1.0, 10, 24
"""The relation's lattice of log variances per allele: ``NODES`` steps down from its top, and a node without effect ``BELOW`` steps down."""
CHAINS, BURN, SWEEPS = 2, 500, 2_500
MEMORY = 6_000_000_000


@dataclasses.dataclass(frozen=True)
class People:
    """Some of a region's people with all their records and genetic values. The first ``training`` of them train."""

    genotypes: np.ndarray
    """uint8 [records, people]"""
    records: dict[str, np.ndarray]
    effects: dict[str, np.ndarray]
    """Each form of each trait, scaled: the effects per allele of ``records``."""
    genetic: dict[str, np.ndarray]
    """Each form of each trait: [people, 2], what the structural variants add to a person's genetic value and what the others do."""
    scale: dict[str, float]
    """What the simulation's effects were multiplied by."""
    group: np.ndarray
    training: int
    covariates: np.ndarray
    unseen: dict[str, float]
    """The share of the genetic variance in Europeans that is in variants too rare to be records."""
    tiny: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)
    """Of each form in ``TINY``: the variance per allele that each record's tiny effect was drawn with."""


def elements_of(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """[elements, 2]: where each exon of a region begins and ends, and the same for its other working elements, each in the order of the places."""
    with open(folder / "elements.csv") as handle, open(folder / "units.csv") as other:
        gene = [row["gene"] == "1" for row in csv.DictReader(other)]
        rows = sorted((int(row["start"]), int(row["end"]) + 1, gene[int(row["unit"])]) for row in csv.DictReader(handle))
    return tuple(np.array([row[:2] for row in rows if row[2] == exon]).reshape(-1, 2) for exon in (True, False))


def ends_of(position: np.ndarray, kind: np.ndarray, size: np.ndarray) -> np.ndarray:
    """The last place that a variant takes away: a deletion has a length on the reference, all others have a place."""
    return position + np.where(kind == SVS, np.maximum(size, 1), 0)


def works_of(folder: Path, position: np.ndarray, kind: np.ndarray, size: np.ndarray) -> np.ndarray:
    """What of the region each variant lies in: ``WORKS``, an exon before anything else."""
    last, found = ends_of(position, kind, size), np.zeros(position.size, dtype=np.int64)
    for work, elements in ((2, elements_of(folder)[1]), (1, elements_of(folder)[0])):
        first = np.searchsorted(elements[:, 1], position)  # the first that doesn't end before the variant begins; they don't overlap
        touched = first < len(elements)
        touched[touched] = elements[first[touched], 0] <= last[touched]
        found[touched] = work
    return found


def region(folder: Path, seed: int, train: Mapping[str, int], heritability: float) -> People:
    """The people of one region: ``train`` of each group, and ``TEST``."""
    import tskit

    rng = np.random.default_rng([SEED, seed, 2])
    trees, sites = tskit.load(folder / "people.trees"), dict(np.load(folder / "sites.npz"))
    owners = trees.individuals_nodes
    home = trees.tables.nodes.population[owners[:, 0]]
    chosen, group = [], []
    for part, counts in (("train", train), ("test", TEST)):
        for place, name in enumerate(GROUPS):
            members = np.flatnonzero(home == place + 1)
            taken = members[: counts.get(name, 0)] if part == "train" else members[members.size - counts[name] :]
            chosen.append(taken)
            group.append(np.full(taken.size, place))
    training, chosen, group = sum(train.values()), np.concatenate(chosen), np.concatenate(group)
    mixed = np.concatenate([rng.permutation(training), training + np.arange(group.size - training)])  # the order of those in training says nothing
    chosen, group = chosen[mixed], group[mixed]
    if np.unique(chosen).size < chosen.size:
        raise ValueError("a person would be in training and held out")
    nodes = owners[chosen].ravel()
    trees = trees.simplify(nodes, filter_sites=False)
    samples = trees.samples()
    copies = np.rint(trees.sample_count_stat([samples[: 2 * training], samples], lambda count: count, 2, windows="sites", polarised=True, span_normalise=False, strict=False)).astype(np.int64)
    varies = (copies[:, 1] > 0) & (copies[:, 1] < samples.size)
    record = np.minimum(copies[:, 0], 2 * training - copies[:, 0]) >= FEWEST_COPIES
    acting = varies & np.any([sites[trait] != 0 for trait in TRAITS], axis=0)
    wanted = record | acting
    trees = trees.delete_sites(np.flatnonzero(~wanted))
    genotypes = np.empty((int(wanted.sum()), chosen.size), dtype=np.uint8)
    for variant in trees.variants(copy=False):
        genotypes[variant.site.id] = variant.genotypes[0::2] + variant.genotypes[1::2]
    sites = {name: values[wanted] for name, values in sites.items()}
    record, structural = record[wanted], sites["kind"] >= SVS
    frequency = copies[wanted, 0] / (2 * training)
    raw = {f"{trait}_evolved": sites[trait] for trait in TRAITS}
    for trait in TRAITS:  # among the records: those too rare to be one keep theirs
        dealt = sites[trait].copy()
        for kinds in ((0,), (1, 2), (4,), (5,), (6,)):
            members = np.flatnonzero(record & np.isin(sites["kind"], kinds))
            dealt[members] = dealt[rng.permutation(members)]
        raw[f"{trait}_shuffled"] = dealt
    raw["drawn"] = np.where(record, drawn(structural, frequency, rng), 0.0)
    genetic, effects, scale, unseen = {}, {}, {}, {}
    at_home = group == GROUPS.index(HOME)
    for name, values in raw.items():
        parts = np.column_stack([values[side].astype(np.float32) @ genotypes[side] for side in (structural & (values != 0), ~structural & (values != 0))]).astype(np.float64)
        variance = parts.sum(axis=1)[at_home].var()
        if variance == 0:
            continue
        rare = values[~record].astype(np.float32) @ genotypes[~record][:, at_home]
        scale[name], unseen[name] = np.sqrt(heritability / variance), float(np.cov(rare, parts.sum(axis=1)[at_home])[0, 1] / variance)
        genetic[name] = scale[name] * (parts - parts[at_home].mean(axis=0))
        effects[name] = scale[name] * values[record]
    kept = {name: values[record] for name, values in sites.items()} | {"frequency": frequency[record]}
    sizes, kind = np.maximum(kept["size"], 1), kept["kind"]
    loses = np.isin(kind, (1, 4))
    with open(folder / "recombination.csv") as handle:
        rows = [(float(row["rate"]), int(row["end"]) + 1) for row in csv.DictReader(handle)]
    ends = np.array([0, *(end for _, end in rows)])
    along = 100 * np.concatenate([[0], np.cumsum(np.diff(ends) * [rate for rate, _ in rows])])
    exons, last = elements_of(folder)[0], ends_of(kept["position"], kind, sizes)
    apart = np.maximum(np.maximum(exons[:, 0] - last[:, None], kept["position"][:, None] - exons[:, 1]), 0).min(axis=1)
    records = kept | {
        "chromosome": np.ones(kind.size, dtype=np.int64), "place": kept["position"], "position": np.maximum.accumulate(np.floor(kept["position"]).astype(np.int64)) + 1,
        "centimorgans": np.interp(kept["position"], ends, along), "ref_length": np.where(loses, sizes + 1, 1), "alt_length": np.where(loses, 1, sizes + 1), "sv_length": sizes,
        "quality": np.ones(kind.size), "log_tss_distance": np.log10(1.0 + apart), "in_exon": (apart == 0).astype(float), "in_gene": (apart < 10_000).astype(float), "works": works_of(folder, kept["position"], kind, sizes),
        "class_names": np.array(CLASSES), "annotation_names": np.array(["log_tss_distance", "in_exon", "in_gene"]),
    }
    covariates = np.column_stack([rng.normal(size=chosen.size), rng.integers(0, 2, chosen.size).astype(float)])
    if len(train) > 1:  # the groups differ in their mean genetic value, and everybody knows a person's group
        covariates = np.column_stack([covariates, *(group == GROUPS.index(name) for name in train if name != HOME)])
    return People(genotypes[record], records, effects, genetic, scale, group, training, covariates, unseen)


def add_tiny(people: People, seed: int, name: str, heritability: float) -> None:
    """Puts the trait ``name``, of a form in ``TINY``, beside the evolved one that it is made from. All forms of a trait have the same random numbers, and none of these is one that ``region`` draws. ``unseen``
    leaves out how the tiny effects go together by chance with the variants that are too rare to be records."""
    trait, _, form = name.partition("_")
    (part, by), whole = TINY[form], f"{trait}_evolved"
    if whole not in people.genetic:
        return
    records, home = people.records, people.group == GROUPS.index(HOME)
    diversity, structural = 2 * records["frequency"] * (1 - records["frequency"]), records["kind"] >= SVS
    variance = {"frequency": diversity**DRAWN_POWER, "function": diversity**DRAWN_POWER * np.where(records["in_exon"] > 0, EXON_FOLD, 1.0), "flat": 1 / diversity}[by]
    effects = np.sqrt(variance) * np.random.default_rng([SEED, seed, 5, *trait.encode()]).standard_normal(variance.size)
    parts = np.column_stack([effects[side].astype(np.float32) @ people.genotypes[side] for side in (structural, ~structural)]).astype(np.float64)
    parts -= parts[home].mean(axis=0)
    tiny, large = np.sqrt(part * heritability / parts[home].sum(axis=1).var()), np.sqrt(1 - part)
    genetic = large * people.genetic[whole] + tiny * parts
    both = np.sqrt(heritability / genetic[home].sum(axis=1).var())  # the two parts go together a little by chance
    people.genetic[name], people.effects[name] = both * genetic, both * (large * people.effects[whole] + tiny * effects)
    people.scale[name], people.unseen[name], people.tiny[name] = both * large * people.scale[whole], (both * large) ** 2 * people.unseen[whole], (both * tiny) ** 2 * variance


def drawn(structural: np.ndarray, frequency: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Effects as our other simulations set them."""
    causal = rng.random(frequency.size) < np.where(structural, DRAWN_SV_CAUSAL, DRAWN_CAUSAL)
    spread = np.where(causal, np.where(structural, DRAWN_SV_RATIO, 1.0) * np.clip(2 * frequency * (1 - frequency), 1e-6, None) ** DRAWN_POWER, 0.0)
    return np.sqrt(spread) * rng.standard_normal(frequency.size)


def types_of(kind: np.ndarray) -> np.ndarray:
    """Single letters, short indels, and each class of structural variants."""
    return np.select([kind == 0, kind < SVS], [0, 1], kind - 2)


def bins_of(frequency: np.ndarray) -> np.ndarray:
    return np.digitize(np.minimum(frequency, 1 - frequency), FREQUENCY_BINS)


@dataclasses.dataclass(frozen=True)
class Relation:
    """How large effects are at each frequency and for each type: the law of a trait's effects in the regions of all other seeds, before scaling."""

    top: float
    """The log variance per allele of the last node."""
    weights: np.ndarray
    """[types x bins, 1 + NODES]: the share of records without an effect, and at each node of variance."""
    works: np.ndarray
    """[small or structural, 1 + NODES, WORKS]: where the records without an effect and those at each node lie."""

    @classmethod
    def of(cls, folders: Sequence[Path], trait: str, by_frequency: bool) -> Relation:
        kinds, bins, effects, works = [], [], [], []
        for number, folder in enumerate(folders):
            with np.load(folder / "sites.npz") as sites:
                people = 2 * SAMPLE[HOME]
                copies = sites["copies"][:, GROUPS.index(HOME)]
                seen = np.minimum(copies, people - copies) >= FEWEST_COPIES / 2
                kinds.append(sites["kind"][seen])
                bins.append(bins_of(copies[seen] / people))
                works.append(works_of(folder, *(sites[name][seen] for name in ("position", "kind", "size"))))
                effects.append(sites[trait][seen] if trait in TRAITS else drawn(kinds[-1] >= SVS, copies[seen] / people, np.random.default_rng([SEED, number, 4])))
        kinds, bins, effects, works = types_of(np.concatenate(kinds)), np.concatenate(bins), np.concatenate(effects), np.concatenate(works)
        top = float(2 * np.log(np.abs(effects).max()))
        nodes = top - SPACING * np.arange(NODES - 1, -1, -1)
        weights = np.zeros((5 * (len(FREQUENCY_BINS) + 1), 1 + NODES))
        for group in range(weights.shape[0]):
            members = (kinds == group // (len(FREQUENCY_BINS) + 1)) & ((bins == group % (len(FREQUENCY_BINS) + 1)) | (not by_frequency))
            weights[group] = law_of(effects[members], nodes)
        at = weights[kinds * (len(FREQUENCY_BINS) + 1) + bins]
        chances = np.column_stack([effects == 0, np.where(effects[:, None] != 0, at[:, 1:] * norm.pdf(effects[:, None], scale=np.exp(0.5 * nodes)), 0.0)])
        chances /= chances.sum(axis=1, keepdims=True)
        where = np.empty((2, weights.shape[1], len(WORKS)))
        for side, members in enumerate((kinds < SMALL_TYPES, kinds >= SMALL_TYPES)):
            lies = works[members][:, None] == np.arange(len(WORKS))
            # One record more at each node, which lies where the side's records do: what no effect says is as in all of them.
            where[side] = chances[members].T @ lies + (lies.sum(axis=0) + 1) / (lies.shape[0] + len(WORKS))
        return cls(top, weights, where / where.sum(axis=2, keepdims=True))

    def at(self, records: Mapping[str, np.ndarray]) -> np.ndarray:
        """Each record's row of ``weights``."""
        return types_of(records["kind"]) * (len(FREQUENCY_BINS) + 1) + bins_of(records["frequency"])

    def knowing(self, records: Mapping[str, np.ndarray], known: Sequence[int]) -> np.ndarray:
        """Each record's prior [records, 1 + NODES] once it is known which of the ``known`` ``WORKS`` it lies in, or that it lies in none of them. Over all that a record of its type and
        frequency can lie in, it is on average the prior of ``at``: only what the place says is added, by Bayes' rule, and that is the same at every frequency."""
        own, side = self.weights[self.at(records)], (types_of(records["kind"]) >= SMALL_TYPES).astype(int)
        others = 1.0 - self.works[:, :, list(known)].sum(axis=2)
        told = np.where(np.isin(records["works"], known)[:, None], self.works[side, :, records["works"]], others[side])
        return own * told / (own * told).sum(axis=1, keepdims=True)

    def variances(self, scale: float) -> np.ndarray:
        return np.exp(self.top - SPACING * np.arange(NODES - 1, -1, -1)) * scale**2


def relation_of(name: str, by_frequency: bool) -> tuple[str, bool]:
    """The relation that a trait's effects follow: its key among those of ``fit``. Dealing effects out again took the frequency away."""
    trait, _, form = name.partition("_")
    return trait, by_frequency and form != "shuffled"


def law_of(effects: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """The most likely mixture of normals with the log variances ``nodes`` for ``effects``, with the share of exact zeros before it."""
    acting = effects[effects != 0]
    if not acting.size:
        return np.concatenate([[1.0], np.zeros(nodes.size)])
    densities, shares = norm.pdf(acting[:, None], scale=np.exp(0.5 * nodes)), np.full(nodes.size, 1 / nodes.size)
    for _ in range(500):
        parts = densities * shares
        shares = (parts / parts.sum(axis=1, keepdims=True)).mean(axis=0)
    share = acting.size / effects.size
    return np.concatenate([[1 - share], share * shares])


def density_of(effects: np.ndarray, weights: np.ndarray, variances: np.ndarray) -> float:
    """The log density of the true ``effects`` under their priors, a mixture for each."""
    acting = (weights[:, 1:] * norm.pdf(effects[:, None], scale=np.sqrt(variances))).sum(axis=1)
    return float(np.log(np.maximum(np.where(effects == 0, weights[:, 0], acting), 1e-300)).sum())


@numba.njit(cache=True, nogil=True)
def _sweep(seed, field, gram, noise, offset, conditional, beta, component, starts, partners, mean, square, counts):
    """One sweep in place over effects that are zero or normal with one of several variances: a new value for each, then moves to linked records.
    ``offset`` and ``conditional`` [variances, records] are what ``ceiling`` has for one."""
    np.random.seed(seed)
    sizes, chances = offset.shape[0], np.empty(offset.shape[0])
    for j in range(beta.size):
        shift = (field[j] + gram[j, j] * beta[j]) / noise
        highest = 0.0
        for k in range(sizes):
            chances[k] = offset[k, j] + 0.5 * shift * shift * conditional[k, j]
            highest = max(highest, chances[k])
        total = np.exp(-highest)
        for k in range(sizes):
            chances[k] = np.exp(chances[k] - highest)
            total += chances[k]
        if counts:
            for k in range(sizes):
                centre = conditional[k, j] * shift
                mean[j] += chances[k] / total * centre
                square[j] += chances[k] / total * (centre * centre + conditional[k, j])
        target, value, picked = np.random.random() * total, 0.0, -1
        for k in range(sizes):
            target -= chances[k]
            if target < 0:
                picked, value = k, conditional[k, j] * shift + np.sqrt(conditional[k, j]) * np.random.standard_normal()
                break
        if value != beta[j]:
            _change(field, gram[j], value - beta[j])
            beta[j] = value
        component[j] = picked
    active = np.flatnonzero(beta)
    room = 1
    for j in range(beta.size):
        room = max(room, starts[j + 1] - starts[j])
    here, there = np.empty(room), np.empty(room)
    for _ in range(active.size):
        place = np.random.randint(active.size)
        j = active[place]
        k_size, first, last = component[j], starts[j], starts[j + 1]
        leaving = _weigh(field, gram, noise, offset[k_size], conditional[k_size], beta, partners, first, last, j, here)
        target, running, taken = np.random.random(), 0.0, first
        for at in range(first, last):
            weight = np.exp(here[at - first] - leaving)
            if weight > 0.0:
                taken = at
                running += weight
                if running >= target:
                    break
        k = partners[taken]
        if k != j:
            returning = _weigh(field, gram, noise, offset[k_size], conditional[k_size], beta, partners, starts[k], starts[k + 1], j, there)
            if np.log(np.random.random()) >= leaving - returning:
                continue
        shift = (field[k] + gram[j, k] * beta[j]) / noise
        value = conditional[k_size, k] * shift + np.sqrt(conditional[k_size, k]) * np.random.standard_normal()
        _change(field, gram[j], -beta[j])
        _change(field, gram[k], value)
        beta[j], component[j] = 0.0, -1
        beta[k], component[k] = value, k_size
        active[place] = k


@dataclasses.dataclass(frozen=True)
class Design:
    """The people in training as the exact sampler and ridge regression need them."""

    dosages: np.ndarray
    """float32 [records, people in training], centred."""
    basis: np.ndarray
    gram: np.ndarray
    near: tuple[np.ndarray, np.ndarray]
    means: np.ndarray

    @classmethod
    def of(cls, people: People) -> Design:
        dosages = people.genotypes[:, : people.training].astype(np.float32)
        means = dosages.mean(axis=1, dtype=np.float64)
        dosages -= means[:, None].astype(np.float32)
        basis = np.linalg.qr(np.column_stack([np.ones(people.training), people.covariates[: people.training]]))[0].astype(np.float32)
        beyond = dosages - (dosages @ basis) @ basis.T
        gram = (beyond @ beyond.T).astype(np.float64)
        return cls(beyond, basis, gram, linked(gram), means)

    def posterior(self, outcome: np.ndarray, noise: float, weights: np.ndarray, variances: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Each effect's posterior mean and mean square. ``weights`` [records, 1 + variances] is each one's prior. A yes/no outcome says whether
        a normal liability with variance ``noise`` around the genetic value and the covariates is above zero (Albert and Chib 1993)."""
        rng = np.random.default_rng(seed)
        level = np.diag(self.gram)
        ratio = variances[:, None] * level / noise
        conditional = 1 / (1 / variances[:, None] + level / noise)
        with np.errstate(divide="ignore"):
            offset = np.log(weights[:, 1:].T) - np.log(np.maximum(weights[:, 0], 1e-12)) - 0.5 * np.log1p(ratio)
        records, binary = level.size, np.unique(outcome).size == 2
        beta, component, mean, square = np.zeros(records), np.full(records, -1), np.zeros(records), np.zeros(records)
        field, linear, width = (self.dosages @ (outcome - outcome.mean()).astype(np.float32)).astype(np.float64), np.zeros(outcome.size), np.sqrt(noise)
        for sweep in range(BURN + SWEEPS):
            if binary:
                chance, centre = rng.random(outcome.size), linear / width
                liability = linear + width * np.where(outcome > 0.5, -ndtri(chance * ndtr(centre)), ndtri(chance * ndtr(-centre)))
                field = (self.dosages @ (liability - linear).astype(np.float32)).astype(np.float64)
            _sweep(int(rng.integers(2**31)), field, self.gram, noise, offset, conditional, beta, component, *self.near, mean, square, sweep >= BURN)
            if binary:
                linear = self.basis @ (self.basis.T @ liability + width * rng.standard_normal(self.basis.shape[1])) + beta.astype(np.float32) @ self.dosages
        return mean / SWEEPS, square / SWEEPS


def beside_tiny(design: Design, outcome: np.ndarray, noise: float, weights: np.ndarray, variances: np.ndarray, tiny: np.ndarray, seeds: Sequence[int]) -> list[np.ndarray]:
    """Each effect's posterior mean, from a chain for each of the ``seeds``, where every record has a normal effect with its variance ``tiny`` beside the one that ``Design.posterior`` is about. The tiny ones are
    summed out: they make what is left of a measured trait go together between people, by a covariance that is known. Given the others their mean is that of ridge regression, and it is added again."""
    covariance = (design.dosages.T * tiny.astype(np.float32)) @ design.dosages
    covariance[np.diag_indices_from(covariance)] += noise
    apart = np.ascontiguousarray(cho_solve(cho_factor(covariance, overwrite_a=True), design.dosages.T).T)
    gram = (apart @ design.dosages.T).astype(np.float64)
    gram = (gram + gram.T) / 2
    others, pull = dataclasses.replace(design, dosages=apart, gram=gram, near=linked(gram)), apart @ (outcome - outcome.mean()).astype(np.float32)
    means = [others.posterior(outcome, 1.0, weights, variances, seed)[0] for seed in seeds]
    return [mean + tiny * (pull - gram @ mean) for mean in means]


@contextlib.contextmanager
def true_relation(weights: np.ndarray, group: np.ndarray, variances: np.ndarray) -> Iterator[None]:
    """The package with this prior given and nothing learned (``prior_study.arms``' arm ``oracle``)."""
    from benchmarks.prior_study.arms import arm_prior

    with arm_prior("oracle", as_truth(weights, group, variances), np.ones(group.size)):
        yield


def as_truth(weights: np.ndarray, group: np.ndarray, variances: np.ndarray) -> dict[str, np.ndarray]:
    """A relation as the prior that ``prior_study`` writes beside a trait: ``weights`` [groups, 1 + variances] over evenly spaced log variances."""
    nodes = np.log(variances[-1]) - SPACING * np.arange(BELOW, -1, -1)
    lattice = np.zeros((weights.shape[0], nodes.size))
    lattice[:, 0], lattice[:, nodes.size - NODES :] = weights[:, 0], weights[:, 1:]
    return {"nodes": nodes, "weights": lattice, "class_index": group, "log_scale": np.zeros(group.size)}


def reported(people: People, effects: np.ndarray, scoring: ScoringModel) -> dict[str, list[float]]:
    """What the report on types of variants (``sv_pgs.effects_by_type``) takes from a fit, by type and quantity: the 5%, 50% and 95% points over the
    posterior's draws, the mean over them, and the truth from the true ``effects`` per allele. All of it is about the people in training and the records that
    were fitted. ``share`` is the report's, ``variance`` that share of the draw's genetic variance, and ``apart`` the sum of the records' own variances, without LD."""
    from benchmarks.variant_effects import WORKING_BYTES, known
    from sv_pgs.effects_by_type import ALL, Fitted, Layout, covariances, drawn, quantities, variant_types

    rows, records = np.asarray(scoring.store_rows), people.records
    frequency, length, scales = records["frequency"][rows], records["sv_length"][rows].astype(np.float64), np.asarray(scoring.signed_scales, dtype=np.float64) / CODES_PER_ALLELE
    classes = np.char.replace(np.array(CLASSES)[records["kind"][rows]], "sv_", "").astype(object)
    layout = Layout.of(variant_types(classes, length), records["chromosome"][rows], records["position"][rows], frequency, length)

    def centred(some: np.ndarray) -> np.ndarray:
        dosages = people.genotypes[some, : people.training].astype(np.float32)
        return dosages - dosages.mean(axis=1, keepdims=True)

    def numbers(found: Mapping[tuple[str, str], np.ndarray], apart: np.ndarray) -> dict[str, np.ndarray]:
        whole = found[ALL, "genetic_variance"]
        told = {f"{ALL} variance": whole, f"{ALL} apart": apart.sum(axis=0)}
        for kind, group in layout.groups().items():
            told |= {f"{kind} share": found[kind, "share"], f"{kind} variance": found[kind, "share"] * whole, f"{kind} apart": apart[group].sum(axis=0)}
        return told

    (tally, values), = drawn([Fitted(scoring.posterior_draws, rows, scales, layout)], centred, np.ones(len(people.genotypes)), people.training, WORKING_BYTES, 1)
    draws = numbers(quantities(tally, covariances(values)), tally.held.sum(axis=2))
    true, own = effects[rows], effects[rows] ** 2 * 2 * frequency * (1 - frequency)
    members = [np.flatnonzero(layout.index == kind) for kind in range(len(layout.types))]
    carried = np.array([true[here].astype(np.float32) @ people.genotypes[rows[here], : people.training] for here in members], dtype=np.float64)
    truth = numbers(known(layout, own, true**2, covariances(carried[:, :, None])[:, :, 0]), np.array([own[here].sum() for here in members])[:, None])
    return {name: [float(f"{value:.5g}") for value in (*np.quantile(over, (0.05, 0.5, 0.95), method="weibull"), over.mean(), float(np.squeeze(truth[name])))] for name, over in draws.items() if np.all(np.isfinite(over))}


def ours(people: People, outcome: np.ndarray, hidden: bool, given: tuple | None, log_file: Path | None, effects: np.ndarray | None = None, seed: int = SEED,
         annotated: bool = True) -> dict[str, object]:
    """One fit of the package, its random numbers those of ``seed``. ``hidden``: every structural variant has one value in everybody. ``given``: the arguments of ``true_relation``. Not
    ``annotated``: the law knows the variants' frequencies, types and lengths, and nothing of genes and exons. With the true
    ``effects`` of a measured trait, also what the report on types of variants makes of the fit (``reported``)."""
    from all_of_us.effects import variant_effects
    from benchmarks import fitting
    from sv_pgs.artifact import predict, save_model
    from sv_pgs.compute_budget import detect_compute_budget
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.fit_model import fit
    from sv_pgs.model_acceptance import found_nothing, subset_refusals

    count, everybody = people.genotypes.shape
    training = np.arange(everybody) < people.training
    records = dict(people.records)
    codes = people.genotypes * np.uint8(CODES_PER_ALLELE)
    if hidden:
        codes[records["kind"] >= SVS] = 0
    if given is not None:
        records |= {"record": np.arange(count, dtype=np.float64), "annotation_names": np.array(["record"])}
    budget = dataclasses.replace(detect_compute_budget(), host_bytes=MEMORY)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        root = Path(scratch)
        written = root / "fit.log" if log_file is None else log_file.with_suffix("")  # on disk while the fit runs, so that one that hangs or is cut off can be read
        np.save(root / "codes.npy", codes)
        del codes
        np.savez(root / "records.npz", **records)
        write_store(root, root)
        (root / "work").mkdir()
        peak_gb(start=True)
        started = time.perf_counter()
        with DosageStore.open(root / "store") as store, open(written, "w", buffering=1) as log, contextlib.redirect_stderr(log), contextlib.nullcontext() if given is None else true_relation(*given):
            model = fit(fitting.request(store, people.covariates, outcome[:, None], training, annotated_prior=annotated, budget=budget, work_dir=root / "work", seed=seed))
            seconds, peak = time.perf_counter() - started, peak_gb()
            predict(model, store, np.flatnonzero(~training)[:10], people.covariates[~training][:10], budget)  # the scores below are from the effects; this only has to work
        save_model(root / "model", model)
        verdict, told = profile_log.verdict(root / "model"), written.read_text()
        if log_file is not None:
            log_file.write_bytes(gzip.compress(told.encode()))
        written.unlink()
    scoring = model.scoring[0]
    found = variant_effects(scoring, np.full(count, float(CODES_PER_ALLELE)))
    per_record = {name: np.zeros(count) for name in ("mean", "square", "prior")}
    for name, values in (("mean", found.mean), ("square", found.second_moment), ("prior", scoring.posterior_draws.prior_variance * np.square(found.unit))):
        per_record[name][found.store_rows] = values
    report = {} if effects is None else {"report": None if found_nothing(model.certificate)[0] else reported(people, effects, scoring), "settled": bool(model.certificate["prior_settled"][0])}
    return {"effects": per_record, "law": learned_law(model), **report, "seconds": seconds, "peak_gb": peak, **verdict, **profile_log.row(told), "refusals": subset_refusals(model.refusals, [0]),
            "never_tried": int(model.certificate["never_tried"][0]) if "never_tried" in model.certificate else None,
            "untried_weights": str(model.certificate["untried_weights"][0]) if "untried_weights" in model.certificate else None,
            "noise": float(np.asarray(model.noise_variance).ravel()[0]),
            # The bound under the law the fit ended with, before any average over laws: at the main solution and at the highest, and the penalty on that law,
            # which neither has in it. A version that doesn't write them gives None.
            "bound": next((tuple(map(float, found)) for found in reversed(re.findall(r"; ELBO (\S+) at the main one, (\S+) at the highest, penalty (\S+)", told))), None)}


def learned_law(model: Any) -> dict[str, object] | None:
    """What a fit's row says of the law that it learned, by start: the first four numbers, each column's chance to matter, the rounds, and what the fit's verdict says of the starts (``settled.Verdict``). None where no law was learned."""
    law = model.hyperparameters[0]
    if not len(getattr(law, "starts", ())):
        return None
    return {"starts": law.starts.tolist(), "columns": law.columns.tolist(), "numbers": np.round(law.numbers[:, :4], 3).tolist(), "matters": np.round(law.matters, 3).tolist(), "rounds": law.by_round.shape[1],
            **{name: float(model.certificate[f"law_{name}"][0]) for name in ("apart", "evidence", "drift")}}


def judged(people: People, name: str, effects: np.ndarray, binary: bool) -> dict[str, dict[str, float]]:
    """A score's accuracy in each group's held-out people: ``r2`` with the genetic value and its ``slope``; and for each side alone, the
    structural variants and the others, the r2 of the score's part with the genetic value's part."""
    held, structural, found = np.arange(people.group.size) >= people.training, people.records["kind"] >= SVS, {}
    parts = np.column_stack([effects[side].astype(np.float32) @ people.genotypes[side][:, held] for side in (structural, ~structural)]).astype(np.float64)
    truth, group = people.genetic[name][held], people.group[held]

    for place, label in enumerate(GROUPS):
        mine = group == place
        r2, slope = judge.accuracy(truth[mine].sum(axis=1), parts[mine].sum(axis=1))
        found[label] = {"r2": r2, **({} if binary else {"slope": slope}), "r2_svs": judge.accuracy(truth[mine, 0], parts[mine, 0])[0], "r2_others": judge.accuracy(truth[mine, 1], parts[mine, 1])[0]}
    return found


def facts(people: People, name: str) -> dict[str, object]:
    """What the trait came out as: for each group the genetic variance, the structural variants' share of it, and the share of each side's variance in
    records that the people in training don't carry; in training the causal records and the power of the frequency in the effects' variance."""
    effects, records = people.effects[name], people.records
    told: dict[str, object] = {"causal": int(np.count_nonzero(effects)), "causal_svs": int(np.count_nonzero(effects[records["kind"] >= SVS])), "unseen": people.unseen[name], "scale": people.scale[name]}
    held = np.arange(people.group.size) >= people.training
    for place, label in enumerate(GROUPS):
        parts = people.genetic[name][held & (people.group == place)]
        total = parts.sum(axis=1)
        told[label] = {"variance": float(total.var()), "sv_share": float(np.cov(parts[:, 0], total)[0, 1] / total.var(ddof=1)) if total.any() else None}
    return told


TYPES = ("snv", "indel", "sv_deletion", "sv_insertion", "sv_duplication")


def by_type(people: People, name: str, per_record: Mapping[str, np.ndarray]) -> dict[str, list[float]]:
    """For each of ``TYPES`` and each class of ``FREQUENCY_BINS``: the records, and the sums of their squared effects per allele, the true ones and
    those expected (``square`` after the data, ``prior`` before them). ``_variance``: the same with each record's 2p(1 - p), its share of the
    genetic variance without LD."""
    records = people.records
    group, spread = types_of(records["kind"]) * (len(FREQUENCY_BINS) + 1) + bins_of(records["frequency"]), 2 * records["frequency"] * (1 - records["frequency"])
    values = {"true": np.square(people.effects[name])} | {part: per_record[part] for part in ("square", "prior") if part in per_record}
    values |= {f"{part}_variance": value * spread for part, value in values.items()} | {"records": np.ones(group.size)}
    return {part: [float(f"{total:.5g}") for total in np.bincount(group, value, len(TYPES) * (len(FREQUENCY_BINS) + 1))] for part, value in values.items()}


def measured(people: People, seed: int, name: str, heritability: float) -> np.ndarray:
    """Each person's trait value: the genetic value, the covariates' part and the rest, which a form in ``TINY`` has from the evolved trait."""
    trait, _, form = name.partition("_")
    rest = np.sqrt(1 - heritability) * np.random.default_rng([SEED, seed, 3, *(f"{trait}_evolved" if form in TINY else name).encode()]).standard_normal(people.group.size)
    return people.genetic[name].sum(axis=1) + 0.2 * people.covariates[:, 0] + 0.2 * (people.covariates[:, 1] - 0.5) + rest


def fit_region(folder: Path, seed: int, job: Mapping[str, object], relations: Mapping[tuple[str, bool], Relation], keep: Path | None, done: Set[tuple[str, str]] = frozenset()) -> Iterator[dict[str, object]]:
    """Every score of every trait of one region: one line for each, but for the pairs of trait and method in ``done``."""
    from benchmarks.methods import fit_and_score

    train, heritability, cases = job["train"], job["heritability"], job["cases"]
    if not cases and (refused := [method for method in job["methods"] if method.startswith("given")]):
        raise ValueError(f"a measured trait's fit can't be given the true relation ({', '.join(refused)}); its exact posterior is best")
    people = region(folder, seed, train, heritability)
    for name in job["traits"]:
        if name.partition("_")[2] in TINY:
            add_tiny(people, seed, name, heritability)
    design = Design.of(people)
    about = {"region": folder.name, "seed": seed, "heritability": heritability, "train": train, "cases": cases, "fit_seed": job["fit_seed"], "records": people.genotypes.shape[0], "svs": int(np.sum(people.records["kind"] >= SVS))}
    held = np.arange(people.group.size) >= people.training
    if keep is not None:
        np.savez_compressed(keep / f"{folder.name}_{job['name']}_records.npz", **{name: people.records[name] for name in ("place", "kind", "sv_length", "frequency", "harm", "in_exon")}, **{f"effect_{name}": values for name, values in people.effects.items()})
    for number, name in enumerate(dict.fromkeys(job["traits"])):
        if name not in people.genetic:
            yield about | {"trait": name, "method": None, "failed": "no variance"}
            continue
        outcome = measured(people, seed, name, heritability)
        factor = 1.0
        if cases:
            level = np.sort(outcome[: people.training])[-cases]
            outcome, share = (outcome >= level).astype(float), cases / people.training
            factor = norm.pdf(norm.ppf(1 - share)) / (share * (1 - share))  # the log odds that go with one unit of the liability
        about_trait = about | {"trait": name} | {"facts": facts(people, name)}
        for method in job["methods"]:
            if (name, method) in done:
                continue
            line, started, noise = about_trait | {"method": method}, time.perf_counter(), 1 - heritability
            relation = relations.get(relation_of(name, not method.endswith("no_frequency")))
            if relation is None and method.startswith(("given", "best")):
                continue
            try:
                if method in ("svpgs", "without_svs", "without_annotations", "given", "given_without_svs", "given_no_frequency"):
                    given = None if not method.startswith("given") else (relation.weights, relation.at(people.records), relation.variances(people.scale[name] * factor))
                    found = ours(people, outcome, method.endswith("without_svs"), given, keep and keep / f"{folder.name}_{job['name']}_{name}_{method}.log.gz", None if cases else people.effects[name], job["fit_seed"], method != "without_annotations")
                    per_record = found.pop("effects")
                    effects, line = per_record["mean"], line | found
                elif method in ("best", "best_without_svs", "best_no_frequency", *KNOWN):
                    weights, variances = relation.weights[relation.at(people.records)], relation.variances(people.scale[name])
                    if method in KNOWN:
                        weights = relation.knowing(people.records, KNOWN[method])
                    if method == "best_without_svs":
                        weights[people.records["kind"] >= SVS] = np.arange(weights.shape[1]) == 0
                    if name in people.tiny:
                        if cases:
                            raise ValueError("the exact posterior beside tiny effects is for measured traits")
                        tiny = np.where(people.records["kind"] >= SVS, 0.0, people.tiny[name]) if method == "best_without_svs" else people.tiny[name]
                        means = beside_tiny(design, outcome[: people.training], noise, weights, variances, tiny, [seed * 10 + chain for chain in range(CHAINS)])
                        effects, per_record = np.mean(means, axis=0), {}
                    else:
                        means, squares = zip(*(design.posterior(outcome[: people.training], noise, weights, variances, seed * 10 + chain) for chain in range(CHAINS)))
                        effects = np.mean(means, axis=0)
                        per_record = {"mean": effects, "square": np.mean(squares, axis=0)}
                        # How well the law of the other regions says what this one's effects are, in nats: a law that knows more and says it worse was estimated from too few.
                        line["law_density"] = density_of(people.effects[name], weights, variances)
                    line["apart"] = float(abs(np.subtract(*[judged(people, name, mean, bool(cases))[HOME]["r2"] for mean in means])))
                elif method == "ridge":
                    fitted = fit_exact_gaussian(design.dosages, np.column_stack([np.ones(people.training), people.covariates[: people.training]]), outcome[: people.training, None], 20, SEED)
                    effects, per_record = fitted.effects[:, 0, 0].astype(np.float64), {}
                else:
                    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
                        root = Path(scratch)
                        np.save(root / "codes.npy", people.genotypes * np.uint8(CODES_PER_ALLELE))
                        np.savez(root / "records.npz", **people.records)
                        np.savez(root / "people.npz", covariates=people.covariates, training=~held)
                        np.savez(root / "traits.npz", trait=outcome)
                        score = fit_and_score(method.removesuffix("_rare"), "trait", root, len(os.sched_getaffinity(0)), rare=method.endswith("_rare"))["genetic_mean"]
                    effects, per_record = None, {}
                line["seconds"] = line.get("seconds", time.perf_counter() - started)
                if effects is None:
                    truth, group = people.genetic[name][held].sum(axis=1), people.group[held]
                    line["scored"] = {label: {"r2": judge.accuracy(truth[group == place], score[group == place])[0]} for place, label in enumerate(GROUPS)}
                else:
                    line["scored"] = judged(people, name, effects, bool(cases))
                if per_record:
                    line["by_type"] = by_type(people, name, per_record)
                if keep is not None and per_record:
                    score = effects.astype(np.float32) @ people.genotypes[:, held]
                    np.savez_compressed(keep / f"{folder.name}_{job['name']}_{name}_{method}.npz", score=score, **{key: values.astype(np.float32) for key, values in per_record.items()})
            except Exception as error:  # a fit that fails is a result
                line |= {"failed": f"{type(error).__name__}: {error}"[:400], "where": traceback.format_exc().splitlines()[-3:-1], "seconds": time.perf_counter() - started}
            yield line


EVERY = [f"{trait}_evolved" for trait in TRAITS]
OTHERS = ["ridge", "ldpred2", "ldpred2_rare", "megaprs", "megaprs_rare"]
FULL = ["svpgs", "without_svs", "without_annotations", "best", *KNOWN, "best_without_svs", "best_no_frequency", *OTHERS]
OF_100_000, OF_500_000 = 0.0034, 0.0172
"""The region's heritability at which 10,000 people know as much about each variant as 100,000 or 500,000 do in a trait of heritability .5
over 2,900 megabases: .5 x 2 / 2,900 times ten or fifty."""
PLANS: dict[str, dict[str, object]] = {
    "main": {"train": {HOME: 10_000}, "heritability": OF_500_000, "cases": 0, "traits": EVERY, "methods": FULL},
    "forms": {"train": {HOME: 10_000}, "heritability": OF_500_000, "cases": 0, "traits": [*(f"{trait}_shuffled" for trait in TRAITS), "drawn"], "methods": ["svpgs", "without_svs", "best", "best_without_svs", *OTHERS]},
    "tiny": {"train": {HOME: 10_000}, "heritability": OF_500_000, "cases": 0, "traits": [f"{trait}_{form}" for trait in ("few", "many") for form in ("evolved", *TINY)], "methods": ["svpgs", "without_annotations", "best"]},
    "weak": {"train": {HOME: 10_000}, "heritability": OF_100_000, "cases": 0, "traits": EVERY, "methods": FULL},
    "small": {"train": {HOME: 5_000}, "heritability": OF_500_000, "cases": 0, "traits": ["some_evolved"], "methods": FULL},
    "large": {"train": {HOME: 30_000}, "heritability": OF_500_000, "cases": 0, "traits": ["some_evolved"], "methods": FULL},
    "groups": {"train": {name: 2_500 for name in GROUPS}, "heritability": OF_500_000, "cases": 0, "traits": ["some_evolved"], "methods": FULL},
    **{f"cases_{cases}": {"train": {HOME: 10_000}, "heritability": OF_500_000, "cases": cases, "traits": ["some_evolved"], "methods": ["given", "given_without_svs", *FULL]} for cases in (200, 1_000, 5_000)},
}


FAIR = ("weak_2 many", "weak_20 many", "middle_0 many", "middle_19 many", "strong_18 many", "strong_21 many",
        "middle_13 few", "middle_16 few", "middle_20 few", "middle_21 some", "strong_12 some", "strong_13 few")
LOST = ("weak_14 many", "middle_4 many", "middle_9 some", "middle_12 some", "middle_14 few", "middle_16 many", "middle_17 few", "middle_17 some", "middle_20 many",
        "middle_21 many", "strong_1 some", "strong_3 few", "strong_6 some", "strong_6 many", "strong_7 few", "strong_12 many", "strong_18 few")
"""The traits on which two versions are compared (``results/evolved_traits/README.md``). In ``LOST`` the learned prior had failed, and they were taken for that,
so nearly any change looks good there. ``FAIR`` weren't taken for a failure: the first six have the mean loss of traits on which many variants act."""


def finished(files: Sequence[Path], plan: str, region: str) -> set[tuple[str, str]]:
    """The pairs of trait and method that ``files`` have for this plan and region. A fit that failed counts, because it would fail again."""
    lines = (json.loads(text) for path in files for text in path.read_text().splitlines())
    return {(line["trait"], line["method"]) for line in lines if (line["plan"], line["region"]) == (plan, region)}


def fit(arguments: argparse.Namespace) -> None:

    job = PLANS[arguments.plan] | {"name": arguments.plan, "fit_seed": arguments.fit_seed} | ({"traits": arguments.traits} if arguments.traits else {}) | ({"methods": arguments.methods} if arguments.methods else {})
    if arguments.region:
        tell = side_by_side.telling()
        strength, _, seed = arguments.region.partition("_")
        others = sorted(folder for folder in arguments.genomes.glob(f"{strength}_*") if folder.name != arguments.region and (folder / "sites.npz").exists())
        relations = {key: Relation.of(others, *key) for key in dict.fromkeys(relation_of(name, by_frequency) for name in job["traits"] for by_frequency in (True, False))} if others else {}
        for line in fit_region(arguments.genomes / arguments.region, int(seed), job, relations, arguments.keep, finished(arguments.done, arguments.plan, arguments.region)):
            tell(line)
        return
    workers, about, crashed = side_by_side.Workers(arguments.workers, arguments.threads), provenance(), []
    again = ["--genomes", str(arguments.genomes), "--plan", arguments.plan, "--fit-seed", str(arguments.fit_seed), *(["--keep", str(arguments.keep)] if arguments.keep else []), *(["--traits", *arguments.traits] if arguments.traits else []),
             *(["--methods", *arguments.methods] if arguments.methods else []), *(["--done", *map(str, arguments.done)] if arguments.done else [])]

    def one(name: str) -> None:
        for line in workers.told("evolved_traits", "fit", "--region", name, *again):
            if "status" in line:
                print(name, "ended with", line["status"], *line["last"], sep="\n  ", flush=True)
                crashed.append(name)
                continue
            line |= {"plan": arguments.plan, "strength": name.partition("_")[0], "cores": arguments.threads} | about
            side_by_side.add(arguments.out, line)
            scored = {label: round(values["r2"], 3) for label, values in line.get("scored", {}).items()}
            print(name, line["trait"], line["method"], line.get("failed") or scored, line.get("converged", ""), f"{line.get('seconds', 0):.0f} s", flush=True)

    wanted = {(trait, method) for trait in job["traits"] for method in job["methods"]}
    names = [f"{strength}_{seed}" for seed in range(*arguments.seeds) for strength in arguments.strengths if (arguments.genomes / f"{strength}_{seed}" / "sites.npz").exists()]
    workers.each(one, [name for name in names if wanted - finished(arguments.done, arguments.plan, name)])
    if crashed:
        raise SystemExit(f"these regions' programs crashed, and what they hadn't fitted has no line: {', '.join(sorted(crashed))}")


def cohort(arguments: argparse.Namespace) -> None:
    """Several regions side by side on one chromosome as a cohort of ``prior_study``, Europeans only, with one trait over all of them."""
    from benchmarks.prior_study import traits as study

    folders = [arguments.genomes / f"{arguments.strength}_{seed}" for seed in range(*arguments.seeds)]
    others = sorted(folder for folder in arguments.genomes.glob(f"{arguments.strength}_*") if folder not in folders and (folder / "sites.npz").exists())
    relation, name = Relation.of(others, arguments.trait, True), f"{arguments.trait}_evolved"
    codes, tables, raw, value = [], [], [], 0.0
    for place, (seed, folder) in enumerate(zip(range(*arguments.seeds), folders)):
        people = region(folder, seed, {HOME: arguments.people}, 1.0)
        mine, records, kind = people.group == GROUPS.index(HOME), people.records, people.records["kind"]
        test = np.arange(people.group.size)[mine] >= people.training
        codes.append(people.genotypes[:, mine] * np.uint8(CODES_PER_ALLELE))
        tables.append({
            "pos": records["position"] + 2 * LENGTH * place, "cm": records["centimorgans"] + 100.0 * place, "ref_len": records["ref_length"], "alt_len": records["alt_length"],
            "len_change": records["alt_length"] - records["ref_length"], "cls": np.select([kind == 0, kind < SVS], [0, 1], 3), "svtype": np.array([".", ".", ".", ".", "DEL", "INS", "DUP"])[kind],
            "in_exon": records["in_exon"] > 0, "in_gene": records["in_gene"] > 0, "log_tss_distance": records["log_tss_distance"] * np.log(10), "group": relation.at(records),
        })
        if name in people.genetic:  # back to the simulation's scale, so that regions keep their own shares
            value = value + people.genetic[name][mine].sum(axis=1) / people.scale[name]
            raw.append(people.effects[name] / people.scale[name])
        else:
            raw.append(np.zeros(kind.size))
        print(folder.name, kind.size, "records", int(np.sum(kind >= SVS)), "structural", flush=True)
    codes, records, scale = np.concatenate(codes), {key: np.concatenate([one[key] for one in tables]) for key in tables[0]}, np.sqrt(arguments.heritability / np.var(value))
    group, effects, rng = records.pop("group"), scale * np.concatenate(raw), np.random.default_rng([SEED, *arguments.seeds, 4])
    samples = {
        "is_test": test, "sex": rng.integers(0, 2, test.size), "age": rng.uniform(20, 80, test.size), "batch": rng.integers(0, 2, test.size), "group": np.zeros(test.size, dtype=np.int64),
        "group_names": np.array(["EUR"]), "realized_proportions": np.tile(np.eye(5)[3], (test.size, 1)),
    }
    causal, training = np.flatnonzero(effects), codes[:, ~test]
    frequency = training.mean(axis=1, dtype=np.float64) / (2 * CODES_PER_ALLELE)
    folder = arguments.out / "study" / f"evolved_{arguments.strength}_{arguments.trait}_h{arguments.heritability}_s{arguments.seeds[0]}"
    folder.mkdir(parents=True)
    np.save(arguments.out / "observed_truth.npy", codes)
    np.save(arguments.out / "frequency.npy", frequency)
    np.savez(arguments.out / "variants.npz", **records)
    np.savez(arguments.out / "samples.npz", **samples)
    np.savez(arguments.out / "pcs_truth.npz", pcs=0.03 * rng.standard_normal((test.size, 4)))
    np.savez(arguments.out / "study_table.npz", **study.study_table(records, frequency))
    np.savez(
        folder / "truth.npz", genetic_value=scale * value, phenotype=scale * value + study.covariate_part(samples) + np.sqrt(1 - arguments.heritability) * rng.standard_normal(test.size), causal=causal,
        per_allele=effects[causal], genotype_means=2 * frequency[causal], **as_truth(relation.weights, group, relation.variances(scale)),
    )
    print(folder.name, causal.size, "causal records,", int(np.sum(records["cls"][causal] == 3)), "structural")


LABELS = {"African": "AFR", "European": "EUR", "East Asian": "EAS", "admixed": "admixed"}
OWN_COLUMNS = ("fit_seed", "cases", "r2_svs", "r2_others", "sv_share", "genetic_variance", "causal", "causal_svs", "svs", "unseen", "open_gain", "best_other", "refusals", *profile_log.ROW)
"""Beside ``summarize.FITS``: the score's SV part against the genetic value's SV part, the same for the rest, the SVs' share of the genetic
variance in these people, that variance, and the share of it in Europeans that is in variants too rare to be records."""


def law_cohort(arguments: argparse.Namespace) -> None:
    """One region with its three evolved traits as a cohort of ``law_test``: the people in training and the trait values are those of ``fit``'s plan
    ``main``, and the people outside are Europeans alone. The true law is that of the other regions, once with frequency and once without. The fit gets
    this region's own annotations; the others that ``law_test`` describes are drawn, and nothing depends on them."""
    from benchmarks import law_test

    strength, _, seed = arguments.region.partition("_")
    others = sorted(folder for folder in arguments.genomes.glob(f"{strength}_*") if folder.name != arguments.region and (folder / "sites.npz").exists())
    people = region(arguments.genomes / arguments.region, int(seed), PLANS["main"]["train"], OF_500_000)
    inside = np.arange(people.group.size) < people.training
    kept, out = inside | (people.group == GROUPS.index(HOME)), arguments.out / arguments.region
    codes, covariates = people.genotypes[:, kept] * np.uint8(CODES_PER_ALLELE), people.covariates[kept]
    (out / "work").mkdir(parents=True)
    np.save(out / "codes.npy", codes)
    np.savez(out / "records.npz", **law_test.annotated(people.records, np.random.default_rng([SEED, int(seed), 5])) | {"annotation_names": people.records["annotation_names"]})
    np.savez(out / "people.npz", training=inside[kept], covariates=covariates)
    spread, left = law_test.spreads(codes, covariates)
    np.savez(out / "spreads.npz", spread=spread, left=left)
    traits = {}
    for trait in TRAITS:
        full, name = f"{trait}_evolved", f"{arguments.region}_{trait}"
        if full not in people.genetic:
            continue
        traits |= {name: measured(people, int(seed), full, OF_500_000)[kept], f"genetic_{name}": people.genetic[full][kept].sum(axis=1), f"slope_{name}": 1.0}
        for label, by_frequency in (("true", True), ("no frequency", False)):
            relation = Relation.of(others, trait, by_frequency)
            law_test.write_law(out / "laws" / f"{name}.{label.replace(' ', '_')}.npz", relation.weights, relation.at(people.records), np.append(0.0, relation.variances(people.scale[full])),
                               np.ones(len(codes)), "trait", label=label, commit="true")
    np.savez(out / "traits.npz", **traits)
    law_test.shared(out)
    write_store(out, out / "work")


def rows(lines: Sequence[Mapping[str, object]]) -> Iterator[dict[str, object]]:
    """A row of ``fits.tsv`` for each fit and group scored."""
    for line in lines:
        if line["method"] is None:
            continue
        trait, _, form = str(line["trait"]).partition("_")
        train, facts = line["train"], line["facts"]
        about = {
            "scenario": " ".join(filter(None, (line["strength"], trait, form))) + (f", {line['cases']} cases" if line["cases"] else ""), "heritability": line["heritability"], "seed": line["seed"],
            "trained": LABELS[next(iter(train))] if len(train) == 1 else "all", "people": sum(train.values()), "records": line["records"], "variants": "without SVs" if str(line["method"]).endswith("without_svs") else "all",
            "method": {"without_svs": "svpgs", "without_annotations": "svpgs_without_annotations", "best_without_svs": "best", "given": "svpgs_given", "given_without_svs": "svpgs_given"}.get(line["method"], line["method"]), "converged": {True: "yes", False: "no"}.get(line.get("converged"), line.get("converged")),
            "note": line.get("failed", ""), "refusals": len(line.get("refusals") or ()), "fit_seed": line.get("fit_seed"), "cases": line["cases"] or None, "causal": facts["causal"], "causal_svs": facts["causal_svs"], "svs": line["svs"], "unseen": facts["unseen"],
            **{name: line.get(name) for name in ("seconds", "peak_gb", "cores", "commit", "python", "processor", "open_gain", "best_other", *profile_log.ROW)},
        }
        for group, label in LABELS.items():
            scored = line.get("scored", {}).get(group, {})
            yield about | {"scored": label, "sv_share": facts[group]["sv_share"], "genetic_variance": facts[group]["variance"], **{name: scored.get(name) for name in ("r2", "slope", "r2_svs", "r2_others")}}


EFFECT_COLUMNS = ("scenario", "heritability", "seed", "fit_seed", "trained", "people", "method", "type", "frequency", "records", "true", "square", "prior", "true_variance", "square_variance", "prior_variance")


def effect_rows(lines: Sequence[Mapping[str, object]]) -> Iterator[dict[str, object]]:
    """A row of ``effects.tsv`` for each fit, type and class of frequency that has records (``by_type``)."""
    edges = ("0", *map(str, FREQUENCY_BINS), "0.5")
    for line in lines:
        if "by_type" in line:
            about = {name: value for name, value in next(rows([line])).items() if name in EFFECT_COLUMNS and name != "records"}
            for place, count in enumerate(line["by_type"]["records"]):
                kind, bin_ = divmod(place, len(FREQUENCY_BINS) + 1)
                if count:
                    yield about | {"type": TYPES[kind], "frequency": f"{edges[bin_]}-{edges[bin_ + 1]}"} | {part: values[place] for part, values in line["by_type"].items()} | {"records": int(count)}


INTERVAL_COLUMNS = ("strength", "traits_of", "prior", "type", "quantity", "traits", "regions", "held", "held_se", "truth_above", "truth_below", "mean_low", "mean_median", "mean_high", "mean_truth", "median_over_truth", "median_se",
                    "estimate_over_truth", "estimate_se")


ONE_WIDTH = 1.5
"""A learned prior that expects less than this many times the squared effects found after the data gives all effects about one width, or none."""


def priors_of(line: Mapping[str, object]) -> tuple[str, ...]:
    """The groups by prior that a fit counts in: ``true``, or ``learned`` and which of the two kinds of it (``ONE_WIDTH``)."""
    if str(line["method"]).startswith("given"):
        return ("true",)
    before, after = (sum(line["by_type"][part]) for part in ("prior", "square"))
    return "learned", "learned, one width" if before < ONE_WIDTH * after else "learned, several widths"


def interval_rows(lines: Sequence[Mapping[str, object]]) -> Iterator[dict[str, object]]:
    """For each strength, kind of trait (and ``all``), prior (``priors_of``), type and quantity of ``reported``: how many of the 90% intervals hold the truth, how many
    have it above or below them, and the median and the mean of a fit's draws, each
    over the truth, both summed over the traits; the mean is the report's estimate. A trait in which nothing of the type acts isn't counted, nor a fit that found nothing it can measure, for which the report has no number. Standard errors take a region's traits together."""
    groups: dict[tuple[str, ...], list[tuple[int, list[float]]]] = {}
    for line in lines:
        for name, values in (line.get("report") or {}).items():
            kind, quantity = name.split()
            if values[-1] and np.isfinite(values[-1]):
                for traits, prior in product((str(line["trait"]), "all"), priors_of(line)):
                    groups.setdefault((str(line["strength"]), traits, prior, kind, quantity), []).append((line["seed"], values))
    for key, members in sorted(groups.items()):
        seeds, (low, middle, high, estimate, truth) = np.array([seed for seed, _values in members]), np.array([values for _seed, values in members]).T
        held, ratios = (low <= truth) & (truth <= high), [part.sum() / truth.sum() for part in (middle, estimate)]
        off = [np.array([part[seeds == seed].sum() for seed in np.unique(seeds)]) for part in (held - held.mean(), *((part - ratio * truth) / truth.sum() for part, ratio in zip((middle, estimate), ratios)))]
        errors = [np.sqrt(part.size / (part.size - 1) * np.sum(part**2)) if part.size > 1 else None for part in off]
        yield dict(zip(INTERVAL_COLUMNS, (
            *key, truth.size, off[0].size, held.mean(), None if errors[0] is None else errors[0] / truth.size, np.mean(truth > high), np.mean(truth < low), low.mean(), middle.mean(), high.mean(), truth.mean(), ratios[0], errors[1], ratios[1], errors[2],
        )))


def intervals(arguments: argparse.Namespace) -> None:
    from benchmarks.summarize import table_text

    lines = [json.loads(text) for path in arguments.fits for text in path.read_text().splitlines()]
    asked = [line for line in lines if "report" in line or line.get("failed")]
    for method in sorted({str(line["method"]) for line in asked}):
        mine = [line for line in asked if line["method"] == method]
        print(f"{method}: {len(mine)} fits, {sum(bool(line.get('failed')) for line in mine)} failed, {sum('report' in line and line['report'] is None for line in mine)} found nothing, "
              f"{sum(line.get('settled') is False for line in mine)} not settled, {sum('by_type' in line and 'learned, one width' in priors_of(line) for line in mine)} with one width; commits {sorted({str(line['commit']) for line in mine})}")
    arguments.out.write_text(table_text(INTERVAL_COLUMNS, interval_rows(asked)))


LOSS = 0.03
"""An r2 so far below MegaPRS is a loss."""
BAR_COLUMNS = ("plan", "strength", "form", "against", "traits", "regions", "svpgs", "other", "difference", "se", "losses", "worst")


def bar_rows(lines: Sequence[Mapping[str, object]]) -> Iterator[dict[str, object]]:
    """SV-PGS beside every other score in held-out Europeans, for each plan, strength and form of trait: the mean r2 of both, the mean difference
    with its standard error over regions (the traits of a region aren't independent), how many traits it loses (``LOSS``) and the seed and trait
    of the worst. ``megaprs_better`` is the better of MegaPRS' two runs for each trait. A fit that failed has an r2 of 0, and several of one trait, each with a seed of its own
    (``--fit-seed``), count as their mean."""
    each: dict[tuple, dict[tuple, dict[str, list[float]]]] = {}
    for line in lines:
        if line["method"] is not None:
            trait, _, form = str(line["trait"]).partition("_")
            scores = each.setdefault((line["plan"], line["strength"], form or trait), {}).setdefault((line["seed"], trait), {})
            scores.setdefault(str(line["method"]), []).append(0.0 if line.get("failed") else line["scored"][HOME]["r2"])
    for (plan, strength, form), fits in sorted(each.items()):
        traits = {key: {method: float(np.mean(values)) for method, values in of.items()} for key, of in fits.items()}
        for scores in traits.values():
            if {"megaprs", "megaprs_rare"} <= set(scores):
                scores["megaprs_better"] = max(scores["megaprs"], scores["megaprs_rare"])
        for other in sorted({method for scores in traits.values() for method in scores} - {"svpgs"}):
            pairs = {key: (scores["svpgs"], scores[other]) for key, scores in sorted(traits.items()) if {"svpgs", other} <= set(scores)}
            if not pairs:
                continue
            gains = {key: mine - theirs for key, (mine, theirs) in pairs.items()}
            regions = {seed: np.mean([gain for (of, _), gain in gains.items() if of == seed]) for seed, _ in gains}
            worst = min(gains, key=gains.__getitem__)
            yield {
                "plan": plan, "strength": strength, "form": form, "against": other, "traits": len(pairs), "regions": len(regions), "svpgs": np.mean([mine for mine, _ in pairs.values()]),
                "other": np.mean([theirs for _, theirs in pairs.values()]), "difference": np.mean(list(gains.values())), "se": np.std(list(regions.values()), ddof=1) / np.sqrt(len(regions)) if len(regions) > 1 else None,
                "losses": sum(gain < -LOSS for gain in gains.values()), "worst": f"{worst[1]} {worst[0]}: {gains[worst]:.3f}",
            }


def table(arguments: argparse.Namespace) -> None:
    from benchmarks.summarize import FITS, table_text

    lines = {}
    for path in arguments.fits:
        for text in path.read_text().splitlines():
            line = json.loads(text)
            lines[line["plan"], line["region"], line["trait"], line["method"], line["commit"], line.get("fit_seed")] = line  # a fit made again at the same commit with the same seed replaces the first
    chosen = [lines[key] for key in sorted(lines, key=str)]
    (arguments.out / "fits.tsv").write_text(table_text((*FITS, *OWN_COLUMNS), rows(chosen)))
    (arguments.out / "effects.tsv").write_text(table_text(EFFECT_COLUMNS, effect_rows(chosen)))
    (arguments.out / "bar.tsv").write_text(table_text(BAR_COLUMNS, bar_rows(chosen)))


def compare(arguments: argparse.Namespace) -> None:
    """The learned prior's r2 at two commits, trait by trait, beside the true prior's that ``results/evolved_traits/scores.tsv`` has. A fit that failed has 0."""
    with open(Path(__file__).parent / "results" / "evolved_traits" / "scores.tsv") as handle:
        true = {(f"{row['strength']}_{row['seed']}", row["trait"]): float(row["r2"]) for row in csv.DictReader(handle, delimiter="\t") if (row["plan"], row["method"], row["prior"], row["variants"]) == ("main", "svpgs", "true", "all") and row["r2"]}
    lines = [json.loads(text) for path in arguments.fits for text in path.read_text().splitlines()]
    found = {(arguments.commits[0] if line["commit"].startswith(arguments.commits[0]) else arguments.commits[1], line["region"], line["trait"]): line for line in lines if line["method"] == "svpgs" and line["commit"].startswith(tuple(arguments.commits))}
    r2 = {key: line["scored"][HOME]["r2"] if "scored" in line else 0.0 for key, line in found.items()}
    print("| trait | " + " | ".join(arguments.commits) + " | true prior | seconds | evaluations | converged |\n|---|---|---|---|---|---|---|")
    for title, names in (("not taken for a failure", FAIR), ("taken because the prior had failed", LOST)):
        pairs = []
        for name in names:
            region, trait = name.split()
            keys = [(commit, region, f"{trait}_evolved") for commit in arguments.commits]
            if not all(key in found for key in keys):
                print(f"| {name} | " + " | ".join(f"{r2[key]:.3f}" if key in r2 else "-" for key in keys) + " | | | | |")
                continue
            pairs.append([*(r2[key] for key in keys), true[keys[0][1:]]])
            told = [" / ".join(str(found[key].get(part, "")) if part != "seconds" else f"{found[key]['seconds']:.0f}" for key in keys) for part in ("seconds", "rounds", "converged")]
            print(f"| {name} | " + " | ".join(f"{value:.3f}" for value in pairs[-1]) + " | " + " | ".join(told) + " |")
        if len(pairs) > 1:
            values = np.array(pairs)
            change = values[:, 1] - values[:, 0]
            print(f"| **{title}, {len(pairs)}** | " + " | ".join(f"**{mean:.3f}**" for mean in values.mean(axis=0)) + f" | change {change.mean():+.4f} (error {change.std(ddof=1) / np.sqrt(change.size):.4f}) | | |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("fit")
    command.add_argument("--genomes", type=Path, required=True)
    command.add_argument("--plan", choices=PLANS, required=True)
    command.add_argument("--strengths", choices=STRENGTHS, nargs="+", default=list(STRENGTHS))
    command.add_argument("--seeds", type=int, nargs=2, metavar=("FIRST", "END"), default=(0, 0))
    command.add_argument("--traits", nargs="+", help="instead of the plan's")
    command.add_argument("--methods", nargs="+", help="instead of the plan's")
    command.add_argument("--region", help="fit this one here and print its lines")
    command.add_argument("--fit-seed", type=int, default=SEED, help="the package's random numbers, not the trait's: how far two fits of the same trait are apart. Each has an --out, --done and --keep of its own")
    command.add_argument("--workers", type=int, default=1)
    command.add_argument("--threads", type=int, default=2)
    command.add_argument("--keep", type=Path, help="an existing folder for each fit's effects and log")
    command.add_argument("--out", type=Path)
    command.add_argument("--done", type=Path, nargs="+", default=[], help="files of earlier runs whose fits aren't made again")
    command.set_defaults(run=fit)
    command = commands.add_parser("table", help="the fits as fits.tsv, effects.tsv and bar.tsv")
    command.add_argument("fits", type=Path, nargs="+")
    command.add_argument("--out", type=Path, required=True, help="an existing folder")
    command.set_defaults(run=table)
    command = commands.add_parser("intervals", help="how often the intervals for each type of variant hold the truth")
    command.add_argument("fits", type=Path, nargs="+")
    command.add_argument("--out", type=Path, required=True, help="the table")
    command.set_defaults(run=intervals)
    command = commands.add_parser("cohort", help="regions as a cohort of prior_study, with one trait")
    command.add_argument("--genomes", type=Path, required=True)
    command.add_argument("--strength", choices=STRENGTHS, required=True)
    command.add_argument("--seeds", type=int, nargs=2, metavar=("FIRST", "END"), required=True)
    command.add_argument("--trait", choices=TRAITS, required=True)
    command.add_argument("--heritability", type=float, required=True, help="of all these regions together")
    command.add_argument("--people", type=int, default=12_000, help="in training")
    command.add_argument("--out", type=Path, required=True, help="a folder that isn't there yet")
    command.set_defaults(run=cohort)
    command = commands.add_parser("compare", help="the learned prior at two commits, beside the true one")
    command.add_argument("commits", nargs=2, help="at least eight digits each")
    command.add_argument("fits", type=Path, nargs="+")
    command.set_defaults(run=compare)
    command = commands.add_parser("law_cohort", help="one region as a cohort of law_test, with its three traits")
    command.add_argument("--genomes", type=Path, required=True)
    command.add_argument("--region", required=True)
    command.add_argument("--out", type=Path, required=True, help="the folder in which the region's own is made")
    command.set_defaults(run=law_cohort)
    arguments = parser.parse_args()
    arguments.run(arguments)


if __name__ == "__main__":
    main()
