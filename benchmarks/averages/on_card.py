"""Many traits' effects by sampling on one card at a fit's real size, the law held: seconds and memory of each part, and r2.

    python -m benchmarks.averages.on_card COHORT STORE [--traits 100] [--width 4.2] [--heritability .1] [--chains 8] [--passes 10] [--burn 4] [--kept 8] [--beside 4]

COHORT is a folder of ``panel_cohort`` and STORE its genotypes. The first trait is the cohort's measured one. The others are the liabilities behind its yes/no traits, taken as measured.
Genotypes, squares and lattice are the package's, as Stage 0 leaves them for a fit of the first trait on the card. All traits have the law of ``at_scale``: one log-normal of WIDTH for all
records, placed so that it expects HERITABILITY in all. So the first trait can stand beside the processors' chains there.

All chains begin without any effect. ``r2`` is with the genetic value of the people outside the fit, beyond the covariates, and ``endless`` that of endlessly many such chains. The ``--kept``
reads are cut into four parts. If the parts still rise, or their halves differ, the chains had not arrived."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import simulate
from benchmarks.averages.at_scale import expecting
from benchmarks.averages.learn_on_genotypes import Engine, on_genotypes, opened, peak, yes_or_no
from benchmarks.averages.same_people import noiseless, r2_of
from benchmarks.card_sweeps import clocked
from benchmarks.compare_commits import beyond, score_beyond
from benchmarks.law_test import commit
from benchmarks.prior_regions import SEED, ZERO_CODE, Problem, codes_of
from sv_pgs import card_sampler
from sv_pgs.card_genotypes import Covariates, People
from sv_pgs.card_sampler import CardSampler, Layout, Prior, likelihoods, squares
from sv_pgs.memory_broker import to_host
from sv_pgs.packed_genotypes import GROUP
from sv_pgs.piece_chains import SUMS
from sv_pgs.piece_sweeps import PIECE
from sv_pgs.scale_mixture import class_log_density, log_scale
from sv_pgs.yes_no_terms import about

PARTS = 4


def traits_of(cohort: Path, count: int, yes_no: bool = False) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The first ``count`` traits' names, their values and their genetic values [trait][person]; with ``yes_no`` the cohort's yes/no traits alone, as zeros and ones."""
    kept, people = np.load(cohort / "traits.npz"), np.load(cohort / "people.npz")
    names, values, genetic = ([], [], []) if yes_no else (["quantitative"], [kept["quantitative"]], [kept["genetic"]])
    if count > len(names):
        (age, sex), made = people["covariates"][:, :2].T, json.loads((cohort / "summary.json").read_text())
        for index, fact in enumerate(made["traits"][1 : count + yes_no], 1):
            names.append(fact["name"])
            genetic.append(kept[f"genetic_{fact['name']}"].astype(np.float64))
            if yes_no:
                values.append(kept[fact["name"]].astype(np.float64))
                continue
            values.append(simulate.liability(genetic[-1], age, sex, fact["heritability"], np.random.default_rng([made["seed"], 5, index])))
            cases = kept[fact["name"]] == 1.0
            if values[-1][cases].min() < values[-1][~cases].max() - 1e-5:
                raise ValueError(f"{fact['name']}: its cases are not the people with the largest liability")
    if len(names) != count:
        raise ValueError(f"the cohort has {len(names)} traits, not {count}")
    return names, np.stack(values), np.stack(genetic)


class OnCard:
    """Chains of many traits, all measured or all yes/no ones, their ``values`` [trait][person of the fit], on the card that ``engine``'s genotypes are on: ``chains`` of each, from no effects, in two
    halves with sums of their own. Two rows of the same values are two traits. The chains have no law until ``sampler.prior`` is set, from the ``squares`` and ``likelihoods`` here. A yes/no trait's
    likelihood is written about the covariates alone until ``turn``, and its noise is 1."""

    def __init__(self, engine: Engine, values: np.ndarray, *, chains: int, passes: int, beside: int, seed: int, before: int = 0, numbers: int = 0) -> None:
        main, source = engine.main, engine.main.gaussian.source
        cupy, store, people = source.array_module, source.source, main.sample_count
        if cupy is np:
            raise ValueError("the genotypes are not on a card")
        kinds = {yes_or_no(own) for own in values}
        if len(kinds) > 1:
            raise ValueError("yes/no traits and measured ones don't share a sampler on a card")
        self.cupy, self.count, self.chains = cupy, len(values), chains
        basis = np.linalg.qr(to_host(main.gaussian.adjusted.own))[0]
        (self._owner, chain), records = np.divmod(np.arange(self.count * chains), chains), main.ties.member_count
        owner, adjusting = self._owner, Covariates(cupy, self._placed(np.sqrt(people) * basis.T))
        self._adjusting, self.references = [adjusting] * self.count, None
        if kinds == {True}:
            self._labels, self._design = self._placed(values).astype(np.float64), adjusting.among(adjusting.count).T.astype(np.float64)
            self._counted, self.noise = cupy.arange(self._labels.shape[1]) < people, np.ones(self.count)
            self.references = [about(own, self._design, cupy.zeros(own.size), self._counted, cupy) for own in self._labels]
            weights = cupy.stack([own.weights for own in self.references]).astype(np.float32)
            self.targets = cupy.concatenate([own.slopes(self._design, own.predictor[None]) for own in self.references]).astype(np.float32)
        else:
            left, self._dimension = values - (values @ basis) @ basis.T, people - basis.shape[1]
            self.noise, self.targets, weights = np.square(left).sum(axis=1) / self._dimension, self._placed(left), self._placed(np.ones((self.count, people)))
        self.layouts = [
            Layout(cupy, people, store.packed, store.means, store.scales, main.ties.group, main.sign, adjusting, owner.size, first, beside) for first in (PIECE, PIECE // 2)
        ]
        state = self._told(weights, self.targets[cupy.asarray(owner)], cupy.zeros((records, self.count), dtype=np.float32))
        self.sampler = CardSampler(
            cupy, self.layouts, state, None, cupy.zeros((records, owner.size), dtype=np.float32), names=np.column_stack([owner, chain]), sets=2 * owner + 2 * chain // chains,
            passes=passes, seed=seed, before=before, numbers=numbers,
        )

    def _placed(self, values: np.ndarray) -> Any:
        """[.][person] in single precision, 0 for the people past the last."""
        placed = self.cupy.zeros((values.shape[0], -(-values.shape[1] // GROUP) * GROUP), dtype=np.float32)
        placed[:, : values.shape[1]] = self.cupy.asarray(values)
        return placed

    def _told(self, weights: Any, residuals: Any, effects: Any) -> People:
        """The people at these ``weights`` [trait][person], with what they say of the records: ``squares``, and of yes/no traits' the ``likelihoods``, whose references are written about ``effects``
        [record][trait]."""
        state = People(self.cupy, self._adjusting, weights, residuals, self._owner)
        self.squares = squares(self.cupy, self.layouts[0], state)
        self.likelihoods = None if self.references is None else likelihoods(self.cupy, self.layouts[0], state, self.squares, self.references, effects)
        return state

    def turn(self) -> None:
        """The likelihood of each yes/no trait is written anew, about the mean log odds of its chains as they stand; the chains keep their effects. That of a measured trait is the same about any."""
        if self.references is None:
            return
        state, prior = self.sampler.state, self.sampler.prior
        for trait, reference in enumerate(self.references):
            own = slice(trait * self.chains, (trait + 1) * self.chains)
            odds = reference.odds(state.residuals[own].astype(np.float64))
            self.references[trait] = new = about(self._labels[trait], self._design, odds.mean(axis=0), self._counted, self.cupy)
            state.weights[trait], state.residuals[own] = new.weights, new.slopes(self._design, odds)
        self.sampler.state = self._told(state.weights, state.residuals, self.sampler.effect.reshape(-1, self.count, self.chains).mean(axis=2))
        if prior is not None:
            self.sampler.prior = replace(prior, squares=self.squares, likelihoods=self.likelihoods)

    def hold(self, classes: np.ndarray, log_density: np.ndarray, grid: np.ndarray, scale: np.ndarray) -> None:
        """One law for all traits: ``log_density`` [class][node] of the records' ``classes``, and a record's log variance ``scale`` [record] + ``grid`` [node]."""
        each = lambda values: self.cupy.repeat(self.cupy.asarray(values, dtype=np.float32)[None], self.count, axis=0)
        scales = self.cupy.repeat(self.cupy.asarray(scale, dtype=np.float32)[:, None], self.count, axis=1)
        self.sampler.prior = Prior(self.squares, scales, self.cupy.asarray(classes, dtype=np.int32), each(np.exp(log_density)), each(np.exp(grid)), likelihoods=self.likelihoods)

    def read(self, part: range | list[int] | None = None, gather: Callable[..., None] | None = None) -> None:
        """The effects are drawn anew, all or those of a ``part`` of the first layout; then each measured trait's noise is what its chains leave. ``gather`` as in ``CardSampler.read``."""
        self.sampler.read(np.repeat(self.noise, self.chains), part, gather)
        if self.references is None:
            self.noise = self.sampler.measured(self.targets)[0].reshape(self.count, self.chains).mean(axis=1) / self._dimension


def scores_of(cupy: Any, problem: Problem, engine: Engine, means: np.ndarray) -> np.ndarray:
    """The scores [.][person outside the fit] of the effects' ``means`` [.][record], on the card."""
    order = np.argsort(engine.rows)
    effects = cupy.asarray(means, dtype=np.float32)[:, cupy.asarray(order)] / cupy.asarray(engine.scales[order], dtype=np.float32)
    scores = cupy.zeros((len(means), problem.test.size))
    for part, codes in codes_of(problem.store, engine.rows[order], problem.test):
        scores += effects[:, part] @ (cupy.asarray(codes, dtype=np.float32) - np.float32(ZERO_CODE))
    return to_host(scores)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("--traits", type=int, default=100)
    parser.add_argument("--width", type=float, default=4.2)
    parser.add_argument("--heritability", type=float, default=0.1)
    for name, number in (("chains", 8), ("passes", 10), ("burn", 4), ("kept", 8), ("beside", 4), ("seed", 11)):
        parser.add_argument(f"--{name}", type=int, default=number)
    given = parser.parse_args()
    if given.chains < 4 or given.chains % 2 or given.kept % PARTS or not given.kept or given.burn < 2:
        parser.error(f"--chains is even and at least 4, --kept a multiple of {PARTS}, --burn at least 2")
    began = time.perf_counter()
    clock = lambda: round(time.perf_counter() - began)
    names, values, genetic = traits_of(given.cohort, given.traits)

    def work(engine: Engine) -> None:
        ready, cupy = time.perf_counter() - began, engine.main.gaussian.source.array_module
        law, place = expecting(engine.main.prior, given.width, given.heritability)
        chained = OnCard(engine, values[:, problem.training], chains=given.chains, passes=given.passes, beside=given.beside, seed=given.seed)
        chained.hold(engine.main.class_index, class_log_density(engine.main.prior, law.coefficients), engine.main.prior.log_variance_grid, log_scale(engine.main.prior, law.coefficients))
        cupy.cuda.get_current_stream().synchronize()

        def on_card() -> float:
            free, whole = cupy.cuda.runtime.memGetInfo()
            return round((whole - free) / 1e9, 1)

        print("READY", json.dumps({
            "commit": commit(), "card": cupy.cuda.runtime.getDeviceProperties(0)["name"].decode(), "records": int(engine.rows.size), "people": engine.people, "outside": int(problem.test.size),
            "traits": given.traits, "chains": given.chains, "passes": given.passes, "beside": given.beside, "nodes": int(engine.main.prior.log_variance_grid.size), "place": round(place, 2),
            "seconds before the chains": round(ready, 1), "seconds to lay out": round(time.perf_counter() - began - ready, 1), "card_gb": on_card(), "peak_gb": peak(),
        }), flush=True)

        means, number, sampling = [], 0, time.perf_counter()
        for reads in (given.burn, *[given.kept // PARTS] * PARTS):
            chained.sampler.restart()
            for _read in range(reads):
                number, here, spent = number + 1, time.perf_counter(), defaultdict(float)
                before = clocked(cupy, spent, card_sampler) if number == 2 else []  # the second read waits for every launch, to tell where its seconds go
                chained.read()
                for module, name, value in before:
                    setattr(module, name, value)
                print("READ", json.dumps({
                    "read": number, "seconds": round(time.perf_counter() - here, 2), "noise": np.round(chained.noise[:5], 4).tolist(), "card_gb": on_card(),
                } | ({"of it": {name: round(seconds, 2) for name, seconds in sorted(spent.items(), key=lambda pair: -pair[1])}} if spent else {})), flush=True)
            means.append(chained.sampler.averages()[:, SUMS.index("mean")].copy())  # the others go
        sampled = time.perf_counter() - sampling
        print("SAMPLED", json.dumps({"seconds": round(sampled, 1), "a trait": round(sampled / given.traits, 2), "at": clock(), "peak_gb": peak()}), flush=True)

        del chained
        cupy.get_default_memory_pool().free_all_blocks()
        scores, covariates = scores_of(cupy, problem, engine, np.concatenate(means)).reshape(1 + PARTS, given.traits, 2, -1), problem.covariates[problem.test]
        for trait, name in enumerate(names):
            truth = beyond(covariates, genetic[trait, problem.test])
            own = np.stack([[score_beyond(covariates, half) for half in part] for part in scores[:, trait]])
            kept, halves = own[1:].mean(axis=0), np.split(own[1:], 2)
            print("R2", name, json.dumps({
                "r2": round(r2_of(kept, truth), 5), "endless": round(noiseless(kept, truth), 5), "endless, before and in each part": [round(noiseless(part, truth), 5) for part in own],
                "each half of the reads": [round(r2_of(half.mean(axis=0), truth), 5) for half in halves],
            }), flush=True)
        print("END", json.dumps({"seconds": clock(), "a trait": round((time.perf_counter() - began) / given.traits, 2), "peak_gb": peak()}), flush=True)

    with opened(given.cohort, given.store, "quantitative") as problem:
        on_genotypes(problem, SEED, work, on_card=True)


if __name__ == "__main__":
    main()
