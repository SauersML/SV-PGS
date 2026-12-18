"""How much of what a learned law loses in prediction comes from what it says of structural variants (SVs)?

    python -m benchmarks.averages.sv_in_law COHORT STORE LAWS TRAIT... [--starts few wide] [--kept 8] [--ends] [--out FOLDER]

COHORT is a folder of ``law_test`` and STORE its genotypes; LAWS has what ``learn_on_genotypes`` learned on them, TRAIT.START.npz. Every law is held, and the same people, the same genotypes and as many
reads of the same chains give the effects' means under it:

    learned          as it was learned
    SVs right        the same, but its numbers for SVs and their length are those of the true law
    count right      the same as learned, but the trait's own four numbers are the true ones: how many records act, how large they are, how much that differs, and what the others have
    columns right    the same as learned, but the numbers of all columns are the true ones
    true             the law that the effects were drawn from
    true, SVs alike  the true law less its factor for SVs, so that they act like other records

For each the r2 with the genetic value of the people outside the fit, beyond the covariates; "r2 of SVs" and "r2 of others" is each part of the score with its part of the genetic value. The effects aren't
kept with the traits, so they are drawn again here, and the genetic value has to come out the same. Two more scores need no law: "true's SVs" is the learned score with the SVs' effects from the true
law, and "true's others" the learned score with everything else from there. "no SVs" is a score without the SVs' own effects. "slope" is that of the genetic value on the score, both on the log odds in a
yes/no trait: 1 for a posterior mean, to first order there."""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import law_test
from benchmarks.averages import learn_law
from benchmarks.averages.learn_on_genotypes import Engine, columns_of, on_genotypes, opened, true_law
from benchmarks.averages.same_people import less, r2_of
from benchmarks.judge import accuracy, beyond, score_beyond
from benchmarks.prior_regions import SEED, ZERO_CODE, Problem, codes_of
from benchmarks.simulate import CODES_PER_ALLELE
from sv_pgs import effect_law, law_learning

FORM_SHARE = {kind: form[1] for kind, (_heritability, _cases, form) in law_test.TRAITS.items()}
BURN = law_learning.ROUNDS // law_learning.SHARE + 1
"""Reads before the first that counts, as many as the package gives a law that is known."""


def genetic_parts(cohort: Path, name: str, problem: Problem) -> tuple[np.ndarray, np.ndarray]:
    """The genetic value of the people outside the fit, that of SVs and that of the other records, and the number of SVs that act."""
    kind, seed = name.rsplit("_", 1)
    records, given = dict(np.load(cohort / "records.npz")), np.load(cohort / "spreads.npz")
    _laws, effects, _rng = law_test.drawn(kind, int(seed), records, given["spread"], given["left"])
    rows, structural = np.flatnonzero(effects), records["kind"] >= law_test.STRUCTURAL
    parts = np.zeros((2, problem.test.size))
    for part, codes in codes_of(problem.store, rows, problem.test):
        alleles = (codes.astype(np.float64) - ZERO_CODE) / CODES_PER_ALLELE
        for at, own in enumerate((structural[rows[part]], ~structural[rows[part]])):
            parts[at] += (effects[rows[part]] * own) @ alleles
    kept = problem.genetic[problem.test]
    if not np.corrcoef(parts.sum(axis=0), kept)[0, 1] > 0.9999:
        raise ValueError(f"{name}: the effects drawn again don't give the genetic value that is kept")
    return parts, np.array([np.count_nonzero(structural[rows]), rows.size])


def by_name(kept: Mapping[str, np.ndarray], names: tuple[str, ...]) -> np.ndarray:
    """A saved law's numbers for the columns of these ``names``. One that it was learned without gets 0, which is the same law."""
    own, begun = kept["names"].tolist(), law_learning.NUMBERS
    if gone := set(own) - set(names):
        raise ValueError(f"the law has columns that the records don't: {sorted(gone)}")
    found = np.zeros(begun + 2 * len(names))
    found[:begun] = kept["numbers"][:begun]
    for place in (0, 1):
        found[[begun + place * len(names) + names.index(name) for name in own]] = kept["numbers"][begun + place * len(own) : begun + (place + 1) * len(own)]
    return found


def laws_of(
    numbers: np.ndarray, right: np.ndarray, columns: effect_law.OwnColumns, base: np.ndarray, truth: effect_law.Nodes, names: tuple[str, ...], structural: np.ndarray, share: float,
) -> dict[str, effect_law.Nodes]:
    """``numbers``: those learned; ``right``: those of the learner's own form that come closest to the true law."""
    own, begun = len(names), law_learning.NUMBERS
    svs = np.array([begun + place * own + names.index(name) for place in (0, 1) for name in ("SV", "SV length")])
    found = {"learned": numbers}
    for label, places in (("SVs right", svs), ("count right", np.arange(begun)), ("columns right", np.arange(begun, begun + 2 * own))):
        found[label] = numbers.copy()
        found[label][places] = right[places]
    factor = np.log(law_test.SV_FACTOR)
    chance = np.where(structural, truth.acting * np.exp(-share * factor), truth.acting)
    alike = replace(truth, acting=np.clip(chance, 1e-12, 1.0 - 1e-12), log_scale=truth.log_scale - np.where(structural, (1.0 - share) * factor, 0.0))
    return {label: effect_law.nodes_of(one, columns, base) for label, one in found.items()} | {"true": truth, "true, SVs alike": alike}


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("cohort", "store", "laws"):
        parser.add_argument(name, type=Path)
    parser.add_argument("traits", nargs="+")
    parser.add_argument("--starts", nargs="+", default=["few", "wide"])
    parser.add_argument("--kept", type=int, default=8)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--ends", action="store_true", help="only the two ends, the learned law and the true one")
    parser.add_argument("--out", type=Path, help="an existing folder that gets TRAIT.npz: the scores under every law and the genetic value")
    given = parser.parse_args(arguments)
    for name in given.traits:
        with opened(given.cohort, given.store, name) as problem:
            genetic, acting = genetic_parts(given.cohort, name, problem)
            covariates = problem.covariates[problem.test]
            truth = np.stack([beyond(covariates, part) for part in genetic])
            print("TRAIT", name, json.dumps({
                "commit": law_test.commit(), "SVs that act": int(acting[0]), "records that act": int(acting[1]), "SVs' share": round(float(truth[0].var() / truth.sum(axis=0).var()), 4),
                "SVs with the others": round(float(np.corrcoef(truth)[0, 1]), 3),
            }), flush=True)

            def work(engine: Engine, name: str = name) -> None:
                design, columns, base = columns_of(problem, engine, [])
                structural = problem.records["kind"][engine.rows] >= law_test.STRUCTURAL
                slope = float(np.load(given.cohort / "traits.npz").get(f"slope_{name}", 1.0))
                exact = true_law(given.cohort / "laws" / f"{name}.true.npz", engine, slope)
                assert exact is not None
                order = np.argsort(engine.rows)

                def scores_of(law: effect_law.Nodes) -> np.ndarray:
                    """[SVs or others, halves of the chains, people]"""
                    nothing = effect_law.OwnColumns(np.zeros(base.size), np.zeros((base.size, 0)))
                    starts = law_learning.Starts(engine.trait, nothing, base, 1, law_learning.CHAINS, law_learning.PASSES, given.seed)
                    starts.hold([law])
                    for _read in range(BURN):
                        starts.turn()
                        starts.read()
                    effects = law_learning.averaged(starts, 2, given.kept)[0] / engine.scales
                    found = np.zeros((2, len(effects), problem.test.size))
                    for part, codes in codes_of(problem.store, engine.rows[order], problem.test):
                        rows = order[part]
                        for at, mine in enumerate((structural[rows], ~structural[rows])):
                            found[at] += (effects[:, rows] * mine).astype(np.float32) @ (codes.astype(np.float32) - np.float32(ZERO_CODE))
                    return np.stack([[score_beyond(covariates, score) for score in of_part] for of_part in found])

                def said(label: str, start: str, parts: np.ndarray, beside: np.ndarray | None = None, seconds: float = 0.0) -> None:
                    whole, own = parts.sum(axis=0), truth.sum(axis=0)
                    row = {"law": label, "start": start, "r2": round(r2_of(whole, own), 5), "slope": round(accuracy(own * slope / engine.unit, whole.mean(axis=0))[1], 3)}
                    row |= {f"r2 of {what}": round(r2_of(score, value), 5) for what, score, value in zip(("SVs", "others"), parts, truth, strict=True) if score.any()}
                    if beside is not None:
                        row["less learned"], row["error"] = less(whole, beside.sum(axis=0), own)
                    print("LAW", name, json.dumps(row | {"seconds": round(seconds, 1)}), flush=True)

                varies = np.ones(base.size)
                right = learn_law.in_form((exact.acting, exact.log_scale), columns[:], base, varies, -16.0 + float(np.median(exact.log_scale - base)))
                own = {}
                for start in given.starts:
                    numbers = by_name(np.load(given.laws / f"{name}.{start}.npz"), design.names)
                    print("NUMBERS", name, start, json.dumps({"names": design.names, "learned": np.round(numbers, 2).tolist(), "right": np.round(right, 2).tolist()}), flush=True)
                    laws = laws_of(numbers, right, columns, base, exact, design.names, structural, FORM_SHARE[name.rsplit("_", 1)[0]])
                    for label, law in laws.items():
                        if label in own or given.ends and label not in ("learned", "true"):
                            continue
                        began = time.perf_counter()
                        found = scores_of(law)
                        if label.startswith("true"):
                            own[label] = found  # the same for every start
                        else:
                            own[start, label] = found
                        said(label, "" if label.startswith("true") else start, found, own[start, "learned"], time.perf_counter() - began)
                if given.out is not None:
                    np.savez(given.out / f"{name}.npz", truth=truth, **{label if isinstance(label, str) else " ".join(label): one for label, one in own.items()})
                for start in given.starts:
                    learned, best, none = own[start, "learned"], own["true"], np.zeros_like(own["true"])
                    for label, one in (("true's SVs", np.stack([best[0], learned[1]])), ("true's others", np.stack([learned[0], best[1]])), ("no SVs", np.stack([none[0], learned[1]]))):
                        said(label, start, one, learned)
                    said("true, no SVs", start, np.stack([none[0], best[1]]), learned)

            on_genotypes(problem, SEED, work)


if __name__ == "__main__":
    main()
