"""A hundred diseases of the same people: each has a prior of its own, and all together show which priors diseases have.

    uv run python -m benchmarks.prior_study.shared_prior solve --pieces PIECES --cohort 0 --traits 0 100 --out SOLVED --threads 16
    uv run python -m benchmarks.prior_study.shared_prior share --out SOLVED --cohort 0

The genome is one piece (``many_regions.py``) from each of ``REGIONS`` regions. A fixed set of priors, ``CANDIDATES`` at ``LEVELS``, is solved for each disease by mean field. A level is the
variance of the *liability* that the prior expects from the genome, so it means the same for a rare disease and a common one.

**Likelihood.** Each person's logistic likelihood is replaced by the normal one that has its slope and curvature, averaged over the predictor's normal law, at the disease's average solution
(``binary_likelihood``). It is the same for all priors of a disease, so their evidences can be compared: the bound plus the determinant of the linked effects.

**Sharing.** With L_dk the log evidence of prior k for disease d, the weights w are those that maximize sum_d log sum_k w_k exp(L_dk) plus a Dirichlet's log density, whose counts add up to
``PULL`` and are spread like ``beforehand``. Disease d then gives prior k the share w_k exp(L_dk) / sum. A disease with many cases decides for itself, one with few takes what the others show.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from benchmarks.prior_study.many_regions import MEGABASES, PIECES, SEED, TRAIN, ascent, components, label, linked_effects, shape_of
from benchmarks.prior_study.published_prior import INDEPENDENT_PIECES
from sv_pgs.binary_likelihood import logistic_expectations

REGIONS, AUTOSOMES = 24, 2_880
"""Regions in the genome; megabases in a real one."""
SHAPES = [("width", value) for value in (0.0, 1.0, 2.0, 3.0, 4.5, 6.0, 9.0, 12.0)] + [("share", value) for value in (0.1, 0.01, 0.003, 0.001, 0.0003, 0.0001)]
CANDIDATES = [(kind, value, power) for power in (-0.5, -1.0) for kind, value in SHAPES]
"""Kind, value and power, as in ``many_regions.py``."""
LEVELS = 0.0025 * 2.0 ** np.arange(8)
ROUNDS = 3
"""How often each person's normal likelihood is formed: first at no effects, then at the average solution."""
PULL = 1.0
RARE, COMMON = (0.005, 0.01, 0.015), (0.03, 0.1, 0.3)


def law_of(cohort: int, trait: int) -> dict[str, float]:
    """A disease's law. Most follow what is published for people's traits (``published_prior.py``): .01 to .5 acting records from a frequency of 1 % on for each independent piece of the
    genome, the power of the frequency around -.65. The last of every hundred is different from all others: every record acts."""
    rng = np.random.default_rng([SEED, cohort, trait, 1])
    law = {"per_piece": float(np.exp(rng.uniform(np.log(0.01), np.log(0.5)))), "power": float(rng.normal(-0.65, 0.15)), "heritability": float(np.exp(rng.uniform(np.log(0.02), np.log(0.2)))),
           "cases": float(rng.choice(RARE if rng.random() < 0.6 else COMMON))}
    return law | ({"per_piece": np.inf} if trait % 100 == 99 else {})


def genome(folder: Path, cohort: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Genotypes less their mean [records, people], each record's variance in training, and where each piece begins."""
    rng = np.random.default_rng([SEED, cohort, 0])
    files = sorted(folder.glob("*.npz"))
    values, spreads, ends = [], [], [0]
    for place in rng.permutation(len(files))[:REGIONS]:
        kept = np.load(files[place])
        mine = kept["piece"] == rng.integers(PIECES)
        part = np.asarray(np.load(files[place].with_suffix(".npy"), mmap_mode="r")[mine], dtype=np.float32)
        part -= part[:, :TRAIN].mean(axis=1, dtype=np.float64)[:, None].astype(np.float32)
        values.append(part)
        spreads.append(kept["spread"][mine])
        ends.append(ends[-1] + part.shape[0])
    return np.concatenate(values), np.concatenate(spreads), np.array(ends)


def disease(values: np.ndarray, spread: np.ndarray, cohort: int, trait: int) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Its law, who has it, and everybody's genetic value on the liability."""
    law, rng = law_of(cohort, trait), np.random.default_rng([SEED, cohort, trait, 2])
    pieces = REGIONS * MEGABASES / AUTOSOMES * INDEPENDENT_PIECES
    law["share"] = min(1.0, law["per_piece"] * pieces / np.count_nonzero(spread >= 2 * 0.01 * 0.99))
    variance = law["heritability"] * spread ** law["power"] / (law["share"] * np.sum(spread ** (1 + law["power"])))
    acting = rng.random(spread.size) < law["share"]
    while not acting.any():  # without one there is nothing to predict, and no r2
        acting = rng.random(spread.size) < law["share"]
    effects = np.where(acting, np.sqrt(variance) * rng.standard_normal(spread.size), 0.0)
    genetic = (effects.astype(np.float32) @ values).astype(np.float64)
    liability = genetic + np.sqrt(1 - law["heritability"]) * rng.standard_normal(genetic.size)
    return law | {"acting": int(np.count_nonzero(effects))}, liability > norm.isf(law["cases"]), genetic


def solve(arguments: argparse.Namespace) -> None:
    values, spread, ends = genome(arguments.pieces, arguments.cohort)
    train, test = values[:, :TRAIN], values[:, TRAIN:]
    squares = np.square(train)
    places = [slice(first, last) for first, last in zip(ends[:-1], ends[1:])]
    settings = [(place, level) for place in range(len(CANDIDATES)) for level in range(LEVELS.size)]
    arguments.out.mkdir(parents=True, exist_ok=True)
    print("COHORT", arguments.cohort, values.shape, flush=True)
    for trait in range(*arguments.traits):
        began = time.perf_counter()
        law, sick, genetic = disease(values, spread, arguments.cohort, trait)
        y = sick[:TRAIN].astype(np.float64)
        share = y.mean()
        factor = norm.pdf(norm.isf(share)) / (share * (1 - share))  # log odds for one unit of the liability
        centre, width = np.full(TRAIN, np.log(share / (1 - share))), np.zeros(TRAIN)
        starts = np.zeros((len(settings), spread.size))
        for _ in range(ROUNDS):
            chance, omega, _ = logistic_expectations(centre, width)
            target = y - chance + omega * centre
            root = np.sqrt(omega).astype(np.float32)
            q = train @ (target - omega * target.sum() / omega.sum()).astype(np.float32)
            blocks = []
            for place in places:
                scaled = train[place] * root
                along = scaled @ root / np.float32(np.sqrt(omega.sum()))
                blocks.append(np.ascontiguousarray(scaled @ scaled.T - along[:, None] * along, np.float32))
            level_of = np.concatenate([np.diag(block) for block in blocks]).astype(np.float64)

            def one(number: int) -> tuple[np.ndarray, np.ndarray, float, float, int]:
                which, level = settings[number]
                kind, value, power = CANDIDATES[which]
                nodes, logw = shape_of(kind, value)
                scale = LEVELS[level] * factor**2 * spread**power / np.sum(spread ** (1 + power))
                offset, half, _ = components(scale, level_of, nodes, logw)
                effects, variance, bound, term, sweeps = np.zeros(spread.size), np.zeros(spread.size), 0.0, 0.0, 0
                for block, place in zip(blocks, places):
                    effects[place], variance[place], found, turns = ascent(block, q[place].astype(np.float64), level_of[place], offset[place], half[place], np.arange(block.shape[0]), 1_000, 1e-3, starts[number, place])
                    bound, term, sweeps = bound + found, term + linked_effects(block, variance[place])[0], max(sweeps, turns)
                return effects, variance, bound, term, sweeps

            with threadpool_limits(1), ThreadPoolExecutor(arguments.threads) as pool:
                found = list(pool.map(one, range(len(settings))))
            effects, bound, term = np.stack([row[0] for row in found]), np.array([row[2] for row in found]), np.array([row[3] for row in found])
            weight = np.exp(bound + term - logsumexp(bound + term))
            starts = effects
            each = effects.astype(np.float32) @ train
            mean = weight @ each
            centre = mean + (target - omega * mean).sum() / omega.sum()
            width = (weight @ np.stack([row[1] for row in found])).astype(np.float32) @ squares + weight @ np.square(each - mean) + 1 / omega.sum()
        scores = effects.astype(np.float32) @ test
        np.savez(arguments.out / f"cohort{arguments.cohort}_{trait}.npz", bound=bound, term=term, scores=scores, truth=genetic[TRAIN:], sick=sick[TRAIN:], case_count=int(y.sum()), sweeps=np.array([row[4] for row in found]), law=json.dumps(law))
        r2 = np.square([np.corrcoef(score, genetic[TRAIN:])[0, 1] if score.std() > 0 else 0.0 for score in (weight @ scores, *scores)])
        top = int(np.argmax(bound + term))
        print("DISEASE", arguments.cohort, trait, json.dumps({name: round(value, 4) for name, value in law.items()} | {"case_count": int(y.sum()), "r2": round(float(r2[0]), 4), "best r2 of a prior": round(float(r2[1:].max()), 4), "picked": f"{label(CANDIDATES[settings[top][0]])} at {LEVELS[settings[top][1]]:g}", "seconds": round(time.perf_counter() - began)}), flush=True)


def learned(evidence: np.ndarray, beforehand: np.ndarray, pull: float = PULL, rounds: int = 2_000) -> np.ndarray:
    """The weights over the priors. ``evidence`` [diseases, priors]."""
    weights = beforehand.copy()
    for _ in range(rounds):
        with np.errstate(divide="ignore"):
            logs = evidence + np.log(weights)
        shares = np.exp(logs - logsumexp(logs, axis=1, keepdims=True))
        weights = (shares.sum(axis=0) + pull * beforehand) / (evidence.shape[0] + pull)
    return weights


def share(arguments: argparse.Namespace) -> None:
    files = sorted(arguments.out.glob(f"cohort{arguments.cohort}_*.npz"), key=lambda file: int(file.stem.rpartition("_")[2]))
    rows = [dict(np.load(file)) for file in files]
    laws = [json.loads(str(row["law"])) for row in rows]
    even = np.full(rows[0]["bound"].size, 1 / rows[0]["bound"].size)
    arms = {}
    for name, evidence in (("bound + term", np.stack([row["bound"] + row["term"] for row in rows])), ("bound", np.stack([row["bound"] for row in rows]))):
        arms[f"alone, {name}"] = np.log(even) + evidence
        arms[f"shared, {name}"] = np.log(learned(evidence, even)) + evidence
        arms[f"shared by the others, {name}"] = np.stack([np.log(learned(np.delete(evidence, d, axis=0), even, rounds=300)) + evidence[d] for d in range(len(rows))])
        weights = learned(evidence, even).reshape(len(CANDIDATES), LEVELS.size)
        print("WEIGHTS", name, json.dumps({label(CANDIDATES[place]): np.round(row, 3).tolist() for place, row in enumerate(weights) if row.sum() > 0.01}), flush=True)
    table = {}
    for arm, logs in arms.items():
        weight = np.exp(logs - logsumexp(logs, axis=1, keepdims=True))
        table[arm] = np.array([np.corrcoef(weight[d] @ row["scores"], row["truth"])[0, 1] ** 2 for d, row in enumerate(rows)])
    cases, base = np.array([law["cases"] for law in laws]), table["alone, bound + term"]
    for arm, found in table.items():
        apart = found - base
        for name, group in (("under 2 %", cases < 0.02), *((f"{100 * one:g} %", cases == one) for one in (*RARE, *COMMON))):
            if group.any():
                print("ARM", arm, "|", name, "|", int(group.sum()), f"| r2 {found[group].mean():.4f} | less alone {apart[group].mean():+.4f} ({apart[group].std(ddof=1) / np.sqrt(group.sum()) if group.sum() > 1 else np.nan:.4f}) | worst {apart[group].min():+.4f}", flush=True)
        print("ODD", arm, *(f"{found[d]:.4f} ({apart[d]:+.4f})" for d, law in enumerate(laws) if law["share"] == 1.0), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("solve", "share"))
    parser.add_argument("--pieces", type=Path)
    parser.add_argument("--cohort", type=int, required=True)
    parser.add_argument("--traits", type=int, nargs=2, default=(0, 100))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    {"solve": solve, "share": share}[arguments.what](arguments)


if __name__ == "__main__":
    main()
