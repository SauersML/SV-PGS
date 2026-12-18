"""The best score anybody can make from these people: the exact posterior mean under the prior the effects came from.

Three scores for each trait:

- ``with``: all records, the SVs with their true genotypes.
- ``without``: the other records alone, under their own true prior.
- ``guessed``: the other records and each SV as they predict it (``tagging``), with the SV's own prior. No score without
  SV genotypes can be better, but for the errors of a linear guess; the lead over ``without`` is what an imputation
  panel gives.

Both scores without SV genotypes know the variance that the unseen part of the SVs adds to the noise. Effects are zero or
normal, so a Gibbs sampler that keeps exact zeros is fast: only a causal record's change costs a pass over the records.

Traits come from ``traits``' folders, or are drawn here from the same prior (``--draw``). A trait at another heritability
is the same trait with its genetic values and its noise rescaled.

    python -m benchmarks.prior_study.ceiling --cohort <cohort> --tagging <tagging/tagging.npz> --draw 32 --ratios 10 \
        --people 10000 --heritabilities 0.05 --out <ceilings.jsonl>
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba
import numpy as np
from scipy import linalg

from benchmarks.judge import accuracy, accuracy_beyond
from benchmarks.machine import processor
from benchmarks.prior_study.arms import Cohort
from benchmarks.prior_study.tagging import SV, all_counts, beyond, blocks, products
from benchmarks.prior_study.traits import ALPHA, STUDY_SEED

LINKED = 0.2
"""The correlation from which one record can take another's effect over in one move."""
CAUSAL = 0.01
TAG = 0.1
"""The squared correlation from which a record counts as one that could be taken for the SV."""
DRAWS = 4_000
MOST_AT_ONCE = 20_000
"""Above so many records the matrices are kept in single precision, and an SV's neighbours are those within ``WINDOW`` base pairs."""
WINDOW = 250_000
ALL_GIVEN = np.zeros(0, dtype=np.int64)


@numba.njit(cache=True, nogil=True)
def _weigh(field, gram, noise, offset, conditional, beta, partners, first, last, moving, out):
    """The logs of how likely each partner is to carry the effect of ``moving``, and the log of their sum."""
    peak = -np.inf
    for at in range(first, last):
        k = partners[at]
        out[at - first] = -np.inf
        if k == moving or beta[k] == 0.0:
            shift = (field[k] + gram[moving, k] * beta[moving]) / noise
            out[at - first] = offset[k] + 0.5 * shift * shift * conditional[k]
            peak = max(peak, out[at - first])
    total = 0.0
    for at in range(last - first):
        total += np.exp(out[at] - peak)
    return peak + np.log(total)


@numba.njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def _change(field, column, step):
    for other in range(field.size):
        field[other] -= column[other] * step


@numba.njit(cache=True, nogil=True)
def conditional_terms(gram, noise, causal, variance, conditional, offset):
    """Each effect's variance given that it isn't zero and all others are known, and the log odds that it isn't, less what its score says."""
    for j in range(variance.size):
        if variance[j] > 0.0 and causal[j] > 0.0:
            ratio = variance[j] * gram[j, j] / noise
            conditional[j] = variance[j] / (1.0 + ratio)
            offset[j] = np.log(causal[j]) - np.log1p(-causal[j]) - 0.5 * np.log1p(ratio)


@numba.njit(cache=True, nogil=True)
def sweep_once(field, gram, noise, offset, conditional, beta, which, starts, partners, here, there, tally, counts):
    """One sweep in place over effects that are zero or normal with one of several variances: a new value for each effect ``beta``
    given the others, then moves of effects to linked records. ``offset`` and ``conditional`` [variances, records] are
    ``conditional_terms`` for each variance, and ``which`` says whose variance an effect has that isn't zero. ``field`` is the score
    less what the effects explain. If it ``counts``, each effect's conditional mean, probability of not being zero and mean square
    are added to ``tally`` [3, records]. ``here`` and ``there`` have room for the most partners of a record."""
    chances = np.empty(offset.shape[0])
    for j in range(beta.size):
        if conditional[0, j] == 0.0:
            continue
        # Most effects are zero, and for these the diagonal, which is spread over the whole matrix, needn't be read.
        shift = (field[j] if beta[j] == 0.0 else field[j] + gram[j, j] * beta[j]) / noise
        highest = 0.0
        for v in range(chances.size):
            chances[v] = offset[v, j] + 0.5 * shift * shift * conditional[v, j]
            highest = max(highest, chances[v])
        total = np.exp(-highest)
        for v in range(chances.size):
            chances[v] = 1.0 if chances[v] == highest else np.exp(chances[v] - highest)  # both are infinite if it is sure not to be zero
            total += chances[v]
        if counts:
            for v in range(chances.size):
                chance, centre = chances[v] / total, conditional[v, j] * shift
                tally[0, j] += chance * centre
                tally[1, j] += chance
                tally[2, j] += chance * (centre * centre + conditional[v, j])
        target, value = np.random.random() * total, 0.0
        for v in range(chances.size):
            target -= chances[v]
            if target < 0.0:
                which[j], value = v, conditional[v, j] * shift + np.sqrt(conditional[v, j]) * np.random.standard_normal()
                break
        if value != beta[j]:
            _change(field, gram[j], value - beta[j])
            beta[j] = value
    active = np.flatnonzero(beta)
    for _move in range(active.size):
        place = np.random.randint(active.size)
        j = active[place]
        odds, spread = offset[which[j]], conditional[which[j]]
        if odds[j] == np.inf:  # sure not to be zero, so it can't move away
            continue
        first, last = starts[j], starts[j + 1]
        leaving = _weigh(field, gram, noise, odds, spread, beta, partners, first, last, j, here)
        target, running, chosen = np.random.random(), 0.0, first
        for at in range(first, last):
            weight = np.exp(here[at - first] - leaving)
            if weight > 0.0:
                chosen = at
                running += weight
                if running >= target:
                    break
        k = partners[chosen]
        if k != j:
            returning = _weigh(field, gram, noise, odds, spread, beta, partners, starts[k], starts[k + 1], j, there)
            if np.log(np.random.random()) >= leaving - returning:
                continue
        shift = (field[k] + gram[j, k] * beta[j]) / noise
        value = spread[k] * shift + np.sqrt(spread[k]) * np.random.standard_normal()
        _change(field, gram[j], -beta[j])
        _change(field, gram[k], value)
        beta[j] = 0.0
        beta[k], which[k] = value, which[j]
        active[place] = k


@numba.njit(cache=True, nogil=True)
def _learn(beta, group, level, share, size, usual):
    """Draw each group's share of records with an effect (every share was as likely) and its variance per allele (it was
    ``usual``, with the weight of two effects) given the effects."""
    for g in range(share.size):
        members = effects = 0
        squares = 0.0
        for j in range(beta.size):
            if group[j] == g and level[j] > 0.0:
                members += 1
                if beta[j] != 0.0:
                    effects += 1
                    squares += beta[j] ** 2 / level[j]
        share[g] = min(max(np.random.beta(1.0 + effects, 1.0 + members - effects), 1e-12), 1.0 - 1e-12)
        size[g] = (2.0 * usual + squares) / np.random.chisquare(2.0 + effects)


@numba.njit(cache=True, nogil=True)
def posterior_mean(gram, score, noise, causal, variance, starts, partners, burn, sweeps, seed, group):
    """The mean of each effect (its exact conditional mean, averaged over the sweeps), its probability of not being zero, and
    [groups, 2] the mean share of records with an effect and the mean log of their variance in each group.

    With ``group``, the number of each record's group, these two are not given but learned with the effects, for each group:
    ``causal`` and ``variance`` are then only where the search starts, and the variances' ratios within a group. With
    ``ALL_GIVEN`` nothing is learned."""
    np.random.seed(seed)
    records, groups = score.size, group.max() + 1 if group.size else 0
    beta, which, field, tally = np.zeros(records), np.zeros(records, dtype=np.int64), score.copy(), np.zeros((3, records))
    conditional, offset = np.zeros((1, records)), np.full((1, records), -np.inf)
    level, usual, causal, variance = variance.copy(), 1.0, causal.copy(), variance.copy()
    share, size, learned = np.zeros(groups), np.zeros(groups), np.zeros((groups, 2))
    conditional_terms(gram, noise, causal, variance, conditional[0], offset[0])
    room = 1
    for j in range(records):
        room = max(room, starts[j + 1] - starts[j])
    here, there = np.empty(room), np.empty(room)
    for sweep in range(burn + sweeps):
        sweep_once(field, gram, noise, offset, conditional, beta, which, starts, partners, here, there, tally, sweep >= burn)
        if groups:
            _learn(beta, group, level, share, size, usual)
            for j in range(records):
                if level[j] > 0.0:
                    causal[j], variance[j] = share[group[j]], size[group[j]] * level[j]
            conditional_terms(gram, noise, causal, variance, conditional[0], offset[0])
            if sweep >= burn:
                learned[:, 0] += share
                learned[:, 1] += np.log(size)
    return tally[0] / sweeps, tally[1] / sweeps, learned / sweeps


def linked(gram: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each record's partners, itself included: the bounds of its part of the second array."""
    root = np.sqrt(np.maximum(np.diag(gram), 1e-12))
    lists = [np.flatnonzero((np.abs(row) > LINKED * scale * root) | (np.arange(root.size) == j)) for j, (row, scale) in enumerate(zip(gram, root))]
    return np.cumsum([0, *map(len, lists)]), np.concatenate(lists)


def left_by_ridge(gram: np.ndarray, targets: np.ndarray, others: np.ndarray, penalty: np.ndarray, near: list[np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """What a ridge regression on ``others``, with a penalty for each, leaves of the ``targets``: Q1 = z'Az and Q2 = z'AAz
    over z'z, A = (I + X D X')^-1. With D the others' effect variances over the noise, people x variance x Q1 / noise is
    what the data say about a target's own effect once the others' effects are averaged over. ``near``: for each target the
    places in ``others`` that count, where all of them are too many for one factorization. Without it the regression's weights
    [others, targets] come third."""
    if near is not None:
        found = [left_by_ridge(gram, targets[index : index + 1], others[usable], penalty[usable]) for index, usable in enumerate(near)]
        return np.concatenate([q1 for q1, *_rest in found]), np.concatenate([q2 for _q1, q2, _weights in found]), None
    cross, square = gram[np.ix_(others, targets)].astype(np.float64), np.diag(gram)[targets].astype(np.float64)
    core = gram[np.ix_(others, others)].astype(np.float64)
    core[np.diag_indices_from(core)] += penalty
    weights = linalg.cho_solve(linalg.cho_factor(core, lower=True, overwrite_a=True, check_finite=False), cross, check_finite=False)
    explained = np.einsum("ok,ok->k", cross, weights)
    return 1.0 - explained / square, 1.0 - (explained + np.einsum("o,ok,ok->k", penalty, weights, weights)) / square, weights


def told(scores: np.ndarray, signal: np.ndarray, causal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each row of the records' ``scores`` in standard errors, if one of the records at most has an effect: the first one's
    posterior mean effect in standard errors, the probability that it has one, and its part of the probability that any has."""
    shrink = signal / (1.0 + signal)
    odds = np.log(causal / (1.0 - causal)) - 0.5 * np.log1p(signal) + 0.5 * shrink * scores**2
    peak = np.maximum(odds.max(axis=1), 0.0)
    weights = np.exp(odds - peak[:, None])
    named, any_of_them = weights[:, 0], weights.sum(axis=1)
    probability = named / (any_of_them + np.exp(-peak))
    return probability * shrink[0] * scores[:, 0], probability, named / any_of_them


def one_causal(correlation: np.ndarray, signal: np.ndarray, causal: np.ndarray, strength: float, draws: int, seed: int) -> tuple[float, float, float]:
    """What the data tell about the first record's effect if no other of these records has one, by drawing their scores:
    the share of it that the posterior mean recovers, the probability that this record has an effect, and its part of the
    probability that any of them has. ``correlation``: the records' LD. ``strength``: the first record's real effect in
    standard errors. ``signal``: people x the variance a causal effect explains / noise, for each record. The posterior
    allows one effect at most."""
    values, vectors = np.linalg.eigh(correlation)
    noise = np.random.default_rng(seed).standard_normal((draws, signal.size)) @ (vectors * np.sqrt(np.maximum(values, 0.0))).T
    effect, probability, part = told(strength * correlation[0] + noise, signal, causal)
    return float(effect.mean() / strength), float(probability.mean()), float(part.mean())


def drawn(seed: int, ratio: float, structural: np.ndarray, variance: np.ndarray, frequency: np.ndarray, heritability: float) -> dict[str, np.ndarray]:
    """One trait of ``traits``' kind: 1% causal, a causal SV with ``ratio`` times an SNV's variance per allele."""
    scale = np.exp(ALPHA * np.log(2.0 * frequency * (1.0 - frequency))) * np.where(structural, ratio, 1.0)
    prior = scale * heritability / np.sum(CAUSAL * scale * variance)
    rng = np.random.default_rng([STUDY_SEED, 7_000, seed])
    effects = np.where(rng.random(scale.size) < CAUSAL, rng.standard_normal(scale.size) * np.sqrt(prior), 0.0)
    return {"effects": effects, "causal": np.full(scale.size, CAUSAL), "variance": prior}


def read_trait(folder: Path) -> dict[str, np.ndarray]:
    truth = np.load(folder / "truth.npz")
    weights, classes = truth["weights"], truth["class_index"]
    effects = np.zeros(classes.size)
    if np.any(weights[:, 1:-1]):
        raise SystemExit(f"{folder}: its effects are not zero or normal")
    effects[truth["causal"]] = truth["per_allele"]
    return {"effects": effects, "causal": weights[classes, -1], "variance": np.exp(truth["nodes"][-1] + truth["log_scale"]),
            "rest": truth["phenotype"] - truth["genetic_value"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("cohort", "tagging", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    chosen = parser.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--traits", type=Path, nargs="+", help="folders of the study's traits, all of one heritability")
    chosen.add_argument("--draw", type=int, help="how many traits to draw for each ratio")
    parser.add_argument("--ratios", type=float, nargs="+", default=[10.0])
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--traits-heritability", type=float, default=0.05)
    parser.add_argument("--heritabilities", type=float, nargs="+", default=[0.05])
    parser.add_argument("--people", type=int, nargs="+", default=[10_000])
    parser.add_argument("--european", action="store_true", help="train on Europeans only")
    parser.add_argument("--sweeps", type=int, default=4_000)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    samples, tagging = np.load(args.cohort / "samples.npz"), np.load(args.tagging)
    everyone = int((~samples["is_test"]).sum())
    cohort = Cohort.open(args.cohort, "truth", everyone)
    names = [str(name) for name in samples["group_names"]]
    rows, others, suffix = tagging["row"], tagging["others"], "_european" if args.european else ""
    structural = cohort.variants["cls"] == SV
    counts, position, large = all_counts(cohort), cohort.variants["pos"], len(cohort.codes) > MOST_AT_ONCE
    print("genotypes read", flush=True)
    frequency, spread = cohort.table["frequency"], np.concatenate([counts[block][:, cohort.training].var(axis=1) for block in blocks(len(counts))])
    if args.draw:
        traits = {(f"sv_{ratio:g}", seed): drawn(seed, ratio, structural, spread, frequency, args.traits_heritability)
                  for ratio in args.ratios for seed in range(args.first_seed, args.first_seed + args.draw)}
    else:
        traits = {(folder.name.rsplit("_", 2)[0], int(folder.name.rsplit("_s", 1)[1])): read_trait(folder) for folder in args.traits}
    keys = list(traits)
    effects_of_all = np.array([trait["effects"] for trait in traits.values()])
    genetic = sum(effects_of_all[:, block].astype(np.float32) @ counts[block].astype(np.float32) for block in blocks(len(counts)))
    rest = np.array([trait.get("rest", None) if "rest" in trait else np.sqrt(1.0 - args.traits_heritability)
                     * np.random.default_rng([STUDY_SEED, 7_001, seed]).standard_normal(samples["is_test"].size) for (_name, seed), trait in traits.items()], dtype=np.float32)
    held, guess = cohort.test, tagging[f"weights{suffix}"].astype(np.float32)
    held_covariates, held_group = cohort.covariates[held], samples["group"][held]
    held_values = counts[:, held].astype(np.float32)
    held_guessed = guess @ held_values[others]
    unique = beyond(held_values[rows] - held_guessed, held_covariates)
    if args.european:
        europeans = samples["group"] == names.index("EUR")
        pool = np.flatnonzero(europeans & ~samples["is_test"])
        chosen_people = [np.sort(np.random.default_rng(0).choice(pool, size=min(count, pool.size), replace=False)) for count in args.people]
    else:
        chosen_people = [Cohort.open(args.cohort, "truth", count).training for count in args.people]
    out = open(args.out, "a")
    for training in chosen_people:
        covariates = cohort.covariates[training][:, : 4 if args.european else None]
        gram, scores = products(counts[:, training], np.concatenate([genetic, rest])[:, training], covariates, np.float32 if large else np.float64)
        scores = np.split(scores.T, 2)
        transform = np.zeros((rows.size, gram.shape[0]), dtype=gram.dtype)
        transform[:, others] = guess
        guessed_gram = gram.copy()
        guessed_gram[rows] = transform @ gram
        guessed_gram[:, rows] = guessed_gram[rows].T
        guessed_gram[np.ix_(rows, rows)] = transform @ gram @ transform.T
        seen, alone = np.diag(gram)[rows] / training.size, np.diag(guessed_gram)[rows] / training.size
        cross = np.einsum("kj,kj->k", transform, gram[rows]) / training.size
        unseen = np.maximum(seen + alone - 2.0 * cross, 0.0)
        places = {"with": linked(gram), "guessed": linked(guessed_gram)}
        guessed_gram = guessed_gram.astype(np.float32, copy=False)
        sampled = gram.astype(np.float32, copy=False)  # the sampler waits for memory most of the time
        print(f"{training.size} people: products done; SVs unseen on average {np.mean(unseen / np.maximum(seen, 1e-12)):.3f}", flush=True)

        scale = np.sqrt(np.maximum(np.diag(gram), 1e-12))
        squared = (gram[np.ix_(rows, others)] / scale[rows, None] / scale[None, others]) ** 2
        best_tags = [np.round(np.sort(row)[-20:][::-1], 3).tolist() for row in squared]
        averaged = {}
        for heritability in args.heritabilities:
            for name in dict.fromkeys(name for name, _seed in keys):
                trait = next(trait for (other, _seed), trait in traits.items() if other == name)
                variance = trait["variance"] * heritability / args.traits_heritability
                usable = others[(variance[others] > 0) & (np.diag(gram)[others] > 0)]
                near = [np.flatnonzero(np.abs(position[usable] - position[row]) <= WINDOW) for row in rows] if large else None
                averaged[name, heritability] = (*left_by_ridge(gram, rows, usable, (1.0 - heritability) / (trait["causal"][usable] * variance[usable]), near), usable)
                out.write(json.dumps({"arm": "prior", "trait": name, "heritability": heritability, "people": int(training.size), "european": args.european,
                                      "causal": trait["causal"][rows].tolist(), "explains": (variance[rows] * seen).tolist(), "beyond": (unseen / np.maximum(seen, 1e-12)).tolist(),
                                      "q1": averaged[name, heritability][0].tolist(), "q2": averaged[name, heritability][1].tolist()}) + "\n")

        def one(task):
            (index, heritability, arm), started = task, time.perf_counter()
            (name, seed), trait = keys[index], traits[keys[index]]
            louder = heritability / args.traits_heritability
            genetic_part, noise_part = np.sqrt(louder), np.sqrt((1.0 - heritability) / (1.0 - args.traits_heritability))
            score = genetic_part * scores[0][index] + noise_part * scores[1][index]
            variance, causal, noise = trait["variance"] * louder, trait["causal"].copy(), 1.0 - heritability
            matrix, (bounds, partners) = (sampled, places["with"]) if arm == "with" else (guessed_gram, places["guessed"])
            if arm != "with":
                noise += float(np.sum(causal[rows] * variance[rows] * unseen))
                score = score.copy()
                score[rows] = transform @ score
            if arm == "without":
                causal[rows] = 0.0
            found = [posterior_mean(matrix, score, noise, causal, variance, bounds, partners, args.sweeps // 5, args.sweeps, 1000 * index + chain, ALL_GIVEN) for chain in range(args.chains)]
            chains, present = np.array([mean for mean, *_rest in found]), np.mean([present for _mean, present, _learned in found], axis=0)
            predicted = []
            for effects in (*chains, chains.mean(axis=0)):
                shown = effects.astype(np.float32) @ held_values
                if arm != "with":
                    shown += effects[rows].astype(np.float32) @ (held_guessed - held_values[rows])
                predicted.append(shown.astype(np.float64))
            truth = genetic_part * genetic[index, held].astype(np.float64)
            judged = [accuracy_beyond(held_covariates, truth, prediction) for prediction in predicted]
            row = {"trait": name, "seed": seed, "heritability": heritability, "people": int(training.size), "european": args.european, "arm": arm,
                   "r2": judged[-1][0], "slope": judged[-1][1], "chains_r2": [r2 for r2, _slope in judged[:-1]],
                   "genetic_variance": float(beyond(truth[None], held_covariates).var()),
                   "seconds": time.perf_counter() - started, "python": platform.python_version(), "processor": processor(),
                   "groups": {names[g]: accuracy(truth[held_group == g], predicted[-1][held_group == g])[0] for g in range(len(names))}}
            error, effects = truth - predicted[-1], genetic_part * trait["effects"]
            carriers = np.flatnonzero(effects[rows])
            around = others[effects[others] != 0]
            known = left_by_ridge(gram, rows[carriers], around, noise / variance[around]) if arm == "with" and carriers.size else (np.zeros(carriers.size),) * 2
            single, causes = [], np.flatnonzero(effects)
            noise_alone = score - gram[:, causes] @ effects[causes] if arm == "with" else None
            for at, k in enumerate(carriers if arm == "with" else []):
                r = gram[rows[k]] / scale[rows[k]] / scale
                tags = np.flatnonzero((r**2 >= TAG) & (causal > 0) & (variance > 0) & (np.arange(r.size) != rows[k]))
                cluster = np.append(rows[k], tags)
                signal, strength = variance[cluster] * scale[cluster] ** 2 / noise, abs(effects[rows[k]]) * scale[rows[k]] / np.sqrt(noise)
                left = averaged[name, heritability][0][k]
                single.append({"signal": float(strength**2), "tags": int(np.sum(r[tags] ** 2 > 0.9)), "others_causal": int(np.count_nonzero(effects[tags])),
                               "one": one_causal(gram[np.ix_(cluster, cluster)] / scale[cluster, None] / scale[None, cluster], signal, causal[cluster], strength, DRAWS, index),
                               "one_untagged": one_causal(np.eye(1), signal[:1], causal[cluster[:1]], strength, DRAWS, index)[0],
                               "one_by_q1": one_causal(np.eye(1), signal[:1] * left, causal[cluster[:1]], strength * np.sqrt(left), DRAWS, index)[0]})
                # The same forms at the score this SV really had: with the other records' true effects taken out, and with the whole trait.
                weights, usable = averaged[name, heritability][2:]
                unit = np.sign(effects[rows[k]]) / np.sqrt(noise)
                for data_name, data in (("own_noise", noise_alone + gram[:, rows[k]] * effects[rows[k]]), ("whole_trait", score)) if weights is not None else ():
                    beyond_ridge = data[rows[k]] - weights[:, k] @ data[usable]
                    single[-1][f"one_{data_name}"] = float(told((unit * data[cluster] / scale[cluster])[None], signal, causal[cluster])[0][0] / strength)
                    single[-1][f"one_by_q1_{data_name}"] = float(told(np.array([[unit * beyond_ridge / scale[rows[k]] / np.sqrt(left)]]), signal[:1] * left, causal[cluster[:1]])[0][0]
                                                                 / (strength * np.sqrt(left)))
            row["svs"] = [{**(single[at] if single else {}), "sv": int(k), "record": int(rows[k]), "present": float(present[rows[k]]), "best_tags": best_tags[k], "q1": averaged[name, heritability][0][k], "q2": averaged[name, heritability][1][k], "q1_known": known[0][at], "q2_known": known[1][at],
                           "effect_held": float(chains[:, rows[k]].mean() / effects[rows[k]]), "explains": float(effects[rows[k]] ** 2 * seen[k]), "prior": float(variance[rows[k]] * seen[k]), "beyond": float(unseen[k] / seen[k]),
                           "recovered": 1.0 - float(unique[k] @ error / (effects[rows[k]] * (unique[k] @ unique[k])))} for at, k in enumerate(carriers)]
            return row

        tasks = [(index, heritability, arm) for heritability in args.heritabilities for index in range(len(keys)) for arm in ("with", "without", "guessed")]
        with ThreadPoolExecutor(args.workers) as pool:
            for row in pool.map(one, tasks):
                out.write(json.dumps(row) + "\n")
                out.flush()
    print(f"most memory: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} GB", flush=True)


if __name__ == "__main__":
    main()
