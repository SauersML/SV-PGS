"""With few cases, what can carry a prediction at all? The most that each source of knowledge can give, calculated for a whole genome.

    python -m benchmarks.few_cases_sources [--people 100000] [--draws 200000]

No genotypes and no fit. A genome is ``INDEPENDENT_PIECES`` records without linkage. A record's effects on the disease and on whatever else is known are drawn from one law, each source sees them with
normal noise, and r2 is that of the exact posterior mean of the disease's effects given all sources: nobody can do better with the same data. What the sources are worth is said in one unit, the
information: how many people's worth of a standardized genotype's log odds a source holds, N K (1 - K) for a study of N people with a share K of cases.

**The laws** come from what is printed about people's diseases (``prior_study.published_prior``): how many variants act, how that varies, and how much of the log odds' variance they explain. A record of
size k has the chance w_k N_k / M and the variance V / N_k (``prior_study.known_law``).

**The sources**

- own cases, with one variance for all effects (ridge regression) or with the true law;
- annotations: which records are conserved or coding, with the printed enrichments;
- relatives of the disease in the same people: another disease with 5 % cases, or a measured trait;
- a published study of the same disease in other people, whose effects correlate with ours by ``ACROSS``;
- people's ages and their relatives' diseases, which only add information to the own cases (``own_information``).

**How to use a published study** (``ways``). Its finished score can be added to the finished own one with the best two weights; the own fit can learn what the published effects leave,
b = w published + d, with one law for d or with one for each size of the published effect; or both studies' data give the exact posterior. The first needs no new fit, the last the other study's z."""
from __future__ import annotations

import argparse

import numpy as np
from scipy.stats import norm

from benchmarks.prior_study.published_prior import ACTING, DISEASES, INDEPENDENT_PIECES, SPREAD

EXPLAINED = float(np.median([variance for _acting, variance in DISEASES.values()]))
"""The variance of the log odds that common variants explain, the median of 26 diseases."""
MEASURED = 0.18
"""The share of a measured trait's variance that they explain, as in ``published_prior``."""
ACROSS = 0.9
"""The correlation of a disease's effects between two studies of it."""
ENRICHED = ((0.03, 13.3), (0.015, 7.0))
"""Conserved places and coding sequence: their share of the records, and how much more of the heritability a record there has."""
OFTEN = 0.5
"""The most records of a class that may act."""
CASES = (60, 100, 300, 1_000)
SEED = 20261218


def sizes(kind: str, count: int = 25) -> tuple[np.ndarray, np.ndarray]:
    """The chance of each size of a record's effect, and its variance where all effects together have the variance 1. The first size is 0."""
    places = np.linspace(-2.5, 2.5, count)
    weights, acting = norm.pdf(places) / norm.pdf(places).sum(), ACTING[kind] * 10.0 ** (SPREAD[kind] * places)
    chance = weights * acting / INDEPENDENT_PIECES
    return np.append(1.0 - chance.sum(), chance), np.append(0.0, 1.0 / acting)


def reached(chance: np.ndarray, size: np.ndarray, relation: np.ndarray, information: np.ndarray, classes: tuple[tuple[float, float], ...] = (), draws: int = 200_000) -> float:
    """r2 of the exact posterior mean of the first trait's effects. ``relation`` is the traits' covariance at an acting record of size 1, ``information`` what each trait's study holds.

    ``classes``: the share of the records in a class that is known, and how much more of the variance such a record expects; all others expect less, so that the sum stays. It is in how often they act, up to
    ``OFTEN`` of them, and beyond that in the size."""
    rng, traits, root = np.random.default_rng(SEED), len(information), np.sqrt(information)
    left = 1.0 - sum(share for share, _more in classes)
    kinds, found = [*classes, (left, (1.0 - sum(share * more for share, more in classes)) / left)], 0.0
    for share, more in kinds:
        times = min(more, OFTEN / chance[1:].sum())
        often, variance = np.append(1.0 - times * chance[1:].sum(), times * chance[1:]), size * more / times
        seen = np.eye(traits) + variance[:, None, None] * (root[:, None] * relation * root)
        turned, scales, heights = np.linalg.cholesky(seen), np.linalg.inv(seen), np.log(often) - 0.5 * np.linalg.slogdet(seen)[1]
        middles = variance[:, None] * np.einsum("e,kef->kf", relation[0] * root, scales)
        for part in range(size.size):
            z = rng.standard_normal((draws if part == 0 else draws // 5, traits)) @ turned[part].T
            weight = heights - 0.5 * np.einsum("ne,kef,nf->nk", z, scales, z)
            weight = np.exp(weight - weight.max(axis=1, keepdims=True))
            found += share * often[part] * np.mean(np.square(np.sum(weight * (z @ middles.T), axis=1) / weight.sum(axis=1)))
    return float(found * INDEPENDENT_PIECES / relation[0, 0])


def ridge(information: float, explained: float) -> float:
    """The same with one variance for all effects."""
    strength = information * explained / INDEPENDENT_PIECES
    return strength / (1.0 + strength)


def own_information(share: float) -> dict[str, float]:
    """What people's ages, sex and relatives add to the own cases: the information over that of a model that has only the cases.

    ``ages``: the risk differs between people by a log-normal factor of width 1. A logistic model with age and sex among its covariates already knows it; what the liability adds is that a case at a low
    risk has a higher one. ``relatives``: two parents and 1.5 siblings, each with a quarter of a person's own information about the person's genotype, told by everybody, at three times the share of cases,
    for they have lived longer."""
    risks = np.minimum(share * np.exp(np.random.default_rng(SEED).standard_normal(100_000) - 0.5), 0.5)
    weight, steep = risks * (1.0 - risks), norm.pdf(norm.isf(risks)) / (risks * (1.0 - risks))
    relatives = 3.5 * 0.25 * np.square(norm.pdf(norm.isf(3.0 * share))) / (3.0 * share * (1.0 - 3.0 * share)) / (np.square(norm.pdf(norm.isf(share))) / (share * (1.0 - share)))
    return {"ages": float(weight.sum() * (weight @ np.square(steep)) / np.square(weight @ steep)), "relatives": 1.0 + float(relatives)}


def _mean(z: np.ndarray, information: np.ndarray, relation: np.ndarray, chance: np.ndarray, size: np.ndarray) -> np.ndarray:
    """The posterior mean of the first trait's effects from all traits' ``z`` [records, traits]."""
    root = np.sqrt(information)
    seen = np.eye(root.size) + size[:, None, None] * (root[:, None] * relation * root)
    scales = np.linalg.inv(seen)
    weight = np.log(np.maximum(chance, 1e-300)) - 0.5 * np.linalg.slogdet(seen)[1] - 0.5 * np.einsum("ne,kef,nf->nk", z, scales, z)
    weight = np.exp(weight - weight.max(axis=1, keepdims=True))
    return np.einsum("nk,nf,kfe,e,k->n", weight / weight.sum(axis=1, keepdims=True), z, scales, relation[0] * root, size, optimize=True)


def _law_of(values: np.ndarray, places: np.ndarray, rounds: int = 200) -> np.ndarray:
    """The shares of normal laws with the variances ``places`` under which ``values`` are likeliest."""
    height = np.exp(-0.5 * np.square(values)[:, None] / places) / np.sqrt(places)
    shares = np.full(places.size, 1.0 / places.size)
    for _round in range(rounds):
        shares = np.mean(height * shares / (height @ shares)[:, None], axis=0)
    return shares


def ways(kind: str, own: float, published: float, genomes: int = 4, classes: int = 8) -> dict[str, float]:
    """r2 of each way to use a published study of the disease beside the ``own`` information."""
    rng, (chance, size), count = np.random.default_rng([SEED, 1]), sizes(kind), genomes * INDEPENDENT_PIECES
    deviation = np.sqrt(EXPLAINED * size[rng.choice(size.size, count, p=chance)])
    ours = deviation * rng.standard_normal(count)
    theirs = ACROSS * ours + np.sqrt(1.0 - ACROSS**2) * deviation * rng.standard_normal(count)
    z = np.column_stack([np.sqrt(own) * ours, np.sqrt(published) * theirs]) + rng.standard_normal((count, 2))
    one, both, informed = np.full((1, 1), EXPLAINED), EXPLAINED * np.array([[1.0, ACROSS], [ACROSS, 1.0]]), np.array([own, published])
    alone, told = _mean(z[:, :1], informed[:1], one, chance, size), _mean(z[:, 1:], informed[1:], one, chance, size)

    def beyond(groups: int) -> np.ndarray:
        weight = (told @ ours) / (told @ told)  # one number, taken as known here
        left, score = ours - weight * told, weight * told
        for rows in np.array_split(np.argsort(np.abs(told)), groups):
            places = np.mean(np.square(left[rows])) * np.geomspace(1e-4, 1e4, 30)
            score[rows] += _mean((z[rows, 0] - np.sqrt(own) * weight * told[rows])[:, None], informed[:1], np.ones((1, 1)), _law_of(left[rows], places), places)
        return score

    pair = np.column_stack([alone, told])
    scores = {
        "own alone": alone, "published alone": told, "both finished scores, best weights": pair @ np.linalg.solve(pair.T @ pair, pair.T @ ours), "own fit beyond the published": beyond(1),
        "the same, a law for each size of the published effect": beyond(classes), "both studies' data": _mean(z, informed, both, chance, size),
    }
    return {way: float((score @ ours) ** 2 / (score @ score) / (ours @ ours)) for way, score in scores.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--people", type=int, default=100_000)
    parser.add_argument("--draws", type=int, default=200_000)
    options = parser.parse_args()
    people, draws, alone = options.people, options.draws, np.zeros((1, 1)) + EXPLAINED
    print("law\tcases\tsource\tr2")
    for kind in ("disease", "few cases"):
        chance, size = sizes(kind)

        def told(own: float, *others: tuple[float, float, float]) -> float:
            """With other traits: the correlation of their effects with the disease's, the variance that theirs explain, and what their study holds."""
            spread = np.sqrt([EXPLAINED, *(explained for _relation, explained, _information in others)])
            unit = np.eye(1 + len(others))
            unit[0, 1:] = unit[1:, 0] = close = np.array([relation for relation, _explained, _information in others])
            unit[1:, 1:] += np.outer(close, close) * (1.0 - np.eye(len(others)))  # two others have in common what each has with the disease
            return reached(chance, size, unit * np.outer(spread, spread), np.array([own, *(information for _relation, _explained, information in others)]), draws=draws)

        for cases in CASES:
            share = cases / people
            own, more = people * share * (1.0 - share), own_information(share)
            related, measured = (0.5, EXPLAINED, people * 0.05 * 0.95), (0.6, MEASURED, float(people))
            rows = {
                "own cases, one variance (ridge)": ridge(own, EXPLAINED),
                "own cases, true law": told(own),
                "+ annotations": reached(chance, size, alone, np.array([own]), ENRICHED, draws),
                "+ people's ages": told(own * more["ages"]),
                "+ relatives' diseases": told(own * more["relatives"]),
                "+ a disease with 5 % cases, r .5": told(own, related),
                "+ a measured trait, r .3": told(own, (0.3, MEASURED, float(people))),
                "+ a measured trait, r .6": told(own, measured),
                **{f"+ published, {count:,} cases": told(own, (ACROSS, EXPLAINED, count * 10 / 11)) for count in (2_000, 10_000, 50_000)},
                "+ the disease, the trait r .6 and 10,000 published cases": told(own, related, measured, (ACROSS, EXPLAINED, 10_000 * 10 / 11)),
            }
            for source, r2 in rows.items():
                print(f"{kind}\t{cases}\t{source}\t{r2:.4f}", flush=True)
        for cases in (100, 1_000, 5_000, 20_000):
            for way, r2 in ways(kind, cases * (1.0 - cases / people), 10_000 * 10 / 11).items():
                print(f"{kind}\t{cases}\tWAY {way}\t{r2:.4f}", flush=True)


if __name__ == "__main__":
    main()
