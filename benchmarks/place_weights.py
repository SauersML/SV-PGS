"""One weight per whole solution, or one per solution and place? Both against the exact posterior. The rows of ``results/place_weights``.

    uv run python -m benchmarks.place_weights OUT [--traits 40] [--workers 4]

A genome of 1, 4 or 16 places of 12 records in strong LD. An effect is N(0, 25/n) with probability 1/12 and N(0, .25/n) otherwise, the noise is 1, and both are
known, so that nothing but the averaging is compared. Coordinate ascent solves the posterior from zero in the records' order, from the ridge means, and from zero
in 64 random orders, as a fit does. The solutions are then averaged

``one``       not at all: the first solution;
``whole``     each with one weight, exp(ELBO);
``alone``     place by place: with the other places at the first solution m, solution c with d = m_c - m on place b has the evidence
                  E_b(c) = r'X_b d - |X_b d|^2 / 2 - sum_{j in b} [|x_j|^2 (v_cj - v_j) / 2 + KL_cj - KL_j];
``settled``   as ``alone``, with r less the other places' average moves, until the weights agree;
``chain``     over all combinations of one solution per place. Their ELBO is sum_b E_b(c_b) - sum_{b<b'} (X_b d_c)'(X_b' d_c'), exactly. Neighbouring places are
              summed forward and backward, farther ones settled;
``all``       over all combinations one by one, with 4 places, where they are at most two million.

Two solutions are one where |X d|^2 <= 4 / 64, on the whole genome or in the place. The exact posterior is a Gibbs sampler that draws 12 neighbouring records at a time
from all their 4,096 combinations of large and small, in two tilings of the genome; with one place its first tiling is the exact answer itself.
"""
from __future__ import annotations

import argparse
import functools
import itertools
import multiprocessing
import time
from pathlib import Path

import numpy as np
from numba import njit
from numba.typed import List
from threadpoolctl import threadpool_limits

RECORDS, ORDERS, DRAWS, HELD_OUT = 12, 64, 64, 1000
SHARE = np.array([1 - 1 / RECORDS, 1 / RECORDS])
SIZES = np.array([0.25, 25.0])
"""An effect's prior variance times the number of people: small, large."""
INSIDE = 0.97
"""The correlation of neighbouring records inside a place."""
DESIGNS = {
    # name: (people, places, the correlation across a cut, at every how many cuts, traits for each one asked for)
    "apart, 1 place": (4000, 1, 0.0, 1, 6), "apart, 4 places": (4000, 4, 0.0, 1, 2), "apart, 16 places": (4000, 16, 0.0, 1, 1),
    "apart, 16 places, 1,000 people": (1000, 16, 0.0, 1, 1), "natural cuts, 16 places": (4000, 16, 0.5, 1, 1),
    "apart, 64 places": (4000, 64, 0.0, 1, 1), "natural cuts, 64 places": (4000, 64, 0.5, 1, 1),
    "cuts of .8, 64 places": (4000, 64, 0.8, 1, 1), "cuts of .9, 64 places": (4000, 64, 0.9, 1, 1), "every fourth cut .9, 64 places": (4000, 64, 0.9, 4, 1),
    "cut through LD, 4 places": (4000, 4, INSIDE, 1, 2), "cut through LD, 16 places": (4000, 16, INSIDE, 1, 1),
}
BURNED, KEPT = 100, 1000
COLUMNS = ("design", "seed", "way", "orders", "r2", "slope", "off", "spread", "covered", "count")


@njit(cache=False)
def ascend(gram, scores, order, start, tau):
    """Coordinate ascent to its fixed point: means, variances, each record's divergence from its prior, the ELBO less its constant, sweeps."""
    count = scores.size
    mean, variance, divergence = start.copy(), np.zeros(count), np.zeros(count)
    fields = scores - gram @ mean
    last = -np.inf
    for sweep in range(100000):
        for j in order:
            square = gram[j, j]
            shift = fields[j] + square * mean[j]
            logs, means, spreads = np.zeros(2), np.zeros(2), np.zeros(2)
            for k in range(2):
                spreads[k] = 1 / (square + 1 / tau[k])
                means[k] = spreads[k] * shift
                logs[k] = np.log(SHARE[k]) - 0.5 * np.log(1 + square * tau[k]) + 0.5 * means[k] * shift
            top = logs.max()
            weight = np.exp(logs - top)
            total = weight.sum()
            weight /= total
            new = (weight * means).sum()
            variance[j] = (weight * (spreads + means**2)).sum() - new**2
            divergence[j] = shift * new - 0.5 * square * (new**2 + variance[j]) - top - np.log(total)
            fields -= gram[j] * (new - mean[j])
            mean[j] = new
        elbo = 0.5 * (mean * (scores + fields)).sum() - divergence.sum()
        for j in range(count):
            elbo -= 0.5 * gram[j, j] * variance[j]
        if elbo - last < 1e-8:
            return mean, variance, divergence, elbo, sweep + 1
        last = elbo
    return mean, variance, divergence, elbo, -1


def prepared(gram: np.ndarray, block: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per combination of large and small effects in ``block``: its log weight without data, and the posterior's covariance, packed."""
    large = np.array(list(itertools.product((0, 1), repeat=block.size)))
    precision = gram[np.ix_(block, block)][None] + np.eye(block.size)[None] / tau[large][:, None, :]
    constant = np.log(SHARE[large]).sum(axis=1) - 0.5 * np.log(tau[large]).sum(axis=1) - 0.5 * np.linalg.slogdet(precision)[1]
    rows, columns = np.triu_indices(block.size)
    return constant, np.ascontiguousarray(np.linalg.inv(precision)[:, rows, columns])


@njit(cache=False)
def drawn(gram, scores, blocks, constants, covariances, normals, uniforms):
    """The sampler: every kept round's draw, and the mean of the blocks' conditional means after each half of the rounds of each tiling."""
    count, rounds = scores.size, normals.shape[0]
    effect, image = np.zeros(count), np.zeros(count)
    draws, conditional = np.zeros((rounds - BURNED, count)), np.zeros((2, 2, count))
    half = (rounds - BURNED) // 2
    for turn in range(rounds):
        for tiling in range(2):
            for index in range(len(blocks[tiling])):
                first, stop = blocks[tiling][index, 0], blocks[tiling][index, 1]
                size = stop - first
                old = effect[first:stop].copy()
                field = np.zeros(size)
                for a in range(size):
                    field[a] = scores[first + a] - image[first + a]
                    for b in range(size):
                        field[a] += gram[first + a, first + b] * old[b]
                products = np.zeros(size * (size + 1) // 2)
                at = 0
                for a in range(size):
                    for b in range(a, size):
                        products[at] = field[a] * field[b] * (0.5 if a == b else 1.0)
                        at += 1
                packed = covariances[tiling][index]
                logs = constants[tiling][index] + packed @ products
                weight = np.exp(logs - logs.max())
                weight /= weight.sum()
                pick = min(np.searchsorted(np.cumsum(weight), uniforms[turn, tiling, index]), weight.size - 1)
                average, chosen = weight @ packed, packed[pick]
                spread, expected = np.zeros((size, size)), np.zeros((size, size))
                at = 0
                for a in range(size):
                    for b in range(a, size):
                        spread[a, b] = spread[b, a] = chosen[at]
                        expected[a, b] = expected[b, a] = average[at]
                        at += 1
                new = spread @ field + np.linalg.cholesky(spread) @ normals[turn, tiling, first:stop].copy()
                if turn >= BURNED:
                    conditional[int(turn - BURNED >= half), tiling, first:stop] += (expected @ field) / half
                effect[first:stop] = new
                for a in range(size):
                    image += gram[first + a] * (new[a] - old[a])
        if turn >= BURNED:
            draws[turn - BURNED] = effect
    return draws, conditional


def exact(gram: np.ndarray, scores: np.ndarray, tau: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draws of the exact posterior, and its mean as each half of the rounds and each tiling has it (halves x tilings x records)."""
    count, step = scores.size, RECORDS // 2
    tilings = [np.arange(0, count + 1, RECORDS), np.unique(np.concatenate([[0], np.arange(step, count, RECORDS), [count]]))]
    blocks, constants, covariances = [], [], []
    for cuts in tilings:
        held = [prepared(gram, np.arange(first, stop), tau) for first, stop in zip(cuts[:-1], cuts[1:])]
        blocks.append(np.column_stack([cuts[:-1], cuts[1:]]))
        constants.append([constant for constant, _packed in held])
        covariances.append([packed for _constant, packed in held])
    rounds, most = BURNED + KEPT, max(len(tiling) for tiling in blocks)
    typed = lambda nested: List([List(inner) for inner in nested])
    return drawn(gram, scores, List(blocks), typed(constants), typed(covariances), rng.standard_normal((rounds, 2, count)), rng.random((rounds, 2, most)))


def weighed(evidence: np.ndarray) -> np.ndarray:
    weight = np.exp(evidence - evidence.max())
    return weight / weight.sum()


def distinct(evidence: np.ndarray, squares: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """The solutions among ``chosen`` that differ, the one of the higher evidence kept of two that don't."""
    kept: list[int] = []
    for one in chosen[np.argsort(-evidence[chosen], kind="stable")]:
        if all(squares[one, one] + squares[other, other] - 2 * squares[one, other] > 4 / DRAWS for other in kept):
            kept.append(int(one))
    return np.array(kept)


def centred(coupling: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
    """The weighted root mean square of what a coupling holds beyond its row and column means: what the weights of one place can't take in."""
    rest = coupling - (coupling @ right)[:, None] - (left @ coupling)[None, :] + left @ coupling @ right
    return float(np.sqrt(left @ rest**2 @ right))


def chained(alone: list[np.ndarray], couplings: dict, near: int, rounds: int = 1000) -> tuple[list[np.ndarray], dict, int]:
    """The weights per place, the pairs' joint weights and the rounds needed (-1: not settled). With ``near`` 1 neighbours are summed exactly and the rest settled;
    with 0 every place is settled, and there are no joint weights."""
    places = len(alone)
    weights = [weighed(values) for values in alone]
    settled = -1
    field = lambda b: alone[b] - sum((couplings[b, other] @ weights[other] for other in range(places) if abs(other - b) > near), np.zeros(alone[b].size))
    for turn in range(rounds):
        before = list(weights)
        if near == 0:
            for b in range(places):
                weights[b] = weighed(field(b))
        else:
            fields = [field(b) for b in range(places)]
            forward, backward = [fields[0]], [np.zeros(alone[-1].size)]
            for b in range(1, places):
                forward.append(fields[b] + np.logaddexp.reduce(forward[-1][:, None] - couplings[b - 1, b], axis=0))
            for b in range(places - 2, -1, -1):
                backward.insert(0, np.logaddexp.reduce(fields[b + 1] + backward[0] - couplings[b, b + 1], axis=1))
            weights = [weighed(ahead + behind) for ahead, behind in zip(forward, backward)]
        if max(float(np.abs(new - old).max()) for new, old in zip(weights, before)) < 1e-9:
            settled = turn + 1
            break
    joint: dict = {}
    for b in range(places if near else 0):
        # The chance of each solution at a later place, given the one at b.
        step = np.eye(weights[b].size)
        for later in range(b + 1, places):
            following = fields[later] + backward[later] - couplings[later - 1, later]
            step = step @ np.exp(following - np.logaddexp.reduce(following, axis=1, keepdims=True))
            joint[b, later] = weights[b][:, None] * step
    return weights, joint, settled


def one_trait(name: str, seed: int) -> dict:
    """Every way's row for one trait, the couplings between its places, and the checks."""
    people, places, across, every, _share = DESIGNS[name]
    rng = np.random.default_rng([seed, people, places, int(100 * across)])
    count = places * RECORDS
    link = np.where(np.arange(count) % RECORDS, INSIDE, np.where(np.arange(count) % (every * RECORDS), 0.0, across))
    columns = rng.standard_normal((people + HELD_OUT, count))
    for j in range(1, count):
        columns[:, j] = link[j] * columns[:, j - 1] + np.sqrt(1 - link[j] ** 2) * columns[:, j]
    known = columns[:people]
    columns = (columns - known.mean(axis=0)) / known.std(axis=0)
    known, new = columns[:people], columns[people:]
    tau = SIZES / people
    effects = rng.standard_normal(count) * np.sqrt(tau[(rng.random(count) < SHARE[1]).astype(int)])
    trait = known @ effects + rng.standard_normal(people)
    gram, scores = known.T @ known, known.T @ (trait - trait.mean())
    truth = new @ effects
    clock = [time.perf_counter()]
    starts = [np.zeros(count), np.linalg.solve(gram + np.eye(count) / (SHARE @ tau), scores)] + [np.zeros(count)] * ORDERS
    orders = [np.arange(count)] * 2 + [rng.permutation(count) for _order in range(ORDERS)]
    solved = [ascend(gram, scores, order, start, tau) for order, start in zip(orders, starts)]
    means, variances, divergences = (np.array([solution[part] for solution in solved]) for part in range(3))
    elbos, sweeps = np.array([solution[3] for solution in solved]), np.array([solution[4] for solution in solved])
    clock.append(time.perf_counter())
    draws, conditional = exact(gram, scores, tau, rng)
    clock.append(time.perf_counter())
    # With one place its first tiling is the whole genome: every round has the same conditional mean, the exact one.
    mean = conditional.mean(axis=0)[0] if places == 1 else conditional.mean(axis=(0, 1))
    sampled = draws @ new.T
    best, best_spread = new @ mean, sampled.var(axis=0)
    unit = float(np.sqrt(best_spread.mean()))
    rows = []

    def judged(way: str, used: int, score: np.ndarray, spread: np.ndarray, number: float) -> None:
        middle = score - score.mean()
        rows.append((
            name, seed, way, used, float(np.corrcoef(score, truth)[0, 1] ** 2), float(middle @ (truth - truth.mean()) / (middle @ middle)),
            float(np.sqrt(np.mean((score - best) ** 2))) / unit, float(np.sqrt(spread.mean())) / unit,
            float(np.mean(np.abs(score - truth) <= 1.6449 * np.sqrt(spread))), number,
        ))

    judged("exact", 0, best, best_spread, np.nan)
    judged("exact, half the rounds", 0, new @ (conditional[0, 0] if places == 1 else conditional[0].mean(axis=0)), sampled[: KEPT // 2].var(axis=0), np.nan)
    judged("one", 0, new @ means[0], new**2 @ variances[0], 1.0)
    moves = means - means[0]
    residual = scores - gram @ means[0]
    costs = np.diag(gram) * (variances - variances[0]) / 2 + divergences - divergences[0]
    pieces = [slice(b * RECORDS, (b + 1) * RECORDS) for b in range(places)]
    squares = np.array([[moves[:, a] @ gram[a, b] @ moves[:, b].T for b in pieces] for a in pieces])
    whole_squares = moves @ gram @ moves.T
    evidence = np.stack([moves[:, piece] @ residual[piece] - 0.5 * np.diag(squares[b, b]) - costs[:, piece].sum(axis=1) for b, piece in enumerate(pieces)])
    scored = np.stack([new[:, piece] @ moves[:, piece].T for piece in pieces])
    inner = np.stack([new[:, piece] ** 2 @ variances[:, piece].T for piece in pieces])
    # A combination's ELBO from its places and their couplings against the same from its definition; with the couplings' sign turned it must not agree.
    checks = {"sweeps": int(sweeps.max()), "unsolved": int((sweeps < 0).sum()), "identity": 0.0, "turned": 0.0}
    for _trial in range(20):
        mixed = rng.integers(len(solved), size=places)
        put = np.concatenate([means[c, piece] for c, piece in zip(mixed, pieces)])
        paid = sum(float((np.diag(gram)[piece] * variances[c, piece] / 2 + divergences[c, piece]).sum()) for c, piece in zip(mixed, pieces))
        direct = float(put @ scores - 0.5 * put @ gram @ put) - paid - elbos[0]
        tied = sum(squares[a, b][mixed[a], mixed[b]] for a in range(places) for b in range(a + 1, places))
        split = float(evidence[np.arange(places), mixed].sum())
        checks["identity"] = max(checks["identity"], abs(split - tied - direct))
        checks["turned"] = max(checks["turned"], abs(split + tied - direct))
    joints = None
    for used in (4, 16, 64):
        chosen = np.arange(2 + used)
        kept = distinct(elbos, whole_squares, chosen)
        weight = weighed(elbos[kept])
        values = new @ means[kept].T
        score = values @ weight
        judged("whole", used, score, (new**2 @ variances[kept].T) @ weight + (values - score[:, None]) ** 2 @ weight, 1 / float(weight @ weight))
        held = [distinct(evidence[b], squares[b, b], chosen) for b in range(places)]
        own = [evidence[b][mine] for b, mine in enumerate(held)]
        couplings = {(a, b): squares[a, b][np.ix_(held[a], held[b])] for a in range(places) for b in range(places) if a != b}
        ways = {"alone": ([weighed(values) for values in own], None, 1)}
        ways["settled"], ways["chain"] = chained(own, couplings, 0), chained(own, couplings, 1)
        if 1 < places <= 4 and np.prod([float(mine.size) for mine in held]) <= 2e6:
            table = functools.reduce(np.add.outer, own)
            for a, b in itertools.combinations(range(places), 2):
                table = table - couplings[a, b].reshape([held[c].size if c in (a, b) else 1 for c in range(places)])
            table = weighed(table.ravel()).reshape(table.shape)
            ways["all"] = (
                [table.sum(axis=tuple(c for c in range(places) if c != b)) for b in range(places)],
                {(a, b): table.sum(axis=tuple(c for c in range(places) if c not in (a, b))) for a, b in itertools.combinations(range(places), 2)}, 1,
            )
        for way, (weights, joint, settled) in ways.items():
            checks["unsettled"] = checks.get("unsettled", 0) + (settled < 0)
            parts = [scored[b][:, mine] for b, mine in enumerate(held)]
            average = [part @ weight for part, weight in zip(parts, weights)]
            spread = sum(inner[b][:, mine] @ weights[b] + (parts[b] - average[b][:, None]) ** 2 @ weights[b] for b, mine in enumerate(held))
            for (a, b), both in (joint or {}).items() if way in ("chain", "all") else ():
                spread = spread + 2 * np.einsum("ts,su,tu->t", parts[a] - average[a][:, None], both, parts[b] - average[b][:, None])
            judged(way, used, new @ means[0] + sum(average), spread, float(np.mean([1 / float(weight @ weight) for weight in weights])))
        if used == ORDERS:
            joints = ways["chain"][0]
            open_places = [b for b in range(places) if joints[b].max() < 1 - 1e-6]
            size = {b: float(joints[b] @ np.diag(squares[b, b])[held[b]] - joints[b] @ squares[b, b][np.ix_(held[b], held[b])] @ joints[b]) for b in open_places}
            pairs = [
                (abs(a - b) == 1, centred(couplings[a, b], joints[a], joints[b]), np.sqrt(size[a] * size[b] / people)) for a, b in itertools.combinations(open_places, 2)
            ]
            checks["open"] = len(open_places) / places
            checks["evidence_spread"] = float(np.std(elbos[2:]))
    return {"rows": rows, "pairs": pairs, "checks": checks, "seconds": np.diff(clock), "sampled_off": float(np.sqrt(np.mean((sampled.mean(axis=0) - best) ** 2))) / unit}


def printed(name: str, answers: list[dict], seconds: float) -> None:
    """The design's table: each way's mean over the traits, with the standard error of what counts."""
    rows = [row for answer in answers for row in answer["rows"]]
    error = lambda values: float(np.std(values, ddof=1) / np.sqrt(len(values)))
    print(f"== {name}: {len(answers)} traits, {seconds:.0f} s; per trait {np.mean([answer['seconds'] for answer in answers], axis=0).round(2).tolist()} s for solutions, exact")
    print(f"{'way':24}{'orders':>7}{'traits':>7}{'r2':>8}{'less exact':>11}{'(se)':>7}{'slope':>7}{'(se)':>6}{'off':>7}{'(se)':>6}{'spread':>7}{'in 90 %':>8}{'count':>7}")
    exact_r2 = {row[1]: row[4] for row in rows if row[2] == "exact"}
    for way, used in dict.fromkeys((row[2], row[3]) for row in rows):
        mine = [row for row in rows if row[2] == way and row[3] == used]
        table = np.array([row[4:] for row in mine], dtype=np.float64)
        less = table[:, 0] - np.array([exact_r2[row[1]] for row in mine])
        print(f"{way:24}{used:7d}{len(mine):7d}{table[:, 0].mean():8.4f}{less.mean():+11.4f}{error(less):7.4f}{table[:, 1].mean():7.3f}{error(table[:, 1]):6.3f}"
              f"{table[:, 2].mean():7.3f}{error(table[:, 2]):6.3f}{table[:, 3].mean():7.3f}{table[:, 4].mean():8.3f}{table[:, 5].mean():7.2f}")
    checks = [answer["checks"] for answer in answers]
    print("checks: largest", {key: float(np.max([check[key] for check in checks])) for key in ("identity", "turned", "sweeps", "unsolved", "unsettled")},
          "mean", {key: round(float(np.mean([check[key] for check in checks])), 3) for key in ("open", "evidence_spread")},
          "draws' mean off the exact one", round(float(np.mean([answer["sampled_off"] for answer in answers])), 3))
    for near in (True, False):
        pairs = np.array([pair[1:] for answer in answers for pair in answer["pairs"] if pair[0] == near]).reshape(-1, 2)
        if len(pairs):
            size = np.sqrt(np.mean(pairs**2, axis=0))
            print(f"couplings of {len(pairs)} {'neighbouring' if near else 'farther'} pairs, nats: rms {size[0]:.4f}, without LD expected {size[1]:.4f}; "
                  f"99 % under {np.quantile(pairs[:, 0], 0.99):.4f}; over 1/8 in {np.mean(pairs[:, 0] > 0.125):.3f}")
    print(flush=True)


def single() -> None:
    threadpool_limits(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--traits", type=int, default=40)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--first", type=int, default=0, help="seed of the first trait")
    parser.add_argument("--designs", nargs="+", choices=DESIGNS, default=list(DESIGNS))
    given = parser.parse_args()
    lines = ["\t".join(COLUMNS)]
    with multiprocessing.get_context("spawn").Pool(given.workers, initializer=single) as pool:
        for name in given.designs:
            started = time.perf_counter()
            answers = pool.starmap(one_trait, [(name, seed) for seed in range(given.first, given.first + given.traits * DESIGNS[name][-1])], chunksize=1)
            printed(name, answers, time.perf_counter() - started)
            lines += ["\t".join(f"{value:.4g}" if isinstance(value, float) else str(value) for value in row) for answer in answers for row in answer["rows"]]
            given.out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
