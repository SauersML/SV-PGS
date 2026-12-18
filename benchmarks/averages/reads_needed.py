"""How many reads of the genotypes the package's sampler (``posterior_chains``) needs when its chains start from the fit's own solution.

    python -m benchmarks.averages.reads_needed COHORT TRAIT=LAW... [--chains 8] [--inner 10] [--reads 60] [--ways fitted moving] [--seed 0] [--keep FOLDER]

COHORT is a folder of ``law_test``'s with its products. LAW is a law's file, PLACE@WIDTH, a log-normal placed as the package's prior, or @WIDTH, one that expects the trait's true genetic variance. Quantitative traits only; the noise is the trait's own.

The sweeps inside a piece are the package's, by its table of correlations and with exchanges between linked records of one piece. A record's product with what the effects leave of the trait
is exact at every read, here from the records' products with each other in place of the genotypes. The mean-field solution under the same law stands for the package's fit. The runs of each case, or those of ``--ways``:

- ``fitted``: every chain from that solution. ``nothing``: from no effects.
- ``moving``: from that solution, the borders of the pieces half a piece further at every other read, so that linked records on two sides of a border can exchange their effects too.
- ``nothing_moving``: from no effects, with borders that move in the same way.
- ``shifted``: from that solution, all borders half a piece further at every read. Where only one of ``fitted`` and ``shifted`` has a border, the other says what is right there.
- ``long``: from that solution, four times the sweeps at each read and a quarter of the reads.

``limit`` is the r2 of endlessly many chains, from the second halves of all runs but ``long``. ``loss``, for reads left out at first and reads averaged, is what the mean of all chains
over those reads falls short of it, and ``start`` the part of it that more chains wouldn't mend. ``spread``: the variance of a person's score from chain to chain at each read, as a share of that
in the second half. ``left`` is how far the chains' expected score still is from the limit's after so many reads, as a share of the solution's own squared distance: chance is
taken out of it, because it comes from products of different chains. ``apart``: the squared distance of two runs' effects, per standard deviation and over their second halves, as a share of the
effects' own square, without chance too; for all records, and for those with a near copy (a correlation above .9) on the other side of a border, or of a shifted one.

``PLAN``, chains x (reads left out + kept): with that many chains, one group after the other of all there are, the loss in r2 and how good the 90 % interval of a person's score is that
``STATES`` states of the chains give. ``truth``: the share of people whose true genetic value is in it, .87 for so many free states if the law is right too. ``draws``: the share in it of the states that all runs have in their
second half, also .87, which asks only whether the interval is the posterior's. ``--keep``: a file for each run with every read's scores of means and states [reads, chains, people]."""
from __future__ import annotations

import argparse
import json
import time
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import numpy as np

from benchmarks.averages import learn_law
from benchmarks.averages.same_people import noiseless, r2_of
from benchmarks.judge import score_beyond
from benchmarks.law_test import Law, Trait
from benchmarks.simulate import CODES_PER_ALLELE
from sv_pgs import effect_law
from sv_pgs.compiled import compiled
from sv_pgs.host_kernels import launch
from sv_pgs.piece_sweeps import _NO_PRECISION, _UNIT, PIECE, _add_row, _nodes
from sv_pgs.visits import SUMS, Law as EffectLaw, Laws, all_measured, draw, laid, links

NEAR_COPY = 0.9
WAYS = ("fitted", "nothing", "moving", "shifted", "long", "nothing_moving")
STATES = 64
PLANS = ((8, 2, 8), (16, 2, 4), (32, 2, 2), (8, 4, 8), (16, 4, 4), (32, 4, 2), (32, 2, 8), (8, 9, 8), (16, 9, 4), (32, 9, 2))
LOWEST = -60.0
"""The least log variance per code: such an effect is nothing."""


class Numbers(NamedTuple):
    """A law and the records' own squares as ``draw`` takes them, for effects per code."""

    classes: np.ndarray
    squares: np.ndarray
    log_scale: np.ndarray
    log_density: np.ndarray
    grid: np.ndarray
    noise: float


class Piece(NamedTuple):
    first: int
    stop: int
    table: np.ndarray
    links: tuple[np.ndarray, np.ndarray, np.ndarray]


def pieces_of(gram: np.ndarray, borders: np.ndarray) -> list[Piece]:
    root, found = np.sqrt(np.maximum(np.diag(gram).astype(np.float64), 1.0)), []
    for first, stop in zip(borders[:-1].tolist(), borders[1:].tolist()):
        own = gram[first:stop, first:stop] / root[first:stop, None] / root[first:stop]
        table = np.rint(np.clip(own, -1.0, 1.0) / _UNIT).astype(np.int16)
        table[np.diag_indices(stop - first)] = round(1.0 / _UNIT)
        found.append(Piece(first, stop, table, links([table])))
    return found


def numbers_of(law: str, trait: Trait, plain: np.ndarray, offset: np.ndarray, people: int) -> Numbers:
    squares = np.maximum(plain, 1e-9)  # a record that is the same in everybody has no product and explains nothing
    if law.endswith(".npz"):
        given = Law(Path(law), trait.cases, trait.slope)
        log_scale = np.log(np.maximum(given.scale / CODES_PER_ALLELE**2, np.exp(LOWEST)))
        grid = np.tile(np.log(np.maximum(given.variance, np.exp(LOWEST))), (len(given.share), 1))
        return Numbers(given.kind, squares, log_scale, np.log(np.maximum(given.share, 1e-300)), grid, trait.noise)
    word, width = law.split("@")[0], float(law.split("@")[1])
    place = float(word) if word else np.log((trait.variance - trait.noise) / np.exp(offset[plain > 0.0]).sum()) - 0.5 * width**2
    log_scale = np.maximum(place + offset - np.where(plain > 0.0, np.log(np.maximum(plain, 1.0) / people), 0.0), LOWEST)
    return Numbers(np.zeros(plain.size, dtype=np.int64), squares, log_scale, np.log(effect_law.SHARES)[None], width * effect_law.SPREAD[None], trait.noise)


@compiled(nogil=True, error_model="numpy")
def _mean(shift, omega, scratch):
    """A record's mean effect at ``shift``, on the nodes that ``_nodes`` left in ``scratch``."""
    level, share, root = scratch[0], scratch[1], scratch[2]
    unit = 1.0 / max(omega, _NO_PRECISION)
    half, peak = 0.5 * shift * shift * unit, -np.inf
    for node in range(level.shape[0]):
        peak = max(peak, level[node] + half * share[node])
    total = centre = 0.0
    for node in range(level.shape[0]):
        weight = root[node] * np.exp(level[node] + half * share[node] - peak)
        total += weight
        centre += weight * share[node]
    return shift * (centre / total * unit)


@compiled(nogil=True, error_model="numpy")
def _settle(products, root, table, classes, squares, log_scale, log_density, grid, noise, passes, mean):
    """``passes`` mean-field sweeps of a piece, ``mean`` in place."""
    scratch, moved = np.empty((5, grid.shape[1])), np.zeros(mean.shape[0], dtype=np.float32)
    for _pass in range(passes):
        for j in range(mean.shape[0]):
            omega = squares[j] / noise
            _nodes(omega, log_scale[j], log_density[classes[j]], grid[classes[j]], scratch)
            new = _mean((products[j] - root[j] * np.float64(moved[j]) + squares[j] * mean[j]) / noise, omega, scratch)
            _add_row(np.float32(root[j] * (new - mean[j]) * _UNIT), table[j], moved)
            mean[j] = new


def settled(gram: np.ndarray, scores: np.ndarray, law: Numbers, pieces: list[Piece], most: int = 200) -> tuple[np.ndarray, int]:
    """The mean-field solution under ``law`` that is reached from no effects, and the reads it took."""
    mean, single, root = np.zeros(scores.size), np.zeros(scores.size, dtype=np.float32), np.sqrt(law.squares)
    for read in range(1, most + 1):
        furthest = 0.0
        for first, stop, table, _links in pieces:
            here = slice(first, stop)
            before = mean[here].copy()
            _settle(scores[here] - gram[here] @ single, root[here], table, law.classes[here], law.squares[here], law.log_scale[here], law.log_density, law.grid, law.noise, 3, mean[here])
            single[here] = mean[here]
            furthest = max(furthest, float((np.abs(mean[here] - before) * root[here]).max()) / np.sqrt(law.noise))
        if furthest < 1e-3:
            break
    return mean, read


def sampled(gram: np.ndarray, scores: np.ndarray, law: Numbers, boards: list[list[Piece]], start: np.ndarray, chains: int, inner: int, reads: int, seed: int):
    """Read after read, every chain's conditional means over its ``inner`` sweeps [chains, records], its effects as they then are, and the seconds in the sweeps. The boards take turns."""
    effect, rng = np.tile(start.astype(np.float32), (chains, 1)), np.random.default_rng([seed, 3])
    single, signs, shared = np.ascontiguousarray(effect.T), np.ones(start.size), laid([EffectLaw(law.log_density, law.grid, law.log_scale)])
    owner, size, noise = np.zeros(chains, dtype=np.int64), np.zeros(chains), np.full(chains, law.noise)
    for turn in range(reads):
        means, drawing = np.empty(effect.shape), 0.0
        for first, stop, table, linked in boards[turn % len(boards)]:
            here = slice(first, stop)
            products = scores[here, None] - (gram[here] @ single).astype(np.float64)
            own = effect[:, here].copy()
            steps, sums = own.astype(np.float64), np.empty((chains, len(SUMS), stop - first))
            own_law = Laws(*shared, law.classes[None, here], law.log_scale[None, here], np.ones((1, stop - first)))
            began = time.perf_counter()
            launch(
                draw, np.arange(chains), products, np.arange(stop - first), signs[here], table[None], np.zeros(1, dtype=np.int64), np.zeros((1, stop - first, 0), dtype=np.float32), np.zeros(1, dtype=np.int64),
                np.ones((1, stop - first)), *linked,
                own_law, all_measured(1, stop - first), owner, np.zeros(1, dtype=np.int64), size, np.tile(law.squares[here], (chains, 1)), noise, 0, inner, rng.integers(2**32, size=chains), own, steps, sums,
            )
            drawing += time.perf_counter() - began
            effect[:, here], single[here], means[:, here] = own, own.T, sums[:, SUMS.index("mean")] / inner
        yield means, effect, drawing


def left_of(chains: np.ndarray, one: np.ndarray, other: np.ndarray) -> float:
    """The squared distance of the chains' expected score from the limit's, of which ``one`` and ``other`` are independent estimates."""
    first, second, count = chains - one, chains - other, len(chains)
    products = first @ second.T
    return float((products.sum() - np.trace(products)) / (count * (count - 1)))


def across(gram: np.ndarray, borders: np.ndarray) -> np.ndarray:
    """Which records have a near copy on the other side of one of the inner ``borders``, no further away than a piece."""
    found, root = np.zeros(len(gram), dtype=bool), np.sqrt(np.maximum(np.diag(gram).astype(np.float64), 1.0))
    for border in borders[1:-1].tolist():
        before, after = slice(max(border - PIECE, 0), border), slice(border, border + PIECE)
        near = np.abs(gram[before, after]) > NEAR_COPY * root[before, None] * root[after]
        found[before] |= near.any(axis=1)
        found[after] |= near.any(axis=0)
    return found


def apart(first: np.ndarray, second: np.ndarray, records: np.ndarray) -> float:
    """The squared distance of two runs' expected effects as a share of the second's square; each run is [two halves of its chains, records]."""
    one, other = first[:, records], second[:, records]
    return float((one[0] - other[0]) @ (one[1] - other[1]) / (other[0] @ other[1]))


def scored(effects: np.ndarray, held: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    """[solutions, people outside the fit] beyond the covariates, from effects per code."""
    return np.stack([score_beyond(covariates, one) for one in effects.astype(np.float32) @ held]).astype(np.float64)


def told(name: str, runs: dict[str, np.ndarray], first: np.ndarray, truth: np.ndarray) -> None:
    """``runs``: [reads, chains, people] scores beyond the covariates; ``first``: the solution's."""
    late = {way: scores[len(scores) // 2 :].mean(axis=0) for way, scores in runs.items() if way != "long"}
    limit = noiseless(np.concatenate(list(late.values())), truth)
    one, other = (np.mean([np.array_split(own, 2)[side].mean(axis=0) for own in late.values()], axis=0) for side in (0, 1))
    whole = float((first - one) @ (first - other))
    print("LIMIT", name, json.dumps({"limit": round(limit, 5), **{way: round(noiseless(own, truth), 5) for way, own in late.items()}, "solution": round(r2_of(first[None], truth), 5)}), flush=True)
    for way, scores in runs.items():
        lost, start = {}, {}
        for burn in (0, 1, 2, 3, 4, 6, 8, 9, 10, 16):
            for kept in (1, 2, 4, 8, 16, 32):
                if burn + kept <= len(scores):
                    lost[f"{burn}+{kept}"] = round(limit - r2_of(scores[burn : burn + kept].mean(axis=0), truth), 5)
                    start[f"{burn}+{kept}"] = round(limit - noiseless(scores[burn : burn + kept].mean(axis=0), truth), 5)
        far = {read + 1: round(left_of(scores[read], one, other) / whole, 4) for read in (0, 1, 2, 3, 5, 7, 11, 15, 23, 31, 47) if read < len(scores)}
        print("EACH", name, way, json.dumps([round(noiseless(read, truth), 4) for read in scores]), flush=True)
        print("LOSS", name, way, json.dumps(lost), flush=True)
        spread = scores.var(axis=1, ddof=1).mean(axis=1)
        print("START", name, way, json.dumps(start), flush=True)
        print("SPREAD", name, way, json.dumps([round(float(own), 3) for own in spread / spread[len(spread) // 2 :].mean()]), flush=True)
        print("LEFT", name, way, json.dumps(far), flush=True)


def planned(name: str, runs: dict[str, np.ndarray], states: dict[str, np.ndarray], truth: np.ndarray) -> None:
    """``states``: [reads, chains, people], the scores of the effects as each read left them; ``runs`` those of the conditional means."""
    pooled = [way for way in runs if way != "long"]
    limit = noiseless(np.concatenate([runs[way][len(runs[way]) // 2 :].mean(axis=0) for way in pooled]), truth)
    late = np.concatenate([states[way][len(states[way]) // 2 :].reshape(-1, truth.size) for way in pooled])
    for way in pooled:
        found = {}
        for chains, burn, kept in PLANS:
            each = STATES // chains
            if burn + kept > len(runs[way]) or runs[way].shape[1] % chains or each > kept:
                continue
            reads, told = burn - 1 + kept * np.arange(1, each + 1) // each, []
            for first in range(0, runs[way].shape[1], chains):
                group = slice(first, first + chains)
                low, high = np.quantile(states[way][reads, group].reshape(-1, truth.size), (0.05, 0.95), axis=0)
                told.append((
                    limit - r2_of(runs[way][burn : burn + kept, group].mean(axis=0), truth), np.mean((truth >= low) & (truth <= high)), np.mean((late >= low) & (late <= high)),
                ))
            found[f"{chains} x ({burn}+{kept})"] = dict(zip(("loss", "truth", "draws"), np.round(np.mean(told, axis=0), 4).tolist()))
        print("PLAN", name, way, json.dumps(found), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("cases", nargs="+", metavar="TRAIT=LAW")
    parser.add_argument("--chains", type=int, default=8)
    parser.add_argument("--inner", type=int, default=10)
    parser.add_argument("--reads", type=int, default=60)
    parser.add_argument("--ways", nargs="+", choices=WAYS, default=WAYS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--keep", type=Path)
    given = parser.parse_args()
    began, clock = time.perf_counter(), lambda: f"[{time.perf_counter() - began:.0f} s]"
    cases = [case.split("=", 1) for case in given.cases]
    for _name, law in cases:
        if law.endswith(".npz") and not Path(law).exists():
            raise FileNotFoundError(law)
    products, spread = np.load(given.cohort / "scores.npz"), np.load(given.cohort / "spreads.npz")["spread"]
    training, gram = np.load(given.cohort / "people.npz")["training"], np.load(given.cohort / "gram.npy")
    held = np.take(np.load(given.cohort / "codes.npy", mmap_mode="r"), np.flatnonzero(~training), axis=1).astype(np.float32)
    count, plain, offset = len(gram), np.diag(gram).astype(np.float64), learn_law.offsets(gram, spread, learn_law.spread_of(gram, int(training.sum())))
    borders, further = np.append(np.arange(0, count, PIECE), count), np.concatenate([[0], np.arange(PIECE // 2, count, PIECE), [count]])
    stay, move, linked, others = pieces_of(gram, borders), pieces_of(gram, further), across(gram, borders), across(gram, further)
    print("READ", count, "records", int(training.sum()), "people", held.shape[1], "outside", len(stay), "pieces", int(linked.sum()), "records with a near copy across a border", clock(), flush=True)
    for case, (name, word) in enumerate(cases):
        trait, label = Trait(given.cohort, name), f"{name} {Path(word).stem if word.endswith('.npz') else word}"
        law, scores = numbers_of(word, trait, plain, offset, int(training.sum())), products[name].astype(np.float64)

        solution, took = settled(gram, scores, law, stay)
        first = scored(solution[None], held, trait.covariates)[0]
        print("SOLUTION", label, json.dumps({"r2": round(r2_of(first[None], trait.truth), 5), "reads": took}), clock(), flush=True)
        ways = {
            "fitted": (solution, [stay], given.inner, given.reads), "nothing": (np.zeros(count), [stay], given.inner, given.reads), "moving": (solution, [stay, move], given.inner, given.reads),
            "nothing_moving": (np.zeros(count), [stay, move], given.inner, given.reads), "shifted": (solution, [move], given.inner, given.reads), "long": (solution, [stay], 4 * given.inner, given.reads // 4),
        }
        runs, states, effects = {}, {}, {}
        for way in given.ways:
            (start, boards, inner, reads), seed = ways[way], 1000 * given.seed + 10 * case + WAYS.index(way)
            here, drawing, kept, stood, effects[way] = time.perf_counter(), [], [], [], np.zeros((2, count))
            for turn, (means, state, seconds) in enumerate(sampled(gram, scores, law, boards, start, given.chains, inner, reads, seed)):
                kept.append(scored(means, held, trait.covariates))
                stood.append(scored(state, held, trait.covariates))
                if turn >= reads // 2:
                    effects[way] += np.stack([half.mean(axis=0) for half in np.array_split(means, 2)]) * np.sqrt(plain)
                drawing.append(seconds)
            runs[way], states[way] = np.stack(kept), np.stack(stood)
            if given.keep:
                given.keep.mkdir(parents=True, exist_ok=True)
                np.savez(given.keep / f"{label.replace(' ', '_')}-{way}-{given.seed}.npz", means=runs[way].astype(np.float32), states=states[way].astype(np.float32), effects=effects[way].astype(np.float32))
            print("RUN", label, way, json.dumps({"seconds": round(time.perf_counter() - here), "drawing, us a record, sweep and chain's turn": round(1e6 * float(np.median(drawing)) / (inner * count), 3)}), clock(), flush=True)
        told(label, runs, first, trait.truth)
        planned(label, runs, states, trait.truth)
        whose = {"all": np.ones(count, dtype=bool), "near copy across": linked, "near copy across a shifted one": others}
        for one, other in combinations([way for way in given.ways if way != "long"], 2):
            print("APART", label, one, other, json.dumps({which: round(apart(effects[one], effects[other], records), 4) for which, records in whose.items()}), flush=True)


if __name__ == "__main__":
    main()
