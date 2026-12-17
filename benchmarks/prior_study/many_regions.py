"""How clearly many regions of one genome show which prior a trait has: by the exact evidence, and by the mean field's bound.

    uv run --with msprime python -m benchmarks.prior_study.many_regions pieces --genomes GENOMES --region middle_0 --out PIECES
    uv run python -m benchmarks.prior_study.many_regions evidence --pieces PIECES --region middle_0 --out EVIDENCE --threads 16
    uv run python -m benchmarks.prior_study.many_regions table --out EVIDENCE --tables benchmarks/results/many_regions

A **piece** is an eighth of a region of ``benchmarks/evolved_traits.py``. Its people are put in an order of their own, so the pieces are as independent as distant places of a
genome. A trait's effects are drawn from one of ``CANDIDATES``, at a level that is the same in all pieces, and the noise has variance 1: what other pieces do to the trait is part of it.

With q = X'y and G = X'X over the people in training, a prior's **evidence** in a piece is log Z = log of the integral of exp(q'b - b'Gb / 2) over the prior, 0 without any effect. Pieces are
independent, so a genome's evidence is the sum over its pieces.

- ``exact``: d log Z / dt is, for the log level t, the posterior mean of the sum over the records of d log m(h) / dt, with m a record's marginal likelihood given all others. One Gibbs chain a level
  gives it, and neighbouring levels exchange their states. The integral starts where log Z is 0.
- ``bound``: the mean field's, the better of two orders of the records. ``term``: -1/2 log|I + A (R - I) A| there, a^2 = posterior variance x G's diagonal, R the correlations.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve, lapack

TRAIN, TEST, PIECES, MEGABASES = 10_000, 5_000, 8, 0.25
XI = np.arange(-4.5, 4.51, 0.3)
CANDIDATES = [("width", value, -0.5) for value in (0.0, 2.0, 4.5, 7.5)] + [("share", value, -0.5) for value in (0.03, 0.003, 0.001, 0.0003)] + [(kind, value, power) for kind, value in (("width", 0.0), ("share", 0.003)) for power in (0.0, -1.0)]
"""Kind, value and power. ``width``: a log-normal over the variances whose log has this variance. ``share``: this share of the records acts, with one variance. An effect's variance per allele
goes with (2p(1 - p))^power."""
TRUTHS = {"one": 0, "wide": 2, "share .003": 5, "share .0003": 7}
"""Places in ``CANDIDATES``. By the numbers in ``published_prior.py`` a share of .0003 of these records is a common disease, .003 the most polygenic trait."""
STRENGTHS = {"500,000": 21.5, "100,000": 4.3, "10,000": 0.43}
"""Expected genetic variance of a piece over the noise's, times the people in training. The names are how many people see so much of a trait with heritability .5 in a quarter of a megabase."""
OCTAVES = np.array([-14, -11, -9, -7, *np.arange(-6, 6)], dtype=float)
"""Levels, as powers of 2 of the true one."""
TRUE_LEVEL = int(np.flatnonzero(OCTAVES == 0)[0])
TURNS, SEED = 2_500, 20261217


def shape_of(kind: str, value: float) -> tuple[np.ndarray, np.ndarray]:
    """A prior's variances with mean 1, and the logs of their weights."""
    if kind == "share":
        return np.array([0.0, 1.0 / value]), np.log([1 - value, value])
    if value == 0:
        return np.ones(1), np.zeros(1)
    weight = np.exp(-0.5 * XI**2)
    weight /= weight.sum()
    nodes = np.exp(np.sqrt(value) * XI)
    return nodes / (weight @ nodes), np.log(weight)


def components(scale: np.ndarray, omega: np.ndarray, nodes: np.ndarray, logw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[records, components]: a component's log weight without the data, what h^2 adds to it, and 1 / (1 + its variance x omega)."""
    variance = scale[:, None] * nodes
    keep = 1 / (1 + variance * omega[:, None])
    return logw + 0.5 * np.log(keep), 0.5 * variance * keep, keep


@numba.njit(cache=False, fastmath=True, nogil=True)
def chains(G, q, omega, offset, half, keep, steps, turns, burn, seed):
    """One Gibbs chain for each level [levels, records, components], which exchange their states: a state is an effect's component and its size in units of that component. ``steps``: the
    factor on effects between neighbouring levels. Returns the mean effects and d log Z / dt of every turn."""
    np.random.seed(seed)
    levels, p, M = offset.shape
    beta, field, mean = np.zeros((levels, p)), np.empty((levels, p), np.float32), np.zeros((levels, p))
    slope, score, taken = np.zeros((turns, levels)), np.empty(M), 0
    for level in range(levels):
        field[level] = q
    for turn in range(turns):
        for level in range(levels):
            b, f = beta[level], field[level]
            if turn % 50 == 0 and turn:
                for j in range(p):
                    f[j] = q[j]
                for j in range(p):
                    if b[j] != 0:
                        move, row = np.float32(b[j]), G[j]
                        for l in range(p):
                            f[l] -= row[l] * move
            told = 0.0
            for j in range(p):
                h = f[j] + omega[j] * b[j]
                square, top = h * h, -1e300
                for m in range(M):
                    score[m] = offset[level, j, m] + half[level, j, m] * square
                    top = max(top, score[m])
                total = centre = rate = 0.0
                for m in range(M):
                    s = np.exp(score[m] - top)
                    score[m] = s
                    total += s
                    centre += s * half[level, j, m]
                    rate += s * (square * half[level, j, m] * keep[level, j, m] - 0.5 * (1.0 - keep[level, j, m]))
                told += rate / total
                if turn >= burn:
                    mean[level, j] += 2.0 * h * centre / total
                u, m = np.random.random() * total, 0
                while m < M - 1 and u > score[m]:
                    u -= score[m]
                    m += 1
                v = 2.0 * half[level, j, m]
                new = v * h + np.sqrt(v) * np.random.standard_normal() if v > 0 else 0.0
                if new != b[j]:
                    move, row = np.float32(new - b[j]), G[j]
                    for l in range(p):
                        f[l] -= row[l] * move
                    b[j] = new
            slope[turn, level] = told
        for level in range(turn % 2, levels - 1, 2):
            g = steps[level]
            Al = Bl = Ah = Bh = 0.0
            for j in range(p):
                Al += q[j] * beta[level, j]
                Bl += beta[level, j] * (q[j] - field[level, j])
                Ah += q[j] * beta[level + 1, j]
                Bh += beta[level + 1, j] * (q[j] - field[level + 1, j])
            change = (g * Al - 0.5 * g * g * Bl) + (Ah / g - 0.5 * Bh / (g * g)) - (Al - 0.5 * Bl) - (Ah - 0.5 * Bh)
            if np.log(np.random.random()) < change:
                taken += 1
                for j in range(p):
                    low, high = beta[level, j], beta[level + 1, j]
                    beta[level, j], beta[level + 1, j] = high / g, low * g
                    low, high = q[j] - field[level, j], q[j] - field[level + 1, j]
                    field[level, j], field[level + 1, j] = q[j] - high / g, q[j] - low * g
    return mean / (turns - burn), slope, taken / (turns * (levels - 1) / 2)


@numba.njit(cache=False, fastmath=True, nogil=True)
def ascent(G, q, omega, offset, half, order, limit, tolerance, start):
    """The mean field from the effects ``start``: means, variances, the bound, sweeps."""
    p, M = offset.shape
    beta, variance, field, score = start.copy(), np.zeros(p), q.astype(np.float32), np.empty(M)
    for j in range(p):
        if beta[j] != 0:
            move, row = np.float32(beta[j]), G[j]
            for l in range(p):
                field[l] -= row[l] * move
    last = bound = -1e300
    turn = 0
    for turn in range(limit):
        lost = spread = 0.0
        for j in order:
            h = field[j] + omega[j] * beta[j]
            square, top = h * h, -1e300
            for m in range(M):
                score[m] = offset[j, m] + half[j, m] * square
                top = max(top, score[m])
            total = first = second = 0.0
            for m in range(M):
                s, v = np.exp(score[m] - top), 2.0 * half[j, m]
                total += s
                first += s * v * h
                second += s * (v + v * v * square)
            first /= total
            second /= total
            variance[j] = second - first * first
            lost += h * first - 0.5 * omega[j] * second - top - np.log(total)
            spread += omega[j] * variance[j]
            move, row = np.float32(first - beta[j]), G[j]
            if move != 0:
                for l in range(p):
                    field[l] -= row[l] * move
                beta[j] = first
        fitted = 0.0
        for j in range(p):
            fitted += beta[j] * (q[j] + field[j])
        bound = 0.5 * fitted - 0.5 * spread - lost
        if turn > 5 and bound - last < tolerance:
            break
        last = bound
    return beta, variance, bound, turn + 1


def from_nothing(rate: np.ndarray) -> np.ndarray:
    """log Z at every level from d log Z / dt. Near level 0 log Z is proportional to e^t, so the slope over e^t is what gets interpolated, and it stays what it is below the first level."""
    fine = np.linspace(OCTAVES[0], OCTAVES[-1], int(OCTAVES[-1] - OCTAVES[0]) * 64 + 1)
    slope = CubicSpline(OCTAVES, rate / 2.0**OCTAVES)(fine)
    area = np.concatenate([[0.0], np.cumsum(np.diff(2.0**fine) * 0.5 * (slope[1:] + slope[:-1]))]) + slope[0] * 2.0 ** OCTAVES[0]
    return area[((OCTAVES - OCTAVES[0]) * 64).astype(int)]


def linked_effects(G: np.ndarray, variance: np.ndarray) -> tuple[float, bool]:
    """``term``, and whether the bound has a direction upwards there."""
    a = np.sqrt(variance)
    joint = (G * a[:, None] * a).astype(np.float64)
    joint[np.diag_indices(a.size)] = 1.0
    factor, failed = lapack.dpotrf(joint, lower=1)
    if failed:
        return -0.5 * float(np.log(np.abs(np.linalg.eigvalsh(joint))).sum()), True
    return -float(np.log(np.diag(factor)).sum()), False


def pieces(arguments: argparse.Namespace) -> None:
    from benchmarks import evolved_traits as study

    seed = int(arguments.region.rpartition("_")[2])
    people = study.region(arguments.genomes / arguments.region, seed, {study.HOME: TRAIN}, study.OF_500_000)
    held = np.flatnonzero((np.arange(people.group.size) >= people.training) & (people.group == study.GROUPS.index(study.HOME)))
    genotypes = people.genotypes[:, np.concatenate([np.arange(TRAIN), held])]
    rng, count = np.random.default_rng([SEED, seed, *arguments.region.encode()]), genotypes.shape[0]
    piece = np.minimum(np.arange(count) * PIECES // count, PIECES - 1)
    for one in range(PIECES):
        mine = np.flatnonzero(piece == one)
        genotypes[mine] = genotypes[mine][:, np.concatenate([rng.permutation(TRAIN), TRAIN + rng.permutation(TEST)])]
    frequency = genotypes[:, :TRAIN].mean(axis=1, dtype=np.float64) / 2
    spread = genotypes[:, :TRAIN].var(axis=1, dtype=np.float64)
    arguments.out.mkdir(parents=True, exist_ok=True)
    np.save(arguments.out / f"{arguments.region}.npy", genotypes)
    np.savez(arguments.out / f"{arguments.region}.npz", piece=piece, frequency=frequency, spread=spread, kind=people.records["kind"], position=people.records["place"])
    print("PIECES", arguments.region, np.bincount(piece).tolist(), "records,", int(np.sum(people.records["kind"] >= study.SVS)), "structural", flush=True)


def levels_of(folder: Path) -> dict[float, float]:
    """For each power, the sum over a piece's records of spread^(1 + power), averaged over all pieces: a prior's level is the same in all of them."""
    totals: dict[float, list[float]] = {}
    for file in sorted(folder.glob("*.npz")):
        with np.load(file) as kept:
            for power in (0.0, -0.5, -1.0):
                totals.setdefault(power, []).extend(np.bincount(kept["piece"], kept["spread"] ** (1 + power)))
    return {power: float(np.mean(values)) for power, values in totals.items()}


def evidence(arguments: argparse.Namespace) -> None:
    kept = dict(np.load(arguments.pieces / f"{arguments.region}.npz"))
    genotypes = np.load(arguments.pieces / f"{arguments.region}.npy", mmap_mode="r")
    totals, seed = levels_of(arguments.levels or arguments.pieces), int(arguments.region.rpartition("_")[2])
    arguments.out.mkdir(parents=True, exist_ok=True)
    steps = np.exp(0.5 * np.log(2) * np.diff(OCTAVES))
    for piece in arguments.piece:
        began, mine = time.perf_counter(), kept["piece"] == piece
        values = np.asarray(genotypes[mine], dtype=np.float32)
        means, spread = values[:, :TRAIN].mean(axis=1, dtype=np.float64), kept["spread"][mine]
        values -= means[:, None].astype(np.float32)
        train, test = values[:, :TRAIN], values[:, TRAIN:]
        G = np.ascontiguousarray(train @ train.T, np.float32)
        omega = np.diag(G).astype(np.float64)
        for truth, strength in ((truth, strength) for truth in arguments.truths for strength in arguments.strengths):
            about = [SEED, seed, piece, *arguments.region.encode(), *f"{truth} {strength}".encode()]  # each data set has chains of its own: their errors must not repeat from piece to piece
            rng = np.random.default_rng(about)
            kind, value, power = CANDIDATES[TRUTHS[truth]]
            nodes, logw = shape_of(kind, value)
            variance = STRENGTHS[strength] / TRAIN / totals[power] * spread**power * nodes[rng.choice(nodes.size, spread.size, p=np.exp(logw))]
            effects = np.sqrt(variance) * rng.standard_normal(spread.size)
            y = effects.astype(np.float32) @ train + rng.standard_normal(TRAIN)
            q, genetic = (train @ (y - y.mean()).astype(np.float32)).astype(np.float64), effects.astype(np.float32) @ test
            genetic = genetic - genetic.mean()

            def judged(found: np.ndarray) -> np.ndarray:
                score = found.astype(np.float32) @ test
                score = score - score.mean(axis=-1, keepdims=True)
                return np.stack([score @ genetic, np.einsum("ij,ij->i", score, score)], axis=1) / TEST

            def one(item: tuple[int, int]) -> dict[str, np.ndarray]:
                place, copy = item
                kind, value, power = CANDIDATES[place]
                nodes, logw = shape_of(kind, value)
                base = STRENGTHS[strength] / TRAIN / totals[power] * spread**power
                offset, half, keep = (np.stack(part) for part in zip(*(components(base * 2.0**octave, omega, nodes, logw) for octave in OCTAVES)))
                mean, slope, taken = chains(G, q, omega, offset, half, keep, steps, arguments.turns, arguments.turns // 5, int(np.random.default_rng([*about, copy, place]).integers(2**31)))
                rate = slope[arguments.turns // 5 :].mean(axis=0)
                found = {"rate": rate, "exact": from_nothing(rate), "exact_judged": judged(mean), "taken": np.array(taken)}
                order = np.random.default_rng([copy, 11]).permutation(omega.size) if copy else np.arange(omega.size)
                rows = [ascent(G, q, omega, offset[level], half[level], order, 3_000, 1e-4, np.zeros(omega.size)) for level in range(OCTAVES.size)]
                terms = [linked_effects(G, row[1]) for row in rows]
                return found | {"bound": np.array([row[2] for row in rows]), "sweeps": np.array([row[3] for row in rows]), "term": np.array([term for term, _ in terms]), "saddle": np.array([up for _, up in terms]), "bound_judged": judged(np.stack([row[0] for row in rows]))}

            work = [(place, copy) for copy in (0, 1) for place in range(len(CANDIDATES))]
            with ThreadPoolExecutor(arguments.threads) as pool:
                found = list(pool.map(one, work))
            result = {name: np.stack([row[name] for row in found]).reshape(2, len(CANDIDATES), *np.shape(found[0][name])) for name in found[0]}
            single = STRENGTHS[strength] / TRAIN / totals[-0.5] * 2.0**OCTAVES
            root = np.sqrt(spread**-0.5)
            scaled, right = (G * root[:, None] * root).astype(np.float64), q * root
            result["determinant"] = np.array([0.5 * v * float(right @ cho_solve(factor := cho_factor(np.eye(root.size) + v * scaled, lower=True), right)) - float(np.log(np.diag(factor[0])).sum()) for v in single])
            np.savez_compressed(arguments.out / f"{arguments.region}_{piece}_{truth.replace(' ', '')}_{strength.replace(',', '')}.npz", **result, genetic=float(genetic @ genetic) / TEST, records=omega.size)
            exact, apart = result["exact"].mean(axis=0), np.abs(np.subtract(*result["exact"]))
            print("DATA", arguments.region, piece, truth.replace(" ", ""), strength, json.dumps({"records": int(omega.size), "check": round(float(np.abs(exact[0] - result["determinant"]).max()), 3), "chains apart": [round(float(np.median(apart)), 3), round(float(apart[:, : TRUE_LEVEL + 3].max()), 3), round(float(apart.max()), 3)],
                  "best, exact": np.round(exact.max(axis=1), 2).tolist(), "bound": np.round(result["bound"].max(axis=(0, 2)), 2).tolist(), "taken": round(float(result["taken"].min()), 2), "seconds": round(time.perf_counter() - began)}), flush=True)
            began = time.perf_counter()


def label(prior: tuple[str, float, float]) -> str:
    kind, value, power = prior
    name = "one variance" if (kind, value) == ("width", 0.0) else f"w^2 {value:g}" if kind == "width" else f"{100 * value:g} % act"
    return name if power == -0.5 else f"{name}, power {power:g}"


def table(arguments: argparse.Namespace) -> None:
    """Per piece: how far each evidence puts the true prior above the others, each at its best common level. By number of pieces: how often it picks the true one, and what the pick costs in r2."""
    lines, picks = [], []
    for truth, true in TRUTHS.items():
        for strength in STRENGTHS:
            files = sorted(arguments.out.glob(f"*_{truth.replace(' ', '')}_{strength.replace(',', '')}.npz"))
            if not files:
                continue
            rows = [dict(np.load(file)) for file in files]
            count, at = len(rows), np.arange(len(rows))
            better = [np.argmax(row["bound"], axis=0)[None] for row in rows]
            chosen = lambda name, row, order: np.take_along_axis(row[name], order if row[name].ndim == 3 else order[..., None], axis=0)[0]
            values = {"exact": np.stack([row["exact"].mean(axis=0) for row in rows]), "bound": np.stack([chosen("bound", row, order) for row, order in zip(rows, better)])}
            values["bound + term"] = values["bound"] + np.stack([chosen("term", row, order) for row, order in zip(rows, better)])
            judged = {"exact": np.stack([row["exact_judged"].mean(axis=0) for row in rows]), "bound": np.stack([chosen("bound_judged", row, order) for row, order in zip(rows, better)])}
            genetic, error = np.array([row["genetic"] for row in rows]), np.abs([np.subtract(*row["exact"]) for row in rows])
            check = np.abs([row["exact"].mean(axis=0)[0] - row["determinant"] for row in rows])

            def r2(part: np.ndarray, pieces: np.ndarray, place, level) -> np.ndarray:
                return np.square(part[pieces, place, level, 0].sum(axis=-1)) / np.maximum(part[pieces, place, level, 1].sum(axis=-1) * genetic[pieces].sum(axis=-1), 1e-300)

            print(f"SET {truth} | {strength} | {count} pieces | check with the determinant: median {np.median(check):.3f}, worst {check.max():.3f} | chains apart: median {np.median(error):.3f}, worst {error.max():.3f} | "
                  f"r2 with the true prior: exact {float(r2(judged['exact'], at, true, TRUE_LEVEL)):.4f}, mean field {float(r2(judged['bound'], at, true, TRUE_LEVEL)):.4f}", flush=True)
            for place in range(len(CANDIDATES)):
                line = {"truth": truth, "people": strength, "pieces": count, "prior": label(CANDIDATES[place])}
                for name, value in values.items():
                    level, own = int(np.argmax(value[:, place].sum(axis=0))), int(np.argmax(value[:, true].sum(axis=0)))
                    ahead = value[:, true, own] - value[:, place, level]
                    line |= {f"{name}, true ahead by": ahead.mean(), f"{name}, error": ahead.std(ddof=1) / np.sqrt(count), f"{name}, scatter": ahead.std(ddof=1), f"{name}, octave": OCTAVES[level]}
                line |= {"r2 exact": float(r2(judged["exact"], at, place, int(np.argmax(values["exact"][:, place].sum(axis=0))))), "r2 mean field": float(r2(judged["bound"], at, place, int(np.argmax(values["bound"][:, place].sum(axis=0)))))}
                lines.append(line)
            rng = np.random.default_rng(SEED)
            for size in (1, 8, 40, 160, 400, 1_600):
                drawn = rng.integers(count, size=(2_000, size))
                best = {part: r2(judged[part], drawn, true, TRUE_LEVEL) for part in judged}
                for name, value in values.items():
                    top = np.stack([value[pieces].sum(axis=0).ravel().argmax() for pieces in drawn])
                    place, level = np.unravel_index(top, value.shape[1:])
                    many = np.array([kind == "width" and value == 0 for kind, value, _ in CANDIDATES])
                    line = {"truth": truth, "people": strength, "megabases": size * MEGABASES, "evidence": name, "true prior picked": np.mean(place == true), "one variance picked": np.mean(many[place]), "most often": label(CANDIDATES[int(np.bincount(place).argmax())])}
                    for part in judged:
                        lost = best[part] - r2(judged[part], drawn, place[:, None], level[:, None])
                        line |= {f"r2 true, {part}": best[part].mean(), f"r2 lost, {part}": lost.mean(), f"r2 lost, {part}, tenth worst": np.quantile(lost, 0.9)}
                    picks.append(line)
    arguments.tables.mkdir(parents=True, exist_ok=True)
    for name, content in (("priors", lines), ("picks", picks)):
        text = "\n".join("\t".join(str(v) if isinstance(v, (str, int)) else f"{v:.5g}" for v in row) for row in [list(content[0]), *(list(line.values()) for line in content)])
        (arguments.tables / f"{name}.tsv").write_text(text + "\n")
        print("\n".join(f"{name.upper()} {row}" for row in text.split("\n")), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("pieces", "evidence", "table"))
    parser.add_argument("--genomes", type=Path)
    parser.add_argument("--pieces", type=Path)
    parser.add_argument("--levels", type=Path, help="the folder of all pieces, if --pieces isn't it")
    parser.add_argument("--region")
    parser.add_argument("--piece", type=int, nargs="+", default=list(range(PIECES)))
    parser.add_argument("--truths", nargs="+", default=list(TRUTHS))
    parser.add_argument("--strengths", nargs="+", default=list(STRENGTHS))
    parser.add_argument("--turns", type=int, default=TURNS)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tables", type=Path)
    arguments = parser.parse_args()
    {"pieces": pieces, "evidence": evidence, "table": table}[arguments.what](arguments)


if __name__ == "__main__":
    main()
