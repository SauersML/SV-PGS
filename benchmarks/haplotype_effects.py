"""Can effects of haplotypes bring r2 at all? An upper bound, from variants that are hidden in the public phased genomes.

    python -m benchmarks.haplotype_effects measure FOLDER OUT [--workers 16] [--minutes 100]
    python -m benchmarks.haplotype_effects table OUT

If effects add up, a causal variant that is in the data needs no haplotype. So haplotypes can bring something only for variants that are missing, and at most their share of the genetic variance times what local haplotypes explain of
them beyond the best linear score of the records nearby. ``measure`` hides variants of chromosome 22 among the founders of the 1000 Genomes and predicts them, in five folds of people:

- linear: ridge regression at four strengths, with every allele or every standard deviation alike beforehand, and the best 1, 3 and 10 records chosen one after the other. All of it on haplotypes, as the haplotypes' own model is.
- haplotypes: Li and Stephens' model, in which a haplotype copies from those of the other folds, at two rates of switching.
- both: all of these predictions together.

Predictions are put together with weights of at least 0 that the other folds give. The populations' means are taken out of everything, and r2 is that of people's genotypes. ``gain`` is r2 of both less r2 of linear.

``sequenced``: every SNV and indel is there, hidden are the structural variants (SVs). ``common``: only records from 1 % on are there, hidden are the SVs and a draw of rarer SNVs and indels. A draw of records from 1 % on is hidden in both,
to show the method's own loss. ``shuffled``: a hidden variant exchanged between the people of each population, whose gain has to be 0. ``people``: the share of the other folds' people that teach.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import numba
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import nnls

from benchmarks.fetch import fetch
from benchmarks.prior_study.cohort import CHROMOSOME, annotate, read_region

SEED, FOLDS = 20261218, 5
CORE, WINDOW, REACH = 2_000_000, 500_000, 250_000
"""Bases of a stretch, of the pieces of it that share a ridge regression, and of the neighbourhood on either side."""
FEWEST, RARE = 5, 0.01
"""Minor alleles that a record or a hidden variant has at least, and where ``common`` begins."""
STRENGTHS, STEPS = (0.001, 0.01, 0.1, 1.0), (1, 3, 10)
HISTORIES, ERROR = (3e4, 3e5), 1e-3
"""Effective numbers of people, which set the rate of switching, and the chance that a copy differs."""
DRAWN = {"rare": 200, "common": 100}
"""Hidden SNVs and indels of a stretch, below ``RARE`` and from there on."""
f4 = np.float32


# ---------------------------------------------------------------- haplotypes that copy from each other


@numba.njit(nogil=True, fastmath={"reassoc", "contract", "nsz", "arcp"})
def _step(chance, row, seen, stay, jump, right, wrong):
    """One record further: ``chance`` of every donor, scaled to sum 1."""
    base, slope = (wrong, right - wrong) if seen else (right, wrong - right)
    total = f4(0)
    for k in range(chance.shape[0]):
        chance[k] = (stay * chance[k] + jump) * (base + slope * f4(row[k]))
        total += chance[k]
    share = f4(1) / total
    for k in range(chance.shape[0]):
        chance[k] *= share


@numba.njit(nogil=True, fastmath={"reassoc", "contract", "nsz", "arcp"})
def _dose(row, one, other, weight):
    total = f4(0)
    for k in range(row.shape[0]):
        total += f4(row[k]) * (one[k] + weight * (other[k] - one[k]))
    return total


@numba.njit(nogil=True)
def copied(typed, hidden, seen, change, begin, weight, error, dose):
    """The expected alleles ``dose`` of one haplotype at the ``hidden`` variants [variants, donors], given what is ``seen`` of it at the ``typed`` records [records, donors]. ``change[m]``: the chance of a switch before record m.
    ``begin[m]``: the first hidden variant behind record m - 1. ``weight``: how far each lies between its two records. Every so many records the way forward is kept, and gone again between them."""
    records, donors = typed.shape
    every = 1 + np.int64(np.sqrt(records))
    right, wrong, even = f4(1 - error), f4(error), f4(1 / donors)
    stored, inside = np.empty((records // every + 1, donors), f4), np.empty((every, donors), f4)
    ahead = np.full(donors, even, f4)
    for m in range(records):
        jump = f4(0) if m == 0 else f4(change[m])
        _step(ahead, typed[m], seen[m], f4(1) - jump, jump * even, right, wrong)
        if m % every == 0:
            stored[m // every] = ahead
    back, now, after = np.ones(donors, f4), np.empty(donors, f4), np.empty(donors, f4)
    for block in range((records - 1) // every, -1, -1):
        low, high = block * every, min(records, (block + 1) * every)
        inside[0] = stored[block]
        for m in range(low + 1, high):
            inside[m - low] = inside[m - low - 1]
            _step(inside[m - low], typed[m], seen[m], f4(1) - f4(change[m]), f4(change[m]) * even, right, wrong)
        for m in range(high - 1, low - 1, -1):
            total, held = f4(0), inside[m - low]
            for k in range(donors):
                now[k] = held[k] * back[k]
                total += now[k]
            for k in range(donors):
                now[k] /= total
            if m == records - 1:
                after[:] = now
            for r in range(begin[m + 1], begin[m + 2]):
                dose[r] = _dose(hidden[r], now, after, f4(weight[r]))
            if m == 0:
                for r in range(begin[0], begin[1]):
                    dose[r] = _dose(hidden[r], now, now, f4(0))
            after[:] = now
            jump, total = f4(change[m]), f4(0)
            for k in range(donors):
                back[k] *= right if typed[m, k] == seen[m] else wrong
                total += back[k]
            total /= f4(donors)
            for k in range(donors):
                back[k] = (f4(1) - jump) * back[k] / total + jump


def by_haplotypes(typed: np.ndarray, typed_cm: np.ndarray, hidden: np.ndarray, hidden_cm: np.ndarray, teach: np.ndarray, learn: np.ndarray, history: float, pool: ThreadPoolExecutor) -> np.ndarray:
    """The hidden variants' expected alleles [variants, learn] of the haplotypes ``learn``, copied from ``teach``. Both kinds of records are in the map's order."""
    slot = np.searchsorted(typed_cm, hidden_cm, side="right")
    begin = np.searchsorted(slot, np.arange(typed_cm.size + 2)).astype(np.int64)
    left, right = typed_cm[np.maximum(slot - 1, 0)], typed_cm[np.minimum(slot, typed_cm.size - 1)]
    weight = np.clip((hidden_cm - left) / np.maximum(right - left, 1e-12), 0.0, 1.0)
    change = np.concatenate([[0.0], -np.expm1(-4.0 * history * np.maximum(np.diff(typed_cm), 1e-7) / 100.0 / teach.size)])
    donors, theirs, own, out = np.ascontiguousarray(typed[:, teach]), np.ascontiguousarray(hidden[:, teach]), np.ascontiguousarray(typed[:, learn].T), np.empty((learn.size, len(hidden)), dtype=np.float32)
    list(pool.map(lambda at: copied(donors, theirs, own[at], change, begin, weight, ERROR, out[at]), range(learn.size)))
    return out.T


# ---------------------------------------------------------------- linear scores


def without_means(values: np.ndarray, groups: np.ndarray, teach: np.ndarray) -> np.ndarray:
    """``values`` [rows, haplotypes] less each population's mean among ``teach``."""
    out = values.astype(np.float32)
    for group in np.unique(groups):
        mine = groups == group
        out[:, mine] -= out[:, mine & teach].mean(axis=1, keepdims=True)
    return out


def by_records(typed: np.ndarray, hidden: np.ndarray, groups: np.ndarray, teach: np.ndarray, learn: np.ndarray, pool: ThreadPoolExecutor) -> np.ndarray:
    """The linear predictions [ways, variants, learn]: ridge for each scaling and strength, then the best records, ``STEPS`` of them."""
    taught = np.zeros(groups.size, dtype=bool)
    taught[teach] = True
    records, truth, found = without_means(typed, groups, taught), without_means(hidden, groups, taught)[:, teach], []
    spread = np.sqrt(np.square(records[:, teach]).mean(axis=1))
    records = records[spread > 0]
    whole = records / spread[spread > 0, None]
    for scaled in (records, whole):
        inner = scaled[:, teach].T @ scaled[:, teach]
        size = float(np.trace(inner)) / teach.size
        across = scaled[:, learn].T @ scaled[:, teach]
        for strength in STRENGTHS:
            system = inner.astype(np.float64)
            system[np.diag_indices(teach.size)] += strength * size
            found.append((across @ cho_solve(cho_factor(system, lower=True, overwrite_a=True, check_finite=False), truth.T.astype(np.float64), check_finite=False).astype(np.float32)).T)
    theirs, left, bases = whole[:, teach], truth.copy(), np.zeros((len(hidden), max(STEPS), teach.size), dtype=np.float32)
    chosen = np.zeros((len(hidden), max(STEPS)), dtype=np.int64)
    for step in range(max(STEPS)):
        with_left = np.abs(theirs @ left.T)
        for earlier in range(step):
            with_left[chosen[:, earlier], np.arange(len(hidden))] = -1.0
        chosen[:, step] = with_left.argmax(axis=0)

        def one(variant: int) -> None:
            new = theirs[chosen[variant, step]].copy()
            for _twice in range(2):
                new -= bases[variant, :step].T @ (bases[variant, :step] @ new)
            size = float(np.linalg.norm(new))
            if size > 1e-3 * np.sqrt(teach.size):  # otherwise the records chosen before say the same
                bases[variant, step] = new / size
                left[variant] -= bases[variant, step] * (bases[variant, step] @ left[variant])

        list(pool.map(one, range(len(hidden))))
    for steps in STEPS:
        def told(variant: int) -> np.ndarray:
            mine = chosen[variant, :steps]
            return np.linalg.lstsq(whole[mine][:, teach].T.astype(np.float64), truth[variant].astype(np.float64), rcond=1e-6)[0] @ whole[mine][:, learn]

        found.append(np.array(list(pool.map(told, range(len(hidden)))), dtype=np.float32))
    return np.array(found)


# ---------------------------------------------------------------- a stretch


def alleles_at_repeats(starts: np.ndarray, ends: np.ndarray, first: np.ndarray, last: np.ndarray, changes: np.ndarray) -> np.ndarray:
    """For each record [first, last) how many of the records that change the length (``changes``) meet the same tandem repeat, itself among them; 0 outside of repeats. Repeats that overlap are one."""
    order = np.argsort(starts)
    starts, reach = starts[order], np.maximum.accumulate(ends[order])
    opens = np.concatenate([[True], starts[1:] >= reach[:-1]])
    start, end = starts[opens], reach[np.concatenate([opens[1:], [True]])]
    place = np.searchsorted(start, last, side="left") - 1
    inside = (place >= 0) & (end[np.maximum(place, 0)] > first)
    return np.where(inside, np.bincount(place[inside & changes], minlength=start.size)[np.maximum(place, 0)], 0)


def weights(predictions: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """The weights of at least 0 that put the ``predictions`` [ways, haplotypes] together. A little is added to each one's variance, for many of them are nearly the same."""
    size = np.sqrt(np.square(predictions).mean(axis=1)) + 1e-12
    scaled = predictions / size[:, None]
    root = np.linalg.cholesky(scaled @ scaled.T / truth.size + 1e-4 * np.eye(size.size))
    return nnls(root.T, np.linalg.solve(root, scaled @ truth / truth.size), maxiter=1_000)[0] / size


def explained(truth: np.ndarray, predictions: np.ndarray, groups: np.ndarray, fold: np.ndarray) -> float:
    """r2 of a variant's genotypes with the ``predictions`` [ways, haplotypes] put together, a fold's by the weights of the others. Two neighbouring haplotypes are a person."""
    together = np.zeros(truth.size)
    for one in range(FOLDS):
        others = fold != one
        together[~others] = weights(predictions[:, others].astype(np.float64), truth[others]) @ predictions[:, ~others]
    genotype, score = truth.reshape(-1, 2).sum(axis=1), together.reshape(-1, 2).sum(axis=1)
    score = without_means(score[None], groups[::2], np.ones(score.size, dtype=bool))[0].astype(np.float64)
    along, size = float(genotype @ score), float(score @ score)
    return along * abs(along) / size / float(genotype @ genotype) if size > 0 else 0.0


def stretch(records: dict[str, np.ndarray], first: int, groups: np.ndarray, rng: np.random.Generator, pool: ThreadPoolExecutor) -> list[dict]:
    """The rows of the variants hidden in the ``CORE`` bases from ``first`` on."""
    haplotypes, position, cm = records["haplotypes"], records["pos"], records["cm"]
    count = haplotypes.sum(axis=1, dtype=np.int64)
    minor = np.minimum(count, groups.size - count)
    inside, structural, often = (position >= first) & (position < first + CORE), records["cls"] == 3, minor >= RARE * groups.size
    hidden = [np.flatnonzero(inside & structural)]
    for name, those in (("rare", ~often), ("common", often)):
        pick = np.flatnonzero(inside & ~structural & those)
        hidden.append(rng.choice(pick, size=min(DRAWN[name], pick.size), replace=False))
    hidden = np.sort(np.concatenate(hidden))
    if not hidden.size:
        return []
    exchanged = np.arange(groups.size // 2)
    for group in np.unique(groups):
        mine = np.flatnonzero(groups[::2] == group)
        exchanged[mine] = rng.permutation(mine)
    exchanged = (2 * exchanged[:, None] + np.arange(2)).ravel()
    again = hidden[rng.random(hidden.size) < 0.25]
    order = np.argsort(np.concatenate([cm[hidden], cm[again]]), kind="stable")
    variant, shuffled = np.concatenate([hidden, again])[order], (np.arange(hidden.size + again.size) >= hidden.size)[order]
    alleles = np.where(shuffled[:, None], haplotypes[variant][:, exchanged], haplotypes[variant])
    truth = without_means(alleles, groups, np.ones(groups.size, dtype=bool)).astype(np.float64)
    people = rng.permutation(groups.size // 2)
    fold = np.empty(groups.size // 2, dtype=np.int64)
    fold[people] = np.arange(people.size) % FOLDS
    lot = np.empty(people.size)
    lot[people] = rng.random(people.size)
    fold, lot = np.repeat(fold, 2), np.repeat(lot, 2)
    apart = np.ones(position.size, dtype=bool)
    apart[hidden] = False
    rows = []
    for data, there, shares in (("sequenced", apart & ~structural, (1.0, 0.5, 0.25)), ("common", apart & ~structural & often, (1.0,))):
        # Records that say the same as the one before cost the haplotypes' model time and tell it nothing.
        typed = np.flatnonzero(there)
        typed = typed[np.concatenate([[True], (haplotypes[typed[1:]] != haplotypes[typed[:-1]]).any(axis=1)])]
        for share in shares:
            began = time.perf_counter()
            linear, copying = np.zeros((2 * len(STRENGTHS) + len(STEPS), variant.size, groups.size), dtype=np.float32), np.zeros((len(HISTORIES), variant.size, groups.size), dtype=np.float32)
            for one in range(FOLDS):
                teach, learn = np.flatnonzero((fold != one) & (lot < share)), np.flatnonzero(fold == one)
                for at, history in enumerate(HISTORIES):
                    copying[at][:, learn] = by_haplotypes(haplotypes[typed], cm[typed], alleles, cm[variant], teach, learn, history, pool)
                middle = time.perf_counter()
                for start in range(first, first + CORE, WINDOW):
                    mine = np.flatnonzero((position[variant] >= start) & (position[variant] < start + WINDOW))
                    near = typed[(position[typed] >= start - REACH) & (position[typed] < start + WINDOW + REACH)]
                    if mine.size and near.size:
                        linear[np.ix_(np.arange(len(linear)), mine, learn)] = by_records(haplotypes[near], alleles[mine], groups, teach, learn, pool)
            lasted = time.perf_counter() - began
            for prediction in (linear, copying):
                for way in range(len(prediction)):
                    prediction[way] = without_means(prediction[way], groups, np.ones(groups.size, dtype=bool))

            def judged(at: int) -> tuple[float, float, float]:
                return tuple(explained(truth[at], those, groups, fold) for those in (linear[:, at], copying[:, at], np.concatenate([linear[:, at], copying[:, at]])))

            for at, (line, copies, both) in enumerate(pool.map(judged, range(variant.size))):
                record = int(variant[at])
                kind = str(records["svtype"][record]) or "long indel" if structural[record] else "SNV" if records["cls"][record] == 0 else "indel"
                rows.append({"data": data, "people": share, "shuffled": bool(shuffled[at]), "position": int(position[record]), "kind": kind, "structural": bool(structural[record]), "length": int(abs(records["len_change"][record])),
                             "repeat": bool(records["repeat"][record]), "alleles": int(records["alleles"][record]), "frequency": minor[record] / groups.size, "linear": line, "haplotypes": copies, "both": both})
            print("PART", data, share, "records", typed.size, "hidden", variant.size, f"{lasted:.0f} s, the last fold's records {time.perf_counter() - middle:.0f} s", flush=True)
    return rows


def measure(folder: Path, out: Path, workers: int, minutes: float) -> None:
    from cyvcf2 import VCF

    from benchmarks.prior_study.cohort import overlaps, table_rows

    began = time.perf_counter()
    files = fetch(folder / "public", ["vcf", "index", "ped", "repeats", "refseq"])
    with open(files["ped"]) as handle:
        column = {name: at for at, name in enumerate(handle.readline().split())}
        table = [line.split() for line in handle]
    population = {row[column["SampleID"]]: row[column["Population"]] for row in table if row[column["FatherID"]] == row[column["MotherID"]] == "0"}
    vcf = VCF(files["vcf"])
    founders, length = [name for name in vcf.samples if name in population], dict(zip(vcf.seqnames, vcf.seqlens))[CHROMOSOME]
    groups = np.repeat(np.unique([population[name] for name in founders], return_inverse=True)[1], 2)
    repeats = np.array([[int(row[2]), int(row[3])] for row in table_rows(files["repeats"], CHROMOSOME, 1)])
    out.mkdir(parents=True, exist_ok=True)
    print("READ", len(founders), "founders of", np.unique(groups).size, "populations", f"{time.perf_counter() - began:.0f} s", flush=True)
    order, longest = np.random.default_rng(SEED).permutation(np.arange(16_000_000, length - CORE, CORE)), 0.0
    with ThreadPoolExecutor(workers) as pool, ProcessPoolExecutor(min(workers, 8)) as readers:
        for first in map(int, order):
            if (out / f"{first}.json").exists():
                continue
            started = time.perf_counter()
            if started - began + 1.2 * longest > 60 * minutes:
                break
            edges = np.linspace(max(1, first - REACH), first + CORE + REACH, 9).astype(np.int64)
            parts = [part for part in readers.map(read_region, [(str(files["vcf"]), CHROMOSOME, int(left), int(right) - 1, founders) for left, right in pairwise(edges)]) if part["pos"].size]
            if not parts:
                continue
            records = annotate({name: np.concatenate([part[name] for part in parts]) for name in parts[0]}, files["repeats"], files["refseq"], CHROMOSOME)
            span = records["pos"] - 1, np.maximum(records["end"], records["pos"] + records["ref_len"] - 1)
            records["repeat"] = overlaps(repeats[:, 0], repeats[:, 1], *span)
            count = records["haplotypes"].sum(axis=1, dtype=np.int64)
            kept = np.flatnonzero(np.minimum(count, groups.size - count) >= FEWEST)
            records = {name: values[kept] for name, values in records.items()}
            records["alleles"] = alleles_at_repeats(repeats[:, 0], repeats[:, 1], *(side[kept] for side in span), records["cls"] > 0)
            rows = stretch(records, first, groups, np.random.default_rng([SEED, first]), pool)
            (out / f"{first}.json").write_text(json.dumps(rows))
            longest = max(longest, time.perf_counter() - started)
            print("STRETCH", first, "records", kept.size, "rows", len(rows), f"{time.perf_counter() - started:.0f} s", flush=True)
    table_of(out)


# ---------------------------------------------------------------- the table


def table_of(out: Path) -> None:
    """``variants.tsv``: a row for each hidden variant. ``gain.tsv``: means weighted by the genotype's variance, and by its power .62, with errors by leaving out one million bases after the other."""
    rows = [row for path in sorted(out.glob("[0-9]*.json"), key=lambda path: int(path.stem)) for row in json.loads(path.read_text())]
    with (out / "variants.tsv").open("w") as handle:
        print(*rows[0], sep="\t", file=handle)
        for row in rows:
            print(*(f"{value:.4g}" if isinstance(value, float) else value for value in row.values()), sep="\t", file=handle)
    bins = {"all": (0.0, 1.0), "under 1 %": (0.0, 0.01), "1 to 5 %": (0.01, 0.05), "from 5 %": (0.05, 1.0)}
    lengths = {"all": (0, 1 << 40), "50 to 99": (50, 100), "100 to 999": (100, 1_000), "1,000 to 9,999": (1_000, 10_000), "from 10,000": (10_000, 1 << 40)}

    def said(name: list, mine: list[dict]) -> None:
        if len(mine) < 5:
            return
        values, place = np.array([[row["linear"], row["haplotypes"], row["both"], row["both"] - row["linear"]] for row in mine]), np.array([row["position"] // 1_000_000 for row in mine])
        frequency = np.array([row["frequency"] for row in mine])
        found = []
        for power in (1.0, 0.62):
            weight = (2 * frequency * (1 - frequency)) ** power
            mean = weight @ values / weight.sum()
            left = np.array([weight[place != one] @ values[place != one] / weight[place != one].sum() for one in np.unique(place) if (place != one).any()])
            error = np.sqrt((len(left) - 1) / len(left) * np.square(left - left.mean(axis=0)).sum(axis=0)) if len(left) > 1 else np.full(4, np.nan)
            found += [*mean, error[3]]
        print(*name, len(mine), *(f"{value:.4f}" for value in found), sep="\t", file=handle)

    with (out / "gain.tsv").open("w") as handle:
        print("data", "people", "shuffled", "kind", "frequency", "length", "variants", *(f"{name}{power}" for power in ("", "_62") for name in ("linear", "haplotypes", "both", "gain", "error")), sep="\t", file=handle)
        for data, people, shuffled in sorted({(row["data"], row["people"], row["shuffled"]) for row in rows}, key=lambda one: (one[0] == "common", -one[1], one[2])):
            own = [row for row in rows if (row["data"], row["people"], row["shuffled"]) == (data, people, shuffled)]
            for structural in (True, False):
                those = [row for row in own if row["structural"] == structural]
                whole = "SV" if structural else "SNV or indel"
                for label, (low, high) in bins.items():
                    said([data, people, shuffled, whole, label, "all"], [row for row in those if low <= row["frequency"] < high])
                if structural and not shuffled:
                    for kind in sorted({row["kind"] for row in those}):
                        said([data, people, shuffled, kind, "all", "all"], [row for row in those if row["kind"] == kind])
                    for label, (low, high) in list(lengths.items())[1:]:
                        said([data, people, shuffled, whole, "all", label], [row for row in those if low <= row["length"] < high])
                    for inside in (True, False):
                        said([data, people, shuffled, "SV in a tandem repeat" if inside else "SV outside of them", "all", "all"], [row for row in those if row["repeat"] == inside])
                    for label, low, high in (("one", 1, 2), ("2 to 4", 2, 5), ("5 or more", 5, 1 << 40)):
                        said([data, people, shuffled, f"SV in a tandem repeat with {label} allele{'s' * (low > 1)} beside the reference", "all", "all"], [row for row in those if row["repeat"] and low <= row["alleles"] < high])
    print((out / "gain.tsv").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("measure")
    run.add_argument("folder", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("--workers", type=int, default=16)
    run.add_argument("--minutes", type=float, default=100.0, help="no stretch begins that would end later")
    commands.add_parser("table").add_argument("out", type=Path)
    given = parser.parse_args()
    if given.command == "measure":
        measure(given.folder, given.out, given.workers, given.minutes)
    else:
        table_of(given.out)


if __name__ == "__main__":
    main()
