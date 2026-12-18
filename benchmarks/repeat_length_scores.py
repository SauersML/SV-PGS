"""What a score gains, or loses, when the length of a repeat is one more record beside the repeat's alleles: a row of ``results/sv_losses``.

    python -m benchmarks.repeat_length_scores PANEL OUT --traits 0-19 --cases none --blind     how much the comparison scatters, and nothing else
    python -m benchmarks.repeat_length_scores PANEL OUT --traits 100-199                       all four cases

PANEL is the folder of ``panel_people``. The people are mosaics of the public phased 1000 Genomes haplotypes of chromosome 22, six tenths European, two African, two East Asian. ``PEOPLE`` train and ``HELD`` are
scored. The heritability is set so that they say as much about each record as 100,000 people do about a measured trait with a heritability of .23 over the whole genome: so an r2 here is one of a whole
score there. SVs hold a tenth of the genetic variance, every other record a share by the square root of 2p(1 - p), and an SV that acts is as strong as in the other rows of ``results/sv_losses``.

Repeats are the places of ``repeat_length``. Every place holds as much of the genetic variance in each case, and an effect is as strong as those of the place's alleles are on average:

    none      each allele has an effect of its own
    half      half of the places act by their length, in a straight line, the others by their alleles
    all       all places act by their length
    beyond    all places act by what their length is over a threshold: a length that .7 to .95 of the haplotypes don't exceed, or the second longest

The score is the exact posterior mean by sampling, and only what it is told differs:

    today     the alleles alone, with the law of ``none``
    lengths   the alleles alone, but the law knows how much each one changes the length, and how many places act by it
    number    the length is one more record, and the law says in every case that half of the places act by it
    knows     the same, and the law says how many do
    shape     the part over the threshold is the record

each with the true genotypes and with imputed ones: ``ARRAY_PER_MB`` common single bases per megabase are measured, every other allele has its probability given those and all other haplotypes, and the length is
the sum over the alleles of dosage times change. The two scores of a pair have the same people, trait and random numbers.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks import judge
from benchmarks.estimated_genotypes import ARRAY_PER_MB, COMMON, imputed_haplotypes
from benchmarks.panel_people import CLASSES, SVS, Panel
from benchmarks.prior_study.ceiling import linked
from benchmarks.prior_study.cohort import SUPERPOPS, haplotype_path
from benchmarks.repeat_length import RARE, changes, places

SEED = 20261218
PEOPLE, HELD = 10_000, 3_000
MIX = {"EUR": 0.6, "AFR": 0.2, "EAS": 0.2}
GENOME, SIGNAL = 2_900e6, 100_000 * 0.23
"""Bases of the genome, and people x heritability of the study that this one stands for."""
SV_VARIANCE, MEDIUM = 0.1, 12.0
"""The SVs' share of the genetic variance, and people x explained variance of one that acts (``sv_losses.MEDIUM``)."""
ACTING = 24_000
"""How many other records of a whole genome act."""
STRETCHES, OTHERS_PER_MB = 16, 1_000
"""Pieces of the chromosome, each a study of its own whose sums are added up, and the records of each megabase outside of repeats that are taken. Those hold the variance of all."""
BURN, SWEEPS = 200, 800
DATA = "true", "imputed"
ARMS = {
    "none": ("today", "number"),
    "half": ("today", "lengths", "number"),
    "all": ("today", "lengths", "number", "knows"),
    "beyond": ("today", "lengths", "number", "knows", "shape"),
}
SHARE = {"none": 0.0, "half": 0.5, "all": 1.0, "beyond": 1.0}
"""How many of the places act by their length."""


class Stretch:
    """The people of one piece of the chromosome, with true and with imputed genotypes, and what each record may do. The rows are the records, then every place's length, then what it has over its threshold."""

    def __init__(self, folder: Path, number: int) -> None:
        panel, rng = Panel(folder), np.random.default_rng([SEED, number])
        records, weights = panel.records, np.array([MIX.get(name, 0.0) for name in SUPERPOPS])
        frequency = panel.frequency @ weights
        used, structural = np.minimum(frequency, 1.0 - frequency) >= RARE, records["kind"] >= SVS
        position, worth = records["position"].astype(np.int64), np.sqrt(2.0 * frequency * (1.0 - frequency)) * used
        edges = np.linspace(position[used][0], position[used][-1] + 1, STRETCHES + 1)
        signal = SIGNAL * (edges[-1] - edges[0]) / GENOME
        svs, others = used & structural, used & ~structural
        variance = np.where(structural, SV_VARIANCE * worth / worth[svs].sum(), (1.0 - SV_VARIANCE) * worth / worth[others].sum()) * signal / PEOPLE
        chance = np.where(structural, SV_VARIANCE * signal / MEDIUM / svs.sum(), ACTING * (edges[-1] - edges[0]) / GENOME / others.sum())

        found = []
        for rows in places(records, used):
            moved = changes(records, rows)
            if edges[number] <= position[rows[0]] < edges[number + 1] and np.count_nonzero(moved) > 1:
                found.append((rows[moved != 0.0], moved[moved != 0.0]))
        inside = np.zeros(used.size, dtype=bool)
        inside[np.concatenate([rows for rows, _moved in found])] = True
        rest = np.flatnonzero(used & ~inside & (position >= edges[number]) & (position < edges[number + 1]))
        few = rest[~structural[rest]]
        some = np.sort(rng.choice(few, min(round(OTHERS_PER_MB * (edges[1] - edges[0]) / 1e6), few.size), replace=False))
        variance[some] *= variance[few].sum() / variance[some].sum()
        chance[some] = np.minimum(chance[some] * few.size / some.size, 0.5)

        rows = np.concatenate([*(rows for rows, _moved in found), rest[structural[rest]], some])
        self.records, self.places = rows.size, len(found)
        self.place = np.concatenate([np.repeat(np.arange(len(found)), [rows.size for rows, _moved in found]), np.full(rows.size - sum(rows.size for rows, _moved in found), -1)])
        self.moved = np.concatenate([*(moved for _rows, moved in found), np.zeros(np.count_nonzero(self.place < 0))])
        self.structural, single = structural[rows], records["kind"][rows] == CLASSES.index("snv")
        alleles = np.unpackbits(panel.haplotypes[rows], axis=1, count=panel.ancestry.size).astype(np.float32)
        length, over = np.zeros((2, len(found), panel.ancestry.size), dtype=np.float32)
        counted = (weights / np.bincount(panel.ancestry, minlength=len(SUPERPOPS)))[panel.ancestry]
        for place in range(len(found)):
            own = np.flatnonzero(self.place == place)
            changed = self.moved[own] @ alleles[own]
            order = np.argsort(changed)
            level = changed[order][np.searchsorted(np.cumsum(counted[order]), rng.uniform(0.7, 0.95))]
            sizes = np.unique(changed[counted > 0.0])
            level = min(level, sizes[-2]) if sizes.size > 1 else level
            length[place], over[place] = changed, np.maximum(changed - level, 0.0)
        # A place's alleles, its length and what is over the threshold always come from the same haplotype.
        first = np.array([rows[self.place == place][0] for place in range(len(found))])
        at = np.concatenate([np.where(self.place >= 0, first[self.place], rows), first, first])
        at = records["centimorgans"][at]
        order = np.argsort(at, kind="stable")
        back = np.argsort(order)
        donors = np.concatenate([alleles, length, over])[order]
        common = np.flatnonzero(np.isin(order, np.flatnonzero(single & (np.minimum(frequency, 1.0 - frequency)[rows] >= COMMON))))
        typed = np.sort(rng.choice(common, min(round(ARRAY_PER_MB * (edges[1] - edges[0]) / 1e6), common.size), replace=False))
        guessed = imputed_haplotypes(np.ascontiguousarray(donors.T), at[order], typed)
        if not np.isfinite(guessed).all():
            raise FloatingPointError(f"{np.count_nonzero(~np.isfinite(guessed).all(axis=1))} of {guessed.shape[0]} imputed haplotypes aren't numbers")

        home = np.repeat(rng.permutation(np.repeat([SUPERPOPS.index(name) for name in MIX], [round(share * (PEOPLE + HELD)) for share in MIX.values()])), 2)
        columns, people = [np.flatnonzero(panel.ancestry == place) for place in range(len(SUPERPOPS))], {name: np.zeros((PEOPLE + HELD, at.size), dtype=np.float32) for name in DATA}
        sources = {"true": np.ascontiguousarray(donors.T), "imputed": guessed}
        for haplotype, ancestry in enumerate(home):
            begins, chosen, _ancestry = haplotype_path(at[order], np.eye(len(SUPERPOPS))[ancestry], 0.0, columns, rng)
            for begin, stop, donor in zip(begins, np.append(begins[1:], at.size), chosen):
                for name, source in sources.items():
                    people[name][haplotype // 2, begin:stop] += source[donor, begin:stop]
        genotypes = {name: np.ascontiguousarray(values[:, back].T) for name, values in people.items()}
        self.covariates = np.eye(len(SUPERPOPS))[home[::2]][:, [SUPERPOPS.index(name) for name in list(MIX)[1:]]]

        # The lengths in units of their standard deviation, so that no row is far larger than another.
        spread = genotypes["true"].var(axis=1, dtype=np.float64)
        self.unit = np.concatenate([np.ones(rows.size), np.sqrt(np.where(spread[rows.size :] > 0.0, spread[rows.size :], 1.0))])
        for values in genotypes.values():
            values /= self.unit[:, None].astype(np.float32)
        spread /= self.unit**2
        self.genotypes, own = genotypes["true"], spread[: rows.size] > 0.0
        self.chance = chance[rows]
        self.variance = np.where(own, variance[rows] / self.chance / np.where(own, spread[: rows.size], 1.0), 0.0)
        # An effect of a place is as strong as those of its alleles are on average, each counted by its variance.
        total, strength = np.zeros((2, len(found)))
        members = self.place >= 0
        np.add.at(total, self.place[members], (variance[rows] * own)[members])
        np.add.at(strength, self.place[members], (variance[rows] ** 2 * own / self.chance)[members])
        self.place_chance = np.minimum(total**2 / np.where(strength > 0.0, strength, 1.0), 0.5)
        moving = {name: spread[start : start + len(found)] > 0.0 for name, start in (("length", rows.size), ("over", rows.size + len(found)))}
        self.place_variance = {name: np.where(moves & (self.place_chance > 0.0), total / np.where(self.place_chance > 0.0, self.place_chance, 1.0), 0.0) for name, moves in moving.items()}

        self.data = {}
        inner = np.column_stack([np.ones(PEOPLE), self.covariates[:PEOPLE]])
        self.basis = np.linalg.qr(inner)[0].astype(np.float32)
        for name, values in genotypes.items():
            design = values[:, :PEOPLE] - (values[:, :PEOPLE] @ self.basis) @ self.basis.T
            gram = design @ design.T
            self.data[name] = np.ascontiguousarray(design), gram, linked(gram), judge.beyond(self.covariates[PEOPLE:], values[:, PEOPLE:].T.astype(np.float64)).astype(np.float32)
        self.truth = self.data["true"][3]

    def known(self) -> list[dict[str, object]]:
        """How well the imputed values tell the true ones among the held-out people, each row counted by the variance that it may explain."""
        guess, lines = self.data["imputed"][3], []
        products = np.einsum("ij,ij->j", self.truth, guess, dtype=np.float64) ** 2
        sizes = np.einsum("ij,ij->j", self.truth, self.truth, dtype=np.float64) * np.einsum("ij,ij->j", guess, guess, dtype=np.float64)
        r2, n, k = np.divide(products, sizes, out=np.zeros(products.size), where=sizes > 0.0), self.records, self.places
        large = np.zeros(k, dtype=bool)
        large[self.place[(self.place >= 0) & (np.abs(self.moved) >= 50.0)]] = True
        held = self.chance * self.variance * self.genotypes[:n].var(axis=1)
        whole = self.place_chance * self.place_variance["length"]
        for name, values, weight in (
            ("alleles of repeats", r2[:n], held * (self.place >= 0)), ("SVs elsewhere", r2[:n], held * ((self.place < 0) & self.structural)), ("other records", r2[:n], held * ((self.place < 0) & ~self.structural)),
            ("length", r2[n : n + k], whole), ("length, with an SV", r2[n : n + k], whole * large), ("over the threshold", r2[n + k :], whole),
        ):
            lines.append({"what": name, "weight": float(weight.sum()), "told": float(weight @ values)})
        line, over = self.truth[:, n : n + k].astype(np.float64), self.truth[:, n + k :].astype(np.float64)
        between = np.square((line * over).sum(axis=0)) / np.maximum(np.square(line).sum(axis=0) * np.square(over).sum(axis=0), 1e-12)
        return [*lines, {"what": "over the threshold, by a straight line in the true length", "weight": float(whole.sum()), "told": float(whole @ between)}]

    def effects(self, case: str, trait: int, number: int) -> np.ndarray:
        """The true effects of all rows. The same draws in every case, and only what they belong to differs."""
        rng, effects = np.random.default_rng([SEED, number, trait]), np.zeros(self.records + 2 * self.places)
        own = (rng.random(self.records) < self.chance) * rng.standard_normal(self.records) * np.sqrt(self.variance)
        acts, size, turn = rng.random(self.places) < self.place_chance, rng.standard_normal(self.places), rng.random(self.places)
        by_length = turn < SHARE[case]
        effects[: self.records] = np.where((self.place >= 0) & by_length[self.place], 0.0, own)
        start = self.records + (self.places if case == "beyond" else 0)
        effects[start : start + self.places] = by_length * acts * size * np.sqrt(self.place_variance["over" if case == "beyond" else "length"])
        return effects

    def law(self, case: str, arm: str) -> tuple[np.ndarray, np.ndarray]:
        """What a score is told: every row's chance to act, and the variance of its effect if it does."""
        n, k, repeat = self.records, self.places, self.place >= 0
        share = {"today": 0.0, "number": 0.5}.get(arm, SHARE[case])
        chance, variance = np.full(n + 2 * k, 1e-12), np.zeros(n + 2 * k)
        chance[:n], variance[:n] = np.where(repeat, (1.0 - share) * self.chance, self.chance), self.variance
        if arm == "lengths":
            whole = share * self.place_chance[self.place] * repeat
            line = self.place_variance["length"][self.place] * np.square(self.moved / self.unit[n : n + k][self.place])
            both = whole + chance[:n]
            variance[:n] = np.where(repeat & (both > 0.0) & (self.variance > 0.0), (whole * line + chance[:n] * variance[:n]) / np.where(both > 0.0, both, 1.0), variance[:n])
            chance[:n] = both
        elif share > 0.0:
            start, what = (n + k, "over") if arm == "shape" else (n, "length")
            chance[start : start + k], variance[start : start + k] = share * self.place_chance, self.place_variance[what]
        return np.clip(chance, 1e-12, 1.0 - 1e-9), np.where(chance > 1e-12, variance, 0.0)


def scored(folder: Path, traits: range, cases: tuple[str, ...], kinds: tuple[str, ...], again: bool, number: int) -> dict[str, object]:
    """For each trait, case, kind of genotypes and arm the held-out people's score x truth, score x score and truth x truth, of the whole and of the repeats' part. ``again``: "today" with other random numbers
    comes too."""
    from benchmarks.best_score import walk

    started = time.perf_counter()
    stretch = Stretch(folder, number)
    ready, sums, fits = time.perf_counter(), {}, 0
    repeats = np.concatenate([stretch.place >= 0, np.ones(2 * stretch.places, dtype=bool)])
    for trait in traits:
        noise = np.random.default_rng([SEED, number, trait, 1]).standard_normal(PEOPLE)
        for case in cases:
            effects = stretch.effects(case, trait, number)
            outcome = effects.astype(np.float32) @ stretch.genotypes[:, :PEOPLE] + noise
            truths = [np.where(rows, effects, 0.0).astype(np.float32) @ stretch.truth.T for rows in (True, repeats)]
            for name in kinds:
                design, gram, near, held = stretch.data[name]
                for arm in (*ARMS[case], *(("again",) if again else ())):
                    chance, variance = stretch.law(case, "today" if arm == "again" else arm)
                    total = np.zeros(chance.size)
                    for _effects in walk(design, stretch.basis, outcome - outcome.mean(), gram, 1.0, chance, variance, near, BURN, SWEEPS, trait + 1_000_000 * (arm == "again"), total):
                        pass
                    found = [np.where(rows, total / SWEEPS, 0.0).astype(np.float32) @ held.T for rows in (True, repeats)]
                    sums[trait, case, name, arm] = [float(value) for score, truth in zip(found, truths) for value in (score @ truth, score @ score, truth @ truth)]
                    fits += 1
    return {"stretch": number, "records": stretch.records, "places": stretch.places, "seconds of people": ready - started, "seconds of a fit": (time.perf_counter() - ready) / max(fits, 1), "known": stretch.known(), "sums": sums}


def r2(sums: np.ndarray) -> np.ndarray:
    """[..., 3] of score x truth, score x score, truth x truth."""
    along, score, truth = np.moveaxis(sums, -1, 0)
    if not np.isfinite(sums).all():
        raise FloatingPointError("a score is no number")
    return np.divide(along * np.abs(along), score * truth, out=np.zeros_like(along), where=score * truth > 0.0)


def told(values: np.ndarray, others: np.ndarray) -> dict[str, float]:
    """The mean difference of pairs and its standard error."""
    left = values - others
    return {"gain": round(float(left.mean()), 5), "se": round(float(left.std(ddof=1) / np.sqrt(left.size)), 5)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("panel", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--traits", default="0-19")
    parser.add_argument("--cases", nargs="+", default=list(ARMS), choices=ARMS)
    parser.add_argument("--genotypes", nargs="+", default=list(DATA), choices=DATA)
    parser.add_argument("--blind", action="store_true", help="say how much the differences scatter and not what they are")
    parser.add_argument("--workers", type=int, default=16)
    given = parser.parse_args()
    first, _, last = given.traits.partition("-")
    traits, cases = range(int(first), int(last or first) + 1), tuple(given.cases)
    given.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(given.workers) as pool:
        parts = []
        for part in pool.map(partial(scored, given.panel, traits, cases, tuple(given.genotypes), given.blind), range(STRETCHES)):
            parts.append(part)
            print("STRETCH", json.dumps({name: round(value, 2) if isinstance(value, float) else value for name, value in part.items() if name not in ("known", "sums")}), flush=True)
    for line in zip(*(part["known"] for part in parts)):
        weight = sum(one["weight"] for one in line)
        print("KNOWN", json.dumps({"what": line[0]["what"], "share of the variance": round(weight * PEOPLE / (SIGNAL * 35e6 / GENOME), 4), "r2": round(sum(one["told"] for one in line) / weight, 4) if weight else None}), flush=True)
    keys = list(parts[0]["sums"])
    pieces = {key: np.sum([part["sums"][key] for part in parts], axis=0) for key in keys}
    np.savez_compressed(given.out / f"sums_{'blind' if given.blind else 'open'}_{given.traits}.npz", keys=np.array(["|".join(map(str, key)) for key in keys]), sums=np.array([[part["sums"][key] for key in keys] for part in parts]))
    for case in cases:
        for name in given.genotypes:
            own = {arm: np.array([pieces[trait, case, name, arm] for trait in traits]) for arm in (*ARMS[case], *(("again",) if given.blind else ()))}
            for arm, values in own.items():
                line = {"case": case, "genotypes": name, "arm": arm, "traits": len(traits)}
                for label, part in (("score", slice(0, 3)), ("repeats", slice(3, 6))):
                    mine, today = r2(values[:, part]), r2(own["today"][:, part])
                    if given.blind:
                        line[label] = {"scatter": round(float((mine - today).std(ddof=1)), 5)}
                    else:
                        line[label] = {"r2": round(float(mine.mean()), 5)} | told(mine, today)
                if not (given.blind and arm == "today"):
                    print("ARM", json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
