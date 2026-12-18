"""When do structural variants help a score? Real SVs among their real neighbours, and traits that differ in one thing at a time.

    alias run='uv run --with msprime python -m'
    run benchmarks.panel_people FOLDER
    run benchmarks.sv_grid places FOLDER/panel --out PLACES
    run benchmarks.sv_grid truth FOLDER/panel --places PLACES --studies 0 72 --out TRUTH
    run benchmarks.sv_grid fit FOLDER/panel --places PLACES --studies 0 72 --out fits.jsonl
    run benchmarks.sv_grid read fits.jsonl --out benchmarks/results/sv_grid

``places`` lists the SVs of chromosome 22 with their frequency in Europeans and their largest r2 with one other record nearby. A study
takes the SVs of one of the nine ``CELLS`` and, around each, the records that tell it best and others at random. Its people
are mosaics of real European haplotypes. All its traits have the same people, noise and acting small variants. They differ in the share of
the genetic variance that the SVs hold (``SHARES``) and in how much one acting SV explains against one acting small variant (``TIMES``);
from both follows how many SVs act. What the small variants explain is the same in all. ``truth`` writes what acts in each trait, before any fit. ``fit`` scores every trait with and
without the SVs, by the package and by the exact posterior under the prior that the effects came from. ``read`` writes one row for each
score, and ``tables`` judges the gains and the predictions by the rules of ``results/sv_grid/README.md``.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
import traceback
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from benchmarks import best_score, drivers, panel_people
from benchmarks.drivers_map import APART
from benchmarks.prior_study.arms import provenance
from benchmarks.prior_study.ceiling import linked
from benchmarks.prior_study.cohort import SUPERPOPS
from benchmarks.simulate import CODES_PER_ALLELE, principal_components
from benchmarks.studies import Study, judged

SEED = 20261217
FREQUENCIES = {"0.5 to 1%": (0.005, 0.01), "1 to 5%": (0.01, 0.05), "over 5%": (0.05, 0.5)}
CARRIED = {"under .3": (0.0, 0.3), ".3 to .8": (0.3, 0.8), "over .8": (0.8, 1.01)}
"""The bins of an SV's largest r2 with another record within ``REACH``."""
CELLS = tuple(product(FREQUENCIES, CARRIED))
SETS = 8
"""The sets of people for each cell. Study number c * SETS + s is set s of cell c."""
SHARES = (0.05, 0.1, 0.2, 0.4)
TIMES = (1, 3, 10, 30)
LEAST = 0.75
"""A share and a size go together only if at least this many SVs would act (one acts then), and no more than a study has."""
TRAINING, HELD_OUT, ACTING = 8_000, 10_000, 100
SMALL, NOISE = 0.05, 0.95
"""What the acting small variants explain together, in every trait, and the variance of what no variant explains. The SVs' part comes on top."""
PLACES, RECORDS, NEAREST, REACH = 40, 6_000, 60, 100_000
SAMPLED = 1, 4
"""The exact posterior is sampled again with so many times the sweeps where its chains still differ."""
MEMORY = 16_000_000_000


class Trait(NamedTuple):
    share: float
    times: int
    acting: int


def traits() -> list[Trait]:
    """Every trait of a study: one in which no SV acts, then all pairs of share and size that need between ``LEAST`` and ``PLACES`` SVs."""
    wanted = [(share, times, share / (1 - share) * ACTING / times) for share, times in product(SHARES, TIMES)]
    return [Trait(0.0, 0, 0), *(Trait(share, times, max(round(count), 1)) for share, times, count in wanted if LEAST <= count <= PLACES)]


def europeans(panel: panel_people.Panel, rows: np.ndarray) -> np.ndarray:
    """The European donors' alleles at the records ``rows``."""
    return np.unpackbits(panel.haplotypes[rows], axis=1, count=panel.ancestry.size)[:, panel.ancestry == SUPERPOPS.index("EUR")]


def around(panel: panel_people.Panel, row: int, minor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The other records within ``REACH`` of an SV that are no SVs and as frequent as the rarest SV taken, and their r2 with it."""
    position = panel.records["position"]
    near = np.arange(*np.searchsorted(position, (position[row] - REACH, position[row] + REACH + 1)))
    near = near[(panel.records["kind"][near] < panel_people.SVS) & (minor[near] >= FREQUENCIES["0.5 to 1%"][0])]
    alleles = europeans(panel, np.append(near, row)).astype(np.float32)
    alleles -= alleles.mean(axis=1, keepdims=True)
    alleles /= np.linalg.norm(alleles, axis=1, keepdims=True)
    return near, np.square(alleles[:-1] @ alleles[-1])


def minor_frequency(panel: panel_people.Panel) -> np.ndarray:
    frequency = panel.frequency[:, SUPERPOPS.index("EUR")]
    return np.minimum(frequency, 1 - frequency)


def places(folder: Path) -> pd.DataFrame:
    """Every SV that Europeans carry often enough, with its cell."""
    panel = panel_people.Panel(folder)
    minor = minor_frequency(panel)
    rows = np.flatnonzero((panel.records["kind"] >= panel_people.SVS) & (minor >= FREQUENCIES["0.5 to 1%"][0]))
    best = np.array([around(panel, row, minor)[1].max(initial=0.0) for row in rows])
    table = pd.DataFrame({
        "row": rows, "position": panel.records["position"][rows], "kind": np.array(panel_people.CLASSES)[panel.records["kind"][rows]], "length": panel.records["sv_length"][rows],
        "frequency": minor[rows], "best_r2": best,
    })
    for name, bins, values in (("frequency_bin", FREQUENCIES, table["frequency"]), ("carried", CARRIED, table["best_r2"])):
        table[name] = [next((label for label, (low, high) in bins.items() if low <= value < high), list(bins)[-1]) for value in values]
    return table


def simulate(panel: panel_people.Panel, svs: pd.DataFrame, number: int) -> tuple[list[Study], np.ndarray]:
    """A study: for each of ``traits`` the people with that trait and the prior its effects came from, and which records are SVs. Each acting variant's
    effect is a normal draw over the spread of its genotype, and all of a kind are then scaled so that they explain their part exactly. The people,
    their genotypes and all but the traits are the same arrays in each."""
    frequency_bin, carried = CELLS[number // SETS]
    draws = [np.random.default_rng([SEED, number, stream]) for stream in range(5)]
    minor, cell = minor_frequency(panel), svs.loc[(svs["frequency_bin"] == frequency_bin) & (svs["carried"] == carried), "row"].to_numpy()
    chosen = draws[0].choice(cell, min(PLACES, cell.size), replace=False)
    each, taken = RECORDS // chosen.size - 1, [chosen]
    for row in chosen:
        near, r2 = around(panel, row, minor)
        order = np.argsort(-r2, kind="stable")
        taken += [near[order[:NEAREST]], draws[0].permutation(near[order[NEAREST:]])[: max(each - NEAREST, 0)]]
    rows = np.unique(np.concatenate(taken))

    most = TRAINING + HELD_OUT
    alleles = panel.mosaics(rows, {"CEU": most}, np.arange(most), draws[1])
    varies = np.ptp(alleles[:, : 2 * TRAINING], axis=1) > 0
    rows, alleles = rows[varies], alleles[varies]
    genotypes = (alleles[:, 0::2] + alleles[:, 1::2]).astype(np.uint8)
    codes, spread, structural = genotypes * np.uint8(CODES_PER_ALLELE), genotypes.var(axis=1), panel.records["kind"][rows] >= panel_people.SVS
    records = {name: panel.records[name][rows] for name in panel_people.FIELDS} | {
        "chromosome": np.ones(rows.size, dtype=np.int64), "position": panel.records["position"][rows], "centimorgans": panel.records["centimorgans"][rows],
        "frequency": alleles.mean(axis=1), "quality": np.ones(rows.size), "annotation_noise": draws[2].normal(size=rows.size),
        "annotation_names": np.array(["log_tss_distance", "in_exon", "annotation_noise"]), "class_names": np.array(panel_people.CLASSES),
    }
    age, sex = draws[2].normal(size=most), draws[2].integers(0, 2, most).astype(float)
    common = np.minimum(records["frequency"], 1 - records["frequency"]) > 0.05
    covariates = np.column_stack([age, sex, principal_components(codes[common], drivers.COMPONENTS, draws[2])])
    noise = np.sqrt(NOISE) * draws[4].standard_normal(most) + 0.2 * age + 0.2 * (sex - 0.5)

    def acting(members: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Effects of the first ``count`` of the ``members``, which explain 1 together, each the same on average; and what they give the people."""
        effects = np.zeros(rows.size)
        effects[members[:count]] = strength[members[:count]] / np.sqrt(spread[members[:count]])
        values = effects @ genotypes
        return effects / values.std(), (values - values.mean()) / values.std()

    strength = draws[3].standard_normal(rows.size)
    small, large = (draws[3].permutation(np.flatnonzero(members)) for members in (~structural, structural))
    small_effects, small_values = acting(small, ACTING)
    found = []
    for share, _times, count in traits():
        effects, genetic, part = np.sqrt(SMALL) * small_effects, np.sqrt(SMALL) * small_values, SMALL * share / (1 - share)
        if count:
            large_effects, large_values = acting(large, count)
            effects, genetic = effects + np.sqrt(part) * large_effects, genetic + np.sqrt(part) * large_values
        causal = np.where(structural, min(count / large.size, 0.999), ACTING / small.size)
        variance = np.where(structural, part / max(count, 1), SMALL / ACTING) / spread
        found.append(Study(
            codes, genotypes, records, covariates, TRAINING, (genetic + noise)[:, None], genetic[:, None], None, causal, variance, spread, NOISE, effects[None],
        ))
    return found, structural


def correlations(study: Study, row: int, others: np.ndarray, people: slice) -> np.ndarray:
    """The correlation of record ``row`` with each of the ``others`` in these people; 0 with one that doesn't vary there."""
    values = study.genotypes[np.append(others, row)][:, people].astype(np.float64)
    values -= values.mean(axis=1, keepdims=True)
    lengths = np.linalg.norm(values, axis=1)
    return np.divide(values[:-1] @ values[-1], lengths[:-1] * lengths[-1], out=np.zeros(others.size), where=lengths[:-1] * lengths[-1] > 0)


def together_r2(study: Study, row: int, others: np.ndarray) -> float:
    """How well all ``others`` together tell record ``row``: the r2 of a regression learned in the training people, in those held out."""
    values = study.genotypes[np.append(others, row)].astype(np.float64)
    values -= values[:, :TRAINING].mean(axis=1, keepdims=True)
    weights = np.linalg.lstsq(values[:-1, :TRAINING].T, values[-1, :TRAINING], rcond=1e-6)[0]
    left = values[-1, TRAINING:] - weights @ values[:-1, TRAINING:]
    return float(1 - np.mean(left**2) / np.mean(values[-1, TRAINING:] ** 2)) if values[-1, TRAINING:].any() else 0.0


def pieces(study: Study, common: np.ndarray) -> float:
    """How many independent records the ``common`` ones amount to: their number squared over the sum of r2 over all pairs, less what chance adds."""
    values = study.genotypes[common][:, :TRAINING].astype(np.float32)
    values -= values.mean(axis=1, keepdims=True)
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    r2 = np.square(values @ values.T, dtype=np.float64)
    return float(common.sum() ** 2 / (r2 - (1 - r2) / (TRAINING - 2)).sum())


def truth(number: int, folder: Path, svs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """A study's traits with their exact prior; what acts in them, the small variants once as they are the same in all; and every SV's correlation
    with each other record within ``REACH``. A ``record`` is its place among those of the study."""
    panel = panel_people.Panel(folder)
    studies, structural = simulate(panel, svs, number)
    first, (frequency_bin, carried) = studies[0], CELLS[number // SETS]
    training, held_out = slice(0, TRAINING), slice(TRAINING, None)
    position = first.records["position"]
    minor, spreads = np.minimum(first.records["frequency"], 1 - first.records["frequency"]), [first.genotypes[:, people].var(axis=1) for people in (training, held_out)]
    links, told = [], {}
    for row in np.flatnonzero(structural):
        near = np.flatnonzero(~structural & (np.abs(position - position[row]) <= REACH))
        found = [correlations(first, row, near, people) for people in (training, held_out)]
        links.append(pd.DataFrame({"study": number, "sv": row, "small": near, "training": found[0], "held_out": found[1]}))
        told[row] = float(np.max(found[0] ** 2, initial=0.0)), together_r2(first, row, near)
    common = minor >= 0.01
    independent = pieces(first, common)
    listed, acting = [], []
    for place, (study, (share, times, _count)) in enumerate(zip(studies, traits())):
        of_svs = np.flatnonzero((study.effects[0] != 0) & structural)
        listed.append({
            "study": number, "trait": place, "frequency_bin": frequency_bin, "carried": carried, "set": number % SETS, "share": share, "times": times, "acting_svs": of_svs.size, "svs": int(structural.sum()),
            "records": structural.size, "pieces": independent, "acting_a_piece": np.count_nonzero((study.effects[0] != 0) & common) / independent, "noise": study.noise, "genetic_training": float(study.genetic[training].var()), "genetic_held_out": float(study.genetic[held_out].var()),
            "sv_chance": float(study.causal[structural].max()), "sv_explains": float((study.variance * study.spread)[structural].max()),
            "small_chance": float(study.causal[~structural].max()), "small_explains": float((study.variance * study.spread)[~structural].max()),
        })
        for kind, rows in (("SV", of_svs), *([("small", np.flatnonzero((study.effects[0] != 0) & ~structural))] if place == 0 else [])):
            table = pd.DataFrame({
                "study": number, "trait": place, "kind": kind, "record": rows, "position": position[rows], "frequency": minor[rows],
                "explains_training": study.effects[0][rows] ** 2 * spreads[0][rows], "explains_held_out": study.effects[0][rows] ** 2 * spreads[1][rows],
            })
            acting.append(table.assign(best_r2=[told[row][0] for row in rows], neighbours_r2=[told[row][1] for row in rows]) if kind == "SV" else table)
    return pd.DataFrame(listed), pd.concat(acting), pd.concat(links)


def best_scores(studies: Sequence[Study], structural: np.ndarray, threads: int) -> dict[str, list[dict]]:
    """The exact posterior's score of each trait, with the SVs and without them. Without them their part of the trait is noise."""
    first = studies[0]
    dosages = first.codes.astype(np.float32) / CODES_PER_ALLELE
    dosages -= dosages[:, :TRAINING].mean(axis=1, keepdims=True)
    basis = np.linalg.qr(np.column_stack([np.ones(TRAINING), first.covariates[:TRAINING]]))[0].astype(np.float32)
    design = dosages[:, :TRAINING] - (dosages[:, :TRAINING] @ basis) @ basis.T
    gram = design @ design.T
    given = {}
    for name, kept in (("best", np.arange(structural.size)), ("best_without", np.flatnonzero(~structural))):
        part = gram[np.ix_(kept, kept)].copy()
        given[name] = kept, design[kept], part, linked(part)

    def chain(name: str, place: int, times: int, seed: int) -> float | np.ndarray:
        study, (kept, own, part, near) = studies[place], given[name]
        noise = study.noise + (0.0 if name == "best" else float(np.sum((study.causal * study.variance * study.spread)[structural])))
        total = np.zeros(kept.size)
        for _effects in best_score.walk(own, basis, study.traits[:TRAINING, 0], part, noise, study.causal[kept], study.variance[kept], near, times * best_score.BURN, times * best_score.SWEEPS, seed, total):
            pass
        return (total / (times * best_score.SWEEPS)).astype(np.float32) @ dosages[kept, study.held]

    def one(job: tuple[str, int]) -> dict:
        (name, place), started = job, time.perf_counter()
        for times in SAMPLED:
            scores = [chain(name, place, times, seed) for seed in range(best_score.CHAINS)]
            apart = float(np.ptp([judged(studies[place], 0, score)["r2"] for score in scores]))
            if apart <= APART:
                break
        return judged(studies[place], 0, np.mean(scores, axis=0)) | {"apart": apart, "sweeps": times * best_score.SWEEPS, "seconds": time.perf_counter() - started}

    jobs = list(product(given, range(len(studies))))
    with ThreadPoolExecutor(threads) as pool:
        rows = list(pool.map(one, jobs))
    return {name: [row for (kind, _place), row in zip(jobs, rows) if kind == name] for name in given}


def fitted(number: int, folder: Path, svs: pd.DataFrame, methods: Sequence[str], threads: int, limit: int) -> dict[str, object]:
    """One study's line: every trait's scores, and why a method has none."""
    started = time.perf_counter()
    studies, structural = simulate(panel_people.Panel(folder), svs, number)
    first = studies[0]
    together = dataclasses.replace(first, traits=np.column_stack([study.traits for study in studies]), genetic=np.column_stack([study.genetic for study in studies]),
                                           effects=np.concatenate([study.effects for study in studies]), likely={})
    row: dict[str, object] = {"study": number, "cell": CELLS[number // SETS], "set": number % SETS, "traits": traits(), "records": structural.size, "svs": int(structural.sum()),
                              "seconds_to_simulate": time.perf_counter() - started, "failed": {}}
    ways = {"best": lambda: best_scores(studies, structural, threads), "package": lambda: {"package": drivers.package(together, False)}, "without_svs": lambda: {"without_svs": drivers.package(together, True)}}
    for name in methods:
        began = time.perf_counter()
        try:
            with drivers.at_most(limit):
                row |= ways[name]()
        except (Exception, drivers.Stopped) as error:  # a fit that fails is a result
            row["failed"][name] = {"why": f"{type(error).__name__}: {error}"[:300], "where": traceback.format_exc().splitlines()[-3:-1], "log": getattr(error, "__notes__", []), "seconds": time.perf_counter() - began}
    return row


SCORES = {"package": ("package", "without_svs"), "best": ("best", "best_without")}
"""What makes a score: its name in a study's line with the SVs, and without them."""
CELL = ["score", "frequency_bin", "carried", "share", "times"]
CONTEST = ("simple", "neighbour")
"""Only these two rules compete, and the first stays if the second isn't clearly better. Every other prediction is judged on its own."""
CLOSE, UNDECIDED, NOTHING = 0.05, 0.15, 0.002
"""A gain per share this close to its prediction is right, one with two standard errors above the second says nothing, and SVs that do nothing may cost this much r2."""


def read(lines: Path) -> dict[str, pd.DataFrame]:
    """``fits.tsv``, one row for each trait and score, and ``times.tsv``, one for each study's joint fit."""
    scored, timed = [], []
    for line in map(json.loads, lines.read_text().splitlines()):
        frequency_bin, carried = line["cell"]
        about = {"study": line["study"], "set": line["set"], "frequency_bin": frequency_bin, "carried": carried}
        for score, names in SCORES.items():
            for name, variants in zip(names, ("all", "without SVs")):
                failed = line["failed"].get(name.removesuffix("_without"), {}).get("why", "")
                entries = line.get(name, [{}] * len(line["traits"]))
                for trait, ((share, times, acting), entry) in enumerate(zip(line["traits"], entries)):
                    scored.append(about | {
                        "trait": trait, "share": share, "times": times, "acting_svs": acting, "svs": line["svs"], "people": TRAINING, "records": line["records"], "variants": variants,
                        "score": score, **{key: entry.get(key) for key in ("r2", "slope")},
                        "converged": entry.get("converged", "failed" if failed else ""), "open_stages": entry.get("open_stages"), "never_tried": entry.get("never_tried"), "apart": entry.get("apart"), "commit": line["commit"] if score == "package" else "", "note": failed,
                    })
                if score == "package":
                    timed.append(about | {"variants": variants, "traits": len(line["traits"]), "seconds": entries[0].get("seconds"), "peak_gb": entries[0].get("peak_gb"), "cores": line["cores"],
                                          "python": line["python"], "processor": line["processor"], "commit": line["commit"], "note": failed} | (entries[0].get("log") or {}))
    return {"fits.tsv": pd.DataFrame(scored).sort_values(["study", "trait", "score", "variants"]), "times.tsv": pd.DataFrame(timed).sort_values(["study", "variants"])}


def verdict(measured: float, error: float, predicted: float) -> str:
    if np.isnan(error) or 2 * error > UNDECIDED:
        return "not decided"
    return "right" if abs(measured - predicted) <= max(CLOSE, 2 * error) else "wrong"


def compared(both: pd.DataFrame) -> pd.DataFrame:
    """The gain of SV-PGS beside that of the exact posterior, only from traits that have all four scores: means over studies, each a set of people."""
    same = both[both.groupby(["study", "trait"])["score"].transform("size") == len(SCORES)]
    rows = []
    for by in (["share"], ["carried"], ["times"], ["frequency_bin", "carried"], ["carried", "times"], ["carried", "share"], ["share", "times"], ["carried", "share", "times"]):
        for key, members in same[(same["share"] > 0) | (by == ["share"])].groupby(by):
            row = dict.fromkeys(CELL[1:], "all") | dict(zip(by, key)) | {"studies": members["study"].nunique()}
            for score, own in members.assign(per_share=members["gain"] / members["share"].replace(0, np.nan)).groupby("score"):
                each = own.groupby("study")[["r2_without", "r2_with", "gain", "per_share"]].mean()
                row |= {f"{score}_{name}": value for name, value in each.mean().items()} | {f"{score}_{name}_se": each[name].std(ddof=1) / np.sqrt(len(each)) for name in ("gain", "per_share")}
            rows.append(row)
    return pd.DataFrame(rows)


def tables(folder: Path) -> dict[str, str]:
    """``summary.tsv``: each cell's gain per share with its error over the sets of people, and what each rule said. ``rules.tsv``: how often a rule
    was right, and the second rule's squared error less the first one's over all traits, with an error over the studies, each a set of people.
    ``gains.tsv``: SV-PGS beside the exact posterior."""
    if not (folder / "fits.tsv").exists():
        return {}
    fits = pd.read_csv(folder / "fits.tsv", sep="\t").query("acting_svs <= svs")  # one that wants more SVs than its cell has got another prior than its effects
    predicted = pd.read_csv(folder / "predicted.tsv", sep="\t").pivot(index=["score", "study", "trait"], columns="rule", values="gain")
    r2 = fits.pivot(index=[*CELL, "study", "trait"], columns="variants", values="r2").rename(columns={"all": "r2_with", "without SVs": "r2_without"})
    both = r2.dropna().assign(gain=lambda rows: rows["r2_with"] - rows["r2_without"]).reset_index().join(predicted, on=["score", "study", "trait"])
    rows = []
    for key, members in both.groupby(CELL):
        about, sets = dict(zip(CELL, key)), len(members)
        fitted_here = fits[(fits[CELL] == list(key)).all(axis=1)]
        unit = about["share"] or 1.0
        per_share = members["gain"] / unit
        row = about | {"sets": sets, "left_out": fitted_here["study"].nunique() - sets, "unconverged": int((fitted_here["converged"] == "no").sum())} | members[["r2_without", "r2_with", "gain"]].mean().to_dict()
        row |= {"per_share": per_share.mean() if about["share"] else np.nan, "se": per_share.std(ddof=1) / np.sqrt(sets)}
        for rule in predicted.columns[members[predicted.columns].notna().all()]:
            said = members[rule].mean() / unit
            row |= {rule: said, f"{rule} is": verdict(row["per_share"], row["se"], said) if about["share"] else "right" if abs(row["gain"]) <= NOTHING else "wrong"}
        rows.append(row)
    summary, judged = pd.DataFrame(rows), []
    for score, members in both[both["share"] > 0].groupby("score"):
        cells = summary[(summary["score"] == score) & (summary["share"] > 0)]
        errors = {rule: ((members["gain"] - members[rule]) / members["share"]) ** 2 for rule in predicted.columns}
        for rule, error in errors.items():
            if error.isna().any():
                continue
            verdicts = cells[f"{rule} is"].value_counts()
            row = {"score": score, "rule": rule, "right": verdicts.get("right", 0), "wrong": verdicts.get("wrong", 0), "not_decided": verdicts.get("not decided", 0), "squared_error": error.mean()}
            if rule == CONTEST[1]:
                more = (error - errors[CONTEST[0]]).groupby(members["study"]).mean()
                row |= {f"more_than_{CONTEST[0]}": more.mean(), "se": more.std(ddof=1) / np.sqrt(more.size)}
            judged.append(row)
    return {name: table.to_csv(sep="\t", index=False, float_format="%.4g") for name, table in (("summary.tsv", summary), ("rules.tsv", pd.DataFrame(judged)), ("gains.tsv", compared(both)))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("places", "truth", "fit", "read"))
    parser.add_argument("source", type=Path, help="the panel's folder, or the lines that ``fit`` wrote")
    parser.add_argument("--places", type=Path)
    parser.add_argument("--studies", type=int, nargs=2, metavar=("FIRST", "END"))
    parser.add_argument("--methods", nargs="+", default=["best", "package", "without_svs"])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--limit", type=int, default=3_600, help="seconds after which one method's fits of a study are stopped")
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.step == "places":
        table = places(arguments.source)
        table.to_csv(arguments.out, sep="\t", index=False, float_format="%.4g")
        print(table.groupby(["frequency_bin", "carried"]).size().to_string())
        return
    if arguments.step == "read":
        for name, table in read(arguments.source).items():
            table.to_csv(arguments.out / name, sep="\t", index=False, float_format="%.5g")
        return
    svs, numbers = pd.read_csv(arguments.places, sep="\t"), range(*arguments.studies)
    drivers.MEMORY = MEMORY
    if arguments.step == "truth":
        with ProcessPoolExecutor(arguments.threads) as pool:
            tables = zip(*pool.map(partial(truth, folder=arguments.source, svs=svs), numbers))
        arguments.out.mkdir(parents=True, exist_ok=True)
        for name, parts in zip(("traits.tsv", "acting.tsv", "links.tsv.gz"), tables):
            pd.concat(parts).to_csv(arguments.out / name, sep="\t", index=False, float_format="%.4g")
        return
    for number in numbers:
        row = fitted(number, arguments.source, svs, arguments.methods, arguments.threads, arguments.limit)
        with arguments.out.open("a") as handle:
            handle.write(json.dumps(row | {"cores": arguments.threads} | provenance()) + "\n")
        print(number, "failed:", row["failed"], *[f"{name}: {np.mean([entry['seconds'] for entry in row[name]]):.0f} s" for name in ("best", "package", "without_svs") if name in row], flush=True)


if __name__ == "__main__":
    main()
