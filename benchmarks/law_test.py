"""What a law of the effects is worth: one test for every way to learn the prior, on common traits whose true law is known.

    python -m benchmarks.law_test cohort SOURCE COHORT [--people N --records M]    traits and true laws on a cohort of ``simulate.py``; again: the new ones;
                                                                                   --kinds KIND... --draws FIRST STOP: only these
    python -m benchmarks.law_test products COHORT                                  what every test shares; once more after new traits
    python -m benchmarks.law_test learn COHORT STORE TRAIT LAW.npz LABEL           the installed package's own fit of a yes/no trait, and its law
    python -m benchmarks.law_test test COHORT TABLE.tsv TRAIT=LAW.npz...           a row for each law
    python -m benchmarks.law_test table TABLE.tsv...
    python -m benchmarks.law_test compare NEW OLD TABLE.tsv...                     may the law labelled NEW replace OLD? Kind by kind, on the same draws

``test`` takes the law as given and nothing else from whoever learned it: the effects' posterior means under it come from a sampler that is exact but for
its chance error (``gibbs``), with the trait's true noise. So two laws differ in the law alone, not in the fit around it. What the learner's own
fit reaches stands beside it (``r2_fit``). A row holds, each beside the true law's:

- ``r2`` with the true genetic value of the people outside the fit, beyond the covariates, and that of each chain alone.
- ``lost``: the mean squared error of the score about the true genetic value, less that of no score, over the trait's variance. It is negative where
  a score helps. For a trait with nothing to find ``r2`` has no meaning and this is the damage.
- ``top``: the share of the effects' variance that the largest one in 100 of them hold, the law's shape in one number.
- ``explained``: the expected variance of the genetic value beyond the covariates, on the liability scale for a disease.
- ``frequency``: the power of the genotype's variance in an effect's expected variance per allele, and ``SV`` and every annotation: the factor in it.
  They are the least squares fit of its log on all of them together, over the records. A learner that states 95 % intervals has them in the law.

A law is an npz file. Record j, with the store's row number j, has with chance share[kind[j], k] an effect per allele from N(0, scale[j] variance[k]);
``share`` [kinds, parts], ``kind`` [records], ``variance`` [parts] and ``scale`` [records]. Every record may be a kind of its own. ``unit`` says what an
effect is counted in: "trait", "liability" or "log odds". Not required: ``label``, ``commit``, ``seconds``, ``converged``, ``r2_fit``, and ``names``,
``low`` and ``high``, the interval of each named factor ("frequency" for the power).

The traits (``TRAITS``). A record acts with probability p_j, its effect is then N(0, v_j), and p_j v_j is a product of factors: ``SV_FACTOR`` for a
structural variant (the median over 105 traits of Nguyen et al. 2026, a preprint), the genotype's variance to the power -.38 (Schoech et al. 2019), and
one for each annotation of ``USEFUL``. The square root of a factor raises p_j and the other root v_j; frequency is in v_j alone. The annotations of
``USELESS`` have no factor, though two of them go along with exons. One record in 100 acts on average, 1,000 in the 35 megabases of the full cohort.

That is more than in real traits. ``published``, ``faint`` and ``disease`` have the numbers of acting records found for a measured trait (11,800 in a
genome, 140 here) and a disease (5,300, so 65), a frequency power of -.5, and factors that raise p_j alone, because enrichment is mostly in how many
records act (O'Connor et al. 2019). ``faint`` also has the heritability of such a stretch when a genome's is .5; the other two are eight times as strong.
``sparse``, ``sparse5``, ``dense``, ``dense5`` and ``few`` are the realistic ones: that heritability, as many acting records as a measured trait, a
disease, the measured trait and the disease with the most (51,000 and 30,400 in a genome, 620 and 370 here), and a disease studied with few cases
(1,300, so 16), and factors that give the published enrichments against all records, 13 times the heritability in conserved places and 7.5 times in exons.
A prior made of published numbers fits these by construction, so each has three more kinds with other annotations: ``wide_``, where every trait has its
own enrichments, from 1 to 20 in exons and 1 to 30 in conserved places, even on the log scale (38 would be all of the heritability); ``none_``, where
nothing but frequency matters, structural variants neither; and ``against_``, where the published factor of one annotation is turned over, conserved
places in the even draws and exons in the odd ones.
The ``whole_`` kinds have the signal per record of a real genome, the others about twice that of a measured trait and more than four times that of a
disease: a heritability of .23 (measured) and .11 (diseases, on the liability scale) in 82 such stretches, the medians of Ge et al. 2017 times 1.3 for what
whole genomes add. They have the laws of ``sparse`` and ``dense``, and of ``sparse5`` and ``dense5`` with 5 and with 1 % cases. 82 draws are one genome.
``quantitative`` is the source's own trait with the law of ``simulate.causal_effects``. Its genetic value comes from the true alleles, not from the
dosages that every law here is about, so its row ``true`` is the law of the effects on the alleles, rescaled by one slope, and no ceiling: another law
can be better. It shows what imputation errors do and doesn't count when a version is judged. Draws from ``FINAL`` on are for the last comparison: ``cohort``
doesn't make them unless asked.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import resource
import subprocess
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import norm

from benchmarks import simulate
from benchmarks.gibbs import SWAP_CORRELATION, _sweeps, _tables
from benchmarks.judge import accuracy, beyond, score_beyond
from benchmarks.simulate import CODES_PER_ALLELE

SEED = 20261217
STRUCTURAL = 4
"""The first structural class of ``simulate.CLASSES``."""
SV_FACTOR = 9.0
USEFUL = {"in_exon": 7.0, "conserved": 13.0, "activity": 2.0}
"""The factor of a record that has it; of ``activity``, a number, the factor per standard deviation."""
USELESS = ("in_gene", "log_tss_distance", "noise_smooth", "noise_normal", "noise_common", "noise_rare")
CONSERVED, COMMON, RARE = 0.026, 0.2, 0.01
"""The share of records that have each of the drawn yes/no annotations."""
REACH = 50_000
"""The distance in base pairs over which a smooth annotation's correlation falls to 1/e."""
ENRICHED = {"in_exon": 9.0, "conserved": 20.0, "activity": 2.0}
WIDEST = {"in_exon": 20.0, "conserved": 30.0}
"""The largest enrichment against all records in the ``wide_`` traits."""
DENSE, PUBLISHED, DISEASE = (1 / 100, 0.5, -0.38, USEFUL), (140 / 100_000, 1.0, -0.5, USEFUL), (65 / 100_000, 1.0, -0.5, USEFUL)
"""The mean chance to act, the share of a factor's logarithm that raises the chance (the rest is in the effect's variance), the frequency power, and
the annotations' factors."""
TRAITS = {
    "measured": (0.05, None, DENSE), "weak": (0.01, None, DENSE), "cases5": (0.05, 0.05, DENSE), "cases1": (0.05, 0.01, DENSE), "nothing": (0.0, None, DENSE),
    "nothing5": (0.0, 0.05, DENSE), "published": (0.05, None, PUBLISHED), "faint": (0.006, None, PUBLISHED), "disease": (0.05, 0.05, DISEASE),
} | {
    annotations + kind: (0.006, cases, (acting / 100_000, 1.0, -0.5, annotations or ENRICHED))
    for annotations in ("", "wide_", "none_", "against_") for kind, cases, acting in (("sparse", None, 140), ("sparse5", 0.05, 65), ("dense", None, 620), ("dense5", 0.05, 370), ("few", 0.01, 16))
} | {
    f"whole_{kind}": (heritability / 82, cases, (acting / 100_000, 1.0, -0.5, ENRICHED))
    for kind, heritability, cases, acting in (("sparse", 0.23, None, 140), ("dense", 0.23, None, 620), ("sparse5", 0.11, 0.05, 65), ("dense5", 0.11, 0.05, 370), ("sparse1", 0.11, 0.01, 65), ("dense1", 0.11, 0.01, 370))
}
"""Expected heritability beyond the covariates (on the liability scale for a disease), the share of cases, and the law's form. New ones go to the end: a
trait's draws depend on its place."""
DRAWS, FINAL = 8, 100
NOT_BELOW, NOT_BELOW_RARE = 0.005, 0.002
"""How far below the old r2 a new law's may be, and with 1 % cases."""
NAMES = ("frequency", "SV", *USEFUL, *USELESS)
ROUNDING = 1e-5
"""The share of a record's own sum of squares that single precision can't tell from zero."""
NEGLIGIBLE = 1e-10
"""The variance of a part without effects, over the squared standard error of the record's own effect."""
SWEEPS, CHAINS = 1_000, 2
COLUMNS = ("trait", "law", "commit", "people", "records", "r2", "chains", "lost", "r2_fit", "top", "explained", *NAMES, "converged", "seconds", "seconds_test", "tested_at")


def pieces(count: int, size: int = 512) -> Iterator[slice]:
    return (slice(start, min(start + size, count)) for start in range(0, count, size))


def commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


# ---------------------------------------------------------------- the traits


def smooth(chromosome: np.ndarray, position: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A stationary normal process along each chromosome."""
    same = np.diff(chromosome, prepend=chromosome[0]) == 0
    kept, fresh = np.where(same, np.exp(-np.diff(position, prepend=position[0]) * same / REACH), 0.0), rng.standard_normal(position.size)
    values = fresh.copy()
    for j in range(1, position.size):
        values[j] = kept[j] * values[j - 1] + np.sqrt(1.0 - kept[j] ** 2) * fresh[j]
    return values


def annotated(records: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
    count, place = records["kind"].size, (records["chromosome"], records["position"])
    drawn = {"conserved": rng.random(count) < CONSERVED, "activity": smooth(*place, rng), "noise_smooth": smooth(*place, rng), "noise_normal": rng.standard_normal(count),
             "noise_common": rng.random(count) < COMMON, "noise_rare": rng.random(count) < RARE}
    return {**records, **drawn, "annotation_names": np.array([*USEFUL, *USELESS])}


def spreads(codes: np.ndarray, covariates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each record's variance per allele over the people, and what the covariates leave of it."""
    root = np.linalg.qr(np.column_stack([np.ones(len(covariates)), covariates]))[0].astype(np.float32)
    plain, left = [], []
    for piece in pieces(len(codes)):
        values = codes[piece].astype(np.float32) / CODES_PER_ALLELE
        values -= values.mean(axis=1, keepdims=True)
        square = np.square(values).sum(axis=1, dtype=np.float64)
        plain.append(square / values.shape[1])
        left.append(np.maximum(square - np.square(values @ root).sum(axis=1, dtype=np.float64), 0.0) / values.shape[1])
    return np.concatenate(plain), np.concatenate(left)


def own_factors(annotations: str, records: dict[str, np.ndarray], index: int, seed: int) -> dict[str, float]:
    """The factors of one trait of a kind whose traits have their own."""
    if annotations == "none_":
        return {"SV": 1.0}
    if annotations == "against_":
        turned = "in_exon" if seed % 2 else "conserved"
        return ENRICHED | {turned: 1.0 / ENRICHED[turned]}
    rng, factors = np.random.default_rng([SEED, 2, index, seed]), dict(ENRICHED)
    for name, widest in WIDEST.items():
        share = float(np.mean(records[name] > 0))
        enrichment = min(widest ** rng.random(), 0.9 / share)
        factors[name] = enrichment * (1.0 - share) / (1.0 - enrichment * share)
    return factors


def true_parts(records: dict[str, np.ndarray], spread: np.ndarray, form: tuple[float, float, float, dict[str, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every record's chance to act, and its effect's variance if it does as a size times a function of frequency, before the trait's scale. Where the
    chance would pass 1, the size takes the rest of the factor."""
    acting, share, power, strengths = form
    factor = np.where(records["kind"] >= STRUCTURAL, strengths.get("SV", SV_FACTOR), 1.0)
    for name in (name for name in strengths if name != "SV"):
        factor = factor * strengths[name] ** records[name].astype(np.float64)
    chance = np.minimum(factor**share * (acting / np.mean(factor**share)), 1.0)
    return chance, factor / chance, np.maximum(spread, 1e-12) ** power


def simplified(records: dict[str, np.ndarray], parts: tuple[np.ndarray, np.ndarray, np.ndarray], known: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The same law to someone who doesn't know the annotations ("no annotation"), nor structural variants and frequency either ("one law")."""
    chance, size, by_frequency = (part.copy() for part in parts)
    structural = records["kind"] >= STRUCTURAL
    groups = [structural, ~structural]
    if known == "one law":
        size, by_frequency, groups = size * by_frequency, np.ones(chance.size), [np.ones(chance.size, dtype=bool)]
    for group in groups:
        mean = (chance[group] * size[group]).sum() / chance[group].sum()
        chance[group], size[group] = chance[group].mean(), mean
    return chance, size, by_frequency


def write_law(path: Path, share: np.ndarray, kind: np.ndarray, variance: np.ndarray, scale: np.ndarray, unit: str, **notes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, share=share, kind=kind, variance=variance, scale=scale, unit=np.array(unit), **{name: np.array(value) for name, value in notes.items()})


def acting_law(path: Path, chance: np.ndarray, variance: np.ndarray, unit: str, label: str) -> None:
    """A law in which a record has either no effect or one from its own normal distribution."""
    write_law(path, np.column_stack([1.0 - chance, chance]), np.arange(chance.size), np.array([0.0, 1.0]), variance, unit, label=label, commit="true")


def drawn(kind: str, seed: int, records: dict[str, np.ndarray], spread: np.ndarray, left: np.ndarray) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray, np.random.Generator]:
    """A trait's laws by label, each record's chance to act and its effect's variance per allele if it does; the effects per allele that the true one gave; and what draws the rest of the trait."""
    index, (heritability, _cases, form) = list(TRAITS).index(kind), TRAITS[kind]
    rng = np.random.default_rng([SEED, 1, index, seed])
    parts = true_parts(records, spread, (*form[:3], own_factors(form[3], records, index, seed) if isinstance(form[3], str) else form[3]))
    laws = {}
    for label, (chance, size, by_frequency) in {"true": parts, "no annotation": simplified(records, parts, "no annotation"), "one law": simplified(records, parts, "one law")}.items():
        variance = size * by_frequency
        laws[label] = chance, variance * (heritability / float(chance @ (variance * left)))
    chance, variance = laws["true"]
    return laws, np.where(rng.random(chance.size) < chance, 1.0, 0.0) * rng.standard_normal(chance.size) * np.sqrt(variance), rng


def cohort(source: Path, out: Path, people: int | None, count: int | None, kinds: list[str], draws: range) -> None:
    own, traits = dict(np.load(source / "traits.npz")), {}
    if (out / "traits.npz").exists():
        records, crowd, given, traits = (dict(np.load(out / f"{name}.npz")) for name in ("records", "people", "spreads", "traits"))
        codes, spread, left = np.load(out / "codes.npy", mmap_mode="r"), given["spread"], given["left"]
    else:
        records, crowd = (dict(np.load(source / f"{name}.npz")) for name in ("records", "people"))
        codes, total, everyone = np.load(source / "codes.npy", mmap_mode="r"), records["kind"].size, crowd["training"].size
        out.mkdir(parents=True)
        if people or count:
            kept = np.sort(np.concatenate([np.flatnonzero(crowd["training"])[:people], np.flatnonzero(~crowd["training"])]))
            codes = np.take(np.asarray(codes[:count]), kept, axis=1)
            np.save(out / "codes.npy", codes)
            records = {name: values[:count] if values.shape[:1] == (total,) else values for name, values in records.items()}
            crowd = {name: values[kept] if values.shape[:1] == (everyone,) else values for name, values in crowd.items()}
        else:
            (out / "codes.npy").symlink_to((source / "codes.npy").resolve())
        records = annotated(records, np.random.default_rng([SEED, 0]))
        spread, left = spreads(codes, crowd["covariates"])
        np.savez(out / "records.npz", **records)
        np.savez(out / "people.npz", **crowd)
        np.savez(out / "spreads.npz", spread=spread, left=left)

    def genetic_of(effects: np.ndarray) -> np.ndarray:
        acting, value = np.flatnonzero(effects), np.zeros(codes.shape[1])
        for piece in pieces(acting.size):
            value += effects[acting[piece]] @ (codes[acting[piece]].astype(np.float32) / CODES_PER_ALLELE)
        return value - value.mean()

    for kind in kinds:
        heritability, cases, _form = TRAITS[kind]
        for seed in draws:
            name = f"{kind}_{seed}"
            if name in traits:
                continue
            laws, effects, rng = drawn(kind, seed, records, spread, left)
            for label, (chance, variance) in laws.items():
                acting_law(out / "laws" / f"{name}.{label.replace(' ', '_')}.npz", chance, variance, "trait" if cases is None else "liability", label)
            chance, variance = laws["true"]
            expected = chance * variance * left
            enriched = {mark: round(float(expected[records[mark] > 0].sum() / expected.sum() / np.mean(records[mark] > 0)), 2) if heritability else 0.0 for mark in ("in_exon", "conserved")}
            genetic = genetic_of(effects)
            values = genetic + 0.2 * crowd["covariates"][:, 0] + 0.2 * (crowd["covariates"][:, 1] - 0.5) + np.sqrt(1.0 - heritability) * rng.standard_normal(genetic.size)
            traits |= {name: values if cases is None else simulate.with_cases(values, cases), f"genetic_{name}": genetic,
                       f"slope_{name}": 1.0 if cases is None else norm.pdf(norm.isf(cases)) / values.std()}
            print("TRAIT", name, json.dumps({"acting": int(np.count_nonzero(effects)), "variance beyond the covariates": float(beyond(crowd["covariates"], genetic).var()), "enrichment": enriched}), flush=True)
    if records["kind"].size == len(np.load(source / "codes.npy", mmap_mode="r")) and "quantitative" not in traits:
        # The source's own trait. Its genetic value is that of the genotypes, and has the slope ``scale`` on the calibrated dosages' one.
        weight, effects = simulate.causal_weight(records["kind"], records["in_exon"]), records["effect"]
        raw, frequency = genetic_of(effects), records["frequency"]
        scale = float(raw @ own["genetic"] / (raw @ raw))
        chance = np.minimum(1.0, np.count_nonzero(effects) * weight / weight.sum())
        variance = scale**2 * np.square(simulate.EFFECT_SCALE[records["kind"]]) * (2.0 * frequency * (1.0 - frequency)) ** simulate.FREQUENCY_POWER
        acting_law(out / "laws" / "quantitative.true.npz", chance, variance, "trait", "true")
        traits |= {"quantitative": own["quantitative"], "genetic_quantitative": own["genetic"], "slope_quantitative": 1.0}
    np.savez(out / "unfinished.npz", **traits)
    os.replace(out / "unfinished.npz", out / "traits.npz")


# ---------------------------------------------------------------- the shared products


def shared(folder: Path) -> None:
    """``gram.npy`` [records, records] over the training people beyond the covariates, unless it is there, and each trait's products with the records."""
    people, traits, began = np.load(folder / "people.npz"), np.load(folder / "traits.npz"), time.perf_counter()
    training = np.flatnonzero(people["training"])
    names = [name for name in traits.files if not name.startswith(("genetic_", "slope_"))]
    codes = np.take(np.load(folder / "codes.npy", mmap_mode="r"), training, axis=1)
    root = np.linalg.qr(np.column_stack([np.ones(training.size), people["covariates"][training]]))[0]
    values = np.column_stack([traits[name][training] for name in names]).astype(np.float64)
    # Whole numbers near zero, so that single precision loses little; the covariates take the shift off again.
    shift = np.rint(np.concatenate([codes[piece].mean(axis=1) for piece in pieces(len(codes))])).astype(np.float32)[:, None]
    share, scores, own = [], [], []
    for piece in pieces(len(codes)):
        part = codes[piece].astype(np.float64) - shift[piece]
        share.append(part @ root)
        scores.append(part @ values)
        own.append(np.square(part).sum(axis=1))
    share, own = np.concatenate(share), np.concatenate(own)
    scores = np.concatenate(scores) - share @ (root.T @ values)
    before = np.load(folder / "gram.npy", mmap_mode="r") if (folder / "gram.npy").exists() else None
    gram, large = np.empty((len(codes), len(codes)), dtype=np.float32) if before is None else before, list(pieces(len(codes), 8192))
    for index, rows in enumerate(large if before is None else ()):
        left = codes[rows].astype(np.float32) - shift[rows]
        for columns in large[index:]:
            block = left @ (codes[columns].astype(np.float32) - shift[columns]).T - share[rows] @ share[columns].T
            gram[rows, columns] = block
            gram[columns, rows] = block.T
        print(f"products of {rows.stop} records", flush=True)
    constant = np.diag(gram) <= ROUNDING * own
    scores[constant] = 0.0
    if before is None:
        gram[constant] = gram[:, constant] = 0.0
        np.save(folder / "unfinished.npy", gram)
        os.replace(folder / "unfinished.npy", folder / "gram.npy")
    np.savez(folder / "unfinished.npz", **{name: scores[:, index] for index, name in enumerate(names)})
    os.replace(folder / "unfinished.npz", folder / "scores.npz")
    print(f"products of {len(gram)} records and {training.size} people in {time.perf_counter() - began:.0f} s; most memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} GB", flush=True)


def partners_of(gram: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The records each one may swap its effect with, and where each list begins (``gibbs``)."""
    root = np.sqrt(np.diag(gram))
    lists = [np.flatnonzero((np.abs(row) > SWAP_CORRELATION * root[j] * root) & (np.arange(root.size) != j)) for j, row in enumerate(gram)]
    return np.concatenate(lists), np.cumsum([0, *map(len, lists)])


# ---------------------------------------------------------------- a law


class Law:
    """A law's file, with the effects counted in the trait's own unit, 0 and 1 for a disease."""

    def __init__(self, path: Path, cases: float | None, slope: float) -> None:
        kept = dict(np.load(path))
        self.share, self.kind = np.asarray(kept.pop("share"), dtype=np.float64), np.asarray(kept.pop("kind"), dtype=np.int64)
        self.variance, self.scale, unit = np.asarray(kept.pop("variance"), dtype=np.float64), np.asarray(kept.pop("scale"), dtype=np.float64), str(kept.pop("unit"))
        if not np.allclose(self.share.sum(axis=1), 1.0, atol=1e-6) or self.share.min() < 0.0 or self.variance.min() < 0.0 or self.scale.min() < 0.0:
            raise ValueError(f"{path}: every kind's shares have to add up to 1, and no share, variance or scale may be negative")
        self.scale = self.scale * {"trait": 1.0, "liability": slope, "log odds": 1.0 if cases is None else cases * (1.0 - cases)}[unit] ** 2
        self.notes = {name: value.item() if value.ndim == 0 else value for name, value in kept.items()}

    @property
    def expected(self) -> np.ndarray:
        """Each effect's expected square."""
        return (self.share @ self.variance)[self.kind] * self.scale


def described(law: Law, records: dict[str, np.ndarray], spread: np.ndarray, left: np.ndarray, slope: float) -> dict[str, float]:
    expected = law.expected
    if not expected.any():
        return {"explained": 0.0}
    rng, bounds, top = np.random.default_rng(SEED), np.cumsum(law.share, axis=1), []
    for _draw in range(20):
        part = np.minimum((bounds[law.kind] < rng.random(expected.size)[:, None]).sum(axis=1), law.variance.size - 1)
        parts = np.square(rng.standard_normal(expected.size)) * law.scale * law.variance[part] * left
        top.append(np.sort(parts)[-max(1, parts.size // 100) :].sum() / parts.sum())
    there = np.flatnonzero((expected > 0.0) & (left > 0.0))
    columns = np.column_stack([np.ones(there.size), np.log(spread[there]), records["kind"][there] >= STRUCTURAL, *(records[name][there].astype(np.float64) for name in NAMES[2:])])
    numbers = np.linalg.lstsq(columns, np.log(expected[there]), rcond=None)[0][1:]
    return {"top": float(np.mean(top)), "explained": float(expected @ left) / slope**2, "frequency": float(numbers[0]), **dict(zip(NAMES[1:], np.exp(numbers[1:]).tolist(), strict=True))}


def posterior_mean(gram: np.ndarray, score: np.ndarray, noise: float, law: Law, partners: np.ndarray, bounds: np.ndarray, sweeps: int, seed: int) -> np.ndarray:
    """The effects' means per allele, each averaged as its exact mean given the others."""
    square = np.maximum(np.diag(gram).astype(np.float64), 1.0)
    variance = np.maximum(law.scale[:, None] * law.variance / CODES_PER_ALLELE**2, NEGLIGIBLE * noise / square[:, None])
    tables = _tables(gram, noise, np.log(np.maximum(law.share, 1e-300)), law.kind, variance)
    beta, seen, field, node = np.zeros(square.size), np.zeros(square.size), score.astype(np.float64), np.argmax(law.share, axis=1)[law.kind].astype(np.int64)
    totals, by_kind = np.zeros((square.size, 3)), np.zeros(law.share.shape)
    for count, start in ((sweeps // 4, seed), (sweeps, seed + 1)):
        totals[:] = 0.0
        _sweeps(gram, field, noise, *tables, law.kind, partners, bounds, beta, seen, node, count, start, totals, by_kind)
    return totals[:, 0] / sweeps * CODES_PER_ALLELE


class Trait:
    """One trait of the cohort, and how a score of it is judged."""

    def __init__(self, folder: Path, name: str) -> None:
        people, traits = np.load(folder / "people.npz"), np.load(folder / "traits.npz")
        self.training, covariates, self.values = people["training"], people["covariates"], traits[name]
        self.slope, self.cases = float(traits[f"slope_{name}"]), float(self.values.mean()) if np.isin(self.values, (0.0, 1.0)).all() else None
        genetic = self.slope * traits[f"genetic_{name}"]
        self.covariates, self.truth = covariates[~self.training], beyond(covariates[~self.training], genetic[~self.training])
        inside = covariates[self.training]
        self.variance = float(beyond(inside, self.values[self.training]).var())
        self.noise = float(beyond(inside, self.values[self.training]).var() - beyond(inside, genetic[self.training]).var())
        """What the genetic value leaves of the trait in the training people; the same for every law."""

    def judged(self, score: np.ndarray) -> tuple[float, float]:
        """``r2`` and ``lost`` of a score in the trait's own unit."""
        score = score_beyond(self.covariates, score)
        return accuracy(self.truth, score)[0], float(np.mean(np.square(self.truth - score)) - np.mean(np.square(self.truth))) / self.variance


def test(folder: Path, out: Path, asked: list[str], sweeps: int, chains: int, workers: int, kept: Path | None = None) -> None:
    """``kept``: an existing folder for each chain's posterior means per allele, [chains, records], one file for each trait and law."""
    pairs, done = [tuple(pair.split("=", 1)) for pair in asked], set()
    if out.exists():
        with open(out) as handle:
            done = {row["trait"] for row in csv.DictReader(handle, delimiter="\t") if row["law"] == "true"}
    pairs = [(name, str(folder / "laws" / f"{name}.true.npz")) for name in dict.fromkeys(name for name, _path in pairs) if name not in done] + [pair for pair in pairs if not pair[1].endswith(".true.npz")]
    records, given, scores = dict(np.load(folder / "records.npz")), np.load(folder / "spreads.npz"), np.load(folder / "scores.npz")
    traits = {name: Trait(folder, name) for name, _path in pairs}
    laws = [Law(Path(path), traits[name].cases, traits[name].slope) for name, path in pairs]
    began = time.perf_counter()
    gram = np.load(folder / "gram.npy")
    partners, bounds = partners_of(gram)
    held = np.take(np.load(folder / "codes.npy", mmap_mode="r"), np.flatnonzero(~np.load(folder / "people.npz")["training"]), axis=1).astype(np.float32) / CODES_PER_ALLELE
    print(f"read in {time.perf_counter() - began:.0f} s; {partners.size / len(gram):.0f} linked records each", flush=True)

    def one(task: tuple[int, int]) -> tuple[np.ndarray, float]:
        (index, chain), started = task, time.perf_counter()
        name, law = pairs[index][0], laws[index]
        if not law.expected.any():
            return np.zeros(len(gram)), 0.0
        return posterior_mean(gram, scores[name], traits[name].noise, law, partners, bounds, sweeps, 1_000 * index + 2 * chain), time.perf_counter() - started

    at = commit()
    with ThreadPoolExecutor(workers) as pool:
        found = pool.map(one, [(index, chain) for index in range(len(pairs)) for chain in range(chains)])
        for (name, _path), law in zip(pairs, laws, strict=True):
            means, seconds = zip(*(next(found) for _chain in range(chains)), strict=True)
            trait, notes = traits[name], law.notes
            alone = [trait.judged(mean.astype(np.float32) @ held)[0] for mean in means]
            r2, lost = trait.judged(np.mean(means, axis=0).astype(np.float32) @ held)
            if kept is not None:
                np.savez_compressed(kept / f"{name}.{re.sub(r'[^A-Za-z0-9]+', '_', str(notes.get('label', 'unnamed')))}.npz", means=np.array(means, dtype=np.float32), r2=r2, commit=str(notes.get("commit", "")))
            numbers = described(law, records, given["spread"], given["left"], trait.slope)
            shown = {key: f"{value:.4g}" for key, value in numbers.items()}
            for factor, low, high in zip(notes.get("names", ()), notes.get("low", ()), notes.get("high", ()), strict=True):
                shown[str(factor)] = f"{shown.get(str(factor), '')} [{low:.3g}, {high:.3g}]"
            row = {"trait": name, "law": notes.get("label", "unnamed"), "commit": notes.get("commit", ""), "people": int(trait.training.sum()), "records": len(gram), "r2": f"{r2:.5f}",
                   "chains": " ".join(f"{value:.5f}" for value in alone), "lost": f"{lost:.6f}", "r2_fit": notes.get("r2_fit", ""), **shown, "converged": notes.get("converged", ""),
                   "seconds": notes.get("seconds", ""), "seconds_test": f"{max(seconds):.0f}", "tested_at": at}
            fresh = not out.exists()
            with open(out, "a", newline="") as handle:
                writer = csv.DictWriter(handle, COLUMNS, delimiter="\t", lineterminator="\n", extrasaction="ignore")  # a cohort's own annotations stand in the printed row and in the law
                if fresh:
                    writer.writeheader()
                writer.writerow(row)
            print("ROW", json.dumps(row), flush=True)
    print(f"most memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} GB", flush=True)


# ---------------------------------------------------------------- the package's own law


def learn(folder: Path, store_folder: Path, name: str, out: Path, label: str) -> None:
    """The installed package's fit of one yes/no trait, as it is, and the law it ends with. A measured trait's fit learns a law from each of two starts: ``averages.learn_on_genotypes`` writes those."""
    from benchmarks import fitting
    from benchmarks.prior_study.arms import replaced
    from sv_pgs import stage2_wiring
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.scale_mixture import class_log_density, log_scale

    trait, covariates, kept = Trait(folder, name), np.load(folder / "people.npz")["covariates"], {}
    if trait.cases is None:
        raise SystemExit(f"{name} is a measured trait: benchmarks.averages.learn_on_genotypes writes the laws the package learns of it")
    load, score = stage2_wiring.load_statistics, stage2_wiring.scoring_models

    def loaded(place):
        statistics = load(place)
        kept.update(rows=np.array(statistics.active_rows, dtype=np.int64), deviations=np.array(statistics.scales) / CODES_PER_ALLELE)
        return statistics

    def scored(searched, *arguments, **options):
        kept["prior"] = searched.prior
        return score(searched, *arguments, **options)

    training, held = np.flatnonzero(trait.training), np.flatnonzero(~trait.training)
    design, values = np.column_stack([np.ones(training.size), covariates[training]]), trait.values[training][:, None]
    began = time.perf_counter()
    with (
        DosageStore.open(store_folder) as store, replaced(stage2_wiring, load_statistics=loaded, scoring_models=scored),
    ):
        fit = fitting.inside(store, training, design, values, seed=0)
    seconds, prior, hyperparameters = time.perf_counter() - began, kept["prior"], fit.hyperparameters[0]
    count = np.load(folder / "records.npz")["kind"].size
    if prior.class_index.size != kept["rows"].size:
        raise ValueError("the learned law has other records than the statistics")
    kind, scale = np.zeros(count, dtype=np.int64), np.zeros(count)
    kind[kept["rows"]] = prior.class_index
    scale[kept["rows"]] = np.exp(log_scale(prior, hyperparameters.coefficients)) / np.square(kept["deviations"])
    scoring, codes, predicted = fit.scoring[0], np.load(folder / "codes.npy", mmap_mode="r"), np.zeros(held.size)
    rows = np.asarray(scoring.store_rows)
    for piece in pieces(rows.size):
        predicted += (scoring.coefficients[piece] / scoring.signed_scales[piece]) @ (np.take(codes[rows[piece]], held, axis=1).astype(np.float64) - CODES_PER_ALLELE)
    r2, lost = trait.judged(predicted * trait.cases * (1.0 - trait.cases))
    share = np.exp(class_log_density(prior, hyperparameters.coefficients))
    certificate = fit.certificate
    write_law(out, share / share.sum(axis=1, keepdims=True), kind, np.exp(prior.log_variance_grid), scale, "log odds", label=label, commit=commit(),
              seconds=round(seconds), converged=bool(certificate.outer_criterion_met[0]), r2_fit=round(r2, 5), lost_fit=lost, untried=str(certificate.untried_weights[0]),
              open_weights=np.array([block.name for block, weight in zip(prior.smoothing_blocks, hyperparameters.log_smoothing, strict=True) if np.isfinite(weight)], dtype=str))
    print("LEARNED", json.dumps({"trait": name, "label": label, "seconds": round(seconds), "r2_fit": r2, "lost_fit": lost, "converged": bool(certificate.outer_criterion_met[0]),
                                 "never tried": str(certificate.untried_weights[0])}), flush=True)


def table(paths: list[Path]) -> None:
    rows = [row for path in paths for row in csv.DictReader(open(path), delimiter="\t")]
    for trait in dict.fromkeys(row["trait"] for row in rows):
        own = [row for row in rows if row["trait"] == trait]
        true = next((row for row in own if row["law"] == "true"), None)
        print(f"\n{trait}, {own[0]['people']} people x {own[0]['records']} records")
        for row in own:
            less = f"{float(row['r2']) - float(true['r2']):+.4f}" if true else "-"
            print(f"  {row['law'][:34]:34s} {row['commit']:9s} r2 {float(row['r2']):.4f} ({less} to the true law; chains {row['chains']}), own fit {row['r2_fit'] or '-'}, lost {float(row['lost']):+.5f},",
                  f"top {row['top'] or '-'}, explained {row['explained'] or '-'}, seconds {row['seconds'] or '-'}, converged {row['converged'] or '-'}")
            print("      " + ", ".join(f"{name} {row[name] or '-'}" for name in NAMES))


def verdict(differences: np.ndarray, cases: float | None) -> str:
    """May the new law replace the old one on a kind of trait, from its r2 less the old one's on the same draws?

    With few cases, or where one draw's difference scatters by more than ``NOT_BELOW``, the mean decides: over at least ``DRAWS`` draws, with an error of
    at most ``NOT_BELOW`` or a third of the mean, it may not be below the limit, nor below zero by more than two errors. Elsewhere every draw decides."""
    limit = NOT_BELOW_RARE if cases is not None and cases <= 0.01 else NOT_BELOW
    mean, scatter = float(differences.mean()), float(differences.std(ddof=1)) if differences.size > 1 else np.inf
    error = scatter / np.sqrt(differences.size)
    if cases is None and scatter <= NOT_BELOW:
        return "passed" if differences.min() >= -limit else "NOT PASSED"
    if differences.size < DRAWS or error > max(NOT_BELOW, abs(mean) / 3.0):
        return "UNDECIDED, more draws"
    return "passed" if mean >= -min(limit, 2.0 * error) else "NOT PASSED"


def compare(paths: list[Path], new: str, old: str) -> None:
    rows = {(row["law"], row["trait"]): row for path in paths for row in csv.DictReader(open(path), delimiter="\t")}
    traits = {law: {trait for label, trait in rows if label == law} for law in (new, old)}
    print("missing from one of the two, so not compared:", ", ".join(sorted(traits[new] ^ traits[old])) or "none")
    for column, meaning in (("r2_fit", "the fits' own r2"), ("r2", "r2 of the laws' exact posterior means")):
        print(f"\n{meaning}, {new} less {old}")
        for kind, (heritability, cases, _form) in TRAITS.items():
            own = [trait for trait in sorted(traits[new] & traits[old]) if trait.rsplit("_", 1)[0] == kind and rows[new, trait][column] and rows[old, trait][column]]
            if not own:
                continue
            if not heritability:
                print(f"  {kind:16s} nothing to find: r2 has no meaning, see ``lost`` in the table")
                continue
            differences = np.array([float(rows[new, trait][column]) - float(rows[old, trait][column]) for trait in own])
            error = f"{differences.std(ddof=1) / np.sqrt(differences.size):.4f}" if differences.size > 1 else "-"
            print(f"  {kind:16s} {differences.mean():+.4f} ({error}), {differences.size} draws from {differences.min():+.4f} to {differences.max():+.4f}: {verdict(differences, cases)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    make = steps.add_parser("cohort")
    make.add_argument("source", type=Path)
    make.add_argument("cohort", type=Path)
    make.add_argument("--people", type=int, help="a small cohort of the first so many training people")
    make.add_argument("--records", type=int, help="and of the first so many records")
    make.add_argument("--final", action="store_true", help="the draws for the last comparison")
    make.add_argument("--kinds", nargs="+", choices=TRAITS, default=list(TRAITS))
    make.add_argument("--draws", type=int, nargs=2, default=(0, DRAWS), metavar=("FIRST", "STOP"))
    steps.add_parser("products").add_argument("cohort", type=Path)
    of_package = steps.add_parser("learn")
    of_package.add_argument("cohort", type=Path)
    of_package.add_argument("store", type=Path, help="the cohort's store (``run_commit.py store``)")
    of_package.add_argument("trait")
    of_package.add_argument("law", type=Path)
    of_package.add_argument("label")
    judge = steps.add_parser("test")
    judge.add_argument("cohort", type=Path)
    judge.add_argument("table", type=Path)
    judge.add_argument("laws", nargs="+", metavar="TRAIT=LAW.npz")
    judge.add_argument("--sweeps", type=int, default=SWEEPS)
    judge.add_argument("--chains", type=int, default=CHAINS)
    judge.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1)
    judge.add_argument("--means", type=Path, help="an existing folder for the posterior means themselves")
    steps.add_parser("table").add_argument("tables", type=Path, nargs="+")
    replace = steps.add_parser("compare")
    replace.add_argument("new", help="the label of the law that may replace the other")
    replace.add_argument("old")
    replace.add_argument("tables", type=Path, nargs="+")
    asked = parser.parse_args()
    if asked.step == "cohort":
        if asked.draws[1] > FINAL:
            parser.error(f"the draws from {FINAL} on are made by --final alone")
        cohort(asked.source, asked.cohort, asked.people, asked.records, asked.kinds, range(FINAL, FINAL + DRAWS) if asked.final else range(*asked.draws))
    elif asked.step == "products":
        shared(asked.cohort)
    elif asked.step == "learn":
        learn(asked.cohort, asked.store, asked.trait, asked.law, asked.label)
    elif asked.step == "test":
        test(asked.cohort, asked.table, asked.laws, asked.sweeps, asked.chains, asked.workers, asked.means)
    elif asked.step == "compare":
        compare(asked.tables, asked.new, asked.old)
    else:
        table(asked.tables)


if __name__ == "__main__":
    main()
