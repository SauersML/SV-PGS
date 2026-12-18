"""The learned prior against simpler priors and the true one, in one engine, on the traits of ``traits``.

Arms:

- ``full``: the production prior: laws learned from samples, with columns for type, length, frequency and every annotation.
- ``oracle``: the law the effects were drawn from, given; only one size for all its variances is drawn. A yes/no trait's is brought from the
  liability it was drawn on into the log odds the engine fits (``truth_of``).
- ``exact_gaussian``: one Gaussian for all records, without the engine: its exact posterior, its variance by restricted maximum
  likelihood (``exact_reml``). A yes/no trait goes in as zeros and ones, and the effects are divided by the variance the covariates leave of it: log
  odds, to first order.
- ``exact_oracle``: the true law without the engine: its exact posterior by Gibbs sampling (``gibbs``), the noise given too.

``--measurement without_svs`` hides the SVs from any arm: every record of at least 50 bp has one value in everybody. The
people, the traits and the truth stay, so the difference from ``truth`` is what the SVs bring. ``altered`` has more names, which
misread the SVs or give each a tag. ``--train-group EUR+AFR_admixed:300`` trains on Europeans, 300 of them replaced by others.

    python -m benchmarks.prior_study.arms fit --cohort <cohort> --arm full --train 5000 --scenarios sparse --out <results>
    python -m benchmarks.prior_study.arms table --out <results>
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import resource
import tempfile
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import mannwhitneyu, norm

from benchmarks import fitting, gibbs, judge
from benchmarks.machine import provenance
from benchmarks.prior_study import altered, genes, traits
from benchmarks.prior_study.exact_reml import fit_exact_gaussian
from benchmarks.run_commit import overlap_group_first
from sv_pgs.code_arrays import DEFAULT_INNER_CHUNK_ROWS
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.copy_number import allele_count_decode
from sv_pgs.dosage_store import CODES_PER_DOSAGE, VARIANT_CLASSES, DosageStore, VariantTable, write_dosage_store
from sv_pgs.effect_law import TRAIT, Nodes
from sv_pgs.example import made_up_alleles
from sv_pgs.fast_scoring import ScoringPlan, score_genetic
from sv_pgs.fit_model import DRAW_COUNT
from sv_pgs.trait_fit import GivenLaw

ARMS = ("full", "oracle", "exact_gaussian", "exact_oracle")
SWEEPS, CHAINS = 8_000, 4
"""``exact_oracle``: of the sampler. The chains run at once, each on a processor of its own."""
SAMPLING_ERROR = 0.01
"""``exact_oracle`` has converged where its chains' disagreement adds less than this share to the variance of the score."""
INTERVAL = 0.9
HIDDEN_PART = {"own": genes.GENE, "genes": genes.VARIANT}
"""``--measurement`` in a cohort of ``genes.py``: what the fit doesn't see."""
ALL = "all"
"""``--train-group``: people of every ancestry group train."""


@contextlib.contextmanager
def replaced(module: ModuleType | tuple[ModuleType, ...], required: bool = True, **values: Callable) -> Iterator[None]:
    """``module``, or each of several that has the name, with these functions in place of its own. A ``required`` one that the block never calls is an error:
    the engine no longer reads that name, so the arm would be the production fit under another label."""
    modules, uncalled = module if isinstance(module, tuple) else (module,), set(values)
    before = [(one, name, getattr(one, name)) for name in values for one in modules if hasattr(one, name)]
    if absent := set(values) - {name for _one, name, _value in before}:
        raise AttributeError(f"{', '.join(one.__name__ for one in modules)} have no {', '.join(sorted(absent))}")

    def watched(name: str, value: Callable) -> Callable:
        def call(*arguments, **options):
            uncalled.discard(name)
            return value(*arguments, **options)
        return call

    for one, name, _value in before:
        setattr(one, name, watched(name, values[name]))
    try:
        yield
    finally:
        for one, name, value in before:
            setattr(one, name, value)
    if required and uncalled:
        raise RuntimeError(f"{', '.join(one.__name__ for one in modules)} never called {', '.join(sorted(uncalled))}: this arm's prior was not used")


def true_law(truth: dict) -> GivenLaw:
    """The law that a trait's effects were drawn from, as ``fit_models`` takes one; the chains still draw one size for all its variances. The first of the truth's nodes is that of a record without an effect."""
    others = truth["weights"][:, 1:]
    chance, used = others.sum(axis=1), others.any(axis=0)
    shares = others[np.argmax(chance), used] / chance.max()
    if not np.allclose(others[:, used], chance[:, None] * shares):
        raise ValueError("the classes' effects differ in more than their share and scale, which a given law can't say")
    nodes, nothing = np.append(truth["nodes"][0], truth["nodes"][1:][used]), np.zeros((len(TRAIT), 1 + shares.size))

    def law(rows: np.ndarray, scales: np.ndarray, left: np.ndarray) -> Nodes:
        scale = truth["log_scale"][rows] + 2.0 * np.log(scales / CODES_PER_DOSAGE) + np.log(np.maximum(left, np.finfo(np.float64).tiny))
        acting = np.clip(chance[truth["class_index"][rows]], 1e-12, 1.0 - 1e-12)
        return Nodes(acting, scale, np.arange(nodes.size) > 0, np.log(np.append(1.0, shares)), nodes, nothing, nothing)

    return law


def log_odds_per_liability(known: np.ndarray, residual: float, cases: float) -> float:
    """What one unit of liability is worth in log odds: the best slope of a logistic model, its intercept free, of every
    person's risk on ``known``, the liability that genotypes and covariates give. The rest is normal with standard deviation
    ``residual``, and a share ``cases`` of the people lies above the threshold. The two models aren't the same one, so this is the
    best single factor and not an exact translation."""
    reach = 9.0 * residual
    threshold = brentq(lambda t: norm.sf((t - known) / residual).mean() - cases, known.min() - reach, known.max() + reach)
    risk, level, slope = norm.sf((threshold - known) / residual), logit(cases), 0.0

    def loss(level: float, slope: float) -> float:
        return np.mean(np.logaddexp(0.0, level + slope * known) - risk * (level + slope * known))

    for _step in range(100):
        fitted = expit(level + slope * known)
        weight, missed = fitted * (1.0 - fitted), risk - fitted
        centre = weight @ known / weight.sum()
        change = missed @ (known - centre) / (weight @ np.square(known - centre))
        shift, part, now = missed.sum() / weight.sum() - change * centre, 1.0, loss(level, slope)
        while part > 1e-9 and loss(level + part * shift, slope + part * change) > now + 1e-12:
            part *= 0.5  # with few cases and a few people far out, whole steps can run away
        level, slope = level + part * shift, slope + part * change
        if abs(change) < 1e-9 * abs(slope):
            return float(slope)
    raise FloatingPointError("the logistic model of the risk found no slope")


def cases_of(scenario: str) -> float | None:
    """The share of cases of a yes/no trait, and None for a quantitative one."""
    return genes.SCENARIOS[scenario][2] if scenario in genes.SCENARIOS else traits.PREVALENCE.get(scenario)


def truth_of(folder: Path, measurement: str = "truth") -> dict[str, np.ndarray]:
    """A trait's truth in the units of its fit: for a yes/no trait the effects, the genetic value and the prior's variances are
    those of the log odds, not of the liability they were drawn on, and ``unit`` is what one of the liability is worth in them (1 for
    a quantitative trait). Where ``measurement`` hides a part of a cohort of ``genes``, the prior is that of what is left."""
    truth = {**np.load(folder / "truth.npz"), "unit": 1.0}
    if measurement in HIDDEN_PART:
        truth |= dict(np.load(folder / f"prior_{measurement}.npz"))
    scenario, heritability = folder.name.rsplit("_s", 1)[0].rsplit("_h", 1)
    cases = cases_of(scenario)
    if cases:
        # A trait of ``genes`` is another one with its noise, and more effects on top.
        noise = 1.0 - (genes.BASE_HERITABILITY if scenario in genes.SCENARIOS else float(heritability))
        known = truth["genetic_value"] + traits.covariate_part(dict(np.load(folder.parents[1] / "samples.npz")))
        unit = log_odds_per_liability(known, np.sqrt(noise), cases)
        truth |= {"unit": unit, "per_allele": unit * truth["per_allele"], "genetic_value": unit * truth["genetic_value"], "log_scale": truth["log_scale"] + 2.0 * np.log(unit)}
    return truth


def scenario_folders(cohort: Path, scenarios: list[str], heritabilities: list[float], seeds: list[int]) -> list[Path]:
    return [cohort / "study" / f"{scenario}_h{heritability}_s{seed}" for scenario in scenarios for heritability in heritabilities for seed in seeds]


@dataclass(frozen=True)
class Cohort:
    """What a fit may see, and who trains and who is held out."""

    root: Path
    measurement: str
    codes: np.ndarray
    table: dict
    variants: dict
    quality: np.ndarray
    covariates: np.ndarray
    """[people, covariates], the intercept first."""
    training: np.ndarray
    test: np.ndarray
    annotations: dict[str, np.ndarray]
    """What ``full`` learns the prior variance from."""
    legends: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """The names of the levels of those that are factors."""

    @classmethod
    def open(cls, root: Path, measurement: str, train_count: int, train_group: str = ALL) -> Cohort:
        """``train_count`` of the people not held out train, all of one ancestry group where one is named, or but for the
        number after a second group's name (``EUR+AFR_admixed:300``)."""
        samples, table = dict(np.load(root / "samples.npz")), dict(np.load(root / "study_table.npz"))
        variants, measured = dict(np.load(root / "variants.npz")), measurement == "measured"
        names, (home, _, others) = samples["group_names"][samples["group"]], train_group.partition("+")
        at_home = (home == ALL) | (names == home)
        training = np.random.default_rng(0).choice(np.flatnonzero(~samples["is_test"] & at_home), size=train_count, replace=False)
        if others:
            group, number = others.split(":")
            joining = np.random.default_rng(1).permutation(np.flatnonzero(~samples["is_test"] & (names == group)))[:int(number)]
            training = np.concatenate([training[:train_count - joining.size], joining])
        # Pages that are written to stay in this process: the file is never changed.
        codes = np.load(root / f"observed_{'measured' if measured else 'truth'}.npy", mmap_mode="c")
        if measurement == "without_svs":
            codes[variants["cls"] == 3] = 0
        elif measurement in HIDDEN_PART:
            codes[table["part"] == HIDDEN_PART[measurement]] = 0
        elif measurement not in ("truth", "measured"):
            altered.alter(codes, measurement, table["is_sv"], variants["pos"], samples["group"], at_home)
        age = (samples["age"] - samples["age"].mean()) / samples["age"].std()
        return cls(
            root=root, measurement=measurement, codes=codes, table=table, variants=variants,
            quality=np.load(root / "imputation_measured.npz")["info"] if measured else np.ones(table["class_index"].size),
            covariates=np.column_stack([np.ones(age.size), samples["sex"], age, samples["batch"], np.load(root / "pcs_truth.npz")["pcs"]]),
            training=np.sort(training), test=np.flatnonzero(samples["is_test"]),
            annotations={name: table[name].astype(np.float64) for name in traits.FIT_ANNOTATIONS},
        )

    def dosages(self, rows, people: np.ndarray) -> np.ndarray:
        return np.asarray(self.codes[rows])[:, people].astype(np.float32) / CODES_PER_DOSAGE


@dataclass(frozen=True)
class HeldOutCodes:
    """The held-out people's codes as ``fast_scoring.CodeStore``."""

    cohort: Cohort
    reader_threads = 1

    @property
    def n_samples(self) -> int:
        return self.cohort.test.size

    @property
    def chromosome_starts(self) -> np.ndarray:
        return np.array([0, len(self.cohort.codes)])

    def read_codes(self, start: int, stop: int, _samples: None, out: np.ndarray) -> np.ndarray:
        out[...] = np.asarray(self.cohort.codes[start:stop])[:, self.cohort.test]
        return out


def write_store(root: Path, cohort: Cohort, classes: np.ndarray, annotations: dict[str, np.ndarray]) -> DosageStore:
    """The training people's codes as a dosage store."""
    variants, count = cohort.variants, classes.size
    blocks = [slice(start, start + DEFAULT_INNER_CHUNK_ROWS) for start in range(0, count, DEFAULT_INNER_CHUNK_ROWS)]
    sums = np.concatenate([
        np.stack([values.sum(axis=1), np.square(values).sum(axis=1)]) for values in (np.asarray(cohort.codes[block])[:, cohort.training].astype(np.uint64) for block in blocks)
    ], axis=1)
    names = [f"chr22-{row}".encode() for row in range(count)]
    scale, origin = allele_count_decode(count)
    position, reference = variants["pos"].astype(np.int64), variants["ref_len"].astype(np.int32)
    table = VariantTable(
        codes_per_unit=scale, value_origin=origin, chromosome=np.full(count, 22, dtype=np.int8), position=position, genetic_position_cm=variants["cm"].astype(np.float64),
        ref_length=reference, alt_length=variants["alt_len"].astype(np.int32), variant_class=classes, group_first=overlap_group_first(position, position + reference),
        sum_code=sums[0], sum_code2=sums[1], annotations=annotations, annotation_legends={name: legend for name, legend in cohort.legends.items() if name in annotations},
        id_bytes=np.frombuffer(b"".join(names), dtype=np.uint8), id_offsets=np.cumsum([0, *map(len, names)]),
    )
    write_dosage_store(root, cohort.training.size, table, made_up_alleles(table), (np.ascontiguousarray(np.asarray(cohort.codes[block])[:, cohort.training]) for block in blocks), genome_build="made-up", codec="raw")
    return DosageStore.open(root)


def fit_arm(cohort: Cohort, folders: list[Path], arm: str) -> list[dict]:
    """The package on the scenarios ``folders`` (together where they share a law), its law learned (``full``) or given (``oracle``)."""
    phenotypes = np.column_stack([np.load(folder / "truth.npz")["phenotype"][cohort.training] for folder in folders])
    truth, given = truth_of(folders[0], cohort.measurement), arm == "oracle"
    codes = {variant_class.value: index for index, variant_class in enumerate(VARIANT_CLASSES)}
    classes = np.array([codes[name] for name in cohort.table["class_names"]], dtype=np.uint8)
    with tempfile.TemporaryDirectory(prefix="prior_study_", ignore_cleanup_errors=True) as directory:
        store = write_store(Path(directory) / "store", cohort, classes, {"quality": cohort.quality} | ({} if given else cohort.annotations))
        started = time.time()
        with store:
            fitted = fitting.inside(
                store, np.arange(cohort.training.size), cohort.covariates[cohort.training], phenotypes, seed=traits.STUDY_SEED, **{"laws": [true_law(truth)] * len(folders)} if given else {},
            )
        seconds = time.time() - started
    certificate = fitted.certificate
    results = []
    for index, folder in enumerate(folders):
        scoring = fitted.scoring[index]
        # A fit that failed has no effects and is scored as no genetic effect.
        rows, deviation, found = np.asarray(scoring.store_rows), np.abs(np.asarray(scoring.signed_scales)) / CODES_PER_DOSAGE, np.any(scoring.coefficients)
        results.append({
            "folder": folder, "rows": rows, "genotype_variance": np.square(deviation),
            "prior_variance": None if not found else np.asarray(scoring.posterior_draws.prior_variance),
            "prior": None if not (given and found) else {
                "class_index": truth["class_index"][rows], "log_scale": truth["log_scale"][rows] + 2.0 * np.log(deviation), "log_density": np.log(np.maximum(truth["weights"], 1e-200)),
                "nodes": truth["nodes"], "rows": rows, "deviation": deviation, "noise": float(fitted.noise_variance[index]),
            },
            "posterior_squares": posterior_squares(scoring.coefficients, scoring.posterior_draws.tile(0, scoring.coefficients.size)),
            "scores": None if not found else engine_scores(scoring, cohort),
            "meta": {
                "arm": arm, "fit_seconds": seconds, "fitted_together": len(folders), "noise_variance": float(fitted.noise_variance[index]),
                "converged": bool(certificate.outer_criterion_met[index]), "passes": int(certificate.passes),
                "refusals": [reason for reason in certificate.refusals if reason.startswith(f"model {index}: ")],
            },
        })
    return results


def posterior_squares(mean: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Each record's E[effect^2 | data]. Over a class they sum to its effects' true sum of squares where the prior is right;
    the learned prior's own variance need not, as the data say little about the density beyond the largest effect."""
    return np.square(mean) + draws.var(axis=1, ddof=1)


def engine_scores(scoring, cohort: Cohort) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The test people's posterior mean and credible interval [people, 1 + classes]: the total, then each class's part."""
    row_class = cohort.table["class_index"][np.asarray(scoring.store_rows)]
    present = np.unique(row_class)
    parts = [
        replace(scoring, posterior_draws=scoring.posterior_draws.subset(members), **{name: getattr(scoring, name)[members] for name in ("store_rows", "signed_means", "signed_scales", "coefficients")})
        for members in (row_class == index for index in present)
    ]
    tails = np.zeros((2, cohort.test.size, 1 + len(parts)))

    def keep_tails(model: int, deviations: np.ndarray) -> None:
        tails[:, :, model] = np.quantile(deviations, [0.5 * (1 - INTERVAL), 0.5 * (1 + INTERVAL)], axis=0)

    means = score_genetic(HeldOutCodes(cohort), ScoringPlan.from_models([scoring, *parts]), detect_compute_budget(), reduce=keep_tails).means
    result = tuple(np.zeros((cohort.test.size, 1 + cohort.table["class_labels"].size)) for _ in range(3))
    for target, values in zip(result, (means, *(means + tails))):
        target[:, np.concatenate([[0], 1 + present])] = values
    return result


def centred(cohort: Cohort) -> tuple[np.ndarray, np.ndarray]:
    """The training people's dosages less each record's mean [records, people], and the means [records, 1]."""
    count = cohort.quality.size
    genotypes, means = np.empty((count, cohort.training.size), dtype=np.float32), np.empty((count, 1), dtype=np.float32)
    for first in range(0, count, traits.BLOCK):
        rows = slice(first, first + traits.BLOCK)
        block = cohort.dosages(rows, cohort.training)
        means[rows] = block.mean(axis=1, keepdims=True)
        genotypes[rows] = block - means[rows]
    return genotypes, means


@dataclass(frozen=True)
class Exact:
    """What an exact posterior gives ``fit_exact``."""

    variance: np.ndarray
    """The prior variance per allele [traits, records]."""
    noise_variance: np.ndarray
    effects: np.ndarray
    """float32 [records, traits, 1 + draws]: the posterior mean, then the draws."""
    meta: dict


def given_exactly(genotypes: np.ndarray, covariates: np.ndarray, phenotype: np.ndarray, noise: float, truth: dict) -> Exact:
    """One trait's posterior under the prior its effects were drawn from and its true noise variance."""
    root = np.linalg.qr(covariates)[0]
    beyond = genotypes - ((genotypes @ root) @ root.T).astype(np.float32)
    gram, score = (beyond @ beyond.T).astype(np.float64), (beyond @ phenotype).astype(np.float64)
    del beyond
    with np.errstate(divide="ignore"):
        log_density = np.log(truth["weights"])
    variances = np.exp(truth["nodes"] + truth["log_scale"][:, None])
    with ThreadPoolExecutor(CHAINS) as pool:
        found = list(pool.map(lambda chain: gibbs.sample(gram, score, noise, log_density, truth["class_index"], variances, SWEEPS, traits.STUDY_SEED + chain, chains=1), range(CHAINS)))
    means, draws = np.array([chain.mean[0] for chain in found]), np.concatenate([chain.draws[0] for chain in found])
    mean = means.mean(axis=0)
    error = float(np.sum(((means - mean) @ gram) * (means - mean)) / (CHAINS * (CHAINS - 1)) / (mean @ gram @ mean))
    return Exact(
        variance=np.sum(truth["weights"][truth["class_index"]] * variances, axis=1)[None], noise_variance=np.array([noise]),
        effects=np.concatenate([mean[None], draws]).T[:, None].astype(np.float32), meta={"passes": SWEEPS, "sampling_error": error, "converged": error < SAMPLING_ERROR},
    )


def log_odds_per_case(covariates: np.ndarray, phenotypes: np.ndarray) -> np.ndarray:
    """What a linear model's effect on each trait is worth in the engine's unit: for zeros and ones 1 over the variance that the
    covariates leave of them, which is log odds to first order, and 1 for a quantitative trait."""
    beyond = phenotypes - covariates @ np.linalg.lstsq(covariates, phenotypes, rcond=None)[0]
    left = np.square(beyond).sum(axis=0) / (len(beyond) - covariates.shape[1])
    return np.array([1.0 / variance if np.unique(values).size == 2 else 1.0 for variance, values in zip(left, phenotypes.T)])


def fit_exact(cohort: Cohort, folders: list[Path], arm: str) -> list[dict]:
    """``exact_gaussian`` on the scenarios ``folders``, or ``exact_oracle`` on one, as ``fit_arm``."""
    count, classes, class_count = cohort.quality.size, cohort.table["class_index"], cohort.table["class_labels"].size
    covariates, phenotypes = cohort.covariates[cohort.training], np.column_stack([np.load(folder / "truth.npz")["phenotype"][cohort.training] for folder in folders])
    genotypes, means = centred(cohort)
    started = time.time()
    if arm == "exact_oracle":
        truth = dict(np.load(folders[0] / "truth.npz"))
        rest = phenotypes[:, 0] - truth["genetic_value"][cohort.training]
        rest -= covariates @ np.linalg.lstsq(covariates, rest, rcond=None)[0]
        fitted = given_exactly(genotypes, covariates, phenotypes[:, 0], float(rest @ rest) / (rest.size - covariates.shape[1]), truth)
    else:
        found = fit_exact_gaussian(genotypes, covariates, phenotypes, DRAW_COUNT, traits.STUDY_SEED)
        unit = log_odds_per_case(covariates, phenotypes)
        fitted = Exact(
            np.repeat((found.variance * unit**2)[:, None], count, axis=1), found.noise_variance * unit**2, found.effects * unit.astype(np.float32)[None, :, None],
            {"passes": found.steps, "residual": found.residual},
        )
    seconds, draws = time.time() - started, fitted.effects.shape[2] - 1
    genotype_variance = np.square(genotypes).mean(axis=1, dtype=np.float64)
    del genotypes
    parts = np.zeros((cohort.test.size, len(folders), 1 + draws, 1 + class_count), dtype=np.float32)
    for index in range(class_count):
        members = np.flatnonzero(classes == index)
        for first in range(0, members.size, traits.BLOCK):
            rows = members[first:first + traits.BLOCK]
            block = cohort.dosages(rows, cohort.test) - means[rows]
            parts[..., 1 + index] += (block.T @ fitted.effects[rows].reshape(rows.size, -1)).reshape(parts.shape[:3])
    parts[..., 0] = parts[..., 1:].sum(axis=-1)
    mean = parts[:, :, 0].astype(np.float64)
    half = norm.ppf(0.5 + 0.5 * INTERVAL) * parts[:, :, 1:].std(axis=2, ddof=1)
    return [
        {
            "folder": folder, "rows": np.arange(count), "genotype_variance": genotype_variance, "prior_variance": fitted.variance[index] * genotype_variance,
            "posterior_squares": posterior_squares(fitted.effects[:, index, 0], fitted.effects[:, index, 1:]) * genotype_variance,
            "scores": (mean[:, index], mean[:, index] - half[:, index], mean[:, index] + half[:, index]),
            "meta": {
                "arm": arm, "fit_seconds": seconds, "fitted_together": len(folders), "noise_variance": float(fitted.noise_variance[index]),
                "converged": True, "refusals": [], **fitted.meta,
            },
        }
        for index, folder in enumerate(folders)
    ]


def class_genetic_values(cohort: Cohort, truth: dict) -> np.ndarray:
    """The test people's true genetic value [people, 1 + classes]: the total, then each class's part."""
    true_codes = np.load(cohort.root / "observed_truth.npy", mmap_mode="r")
    causal, parts = truth["causal"], np.zeros((cohort.test.size, 1 + cohort.table["class_labels"].size))
    classes = cohort.table["class_index"][causal]
    for first in range(0, causal.size, traits.BLOCK):
        rows = slice(first, first + traits.BLOCK)
        centred = np.asarray(true_codes[causal[rows]])[:, cohort.test] / CODES_PER_DOSAGE - truth["genotype_means"][rows, None]
        for index in np.unique(classes[rows]):
            members = classes[rows] == index
            parts[:, 1 + index] += truth["per_allele"][rows][members] @ centred[members]
    parts[:, 0] = parts[:, 1:].sum(axis=1)
    return parts


def assess(cohort: Cohort, result: dict) -> dict:
    """One fit against the truth in the test people: accuracy, calibration and interval coverage in all, by ancestry and
    by class, and the prior it learned. The outcome is the true genetic value; ``trait_r2`` is against the trait."""
    folder, rows, genotype_variance, learned = (result[name] for name in ("folder", "rows", "genotype_variance", "prior_variance"))
    record = {
        **result["meta"], "scenario": folder.name, "train_count": int(cohort.training.size), "records": int(rows.size),
        "cores": len(os.sched_getaffinity(0)), "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
    }
    if result["scores"] is None:
        return {**record, "r2": 0.0, "failed": True}
    truth, covariates = truth_of(folder), cohort.covariates[cohort.test]
    values, (means, lower, upper) = class_genetic_values(cohort, truth), result["scores"]
    outcome = truth["phenotype"][cohort.test]

    def judged(part: int, people: np.ndarray | slice = slice(None)) -> dict[str, float]:
        value, score = values[people, part], means[people, part]
        r2, slope = judge.accuracy_beyond(covariates[people], value, score)
        return {"r2": r2, "slope": slope, "coverage": float(np.mean((value >= lower[people, part]) & (value <= upper[people, part])))}

    record |= {
        **judged(0), "trait_r2": judge.accuracy_beyond(covariates, outcome, means[:, 0])[0], "score_sd": float(means[:, 0].std()),
        "error_sd": float((values[:, 0] - means[:, 0]).std()), "interval_width": float(np.mean(upper[:, 0] - lower[:, 0])),
    }
    if np.unique(outcome).size == 2:
        cases = outcome == 1.0
        record["auc"] = float(mannwhitneyu(means[cases, 0], means[~cases, 0]).statistic / (cases.sum() * (~cases).sum()))
    samples = np.load(cohort.root / "samples.npz")
    people = samples["group"][cohort.test]
    record["ancestry"] = {str(name): judged(0, people == index) for index, name in enumerate(samples["group_names"])}
    row_class, effects = cohort.table["class_index"][rows], np.zeros(cohort.quality.size)
    effects[truth["causal"]] = truth["per_allele"]
    variances = {
        "true": genotype_variance * np.exp(truth["log_scale"])[rows] * (truth["weights"] @ np.exp(truth["nodes"]))[truth["class_index"][rows]],
        "learned": learned, "realized": genotype_variance * np.square(effects[rows]), "posterior": result["posterior_squares"],
    }
    record["variance"] = {name: float(values.sum()) for name, values in variances.items()}
    record["class"] = {}
    for index in np.unique(row_class):
        members = (row_class == index) & (genotype_variance > 0.0)
        # The learned curve against the true one: the log prior variance of the class's records.
        log_true, log_learned = np.log(variances["true"][members]), np.log(learned[members])
        record["class"][str(cohort.table["class_labels"][index])] = {
            "records": int(members.sum()), **judged(1 + index), "variance": {name: float(values[members].sum()) for name, values in variances.items()},
            "curve_correlation": float(np.corrcoef(log_true, log_learned)[0, 1]) if min(log_true.std(), log_learned.std()) > 1e-9 else None,
            "curve_error": float(np.std(log_true - log_learned)),
        }
    if "part" in cohort.table:
        # The last class holds the variants that break or double a gene and the genes' own records.
        record["genes"] = genes.carriers(cohort, values[:, -1], means[:, -1])
    return record


def table(out: Path) -> None:
    """Per scenario, heritability, number of people and arm: the mean over seeds with its Monte Carlo error, the
    paired difference from ``full``, and how many fits failed (they count as r2 = 0) or did not converge."""
    cells: dict[tuple, dict[str, dict[int, dict]]] = {}
    for path in sorted(out.glob("*/*/result.json")):
        record = json.loads(path.read_text())
        scenario, seed = record["scenario"].rsplit("_s", 1)
        cells.setdefault((f"{scenario}_{record['measurement']}_{record['train_group']}", record["train_count"]), {}).setdefault(record["arm"], {})[int(seed)] = record

    def summary(sample: np.ndarray) -> str:
        return f"{sample.mean():.4f}\t{sample.std(ddof=1) / np.sqrt(sample.size) if sample.size > 1 else float('nan'):.4f}"

    print("scenario\tpeople\tarm\tseeds\tr2\tse\tfull_minus_arm\tse\tslope\tcoverage\tfailed\tunconverged")
    for (scenario, people), arms in sorted(cells.items()):
        for arm, records in arms.items():
            paired = np.array([arms["full"][seed]["r2"] - records[seed]["r2"] for seed in records if seed in arms.get("full", {})])
            fitted = [record for record in records.values() if not record.get("failed")]
            mean = "\t".join(f"{np.mean([record[name] for record in fitted]) if fitted else float('nan'):.3f}" for name in ("slope", "coverage"))
            counts = f"{len(records) - len(fitted)}\t{sum(not record['converged'] for record in fitted)}"
            print(f"{scenario}\t{people}\t{arm}\t{len(records)}\t{summary(np.array([record['r2'] for record in records.values()]))}\t"
                  f"{summary(paired) if paired.size else 'nan\tnan'}\t{mean}\t{counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("--cohort", type=Path, required=True)
    fit.add_argument("--arm", choices=ARMS, required=True)
    fit.add_argument("--measurement", default="truth", help=f"truth, measured, without_svs, {', '.join(HIDDEN_PART)}, or a change of altered such as misread_0.8")
    fit.add_argument("--train", type=int, required=True)
    fit.add_argument("--train-group", default=ALL, help="one ancestry group of the cohort (samples.npz, group_names) to train on")
    fit.add_argument("--scenarios", nargs="+", choices=(*traits.SCENARIOS, *genes.SCENARIOS), required=True)
    fit.add_argument("--heritabilities", nargs="+", type=float, default=list(traits.HERITABILITIES))
    fit.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    fit.add_argument("--out", type=Path, required=True)
    commands.add_parser("table").add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "table":
        table(args.out)
        return
    if args.arm == "exact_oracle" and any(cases_of(name) for name in args.scenarios):
        parser.error("exact_oracle is a linear model's posterior: it takes no yes/no scenario")
    if args.arm == "exact_oracle" and args.measurement in HIDDEN_PART:
        parser.error("exact_oracle takes the trait's own noise, to which a hidden part would add")
    cohort = Cohort.open(args.cohort, args.measurement, args.train, args.train_group)
    # A given law is one scenario's at one heritability. Every yes/no trait is fitted alone.
    binary = [name for name in args.scenarios if cases_of(name)]
    linear = [name for name in args.scenarios if name not in binary]
    together = [([name], [value]) for name in linear for value in args.heritabilities] if args.arm == "oracle" else [(linear, args.heritabilities)] if linear else []
    each = [scenario_folders(args.cohort, *pair, args.seeds) for pair in together]
    if args.arm == "exact_oracle":  # one trait's prior
        each = [[folder] for folders in each for folder in folders]
    each += [[folder] for folder in scenario_folders(args.cohort, binary, args.heritabilities, args.seeds)]
    for folders in each:
        for result in fit_exact(cohort, folders, args.arm) if args.arm.startswith("exact") else fit_arm(cohort, folders, args.arm):
            record = {**assess(cohort, result), "measurement": args.measurement, "train_group": args.train_group, **provenance()}
            out = args.out / f"{args.arm}_{args.measurement}_{args.train_group}_n{args.train}" / result["folder"].name
            out.mkdir(parents=True, exist_ok=True)
            if result["scores"] is not None:
                np.save(out / "scores.npy", result["scores"][0][:, 0])
                if result.get("prior") is not None:
                    np.savez(out / "prior.npz", **result["prior"])
            (out / "result.json").write_text(json.dumps(record, indent=1))
            print(json.dumps({name: record[name] for name in ("arm", "scenario", "train_count", "r2", "slope", "coverage", "converged", "score_sd", "fit_seconds", "peak_rss_gb") if name in record}), flush=True)


if __name__ == "__main__":
    main()
