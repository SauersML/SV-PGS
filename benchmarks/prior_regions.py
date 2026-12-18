"""The prior learned on a sample of the genome's regions, held fixed, and all records solved once with it.

    uv run python -m benchmarks.prior_regions traits FOLDER WORK
    uv run python -m benchmarks.prior_regions fit FOLDER WORK TRAIT FORM ARM... [--people N] [--orders 16]

FOLDER holds a cohort of ``simulate.py`` in ``cohort`` and its store in ``store`` (``run_commit.py store``). ``traits`` draws the traits of TRAITS
on it. ``fit`` fits one trait with the prior of each ARM and prints a row for each; an arm whose row is in WORK already isn't fitted again.

An ARM is SHARE:DRAW, the prior learned on one in SHARE of the REGIONS: every SHARE-th from the start that random draw DRAW gives; ``1:0`` is every region.
SHARE:DRAW:svs draws regions with a chance in proportion to their structural variants. ``1:0:again`` solves with the prior of ``1:0`` and other random orders:
how far two scores are apart by chance. ``normal:PLACE:WIDTH`` learns nothing and gives all records
that one log-normal, the only form the package's search leaves while every weight is switched off. ``law`` learns nothing either and solves with the law that the trait's effects were drawn from; ``law:exons`` is that law
with every exon's higher chance of an effect averaged into its class, ``law:classes`` with all classes averaged too, ``law:frequency`` is the law with one variance per
allele at every frequency, and ``law:flat`` has none of the three parts. All explain the same variance in all.
``mixture:SHARE`` is ``law:flat`` with SHARE of the records acting, at the same variance explained. ``law:PART:again`` has other random orders. What a part of the law is worth in r2 is the step between two of them.

FORM is how the prior is learned: ``package`` as the package does, ``open`` with the annotated search begun at the weight OPEN for the classes' own
place and width and for each annotation's linear part, where the package begins with all of them switched off. The two numbers a fit starts from, the slope
over frequency and the structural variants' own variance, are learned on the sample as well, and they are part of the prior that is held. The given laws
start from neither, but ``normal`` keeps the slope over frequency that both are learned around.

Learning on a sample is the package's own fit of the sampled records alone, without its search for other solutions. The annotations' columns, their
centring and the lattice are those of all records (``Whole``), so the learned coefficients mean the same in both. The noise is learned with the prior,
so it holds what the other regions explain too. The last solve is of all records from zero, with the noise learned anew, and it is the same for every
arm, ``1:0`` too: two rows of a trait differ in the prior alone. ``r2`` and ``slope`` are with the genetic value of the people outside the fit, beyond the
covariates; ``r2_single`` is that of the first solution, before the others are averaged in.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import resource
import tempfile
import time
import traceback
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import norm

from benchmarks import simulate
from benchmarks.compare_commits import beyond, score_beyond
from benchmarks.prior_study.arms import (
    density_hyperparameters,
    given_prior,
    learning_watched,
    replaced,
)
from sv_pgs import full_data_fit, progress, stage2_wiring
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore
from sv_pgs.effect_law import FREQUENCY_SLOPE, STRUCTURAL_SPREAD
from sv_pgs.fit_model import DRAW_COUNT
from sv_pgs.scale_mixture import (
    MixtureHyperparameters, ScaleMixturePrior, class_log_density, log_normal_hyperparameters, log_scale,
    prior_second_moment, scale_mixture_prior, transfer_hyperparameters,
)
from sv_pgs.store_rows import StoreRowReader

REGIONS = 64
"""Of as many records each, in a row."""
OPEN = 0.0
SEED = 20261217
STRUCTURAL = 4
"""The first structural class of ``simulate.CLASSES``."""
ZERO_CODE = 127.0
NUMBERS = ("frequency", "structural")
"""What a fit learns a plain number for before its density (``stage2_wiring.learned_shift``), in this order."""
NO_EFFECT = -16.0
"""The log variance of a record without an effect, from that of one with an effect, in the arms ``law``."""
UNMOVED = SimpleNamespace(refine=False, extend=False, record=lambda: "the lattice is that of all records")


@dataclasses.dataclass(frozen=True)
class Trait:
    causal: int = 1_000
    heritability: float = 0.05
    structural: float = 1.0
    """How many times the simulation's own a structural variant's effect is."""
    cases: float | None = None


TRAITS = {
    "measured": Trait(), "many": Trait(causal=10_000), "structural": Trait(structural=2.0), "weak": Trait(heritability=0.01),
    "strong": Trait(heritability=0.2),
    "cases15": Trait(cases=0.15), "cases5": Trait(cases=0.05), "cases1": Trait(cases=0.01),
    "weak_again": Trait(heritability=0.01),
}
"""Beside the cohort's own, ``quantitative``."""


def log_odds_per_liability(cases: float) -> float:
    """By how much a unit of ``simulate.liability`` moves a person's log odds, on average over the people, with that share of cases."""
    spread = np.sqrt(1.0 + 0.2**2 * (1.0 + 0.25))  # the genetic value and the noise explain 1 in all; age and sex come on top
    return float(norm.pdf(norm.isf(cases)) / spread / (cases * (1.0 - cases)))


def codes_of(store: DosageStore, rows: np.ndarray, people: np.ndarray, size: int = 2_048) -> Iterator[tuple[slice, np.ndarray]]:
    reader = StoreRowReader(store, people)
    for start in range(0, rows.size, size):
        part = slice(start, start + size)
        yield part, reader.read(rows[part])


def draw_traits(folder: Path, work: Path) -> None:
    records, covariates = np.load(folder / "cohort" / "records.npz"), np.load(folder / "cohort" / "people.npz")["covariates"]
    drawn = {}
    with DosageStore.open(folder / "store") as store:
        for index, (name, trait) in enumerate(TRAITS.items()):
            rng = np.random.default_rng([SEED, index])
            chosen, effect = simulate.causal_effects(records["kind"], records["in_exon"], records["frequency"], min(trait.causal, records["kind"].size // 10), rng)
            effect = np.where(records["kind"][chosen] >= STRUCTURAL, trait.structural, 1.0) * effect
            order = np.argsort(chosen)
            genetic = np.zeros(covariates.shape[0])
            for part, codes in codes_of(store, chosen[order], np.arange(covariates.shape[0])):
                genetic += effect[order][part] @ codes.astype(np.float32)
            scale = np.sqrt(trait.heritability) / genetic.std()
            genetic = scale * (genetic - genetic.mean())
            values = simulate.liability(genetic, covariates[:, 0], covariates[:, 1], trait.heritability, rng)
            drawn |= {name: values if trait.cases is None else simulate.with_cases(values, trait.cases), f"genetic_{name}": genetic, f"scale_{name}": scale * simulate.CODES_PER_ALLELE}
            print("TRAIT", name, json.dumps(dataclasses.asdict(trait)), flush=True)
    work.mkdir(parents=True, exist_ok=True)
    np.savez(work / "traits.npz", **drawn)


@dataclasses.dataclass(frozen=True)
class Problem:
    """One trait of the cohort."""

    store: DosageStore
    training: np.ndarray
    test: np.ndarray
    covariates: np.ndarray
    values: np.ndarray
    genetic: np.ndarray
    records: dict[str, np.ndarray]
    trait: Trait
    scale: float | None
    """What the drawn effects per allele were multiplied by; None for the cohort's own trait, which doesn't say."""

    @property
    def kind(self) -> np.ndarray:
        return self.records["kind"]

    @classmethod
    @contextlib.contextmanager
    def open(cls, folder: Path, work: Path, trait: str, count: int | None) -> Iterator[Problem]:
        people = np.load(folder / "cohort" / "people.npz")
        traits = np.load(folder / "cohort" / "traits.npz" if trait == "quantitative" else work / "traits.npz")
        genetic = traits["genetic" if trait == "quantitative" else f"genetic_{trait}"]
        records = dict(np.load(folder / "cohort" / "records.npz"))
        with DosageStore.open(folder / "store") as store:
            yield cls(
                store=store, training=np.flatnonzero(people["training"])[:count], test=np.flatnonzero(~people["training"]), covariates=people["covariates"],
                values=traits[trait], genetic=genetic, records=records, trait=TRAITS.get(trait, Trait(causal=int(np.count_nonzero(records["effect"])))),
                scale=float(traits[f"scale_{trait}"]) if f"scale_{trait}" in traits else None,
            )

    def effect_scale(self) -> float:
        """What the drawn effects have to be multiplied by for the fit's unit, the log odds for a yes/no trait: ``scale``, for the cohort's own trait from
        the people outside the fit, since dosages are calibrated, so its genetic value has slope ``scale`` on them."""
        if self.scale is not None:
            return self.scale if self.trait.cases is None else self.scale * log_odds_per_liability(self.trait.cases)
        chosen, unscaled = np.flatnonzero(self.records["effect"]), np.zeros(self.test.size)
        for part, codes in codes_of(self.store, chosen, self.test):
            unscaled += self.records["effect"][chosen[part]] @ codes.astype(np.float64)
        return float(np.polyfit(unscaled / simulate.CODES_PER_ALLELE, self.genetic[self.test], 1)[0])

    def fitted(self, seed: int, orders: int | None = None) -> stage2_wiring.FittedModels:
        """The package's fit, with whatever stands in for its parts at the time."""
        covariates = np.column_stack([np.ones(self.training.size), self.covariates[self.training]])
        values = self.values[self.training][:, None]
        with tempfile.TemporaryDirectory(prefix="prior_regions_", ignore_cleanup_errors=True) as place:
            return stage2_wiring.fit_models(
                store=self.store, store_columns=self.training, covariates=covariates, covariate_columns=np.ones((1, covariates.shape[1]), dtype=bool),
                targets=values, training=np.ones(values.shape, dtype=bool), trait_types=[TraitType.BINARY if np.unique(values).size == 2 else TraitType.QUANTITATIVE],
                log_variance_offset=None, budget=detect_compute_budget(), work_dir=Path(place), seed=seed, draw_count=DRAW_COUNT, mode_orders=orders,
            )


class Seen(Exception):
    """Raised where the prior of all records is known, which ends the fit that made it."""


@dataclasses.dataclass(frozen=True)
class Whole:
    """The prior of all records, before anything is learned, and their rows in the store."""

    prior: ScaleMixturePrior
    rows: np.ndarray
    deviations: np.ndarray
    """Each record's standard deviation in the training people, in alleles."""
    columns: np.ndarray | None = None
    """The two columns of NUMBERS over all records; None where the prior is given."""

    def place(self, rows: np.ndarray) -> np.ndarray:
        place = np.searchsorted(self.rows, rows)
        if not np.array_equal(self.rows[np.minimum(place, self.rows.size - 1)], rows):
            raise ValueError("a sampled record isn't one of the whole fit's")
        return place

    def on(self, offset: np.ndarray, nodes: np.ndarray, floor: float, top: float) -> Whole:
        """The same records and columns on another lattice and from other log variances."""
        return dataclasses.replace(self, prior=scale_mixture_prior(
            class_index=self.prior.class_index, log_variance_offset=offset, annotation_design=self.prior.scale_design, annotation_groups=self.prior.annotation_groups,
            nodes=nodes, floor=floor, top=top,
        ))

    def with_numbers(self, numbers: np.ndarray, rows: np.ndarray, nodes: np.ndarray, floor: float, top: float) -> Whole:
        """From the log variances that ``numbers`` give all records, on the lattice made for ``rows``. A fit counts them from the largest it sees,
        which is another one among all records: the lattice moves by the difference."""
        offset = self.prior.log_variance_offset + self.columns @ numbers
        further = float(offset.max() - offset[self.place(rows)].max())
        return self.on(offset - offset.max(), nodes + further, floor + further, top + further)

    def part(self, rows: np.ndarray) -> ScaleMixturePrior:
        """The same prior over ``rows`` alone: their own lines of its columns, neither centred nor scaled again."""
        place = self.place(rows)
        classes = self.prior.class_index[place]
        return dataclasses.replace(
            self.prior, class_index=classes, class_rows=tuple(np.flatnonzero(classes == index) for index in range(self.prior.class_count)),
            log_variance_offset=self.prior.log_variance_offset[place], scale_design=self.prior.scale_design[place],
        )


@contextlib.contextmanager
def rows_seen() -> Iterator[dict[str, np.ndarray]]:
    """The store rows of the fit that is running, once its statistics are read."""
    seen: dict[str, np.ndarray] = {}
    load = stage2_wiring.load_statistics

    def loaded(place):
        statistics = load(place)
        seen["rows"], seen["deviations"] = np.array(statistics.active_rows, dtype=np.int64), np.array(statistics.scales) / simulate.CODES_PER_ALLELE
        return statistics

    with replaced(stage2_wiring, load_statistics=loaded):
        yield seen


def number_of(spread: float) -> str:
    """Which of NUMBERS is being learned: each has its own spread."""
    return NUMBERS[int(spread == STRUCTURAL_SPREAD)]


def whole_prior(problem: Problem, seed: int) -> Whole:
    build, kept = stage2_wiring.prior_over, {}

    def built(records, **arguments):
        kept["prior"] = build(records, **arguments)
        raise Seen

    columns = {}

    def unmoved(*, column, spread, **_arguments) -> float:
        columns[number_of(spread)] = column
        return 0.0

    with (
        rows_seen() as seen, replaced(stage2_wiring, prior_over=built, learned_shift=unmoved), contextlib.suppress(Seen),
    ):
        problem.fitted(seed)
    empty = np.zeros(seen["rows"].size)
    return Whole(kept["prior"], seen["rows"], seen["deviations"], np.column_stack([columns.get(name, empty) for name in NUMBERS]))


def true_law(whole: Whole, kind: np.ndarray, in_exon: np.ndarray, frequency: np.ndarray, trait: Trait, scale: float, without: str, acting: float | None = None) -> tuple[Whole, MixtureHyperparameters]:
    """The prior that ``simulate.causal_effects`` draws from, over the records of ``whole``, less the parts ``without`` names (the module's text), and
    with the share ``acting`` of all records in place of the true one."""
    weight = simulate.causal_weight(kind, in_exon)
    chance = np.minimum(1.0, trait.causal * weight / weight.sum())[whole.rows]
    kind, power = kind[whole.rows], (2.0 * frequency * (1.0 - frequency))[whole.rows] ** simulate.FREQUENCY_POWER
    size = np.square(np.where(kind >= STRUCTURAL, trait.structural, 1.0) * simulate.EFFECT_SCALE[kind])
    explained = np.sum(chance * size * power * np.square(whole.deviations))
    if without in ("classes", "flat"):
        chance, size = np.full(kind.size, chance.mean()), np.full(kind.size, chance @ size / chance.sum())
    elif without == "exons":
        chance = (np.bincount(kind, chance) / np.maximum(np.bincount(kind), 1))[kind]
    if without in ("frequency", "flat"):
        power = np.ones(kind.size)
    if acting is not None:
        chance = np.full(kind.size, acting)
    # Without a part of the law, the records still explain as much in all: only where it lies is unknown.
    size = size * (explained / np.sum(chance * size * power * np.square(whole.deviations)))
    log_variance = np.log(size * power * scale**2) + 2.0 * np.log(whole.deviations)
    chances, classes = np.unique(np.round(chance, 12), return_inverse=True)
    nodes = np.linspace(NO_EFFECT, 0.0, 5) + log_variance.max()
    prior = scale_mixture_prior(
        class_index=classes, log_variance_offset=log_variance - log_variance.max(), annotation_design=np.zeros((kind.size, 0)), annotation_groups=(),
        nodes=nodes, floor=nodes[0], top=nodes[-1],
    )
    weights = np.zeros((chances.size, nodes.size))
    weights[:, 0], weights[:, -1] = 1.0 - chances, chances
    return dataclasses.replace(whole, prior=prior, columns=None), density_hyperparameters(prior, weights)


def sampled(kind: np.ndarray, share: int, draw: int, svs: bool) -> np.ndarray:
    """The store rows of one in ``share`` of the regions. A draw's smaller samples are parts of its larger ones."""
    regions, rng = np.array_split(np.arange(kind.size), REGIONS), np.random.default_rng([SEED, draw])
    if svs:
        weight = np.array([np.count_nonzero(kind[region] >= STRUCTURAL) for region in regions])
        # The largest keys u^(1 / w) are a draw without replacement with chances in proportion to w (Efraimidis and Spirakis 2006).
        chosen = np.argsort(np.log(rng.random(REGIONS)) / np.maximum(weight, 0.5))[::-1][: REGIONS // share]
    else:
        # The first draw starts at a random region and each further one a region later: no two have a region in common.
        first = int(np.random.default_rng([SEED, 1]).integers(REGIONS)) + draw - 1
        chosen = np.arange(first % share, REGIONS, share)
    return np.sort(np.concatenate([regions[index] for index in chosen]))


@contextlib.contextmanager
def begun_open() -> Iterator[None]:
    """The annotated search from the end of the one before it, as in the package, but with these weights at OPEN instead of switched off."""
    embed = full_data_fit.embed_hyperparameters

    def opened(base, prior, hyperparameters) -> MixtureHyperparameters:
        start = embed(base, prior, hyperparameters)
        names = [block.name for block in prior.smoothing_blocks]
        linear = [name == "deviation location and width" or name.endswith("null space") or (name.startswith("annotation") and f"{name} null space" not in names) for name in names]
        return dataclasses.replace(start, log_smoothing=np.where(np.isinf(start.log_smoothing) & linear, OPEN, start.log_smoothing))

    with replaced(full_data_fit, embed_hyperparameters=opened):
        yield


@contextlib.contextmanager
def seconds_kept() -> Iterator[dict[str, list[float]]]:
    """Each phase's seconds, in their order, from the lines the package logs, and under ``solves`` those of each search inside its solves."""
    seconds: dict[str, list[float]] = {}
    said = progress.log

    def kept(line: str) -> None:
        said(line)
        if not line.startswith("timing: "):
            return
        _word, phase, value, _unit, *extra = line.split()
        seconds.setdefault(phase, []).append(float(value))
        if phase == "eb":
            seconds.setdefault("solves", []).append(float(dict(part.split("=") for part in extra)["solve"]))

    with replaced(progress, required=False, log=kept):
        yield seconds


@contextlib.contextmanager
def numbers_kept(whole: Whole, seen: dict[str, np.ndarray]) -> Iterator[np.ndarray]:
    """The two numbers a fit learns first, as they come. Its columns are those of all records, so that a number means the same there."""
    learn, found = stage2_wiring.learned_shift, np.zeros(len(NUMBERS))

    def shift(*, column, spread, **arguments) -> float:
        index = NUMBERS.index(number_of(spread))
        found[index] = learn(column=whole.columns[whole.place(seen["rows"]), index], spread=spread, **arguments)
        return found[index]

    with replaced(stage2_wiring, learned_shift=shift):
        yield found


def learned(problem: Problem, whole: Whole, rows: np.ndarray, form: str, seed: int) -> dict:
    """The prior learned on the store rows ``rows``, and what that took."""
    candidates, search, held = stage2_wiring.stage0_candidates, full_data_fit._mode_mixture, whole

    def built(_records, *, nodes, floor, top, **_arguments) -> ScaleMixturePrior:
        nonlocal held
        held = whole.with_numbers(kept, seen["rows"], nodes, floor, top)
        return held.part(seen["rows"])

    begun = time.perf_counter()
    with (
        rows_seen() as seen, numbers_kept(whole, seen) as kept, seconds_kept() as seconds, learning_watched() as watched, begun_open() if form == "open" else contextlib.nullcontext(),
        replaced(
            stage2_wiring, stage0_candidates=lambda *arguments: np.intersect1d(candidates(*arguments), rows), lattice_check=lambda *_arguments: UNMOVED,
            prior_over=built,
        ),
        replaced(full_data_fit, _mode_mixture=lambda *arguments, **options: search(*arguments, **(options | {"models": ()}))),
    ):
        fit = problem.fitted(seed)
    certificate, stages = fit.certificate, watched.stages
    loop, solves, curvature = (sum(seconds.get(name, [])) for name in ("eb", "solves", "curvature_form"))
    return {
        "hyperparameters": fit.hyperparameters[0], "whole": held,
        "row": {
            "numbers": dict(zip(NUMBERS, (kept + [FREQUENCY_SLOPE[0], 0.0]).tolist())),
            "records": int(seen["rows"].size), "structural": int(np.count_nonzero(problem.kind[seen["rows"]] >= STRUCTURAL)), "noise_learning": float(fit.noise_variance[0]),
            "seconds_learning": time.perf_counter() - begun, "seconds_search": loop, "seconds_solves": solves, "seconds_curvature": curvature,
            "seconds_prior": loop - solves - curvature, "phases": {name: [len(values), round(sum(values), 1)] for name, values in seconds.items()},
            "converged": bool(certificate.outer_criterion_met[0]), "never_tried": int(certificate.never_tried[0]), "untried": str(certificate.untried_weights[0]), "remaining_gain": float(certificate.remaining_gain[0]),
            "stages": [stage.outcomes[0][:160] for stage in stages], "bounds": [stage.bounds[0] for stage in stages],
            "weights": {
                block.name: float(weight) for block, weight in zip(whole.prior.smoothing_blocks, fit.hyperparameters[0].log_smoothing) if np.isfinite(weight)
            },
        },
    }


def solved(problem: Problem, whole: Whole, hyperparameters: MixtureHyperparameters, orders: int, seed: int, solution: Path) -> dict:
    """All records with the prior held, and how well the people outside the fit are predicted. ``solution`` gets the prior and the effects:
    a record of class c has the variance exp(log_scale + nodes) with the chances exp(log_density[c]), for its effect per standard deviation in
    the training people. ``mean_averaged`` are the effects in the same unit; ``mean``, ``variance``, ``omega`` (x'Wx over the noise, beyond the covariates),
    ``weights`` (W, one per training person, 1 for a measured trait), ``noise`` and ``bound`` are the first solution's, all from one state."""
    begin, search, lattice_of, single = stage2_wiring.fit_empirical_bayes, full_data_fit._mode_mixture, stage2_wiring.stage0_lattice, {}

    def built(_records, *, nodes, **_arguments) -> ScaleMixturePrior:
        nonlocal whole, hyperparameters
        lattice = whole.prior.log_variance_grid
        beyond_it = int(np.ceil((nodes[-1] - lattice[-1]) / (lattice[1] - lattice[0]) - 1e-6))
        if whole.columns is not None and beyond_it > 0:
            # The records outside the sample can reach further up than those the learned lattice was made for: each density goes on as it ends.
            learned_on, further = whole.prior, lattice[0] + (lattice[1] - lattice[0]) * np.arange(lattice.size + beyond_it)
            whole = whole.on(learned_on.log_variance_offset, further, learned_on.kernel_floor, float(further[-1]))
            hyperparameters = transfer_hyperparameters(learned_on, whole.prior, hyperparameters)
        return whole.prior

    def searched(main, *arguments, **options):
        noise = float(main.noise[0])
        single.update(mean=main.mean[:, 0].copy(), variance=main.variance[:, 0].copy(), omega=main.member_squares[:, 0] / noise, weights=main.weights[:, 0].copy(), noise=noise,
            bound=float(np.ravel(main.elbo)[0]))
        return search(main, *arguments, **options)

    begun = time.perf_counter()
    with (
        rows_seen() as seen,
        replaced(
            stage2_wiring, prior_over=built, lattice_check=lambda *_arguments: UNMOVED,
            fit_empirical_bayes=lambda **arguments: begin(**(arguments | {"starts": [hyperparameters]})), learned_shift=lambda **_arguments: 0.0,
            stage0_lattice=lambda statistics, column, noise, _offsets, *rest: lattice_of(statistics, column, noise, whole.prior.log_variance_offset, *rest),
        ),
        # The package averages a yes/no trait's score over the prior and one variance for every effect; here the prior is held.
        replaced(full_data_fit, _timed_hyperparameters=given_prior, _mode_mixture=searched, _average_priors=lambda _main, _statistics, _seed, mixture, *_peaks: mixture),
    ):
        fit = problem.fitted(seed, orders)
    seconds = time.perf_counter() - begun
    if not np.array_equal(seen["rows"], whole.rows):
        raise ValueError("the last solve has other records than the prior")
    scoring = fit.scoring[0]
    effects, scores = np.stack([single["mean"], scoring.coefficients]), np.zeros((2, problem.test.size))
    for part, codes in codes_of(problem.store, np.asarray(scoring.store_rows), problem.test):
        scores += (effects[:, part] / scoring.signed_scales[part]) @ (codes - ZERO_CODE)
    prior = whole.prior
    np.savez(
        solution, store_rows=np.asarray(scoring.store_rows), mean_averaged=scoring.coefficients, signed_scales=scoring.signed_scales, **single,
        nodes=prior.log_variance_grid, log_density=class_log_density(prior, hyperparameters.coefficients), class_index=prior.class_index, log_scale=log_scale(prior, hyperparameters.coefficients),
    )
    covariates = problem.covariates[problem.test]
    truth, outcome = beyond(covariates, problem.genetic[problem.test]), beyond(covariates, problem.values[problem.test])
    own = [score_beyond(covariates, score) for score in scores]

    def r2(score: np.ndarray, against: np.ndarray) -> float:
        return float(np.corrcoef(score, against)[0, 1] ** 2) if score.any() else 0.0

    return {
        "r2": r2(own[1], truth), "r2_single": r2(own[0], truth), "r2_trait": r2(own[1], outcome), "slope": float(own[1] @ truth / (own[1] @ own[1])) if own[1].any() else float("nan"),
        "expected_variance": float(prior_second_moment(prior, hyperparameters).sum()), "bound": single["bound"], "noise": float(fit.noise_variance[0]), "solutions": int(fit.certificate.mixture_components[0]), "seconds_last_solve": seconds,
    }


def fit(folder: Path, work: Path, trait: str, form: str, arms: list[str], people: int | None, orders: int) -> None:
    place = work / f"{trait}-{form}"
    place.mkdir(parents=True, exist_ok=True)
    with Problem.open(folder, work, trait, people) as problem:
        whole = None
        for arm in arms:
            row_file, prior_file = place / f"{arm.replace(':', '-')}.json", place / f"{arm.removesuffix(':again').replace(':', '-')}.npz"
            if row_file.exists():
                continue
            share, draw, *how = (*arm.split(":"), "")
            row = {"trait": trait, "form": form, "arm": arm, "people": int(problem.training.size), "orders": orders}
            seed = SEED
            try:
                if whole is None:
                    begun = time.perf_counter()
                    whole = whole_prior(problem, SEED)
                    print("WHOLE", json.dumps({"records": int(whole.rows.size), "nodes": whole.prior.grid_size, "seconds": time.perf_counter() - begun, "groups": [group.name for group in whole.prior.annotation_groups]}), flush=True)
                prior = whole
                if share in ("law", "mixture"):
                    scale = problem.effect_scale()
                    prior, hyperparameters = true_law(whole, problem.kind, problem.records["in_exon"], problem.records["frequency"], problem.trait, scale, *((draw, None) if share == "law" else ("flat", float(draw))))
                    seed = SEED + 1 if "again" in how else SEED
                    row |= {"scale": scale}
                elif share == "normal":
                    hyperparameters = log_normal_hyperparameters(whole.prior, float(draw), float(how[0]))
                elif "again" in how:
                    kept = np.load(prior_file)
                    prior = whole.on(kept["offset"], kept["nodes"], float(kept["reach"][0]), float(kept["reach"][1]))
                    hyperparameters, seed = MixtureHyperparameters(kept["coefficients"], kept["log_smoothing"]), SEED + 1
                else:
                    rows = np.arange(problem.kind.size) if int(share) == 1 else sampled(problem.kind, int(share), int(draw), "svs" in how)
                    found = learned(problem, whole, rows, form, seed)
                    hyperparameters, prior, row = found["hyperparameters"], found["whole"], row | found["row"]
                    theta = hyperparameters.coefficients[prior.prior.coefficient_size - prior.prior.scale_size :]
                    np.savez(
                        prior_file, coefficients=hyperparameters.coefficients, log_smoothing=hyperparameters.log_smoothing,
                        variance=prior_second_moment(prior.prior, hyperparameters).astype(np.float32), rows=whole.rows, class_index=whole.prior.class_index,
                        offset=prior.prior.log_variance_offset, nodes=prior.prior.log_variance_grid, reach=[prior.prior.kernel_floor, prior.prior.kernel_top],
                        **{f"shift_{group.name}": (whole.prior.scale_design[:, group.columns] @ theta[group.columns]).astype(np.float32) for group in whole.prior.annotation_groups},
                    )
                    print("LEARNED", json.dumps(row), flush=True)
                row |= solved(problem, prior, hyperparameters, orders, seed, row_file.with_name(f"{row_file.stem}-solution.npz"))
                row_file.write_text(json.dumps(row))
            except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError, MemoryError) as error:  # an arm without a result is a row too, and the others go on
                traceback.print_exc()
                row |= {"failed": f"{type(error).__name__}: {error}"[:300]}
            print("ROW", json.dumps(row | {"peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("traits", "fit"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("rest", nargs="*", metavar="TRAIT FORM ARM")
    parser.add_argument("--people", type=int)
    parser.add_argument("--orders", type=int, default=16)
    given = parser.parse_args()
    if given.step == "traits":
        draw_traits(given.folder, given.work)
    else:
        trait, form, *arms = given.rest
        fit(given.folder, given.work, trait, form, arms, given.people, given.orders)


if __name__ == "__main__":
    main()
