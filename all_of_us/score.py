"""Step ``score``: every model's genetic scores for the whole cohort."""

from __future__ import annotations

from dataclasses import dataclass
import dataclasses
import json
import logging
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from all_of_us import held_out_comparison
from all_of_us.config import ARMS
from all_of_us.direct_sv import final_store
from all_of_us.fit import checked_trait_model, saved_model, structural_records
from all_of_us.people import Cohort, read_cohort
from all_of_us.probability_calibration import FrozenCalibration
from all_of_us.run import BATCHES, Run, write_json
from sv_pgs._typing import F64Array
from sv_pgs.artifact import NonFinitePredictions, model_part
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore
from sv_pgs.finished import Unit, facts
from sv_pgs.model_acceptance import failures, require_scorable, unscorable_codes
from sv_pgs.progress import timing

LOGGER = logging.getLogger(__name__)

STRUCTURAL_PART = "structural"
"""The name suffix of an all-rows model's structural part (``artifact.model_part`` on ``structural_records``), whose
genetic score the score step writes beside the model's own for the effects step's variance decomposition."""


@dataclass(frozen=True, slots=True)
class Scores:
    """The score step's arrays: ``genetic_mean`` [arms, cohort rows, models]; each person's own-fold held-out values [arms, cohort
    rows, traits], NaN without one; and of the ``with_sv`` arm the structural part's score, by each trait's all-rows model
    (``structural_genetic``) and by each person's own-fold model (``held_out_structural``) [cohort rows, traits]."""

    genetic_mean: F64Array
    held_out_linear_predictor: F64Array
    held_out_genetic: F64Array
    structural_genetic: F64Array
    held_out_calibrated_logits: F64Array
    held_out_structural: F64Array


def score_batches(model_bytes: Sequence[int], host_bytes: int) -> list[range]:
    """Consecutive runs of the saved models, each at least one, whose files together hold at most a quarter of ``host_bytes``: they
    are loaded together and scored from one read of the store, and the scorer's plan and accumulators take the rest."""
    batches: list[range] = []
    start, held = 0, 0
    for position, size in enumerate(model_bytes):
        if size > host_bytes:
            raise MemoryError(f"saved model {position} exceeds the host budget before it is loaded.")
        # The host shared four ways: the loaded models, the scorer's per-model plan positions, its accumulators, and its read-ahead buffers.
        if position > start and held + size > host_bytes // 4:
            batches.append(range(start, position))
            start, held = position, 0
        held += size
    if start < len(model_bytes):
        batches.append(range(start, len(model_bytes)))
    return batches


def _array_bytes(value: Any) -> int:
    """Bytes of the distinct NumPy allocations reachable from ``value``, counting each owning allocation once: model subsets share
    arrays, and a view keeps its whole parent alive. A draw law counts by its parameters, not its draws."""
    seen: set[int] = set()

    def size(item: Any) -> int:
        if isinstance(item, np.ndarray):
            while isinstance(item.base, np.ndarray):
                item = item.base
            if id(item) in seen:
                return 0
            seen.add(id(item))
            return int(item.nbytes)
        if dataclasses.is_dataclass(item):
            return sum(size(getattr(item, field.name)) for field in dataclasses.fields(item))
        if isinstance(item, Mapping):
            return sum(size(part) for part in item.values())
        if isinstance(item, (tuple, list)):
            return sum(size(part) for part in item)
        return 0

    return size(value)


def _prediction_budget(budget: ComputeBudget, cohort: Cohort, models: Sequence[Any], held: Any) -> ComputeBudget:
    """What the host has left for scoring beside the arrays already ``held``, the loaded models, the scorer's plan (a
    concatenation, a unique copy, the union and the models' positions) and the prediction's covariates and linear predictors:
    half of it, since the scorer and the store's reader each keep a ledger of their own."""
    scorings = [scoring for model in models for scoring in model.scoring]
    # Four plan arrays at peak (concatenation, unique work, union, positions), and four caller arrays per scoring column (linear variances, linear predictor,
    # predictive mean, predictive variance).
    plan_bytes = 4 * sum(scoring.store_rows.nbytes for scoring in scorings)
    wrapper_bytes = np.dtype(np.float64).itemsize * cohort.store_columns.size * (len(scorings) + cohort.covariates.shape[1])
    remaining = budget.host_bytes - _array_bytes((cohort, models, held)) - plan_bytes - wrapper_bytes
    if remaining <= 0:
        raise MemoryError("loaded models and prediction arrays leave no host memory for scoring; use a smaller model batch.")
    return dataclasses.replace(budget, host_bytes=remaining // 2)


def _fit_verdicts(run: Run, cohort: Cohort, unscorable: bool, arms: Sequence[str] = ARMS) -> dict[str, list[str]]:
    """From the fit records of ``arms``: with ``unscorable`` the traits that cannot be scored
    (``model_acceptance.unscorable_codes``), else those with an uncertified fit, each with its arms and their models' fatal
    codes. An unscorable model in either arm takes its trait out of every table. An uncertified trait is scored and reported,
    since held-out accuracy measures a fit whatever its convergence."""
    found: dict[str, list[str]] = {}
    for arm in arms:
        for trait_name in cohort.trait_names:
            record = saved_model(run, arm, trait_name).record()
            if record is None:
                raise FileNotFoundError(f"the fit step holds no whole {arm} model of {trait_name}.")
            verdict = record["values"]["acceptance"]
            codes = unscorable_codes(verdict) if unscorable else sorted({issue["code"] for issue in verdict["issues"] if issue["severity"] == "fatal"})
            if codes:
                found.setdefault(trait_name, []).append(f"{arm} ({', '.join(codes)})")
    return found


SCORE_COLUMNS = ("linear_predictor", "genetic_mean", "structural_mean")
"""What the score step keeps of every model of each arm: posterior means, which draw nothing. ``structural_mean`` is the part of
a ``with_sv`` model's genetic score that its structural records carry, and NaN in the other arm."""
ARM_SCORES = "arm.json"
"""An arm's record in the score step (``arm_scores``)."""


def batch_unit(directory: Path, step_key: str, arm: str, **named: Any) -> Unit:
    """The unit of what ``named`` tells of ``arm`` in the score or effects step's ``directory``, whose key is ``step_key``. It holds
    individual scores or per-record effects, under the same access rules as the step's own files."""
    return Unit.named(directory / BATCHES / arm, facts({"step": step_key, "arm": arm, **named}))


def arm_scores(directory: Path, step_key: str, arm: str, traits: Sequence[str], shape: Sequence[int]) -> Unit:
    """The record of one arm's scores in the score step's ``directory``, keyed by the step, the arm, its scored ``traits`` and
    the [cohort rows, models] ``shape``: the arm's batches in the order they were made, each by its traits, its traits whose
    predictions were not finite, and how many batches were tried. Written once every batch of the arm is."""
    return batch_unit(directory, step_key, arm, traits=list(traits), shape=list(shape))


def scored_traits(run: Run, cohort: Cohort, arm: str) -> list[int]:
    """The traits ``arm``'s fit can score by its own records (``_fit_verdicts``), in cohort order. An arm's part is made before
    the other arm's fit has a verdict, so a trait only the other arm cannot score is scored here, and the step leaves it out when
    it joins the arms."""
    unscorable = _fit_verdicts(run, cohort, unscorable=True, arms=(arm,))
    return [trait for trait, name in enumerate(cohort.trait_names) if name not in unscorable]


def _models_of(cohort: Cohort, traits: Sequence[int]) -> list[int]:
    return [int(model) for trait in traits for model in cohort.trait_models(trait)]


def score_batch(directory: Path, step_key: str, cohort: Cohort, arm: str, traits: Sequence[int]) -> Unit:
    """The unit in the score step's ``directory`` of one batch of ``arm``'s models, those of ``traits``: their
    SCORE_COLUMNS [cohort rows, models]."""
    return batch_unit(
        directory, step_key, arm, traits=[cohort.trait_names[trait] for trait in traits], models=_models_of(cohort, traits),
        columns=list(SCORE_COLUMNS), shape=[cohort.store_columns.size, len(cohort.model_names)],
    )


def opened_store(run: Run) -> DosageStore:
    """The final store (``final_store``), opened once a driver for the score and effects steps, and closed with the run
    (``run_pipeline``)."""
    if run.store is None:
        run.store = DosageStore.open(final_store(run))
    return run.store


def _score_models(run: Run, cohort: Cohort, arm: str, traits: Sequence[int], held: Any, unit: Unit) -> None:
    """Score ``arm``'s models of ``traits``, and the structural part of each ``with_sv`` one, from one read of the store beside
    the arrays already ``held``, and keep them as ``unit``. A score that is not finite raises NonFinitePredictions."""
    store = opened_store(run)
    started = time.perf_counter()
    models = [checked_trait_model(run, cohort, arm, trait, saved_model(run, arm, cohort.trait_names[trait]).place) for trait in traits]
    for model in models:
        require_scorable(model)
    count = sum(len(model.model_names) for model in models)
    if arm == "with_sv":
        structural = structural_records(store.variant_table)
        models += [model_part(model, name, structural, f"{name}/{STRUCTURAL_PART}") for model in models for name in model.model_names]
    budget = _prediction_budget(run.budget, cohort, models, held)
    loaded = time.perf_counter()
    prediction = run.bindings.predict(models, store, cohort.store_columns, cohort.covariates[:, 1:], budget)
    # Production prediction checks its arrays too; every binding obeys the same contract.
    linear, genetic = (np.asarray(values, dtype=np.float64) for values in (prediction.linear_predictor, prediction.genetic))
    if not linear.shape == genetic.shape == (cohort.store_columns.size, sum(len(model.model_names) for model in models)):
        raise ValueError("misaligned prediction columns")
    if not (np.all(np.isfinite(linear)) and np.all(np.isfinite(genetic))):
        raise NonFinitePredictions("the predictions are not finite.")
    predicted = time.perf_counter()
    parts = genetic[:, count:] if arm == "with_sv" else np.full((genetic.shape[0], count), np.nan)
    with unit.make() as folder:
        np.savez(folder / "predictions.npz", **dict(zip(SCORE_COLUMNS, (linear[:, :count], genetic[:, :count], parts))))
    timing("score_batch", time.perf_counter() - started, models=len(traits), load=loaded - started, predict=predicted - loaded)


def _score_columns(cohort: Cohort, arms: Sequence[str]) -> dict[str, F64Array]:
    """SCORE_COLUMNS, each [arms, cohort rows, models] and NaN until a model is scored (``_arm_scores``)."""
    return {name: np.full((len(arms), cohort.store_columns.size, len(cohort.model_names)), np.nan) for name in SCORE_COLUMNS}


def _arm_scores(run: Run, directory: Path, step_key: str, cohort: Cohort, arm: str, columns: Mapping[str, F64Array]) -> dict[str, Any]:
    """Write one arm's scores into its ``columns`` [cohort rows, models], and return its record (``arm_scores``). As many traits
    share a read of the store as the host's memory holds models (``score_batches``); a batch that does not fit after all, or has
    a score that is not finite, is made again a trait at a time. Whole batches are kept and the record lists them, so a later driver
    joins them without the store. Each arm is batched alone, so two jobs of one arm each give the same values as one of both.

    A trait whose fit failed is named in the log with the fit's reasons. They can count people, so no table repeats them."""
    begun = time.perf_counter()
    traits = scored_traits(run, cohort, arm)
    for trait in sorted(set(range(len(cohort.trait_names))) - set(traits)):
        fitted = saved_model(run, arm, cohort.trait_names[trait]).record()["values"]
        reasons = zip(fitted["models"], failures(fitted["refusals"], len(fitted["models"])))
        LOGGER.error(
            "workspace pipeline: %s FAILED in the %s arm and is neither scored nor reported; %s",
            cohort.trait_names[trait], arm, "; ".join(f"{model}: {reason}" for model, reason in reasons if reason),
        )
    scored = arm_scores(directory, step_key, arm, [cohort.trait_names[trait] for trait in traits], (cohort.store_columns.size, len(cohort.model_names)))
    plan = None if scored.record() is None else json.loads((scored.place / ARM_SCORES).read_text(encoding="utf-8"))
    if plan is None:
        folders = [saved_model(run, arm, cohort.trait_names[trait]).place for trait in traits]
        sizes = [sum(path.stat().st_size for path in folder.iterdir()) for folder in folders]
        batches = [[traits[position] for position in batch] for batch in score_batches(sizes, run.budget.host_bytes)]
    else:
        batches = [[cohort.trait_names.index(name) for name in batch] for batch in plan["batches"]]
    invalid = [] if plan is None else list(plan["invalid_predictions"])
    made: list[list[str]] = []
    reused = 0
    for batch in batches:
        names = [cohort.trait_names[trait] for trait in batch]
        unit = score_batch(directory, step_key, cohort, arm, batch)
        if unit.record() is not None:
            reused += 1
        else:
            try:
                _score_models(run, cohort, arm, batch, columns, unit)
            except (MemoryError, NonFinitePredictions) as error:
                if len(batch) > 1:
                    batches.extend([trait] for trait in batch)
                elif isinstance(error, MemoryError):
                    raise
                else:
                    invalid += names
                continue
        with np.load(unit.place / "predictions.npz", allow_pickle=False) as arrays:
            for name, values in columns.items():
                values[:, _models_of(cohort, batch)] = arrays[name]
        made.append(names)
    outcome = {"batches": made, "invalid_predictions": invalid, "prediction_batches": len(batches) if plan is None else plan["prediction_batches"]}
    if outcome != plan:
        with scored.make() as folder:
            write_json(folder / ARM_SCORES, outcome)
    # A driver that joins arms scored by their own jobs has only these lines in its score step.
    timing("score_arm", time.perf_counter() - begun, arm=arm, models=len(_models_of(cohort, traits)), batches=len(batches), reused=reused)
    return outcome


def _own_fold(cohort: Cohort, values: F64Array) -> F64Array:
    """Each person's value by the model of their trait that held them out [arms, cohort rows, traits], NaN without one, from
    every model's ``values`` [arms, cohort rows, models]."""
    own = np.full((*values.shape[:2], len(cohort.trait_names)), np.nan)
    for model, trait in enumerate(cohort.model_traits.tolist()):
        rows = cohort.held_out[:, model]
        own[:, rows, trait] = values[:, rows, model]
    return own


def _calibrated_logits(
    run: Run, cohort: Cohort, linear_predictor: F64Array, quarantined: Mapping[str, Any],
) -> tuple[F64Array, list[dict[str, Any]], dict[str, list[str]]]:
    """The disease models' ``linear_predictor`` calibrated on their reserved families, NaN elsewhere; each calibration; and the
    arms of every model whose reserved families give no finite one."""
    logits = np.full_like(linear_predictor, np.nan)
    calibrators: list[dict[str, Any]] = []
    uncalibrated: dict[str, list[str]] = {}
    for model, trait in enumerate(cohort.model_traits.tolist() if run.config.calibration_fraction else ()):
        if cohort.trait_types[trait] != TraitType.BINARY or cohort.trait_names[trait] in quarantined:
            continue
        reserved = cohort.calibration[:, model]
        if np.any(reserved & (cohort.training[:, model] | cohort.held_out[:, model])):
            raise ValueError("Calibration overlaps training or evaluation")
        for index, arm in enumerate(ARMS):
            try:
                calibration = FrozenCalibration.fit(linear_predictor[index, reserved, model], cohort.targets[reserved, trait])
            except held_out_comparison.RecalibrationSeparationError as error:
                LOGGER.warning("workspace pipeline: %s has no probabilities in %s: %s", cohort.model_names[model], arm, error)
                uncalibrated.setdefault(cohort.model_names[model], []).append(arm)
                continue
            logits[index, :, model] = calibration.logits(linear_predictor[index, :, model])
            calibrators.append({"arm": arm, "model": cohort.model_names[model], **dataclasses.asdict(calibration),
                                "source": "independent_development_families", "evaluation_labels_used": False})
    return logits, calibrators, uncalibrated


def reported_traits(run: Run, cohort: Cohort, arm: str) -> list[int]:
    """The traits whose scores by ``arm``, all made, are finite, in cohort order."""
    traits = scored_traits(run, cohort, arm)
    shape = (cohort.store_columns.size, len(cohort.model_names))
    scored = arm_scores(run.output("score"), run.keys["score"], arm, [cohort.trait_names[trait] for trait in traits], shape)
    if scored.record() is None:
        raise ValueError(f"the score step holds no record of the {arm} scores.")
    invalid = json.loads((scored.place / ARM_SCORES).read_text(encoding="utf-8"))["invalid_predictions"]
    return [trait for trait in traits if cohort.trait_names[trait] not in invalid]


def score_step(run: Run, directory: Path) -> dict[str, Any] | None:
    """Every model of both arms scored for the whole cohort (``_arm_scores``), each person's own-fold values, and the diseases'
    calibrated logits. The summary names the traits without scores (``quarantined``: ``_fit_verdicts``' unscorable ones and
    those with predictions that are not finite), the ``uncertified`` ones, scored like the rest, and the ``uncalibrated``
    disease models, whose logits stay NaN. A run of some arms scores those, so the driver that joins the arms needs no store."""
    step_key = run.keys["score"]
    cohort = read_cohort(run)
    if run.arms != ARMS:
        columns = _score_columns(cohort, run.arms)
        for index, arm in enumerate(run.arms):
            _arm_scores(run, directory, step_key, cohort, arm, {name: values[index] for name, values in columns.items()})
        return None
    unscorable = _fit_verdicts(run, cohort, unscorable=True)
    quarantined = {name: list(arms) for name, arms in unscorable.items()}
    uncertified = {name: arms for name, arms in _fit_verdicts(run, cohort, unscorable=False).items() if name not in unscorable}
    for trait_name, arms in uncertified.items():
        LOGGER.warning("workspace pipeline: %s is scored and reported, uncertified: %s", trait_name, "; ".join(arms))
    columns = _score_columns(cohort, ARMS)
    prediction_batches = 0
    for index, arm in enumerate(ARMS):
        outcome = _arm_scores(run, directory, step_key, cohort, arm, {name: values[index] for name, values in columns.items()})
        for trait_name in outcome["invalid_predictions"]:
            if trait_name not in unscorable:
                quarantined.setdefault(trait_name, []).append(f"{arm} (invalid_predictions)")
                uncertified.pop(trait_name, None)
        prediction_batches += outcome["prediction_batches"]
    # Every comparison needs the trait in both arms, so one arm without it takes the other's scores along.
    for values in columns.values():
        values[:, :, _models_of(cohort, [cohort.trait_names.index(name) for name in quarantined])] = np.nan
    reported = [trait for trait, name in enumerate(cohort.trait_names) if name not in quarantined]
    models = len(ARMS) * len(_models_of(cohort, reported))
    LOGGER.info("workspace pipeline: the arms' %d reported models were scored in %d prediction batches", models, prediction_batches)
    linear_predictor, genetic_mean = columns["linear_predictor"], columns["genetic_mean"]
    calibrated_logits, calibrators, uncalibrated = _calibrated_logits(run, cohort, linear_predictor, quarantined)
    write_json(directory / "calibrators.json", calibrators)
    structural = columns["structural_mean"][ARMS.index("with_sv")]
    np.savez(
        directory / "predictions.npz",
        arms=np.array(ARMS),
        model_names=np.array(cohort.model_names),
        linear_predictor=linear_predictor,
        genetic_mean=genetic_mean,
        held_out_linear_predictor=_own_fold(cohort, linear_predictor),
        held_out_genetic=_own_fold(cohort, genetic_mean),
        structural_genetic=structural.take([cohort.all_rows_model(trait) for trait in range(len(cohort.trait_names))], axis=1),
        held_out_structural=_own_fold(cohort, structural[None])[0],
        calibrated_logits=calibrated_logits,
        held_out_calibrated_logits=_own_fold(cohort, calibrated_logits),
    )
    return {
        "arms": list(ARMS), "models": models, "prediction_batches": prediction_batches, "scored_rows": int(cohort.store_columns.size),
        "quarantined": quarantined, "uncertified": uncertified, "uncalibrated": uncalibrated,
    }


def read_scores(run: Run) -> Scores:
    arrays = np.load(run.output("score") / "predictions.npz")
    if tuple(str(arm) for arm in arrays["arms"]) != ARMS:
        raise ValueError("the score step's arms are not this driver's.")
    if tuple(str(name) for name in arrays["model_names"]) != read_cohort(run).model_names:
        raise ValueError("the score step's model names or order differ from the cohort's.")
    return Scores(**{field.name: arrays[field.name] for field in dataclasses.fields(Scores)})
