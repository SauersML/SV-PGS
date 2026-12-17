"""Step ``cohort``: covariates, targets and training sets over the cohort rows."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from all_of_us.config import ALL_ROWS_MODEL, WorkspaceConfig
from all_of_us.run import Run, write_json
from sv_pgs import probability_calibration
from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.cohort import AncestryPcs, TraitTable, build_cohort, pipeline_half_levels
from sv_pgs.config import TraitType
from sv_pgs.output_tables import read_table
from sv_pgs.sample_ids import ResearchId

SEX_COLUMN = "sex_at_birth_concept_id"
"""The categorical covariate the sample tables write one-hot, as ``sex_at_birth_concept_id_<concept>``."""
UNRECORDED_SEX = "unrecorded"


def trait_table(rows: Sequence[Mapping[str, str]], covariate_columns: Sequence[str]) -> TraitTable:
    """A sample table's targets and its own covariates (its metadata's ``covariate_columns``), keyed by person_id.

    Every covariate but sex at birth is numeric. Sex at birth is written one-hot; a person's level is
    the concept ID whose column is 1, or UNRECORDED_SEX where none is.
    """
    prefix = SEX_COLUMN + "_"
    numeric = [name for name in covariate_columns if name != SEX_COLUMN]
    levels: dict[str, str] = {}
    for row in rows:
        ones = [name[len(prefix):] for name, value in row.items() if name.startswith(prefix) and value == "1"]
        if len(ones) > 1:
            raise ValueError(f"person {row['person_id']} has two sex-at-birth levels.")
        levels[row["person_id"]] = ones[0] if ones else UNRECORDED_SEX
    return TraitTable(
        targets={row["person_id"]: float(row["target"]) for row in rows},
        numeric={name: {row["person_id"]: float(row[name]) for row in rows} for name in numeric},
        categorical={SEX_COLUMN: levels} if SEX_COLUMN in covariate_columns else {},
    )


def cohort_step(run: Run, directory: Path) -> dict[str, Any]:
    """Over the cohort rows: the covariates, one target column per trait (``cohort.build_cohort``), and every model's training,
    held-out and calibration rows."""
    config = run.config
    kept = read_table(run.output("samples") / "rows.tsv")
    trait_names = (*config.diseases, *config.traits)
    tables = {}
    for name in trait_names:
        metadata = json.loads((run.output("phenotypes") / f"{name}.tsv.metadata.json").read_text(encoding="utf-8"))
        tables[name] = trait_table(read_table(run.output("phenotypes") / f"{name}.tsv"), metadata["covariate_columns"])
    research_ids = [ResearchId(row["research_id"]) for row in kept]
    sources = [row["genotype_source"] for row in kept]
    cohort = build_cohort(
        research_ids,
        ancestry=AncestryPcs.read(config.ancestry),
        pipeline_half=pipeline_half_levels([row["half"] for row in kept], sources),
        genotype_source=sources,
        traits=tables,
    )
    folds = np.array([int(row["fold"]) for row in kept], dtype=np.int64)
    # The kinship components as family clusters 0..C-1, the resampling unit of the held-out tests.
    families = np.unique(np.array([int(row["family"]) for row in kept], dtype=np.int64), return_inverse=True)[1].astype(np.int64)
    # Per trait, one model per fold (trained without that fold, scored on it) and then the all-rows model (fold index
    # fold_count, which no person belongs to: it trains on every observed row and holds none out); a single split
    # (cross_fit false) fits only the test fold's model.
    trait_folds = config.model_folds()
    model_traits = np.repeat(np.arange(len(trait_names)), len(trait_folds))
    model_folds = np.tile(np.array(trait_folds, dtype=np.int64), len(trait_names))
    rows = _model_rows(config, cohort.targets, folds, families, model_traits, model_folds)
    np.savez(
        directory / "cohort.npz",
        research_ids=np.array([research_id.value for research_id in research_ids]),
        store_columns=np.array([int(row["store_column"]) for row in kept], dtype=np.int64),
        covariates=cohort.covariates,
        covariate_columns=cohort.covariate_columns,
        targets=cohort.targets,
        folds=folds,
        families=families,
        **rows,
        model_traits=model_traits,
        model_folds=model_folds,
    )
    trait_types = [TraitType.BINARY.value] * len(config.diseases) + [TraitType.QUANTITATIVE.value] * len(config.traits)
    fold_names = {fold: ALL_ROWS_MODEL if fold == config.fold_count else f"fold{fold}" for fold in trait_folds}
    write_json(
        directory / "cohort.json",
        {
            "covariate_names": list(cohort.covariate_names),
            "trait_names": list(trait_names),
            "trait_types": trait_types,
            "model_names": [f"{trait_names[trait]}/{fold_names[fold]}" for trait, fold in zip(model_traits.tolist(), model_folds.tolist())],
            "ancestry": [row["ancestry"] for row in kept],
            "half": [row["half"] for row in kept],
        },
    )
    return {
        "rows": len(kept),
        "fit_rows": int(rows["training"].any(axis=1).sum()),
        "covariates": {
            trait: [name for name, used in zip(cohort.covariate_names, cohort.covariate_columns[index]) if used]
            for index, trait in enumerate(trait_names)
        },
        "models": int(model_traits.shape[0]),
    }


def development_calibration(
    training: BoolArray, model_traits: I64Array, model_folds: I64Array, disease_count: int, families: I64Array, fraction: float, seed: int,
) -> BoolArray:
    """Each disease model's reserved calibration rows (``probability_calibration.calibration_mask``): whole families of its
    development rows, so disjoint from its training and evaluation rows. The families are drawn once for all diseases of a fold, from
    everyone whom one of them develops on, so no disease trains on people another reserves and they can share the fit's store passes."""
    calibration = np.zeros_like(training)
    disease_models = np.flatnonzero(np.asarray(model_traits) < disease_count)
    for fold in np.unique(model_folds[disease_models]):
        models = disease_models[model_folds[disease_models] == fold]
        reserved = probability_calibration.calibration_mask(training[:, models].any(axis=1), families, fraction, [seed, int(fold)])
        calibration[:, models] = training[:, models] & reserved[:, None]
    return calibration


def _model_rows(
    config: WorkspaceConfig, targets: F64Array, folds: I64Array, families: I64Array, model_traits: I64Array, model_folds: I64Array,
) -> dict[str, BoolArray]:
    """Each model's training, held-out and calibration rows [rows, models]: its trait's observed rows outside its fold less
    its disease's calibration families, those in its fold, and those families'."""
    observed = np.isfinite(targets)[:, model_traits]
    held_out = observed & (folds[:, None] == model_folds)
    training = observed & ~held_out
    calibration = development_calibration(training, model_traits, model_folds, len(config.diseases), families, config.calibration_fraction, config.seed)
    return {"training": training & ~calibration, "held_out": held_out, "calibration": calibration}


@dataclass(frozen=True, slots=True)
class Cohort:
    research_ids: tuple[str, ...]
    store_columns: I64Array
    covariates: F64Array
    covariate_names: tuple[str, ...]
    covariate_columns: BoolArray
    targets: F64Array
    folds: I64Array
    families: I64Array
    training: BoolArray
    held_out: BoolArray
    model_traits: I64Array
    model_folds: I64Array
    model_names: tuple[str, ...]
    trait_names: tuple[str, ...]
    trait_types: tuple[TraitType, ...]
    ancestry: tuple[str, ...]
    half: tuple[str, ...]
    calibration: BoolArray

    @property
    def fit_rows(self) -> BoolArray:
        return np.asarray(self.training.any(axis=1))

    def trait_models(self, trait: int) -> I64Array:
        """The models of one trait, in model order: its fold models, then its all-rows model."""
        return np.flatnonzero(self.model_traits == trait)

    def all_rows_model(self, trait: int) -> int:
        """The released model of one trait, the last of its models: the all-rows model (ALL_ROWS_MODEL) when
        cross-fitting, else the single split's one model, trained on every fold but the test fold."""
        return int(self.trait_models(trait)[-1])

    def evaluated_folds(self, trait: int, fold_count: int) -> tuple[int, ...]:
        """The folds a trait's held-out predictions cover: those its fold models leave out (never the all-rows model's)."""
        return tuple(sorted(int(fold) for fold in self.model_folds[self.model_traits == trait] if fold < fold_count))


def read_cohort(run: Run) -> Cohort:
    """The cohort step's cohort, as every later step reads it."""
    directory = run.output("cohort")
    arrays = np.load(directory / "cohort.npz")
    named = {name: arrays[name] for name in arrays.files if name != "research_ids"}
    names = {name: tuple(values) for name, values in json.loads((directory / "cohort.json").read_text(encoding="utf-8")).items()}
    names["trait_types"] = tuple(map(TraitType, names["trait_types"]))
    return Cohort(research_ids=tuple(arrays["research_ids"].tolist()), **named, **names)
