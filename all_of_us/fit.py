"""Step ``fit``: every trait's models in both arms."""

from __future__ import annotations

from collections import Counter
import dataclasses
import functools
import glob
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from all_of_us.config import ARMS, ARM_KEEPS_STRUCTURAL, KEY_HINTS, WorkspaceConfig
from all_of_us.direct_sv import ROW_SOURCE, ROW_SOURCES, final_measurement_model, final_store
from all_of_us.mirror import fetch_restart
from all_of_us.people import Cohort, read_cohort
from all_of_us.run import KEY_FILE, RESTART_DIRECTORY, Run, StepPart, remove_own, write_json
from sv_pgs import fit_model
from sv_pgs._typing import BoolArray, F64Array
from sv_pgs.artifact import cohort_digest, model_subset, sites_digest
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.dosage_store import CODES_PER_DOSAGE, DosageStore, VARIANT_CLASSES, VARIANT_CLASS_LEGEND, VariantTable
from sv_pgs.fit_model import FitRequest
from sv_pgs.model_acceptance import acceptance
from sv_pgs.phase_timer import GB, timing
from sv_pgs.units import empty
from sv_pgs.variant_typing import COMMUNITY_SV_MINIMUM_LENGTH
from sv_pgs.warm_seeds import Seed, read_seeds

LOGGER = logging.getLogger(__name__)


def structural_lengths(lengths: F64Array) -> BoolArray:
    """COMMUNITY_SV_MINIMUM_LENGTH and longer, or unknown (NaN), which only a symbolic record's length is."""
    return ~(lengths < COMMUNITY_SV_MINIMUM_LENGTH)


def structural_records(table: VariantTable) -> BoolArray:
    """Whether each store record is structural: its typed length (the store's ``sv_length``) is one of a structural record
    (``structural_lengths``), it is a copy number, or it is a direct read-based row (ROW_SOURCE), whatever its length."""
    if "sv_length" not in table.annotations:
        raise ValueError("the store has no sv_length column, so its structural records cannot be told apart for the arms.")
    lengths = np.asarray(table.annotations["sv_length"], dtype=np.float64)
    structural = structural_lengths(lengths) | (np.asarray(table.variant_class) == VARIANT_CLASSES.index(VariantClass.COPY_NUMBER))
    if ROW_SOURCE in table.annotations:
        if tuple(table.annotation_legends.get(ROW_SOURCE, ())) != ROW_SOURCES:
            raise ValueError(f"the store's {ROW_SOURCE} legend is not {ROW_SOURCES}.")
        structural |= np.asarray(table.annotations[ROW_SOURCE]) == ROW_SOURCES.index("direct")
    return structural


_COMPLEMENT = str.maketrans("ACGT", "TGCA")
_ALLELE_ID = re.compile(r"[^:]+:[0-9]+:([ACGTacgt]+):([ACGTacgt]+)")
"""A record ID that names its alleles: CHROM:POS:REF:ALT."""


def listed_sites(table: VariantTable, path: str | Path) -> BoolArray:
    """Whether each record is a single-base substitution at a site of the list at ``path`` (``WorkspaceConfig.
    fit_variant_sites``): a tab-separated file, one site a line under a header naming its columns chromosome (the
    autosome's number), position (in the store's build), allele_a and allele_b. A record whose ID names its alleles
    (``_ALLELE_ID``) matches a site only with the site's two alleles, in either order or both complemented (a list
    lifted over from another build can hold a site on the other strand); a record whose ID does not name them matches
    on its chromosome and position alone."""
    sites = pd.read_csv(path, sep="\t", usecols=["chromosome", "position", "allele_a", "allele_b"], dtype={"chromosome": np.int64, "position": np.int64, "allele_a": str, "allele_b": str})
    position = np.asarray(table.position, dtype=np.int64)
    rows = np.flatnonzero((np.asarray(table.ref_length) == 1) & (np.asarray(table.alt_length) == 1) & np.isin(position, sites["position"].to_numpy()))
    candidates = pd.DataFrame({"row": rows, "chromosome": np.asarray(table.chromosome, dtype=np.int64)[rows], "position": position[rows]})
    matched = candidates.merge(sites, on=["chromosome", "position"])
    listed = np.zeros(table.variant_count, dtype=bool)
    named = 0
    for row, identifier, first, second in zip(matched["row"].tolist(), table.variant_ids(matched["row"].to_numpy()), matched["allele_a"], matched["allele_b"]):
        alleles = _ALLELE_ID.fullmatch(identifier)
        if alleles is None:
            listed[row] = True
            continue
        named += 1
        pair = (first.upper(), second.upper())
        listed[row] |= frozenset(allele.upper() for allele in alleles.groups()) in (frozenset(pair), frozenset(allele.translate(_COMPLEMENT) for allele in pair))
    LOGGER.info(
        "workspace pipeline: %d records are at %d listed sites (%d of the %d at a listed site's position matched on their ID's alleles, the rest on position)",
        int(listed.sum()), sites.shape[0], named, matched.shape[0],
    )
    return listed


def region_records(table: VariantTable, region: tuple[int, int, int]) -> BoolArray:
    """Whether each record lies in ``region`` (``WorkspaceConfig.fit_region``): on its chromosome, with its position (the
    record's POS in the store's build; a structural record's first base) from the region's first to its last position."""
    chromosome, first, last = region
    position = np.asarray(table.position, dtype=np.int64)
    return (np.asarray(table.chromosome, dtype=np.int64) == chromosome) & (position >= first) & (position <= last)


def fit_filtered(
    table: VariantTable, sample_count: int, log_reliability: F64Array, minimum_frequency: float, minimum_r2: float, variant_sites: str | Path | None = None,
    region: tuple[int, int, int] | None = None,
) -> F64Array:
    """``log_reliability`` with -inf on every record the fit leaves out: one below the floor of minor allele frequency (from its
    code sums) or of reliability, one that is neither structural nor at a site of ``variant_sites``, and one outside ``region``. A
    copy number has no allele frequency: it is kept where its variance in copies reaches 2f(1 - f), an allele's at the floor f
    under Hardy-Weinberg. A region's kept records are logged by class."""
    kept = np.ones(np.asarray(table.sum_code).shape[0], dtype=bool)
    if minimum_frequency > 0.0:
        sums = np.asarray(table.sum_code).astype(np.int64)
        frequency = sums / (2.0 * CODES_PER_DOSAGE * sample_count)
        common = np.minimum(frequency, 1.0 - frequency) >= minimum_frequency
        copies = np.asarray(table.variant_class) == VARIANT_CLASSES.index(VariantClass.COPY_NUMBER)
        codes = sample_count * np.asarray(table.codes_per_unit)[copies].astype(np.int64)
        variance = (sample_count * np.asarray(table.sum_code2)[copies].astype(np.int64) - sums[copies] * sums[copies]) / (codes * codes)
        common[copies] = variance >= 2.0 * minimum_frequency * (1.0 - minimum_frequency)
        kept &= common
    if minimum_r2 > 0.0:
        kept &= np.asarray(log_reliability, dtype=np.float64) >= np.log(minimum_r2)
    if variant_sites is not None:
        kept &= structural_records(table) | listed_sites(table, variant_sites)
    if region is not None:
        kept &= region_records(table, region)
    LOGGER.info(
        "workspace pipeline: the fit keeps %d of %d records (minor allele frequency >= %g, r^2 >= %g, sites %s, region %s)",
        int(kept.sum()), kept.shape[0], minimum_frequency, minimum_r2, "all" if variant_sites is None else variant_sites,
        "none" if region is None else "chr{}:{}-{}".format(*region),
    )
    if region is not None:
        classes = Counter(
            f"{VARIANT_CLASS_LEGEND[code]} {'structural' if structural else 'short'}"
            for code, structural in zip(np.asarray(table.variant_class)[kept].tolist(), structural_records(table)[kept].tolist())
        )
        LOGGER.info(
            "workspace pipeline: the fit region chr%d:%d-%d keeps %s", *region, ", ".join(f"{count} {name}" for name, count in sorted(classes.items())),
        )
        if not classes:
            raise ValueError("the fit region chr{}:{}-{} holds no record the fit keeps; its positions are in the store's build.".format(*region))
    return np.where(kept, np.asarray(log_reliability, dtype=np.float64), -np.inf)


def arm_log_reliability(table: VariantTable, log_reliability: F64Array, arm: str) -> F64Array:
    """The records' log reliability as ``arm`` (ARMS) fits them: unchanged where the arm fits a record, -inf where it
    leaves a structural record (``structural_records``) out."""
    return np.where(structural_records(table) & (not ARM_KEEPS_STRUCTURAL[arm]), -np.inf, np.asarray(log_reliability, dtype=np.float64))


FIT_TRAIT_TYPE = TraitType.QUANTITATIVE
"""A disease's likelihood unless ``disease_likelihood`` is bernoulli: Gaussian, with coefficients in units of the observed 0/1
status, neither log odds nor liability."""


def _likelihood(config: WorkspaceConfig, trait_type: TraitType) -> TraitType:
    return TraitType.BINARY if config.disease_likelihood == "bernoulli" and trait_type == TraitType.BINARY else FIT_TRAIT_TYPE


def _fit_problem(config: WorkspaceConfig, cohort: Cohort) -> dict[str, Any]:
    """The training problem that both arms fit, as ``FitRequest``'s fields: every trait's models, in the cohort's order, on the rows
    any of them trains on. A model adjusts for its own trait's covariates and the structure columns, and reads a row's target only
    where it trains on it."""
    rows, traits = cohort.fit_rows, cohort.model_traits
    return {
        "research_ids": tuple(np.asarray(cohort.research_ids)[rows].tolist()),
        "store_columns": cohort.store_columns[rows],
        "covariates": cohort.covariates[rows][:, 1:],
        "covariate_names": cohort.covariate_names[1:],
        "covariate_columns": cohort.covariate_columns[traits][:, 1:],
        "targets": np.where(cohort.training, cohort.targets[:, traits], np.nan)[rows],
        "training": cohort.training[rows],
        "model_names": tuple(cohort.model_names),
        "trait_types": tuple(_likelihood(config, cohort.trait_types[trait]) for trait in traits.tolist()),
        "seed": config.seed,
    }


def fitted_model_directory(run: Run, arm: str, trait_name: str) -> Path:
    """One (arm, trait)'s saved model: in the completed fit, or in its partial where this driver stopped the fit after its
    part (``Run.parts``), whose own arms the steps after it score and summarize there (ARM_PARTS)."""
    return run.output("fit.partial" if "fit" in run.parts else "fit") / "models" / arm / trait_name


def checked_trait_model(run: Run, cohort: Cohort, arm: str, trait: int, folder: Path) -> Any:
    """One saved trait's model with its fold models in the cohort's order, whatever order they are saved in. A name, likelihood or
    covariate design other than the cohort's is an error: a different fitting problem, never refitted in silence."""
    if sum(path.stat().st_size for path in folder.iterdir() if path.is_file()) > run.budget.host_bytes:
        raise MemoryError(f"saved model {folder} exceeds the host budget before it is loaded.")
    fitted = run.bindings.load_model(folder)
    indices = cohort.trait_models(trait)
    expected = tuple(cohort.model_names[index] for index in indices)
    if len(fitted.model_names) != len(expected) or set(fitted.model_names) != set(expected):
        raise ValueError(f"the {arm} model of {cohort.trait_names[trait]} does not hold its trait's models {expected}.")
    if tuple(fitted.model_names) != expected:
        fitted = model_subset(fitted, expected)
    if tuple(fitted.covariate_names) != cohort.covariate_names[1:]:
        raise ValueError(f"the {arm} model of {cohort.trait_names[trait]} has different covariate names or order.")
    if not np.array_equal(fitted.covariate_columns, cohort.covariate_columns[cohort.model_traits[indices], 1:]):
        raise ValueError(f"the {arm} model of {cohort.trait_names[trait]} has different covariate columns.")
    if any(scoring.trait_type != _likelihood(run.config, cohort.trait_types[trait]) for scoring in fitted.scoring):
        raise ValueError(f"the {arm} model of {cohort.trait_names[trait]} has a different likelihood.")
    return fitted


def _fitted_reliability(run: Run, store: DosageStore) -> F64Array:
    """The records' log reliability under the run's filters (``fit_filtered``). It is all the fit takes from the measurement model:
    it has no term for the residual variances."""
    config, measurement = run.config, run.bindings.load_measurement_model(final_measurement_model(run))
    return fit_filtered(
        store.variant_table, store.n_samples, measurement.log_reliability, config.fit_minimum_minor_allele_frequency, config.fit_minimum_r2,
        config.fit_variant_sites, config.fit_region,
    )


def _offset_digests(store: DosageStore, reliability: F64Array) -> dict[str, str]:
    """What tells one arm's models from the other's: both have the same names and training problem."""
    return {arm: fit_model.offset_digest(arm_log_reliability(store.variant_table, reliability, arm)) for arm in ARMS}


def _endings(fitted: Any) -> dict[str, list[Any]]:
    """Per model of a trait's fit, whether it converged and, beside that, how many of its stages ended without meeting their
    criterion, its penalty weights and how many were never tried."""
    return {term: np.asarray(fitted.certificate[term]).tolist() for term in ("outer_criterion_met", "open_stages", "penalty_weights", "never_tried")}


def _recorded_model(
    run: Run, cohort: Cohort, arm: str, trait: int, folder: Path, record: Mapping[str, Any], problem: str, offsets: Mapping[str, str],
) -> dict[str, Any]:
    """Check that a saved model is of this fit's ``problem`` and its arm's ``offsets``, and write beside it ``record`` with what the
    model itself says of its verdict, so that a swapped record can neither quarantine another trait nor certify a bad fit."""
    fitted = checked_trait_model(run, cohort, arm, trait, folder)
    if fitted.provenance.offset_digest != offsets[arm]:
        raise ValueError(f"model {folder} belongs to different arm offsets or variant filters.")
    if fitted.provenance.problem_digest != problem:
        raise ValueError(f"model {folder} belongs to a different cohort or training problem.")
    checked = {
        **record,
        "models": list(fitted.model_names),
        "fitted_records": [int(scoring.store_rows.shape[0]) for scoring in fitted.scoring],
        **_endings(fitted),
        "refusals": [str(refusal) for refusal in fitted.refusals],
        "acceptance": acceptance(fitted.certificate, fitted.refusals),
        "offset_digests": dict(offsets),
    }
    if checked != record:
        write_json(folder.with_name(folder.name + ".json"), checked)
    return checked


def _checked_records(run: Run, directory: Path, cohort: Cohort, key: str, problem: str) -> dict[str, dict[str, dict[str, Any]]]:
    """The records the fit's partial holds, by arm and trait, each checked with its saved model. They may have come from other runs
    through the mirror: an arm with only some of its traits, a record without its model or of another fit, or a file cut off stops
    the run, which must not fit for hours what merely has not arrived. A model saved without its record is ``_fit_models``'s."""
    names = cohort.trait_names
    records: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in ARMS:
        root = directory / "models" / arm
        records[arm] = {name: json.loads((root / f"{name}.json").read_text(encoding="utf-8")) for name in names if (root / f"{name}.json").is_file()}
        absent = [name for name in names if name not in records[arm] and not (root / name).exists()]
        if 0 < len(absent) < len(names) and not (directory / "work" / arm).is_dir():
            raise ValueError(f"incomplete {arm} model transfer: missing traits {sorted(absent)}; restore them before finalizing.")
        for name, record in records[arm].items():
            if record.get("fit_key") != key or "offset_digests" not in record:
                raise ValueError(f"the record of model {root / name} is not of this fit; restore its own, or fit again with --refit.")
            if not (root / name).is_dir():
                raise ValueError(f"model record {root / name}.json has no model directory; restore it before finalizing.")
            for file, size in record.get("model_files", {}).items():
                path = root / name / file
                if not path.resolve().is_relative_to((root / name).resolve()) or not path.is_file() or path.stat().st_size != size:
                    raise ValueError(f"incomplete model transfer at {root / name}: missing or truncated {file}.")
    every = [record for by_trait in records.values() for record in by_trait.values()]
    if any(record["offset_digests"] != every[0]["offset_digests"] for record in every):
        raise ValueError("the fit's model records disagree on the arms' record offsets; the arms were fitted on other stores or filters.")
    for arm, by_trait in records.items():
        for name, record in by_trait.items():
            trait, folder = names.index(name), directory / "models" / arm / name
            if sorted(record["models"]) != sorted(cohort.model_names[model] for model in cohort.trait_models(trait)):
                raise ValueError(f"model record {folder}.json names different models from its trait's.")
            by_trait[name] = _recorded_model(run, cohort, arm, trait, folder, record, problem, record["offset_digests"])
    return records


def _request_people(request: FitRequest, model: int) -> str:
    """The digest of model ``model``'s training research IDs in ``request`` (``artifact.cohort_digest``)."""
    return cohort_digest([research_id for research_id, kept in zip(request.research_ids, request.training[:, model]) if kept])


def _seed_compatible(metadata: Mapping[str, Any], name: str, people: str) -> bool:
    """Whether the saved model of ``metadata`` may seed the model ``name``: it holds a model of that name and was trained on
    exactly the people whose digest is ``people``, so a seed never carries the outcome of a person this model holds out."""
    return name in metadata.get("model_names", ()) and metadata.get("provenance", {}).get("cohort_digest") == people


def _saved_models(patterns: Sequence[str], sites: str, arm: str, trait_name: str) -> dict[str, Mapping[str, Any]]:
    """The model.json, by folder, of each saved model ``patterns`` name for this arm and trait that indexes the store's
    sites (``sites``); the log says why another starts no fit."""
    found: dict[str, Mapping[str, Any]] = {}
    for pattern in patterns:
        for folder in sorted(glob.glob(pattern.replace("{arm}", glob.escape(arm)).replace("{trait}", glob.escape(trait_name)))):
            try:
                metadata = json.loads((Path(folder) / "model.json").read_text(encoding="utf-8"))
                if metadata["provenance"]["sites_digest"] != sites:
                    raise ValueError("another store's sites")
            except (OSError, ValueError, KeyError, TypeError) as error:
                LOGGER.info("workspace pipeline: %s starts no fit (%s)", folder, error)
                continue
            found.setdefault(folder, metadata)
    return found


def _mode_seeds(run: Run, cohort: Cohort, store: DosageStore, request: FitRequest, arm: str) -> tuple[tuple[Seed, ...], ...] | None:
    """Each of ``request``'s models' mode seeds (``warm_seeds.start_components``), or None where none is configured: from every
    readable saved model that ``WorkspaceConfig.mode_seed_models`` names on this store's sites, in path order, its model of the
    same name if that trained on the same people alone (``_seed_compatible``). Both arms get the same ones."""
    if not run.config.mode_seed_models:
        return None
    sites = sites_digest(store.root)
    modes: list[list[Seed]] = [[] for _name in request.model_names]
    for trait, trait_name in enumerate(cohort.trait_names):
        folders = _saved_models(run.config.mode_seed_models, sites, arm, trait_name)
        read = functools.cache(lambda folder: read_seeds(folder, run.budget.working_bytes, run.budget.host_bytes // 2, run.budget.cpu_threads))
        used: dict[str, None] = {}
        for model in cohort.trait_models(trait).tolist():
            name, people = request.model_names[model], _request_people(request, model)
            for folder, metadata in folders.items():
                if not _seed_compatible(metadata, name, people):
                    LOGGER.info("workspace pipeline: %s is no mode seed of %s (no model of that name, or a fit over other people)", folder, name)
                elif name in read(folder):
                    modes[model].append(read(folder)[name])
                    used[folder] = None
        LOGGER.info("workspace pipeline: the %s fit of %s starts its mode search from %d saved models: %s", arm, trait_name, len(used), ", ".join(used))
    return tuple(tuple(entry) for entry in modes)


def fit_budget(config: WorkspaceConfig, budget: ComputeBudget) -> ComputeBudget:
    """``budget`` with ``fit_memory_gb`` in place of what is free on this machine. The width of the LD blocks follows the budget, so
    two arms fitted on two machines need the same; and a fit that takes more than its budget needs the rest."""
    if config.fit_memory_gb is None:
        raise ValueError(f"the run config sets no fit_memory_gb, and no fit starts without. {KEY_HINTS['fit_memory_gb']}")
    host, card = (int(gb * GB) for gb in config.fit_memory_gb)
    if budget.host_bytes < host or any(free < card for free in budget.device_bytes):
        raise MemoryError(f"fit_memory_gb is {config.fit_memory_gb} (host, card), more than is free here: {budget.describe()}")
    return dataclasses.replace(budget, host_bytes=host, device_bytes=(card,) * len(budget.device_bytes))


def _arm_request(run: Run, cohort: Cohort, store: DosageStore, reliability: F64Array, arm: str, work: Path, budget: ComputeBudget) -> FitRequest:
    """One arm's fit of every trait's models, with their mode seeds where configured (``_mode_seeds``). Both arms have the same models
    in the same order and the same seed, so their probes and draws are the same random numbers wherever the models' layouts permit."""
    config = run.config
    request = FitRequest(
        **_fit_problem(config, cohort), store=store, log_variance_offset=arm_log_reliability(store.variant_table, reliability, arm),
        budget=budget, work_dir=work, restart_dir=config.run_directory / RESTART_DIRECTORY / arm,
        annotated_prior=config.annotated_prior,
    )
    return dataclasses.replace(request, mode_seeds=_mode_seeds(run, cohort, store, request, arm), mode_orders=config.mode_orders)


def _fit_models(
    run: Run, directory: Path, cohort: Cohort, key: str, problem: str, records: dict[str, dict[str, dict[str, Any]]], arms: Sequence[str],
) -> None:
    """Fit what ``records`` lacks of each of ``arms``, and add it there. An arm is one request, so that models with the same
    training rows and covariates share their store passes; each trait's models are then saved in a directory of their own. A
    stopped fit goes on from restart/<arm>, outside this step's directory; work/<arm> is only its scratch."""
    # Before the store, which can take an hour to come here: a machine with too little memory is told so at once.
    budget = fit_budget(run.config, run.budget)
    names, opened = cohort.trait_names, time.perf_counter()
    with DosageStore.open(final_store(run)) as store:
        reliability = _fitted_reliability(run, store)
        offsets = _offset_digests(store, reliability)
        if any(record["offset_digests"] != offsets for by_trait in records.values() for record in by_trait.values()):
            raise ValueError("the saved models were fitted on another store or with other filters than this run's.")
        timing("fit_open", time.perf_counter() - opened)
        for arm in arms:
            root, work = directory / "models" / arm, directory / "work" / arm
            work.mkdir(parents=True, exist_ok=True)
            unrecorded = [trait for trait, name in enumerate(names) if name not in records[arm]]
            unsaved = [trait for trait in unrecorded if not (root / names[trait]).is_dir()]
            if unsaved:
                if run.mirror is not None:
                    fetch_restart(run.mirror, run.config.run_directory, arm)
                started = time.perf_counter()
                request = _arm_request(run, cohort, store, reliability, arm, work, budget)
                timing("fit_request", time.perf_counter() - started)
                LOGGER.info("workspace pipeline: fitting %s: %d models of %d traits", arm, len(request.model_names), len(names))
                fitted = run.bindings.fit(request)
                if tuple(fitted.model_names) != request.model_names:
                    raise ValueError(f"the {arm} fit returned other models than the cohort's training sets.")
                root.mkdir(parents=True, exist_ok=True)
                for trait in unsaved:
                    own = tuple(cohort.model_names[model] for model in cohort.trait_models(trait))
                    run.bindings.save_model(root / names[trait], model_subset(fitted, own))
                del fitted  # the whole arm's models, which the next arm's fit needs the memory of
                LOGGER.info("workspace pipeline: the %s fit took %.2f h in this run", arm, (time.perf_counter() - started) / 3600.0)
            for trait in unrecorded:
                records[arm][names[trait]] = _recorded_model(run, cohort, arm, trait, root / names[trait], {"fit_key": key}, problem, offsets)
            remove_own(work, directory)


def fit_step(run: Run, directory: Path) -> dict[str, Any]:
    """Every trait's models of each arm, in models/<arm>/<trait> with a record beside each. A run given ``fit_arms`` fits only those
    and leaves its part (StepPart) while the others are missing; a finishing run fits nothing."""
    cohort, key = read_cohort(run), (directory / KEY_FILE).read_text(encoding="utf-8")
    problem = fit_model.problem_digest(**_fit_problem(run.config, cohort), draw_count=fit_model.DRAW_COUNT)
    records = _checked_records(run, directory, cohort, key, problem)
    missing = [arm for arm in ARMS if len(records[arm]) < len(cohort.trait_names)]
    if missing and run.finish:
        raise ValueError(f"the fit's partial lacks {missing}'s models, and a finishing run fits nothing: adopt them first (run-mirror adopt).")
    own = [arm for arm in missing if run.fit_arms is None or arm in run.fit_arms]
    if own:
        _fit_models(run, directory, cohort, key, problem, records, own)
    for arm in ARMS:
        if len(records[arm]) == len(cohort.trait_names):
            # There, and empty: the next push removes from the mirror what this arm's fit no longer needs.
            (run.config.run_directory / RESTART_DIRECTORY / arm).mkdir(parents=True, exist_ok=True)
            empty(run.config.run_directory / RESTART_DIRECTORY / arm)
    if own != missing:
        raise StepPart(f"the fit holds its arms but {[arm for arm in missing if arm not in own]}, which are another run's.")
    remove_own(directory / "work", directory)
    return {
        "arms": {
            arm: {
                "models": sum(len(record["models"]) for record in by_trait.values()),
                "outer_criterion_met": sum(sum(record["outer_criterion_met"]) for record in by_trait.values()),
                "refusals": sum(len(record["refusals"]) for record in by_trait.values()),
                "uncertified": [name for name in cohort.trait_names if not by_trait[name]["acceptance"]["accepted"]],
            }
            for arm, by_trait in records.items()
        },
        "memory_gb": run.config.fit_memory_gb,
        "measurement_terms": (
            "log_variance_offset: the log reliability of the groups' measurement models pooled over the fit rows' "
            "ancestry groups (-inf on the records an arm leaves out); the fit has no target-variance term, so every "
            "target is taken as measured exactly, and none for the measurement model's residual variances"
        ),
    }
