"""Step ``samples``: the halves' sample manifests, the cohort rows, the calibration pairs and the kinship folds."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

from cyvcf2 import VCF
import numpy as np

from all_of_us.config import WorkspaceConfig
from all_of_us.run import Run, each, genotype_file_fingerprint, write_json
from sv_pgs._typing import I64Array
from sv_pgs.all_of_us import reportable_count
from sv_pgs.cohort import SECOND_DEGREE_KINSHIP, kinship_components, kinship_folds, read_kinship_pairs, read_predicted_ancestry, resolve_cohort_rows
from sv_pgs.content_identity import bytes_digest
from sv_pgs.dosage_store import HalfSamples
from sv_pgs.sample_crosswalk import SampleCrosswalk, store_research_ids
from sv_pgs.sample_ids import ResearchId

LOGGER = logging.getLogger(__name__)


def header_samples(path: Path) -> tuple[str, ...]:
    reader = VCF(str(path))
    try:
        return tuple(str(sample) for sample in reader.samples)
    finally:
        reader.close()


def _same_samples(paths: Sequence[Path]) -> tuple[str, ...]:
    """The one sample list of a batch's files, which must be the same on every chromosome."""
    lists = {header_samples(path) for path in paths}
    if len(lists) != 1:
        raise ValueError(f"{paths[0]} and its other chromosomes list different samples.")
    return lists.pop()


def store_half_samples(config: WorkspaceConfig) -> tuple[HalfSamples, ...]:
    """Each store half's sample manifest: an imputed half's batches' header names in batch order, named by DRAGEN
    sample, then the long-read half's, named by research ID."""
    halves = []
    for half in config.imputed_halves:
        names: list[str] = []
        for batch in half.batches:
            names.extend(_same_samples([half.path(chromosome, batch) for chromosome in config.chromosomes]))
        halves.append(HalfSamples("dragen_sample", tuple(names)))
    if config.truth_calls is not None:
        halves.append(HalfSamples("research_id", _same_samples([config.truth_path(chromosome) for chromosome in config.chromosomes])))
    return tuple(halves)


def _half_research_ids(half: HalfSamples, crosswalk: SampleCrosswalk) -> tuple[str, ...]:
    if half.namespace == "research_id":
        return half.names
    return tuple(research_id.value for research_id in store_research_ids(half, crosswalk))


class CalibrationPair(NamedTuple):
    """A long-read person with an imputed row: its imputed half and column there, and its column of the long-read half."""

    research_id: str
    half: int
    column: int
    truth_column: int


def _calibration_pairs(halves: Sequence[HalfSamples], crosswalk: SampleCrosswalk) -> list[CalibrationPair]:
    """Every pair of the store, whose codes it gathers; ``calibrating_pairs`` picks those the measurement model is fitted on."""
    if not halves or halves[-1].namespace != "research_id":
        return []
    sequencing_of = dict(zip(crosswalk.research_ids, crosswalk.sequencing_ids))
    imputed_column = {
        name: (half_index, column)
        for half_index, half in enumerate(halves[:-1])
        for column, name in enumerate(half.names)
    }
    pairs = []
    for truth_column, research_id in enumerate(halves[-1].names):
        sequencing_id = sequencing_of.get(research_id)
        if sequencing_id is not None and sequencing_id in imputed_column:
            half_index, column = imputed_column[sequencing_id]
            pairs.append(CalibrationPair(research_id, half_index, column, truth_column))
    return pairs


def read_imputation_reference_ids(path: Path) -> frozenset[ResearchId]:
    """The research IDs whose genomes were in the imputation's reference panel: one column headed ``research_id``."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    if not rows or rows[0] != ["research_id"] or any(len(row) != 1 for row in rows[1:]):
        raise ValueError(f"{path}: imputation_reference_ids is one column headed research_id, one research ID per line.")
    research_ids = [ResearchId(row[0]) for row in rows[1:]]
    if len(set(research_ids)) != len(research_ids):
        raise ValueError(f"{path}: imputation_reference_ids lists a research ID more than once.")
    return frozenset(research_ids)


def calibrating_pairs(
    config: WorkspaceConfig, pairs: Sequence[CalibrationPair], kinship_pairs: Sequence[tuple[ResearchId, ResearchId, float]]
) -> tuple[list[int], dict[str, str]]:
    """The positions of ``pairs`` the measurement model is fitted on, and the account of the others. A person whose genome was in
    the imputation's reference panel is left out, and so is a close relative (KING above SECOND_DEGREE_KINSHIP): the panel holds
    haplotypes of theirs, so their imputation looks better than a new person's. With truth calls and no list of the panel no pair
    is used. Counts of 1 to 20 are suppressed."""
    if config.truth_calls is None:
        return [], {"reference_overlap": "not applicable: no long-read half"}
    if config.imputation_reference_ids is None:
        LOGGER.warning("workspace pipeline: imputation_reference_ids is null, so no calibration pair is used")
        return [], {
            "reference_overlap": (
                "unchecked: imputation_reference_ids is null, so any pair may be a leave-in imputation of a reference "
                "genome; no calibration pair is used, and the measurement model takes its no-truth form"
            ),
            "pairs_withheld": reportable_count(len(pairs)),
        }
    reference = read_imputation_reference_ids(config.imputation_reference_ids)
    relatives = {
        candidate
        for first, second, kinship in kinship_pairs
        if kinship > SECOND_DEGREE_KINSHIP
        for member, candidate in ((first, second), (second, first))
        if member in reference
    } - reference
    research_ids = [ResearchId(pair.research_id) for pair in pairs]
    left_out = reference | relatives
    return [position for position, research_id in enumerate(research_ids) if research_id not in left_out], {
        "reference_overlap": (
            "checked: the members of the panel imputation_reference_ids lists, and their relatives closer than second degree "
            "(KING), left out; that the imputation read this panel is the list's statement, which the run cannot verify"
        ),
        "reference_members_left_out": reportable_count(sum(research_id in reference for research_id in research_ids)),
        "relatives_left_out": reportable_count(sum(research_id in relatives for research_id in research_ids)),
    }


def samples_inputs(config: WorkspaceConfig) -> Any:
    crosswalk, ancestry, relatedness, *reference = each(
        bytes_digest, [config.crosswalk, config.ancestry, config.relatedness, *([] if config.imputation_reference_ids is None else [config.imputation_reference_ids])],
    )
    return {
        "chromosomes": config.chromosomes,
        "halves": [
            (half.label, half.batches, each(genotype_file_fingerprint, [half.path(chromosome, batch) for chromosome in config.chromosomes for batch in half.batches]))
            for half in config.imputed_halves
        ],
        "truth": None if config.truth_calls is None else each(genotype_file_fingerprint, [config.truth_path(chromosome) for chromosome in config.chromosomes]),
        "imputation_reference_ids": reference[0] if reference else None,
        "crosswalk": (crosswalk, config.crosswalk_columns),
        "ancestry": ancestry,
        "relatedness": (relatedness, config.relatedness_columns),
        "folds": (config.fold_count, config.seed),
    }


def _save_groups(directory: Path, halves: Sequence[HalfSamples], crosswalk: SampleCrosswalk, ancestry: Mapping[str, str]) -> list[str]:
    """Each half's samples' ancestry groups, as positions in the sorted list of every group in the store, which is returned."""
    research_ids = [_half_research_ids(half, crosswalk) for half in halves]
    unlabelled = {research_id for ids in research_ids for research_id in ids if research_id not in ancestry}
    if unlabelled:
        raise ValueError(f"{reportable_count(len(unlabelled))} store samples have no predicted ancestry.")
    legend = sorted({ancestry[research_id] for ids in research_ids for research_id in ids})
    for index, ids in enumerate(research_ids):
        np.save(directory / f"groups_half{index}.npy", np.array([legend.index(ancestry[research_id]) for research_id in ids], dtype=np.int64))
    return legend


def samples_step(run: Run, directory: Path) -> dict[str, Any]:
    """The halves' sample manifests from the batch headers, then the cohort rows (``cohort.resolve_cohort_rows``) and the kinship
    folds over both halves, fixed before any phenotype is read."""
    config = run.config
    halves = store_half_samples(config)
    labels = config.half_labels()
    crosswalk = SampleCrosswalk.read(config.crosswalk, *config.crosswalk_columns)
    rows = resolve_cohort_rows(halves, crosswalk, read_kinship_pairs(config.relatedness, *config.relatedness_columns))
    ancestry = read_predicted_ancestry(config.ancestry)
    legend = _save_groups(directory, halves, crosswalk, ancestry)
    half_starts = np.concatenate([[0], np.cumsum([len(half.names) for half in halves])]).astype(np.int64)
    research_ids = [research_id.value for research_id in rows.research_ids]
    row_labels = [labels[half] for half in rows.store_half]
    strata = [f"{label}|{ancestry[research_id]}" for label, research_id in zip(row_labels, research_ids)]
    components = kinship_components(
        research_ids,
        [first.value for first, _second, _kinship in rows.kinship_pairs],
        [second.value for _first, second, _kinship in rows.kinship_pairs],
        [kinship for _first, _second, kinship in rows.kinship_pairs],
    )
    folds = kinship_folds(components, strata, config.fold_count, config.seed)
    with (directory / "rows.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(("research_id", "genotype_source", "half", "store_column", "ancestry", "fold", "family"))
        for row, research_id in enumerate(research_ids):
            store_column = int(half_starts[rows.store_half[row]]) + rows.store_column[row]
            writer.writerow(
                (research_id, rows.genotype_source[row], row_labels[row], store_column, ancestry[research_id], int(folds[row]), int(components[row]))
            )
    pairs = _calibration_pairs(halves, crosswalk)
    calibrating, calibration = calibrating_pairs(config, pairs, rows.kinship_pairs)
    write_json(
        directory / "samples.json",
        {
            "halves": [{"label": label, "namespace": half.namespace, "names": list(half.names)} for label, half in zip(labels, halves)],
            "groups": legend,
            "calibration_pairs": [list(pair) for pair in pairs],
            "calibrating": calibrating,
            "calibration": calibration,
        },
    )
    return {
        "cohort_rows": len(research_ids),
        "half_samples": [len(half.names) for half in halves],
        "ancestry_groups": legend,
        "calibration_pairs": len(calibrating),
        "calibration": calibration,
        "truth": "long-read half stacked" if config.truth_calls is not None else "absent: no long-read half, no calibration pairs",
    }


@dataclass(frozen=True, slots=True)
class Samples:
    halves: tuple[HalfSamples, ...]
    labels: tuple[str, ...]
    groups: tuple[I64Array, ...]
    legend: tuple[str, ...]
    pairs: tuple[CalibrationPair, ...]
    calibrating: tuple[int, ...]
    calibration: dict[str, str]


def read_samples(run: Run) -> Samples:
    directory = run.output("samples")
    record = json.loads((directory / "samples.json").read_text(encoding="utf-8"))
    halves = tuple(HalfSamples(half["namespace"], tuple(half["names"])) for half in record["halves"])
    return Samples(
        halves=halves,
        labels=tuple(half["label"] for half in record["halves"]),
        groups=tuple(np.load(directory / f"groups_half{index}.npy") for index in range(len(halves))),
        legend=tuple(record["groups"]),
        pairs=tuple(CalibrationPair(*pair) for pair in record["calibration_pairs"]),
        calibrating=tuple(int(position) for position in record["calibrating"]),
        calibration=dict(record["calibration"]),
    )
