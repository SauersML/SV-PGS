"""Step ``samples``: the halves' sample manifests, the cohort rows and the kinship folds."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from cyvcf2 import VCF
import numpy as np

from all_of_us.cohort import CALLED_SOURCE, LONG_READ_SOURCE, kinship_components, kinship_folds, read_kinship_pairs, read_predicted_ancestry, resolve_cohort_rows
from all_of_us.config import WorkspaceConfig
from all_of_us.small_counts import reportable_count
from all_of_us.run import Run, each, genotype_file_fingerprint, write_json
from all_of_us.sample_crosswalk import SampleCrosswalk, store_research_ids
from sv_pgs._typing import I64Array
from sv_pgs.dosage_store import HalfSamples
from sv_pgs.finished import bytes_digest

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
    """Each store half's sample manifest: its batches' header names in batch order, an imputed half's by DRAGEN sample and
    called genotypes' by research ID, then the long-read half's, named by research ID."""
    halves = []
    for half in config.batched_halves():
        names: list[str] = []
        for batch in half.batches:
            names.extend(_same_samples([half.path(chromosome, batch) for chromosome in config.chromosomes]))
        halves.append(HalfSamples("dragen_sample" if config.called_genotypes is None else "research_id", tuple(names)))
    if config.truth_calls is not None:
        halves.append(HalfSamples("research_id", _same_samples([config.truth_path(chromosome) for chromosome in config.chromosomes])))
    return tuple(halves)


def _half_research_ids(half: HalfSamples, crosswalk: SampleCrosswalk) -> tuple[str, ...]:
    if half.namespace == "research_id":
        return half.names
    return tuple(research_id.value for research_id in store_research_ids(half, crosswalk))


def samples_inputs(config: WorkspaceConfig) -> Any:
    crosswalk, ancestry, relatedness = each(bytes_digest, [config.crosswalk, config.ancestry, config.relatedness])
    return {
        "chromosomes": config.chromosomes,
        "halves": [
            (half.label, half.batches, each(genotype_file_fingerprint, [half.path(chromosome, batch) for chromosome in config.chromosomes for batch in half.batches]))
            for half in config.batched_halves()
        ],
        **({} if config.called_genotypes is None else {"input": config.input_kind()}),
        "truth": None if config.truth_calls is None else each(genotype_file_fingerprint, [config.truth_path(chromosome) for chromosome in config.chromosomes]),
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
        raise ValueError(f"{reportable_count(len(unlabelled))} store samples have no predicted ancestry. Add them to the run config's ancestry table (research_id, ancestry_pred).")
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
    rows = resolve_cohort_rows(
        halves, crosswalk, read_kinship_pairs(config.relatedness, *config.relatedness_columns), LONG_READ_SOURCE if config.called_genotypes is None else CALLED_SOURCE
    )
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
    write_json(
        directory / "samples.json",
        {
            "halves": [{"label": label, "namespace": half.namespace, "names": list(half.names)} for label, half in zip(labels, halves)],
            "groups": legend,
        },
    )
    return {
        "cohort_rows": len(research_ids),
        "half_samples": [len(half.names) for half in halves],
        "ancestry_groups": legend,
        "truth": "long-read half stacked" if config.truth_calls is not None else "absent: no long-read half",
    }


@dataclass(frozen=True, slots=True)
class Samples:
    halves: tuple[HalfSamples, ...]
    labels: tuple[str, ...]
    groups: tuple[I64Array, ...]
    legend: tuple[str, ...]


def read_samples(run: Run) -> Samples:
    directory = run.output("samples")
    record = json.loads((directory / "samples.json").read_text(encoding="utf-8"))
    halves = tuple(HalfSamples(half["namespace"], tuple(half["names"])) for half in record["halves"])
    return Samples(
        halves=halves,
        labels=tuple(half["label"] for half in record["halves"]),
        groups=tuple(np.load(directory / f"groups_half{index}.npy") for index in range(len(halves))),
        legend=tuple(record["groups"]),
    )
