"""Join genotype sources to the store's samples through the CDR crosswalk, a one-to-one table of (research ID, sequencing ID)
pairs: the imputed BCFs name samples by their DRAGEN sequencing IDs, everything else by AoU research IDs. Two IDs are never
matched because their strings are equal."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Sequence

import numpy as np

from all_of_us.small_counts import reportable_count
from sv_pgs._typing import I64Array
from sv_pgs.dosage_store import HalfSamples, ResearchId

ABSENT_COLUMN = -1


def table_rows(path: str | Path, columns: Sequence[str], delimiters: str = "\t") -> list[dict[str, str]]:
    """The rows of a table whose header has to name ``columns``, with or without a byte order mark before it."""
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        first = handle.readline()
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter="\t") if len(delimiters) == 1 else csv.DictReader(handle, dialect=csv.Sniffer().sniff(first, delimiters=delimiters))
        names = list(reader.fieldnames or [])
        if missing := [column for column in columns if column not in names]:
            # Of a table without a header these would be a person's values, so nothing with a digit is shown.
            raise ValueError(f"{path} has no column {', '.join(missing)}. It has {', '.join(name for name in names if not re.search('[0-9]', name)) or 'no header'}.")
        return list(reader)


@dataclass(frozen=True, slots=True)
class SampleCrosswalk:
    """One-to-one pairs of research IDs and sequencing IDs."""

    research_ids: tuple[str, ...]
    sequencing_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.research_ids) != len(self.sequencing_ids):
            raise ValueError("the crosswalk needs one sequencing ID per research ID.")
        for label, identifiers in (("research", self.research_ids), ("sequencing", self.sequencing_ids)):
            if blank := sum(not identifier for identifier in identifiers):
                raise ValueError(f"the crosswalk has a blank {label} ID in {reportable_count(blank)} rows: complete them or take them out.")
            if repeated := len(identifiers) - len(set(identifiers)):
                raise ValueError(f"the crosswalk repeats a {label} ID, in {reportable_count(repeated)} rows too many: keep one row for each.")

    @classmethod
    def read(cls, path: str | Path, research_id_column: str, sequencing_id_column: str) -> SampleCrosswalk:
        """Read the crosswalk from a tab- or comma-delimited table with a header."""
        rows = table_rows(path, (research_id_column, sequencing_id_column), "\t,")
        try:
            return cls(
                research_ids=tuple((row[research_id_column] or "").strip() for row in rows),
                sequencing_ids=tuple((row[sequencing_id_column] or "").strip() for row in rows),
            )
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error


def _sequencing_names(half: HalfSamples) -> tuple[str, ...]:
    """The half's names, which the crosswalk can map only when they are sequencing names."""
    if half.namespace != "dragen_sample":
        raise ValueError(
            f"the crosswalk maps DRAGEN sequencing names; this half is named by {half.namespace}, and names are "
            "never compared across namespaces."
        )
    return half.names


def source_columns_for_store_samples(
    store_half: HalfSamples,
    source_research_ids: Sequence[str],
    crosswalk: SampleCrosswalk,
) -> I64Array:
    """For each sample of an imputed store half, its column in a research-ID-keyed source, or ABSENT_COLUMN where the crosswalk
    has no row for it or the source does not carry its participant."""
    store_sequencing_ids = _sequencing_names(store_half)
    if len(set(source_research_ids)) != len(source_research_ids):
        raise ValueError("the genotype source repeats a research ID.")
    research_of_sequencing = dict(zip(crosswalk.sequencing_ids, crosswalk.research_ids))
    column_of_research = {research_id: column for column, research_id in enumerate(source_research_ids)}
    columns = np.full(len(store_sequencing_ids), ABSENT_COLUMN, dtype=np.int64)
    for store_index, sequencing_id in enumerate(store_sequencing_ids):
        research_id = research_of_sequencing.get(sequencing_id)
        if research_id is not None:
            columns[store_index] = column_of_research.get(research_id, ABSENT_COLUMN)
    return columns


def store_research_ids(store_half: HalfSamples, crosswalk: SampleCrosswalk) -> tuple[ResearchId, ...]:
    """The research ID of each sample of an imputed store half, in store column order; a sample without a crosswalk row is an
    error, and so is a half named by research ID."""
    half_sequencing_ids = _sequencing_names(store_half)
    research_of_sequencing = dict(zip(crosswalk.sequencing_ids, crosswalk.research_ids))
    unmapped = [sequencing_id for sequencing_id in half_sequencing_ids if sequencing_id not in research_of_sequencing]
    if unmapped:
        raise ValueError(f"{reportable_count(len(unmapped))} store samples have no crosswalk row. Add each one's two IDs to the run config's crosswalk.")
    return tuple(ResearchId(research_of_sequencing[sequencing_id]) for sequencing_id in half_sequencing_ids)
