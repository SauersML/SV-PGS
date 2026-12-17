"""The cohort every fit shares: genotype rows, kinship-grouped folds, and each trait's own design. Every trait sees the same rows
and structure covariates (intercept, genetic PCs, the pipeline-half and source indicators); its other covariates and its target
come from its own sample table. The folds are assigned before any phenotype is built."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.all_of_us import reportable_count
from sv_pgs.dosage_store import HalfSamples
from sv_pgs.sample_crosswalk import SampleCrosswalk, store_research_ids
from sv_pgs.sample_ids import ResearchId, SequencingId

LOGGER = logging.getLogger(__name__)

SECOND_DEGREE_KINSHIP = 2.0 ** -3.5
"""KING's lower kinship bound for second-degree relatives (Manichaikul et al. 2010, Bioinformatics 26:2867, Table 1)."""

DUPLICATE_KINSHIP = 2.0 ** -1.5
"""KING's lower kinship bound for duplicate samples and monozygotic twins (the same table)."""

LONG_READ_SOURCE = "long_read"
IMPUTED_SOURCE = "imputed"


@dataclass(frozen=True, slots=True)
class CohortRows:
    """One genotype row per person over the union of the store's halves, in store order; ``store_half`` is each row's position in
    the halves given and ``store_column`` its column within that half. A person with a truth row and an imputed row, by the
    crosswalk or as a KING duplicate, keeps the truth row: the other is a leave-in imputation of a panel genome."""

    research_ids: tuple[ResearchId, ...]
    genotype_source: tuple[str, ...]
    store_half: tuple[int, ...]
    store_column: tuple[int, ...]
    kinship_pairs: tuple[tuple[ResearchId, ResearchId, float], ...]
    imputed_rows_sharing_a_research_id: int
    imputed_rows_duplicating_a_truth_genome: int


def resolve_cohort_rows(
    halves: Sequence[HalfSamples],
    crosswalk: SampleCrosswalk,
    kinship_pairs: Sequence[tuple[ResearchId | SequencingId, ResearchId | SequencingId, float]],
) -> CohortRows:
    """Resolve the store's halves into one row per person. Halves named by research ID are long-read truth rows; the others are
    imputed rows, mapped to research IDs through the crosswalk only, never by name. A person listed twice in the truth halves, a
    sequencing name in two imputed halves, or a pair of ``kinship_pairs`` naming a sample in no half is an error."""
    truth_rows: list[tuple[int, int, ResearchId]] = []
    imputed_rows: list[tuple[int, int, ResearchId]] = []
    research_of_sequencing: dict[SequencingId, ResearchId] = {}
    for half_position, half in enumerate(halves):
        if half.namespace == "research_id":
            truth_rows.extend((half_position, column, ResearchId(name)) for column, name in enumerate(half.names))
            continue
        research_ids = store_research_ids(half, crosswalk)
        for name, research_id in zip(half.names, research_ids, strict=True):
            if SequencingId(name) in research_of_sequencing:
                raise ValueError("two imputed halves list the same sequencing sample.")
            research_of_sequencing[SequencingId(name)] = research_id
        imputed_rows.extend((half_position, column, research_id) for column, research_id in enumerate(research_ids))
    truth_research_ids = [research_id for _half, _column, research_id in truth_rows]
    imputed_research_ids = [research_id for _half, _column, research_id in imputed_rows]
    if len(set(truth_research_ids)) != len(truth_research_ids):
        raise ValueError("the long-read truth halves list a research ID more than once.")
    truth = set(truth_research_ids)

    def as_research_id(sample: ResearchId | SequencingId) -> ResearchId:
        if isinstance(sample, ResearchId):
            return sample
        if not isinstance(sample, SequencingId):
            raise TypeError(f"a kinship pair names a {type(sample).__name__}, not a typed sample ID.")
        if sample not in research_of_sequencing:
            raise ValueError("a kinship pair names an imputed sample that no store half lists.")
        return research_of_sequencing[sample]

    shared_research_ids = truth & set(imputed_research_ids)
    imputed_only = set(imputed_research_ids) - truth
    research_pairs = tuple(
        (as_research_id(first), as_research_id(second), float(coefficient))
        for first, second, coefficient in kinship_pairs
    )
    duplicated_genomes = {
        imputed_side
        for first, second, coefficient in research_pairs
        if coefficient > DUPLICATE_KINSHIP
        for truth_side, imputed_side in ((first, second), (second, first))
        if truth_side in truth and imputed_side in imputed_only
    }
    kept = sorted(
        [(half, column, research_id, LONG_READ_SOURCE) for half, column, research_id in truth_rows]
        + [
            (half, column, research_id, IMPUTED_SOURCE)
            for half, column, research_id in imputed_rows
            if research_id in imputed_only - duplicated_genomes
        ],
        key=lambda row: (row[0], row[1]),
    )
    LOGGER.info(
        "cohort rows: imputed rows replaced by a truth row: %s sharing a research ID, %s duplicating a truth genome",
        reportable_count(len(shared_research_ids)),
        reportable_count(len(duplicated_genomes)),
    )
    return CohortRows(
        research_ids=tuple(research_id for _half, _column, research_id, _source in kept),
        genotype_source=tuple(source for _half, _column, _research_id, source in kept),
        store_half=tuple(half for half, _column, _research_id, _source in kept),
        store_column=tuple(column for _half, column, _research_id, _source in kept),
        kinship_pairs=research_pairs,
        imputed_rows_sharing_a_research_id=len(shared_research_ids),
        imputed_rows_duplicating_a_truth_genome=len(duplicated_genomes),
    )


def _research_id_values(research_ids: Sequence[ResearchId]) -> list[str]:
    """The strings of research IDs, refusing any ID of another namespace."""
    if not all(isinstance(research_id, ResearchId) for research_id in research_ids):
        raise TypeError("the cohort is keyed by ResearchId; map imputed samples through the crosswalk first.")
    return [research_id.value for research_id in research_ids]


@dataclass(frozen=True, slots=True)
class AncestryPcs:
    """Genetic PCs per research ID, from the All of Us ancestry predictions table."""

    research_ids: tuple[str, ...]
    components: F64Array

    @classmethod
    def read(cls, path: str | Path) -> AncestryPcs:
        """Every PC of the release's ``pca_features`` column (a JSON list per ``research_id``)."""
        with Path(path).open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        research_ids = tuple(row["research_id"] for row in rows)
        if len(set(research_ids)) != len(research_ids):
            raise ValueError("the ancestry table repeats a research_id.")
        components = np.array([json.loads(row["pca_features"]) for row in rows], dtype=np.float64)
        if components.ndim != 2 or not np.all(np.isfinite(components)):
            raise ValueError("every pca_features entry must be a finite list of the same length.")
        return cls(research_ids=research_ids, components=components)

    def for_samples(self, research_ids: Sequence[ResearchId]) -> F64Array:
        """The PC rows of ``research_ids``, in that order; every sample must have PCs."""
        values = _research_id_values(research_ids)
        row_of = {research_id: row for row, research_id in enumerate(self.research_ids)}
        missing = [research_id for research_id in values if research_id not in row_of]
        if missing:
            raise ValueError(f"{len(missing)} samples have no genetic PCs.")
        return self.components[[row_of[research_id] for research_id in values]]


def read_predicted_ancestry(path: str | Path) -> dict[str, str]:
    """Each research_id's predicted continental ancestry (``ancestry_pred``), from the table AncestryPcs reads."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    labels = {row["research_id"]: row["ancestry_pred"] for row in rows}
    if len(labels) != len(rows):
        raise ValueError("the ancestry table repeats a research_id.")
    if not all(labels.values()):
        raise ValueError("the ancestry table has a blank ancestry_pred.")
    return labels


def read_kinship_pairs(
    path: str | Path, first_column: str, second_column: str, kinship_column: str
) -> tuple[tuple[ResearchId, ResearchId, float], ...]:
    """KING pairs from the CDR relatedness table, whose samples are research IDs (the srWGS call set's names)."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    pairs = tuple(
        (ResearchId(row[first_column]), ResearchId(row[second_column]), float(row[kinship_column])) for row in rows
    )
    if not all(np.isfinite(coefficient) for _first, _second, coefficient in pairs):
        raise ValueError("the relatedness table has a non-finite kinship coefficient.")
    return pairs


def pipeline_half_levels(half_labels: Sequence[str], genotype_source: Sequence[str]) -> tuple[str, ...]:
    """Each row's ``pipeline_half`` level for ``build_cohort``: its imputation half, and for a long-read row, which went through
    no imputation, the reference level (the first imputed label). A label of its own would make the column the same as
    ``genotype_source``'s."""
    if len(half_labels) != len(genotype_source):
        raise ValueError("pipeline_half_levels needs one genotype source per row.")
    imputed = sorted({label for label, source in zip(half_labels, genotype_source) if source == IMPUTED_SOURCE})
    if not imputed:
        raise ValueError("the cohort has no imputed row, so the pipeline half has no reference level.")
    return tuple(label if source == IMPUTED_SOURCE else imputed[0] for label, source in zip(half_labels, genotype_source))


def indicator_columns(levels: Sequence[str]) -> tuple[tuple[str, ...], F64Array]:
    """0/1 columns for every level but the first in sorted order: beside an intercept one level is dropped, or the columns are
    dependent. The span is the same whichever is dropped."""
    observed = sorted(set(levels))
    kept = tuple(observed[1:])
    values = np.array([[level == name for name in kept] for level in levels], dtype=np.float64)
    return kept, values.reshape(len(levels), len(kept))


def kinship_components(
    sample_ids: Sequence[str],
    first_ids: Sequence[str],
    second_ids: Sequence[str],
    kinship: Sequence[float],
) -> I64Array:
    """A component label per sample: connected components of the pairs above second degree, those naming a sample outside
    ``sample_ids`` ignored. Components are numbered in the order of their smallest sample ID, so the labels, and the folds seeded
    from them, do not depend on the order the samples are listed in."""
    index_of = {sample_id: index for index, sample_id in enumerate(sample_ids)}
    if len(index_of) != len(sample_ids):
        raise ValueError("sample_ids repeats a sample.")
    links = np.array(
        [
            (index_of[first], index_of[second])
            for first, second, coefficient in zip(first_ids, second_ids, kinship, strict=True)
            if coefficient > SECOND_DEGREE_KINSHIP and first in index_of and second in index_of
        ],
        dtype=np.int64,
    ).reshape(-1, 2)
    count = len(sample_ids)
    _count, component = connected_components(coo_array((np.ones(links.shape[0]), links.T), shape=(count, count)), directed=False)
    by_id = component[sorted(range(count), key=sample_ids.__getitem__)]
    _labels, smallest = np.unique(by_id, return_index=True)
    return np.argsort(np.argsort(smallest))[component].astype(np.int64)


def kinship_folds(components: I64Array, strata: Sequence[str], fold_count: int, seed: int) -> I64Array:
    """A fold per sample: whole components, spread evenly over the folds within every stratum. Components go largest first (ties
    in a seeded random order), each to the fold whose placement least increases the sum of squared (fold, stratum) counts."""
    if fold_count < 2:
        raise ValueError("cross-fitting needs at least two folds.")
    component_labels = np.asarray(components, dtype=np.int64)
    stratum_names, stratum_of_sample = np.unique(np.asarray(strata), return_inverse=True)
    component_count = int(component_labels.max()) + 1
    members = np.zeros((component_count, stratum_names.shape[0]), dtype=np.int64)
    np.add.at(members, (component_labels, stratum_of_sample), 1)
    shuffled = np.random.default_rng(seed).permutation(component_count)
    order = shuffled[np.argsort(-members[shuffled].sum(axis=1), kind="stable")]
    fold_counts = np.zeros((fold_count, stratum_names.shape[0]), dtype=np.int64)
    fold_of_component = np.empty(component_count, dtype=np.int64)
    for component in order:
        fold = int(np.argmin(fold_counts @ members[component]))
        fold_of_component[component] = fold
        fold_counts[fold] += members[component]
    return fold_of_component[component_labels]


@dataclass(frozen=True, slots=True)
class TraitTable:
    """One trait's sample table: per person with a target, by research ID, the target, each numeric covariate's value and each
    categorical one's level."""

    targets: Mapping[str, float]
    numeric: Mapping[str, Mapping[str, float]]
    categorical: Mapping[str, Mapping[str, str]]


@dataclass(frozen=True, slots=True)
class Cohort:
    """Every trait's design over one set of genotype rows: ``covariates`` holds the structure columns, then each trait's own,
    named ``<trait>:<column>`` and 0 off the rows it observes, and ``covariate_columns[t]`` marks trait t's (structure and own)."""

    research_ids: tuple[ResearchId, ...]
    covariate_names: tuple[str, ...]
    covariates: F64Array
    covariate_columns: BoolArray
    trait_names: tuple[str, ...]
    targets: F64Array

    @property
    def observed(self) -> BoolArray:
        """Which (sample, trait) targets exist. A training set uses only rows observed for its traits."""
        return np.isfinite(self.targets)


def build_cohort(
    research_ids: Sequence[ResearchId],
    ancestry: AncestryPcs,
    pipeline_half: Sequence[str],
    genotype_source: Sequence[str],
    traits: Mapping[str, TraitTable],
) -> Cohort:
    """Assemble every trait's covariates and the target matrix for ``research_ids``. ``pipeline_half`` (from
    ``pipeline_half_levels``) and ``genotype_source`` become indicators over the cohort, a trait's categorical covariates
    indicators over the rows it observes. A trait's rows can take a column's rank away (a sex-restricted disease): each model
    projects onto its own columns' span."""
    research_id_values = _research_id_values(research_ids)
    sample_count = len(research_ids)
    if len(set(research_id_values)) != sample_count:
        raise ValueError("research_ids repeats a participant; resolve the two halves with resolve_cohort_rows first.")
    names = ["intercept"]
    columns = [np.ones((sample_count, 1))]
    for name, levels in (("pipeline_half", pipeline_half), ("genotype_source", genotype_source)):
        if len(levels) != sample_count:
            raise ValueError(f"{name!r} needs one level per sample.")
        kept, values = indicator_columns(levels)
        names.extend(f"{name}={level}" for level in kept)
        columns.append(values)
    components = ancestry.for_samples(research_ids)
    names.extend(f"PC{index + 1}" for index in range(components.shape[1]))
    columns.append(components)
    structure_count = len(names)
    owners = [-1] * structure_count
    row_of = {research_id: row for row, research_id in enumerate(research_id_values)}
    targets = np.full((sample_count, len(traits)), np.nan)
    for trait_index, (trait, table) in enumerate(traits.items()):
        if not all(np.isfinite(value) for value in table.targets.values()):
            raise ValueError(f"trait {trait!r} has a non-finite target; leave a missing participant out instead.")
        rows = np.array(sorted(row_of[person] for person in table.targets if person in row_of), dtype=np.int64)
        if rows.size == 0:
            raise ValueError(f"trait {trait!r} has no target for any cohort sample; key its targets by research ID.")
        people = [research_id_values[row] for row in rows]
        targets[rows, trait_index] = [table.targets[person] for person in people]
        for name, values_by_id in table.numeric.items():
            values = np.array([values_by_id.get(person, np.nan) for person in people], dtype=np.float64)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"covariate {trait}:{name} has missing values for participants with a target.")
            column = np.zeros((sample_count, 1))
            column[rows, 0] = values
            names.append(f"{trait}:{name}")
            columns.append(column)
        for name, levels_by_id in table.categorical.items():
            if not all(person in levels_by_id for person in people):
                raise ValueError(f"covariate {trait}:{name} has no level for a participant with a target.")
            kept, values = indicator_columns([levels_by_id[person] for person in people])
            block = np.zeros((sample_count, len(kept)))
            block[rows] = values
            names.extend(f"{trait}:{name}={level}" for level in kept)
            columns.append(block)
        owners.extend([trait_index] * (len(names) - len(owners)))
    owner = np.array(owners, dtype=np.int64)
    return Cohort(
        research_ids=tuple(research_ids),
        covariate_names=tuple(names),
        covariates=np.concatenate(columns, axis=1),
        covariate_columns=(owner[None, :] < 0) | (owner[None, :] == np.arange(len(traits))[:, None]),
        trait_names=tuple(traits),
        targets=targets,
    )
