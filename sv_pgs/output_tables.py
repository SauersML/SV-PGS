"""The tables a run writes for people to read: their columns, what they may show of a small group, and the check of
every file before it can leave the workspace.

The All of Us rule lets no count of 1 to 20 participants be shown or follow from what is shown. Record counts are held
to it too, so no summary describes 1 to 20 records. A hidden count hides the values beside it, and with it the smallest
other parts of the same total until the hidden parts hold 21 or more (``suppressed_levels``)."""

from __future__ import annotations

import csv
import itertools
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np

from sv_pgs.all_of_us import MINIMUM_REPORTED_PARTICIPANTS, reportable_count

LOGGER = logging.getLogger(__name__)
EXPORTABLE_FILE = "_EXPORTABLE.json"
"""Beside a step's tables, the names of those the export check passes."""


@dataclass(frozen=True, slots=True)
class Table:
    """One table: its file name and its columns, in order and by their part in the export check (``check_exportable``),
    each group's names separated by spaces. ``keys`` say what a row is about; ``counts`` count its people (n, and a
    disease's cases) or records; ``parts`` are counts of parts of the first count, each hidden on its own; ``labels``
    are always shown; ``values`` are blank beside a hidden count; ``notes`` are always shown, after them. ``cell`` is the
    report cell and level whose people every row counts in a table without those columns, the level empty where the table
    does not name it."""

    name: str
    keys: str
    counts: str = ""
    parts: str = ""
    labels: str = ""
    values: str = ""
    notes: str = ""
    cell: tuple[str, str] | None = None

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(f"{self.keys} {self.counts} {self.parts} {self.labels} {self.values} {self.notes}".split())

    def row(self, *cells: Any, notes: Sequence[Any] = ()) -> tuple[Any, ...]:
        """A row of ``cells`` and ``notes``, the columns between them blank; a number as ``number_text`` writes it."""
        blanks = ("",) * (len(self.columns) - len(cells) - len(notes))
        return (*(number_text(cell) if isinstance(cell, float) else cell for cell in cells), *blanks, *notes)


Rows: TypeAlias = list[tuple[Any, ...]]
PEOPLE = "n cases"
_INTERVAL = "estimate standard_error ci_low ci_high"

ACCURACY = Table("accuracy.tsv", "trait arm cell level", PEOPLE, labels="metric", values="value")
"""Each arm's held-out metrics per trait and cell. ``pgs_`` names those of the genetic score alone; a disease's log loss, Brier
score and calibration line are its frozen probabilities', the line descriptive."""
COMPARISON = Table("comparison.tsv", "trait cell level", PEOPLE, labels="metric", values="estimate standard_error z p_value", notes="inference certified")
"""The paired difference of the arms on the same people, positive where ``with_sv`` predicts better, with a family-clustered
variance (DeLong's, for an AUC). ``certified`` is yes where every fit of both arms is, and else no (UNCERTIFIED says which). A
certified fit can have penalty weights it never tried: its record beside the saved model counts them (``never_tried``)."""
QUARANTINED = Table("quarantined.tsv", "trait quarantined_fits")
"""Each trait left out of every other table as unscorable, with its arms and their models' codes."""
UNCERTIFIED = Table("uncertified.tsv", "trait uncertified_fits")
"""Each reported trait with a fit that missed certification, with its arms and their fatal codes."""
PANEL = Table("panel.tsv", "trait", PEOPLE, labels="metric", values="estimate standard_error z p_one_sided p_hommel", notes="weight", cell=("fold", ""))
"""Each trait's pre-registered test on the panel's primary fold, then the panel's weighted z."""
PARTIAL_R2 = Table("partial_r2.tsv", "trait method cell level", PEOPLE, values="partial_r2 standard_error ci_low ci_high resamples inference")
"""The held-out partial r^2 of a method's genetic score: its squared correlation with the outcome (a disease's 0/1) after both are
residualized on the trait's covariates; the interval is a family-clustered bootstrap's over ``resamples``."""
PAIRED_DIFFERENCES = Table(
    "paired_differences.tsv", "trait candidate baseline cell level", PEOPLE,
    values=f"{_INTERVAL} z p_value p_bootstrap relative_estimate relative_ci_low relative_ci_high resamples inference",
)
"""The candidate's partial r^2 less the baseline's on the same people and resamples: the two-sided normal p of z, and the
bootstrap's own (twice the smaller share of resampled differences on either side of 0)."""
META_ANALYSIS = Table(
    "meta_analysis.tsv",
    f"candidate baseline cell level model traits {_INTERVAL} z p_value heterogeneity_q heterogeneity_p i_squared tau_squared positive_traits covariance",
)
"""Each pair's differences combined over the traits whose single test fold gives them a p-value
(``held_out_comparison.meta_analysis``), fixed and random effects, under the joint resamples' covariance."""
TRAIT_COVARIANCE = Table("trait_covariance.tsv", "candidate baseline cell level trait other_trait covariance")
"""The joint-resample covariance of every two traits' differences behind each meta-analysis, so a meta-analysis across
runs keeps each run's own correlations."""
HETEROGENEITY = Table("heterogeneity.tsv", "trait candidate baseline cell levels estimates q degrees p_value")
"""Whether a pair's difference differs between a grouping's levels, per trait and ``combined``: Cochran's Q under the levels'
joint-resample covariance, over the levels whose difference is shown with a p-value."""
EFFECTS_BY_CLASS = Table(
    "effects_by_class.tsv", "trait arm variant_class length_bin", "variants", "positive_mean negative_mean",
    values="expected_positive expected_negative mean_absolute_effect median_absolute_effect root_mean_square_effect",
)
"""Per class and length bin, the fitted records' signs, posterior-expected signs and posterior effect per unit. Under LD a bin's
share of the genetic variance is no sum over its records: see GENETIC_VARIANCE."""
GENETIC_VARIANCE = Table("genetic_variance.tsv", "trait", "n", labels="quantity", values="value", cell=("all", "all"))
"""The variance of the all-rows ``with_sv`` model's genetic score over the trait's n observed cohort rows, split between
its structural part and the rest (``genetic_variance_decomposition``)."""
_POSTERIOR = "posterior_enrichment posterior_enrichment_standard_error posterior_enrichment_ci_low posterior_enrichment_ci_high"
PRIOR_BY_LENGTH = Table(
    "prior_by_length.tsv", "trait arm variant_class length_bin", "variants",
    values=f"prior_variance prior_variance_geometric prior_expected_absolute_effect prior_enrichment posterior_second_moment {_POSTERIOR}",
)
"""The learned prior by class and length bin (``prior_moments``), as means over its records, with a delete-one-block jackknife.
Records keep their other annotations, so this is no effect of length alone."""
PRIOR_ENRICHMENT = Table(
    "prior_enrichment.tsv", "trait arm variant_class", "variants",
    values=f"prior_variance prior_enrichment prior_share posterior_second_moment {_POSTERIOR} posterior_share posterior_share_ci_low posterior_share_ci_high "
    "variant_share heritability_enrichment heritability_enrichment_ci_low heritability_enrichment_ci_high",
)
"""The same per class, and the heritability enrichment of Finucane et al. 2015 (Nat Genet 47:1228) read from the posterior. The
prior columns have no interval: a fit saves a point estimate of its hyperparameters."""
EFFECT_BY_FREQUENCY = Table(
    "effect_by_frequency.tsv", "trait arm variant_class frequency_bin", "variants",
    values="heterozygosity prior_variance_per_allele posterior_second_moment_per_allele",
)
"""Per class and minor allele frequency bin, the mean 2p(1 - p), and the prior variance and posterior second moment of one
allele's effect."""
_DIFFERENCE = "alpha_minus_snv alpha_minus_snv_standard_error alpha_minus_snv_ci_low alpha_minus_snv_ci_high"
FREQUENCY_ALPHA = Table(
    "frequency_alpha.tsv", "trait arm variant_class", "variants",
    values=f"frequency_bins prior_alpha posterior_alpha posterior_alpha_standard_error posterior_alpha_ci_low posterior_alpha_ci_high {_DIFFERENCE}",
    notes="interpretation",
)
"""Per class, alpha (Speed et al. 2012, AJHG 91:1011): the record-weighted slope of log per-allele effect variance on log mean
2p(1 - p). Descriptive: the prior's frequency term is shared by every class."""
LOCUS_VARIANCE = Table(
    "locus_variance.tsv", "trait arm locus kind chromosome start end variant_class variants rare_left_out genetic_variance genome_share window_share"
)
"""Per panel window and class, the all-rows model's summed E[beta^2 | data] on standardized genotypes, LD aside. Records with
under 21 expected carriers are only counted, in ``rare_left_out`` (``locus_variance``)."""
ARMS_AND_BASELINE = Table(
    "compare.tsv", "region trait score", PEOPLE, labels="metric", values="estimate standard_error ci_lower ci_upper", cell=("all", "all"),
)
"""benchmarks/bench_real/aou_compare.py's comparison of the arms and LDpred2 on the same held-out people."""

TABLES = {
    table.name: table for table in (
        ACCURACY, COMPARISON, QUARANTINED, UNCERTIFIED, PANEL, PARTIAL_R2, PAIRED_DIFFERENCES, META_ANALYSIS, TRAIT_COVARIANCE, HETEROGENEITY,
        EFFECTS_BY_CLASS, GENETIC_VARIANCE, PRIOR_BY_LENGTH, PRIOR_ENRICHMENT, EFFECT_BY_FREQUENCY, FREQUENCY_ALPHA,
        LOCUS_VARIANCE, ARMS_AND_BASELINE,
    )
}
"""Every table that may be exported, by file name; one not named here never is."""


def number_text(value: float) -> str:
    """A table's number, or nothing where it is not finite."""
    return f"{value:.6g}" if np.isfinite(value) else ""


# ---------------------------------------------------------------------------
# What a table may show of a small group
# ---------------------------------------------------------------------------


def _small(count: int) -> bool:
    return 0 < count < MINIMUM_REPORTED_PARTICIPANTS


def suppressed_levels(parts: Mapping[str, Sequence[int]]) -> set[str]:
    """The levels of a partition that are not shown beside its total, each level given by its counts (rows; a disease's
    cases and controls beside them): every level with a count of 1 to 20, then the smallest of the others until each
    count's suppressed total is 0 or at least MINIMUM_REPORTED_PARTICIPANTS. ``all_of_us.reportable_partition``'s rule
    over several counts at once, so the total less the shown levels gives no count of 1 to 20 in any of them."""
    suppressed = {level for level, counts in parts.items() if any(map(_small, counts))}
    others = sorted((counts[0], level) for level, counts in parts.items() if level not in suppressed and counts[0])
    while others and any(_small(sum(counts)) for counts in zip(*(parts[level] for level in suppressed))):
        suppressed.add(others.pop(0)[1])
    return suppressed


def hidden_counts(count: int, binary: bool, hidden: str = "rows") -> tuple[str, str]:
    """The counts a hidden cell shows: its rows where only its cases are hidden (``hidden`` "cases"), or where they are 1
    to 20 and reportable_count writes them as suppressed itself; none of its own else."""
    return (reportable_count(count) if hidden == "cases" or count < MINIMUM_REPORTED_PARTICIPANTS else "suppressed", "suppressed" if binary else "")


def hidden_records(count: int) -> str:
    """A hidden summary's record count, as a hidden cell's rows."""
    return hidden_counts(count, False)[0]


def values_shown(count: int, cases: int | None) -> bool:
    """Whether a cell's values may be shown: at least MINIMUM_REPORTED_PARTICIPANTS rows, and for a disease as many
    cases and as many controls, so no count of 1 to 20 is shown or follows from the shown ones."""
    return min((count,) if cases is None else (cases, count - cases)) >= MINIMUM_REPORTED_PARTICIPANTS


def cases_text(count: int, cases: int | None) -> str:
    """A disease cell's case count: shown only where neither it nor the controls it implies (the shown total less it) is
    1 to 20; empty for a quantitative trait."""
    if cases is None:
        return ""
    return "suppressed" if _small(cases) or _small(count - cases) else str(cases)


def shown_counts(count: int, cases: int | None, hidden: str | None) -> tuple[tuple[str, str], bool]:
    """A cell's rows and cases as a table writes them, and whether its values may stand beside them. ``hidden`` is what the
    cell's partition hides of it (``hidden_counts``), None where that is nothing."""
    if hidden is not None:
        return hidden_counts(count, cases is not None, hidden), False
    return (reportable_count(count), cases_text(count, cases)), values_shown(count, cases)


# ---------------------------------------------------------------------------
# Writing and checking
# ---------------------------------------------------------------------------


def read_table(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_table(path: Path, rows: Iterable[Sequence[Any]]) -> None:
    """The table of ``path``'s name (TABLES): its columns, then ``rows``, each with one cell per column."""
    columns, rows = TABLES[path.name].columns, list(rows)
    for number, row in enumerate(rows, start=1):
        if len(row) != len(columns):
            raise ValueError(f"{path.name} has {len(columns)} columns, and its row {number} has {len(row)} cells.")
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle, delimiter="\t").writerows([columns, *rows])


def write_tables(directory: Path, tables: Mapping[str, Iterable[Sequence[Any]]]) -> dict[str, Any]:
    """Write ``tables`` (rows by file name) into a step's ``directory`` and list in its EXPORTABLE_FILE those the export
    check passes. Returns their names, and why each other one is refused: it stays in the workspace."""
    for name, rows in tables.items():
        write_table(directory / name, rows)
    passed, refused = exportable_tables([directory / name for name in tables])
    names = [path.name for path in passed]
    (directory / EXPORTABLE_FILE).write_text(json.dumps(names, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"files": names, "not_exportable": refused}


def exportable_tables(paths: Iterable[Path]) -> tuple[list[Path], dict[str, str]]:
    """The tables of ``paths`` that the export check passes, each beside those passed before it, and by name why it refuses
    each of the others."""
    passed: list[Path] = []
    refused: dict[str, str] = {}
    for path in paths:
        try:
            check_exportable(path, passed)
        except ValueError as error:
            LOGGER.warning("workspace pipeline: %s is not exportable: %s", path.name, error)
            refused[path.name] = str(error)
        else:
            passed.append(path)
    return passed, refused


def _number(row: Mapping[str, str], column: str) -> int | None:
    """A count as the row shows it; None where it does not."""
    text = row.get(column) or ""
    return int(text) if text.isdigit() else None


def _people(row: Mapping[str, str]) -> tuple[int | None, int | None, int | None]:
    """A row's rows, cases and controls as it shows them; None where it does not."""
    count, cases = _number(row, "n"), _number(row, "cases")
    return count, cases, None if count is None or cases is None else count - cases


def _people_by_cell(paths: Iterable[Path]) -> dict[tuple[str, int], dict[tuple[str, str], set[int]]]:
    """Every count of people the tables of ``paths`` show, by trait and kind (its place in ``_people``) and then by report
    cell and level."""
    shown: dict[tuple[str, int], dict[tuple[str, str], set[int]]] = {}
    for path in paths:
        table = TABLES[Path(path).name]
        for row in read_table(path) if "n" in table.counts.split() else ():
            cell = table.cell or (row["cell"], row["level"])
            for kind, count in enumerate(_people(row)):
                if count is not None:
                    shown.setdefault((row["trait"], kind), {}).setdefault(cell, set()).add(count)
    return shown


def _check_beside(path: Path, beside: Iterable[Path]) -> None:
    """``check_exportable``'s comparison of the counts of people that ``path`` and the tables ``beside`` it show."""
    for cells in _people_by_cell((path, *beside)).values():
        pairs = [pair for counts in cells.values() for pair in itertools.combinations(counts, 2)]
        levels: dict[str, int] = {}
        for grouping in {cell for cell, _level in cells} - {"all"}:
            named = [max(counts) for (cell, level), counts in cells.items() if cell == grouping and level]
            # A table that names no level counts one of the levels shown, or one the others hide.
            unnamed = [count for count in cells.get((grouping, ""), ()) if count not in named]
            pairs += itertools.product(unnamed, named)
            levels[grouping] = sum(named) + sum(unnamed)
        if any(_small(abs(one - other)) for one, other in pairs):
            raise ValueError(f"{path}: two counts shown for one cell differ by a count below {MINIMUM_REPORTED_PARTICIPANTS}.")
        for grouping, shown in levels.items():
            if any(_small(total - shown) for total in cells.get(("all", "all"), ())):
                raise ValueError(f"{path}: the all cell less the {grouping} levels shown here or beside it leaves a count below {MINIMUM_REPORTED_PARTICIPANTS}.")


def check_exportable(path: Path, beside: Iterable[Path] = ()) -> None:
    """Refuse a table TABLES does not name, or one that shows a count of 1 to 20, a value beside a hidden count or a count
    of 0, parts that leave a rest of 1 to 20, or, in a table of cells, an all cell whose count (rows, a disease's cases or
    its controls) less one grouping's shown levels' is 1 to 20. Cells are compared within the rows that agree on every
    column but the cell, the counts and the values (one trait's one arm and metric, say), as a reader would set them side
    by side.

    A table that counts people is read together with the tables ``beside`` it, which this check has passed. Two counts of
    one cell can be those of different folds, so the table is refused where two counts shown for one cell differ by 1 to
    20, or where a trait's all cell less one grouping's levels, each at the largest count any of the tables shows, is 1 to
    20."""
    table = TABLES.get(Path(path).name)
    if table is None:
        raise ValueError(f"{path}: no export rule names this table, so nothing says which of its columns count.")
    rows = read_table(path)
    counts, parts, values = table.counts.split(), table.parts.split(), table.values.split()

    for row in rows:
        if any(_small(_number(row, column) or 0) for column in (*counts, *parts)):
            raise ValueError(f"{path}: a count below {MINIMUM_REPORTED_PARTICIPANTS} is shown.")
        if any(row.get(column) for column in values) and any(row.get(column) and not _number(row, column) for column in counts):
            raise ValueError(f"{path}: a suppressed cell shows a value.")
        controls = _people(row)[2] if table.counts == PEOPLE else None
        if controls is not None and (controls < 0 or _small(controls)):
            raise ValueError(f"{path}: a row's cases leave a control count below {MINIMUM_REPORTED_PARTICIPANTS}, or exceed its rows.")
        whole = _number(row, counts[0]) if parts else None
        if whole is not None and _small(whole - sum(_number(row, part) or 0 for part in parts)):
            raise ValueError(f"{path}: the parts of {counts[0]} it shows leave a count below {MINIMUM_REPORTED_PARTICIPANTS}.")
    if "n" in counts:
        _check_beside(path, beside)
    if not rows or not {"cell", "level", "n"} <= set(rows[0]):
        return
    compared = [column for column in rows[0] if column not in {"cell", "level", *counts, *parts, *values}]
    groups: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[column] for column in compared), []).append(row)
    for members in groups.values():
        for every in (row for row in members if row["cell"] == "all"):
            for grouping in {row["cell"] for row in members} - {"all"}:
                levels = [_people(row) for row in members if row["cell"] == grouping]
                for index, total in enumerate(_people(every)):
                    if total is not None and _small(total - sum(level[index] or 0 for level in levels)):
                        raise ValueError(f"{path}: the all cell less the {grouping} levels it shows leaves a count below {MINIMUM_REPORTED_PARTICIPANTS}.")
