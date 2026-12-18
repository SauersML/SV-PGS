"""The tables a run writes for people to read: their columns, what they may show of a small group, and the check of
every file before it can leave the workspace.

The All of Us rule lets no count of 1 to 20 participants be shown or follow from what is shown. Record counts are held
to it too, so no summary describes 1 to 20 records. A hidden count hides the values beside it, and with it the smallest
other parts of the same total until the hidden parts hold 21 or more (``all_of_us.suppressed_levels``)."""

from __future__ import annotations

import csv
import itertools
import json
import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np

from all_of_us.small_counts import MINIMUM_REPORTED_PARTICIPANTS, is_small, reportable_count, suppressed_levels

LOGGER = logging.getLogger(__name__)
EXPORTABLE_FILE = "_EXPORTABLE.json"
"""Beside a step's tables, the names of those the export check passes."""


@dataclass(frozen=True, slots=True)
class Table:
    """One table: its file name and its columns in order, each group's names separated by spaces and named for its part in the export
    check (``check_exportable``): ``keys`` say what a row is about, ``counts`` count its people (n, a disease's cases) or records,
    ``parts`` count parts of the first count, ``labels`` and ``notes`` are always shown, ``values`` are blank beside a hidden count.
    ``cell`` is the report cell and level that every row counts in a table without those columns, the level "" where none is named."""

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

VARIANTS = Table("variants.tsv", "kind", notes="in_the_store in_the_fit minimum_frequency minimum_r2")
"""How many small and structural variants the genotypes have, how many of them the fit read, and the limits that left out the others."""
ACCURACY = Table("accuracy.tsv", "trait method cell level", PEOPLE, labels="metric", values="value standard_error ci_low ci_high inference")
"""Each method's held-out metrics per trait and cell, with family-clustered errors: the arms, every baseline and what the arms add to it.
``pgs_`` names those of the genetic score alone, which every method has; ``pgs_partial_r2`` is its squared correlation with the outcome (a
disease's 0/1) after both are residualized on the trait's covariates. A disease's log loss, Brier score and calibration line are its
frozen probabilities', the line descriptive."""
COMPARISON = Table(
    "comparison.tsv", "trait candidate baseline cell level", PEOPLE, labels="metric",
    values=f"{_INTERVAL} z p_value relative_estimate relative_ci_low relative_ci_high inference", notes="certified",
)
"""The paired difference of two methods on the same people, positive where the ``candidate`` predicts better. A partial r^2's is also given
over the baseline's, blank where the baseline's own may be 0 (``held_out_comparison.relative_gain``). ``certified`` is yes where
every fit of both arms is, and else no (UNCERTIFIED says which). A fit that never tried one of its penalty weights is not: its record
beside the saved model counts them (``never_tried``)."""
QUARANTINED = Table("quarantined.tsv", "trait quarantined_fits")
"""Each trait left out of every other table as unscorable, with its arms and their models' codes."""
UNCERTIFIED = Table("uncertified.tsv", "trait uncertified_fits")
"""Each reported trait with a fit that missed certification, with its arms and their fatal codes."""
PANEL = Table("panel.tsv", "trait", PEOPLE, labels="metric", values="estimate standard_error z p_one_sided p_hommel", notes="weight", cell=("fold", ""))
"""Each trait's pre-registered test on the panel's primary fold, then the panel's weighted z."""
ALL_TRAITS = "all traits"
"""The row of ACROSS_TRAITS, and of HETEROGENEITY, that takes the traits together."""
ACROSS_TRAITS = Table(
    "across_traits.tsv",
    f"candidate baseline cell level trait people fold relative_gain relative_ci_low relative_ci_high {_INTERVAL} z p_value baseline_r2 share_of_sum own_p",
    notes="counted led_by own_gains",
)
"""How much better the ``candidate`` predicts than the ``baseline`` over all traits, then in each of them, on the test ``fold`` alone
(``WorkspaceConfig.test_fold``). The main number is the first row's ``relative_gain``: the candidate's partial r^2 summed over the traits, over the
baseline's, less 1, each trait weighted by the precision that its number of people and share of cases give it (``across_traits.Tested``). Its ``people``
are "main", all but the config's ``left_out_people``; the second row is the same for everybody and not the main number. A trait's row is for the main
people where there are any. ``counted`` says how many traits of how many a number for all takes and why it leaves the others out: a fit that didn't
converge (UNCERTIFIED), scores that can't be used (QUARANTINED), an arm that found no genetic signal, where the two arms are compared, or too few
people. ``estimate`` is the gain in r^2 itself, in a row for all traits the plain mean of the same traits' gains. No r^2 here is the
``pgs_partial_r2`` of ACCURACY, the plain square: each is less its excess on average, and a yes/no trait's is on the scale of its liability at the share
of cases among the cell's people (``held_out_comparison.summand``). One without signal is 0 on average, so it is often below 0 and stays so: cut there,
the excess would come back. ``share_of_sum`` is a trait's part of the main number's weighted sum, below 0 with its r^2, and ``led_by`` names those that
have more than half of it. ``own_gains`` is the second number: how many of the counted traits, and which, gain by a test of their own, whose one-sided
p-value ``own_p`` is corrected for the number of traits, so that a trait without a gain is named in at most 5% of studies (``across_traits.OWN_GAIN_ERROR``)."""
TRAIT_COVARIANCE = Table("trait_covariance.tsv", "candidate baseline cell level trait other_trait covariance")
"""The covariance of every two traits' gains in ACROSS_TRAITS, for a mean over the traits of several runs."""
HETEROGENEITY = Table("heterogeneity.tsv", "trait candidate baseline cell levels estimates q degrees p_value")
"""Whether a pair's difference differs between a grouping's levels, per trait and for the mean gain of ALL_TRAITS: Cochran's Q under the levels'
covariance, over the levels whose difference is shown with a p-value."""
EFFECTS_BY_CLASS = Table(
    "effects_by_class.tsv", "trait arm variant_class length_bin", "variants", "positive_mean negative_mean",
    values="expected_positive expected_negative mean_absolute_effect median_absolute_effect root_mean_square_effect",
)
"""Per class and length bin, the fitted records' signs, posterior-expected signs and posterior effect per unit. Under LD a bin's
share of the genetic variance is no sum over its records: see GENETIC_VARIANCE."""
GENETIC_VARIANCE = Table("genetic_variance.tsv", "trait", "n", labels="quantity", values="value", cell=("all", "all"))
"""The variance of the all-rows ``with_sv`` model's genetic score over the trait's n observed cohort rows, split between
its structural part and the rest (``genetic_variance_decomposition``). The structural share is of this score's variance, not of the trait's."""
EFFECTS_BY_TYPE = Table(
    "effects_by_type.tsv", "trait arm variant_type", "variants", labels="quantity", values="estimate assumed_low assumed_high left_of_prior chance_it_matters", notes="status note",
)
"""What each arm's all-rows model says of each type of variant: the package's own report (``sv_pgs.effects_by_type``; docs/formats.md says what each
quantity is and how far to trust it; ``share_through_genes`` is what of a type's share comes through genes), over people drawn from the cohort. Numbers of variants among the quantities are estimates, not counts of
records. For a disease no variance is given, since its share of cases in the population isn't known here."""
SV_CARRIERS = Table("sv_carriers.tsv", "trait cell level", PEOPLE, labels="metric chosen_variants", values=_INTERVAL)
"""How much better the arm with structural variants predicts the held-out people who carry (``carriers`` yes) one of those with the largest learned
effects than the arm without them does, beside those who carry none and everybody (``all_of_us.sv_carriers``). The variants were chosen on the
people in training alone, ``chosen_variants`` of them, one number for each fold. ``squared_error_reduction`` is over the variance that the
covariates leave of the trait, so its mean over everybody is about the gain in r^2; ``log_likelihood_gain`` is a disease's, by its frozen
probabilities. The intervals describe: they are no test, and take the fitted models as they are."""
LOCUS_VARIANCE = Table(
    "locus_variance.tsv", "trait arm locus kind chromosome start end variant_type variants rare_left_out genetic_variance genome_share window_share"
)
"""Per panel window and type, the all-rows model's summed E[beta^2 | data] on standardized genotypes, LD aside. Records with
under 21 expected carriers are only counted, in ``rare_left_out`` (``locus_variance``)."""
TABLES = {
    table.name: table for table in (
        VARIANTS, ACCURACY, COMPARISON, QUARANTINED, UNCERTIFIED, PANEL, ACROSS_TRAITS, TRAIT_COVARIANCE, HETEROGENEITY,
        EFFECTS_BY_CLASS, EFFECTS_BY_TYPE, GENETIC_VARIANCE, SV_CARRIERS, LOCUS_VARIANCE,
    )
}
"""Every table that may be exported, by file name; one not named here never is."""


def number_text(value: float) -> str:
    """A table's number, or nothing where it is not finite."""
    return f"{value:.6g}" if np.isfinite(value) else ""


# ---- What a table may show of a small group


def hidden_counts(count: int, binary: bool, hidden: str = "rows") -> tuple[str, str]:
    """The counts a hidden cell shows: its rows where only its cases are hidden (``hidden`` "cases"), or where they are 1
    to 20 and reportable_count writes them as suppressed itself; none of its own else."""
    return (reportable_count(count) if hidden == "cases" or count < MINIMUM_REPORTED_PARTICIPANTS else "suppressed", "suppressed" if binary else "")


def hidden_records(count: int) -> str:
    """A hidden summary's record count, as a hidden cell's rows."""
    return hidden_counts(count, False)[0]


def hidden_nodes(leaves: Mapping[tuple[Any, ...], int]) -> set[tuple[Any, ...]]:
    """The nodes whose counts stay hidden in trees whose ``leaves`` are counted, all equally deep and each named by its path: a root that is small,
    everything below a hidden node, and below a shown one the children that ``suppressed_levels`` names. So all that the shown counts of the trees
    give beyond themselves is the sum of a shown node's hidden children, and that is 21 or more."""
    counts: Counter[tuple[Any, ...]] = Counter()
    for path, count in leaves.items():
        for depth in range(1, len(path) + 1):
            counts[path[:depth]] += count
    hidden = {path for path, count in counts.items() if len(path) == 1 and is_small(count)}
    for parent in sorted(counts, key=len):
        children = {path: (count,) for path, count in counts.items() if path[:-1] == parent}
        hidden |= set(children) if parent in hidden else suppressed_levels(children)
    return hidden


def values_shown(count: int, cases: int | None) -> bool:
    """Whether a cell's values may be shown: at least MINIMUM_REPORTED_PARTICIPANTS rows, and for a disease as many
    cases and as many controls, so no count of 1 to 20 is shown or follows from the shown ones."""
    return min((count,) if cases is None else (cases, count - cases)) >= MINIMUM_REPORTED_PARTICIPANTS


def cases_text(count: int, cases: int | None) -> str:
    """A disease cell's case count: shown only where neither it nor the controls it implies (the shown total less it) is
    1 to 20; empty for a quantitative trait."""
    if cases is None:
        return ""
    return "suppressed" if is_small(cases) or is_small(count - cases) else str(cases)


def shown_counts(count: int, cases: int | None, hidden: str | None) -> tuple[tuple[str, str], bool]:
    """A cell's rows and cases as a table writes them, and whether its values may stand beside them. ``hidden`` is what the
    cell's partition hides of it (``hidden_counts``), None where that is nothing."""
    if hidden is not None:
        return hidden_counts(count, cases is not None, hidden), False
    return (reportable_count(count), cases_text(count, cases)), values_shown(count, cases)


# ---- Writing and checking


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
        if any(is_small(abs(one - other)) for one, other in pairs):
            raise ValueError(f"{path}: two counts shown for one cell differ by a count below {MINIMUM_REPORTED_PARTICIPANTS}.")
        for grouping, shown in levels.items():
            if any(is_small(total - shown) for total in cells.get(("all", "all"), ())):
                raise ValueError(f"{path}: the all cell less the {grouping} levels shown here or beside it leaves a count below {MINIMUM_REPORTED_PARTICIPANTS}.")


def check_exportable(path: Path, beside: Iterable[Path] = ()) -> None:
    """Refuse a table that TABLES does not name, or from which a count of 1 to 20 people can be read: shown as it is, as the rest of its
    parts, or as an "all" cell less the shown levels of one grouping, among rows that agree in everything but cell, counts and values.
    A value beside a hidden count or one of 0 is refused too. A table that counts people is read with those ``beside`` it, which have
    passed: two counts of one cell may not differ by 1 to 20 (they can come from other folds), nor may an "all" cell and one
    grouping's levels, each at the largest count that any of the tables shows."""
    table = TABLES.get(Path(path).name)
    if table is None:
        raise ValueError(f"{path}: no export rule names this table, so nothing says which of its columns count.")
    rows = read_table(path)
    counts, parts, values = table.counts.split(), table.parts.split(), table.values.split()

    for row in rows:
        if any(is_small(_number(row, column) or 0) for column in (*counts, *parts)):
            raise ValueError(f"{path}: a count below {MINIMUM_REPORTED_PARTICIPANTS} is shown.")
        if any(row.get(column) for column in values) and any(row.get(column) and not _number(row, column) for column in counts):
            raise ValueError(f"{path}: a suppressed cell shows a value.")
        controls = _people(row)[2] if table.counts == PEOPLE else None
        if controls is not None and (controls < 0 or is_small(controls)):
            raise ValueError(f"{path}: a row's cases leave a control count below {MINIMUM_REPORTED_PARTICIPANTS}, or exceed its rows.")
        whole = _number(row, counts[0]) if parts else None
        if whole is not None and is_small(whole - sum(_number(row, part) or 0 for part in parts)):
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
                    if total is not None and is_small(total - sum(level[index] or 0 for level in levels)):
                        raise ValueError(f"{path}: the all cell less the {grouping} levels it shows leaves a count below {MINIMUM_REPORTED_PARTICIPANTS}.")
