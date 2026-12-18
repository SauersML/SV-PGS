"""The text tables that a person gives and gets, and what a table of people says: the traits, the covariates and who is held out."""
from __future__ import annotations

import contextlib
import csv
import gzip
import hashlib
import io
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

import numpy as np

from sv_pgs._typing import BoolArray, F64Array
from sv_pgs.config import InputError, TraitType
from sv_pgs.progress import tell

MISSING = frozenset({"", "na", "nan", "n/a", "null", "."})
"""What stands in a table where a value isn't known, in any case."""
FAMILY = ("family", "fid")
"""The names, in small letters, of the column that says who is related."""
YES_NO = {"no": 0.0, "yes": 1.0, "false": 0.0, "true": 1.0, "control": 0.0, "case": 1.0}

Table = dict[str, list[str]]
"""The columns by their names, the values as they stand in the file; one that is missing is empty."""


def read_table(path: Path) -> Table:
    """A table with a line of names at the top, its columns apart by tabs, semicolons, commas or spaces, the first of these that the line has."""
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            head = handle.readline()
            handle.seek(0)
            apart = next((mark for mark in "\t;," if mark in head), None)
            rows = [row for row in (csv.reader(handle, delimiter=apart) if apart else (line.split() for line in handle)) if row]
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise InputError(f"{path} can't be read as a table of text: {error}") from error
    if len(rows) < 2:
        raise InputError(f"{path} needs a line with the columns' names and at least one line below it")
    names = [name.strip().removeprefix("#") for name in rows[0]]
    if twice := [name for name, times in Counter(names).items() if times > 1]:
        raise InputError(f"{path} has more than one column named {twice[0]!r}")
    for number, row in enumerate(rows, 1):
        if len(row) != len(names):
            raise InputError(f"{path}, line {number}: {len(row)} values, but the first line names {len(names)} columns")
    table = {name: ["" if value.strip().lower() in MISSING else value.strip() for value in column] for name, column in zip(names, zip(*rows[1:]))}
    return _with_points(path, table) if apart == ";" else table


def _with_points(path: Path, table: Table) -> Table:
    """A table with semicolons, where spreadsheets in much of Europe write a decimal comma: with a point in the columns that are numbers then. A table is written in one way, so where each comma could
    as well set thousands apart, 1,750 being 1750, all stay as they are, and a column that is used then is refused."""
    pointed = {name: [re.sub(r"^([+-]?\d+),(\d+)$", r"\1.\2", value) for value in values] for name, values in table.items()}
    pointed = {name: values for name, values in pointed.items() if values != table[name] and _numbers(values) is not None}
    commas = [value for name in pointed for value in table[name] if "," in value]
    if not commas:
        return table
    if all(re.fullmatch(r"[+-]?[1-9]\d{0,2},\d{3}", value) for value in commas):
        tell(f"{path.name}: numbers such as {commas[0]} in {', '.join(pointed)} may have a comma for decimals or for thousands, so they aren't read as numbers. Write a point, or no comma")
        return table
    tell(f"{path.name}: the comma in numbers such as {commas[0]} is read as a decimal one")
    return table | pointed


def write_table(path: Path, names: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    """Write a table apart by tabs, whole or not at all: numbers with six digits, and NA for one that there isn't."""
    def shown(value: object) -> str:
        if isinstance(value, (float, np.floating)):
            value = f"{value:.6g}"
        return "NA" if value == "nan" else str(value)

    aside = path.with_name(f".{path.name}.part")
    with open(aside, "w", encoding="utf-8") as handle:
        handle.write("\t".join(names) + "\n")
        handle.writelines("\t".join(map(shown, row)) + "\n" for row in rows)
    os.replace(aside, path)


@contextlib.contextmanager
def write_packed(path: Path) -> Iterator[TextIO]:
    """A gzipped text at ``path``. It holds neither its name nor the time, so the same text gives the same bytes."""
    with open(path, "wb") as handle, gzip.GzipFile("", "wb", fileobj=handle, mtime=0) as packed, io.TextIOWrapper(packed, encoding="utf-8") as text:
        yield text


def _numbers(values: Sequence[str]) -> F64Array | None:
    """The values as numbers, NaN where one is missing; None where one is no number."""
    try:
        return np.array([float(value) if value else np.nan for value in values])
    except ValueError:
        return None


def _no_number(values: Iterable[str]) -> str:
    """The first of the ``values`` that is there and is no number."""
    return next(value for value in values if value and _numbers([value]) is None)


def _yes_no(values: Sequence[str]) -> F64Array | None:
    """The values as 1 and 0, NaN where one is missing; None where one is no word of ``YES_NO``."""
    if not {value.lower() for value in values if value} <= YES_NO.keys():
        return None
    return np.array([YES_NO[value.lower()] if value else np.nan for value in values])


READING_COLUMNS = ("column", "used_as", "value", "read_as")


@dataclass(frozen=True)
class Reading:
    """How a fit read its table of people. Another table is read alike: a word that the fit doesn't know would else count as the group that the others are compared with, a sex that is 1 or 2 in the one
    and 0 or 1 in the other would be another number for everybody, and a trait that is 1 for everybody could be yes or no."""

    groups: dict[str, list[str]]
    """The words of each covariate that is a group, first the one that the others are compared with; and the numbers of one that has no more than two, which are groups as well."""
    one_is_no: frozenset[str]
    """The yes/no traits that are 1 for no and 2 for yes, PLINK's way."""

    def write(self, path: Path, traits: Mapping[str, TraitType], covariates: Sequence[str]) -> None:
        """A table with a line for each value of a yes/no trait or a group, and one for a column of numbers."""
        rows: list[tuple[str, str, str, str]] = []
        for trait, kind in traits.items():
            no, yes = ("1", "2") if trait in self.one_is_no else ("0", "1")
            rows += [(trait, "trait", no, "no"), (trait, "trait", yes, "yes")] if kind == TraitType.BINARY else [(trait, "trait", "NA", "number")]
        for name in covariates:
            words = self.groups.get(name, ["NA"])
            numbers = "NA" in words or _numbers(words) is not None
            rows += [(name, "covariate", word, "number" if numbers else "group" if place else "group that the others are compared with") for place, word in enumerate(words)]
        write_table(path, READING_COLUMNS, rows)

    @classmethod
    def read(cls, path: Path) -> Reading:
        table, groups, one_is_no = read_table(path), dict[str, list[str]](), set[str]()
        for column, used_as, value, read_as in zip(*(table[name] for name in READING_COLUMNS)):
            if used_as == "covariate" and value:
                groups.setdefault(column, []).append(value)
            elif (value, read_as) == ("1", "no"):
                one_is_no.add(column)
        return cls(groups, frozenset(one_is_no))


Notes = dict[str, list[str]]
"""What was made of a column, for whoever uses it."""


def _known(table: Table, own: str, notes: Notes) -> Table:
    """``table`` with nothing where a number only says that it isn't known. PLINK writes -9 there, which stands for itself where somebody else is below 0, or as -9.0; and a logarithm of 0 or a
    division by it is infinite."""
    known: dict[str, list[str]] = {}
    for name, values in table.items():
        if name != own and (numbers := _numbers(values)) is not None:
            infinite = np.isinf(numbers)
            minus_nine = np.array([value == "-9" for value in values]) & (not np.any(numbers[~infinite & (numbers != -9.0)] < 0.0))
            if count := int(minus_nine.sum()):
                notes[name].append(f"-9 for {count:,} people is taken as not known, PLINK's way to write that, because nobody else is below 0. Write -9.0 where it was measured")
            if count := int(infinite.sum()):
                notes[name].append(f"an infinite number for {count:,} people is taken as not known")
            values = ["" if unknown else value for unknown, value in zip((minus_nine | infinite).tolist(), values)]
        known[name] = values
    return known


def _once(path: Path, table: Table, own: str, notes: Notes) -> Table:
    """``table`` with one line for each person. Somebody who was measured several times has the mean of the numbers, and nothing where the lines say different words, different families, or different ones
    of two numbers: a column of two numbers is a yes or no, and so may be one of PLINK's 0, 1 and 2, where a mean of 1.5 would hide that its 0 is a missing value (``People.trait``)."""
    lines: dict[str, list[int]] = {}
    for line, name in enumerate(table[own]):
        lines.setdefault(name, []).append(line)
    several = [name for name, its in lines.items() if len(its) > 1]
    if not several:
        return table
    tell(f"{path.name}: {len(several):,} people, such as {several[0]}, have several lines, and each of them counts once")
    found: dict[str, list[str]] = {}
    for name, values in table.items():
        numbers, one_each, differ = _numbers(values), list[str](), 0
        measured = numbers is not None and len(set(numbers[~np.isnan(numbers)].tolist())) > 2 and not set(values) <= {"", "0", "1", "2"} and name.lower() not in FAMILY
        for its in lines.values():
            said = {values[line] for line in its if values[line]}
            differ += len(said) > 1
            one_each.append(next(iter(said), "") if len(said) < 2 else repr(float(np.nanmean(numbers[its]))) if measured else "")
        if differ:
            notes[name].append(f"{differ:,} people have lines that say different things, and " + ("the mean of their numbers counts" if measured else "count as not known"))
        found[name] = one_each
    return found


@dataclass(frozen=True)
class People:
    """The people of a table whose genotypes are there too."""

    path: Path
    table: Table
    names: list[str]
    store_columns: np.ndarray
    """Where each is in the store."""
    notes: Mapping[str, Sequence[str]] = field(default_factory=dict)
    """What was made of a column beside what stands in it, told where it is used (``_used``)."""

    @classmethod
    def read(cls, path: Path, in_store: Sequence[str], store: Path) -> People:
        """The people of the table at ``path``, by the column ``id`` (or PLINK's ``IID``), who are among those ``in_store``."""
        table = read_table(path)
        own = next((name for name in table if name.lower() in ("id", "iid")), None)
        if own is None:
            raise InputError(f"{path} has no column named id, which says who each line is about; its columns are {', '.join(table)}")
        if "" in table[own]:
            raise InputError(f"{path}, line {table[own].index('') + 2}: no {own}")
        notes: Notes = defaultdict(list)
        table = _once(path, _known(table, own, notes), own, notes)
        ids = table[own]
        places = {name: place for place, name in enumerate(in_store)}
        kept = [row for row, name in enumerate(ids) if name in places]
        if not kept:
            raise InputError(f"nobody in {path} has genotypes in {store}: the table has people such as {', '.join(ids[:3])}, the genotypes such as {', '.join(in_store[:3])}")
        tell(f"{path.name}: {len(kept):,} of its {len(ids):,} people have genotypes in {store}" + (f"; {len(in_store) - len(kept):,} people with genotypes aren't in it" if len(in_store) > len(kept) else ""))
        return cls(path, {name: [column[row] for row in kept] for name, column in table.items()}, [ids[row] for row in kept], np.array([places[ids[row]] for row in kept], dtype=np.int64), dict(notes))

    def column(self, name: str) -> list[str]:
        if name not in self.table:
            raise InputError(f"{self.path} has no column named {name!r}; its columns are {', '.join(self.table)}")
        return self.table[name]

    def _used(self, name: str) -> list[str]:
        """``column``, for a fit or a score; what was made of it is told."""
        values = self.column(name)
        for note in self.notes.get(name, ()):
            tell(f"{name}: {note}")
        return values

    def one_is_no(self, name: str) -> bool:
        """Whether a trait is written PLINK's way, 1 for no and 2 for yes."""
        numbers = _numbers(self.column(name))
        return numbers is not None and set(numbers[np.isfinite(numbers)].tolist()) == {1.0, 2.0}

    def trait(self, name: str) -> tuple[F64Array, TraitType]:
        """The trait, NaN where it isn't known, and its kind: yes/no where nothing but 0 and 1 stands there, PLINK's 1 and 2, or words such as yes and no."""
        values = self._used(name)
        if any(values) and (said := _yes_no(values)) is not None:
            return said, TraitType.BINARY
        numbers = _numbers(values)
        if numbers is None:
            raise InputError(f"{self.path}: {name} has the value {_no_number(values)!r}. A trait is a number, or 1 for yes and 0 for no; write NA where it isn't known")
        if self.one_is_no(name):
            tell(f"{name} is 1 or 2 for everybody, PLINK's way to write no and yes, and is taken as that")
            return numbers - 1.0, TraitType.BINARY
        known = set(numbers[np.isfinite(numbers)].tolist())
        if known == {0.0, 1.0, 2.0} and "0" in values:
            raise InputError(
                f"{self.path}: {name} is 0, 1 or 2 for everybody. PLINK writes 1 for no, 2 for yes and 0 where it isn't known: if that is meant, write NA instead of 0. If it is a number that was "
                "measured, write 0.0 instead of 0"
            )
        return numbers, TraitType.BINARY if known <= {0.0, 1.0} else TraitType.QUANTITATIVE

    def trait_as_fitted(self, name: str, kind: TraitType, one_is_no: bool) -> F64Array:
        """A trait that a model has, NaN where it isn't known. ``one_is_no``: how the fit's table wrote it. A table where it is 1 for everybody doesn't say by itself whether that means yes."""
        values = self._used(name)
        if kind == TraitType.BINARY and (said := _yes_no(values)) is not None:
            return said
        numbers = _numbers(values)
        if numbers is None:
            raise InputError(f"{self.path}: {name} has the value {_no_number(values)!r}, and the model has it as {'a yes/no trait' if kind == TraitType.BINARY else 'a number'}. Write NA where it isn't known")
        known = set(numbers[np.isfinite(numbers)].tolist())
        if kind != TraitType.BINARY or (known <= {0.0, 1.0} and not one_is_no):
            return numbers
        if known <= {1.0, 2.0} and (one_is_no or 2.0 in known):
            return numbers - 1.0
        raise InputError(
            f"{self.path}: {name} has values such as {', '.join(f'{value:g}' for value in sorted(known)[:3])}, and the table of the fit had {'1 for no and 2 for yes' if one_is_no else '0 for no and 1 for yes'}. "
            "Write it the same way, and NA where it isn't known"
        )

    def covariates(self, names: Sequence[str]) -> tuple[list[str], F64Array, dict[str, list[str]]]:
        """The covariates' names, the covariates as numbers [people, covariates], NaN where one is missing, and ``Reading.groups``. A column of words, such as a sex or a centre, becomes a column
        ``name=word`` for each word but the most frequent, 1 for who has it and 0 for the others."""
        made: dict[str, F64Array] = {}
        groups: dict[str, list[str]] = {}
        for name in names:
            values = self._used(name)
            if (numbers := _numbers(values)) is not None:
                made[name] = numbers
                words = {number: word for number, word in zip(numbers.tolist(), values) if not np.isnan(number)}
                if 1 <= len(words) <= 2:
                    groups[name] = [words[number] for number in sorted(words)]
                if len(words) == 1:
                    tell(f"the covariate {name} is {groups[name][0]} for everybody, so it says nothing")
                continue
            times = Counter(value for value in values if value)
            levels = [level for level, _times in times.most_common()]
            if (number := next((level for level in levels if _numbers([level]) is not None), None)) is not None:
                text = _no_number(levels)
                raise InputError(
                    f"{self.path}: the covariate {name} has numbers, such as {number}, and texts, such as {text!r}. Write NA where a number isn't known; if they are names of groups, give each one "
                    "that isn't a number"
                )
            if 2 * list(times.values()).count(1) > times.total():
                raise InputError(f"{self.path}: in the covariate {name} most people have a text that nobody else has, such as {levels[-1]!r}. A covariate is a number, or a group that several people share")
            groups[name] = levels
            made |= {f"{name}={level}": self._is(name, level) for level in levels[1:]}
            tell(f"the covariate {name} is {levels[0]} for everybody, so it says nothing" if len(levels) == 1 else f"the covariate {name} has the groups {', '.join(levels)}; the others are compared with {levels[0]}")
        return list(made), np.column_stack(list(made.values())) if made else np.zeros((len(self.names), 0)), groups

    def _is(self, name: str, level: str) -> F64Array:
        return np.array([float(value == level) if value else np.nan for value in self.column(name)])

    def as_fitted(self, names: Sequence[str], groups: Mapping[str, Sequence[str]]) -> F64Array:
        """The covariates that a model has under these ``names``, with the ``groups`` that its fit found (``covariates``), for these people."""
        made = {f"{name}={word}": (name, word) for name, words in groups.items() for word in words[1:]}
        for name in dict.fromkeys(made[column][0] if column in made else column for column in names):
            words, values = groups.get(name, []), self._used(name)
            if words and (known := _numbers(words)) is not None and (numbers := _numbers(values)) is not None:
                others = Counter(word for word, number in zip(values, numbers.tolist()) if not np.isnan(number) and number not in known)
            else:
                others = Counter(value for value in values if words and value and value not in words)
            for word, count in others.most_common(1):
                here = [value for value, _times in Counter(value for value in values if value).most_common()]
                more = f" and {len(here) - 5:,} more" if len(here) > 5 else ""  # five show how the column is written
                raise InputError(
                    f"{self.path}: the covariate {name} is {', '.join(sorted(here[:5]))}{more} here, and {', '.join(words)} in the table of the fit, which doesn't have {word!r}, the value of {count:,} of {len(values):,} here. "
                    "Change the values here to those of the fit's table that mean the same. Write NA for people of a group that the fit doesn't have: they get a score, but no prediction"
                )
        columns = []
        for name in names:
            if name in made:
                columns.append(self._is(*made[name]))
                continue
            numbers = _numbers(self.column(name))
            if numbers is None:
                raise InputError(f"{self.path}: the covariate {name} was a number where the model was fitted, and here it has texts")
            columns.append(numbers)
        return np.column_stack(columns) if columns else np.zeros((len(self.names), 0))

    def held_out(self, asked: str) -> BoolArray:
        """Who is held out: those whom the column ``asked`` marks with 1 or yes, or, where it is a number, that share of the people. The share is drawn from the IDs alone, so a person is on the same
        side in every run, and people with the same ``family`` (or PLINK's ``FID``) are on the same one."""
        if asked in self.table:
            marks = self._used(asked)
            chosen = [YES_NO.get(mark.lower(), {"1": 1.0, "0": 0.0, "": 0.0}.get(mark)) for mark in marks]
            if None in chosen:
                raise InputError(f"{self.path}: the column {asked} says who is held out, with 1 or yes; it has {marks[chosen.index(None)]!r}")
            return np.array(chosen, dtype=bool)
        try:
            share = float(asked)
        except ValueError:
            raise InputError(f"--hold-out is a share of the people, such as 0.2, or a column of {self.path.name}; {asked!r} is neither") from None
        if not 0.0 <= share < 1.0:
            raise InputError(f"--hold-out {asked}: a share lies between 0 and 1, and somebody has to be left to learn from")
        families = next((self._used(name) for name in self.table if name.lower() in FAMILY), [""] * len(self.names))
        together = [name if family in ("", "0") else f"family {family}" for name, family in zip(self.names, families)]
        # The first 8 bytes of a SHA-256 are a number that is uniform below 2**64.
        return np.array([int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") < share * 2.0**64 for name in together], dtype=bool)


def missing_by_name(names: Sequence[str], values: F64Array) -> Mapping[str, int]:
    """How many people have no value of each covariate, for those that somebody lacks."""
    return {name: count for name, count in zip(names, np.isnan(values).sum(axis=0).tolist()) if count}
