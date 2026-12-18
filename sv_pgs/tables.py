"""The text tables that a person gives and gets, and what a table of people says: the traits, the covariates and who is held out."""
from __future__ import annotations

import contextlib
import csv
import gzip
import hashlib
import io
import os
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np

from sv_pgs._typing import BoolArray, F64Array
from sv_pgs.config import InputError, TraitType
from sv_pgs.progress import tell

MISSING = frozenset({"", "na", "nan", "n/a", "null", "."})
"""What stands in a table where a value isn't known, in any case."""
YES_NO = {"no": 0.0, "yes": 1.0, "false": 0.0, "true": 1.0, "control": 0.0, "case": 1.0}
_MOST_LEVELS = 50
"""The most different texts that a covariate may have; a column with more is hardly a group that people belong to."""

Table = dict[str, list[str]]
"""The columns by their names, the values as they stand in the file; one that is missing is empty."""


def read_table(path: Path) -> Table:
    """A table with a line of names at the top, its columns apart by tabs, commas or spaces, whichever that line has."""
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            head = handle.readline()
            handle.seek(0)
            apart = next((mark for mark in "\t," if mark in head), None)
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
    return {name: ["" if value.strip().lower() in MISSING else value.strip() for value in column] for name, column in zip(names, zip(*rows[1:]))}


def write_table(path: Path, names: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    """Write a table apart by tabs, whole or not at all: numbers with six digits, and NA for one that there isn't."""
    def shown(value: object) -> str:
        if isinstance(value, (float, np.floating)):
            return "NA" if np.isnan(value) else f"{value:.6g}"
        return str(value)

    aside = path.with_name(f".{path.name}.part")
    with open(aside, "w", encoding="utf-8") as handle:
        handle.write("\t".join(names) + "\n")
        handle.writelines("\t".join(map(shown, row)) + "\n" for row in rows)
    os.replace(aside, path)


@contextlib.contextmanager
def write_packed(path: Path) -> Iterator[TextIO]:
    """A gzipped text at ``path``. It holds neither its name nor the time, so the same text gives the same bytes."""
    # Level 4 of gzip's nine, chosen by hand: measure what the size and the time of an import's texts need.
    with open(path, "wb") as handle, gzip.GzipFile("", "wb", 4, handle, mtime=0) as packed, io.TextIOWrapper(packed, encoding="utf-8") as text:
        yield text


def _numbers(values: Sequence[str]) -> F64Array | None:
    """The values as numbers, NaN where one is missing; None where one is no number."""
    try:
        return np.array([float(value) if value else np.nan for value in values])
    except ValueError:
        return None


@dataclass(frozen=True)
class People:
    """The people of a table whose genotypes are there too."""

    path: Path
    table: Table
    names: list[str]
    store_columns: np.ndarray
    """Where each is in the store."""

    @classmethod
    def read(cls, path: Path, in_store: Sequence[str], store: Path) -> People:
        """The people of the table at ``path``, by the column ``id`` (or PLINK's ``IID``), who are among those ``in_store``."""
        table = read_table(path)
        own = next((name for name in table if name.lower() in ("id", "iid")), None)
        if own is None:
            raise InputError(f"{path} has no column named id, which says who each line is about; its columns are {', '.join(table)}")
        ids = table[own]
        if "" in ids:
            raise InputError(f"{path}, line {ids.index('') + 2}: no {own}")
        if twice := [name for name, times in Counter(ids).items() if times > 1]:
            raise InputError(f"{path} has more than one line for {len(twice):,} people, such as {twice[0]}; each person needs one")
        places = {name: place for place, name in enumerate(in_store)}
        kept = [row for row, name in enumerate(ids) if name in places]
        if not kept:
            raise InputError(f"nobody in {path} has genotypes in {store}: the table has people such as {', '.join(ids[:3])}, the genotypes such as {', '.join(in_store[:3])}")
        tell(f"{path.name}: {len(kept):,} of its {len(ids):,} people have genotypes in {store}" + (f"; {len(in_store) - len(kept):,} people with genotypes aren't in it" if len(in_store) > len(kept) else ""))
        return cls(path, {name: [column[row] for row in kept] for name, column in table.items()}, [ids[row] for row in kept], np.array([places[ids[row]] for row in kept], dtype=np.int64))

    def column(self, name: str) -> list[str]:
        if name not in self.table:
            raise InputError(f"{self.path} has no column named {name!r}; its columns are {', '.join(self.table)}")
        return self.table[name]

    def trait(self, name: str) -> tuple[F64Array, TraitType]:
        """The trait, NaN where it isn't known, and its kind: yes/no where nothing but 0 and 1 stands there, PLINK's 1 and 2, or words such as yes and no."""
        values = self.column(name)
        said = {value.lower() for value in values if value}
        if not said:
            raise InputError(f"{self.path}: nobody has a value of {name}")
        if said <= YES_NO.keys():
            return np.array([YES_NO[value.lower()] if value else np.nan for value in values]), TraitType.BINARY
        numbers = _numbers(values)
        if numbers is None:
            odd = next(value for value in values if value and _numbers([value]) is None)
            raise InputError(f"{self.path}: {name} has the value {odd!r}. A trait is a number, or 1 for yes and 0 for no; write NA where it isn't known")
        known = numbers[np.isfinite(numbers)]
        if set(known.tolist()) == {1.0, 2.0}:
            tell(f"{name} is 1 or 2 for everybody, PLINK's way to write no and yes, and is taken as that")
            return numbers - 1.0, TraitType.BINARY
        # PLINK's files write -9 for a missing value.
        if -9.0 in known and np.count_nonzero(known == -9.0) > 1 and known[known != -9.0].min(initial=np.inf) >= 0.0:
            raise InputError(f"{self.path}: {name} is -9 for {np.count_nonzero(known == -9.0):,} people and never below 0 for anybody else. That is how PLINK writes a missing value; write NA instead")
        return numbers, TraitType.BINARY if set(known.tolist()) <= {0.0, 1.0} else TraitType.QUANTITATIVE

    def covariates(self, names: Sequence[str]) -> tuple[list[str], F64Array]:
        """The covariates as numbers [people, covariates], NaN where one is missing, and their names. A column of words, such as a sex or a centre, becomes a column
        ``name=word`` for each word but the most frequent, 1 for who has it and 0 for the others."""
        made: dict[str, F64Array] = {}
        for name in names:
            values = self.column(name)
            if (numbers := _numbers(values)) is not None:
                made[name] = numbers
                continue
            levels = [level for level, _times in Counter(value for value in values if value).most_common()]
            if len(levels) > _MOST_LEVELS:
                raise InputError(f"{self.path}: the covariate {name} has {len(levels):,} different texts, such as {levels[0]!r}. A covariate is a number, or a group that many people share")
            made |= {f"{name}={level}": self._is(name, level) for level in levels[1:]}
            tell(f"the covariate {name} has the groups {', '.join(levels)}; each is compared with {levels[0]}")
        return list(made), np.column_stack(list(made.values())) if made else np.zeros((len(self.names), 0))

    def _is(self, name: str, level: str) -> F64Array:
        return np.array([float(value == level) if value else np.nan for value in self.column(name)])

    def as_fitted(self, names: Sequence[str]) -> F64Array:
        """The covariates that a model has under these ``names`` (``covariates``), for these people."""
        columns = []
        for name in names:
            source, group, level = name.partition("=")
            if name not in self.table and group:
                columns.append(self._is(source, level))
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
            marks = self.column(asked)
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
        family = next((name for name in self.table if name.lower() in ("family", "fid")), None)
        together = [name if family is None or self.table[family][row] in ("", "0") else f"family {self.table[family][row]}" for row, name in enumerate(self.names)]
        # Eight bytes of the hash are 64 bits: a number below 2^64, spread evenly.
        return np.array([int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") < share * 2.0**64 for name in together], dtype=bool)


def missing_by_name(names: Sequence[str], values: F64Array) -> Mapping[str, int]:
    """How many people have no value of each covariate, for those that somebody lacks."""
    return {name: count for name, count in zip(names, np.isnan(values).sum(axis=0).tolist()) if count}
