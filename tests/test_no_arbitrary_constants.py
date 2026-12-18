"""Every number in the code has its reason beside it.

A number is exempt by its form: 0, 1, -1, 2 and halves; indices and slices; square, cube and inverse exponents; ``axis=``-style arguments; what stands only inside a
formatted string (display, never results); and the version tables, whose numbers name what a step or unit writes. Every other one says why it is this one and no other:
a specification or file format with its source, a mathematical constant, a definition, a derivation, the setting of a foreign program whose output we have to match, or a
unit. The reason stands in the number's own statement, in the comment above it or the string below it. It may also stand further off, in the text of the number's function,
above a run of constants or beside a statement of more than ``SHORT`` lines, but there it names the number: whoever changes the number then changes the reason too.
A number that somebody chose says "by hand" there, and what replaces it: these are debt, and the strict xfail lists them until the last is gone.

Any other number is an arbitrary constant: derive it, learn it, measure it at runtime, or delete the feature that needed it.
"""
from __future__ import annotations

import ast
import io
import re
import tokenize
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.search_constants import BY_HAND, REASONS
from tests.sources import SOURCES

EXEMPT_VALUES = frozenset({0, 1, -1, 2, 0.5, -0.5})
EXEMPT_EXPONENTS = frozenset({2, 3, -1, -2, 0.5, -0.5, 1.5, -1.5})
EXEMPT_KEYWORDS = frozenset({"axis", "ndim", "ord", "stacklevel", "maxsplit", "indent"})
VERSION_TABLES = frozenset({"STEP_VERSIONS", "UNIT_VERSIONS"})
SHORT = 8
SCOPES = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


def _literal(node: ast.AST) -> complex | None:
    sign, node = (-1, node.operand) if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) else (1, node)
    return sign * node.value if isinstance(node, ast.Constant) and type(node.value) in (int, float, complex) else None


def _numbers(node: ast.AST) -> Iterator[tuple[int, complex]]:
    """(line, value) of every number that isn't exempt by its form."""
    value = _literal(node)
    if value is not None:
        if value not in EXEMPT_VALUES:
            yield node.lineno, value
        return
    if isinstance(node, ast.JoinedStr) or isinstance(node, ast.keyword) and node.arg in EXEMPT_KEYWORDS:
        return
    if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in VERSION_TABLES:
        return
    for child in ast.iter_child_nodes(node):
        index = isinstance(node, ast.Subscript) and child is node.slice
        exponent = isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and child is node.right and _literal(child) in EXEMPT_EXPONENTS
        if not index and not exponent:
            yield from _numbers(child)


def _named(text: str) -> set[float]:
    """The numbers that a text names, 10,000 and 1e-9 and 0xff among them."""
    decimal = re.findall(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?(?!\w)", text)
    return {float(found.replace(",", "")) for found in decimal} | {float(int(found, 16)) for found in re.findall(r"\b0x[0-9a-f]+", text)}


def _reasons(path: Path) -> Iterator[tuple[str, complex, str]]:
    """(place, value, its reason or "") of every number of a file that isn't exempt. The search for the prior leaves the package: the reasons of its numbers stand in
    tests/search_constants.py and go with it."""
    source = path.read_text()
    tree, lines = ast.parse(source), source.split("\n")
    comments = {token.start[0]: token.string.lstrip("# ") for token in tokenize.generate_tokens(io.StringIO(source).readline) if token.type == tokenize.COMMENT}
    statements = [node for node in ast.walk(tree) if isinstance(node, ast.stmt)]
    below = {node.lineno: node.value.value for node in statements if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)}
    for line, value in _numbers(tree):
        around = [node for node in statements if node.lineno <= line <= node.end_lineno]
        inner = max(around, key=lambda node: (node.lineno, -node.end_lineno))
        last = line if hasattr(inner, "body") else inner.end_lineno
        above = inner.lineno
        while above > 1 and lines[above - 2].lstrip().startswith("#"):
            above -= 1
        beside = " ".join([*(comments.get(place, "") for place in range(above, last + 1)), below.get(last + 1, "")])
        scopes = [node for node in around if isinstance(node, SCOPES)]
        run = above
        while run > 1 and lines[run - 2].strip():
            run -= 1
        further = [comments.get(place, "") for first, end in [(run, last), *((node.lineno, node.end_lineno) for node in scopes)] for place in range(first, end + 1)]
        text = " ".join([beside, *(ast.get_docstring(node) or "" for node in scopes), *further])
        short = hasattr(inner, "body") or inner.end_lineno - inner.lineno < SHORT
        either = {float(abs(value)), -float(abs(value))}
        if short and len(beside.split()) > 1:
            reason = beside
        elif either & _named(" ".join(re.findall(r"((?:[^\s,:]+, )*[^\s,:]+): [^.]*?by hand", text))):
            reason = "chosen by hand, as its function or table says"
        elif either & _named(text):
            reason = "named further off"
        else:
            reason = "by hand" if value in BY_HAND.get(path.name, ()) else "one of the search" if value in REASONS.get(path.name, ()) else ""
        yield f"{path.name}:{line}", value, reason


def test_every_number_in_the_code_has_its_reason_beside_it() -> None:
    bare = [f"{place} = {value!r}" for path in SOURCES for place, value, reason in _reasons(path) if not reason]
    assert not bare, "numbers without a reason (derive, learn or measure them, or delete the feature; or write beside them why they can't be others):\n  " + "\n  ".join(bare)


@pytest.mark.xfail(strict=True, reason="numbers chosen by hand remain; each says what replaces it")
def test_no_number_is_chosen_by_hand() -> None:
    chosen = [f"{place} = {value!r}: {reason}" for path in SOURCES for place, value, reason in _reasons(path) if "by hand" in reason]
    assert not chosen, "\n  ".join(chosen)
