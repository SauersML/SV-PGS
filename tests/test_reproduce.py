"""A result is made again by its recipe, and a number that comes out differently is told."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks import reproduce

RECIPE = """
data = "made up"
cores = 1
memory_gb = 1
hours = 0.1

[[step]]
each = {seed = [0, 1], people = "10-11"}
run = "echo {seed} {people} >> $OUT/seen.txt"

[[step]]
run = "printf 'method\\tseed\\tr2\\tseconds\\tconverged\\nridge\\t0\\t0.5\\t9\\tyes\\nridge\\t1\\t0.7\\t9\\tyes\\n' > $OUT/fits.tsv"

[[quick]]
run = "printf 'method\\tr2\\nridge\\t0.5\\nridge\\t0.7\\nother\\t0.1\\n' > $OUT/small.tsv"

[[expect]]
table = "small.tsv"
row = {method = "ridge"}
column = "r2"
value = 0.61
within = 0.02
"""
FITS = "method\tseed\tr2\tseconds\tconverged\nridge\t0\t0.501\t3\tyes\nridge\t1\t0.7\t3\tyes\n"


@pytest.fixture
def results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """One result with a recipe in a small repository, and a stand-in for ``uv`` that runs what follows ``uv run -q``."""
    folder = tmp_path / "results"
    (folder / "gain").mkdir(parents=True)
    (folder / "gain" / "run.toml").write_text(RECIPE)
    (folder / "gain" / "fits.tsv").write_text(FITS)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "uv").write_text('#!/bin/sh\nshift 2\nexec "$@"\n')
    (tmp_path / "bin" / "uv").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:/usr/bin:/bin")
    (tmp_path / "repository").mkdir()
    for words in ("init -q", "-c user.name=a -c user.email=a@example.org commit -q --allow-empty -m first"):
        subprocess.run(["git", *words.split()], cwd=tmp_path / "repository", check=True)
    monkeypatch.setattr(reproduce, "REPOSITORY", tmp_path / "repository")
    monkeypatch.setattr(reproduce, "RESULTS", folder)
    return folder


def _command(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["reproduce", *arguments])
    with pytest.raises(SystemExit) as ended:
        reproduce.main()
    return int(ended.value.code or 0)


def test_a_result_that_comes_out_the_same_ends_well(results: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]) -> None:
    assert _command(monkeypatch, "gain", "--work", str(tmp_path / "work")) == 0
    assert (tmp_path / "work" / "gain" / "seen.txt").read_text() == "0 10\n0 11\n1 10\n1 11\n"
    repository = tmp_path / "repository"
    assert [path.name for path in repository.iterdir()] == [".git"]
    assert len(subprocess.run(["git", "worktree", "list"], cwd=repository, check=True, capture_output=True, text=True).stdout.splitlines()) == 1
    assert "same: 2 of 2 rows are there again" in capfd.readouterr().out


@pytest.mark.parametrize(("old", "new", "told"), [("0.501", "0.52", "r2 is off by up to 0.02"), ("3\tyes\nridge\t1", "3\tno\nridge\t1", "1 ended in another way"), ("ridge\t0", "ridge\t5", "1 of 2 rows")])
def test_what_differs_is_told_and_ends_badly(results: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], old: str, new: str, told: str) -> None:
    (results / "gain" / "fits.tsv").write_text(FITS.replace(old, new))
    assert _command(monkeypatch, "gain") == 1
    assert told in capfd.readouterr().out


def test_the_small_version_is_held_to_its_own_number(results: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]) -> None:
    assert _command(monkeypatch, "--quick") == 0
    assert "r2 of ridge: 0.6, expected 0.61" in capfd.readouterr().out
    (results / "gain" / "run.toml").write_text(RECIPE.replace("0.61", "0.65"))
    assert _command(monkeypatch, "--quick") == 1


def test_a_step_that_fails_ends_it(results: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]) -> None:
    (results / "gain" / "run.toml").write_text(RECIPE.replace("echo {seed}", "false | cat; echo {seed}"))
    assert _command(monkeypatch, "gain") == 1
    assert "FAILED" in capfd.readouterr().out


def test_every_recipe_can_be_read() -> None:
    for name, recipe in reproduce.recipes().items():
        assert {"data", "step"} <= set(recipe), name
        assert ("quick" in recipe) == ("expect" in recipe), name
        for step in (*recipe["step"], *recipe.get("quick", ())):
            assert not reproduce.re.search(r"(?<!\$)\{\w+\}", "".join(reproduce.commands(step))), f"{name}: a name in braces that `each` doesn't fill"
