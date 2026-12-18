"""The tables in benchmarks/results and the overview are what the fits' rows give."""
from __future__ import annotations

import math
import os
import re
import subprocess
from pathlib import Path

import pytest

from benchmarks import summarize

LARGEST_FOLDER = 1_000_000
"""Bytes: the results are small text, and genotypes, models and logs stay out."""


def _fit(seed: int, method: str, r2: float | str, **others: object) -> dict[str, object]:
    return {"scenario": "sv_10", "heritability": 0.05, "seed": seed, "trained": "all", "people": 1000, "records": 50, "variants": "all", "method": method,
            "scored": "all", "r2": r2, "converged": "yes", "commit": "0123456789ab", "share": 0.5, **others}


def _write(folder: Path, name: str, columns: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(summarize.table_text(columns, rows))


def _rows(folder: Path) -> dict[tuple[object, ...], dict[str, object]]:
    return {(row["fits"], row["measure"], row["what"]): row for row in summarize.summary_rows(folder)}


def _cells(text: str) -> list[float | str]:
    """A table's cells, numbers without what rounding makes different on another processor: 2e-16 is 0."""
    def cell(word: str) -> float | str:
        try:
            return round(float(word), 12)
        except ValueError:
            return word

    return [cell(word) for word in re.split(r"[\t\n]", text)]


def test_every_table_in_the_repository_is_what_the_fits_give() -> None:
    made = summarize.made_files(summarize.REPOSITORY)
    for path, text in made.items():
        assert _cells(path.read_text(encoding="utf-8")) == _cells(text), f"{path.name} in {path.parent.name}: run python -m benchmarks.summarize"
        if path.name == "summary.tsv":
            assert sum(file.stat().st_size for file in path.parent.iterdir()) <= LARGEST_FOLDER


def test_every_fit_s_commit_can_still_be_fetched() -> None:
    def git(*arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *arguments], cwd=summarize.REPOSITORY, capture_output=True, text=True)

    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("this checkout has no history")
    tables = [path for name in ("fits.tsv", "repeated.tsv") for path in (summarize.REPOSITORY / "benchmarks" / "results").glob(f"*/{name}")]
    commits = {row["commit"]: path for path in tables for row in summarize.read_table(path, ("commit",)) if row["commit"]}
    lost = [f"{path.parent.name}/{path.name}: {commit}" for commit, path in commits.items() if git("merge-base", "--is-ancestor", commit, "HEAD").returncode
            and not git("for-each-ref", f"--contains={commit}", "refs/tags/experiment").stdout]
    # A tag that isn't here may only not have been fetched. GitHub's run fetches them all.
    if lost and "GITHUB_ACTIONS" not in os.environ:
        pytest.skip(f"neither in main nor under a tag here: {', '.join(lost)}. git fetch origin 'refs/tags/experiment/*:refs/tags/experiment/*' brings the tags")
    assert not lost, "neither in main nor under a tag experiment/FOLDER/COMMIT"


def test_a_comparison_pairs_by_seed_and_names_what_it_leaves_out(tmp_path: Path) -> None:
    fits = [_fit(0, "with", 0.5), _fit(0, "without", 0.4), _fit(1, "with", 0.7, share=1.0), _fit(1, "without", 0.4),
            _fit(2, "with", 0.9, converged="no", share=1.0), _fit(2, "without", 0.4), _fit(3, "with", "", note="out of memory"), _fit(3, "without", 0.4),
            _fit(4, "with", 0.8)]
    _write(tmp_path, "fits.tsv", (*summarize.FITS, "share"), fits)
    _write(tmp_path, "compare.tsv", summarize.COMPARE, [{"first": "with", "second": "without", "measure": "r2", "per": "share"}])
    rows = _rows(tmp_path)
    assert rows["all", "r2", "with"]["mean"] == pytest.approx(0.725) and rows["all", "r2", "with"]["why"] == "1 out of memory"
    gain = rows["all", "r2", "with - without"]
    # The differences are .1, .3 and .5: mean .3, standard deviation .2.
    assert (gain["seeds"], gain["mean"], gain["se"]) == (3, pytest.approx(0.3), pytest.approx(0.2 / math.sqrt(3)))
    assert gain["left_out"] == 2 and gain["why"] == "1 with: out of memory; 1 without: not run" and gain["commits"] == "01234567"
    # Per unit of the share: .9 / 2.5; without one seed each .8 / 2, .6 / 1.5 and .4 / 1.5.
    ratio, others = rows["all", "r2 per share", "with - without"], (0.4, 0.4, 0.4 / 1.5)
    centre = sum(others) / 3
    assert ratio["mean"] == pytest.approx(0.36) and ratio["se"] == pytest.approx(math.sqrt(2 / 3 * sum((other - centre) ** 2 for other in others)))
    settled = rows["converged", "r2", "with - without"]
    assert settled["seeds"] == 2 and settled["mean"] == pytest.approx(0.2) and "1 with: not converged" in settled["why"]
    assert ("converged", "r2", "without") not in rows and ("all", "seconds", "with") not in rows


@pytest.mark.parametrize(("fits", "message"), [
    ([_fit(0, "with", 0.5), _fit(0, "with", 0.6)], "twice"),
    ([_fit(0, "with", 0.5, converged="maybe")], "yes, no, failed or empty"),
])
def test_a_row_that_cannot_be_right_is_refused(tmp_path: Path, fits: list[dict[str, object]], message: str) -> None:
    _write(tmp_path, "fits.tsv", summarize.FITS, fits)
    with pytest.raises(ValueError, match=message):
        list(summarize.summary_rows(tmp_path))
