"""The tables in benchmarks/results and the overview are what the fits' rows give."""
from __future__ import annotations

import math
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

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


def test_a_prediction_stands_beside_its_result_or_alone(tmp_path: Path) -> None:
    where = {"scenario": "sv_10", "heritability": 0.05, "trained": "all", "people": 1000, "scored": "all", "measure": "r2", "commit": "0123456789ab"}
    predictions = [{**where, "what": "with", "predicted": "0.6"}, {**where, "what": "with - without", "predicted": "0.2"}]
    _write(tmp_path, "fits.tsv", summarize.FITS, [_fit(0, "with", 0.5)])
    _write(tmp_path, "predicted.tsv", summarize.PREDICTED, predictions)
    rows = _rows(tmp_path)
    assert rows["all", "r2", "with"]["predicted"] == "0.6" and rows["all", "r2", "with"]["seeds"] == 1
    assert rows["all", "r2", "with - without"]["predicted"] == "0.2" and rows["all", "r2", "with - without"]["seeds"] == 0


def test_the_same_method_on_other_variants_is_a_method_of_its_own(tmp_path: Path) -> None:
    _write(tmp_path, "fits.tsv", summarize.FITS, [_fit(0, "ridge", 0.5), _fit(0, "ridge", 0.4, variants="without SVs")])
    _write(tmp_path, "compare.tsv", summarize.COMPARE, [{"first": "ridge", "second": "ridge, without SVs", "measure": "r2"}])
    assert _rows(tmp_path)["all", "r2", "ridge - ridge, without SVs"]["mean"] == pytest.approx(0.1)


def test_a_folder_s_own_tables_stand_beside_the_summary_or_instead_of_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "benchmarks" / "results" / "speed"
    _write(folder, "fits.tsv", summarize.FITS, [_fit(0, "with", 0.5)])
    (folder / "README.md").write_text("# How fast?\n\n**Answer:** Fast.\n")
    (tmp_path / "benchmarks" / "README.md").write_text("<!-- results -->\n<!-- /results -->\n")
    monkeypatch.setitem(summarize.OWN_TABLES, "speed", "speed")
    for own in ({"parts.tsv": "part\n"}, {"summary.tsv": "own\n"}):
        monkeypatch.setattr(summarize, "import_module", lambda name, own=own: SimpleNamespace(tables=lambda _folder: dict(own)))
        made = summarize.made_files(tmp_path)
        assert all(made[folder / name] == text for name, text in own.items()) and folder / "summary.tsv" in made


def test_a_named_folder_is_made_without_the_others_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results = tmp_path / "benchmarks" / "results"
    for name in ("gain", "speed"):
        _write(results / name, "fits.tsv", summarize.FITS, [_fit(0, "with", 0.5)])
        (results / name / "README.md").write_text(f"# {name}?\n")
    page = tmp_path / "benchmarks" / "README.md"
    page.write_text("<!-- results -->\n<!-- /results -->\n")
    monkeypatch.setitem(summarize.OWN_TABLES, "speed", "no_such_module")
    made = summarize.made_files(tmp_path, "gain")
    assert set(made) == {results / "gain" / "summary.tsv", page} and "speed?" in made[page]
    with pytest.raises(ValueError, match="spede"):
        summarize.made_files(tmp_path, "spede")


def test_a_method_s_rows_show_its_seconds_and_how_many_converged(tmp_path: Path) -> None:
    _write(tmp_path, "compare.tsv", summarize.COMPARE, [{"first": "with", "second": "without", "measure": "r2", "per": ""}])
    fits = [_fit(seed, method, 0.5, seconds=seconds, converged=converged) for method in ("with", "without")
            for seed, seconds, converged in ((0, 10, "yes"), (1, 90, "no"), (2, 20, "yes"), (3, "", "yes"))]
    _write(tmp_path, "fits.tsv", summarize.FITS, [*fits, _fit(4, "with", "", seconds=500, converged="no")])
    rows = _rows(tmp_path)
    # The fit without an r2 is in neither.
    assert (rows["all", "r2", "with"]["median_seconds"], rows["all", "r2", "with"]["converged"]) == (20, 0.75)
    assert (rows["converged", "r2", "with"]["median_seconds"], rows["converged", "r2", "with"]["converged"]) == (15, 1)
    assert rows["all", "r2", "with - without"]["median_seconds"] is None


def test_a_repeated_fit_is_compared_with_the_first(tmp_path: Path) -> None:
    _write(tmp_path, "fits.tsv", summarize.FITS, [_fit(0, "with", 0.5), _fit(1, "with", 0.6)])
    _write(tmp_path, "repeated.tsv", summarize.FITS, [_fit(1, "with", 0.601)])
    rows = _rows(tmp_path)
    repeat = rows["all", "r2", "with, repeated - with"]
    assert (repeat["seeds"], repeat["left_out"], repeat["mean"]) == (1, 0, pytest.approx(0.001))
    assert not [row for row in rows if row[2] == "with, repeated"]  # its own means would say nothing more
    # Seconds that the first fit never had are not missed. A repeat that failed is.
    _write(tmp_path, "fits.tsv", summarize.FITS, [_fit(0, "with", 0.5, seconds="")])
    _write(tmp_path, "repeated.tsv", summarize.FITS, [_fit(0, "with", "", seconds=9, note="failed")])
    rows = _rows(tmp_path)
    assert ("all", "seconds", "with, repeated - with") not in rows
    assert (rows["all", "r2", "with, repeated - with"]["seeds"], rows["all", "r2", "with, repeated - with"]["left_out"]) == (0, 1)


@pytest.mark.parametrize(("fits", "message"), [
    ([_fit(0, "with", 0.5), _fit(0, "with", 0.6)], "twice"),
    ([_fit(0, "with", 0.5, converged="maybe")], "yes, no or empty"),
])
def test_a_row_that_cannot_be_right_is_refused(tmp_path: Path, fits: list[dict[str, object]], message: str) -> None:
    _write(tmp_path, "fits.tsv", summarize.FITS, fits)
    with pytest.raises(ValueError, match=message):
        list(summarize.summary_rows(tmp_path))


def test_a_missing_column_or_field_is_named(tmp_path: Path) -> None:
    _write(tmp_path, "compare.tsv", summarize.COMPARE, [{"first": "with", "second": "without", "measure": "r2", "per": "share"}])
    _write(tmp_path, "fits.tsv", summarize.FITS, [_fit(0, "with", 0.5)])
    with pytest.raises(ValueError, match="lacks the columns share"):
        list(summarize.summary_rows(tmp_path))
    (tmp_path / "fits.tsv").write_text("scenario\tseed\nsv_10\t0\n")
    with pytest.raises(ValueError, match="lacks the columns commit"):
        summarize.read_table(tmp_path / "fits.tsv", ("scenario", "commit"))
    (tmp_path / "fits.tsv").write_text("scenario\tseed\nsv_10\n")
    with pytest.raises(ValueError, match="line 2"):
        summarize.read_table(tmp_path / "fits.tsv", ("scenario",))


def test_the_page_on_svs_shows_each_case_that_has_pairs(tmp_path: Path) -> None:
    own = {"people": 10000, "share": "", "strength_per_causal": 2.0}
    fits = [_fit(seed, method, r2, variants=variants, sv_share=share, **own) for seed, share in ((0, 0.2), (1, 0.5))
            for method, variants, r2 in (("one_density", "all", 0.6), ("one_density", "without SVs", 0.5 - share), ("full", "all", 0.6), ("full", "without SVs", 0.5))]
    fits += [_fit(2, "one_density", 0.9, sv_share=0.3, **own), {**fits[0], "seed": 3, "scenario": "sv_10_often"}]
    fits[2]["converged"] = "no"
    _write(tmp_path, "fits.tsv", (*summarize.FITS, "sv_share", "strength_per_causal"), fits)
    _header, _line, *cases = summarize.gain_table(tmp_path).splitlines()
    # Differences .3 and .6 at shares .2 and .5: .9 / .7, and 1.2 or 1.5 without one of them.
    assert cases == ["| 1% of the SVs causal | 40,000 people | 2 | 0.35 | 0.150 | +0.450 (0.150) | +1.29 (0.15) | +0.100 (0.000), 1 of 4 fits not converged |"]


def test_the_overview_takes_each_question_and_answer_from_its_readme(tmp_path: Path) -> None:
    page = tmp_path / "benchmarks" / "README.md"
    folder = tmp_path / "benchmarks" / "results" / "gain"
    _write(folder, "fits.tsv", summarize.FITS, [_fit(0, "with", 0.5)])
    (folder / "README.md").write_text("# Do SVs help?\n\n**Answer.** Yes, by\n.1.\n\nMore.\n")
    page.write_text("Before.\n<!-- results -->\nstale\n<!-- /results -->\nAfter.\n")
    made = summarize.made_files(tmp_path)
    assert "| Do SVs help? | Yes, by .1. | [`gain`](results/gain) |" in made[page]
    assert made[page].startswith("Before.\n") and made[page].endswith("After.\n") and "stale" not in made[page]
    assert made[folder / "summary.tsv"].splitlines()[1].startswith("sv_10\t0.05\tall\t1000\tall\tall\tr2\twith\t1\t0.5\t")
    (folder / "README.md").write_text("# Do SVs help?\n\nRunning.\n")
    (folder / "fits.tsv").unlink()
    made = summarize.made_files(tmp_path)
    assert "| Do SVs help? | Not known yet. |" in made[page] and list(made) == [page]
    (folder / "README.md").write_text("Do SVs help?\n")
    with pytest.raises(ValueError, match="gain/README.md"):
        summarize.made_files(tmp_path)
