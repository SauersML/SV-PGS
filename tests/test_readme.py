"""The README's example, exactly as it is printed there, from made-up files to scores that open in a spreadsheet; then new people, and a version of the model to give away, as the page says."""
from __future__ import annotations

import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.example import GENETIC, NEW_PEOPLE, PEOPLE
from sv_pgs.results import ACCURACY, ACCURACY_COLUMNS, PEOPLE as ROLES, SCORE_COLUMNS, SCORES, SUMMARY, TYPES
from sv_pgs.tables import read_table

README = Path(__file__).parents[1] / "README.md"


def _run(line: str, folder: Path) -> str:
    program, *arguments = shlex.split(line)
    assert program == "sv-pgs"
    done = subprocess.run([sys.executable, "-m", "sv_pgs.cli", *arguments], cwd=folder, capture_output=True, text=True, check=False)
    assert done.returncode == 0, f"{line}\n{done.stdout}\n{done.stderr}"
    return done.stdout


@pytest.mark.slow
def test_the_readme_s_commands_go_from_files_to_scores(tmp_path: Path) -> None:
    commands = re.search(r"## Try it.*?```bash\n(.*?)```", README.read_text(), re.DOTALL)
    assert commands is not None
    lines = commands[1].splitlines()
    assert [shlex.split(line)[1] for line in lines] == ["example", "import", "fit", "score"]
    said = [_run(line, tmp_path) for line in lines]
    result = tmp_path / "demo" / "result"
    assert (result / SUMMARY).read_text() in said[2]

    accuracy = read_table(result / ACCURACY)
    assert tuple(accuracy) == ACCURACY_COLUMNS and accuracy["from"] == ["score", "covariates", "both"]
    assert 0.6 * GENETIC < float(accuracy["value"][0]) < 1.1 * GENETIC  # what is there to be found, but for chance
    held_out, everybody = read_table(result / SCORES), read_table(tmp_path / "demo" / "scores.tsv")
    assert tuple(held_out) == tuple(everybody) == SCORE_COLUMNS and len(everybody["id"]) == PEOPLE
    of_all = dict(zip(everybody["id"], zip(map(float, everybody["score"]), everybody["used_as"])))
    # Whom the first model didn't see has trained the model that is handed out: their scores are others, though four fifths of what both learned from is the same.
    roles = read_table(result / ROLES)
    assert {name for name, role in zip(roles["id"], roles["height"]) if role == "held out first"} == set(held_out["id"])
    assert set(held_out["used_as"]) == {"held out"} and set(everybody["used_as"]) == {"training"}
    first, final = [float(score) for score in held_out["score"]], [of_all[name][0] for name in held_out["id"]]
    assert first != pytest.approx(final, rel=1e-4, abs=1e-4) and np.corrcoef(first, final)[0, 1] > 0.8
    assert {"all", "deletion", "snv"} <= set(read_table(result / TYPES)["type"])

    # New people, as in "Your own files".
    _run("sv-pgs import demo/new_genotypes.vcf.gz demo/new_store", tmp_path)
    _run("sv-pgs score demo/result demo/new_store demo/new_people.tsv demo/new_scores.tsv", tmp_path)
    new = read_table(tmp_path / "demo" / "new_scores.tsv")
    assert len(new["id"]) == NEW_PEOPLE and set(new["used_as"]) == {"new"} and all(new["prediction"])

    # So many carriers that some of the made-up variants, all common ones, stay behind.
    said = _run("sv-pgs share demo/result demo/store demo/people.tsv demo/shared --carriers 400", tmp_path)
    assert (tmp_path / "demo" / "shared" / SUMMARY).read_text() in said and "with all variants" in said
    _run("sv-pgs score demo/shared demo/new_store demo/new_people.tsv demo/by_shared.tsv", tmp_path)
    less = read_table(tmp_path / "demo" / "by_shared.tsv")
    assert less["id"] == new["id"] and less["score"] != new["score"]
