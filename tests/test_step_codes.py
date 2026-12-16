"""The step-code comparison of two source trees (launcher/workspace/step_codes.py): each step is compared by what it runs,
so an edit moves the keys of the steps that execute it and of no other."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from launcher.workspace import step_codes
from sv_pgs.step_code import STEP_ROOTS

PACKAGE = Path(__file__).resolve().parents[1] / "sv_pgs"


def _tree(root: Path) -> Path:
    shutil.copytree(PACKAGE, root / "sv_pgs", ignore=shutil.ignore_patterns("__pycache__"))
    return root


def _changed(earlier: Path, candidate: Path, config: dict | None = None) -> set[str]:
    return {name for name, (first, second) in step_codes.compare(earlier, candidate, config).items() if first != second}


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert text.count(old) == 1, old
    path.write_text(text.replace(old, new))


def test_a_tree_moves_the_steps_that_run_its_edited_code(tmp_path: Path, capsys) -> None:
    staged, candidate = _tree(tmp_path / "staged"), _tree(tmp_path / "candidate")
    package = candidate / "sv_pgs"
    # Prose moves nothing, in the engine too.
    with open(package / "stage2_wiring.py", "a", encoding="utf-8") as handle:
        handle.write("\n# a comment\n")
    assert _changed(staged, candidate) == set() and step_codes.main([str(staged), str(candidate)]) == 0
    # The held-out metrics: the report alone reads the partial r^2.
    _replace(package / "held_out_comparison.py", "def weighted_partial_r2(", "def weighted_partial_r2( ")
    assert _changed(staged, candidate) == {"report"} and step_codes.main([str(staged), str(candidate)]) == 0
    # Who trains, and the effects step's frequency tables: both ran under keys that did not hold them.
    _replace(package / "workspace_pipeline.py", "def frequency_dependence(", "def frequency_dependence( ")
    assert _changed(staged, candidate) == {"report", "effects"}
    _replace(package / "workspace_pipeline.py", "def _split_cohort(", "def _split_cohort( ")
    assert _changed(staged, candidate) == {"fit", "score", "report", "effects"}
    assert step_codes.main([str(staged), str(candidate)]) == 1 and step_codes.main(["--before-fit", str(staged), str(candidate)]) == 0
    assert "fit\t" not in capsys.readouterr().out.splitlines()[-1] and not list(staged.rglob("__pycache__"))


def test_before_the_fit_two_trees_differ_only_where_a_step_runs_other_code(tmp_path: Path) -> None:
    earlier, candidate = _tree(tmp_path / "earlier"), _tree(tmp_path / "candidate")
    # The measurements' query: only the phenotypes step runs it, and only a run with traits does.
    line = "    definition = resolve_measurement_definition(trait)\n    rows = fetch_all_of_us_measurement_rows(definition, client=client)\n"
    _replace(candidate / "sv_pgs" / "all_of_us.py", line, line + "    rows = list(rows)\n")
    assert _changed(earlier, candidate) == {"phenotypes"}
    diseases = tmp_path / "diseases.json"
    diseases.write_text(json.dumps({"diseases": ["gout"], "traits": []}))
    assert _changed(earlier, candidate, {"diseases": ["gout"], "traits": []}) == set()
    assert step_codes.main(["--before-fit", "--config", str(diseases), str(earlier), str(candidate)]) == 0
    assert step_codes.main(["--before-fit", str(earlier), str(candidate)]) == 1
    # A tree without a step's body differs there.
    shutil.rmtree(earlier / "sv_pgs")
    assert _changed(earlier, candidate) == set(STEP_ROOTS)


def test_the_tool_run_from_a_tree_leaves_that_tree_as_it_was(tmp_path: Path) -> None:
    # round.py runs a commit's own step_codes.py --before-fit on the commit's extracted tree and then stages that tree,
    # so a bytecode file written beside the commit's sv_pgs/step_code.py would fail the staging check.
    earlier, commit = _tree(tmp_path / "earlier"), _tree(tmp_path / "commit")
    tool = commit / "launcher" / "workspace" / "step_codes.py"
    tool.parent.mkdir(parents=True)
    shutil.copy(step_codes.__file__, tool)
    shown = subprocess.run([sys.executable, str(tool), "--before-fit", str(earlier), str(commit)], capture_output=True, text=True, check=False)
    assert shown.returncode == 0, shown.stderr
    assert not list(commit.rglob("__pycache__")) and not list(earlier.rglob("__pycache__"))
