from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from sv_pgs import cli, results
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import TraitType
from sv_pgs.stage2_wiring import fitted_on
from tests.budgets import cpu_budget, cuda_budget

FIT = ["fit", "store", "people.tsv", "result", "--traits", "height"]


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder that looks like a store, in the working directory."""
    (tmp_path / "store" / "variants").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "detect_compute_budget", lambda command: None)
    return tmp_path / "store"


def test_main_reports_keyboard_interrupt_without_traceback(monkeypatch, capsys):
    def raise_interrupt(_argv):
        raise KeyboardInterrupt("signal SIGTERM")

    monkeypatch.setattr(cli, "_main_impl", raise_interrupt)

    assert cli.main(["--version"]) == 130

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "[sv-pgs] interrupted: signal SIGTERM\n"
    assert "Traceback" not in captured.err


_LOST_CARD = """
import sys
from sv_pgs import cli, results

class CUDARuntimeError(RuntimeError):
    pass  # CuPy's, by name

class OnTheCard:
    def __del__(self):
        print("could not be freed", file=sys.stderr)

held = OnTheCard()

def fail(*_arguments):
    print("a finished trait")
    raise CUDARuntimeError("cudaErrorECCUncorrectable")

cli.detect_compute_budget, results.fit_people = lambda command: None, fail
sys.exit(cli.main(["fit", "store", "people.tsv", "result", "--traits", "height"]))
"""


def test_a_failed_card_ends_with_one_sentence_and_nothing_after_it(store):
    ended = subprocess.run([sys.executable, "-c", _LOST_CARD], capture_output=True, text=True, check=False)
    assert ended.returncode == 1 and ended.stdout == "a finished trait\n"
    assert "the graphics card failed. Run the same command again" in ended.stderr.splitlines()[-1]
    assert "cudaErrorECCUncorrectable" in ended.stderr and "could not be freed" not in ended.stderr


def test_a_trait_without_a_fit_is_named_and_ends_the_command_with_its_own_status(store, monkeypatch, capsys):
    monkeypatch.setattr(results, "fit_people", lambda *_arguments: {"height": "no start"})
    assert cli.main(FIT) == cli.FAILED_FITS != 0
    assert capsys.readouterr().err.splitlines()[-1] == "sv-pgs fit: height FAILED, it has no scores: no start"


def test_measured_traits_go_to_the_cards_only_where_these_are_asked_for_and_there(store, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(results, "fit_people", lambda *arguments: asked.append(next(one for one in arguments if isinstance(one, ComputeBudget))) or {})
    monkeypatch.setattr(cli, "detect_compute_budget", lambda command: cuda_budget(1 << 34))
    assert cli.main(FIT) == cli.main([*FIT, "--cards"]) == 0
    assert [fitted_on(budget, TraitType.QUANTITATIVE).device_ids for budget in asked] == [(), (0,)]
    assert [fitted_on(budget, TraitType.BINARY).device_ids for budget in asked] == [(0,), (0,)]
    monkeypatch.setattr(cli, "detect_compute_budget", lambda command: cpu_budget())
    assert cli.main([*FIT, "--cards"]) == 1 and len(asked) == 2
    assert "none can be used here. Without --cards the fit runs on the processors" in capsys.readouterr().err


def test_what_is_not_a_store_is_said_to_be_none(store, capsys):
    assert cli.main(["fit", "people.tsv", *FIT[2:]]) == 1
    assert "people.tsv is not a store. `sv-pgs import FILE STORE` makes one" in capsys.readouterr().err


def test_too_little_memory_ends_with_one_sentence(store, monkeypatch, capsys):
    def fail(*_arguments):
        raise MemoryError("needs 9 GB")

    monkeypatch.setattr(results, "fit_people", fail)
    assert cli.main(FIT) == 1
    assert "needs 9 GB" in capsys.readouterr().err.splitlines()[-1]
    monkeypatch.setattr(results, "fit_people", lambda *_arguments: 1 // 0)
    with pytest.raises(ZeroDivisionError):
        cli.main(FIT)


def test_a_run_reads_the_bases_it_is_given_and_those_its_mirror_names_and_says_whether_it_is_finished(monkeypatch, tmp_path):
    """Each gs:// mirror is opened as a GcsRemote, here a local directory per URL."""
    from types import SimpleNamespace

    from all_of_us import cli as study_cli, mirror
    from all_of_us.run import COMPLETE_FILE, KEY_FILE
    from tests.directory_remote import DirectoryRemote

    opened, asked, summaries = {}, [], {}

    def remote(url):
        opened.setdefault(url, DirectoryRemote(tmp_path / url.removeprefix("gs://")))
        return opened[url]

    def run_pipeline(_config, _bindings, _budget, **arguments):
        asked.append(arguments)
        return summaries

    monkeypatch.setattr(mirror, "GcsRemote", remote)
    monkeypatch.setattr(study_cli, "run_pipeline", run_pipeline)
    monkeypatch.setattr(study_cli, "read_config", lambda _path, _mirror=None: SimpleNamespace(run_directory=tmp_path / "run"))
    own, base = "gs://ops/svpgs/run/run", "gs://ops/svpgs/base/run"
    arguments = ["--config", "config.json", "--mirror", own]
    # A job whose run is not finished has made its part.
    assert study_cli.main(["workspace-run", *arguments, "--base", base, "--fit-arm", "with_sv"]) == study_cli.PART == 4
    assert asked[-1]["mirror"] is opened[own] and asked[-1]["bases"] == [opened[base]] and asked[-1]["fit_arms"] == ["with_sv"]
    assert asked[-1]["fit_first"] == ()
    assert study_cli.main(["workspace-run", *arguments, "--fit-first", "gout", "--fit-first", "asthma"]) == study_cli.PART and asked[-1]["fit_first"] == ["gout", "asthma"]
    # A later job given no base reads the one its mirror names.
    (tmp_path / "ops/svpgs/run/run/.bases/ops/svpgs/base").mkdir(parents=True)
    (tmp_path / "ops/svpgs/run/run/.bases/ops/svpgs/base/run").write_text("")
    summaries.update({"samples": {}, "regions/apoe/report": {}})
    assert study_cli.main(["workspace-run", *arguments, "--through", "report"]) == 0 and asked[-1]["bases"] == [opened[base]]
    assert study_cli.main(["workspace-run", *arguments]) == study_cli.PART
    summaries["export"] = {}
    assert study_cli.main(["workspace-run", *arguments]) == 0
    # A push leaves what the base holds.
    for where in (tmp_path / "run", tmp_path / "ops/svpgs/base/run"):
        (where / "store").mkdir(parents=True)
        for name in (KEY_FILE, COMPLETE_FILE):
            (where / "store" / name).write_text('{"key": "store"}')
    assert study_cli.main(["push", *arguments]) == 0
    assert sorted(opened[own].objects("")) == [".bases/ops/svpgs/base/run"]
