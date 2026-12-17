from __future__ import annotations

import pytest

from sv_pgs import cli
from tests.budgets import cpu_budget, cuda_budget


def test_main_reports_keyboard_interrupt_without_traceback(monkeypatch, capsys):
    def raise_interrupt(_argv):
        raise KeyboardInterrupt("signal SIGTERM")

    monkeypatch.setattr(cli, "_main_impl", raise_interrupt)

    assert cli.main(["version"]) == 130

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "[sv-pgs] interrupted: signal SIGTERM\n"
    assert "Traceback" not in captured.err


def test_a_failed_card_or_too_little_memory_ends_with_one_sentence(monkeypatch, capsys):
    class CUDARuntimeError(RuntimeError):
        """CuPy's, by name."""

    monkeypatch.setattr(cli, "detect_compute_budget", cpu_budget)
    for error, sentence in ((CUDARuntimeError("cudaErrorECCUncorrectable"), "the graphics card failed. Run the same command again"), (MemoryError("needs 9 GB"), "needs 9 GB")):
        def fail(*_arguments, error=error):
            raise error

        monkeypatch.setattr(cli, "write_model", fail)
        assert cli.main(["fit", "store", "cohort.npz", "model"]) == 1
        assert sentence in capsys.readouterr().err.splitlines()[-1]
    monkeypatch.setattr(cli, "write_model", lambda *_arguments: 1 // 0)
    with pytest.raises(ZeroDivisionError):
        cli.main(["fit", "store", "cohort.npz", "model"])


@pytest.mark.parametrize("command", ["fit", "score"])
def test_a_card_with_too_little_memory_leaves_the_work_to_the_processors(monkeypatch, capsys, command):
    tried = []

    def work(*arguments):
        tried.append(arguments[-1])
        if arguments[-1].device_kind == "cuda":
            raise MemoryError("0.40 GB cannot hold the working set")
        return {}

    monkeypatch.setattr(cli, "detect_compute_budget", lambda: cuda_budget(400_000_000))
    monkeypatch.setattr(cli, {"fit": "write_model", "score": "write_predictions"}[command], work)
    assert cli.main([command, "store", "people.npz", "model", *(["scores.npz"] if command == "score" else [])]) == 0
    assert tried == [cuda_budget(400_000_000), cuda_budget(400_000_000).on_processors()]
    assert "the processors take over: 0.40 GB cannot hold the working set" in capsys.readouterr().err


def test_run_mirror_reads_the_bases_it_is_given_and_those_its_mirror_names(monkeypatch, tmp_path):
    """run-mirror --base: each gs:// mirror is opened as a GcsRemote, here a local directory per URL."""
    from types import SimpleNamespace

    from all_of_us import cli as study_cli, mirror
    from all_of_us.config import WorkspaceConfig
    from all_of_us.run import COMPLETE_FILE
    from tests.directory_remote import DirectoryRemote

    opened = {}

    def remote(url):
        opened.setdefault(url, DirectoryRemote(tmp_path / url.removeprefix("gs://")))
        return opened[url]

    base = tmp_path / "ops/svpgs/base/run"
    (base / "store").mkdir(parents=True)
    (base / "store" / COMPLETE_FILE).write_text('{"key": "store"}')
    monkeypatch.setattr(mirror, "GcsRemote", remote)
    monkeypatch.setattr(WorkspaceConfig, "read", staticmethod(lambda _path: SimpleNamespace(run_directory=tmp_path / "run")))
    arguments = ["--config", "config.json", "--mirror", "gs://ops/svpgs/run/run"]
    assert study_cli.main(["run-mirror", "restore", *arguments, "--base", "gs://ops/svpgs/base/run"]) == 0
    assert (tmp_path / "run" / "store" / COMPLETE_FILE).read_text() == '{"key": "store"}'
    assert study_cli.main(["run-mirror", "push", *arguments, "--base", "gs://ops/svpgs/base/run"]) == 0
    assert sorted(path.relative_to(tmp_path / "ops/svpgs/run/run").as_posix() for path in (tmp_path / "ops/svpgs/run/run").rglob("*") if path.is_file()) == [
        ".bases/ops/svpgs/base/run"
    ]
    # A later job given no base reads the one its mirror names.
    (tmp_path / "run" / "store").rename(tmp_path / "elsewhere")
    assert study_cli.main(["run-mirror", "restore", *arguments]) == 0
    assert (tmp_path / "run" / "store" / COMPLETE_FILE).read_text() == '{"key": "store"}'
