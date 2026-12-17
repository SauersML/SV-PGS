from __future__ import annotations

from sv_pgs import cli


def test_main_reports_keyboard_interrupt_without_traceback(monkeypatch, capsys):
    def raise_interrupt(_argv):
        raise KeyboardInterrupt("signal SIGTERM")

    monkeypatch.setattr(cli, "_main_impl", raise_interrupt)

    assert cli.main(["version"]) == 130

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "[sv-pgs] interrupted: signal SIGTERM\n"
    assert "Traceback" not in captured.err


def test_a_run_reads_the_bases_it_is_given_and_those_its_mirror_names_and_says_whether_it_is_finished(monkeypatch, tmp_path):
    """Each gs:// mirror is opened as a GcsRemote, here a local directory per URL."""
    from types import SimpleNamespace

    from all_of_us import cli as study_cli, mirror
    from all_of_us.config import WorkspaceConfig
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
    monkeypatch.setattr(WorkspaceConfig, "read", staticmethod(lambda _path: SimpleNamespace(run_directory=tmp_path / "run")))
    own, base = "gs://ops/svpgs/run/run", "gs://ops/svpgs/base/run"
    arguments = ["--config", "config.json", "--mirror", own]
    # A job whose run is not finished has made its part.
    assert study_cli.main(["workspace-run", *arguments, "--base", base, "--fit-arm", "with_sv"]) == study_cli.PART == 4
    assert asked[-1]["mirror"] is opened[own] and asked[-1]["bases"] == [opened[base]] and asked[-1]["fit_arms"] == ["with_sv"]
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
