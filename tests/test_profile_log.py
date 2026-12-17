"""A run's progress log reads into its phase timeline, its repeated phases, its empirical Bayes rounds and its stalls
(benchmarks/profile_log.py), with offsets in place of clock times and only the timing lines' own extras.

The log is a synthetic whole-genome run in the driver's line formats: the store's download, the sampler's resource
lines, the driver's timing, curvature, trial and quiet-stack lines, one logging-module line, a traceback and a partly
copied last line.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from benchmarks import profile_log

START = datetime(2026, 10, 20, 10, 0, 0)


def _clock(seconds: float) -> str:
    return (START + timedelta(seconds=seconds)).strftime("%Y-%m-%d %H:%M:%S")


def _line(seconds: float, message: str, megabytes: int = 1000) -> tuple[float, str]:
    return seconds, f"[{_clock(seconds)} | 1h2m3s | {megabytes} MB] {message}"


def _resources(seconds: float, gpu: int, disk: float) -> tuple[float, str]:
    return seconds, (
        f"[{_clock(seconds)}] resources: gpu0 {gpu}% 31.2/40.0 GiB, gpu1 {gpu}% 30.8/40.0 GiB; cpu 10% iowait 0% load 1.0; "
        f"mem 10.0/170.0 GiB; disk r {disk:.1f} w 0.0 MiB/s; net rx 0.0 tx 0.0 MiB/s"
    )


def _whole_genome_run() -> list[str]:
    """The store's download (0-1020 s), the store digest, Stage 0, a summary band that is a 900 s stall at 5% GPU, the resident
    fill, three mean-field solves and two empirical Bayes rounds (the second a halved step), two scoring batches, and a
    stall still going at the log's end."""
    lines = []
    for at in range(60, 10801, 60):
        gpu, disk = next((gpu, disk) for end, gpu, disk in (
            (1020, 0, 500.0), (1745, 0, 700.0), (4445, 80, 300.0), (5345, 5, 0.0), (6545, 30, 900.0), (9000, 95, 50.0),
            (10000, 60, 20.0), (10800, 0, 0.0),
        ) if at <= end)
        lines.append(_resources(at, gpu, disk))
    lines.append((1020, f"[{_clock(1020)}] timing: fetch 1020 s"))
    for at in range(1025, 10000, 300):
        if not 4445 < at <= 5345:
            lines.append(_line(at, "stage 0: block done", 20480 if 1745 < at < 4445 else 1000))
    lines.append((3000, f"{_clock(3000)},123 all_of_us.pipeline INFO step stage0 running"))
    for at in range(4565, 5346, 120):
        lines.append(_line(at, "quiet 120 s; main thread at gram_space.py:700 build_band_store < stage2_wiring.py:600 _band < fit_model.py:10 fit < cli.py:5 main < runpy.py:1 run"))
    for at in range(10120, 10801, 120):
        lines.append(_line(at, "quiet 120 s; main thread at score.py:348 score_step < pipeline.py:100 run_pipeline < cli.py:5 main"))
    lines += [
        _line(1745, "timing: tree_digest 720.0 s files=500 gb=547 root=run/store"),
        _line(4445, "timing: stage0 2700.0 s blocks=55 ld_gb=150 genotype_pass=2400 samples=48123"),
        _line(5345, "timing: summary_band 900.0 s blocks=55 parts=98 gb=90"),
        _line(6545, "timing: resident_fill 1200.0 s gb=12 pool=device:0"),
        _line(7145, "timing: mean_field_solve 600.0 s model=0 outcome=converged sweeps=12 per_sweep=50"),
        _line(7265, "timing: mean_field_solve 120.0 s model=1 outcome=converged sweeps=3 per_sweep=40"),
        _line(7365, "timing: mean_field_solve 100.0 s model=2 outcome=converged sweeps=2 per_sweep=50"),
        _line(7400, "eb curvature: 3 directions over 1000 variants, 1 classes x 140 nodes; 20.0 s to 0.1 of 0.2 asked"),
        _line(7500, "timing: eb_iteration 955.0 s round=1 solve=820 other=135"),
        _line(7600, "eb outer: model 0 joint trial at fraction 0.5 of a step predicted 1: realized 0.9 (resolution 0.01), trial state error 0.001, decrement 0.1: accepted"),
        _line(7700, "eb curvature: 3 directions over 1000 variants, 1 classes x 140 nodes; 20.0 s to 0.1 of 0.2 asked"),
        _line(8000, "timing: eb_iteration 500.0 s round=2 solve=400 other=100"),
        _line(8000, "timing: eb 1455.0 s rounds=2 solve=1220"),
        _line(9500, "timing: score_batch 500.0 s models=6 load=50 predict=440"),
        _line(10000, "timing: score_batch 500.0 s models=6 load=40 predict=450"),
        (5000, "Traceback (most recent call last):"),
    ]
    ordered = [text for _, text in sorted(lines, key=lambda entry: entry[0])]
    return [line + "\n" for line in ordered] + [f"[{_clock(10860)[:13]}"]


def _row(report: str, name: str) -> list[str]:
    return next(line for line in report.splitlines() if line.split()[:1] == [name]).split()


def test_the_timeline_puts_each_phase_at_its_start_with_its_resources() -> None:
    profile = profile_log.parse(_whole_genome_run())
    report = profile_log.report(profile)
    # the download's line comes 17 minutes in, after the sampler's: its start is the log's start
    assert _row(report, "fetch")[1:3] == ["+0:00:00", "1020.0"]
    assert _row(report, "fetch")[3:9] == ["0", "0", "10", "500.0", "0.0", "0.0"]
    assert _row(report, "tree_digest")[1:3] == ["+0:17:05", "720.0"] and _row(report, "tree_digest")[6] == "700.0"
    stage0 = _row(report, "stage0")
    # GPU median and p95, the driver's peak resident memory (20480 MB), its extras
    assert stage0[1:5] == ["+0:29:05", "2700.0", "80", "80"] and stage0[9] == "20.0"
    assert stage0[10:] == ["blocks=55", "ld_gb=150", "genotype_pass=2400"]
    assert _row(report, "resident_fill")[1:4] == ["+1:29:05", "1200.0", "30"] and _row(report, "resident_fill")[6] == "900.0"
    assert _row(report, "resident_fill")[10:] == ["gb=12"]
    assert _row(report, "eb")[1:5] == ["+1:49:05", "1455.0", "95", "95"]
    # the repeated phases are summarized, not listed
    assert not any(line.startswith("mean_field_solve ") and "+" in line for line in report.splitlines())


def test_repeated_phases_are_summarized_and_listed_with_all() -> None:
    profile = profile_log.parse(_whole_genome_run())
    report = profile_log.report(profile)
    solves = _row(report, "mean_field_solve")
    assert solves[1:6] == ["3", "820.0", "120.0", "600.0", "600.0"] and "sweeps=3" in solves and "per_sweep=50" in solves
    assert _row(report, "score_batch")[1:3] == ["2", "1000.0"] and "predict=445" in _row(report, "score_batch")
    assert _row(report, "eb_iteration")[1:3] == ["2", "1455.0"]
    listed = profile_log.report(profile, show_all=True)
    assert sum(line.startswith("mean_field_solve ") and "+" in line for line in listed.splitlines()) == 3


def test_an_eb_loop_splits_into_solves_curvature_the_rest_and_its_line_search() -> None:
    report = profile_log.report(profile_log.parse(_whole_genome_run()))
    (loop,) = [line for line in report.splitlines() if line.startswith("eb loop")]
    assert loop.startswith(
        "eb loop 1: 1455.0 s from +1:49:05, 2 rounds: solve 1220.0 s, curvature 40.0 s, other 195.0 s; "
        "line search 1 rounds, 500.0 s; gpu% median 95"
    )


def test_a_silent_stretch_with_idle_gpus_is_a_stall_with_its_quiet_frames() -> None:
    report = profile_log.report(profile_log.parse(_whole_genome_run()))
    stalls = report.split("\n\n")[-1].splitlines()
    assert stalls[0] == "stall +1:14:05 for 900 s: gpu% max 5, disk r 0.0 MiB/s, net rx 0.0 MiB/s, 15 resource lines"
    # the innermost frames of the quiet stacks, by how often they were seen
    assert stalls[1] == "  quiet x7: gram_space.py:700 build_band_store < stage2_wiring.py:600 _band < fit_model.py:10 fit < cli.py:5 main"
    assert stalls[2].startswith("stall +2:46:40 for 800 s to the log end: gpu% max 0,")
    assert stalls[3] == "  quiet x6: score.py:348 score_step < pipeline.py:100 run_pipeline < cli.py:5 main"
    assert len(stalls) == 4


def test_a_silent_stretch_with_busy_gpus_is_not_a_stall_and_one_without_resource_lines_is() -> None:
    busy = [_line(0, "start")[1]] + [_resources(at, 90, 0.0)[1] for at in range(60, 1201, 60)] + [_line(1200, "next")[1]]
    assert profile_log._stalls(profile_log.parse(busy), 600.0, 20.0) == []
    # busy for its first five minutes, then eleven idle: the idle part is the stall
    late = [_line(0, "start")[1]] + [_resources(at, 90 if at <= 300 else 3, 0.0)[1] for at in range(60, 1021, 60)] + [_line(1020, "next")[1]]
    assert profile_log._stalls(profile_log.parse(late), 600.0, 20.0)[0].startswith("stall +0:05:00 for 720 s: gpu% max 3,")
    unsampled = [_line(0, "start")[1], _line(1200, "next")[1]]
    assert profile_log._stalls(profile_log.parse(unsampled), 600.0, 20.0)[0].startswith("stall +0:00:00 for 1200 s: gpu% max -,")


def test_the_report_has_no_clock_time_and_no_extra_outside_its_list() -> None:
    report = profile_log.report(profile_log.parse(_whole_genome_run()), show_all=True)
    assert "2026" not in report and "10:00:00" not in report
    # an extra the report does not list (here a count of people) is never printed
    assert "48123" not in report and "samples" not in report


def test_the_command_prints_a_log_file_s_report(capsys, tmp_path: Path) -> None:
    lines = [line.rstrip("\n") for line in _whole_genome_run()]
    (tmp_path / "progress-task0.log").write_text("\n".join(lines) + "\n")
    assert profile_log.main([str(tmp_path / "progress-task0.log")]) == 0
    assert profile_log.report(profile_log.parse(lines)) == capsys.readouterr().out.rstrip("\n")


def test_a_log_without_timing_lines_is_named_as_one(capsys, tmp_path: Path) -> None:
    (tmp_path / "progress-task0.log").write_text(_line(600, "mean-field solve: model 0 converged after 12 sweeps in 600.0 s, 30 passes")[1] + "\n")
    assert profile_log.main([str(tmp_path / "progress-task0.log")]) == 0
    assert capsys.readouterr().out.startswith("This log has no timing lines")


FIT = (
    (0, "stage2 wiring: 1 models in 1 groups fitted together"),
    (30, "timing: stage0 25.0 s blocks=2 ld_gb=1"),
    (40, "timing: mean_field_solve 6.0 s model=0 outcome=converged sweeps=5 per_sweep=1.2"),
    (44, "timing: uploaded_read 2.0 s gb=1"),
    (48, "eb curvature: 3 directions over 1000 variants, 1 classes x 140 nodes; 5.0 s to 0.1 of 0.2 asked"),
    (50, "timing: eb_iteration 18.0 s round=1 solve=8 other=10"),
    (55, "eb curvature: 3 directions over 1000 variants, 1 classes x 140 nodes; 3.0 s to 0.1 of 0.2 asked"),
    (56, "timing: mean_field_solve 1.0 s model=0 outcome=converged sweeps=2 per_sweep=0.5"),
    (60, "timing: eb_iteration 10.0 s round=2 solve=2 other=8"),
)


def _text(*lines: tuple[float, str]) -> str:
    return "\n".join(line for _, line in (_line(*entry) for entry in lines))


def test_a_fit_s_row_splits_its_whole_time() -> None:
    found = profile_log.row(_text(*FIT, (70, "fit: stopped")))
    # 25 s of Stage 0; the store's read lies inside round 1. Rounds: 28 s, 8 of them the curvature, 10 solves.
    assert found == {
        "seconds_whole": "70.0", "seconds_data": "25.0", "seconds_curvature": "8.0", "seconds_means": "10.0", "seconds_prior": "10.0", "seconds_modes": "", "seconds_closing": "",
        "seconds_unnamed": "17.0", "rounds": "2", "sweeps": "7", "products": "", "residual_off": "",
    }
    ended = profile_log.row(_text(
        *FIT, (61, "timing: residual_check 0.1 s models=1 per_model=0.1 off=2e-14"), (65, "timing: mode_search 5.0 s models=1"),
        (67, "timing: uploaded_read 1.0 s gb=1"), (68, "timing: variance_average 2.5 s models=1"),
        (68, "timing: residual_check 0.1 s models=1 per_model=0.1 off=3e-13"), (71, "timing: closing 3.0 s models=1 products=300"),
        (73, "timing: closing 1.0 s models=1 products=21"),  # a model fitted again alone
    ))
    assert [ended[name] for name in ("seconds_data", "seconds_prior", "seconds_modes", "seconds_closing", "seconds_unnamed", "products", "residual_off")] == [
        "25.0", "12.5", "5.0", "4.0", "8.5", "321", "3e-13"]
    assert set(profile_log.row("no log\n").values()) == {""}


def test_the_search_for_other_solutions_is_the_solves_between_the_loops() -> None:
    def solve(at: float, seconds: float) -> tuple[float, str]:
        return at, f"timing: mean_field_solve {seconds} s model=0 outcome=converged sweeps=1 per_sweep={seconds}"

    searched = (*FIT, (60, "timing: eb 28.0 s rounds=2 solve=10"), solve(65, 4.0), (68, "timing: uploaded_read 1.0 s gb=1"), solve(70, 4.0))
    another_loop = (solve(76, 5.0), (80, "timing: eb_iteration 9.0 s round=1 solve=5 other=4"), (80, "timing: eb 9.0 s rounds=1 solve=5"), solve(83, 2.0))
    done = "stage2 wiring: completed models 0 in 90.000 seconds"
    parts = "seconds_modes", "seconds_data", "seconds_means", "seconds_unnamed"
    for lines, expected in (
        ((*searched, (90, done)), ["8.0", "25.0", "10.0", "29.0"]),
        # The next loop's first solve is that loop's, and the search after it counts as well.
        ((*searched, *another_loop, (90, done)), ["10.0", "25.0", "15.0", "18.0"]),
        # Stopped: the last solves may belong to a round that never ended, and the read in them is only known as a read.
        ((*searched, (90, "fit: stopped")), ["", "26.0", "10.0", "36.0"]),
    ):
        found = profile_log.row(_text(*lines))
        assert [found[name] for name in parts] == expected


def test_a_solution_counts_by_the_share_of_its_prior(tmp_path: Path) -> None:
    # A quarter on the fitted prior, whose own solution has .2 at both of its places and the other one .8; three quarters on a prior with one.
    law = {"weights": np.array([[0.2, 0.2, 0.0], [0.8, 0.8, 0.0], [0.0, 0.0, 1.0]]), "place": np.array([[0, 1], [2, 2]]), "shares": np.array([0.25, 0.75])}
    terms = {"mixture_components": np.array([3]), "remaining_gain": np.array([0.5])}
    np.savez(tmp_path / "arrays.npz", **{f"certificate/{name}": values for name, values in terms.items()}, **{f"scoring/0/draw_law/{name}": values for name, values in law.items()})
    (tmp_path / "model.json").write_text(json.dumps({"model_names": ["trait"], "refusals": [], "acceptance": {"accepted": True, "issues": []}}))
    assert profile_log.verdict(tmp_path) == {"converged": "yes", "open_gain": "0.5", "best_other": f"{np.log(0.75 / 0.05):.3g}"}


def test_a_sampled_posterior_has_no_other_solution(tmp_path: Path) -> None:
    terms = {"mixture_components": np.array([1]), "remaining_gain": np.array([0.5])}
    np.savez(tmp_path / "arrays.npz", **{f"certificate/{name}": values for name, values in terms.items()}, **{"scoring/0/draw_law/effects": np.zeros((3, 4), dtype=np.float32)})
    (tmp_path / "model.json").write_text(json.dumps({"model_names": ["trait"], "refusals": [], "acceptance": {"accepted": True, "issues": []}}))
    assert profile_log.verdict(tmp_path) == {"converged": "yes", "open_gain": "0.5", "best_other": ""}


@pytest.mark.parametrize("names", [["trait"], ["other", "trait"]])
def test_a_saved_model_says_whether_it_converged_and_what_it_left_open(tmp_path: Path, capsys: pytest.CaptureFixture[str], names: list[str]) -> None:
    from sv_pgs.model_acceptance import ENDING_TERMS, FINITE_TERMS

    model, zeros = len(names) - 1, np.zeros(len(names))
    terms = {name: zeros for name in (*FINITE_TERMS, *ENDING_TERMS, "budget_unresolved", "restored_best", "unresolved")}
    terms |= {"remaining_gain": np.arange(len(names)) + 0.00123, "outer_criterion_met": np.arange(len(names)) == model}
    terms["mixture_components"] = np.array([1, 2])[-len(names):]
    # Over its two records, one at each place, the trait's other solution is e times as likely as its own; the other trait has none, so its mixture
    # ends in a zero.
    own = 1.0 / (1.0 + np.e) + np.array([-0.1, 0.1])
    weights = {f"scoring/{index}/draw_law/weights": np.array([own, 1.0 - own]) if index == model else np.array([[1.0, 1.0], [0.0, 0.0]]) for index in range(len(names))}
    weights |= {f"scoring/{index}/draw_law/place": np.arange(2) for index in range(len(names))}
    np.savez(tmp_path / "arrays.npz", **{f"certificate/{name}": values for name, values in terms.items()}, **weights)
    # Of two traits, the other one failed: the folder's own verdict is on both.
    (tmp_path / "model.json").write_text(json.dumps({"model_names": names, "refusals": [], "acceptance": {"accepted": len(names) == 1, "issues": []}}))
    assert profile_log.verdict(tmp_path, model) == {"converged": "yes", "open_gain": f"{model + 0.00123:.3g}", "best_other": "1"}
    if model:
        assert profile_log.verdict(tmp_path) == {"converged": "no", "open_gain": "0.00123", "best_other": ""}
        (tmp_path / "model.json").write_text(json.dumps({"model_names": names, "refusals": ["model 0: the fit failed: no start"]}))
        assert [profile_log.verdict(tmp_path, index)["converged"] for index in range(2)] == ["failed", "yes"]
        return
    (tmp_path / "fit.log").write_text(_text(*FIT))
    assert profile_log.main([str(tmp_path / "fit.log"), "--row", "--model", str(tmp_path)]) == 0
    header, values = (line.split("\t") for line in capsys.readouterr().out.splitlines())
    assert dict(zip(header, values, strict=True)) == {"converged": "yes", "open_gain": "0.00123", "best_other": "1"} | profile_log.row(_text(*FIT))
