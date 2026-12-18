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


def test_a_silent_stretch_with_idle_gpus_is_a_stall_with_its_quiet_frames() -> None:
    report = profile_log.report(profile_log.parse(_whole_genome_run()))
    stalls = report.split("\n\n")[-1].splitlines()
    assert stalls[0] == "stall +1:14:05 for 900 s: gpu% max 5, disk r 0.0 MiB/s, net rx 0.0 MiB/s, 15 resource lines"
    # the innermost frames of the quiet stacks, by how often they were seen
    assert stalls[1] == "  quiet x7: gram_space.py:700 build_band_store < stage2_wiring.py:600 _band < fit_model.py:10 fit < cli.py:5 main"
    assert stalls[2].startswith("stall +2:46:40 for 800 s to the log end: gpu% max 0,")
    assert stalls[3] == "  quiet x6: score.py:348 score_step < pipeline.py:100 run_pipeline < cli.py:5 main"
    assert len(stalls) == 4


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


@pytest.mark.parametrize("names", [["trait"], ["other", "trait"]])
def test_a_saved_model_says_whether_it_converged_and_what_it_left_open(tmp_path: Path, capsys: pytest.CaptureFixture[str], names: list[str]) -> None:
    from sv_pgs.full_data_fit import LAW_TERMS
    from sv_pgs.model_acceptance import ENDING_TERMS, FINITE_TERMS

    model, zeros = len(names) - 1, np.zeros(len(names))
    terms = {name: zeros for name in (*FINITE_TERMS, *ENDING_TERMS, "budget_unresolved", "restored_best", "unresolved")}
    terms |= {"remaining_gain": np.arange(len(names)) + 0.00123, "outer_criterion_met": np.arange(len(names)) == model}
    terms["best_other"] = np.array([np.nan, 1.0])[-len(names):]
    terms |= dict.fromkeys(LAW_TERMS, np.full(len(names), np.nan))
    np.savez(tmp_path / "arrays.npz", **{f"certificate/{name}": values for name, values in terms.items()})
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
    # A law learned from samples had no search that could have left a gain: its certificate's zero says nothing of one.
    np.savez(tmp_path / "arrays.npz", **{f"certificate/{name}": values for name, values in (terms | {"remaining_gain": zeros, "law_apart": zeros}).items()})
    assert profile_log.verdict(tmp_path)["open_gain"] == ""
