"""The round's cost projection (launcher/workspace/round_cost.py): spend.py's prices, and the arithmetic of dollars by phase
and by thing (arm, merge, trait, round), preemptions and wall clock."""
import pytest

from launcher.workspace import round_cost


def test_rate_is_spends_vm_and_disk_price():
    job = {"name": "a", "machine": "a2-highgpu-1g", "model": "SPOT", "disk": {"type": "local-ssd", "sizeGb": 750}}
    assert round_cost.rate(job) == pytest.approx(2.20401 + 0.0433 * 750 / 730)
    job = {"name": "b", "machine": "a2-highgpu-2g", "model": "STANDARD", "disk": {"type": "pd-balanced", "sizeGb": 2000}}
    assert round_cost.rate(job) == pytest.approx(7.34677 + 0.10 * 2000 / 730)
    with pytest.raises(ValueError, match="no price for"):
        round_cost.rate({**job, "machine": "a9-unknown"})


def test_project_sums_dollars_by_phase_and_thing_preemptions_and_the_longest_chain():
    shape = {"model": "SPOT", "disk": {"type": "pd-balanced", "sizeGb": 100}}
    jobs = [
        {"name": "x-snv_indel", "trait": "x", "kind": "fit", "machine": "a2-highgpu-1g", **shape, "minutes": {"start": 10, "eb": 50}, "after": []},
        {"name": "x-with_sv", "trait": "x", "kind": "fit", "machine": "a2-highgpu-1g", **shape, "minutes": {"start": 10, "eb": 110}, "after": []},
        {"name": "x-report", "trait": "x", "kind": "merge", "machine": "n2d-standard-8", **shape, "minutes": {"merge": 20}, "after": ["x-snv_indel", "x-with_sv"]},
        {"name": "solo", "trait": "y", "kind": "fit", "machine": "n2d-standard-8", **shape, "minutes": {"merge": 6}, "after": []},
    ]
    gpu = round_cost.rate(jobs[0])
    cpu = round_cost.rate(jobs[2])
    projection = round_cost.project(jobs, 0.5)
    rows = {row["name"]: row for row in projection["jobs"]}
    assert rows["x-snv_indel"]["preemption_minutes"] == pytest.approx(0.5 * 1.0 * (10 + 50 / 2))
    assert rows["x-with_sv"]["preemption_minutes"] == pytest.approx(0.5 * 2.0 * (10 + 110 / 2))
    assert rows["x-snv_indel"]["usd"] == pytest.approx(gpu * (60 + 17.5) / 60)
    assert projection["usd"] == pytest.approx(gpu * (77.5 + 185) / 60 + cpu * (20 + 6) / 60)
    assert projection["by_phase"]["eb"] == pytest.approx(gpu * 160 / 60)
    assert list(projection["by_phase"]) == ["start", "eb", "merge", "preemptions"]
    assert projection["things"]["arm"] == pytest.approx([rows["x-snv_indel"]["usd"], rows["x-with_sv"]["usd"], rows["solo"]["usd"]])
    assert projection["things"]["merge"] == pytest.approx([rows["x-report"]["usd"]])
    assert projection["things"]["trait"] == pytest.approx([gpu * 262.5 / 60 + cpu * 20 / 60, cpu * 6 / 60])
    # The longest chain: the slower arm, 120 minutes and 65 lost, then the merge.
    assert projection["wall_minutes"] == pytest.approx(120 + 65 + 20)


def test_today_layout_is_two_arm_jobs_and_a_merge_per_trait_on_2g_and_the_report_compares_with_it():
    jobs = round_cost.layout_today([f"t{index}" for index in range(11)])
    assert len(jobs) == 33 and {job["machine"] for job in jobs} == {"a2-highgpu-2g"}
    projection = round_cost.project(jobs, 0.0)
    rate = 4.40802 + 0.10 * 2000 / 730
    fit = sum(round_cost.TODAY["fit"].values())
    merge = sum(round_cost.TODAY["merge"].values())
    assert projection["usd"] == pytest.approx(rate * (22 * fit + 11 * merge) / 60)
    assert projection["things"]["trait"] == pytest.approx([rate * (2 * fit + merge) / 60] * 11)
    assert projection["wall_minutes"] == pytest.approx(fit + merge)
    one = round_cost.project([dict(job, machine="a2-highgpu-1g") if job["trait"] == "t0" else job for job in jobs], 0.0)
    shown = round_cost.report(one, 0.0, projection)
    assert "canaries: 2 of 22 arms on one GPU, the others on ['a2-highgpu-2g']" in shown and f"OVER a fifth of today's ${projection['usd']:.2f}" in shown
    assert [round_cost.gpu_count(machine) for machine in ("a2-highgpu-1g", "a2-highgpu-2g", "a2-ultragpu-1g", "n2d-standard-8")] == [1, 2, 1, 0]
