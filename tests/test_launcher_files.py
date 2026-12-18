"""The launcher's files as the workspace gets them."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from all_of_us import direct_sv, samples, store
from all_of_us.config import CONFIG_VALUES, WorkspaceConfig
from all_of_us.trait_definitions import DISEASE_DEFINITIONS
from launcher.workspace import budget_guard, submit


LAUNCHER = Path(__file__).resolve().parents[1] / "launcher" / "workspace"


def _filled(text: str) -> str:
    """A template with its numeric placeholders set to 1, the two half labels to A and B, and every other
    placeholder to its own name in lower case."""
    for name, value in (("FOLD_SEED", "1"), ("MAX_RETRIES", "1"), ("GPU_COUNT", "1"), ("RUN_DISK_GB", "1"), ("TASK_COUNT", "1"), ("STORE_SHARDS", ""), ("FIT_HOST_GB", "1"), ("FIT_CARD_GB", "1"), ("HALF_A_LABEL", "A"), ("HALF_B_LABEL", "B")):
        text = text.replace("${" + name + "}", value)
    return re.sub(r"\$\{([A-Z_]+)\}", lambda match: match.group(1).lower(), text)


def test_the_launcher_templates_parse_and_name_the_preregistered_panel() -> None:
    raw = json.loads(_filled((LAUNCHER / "run_config.template.json").read_text()))
    config = WorkspaceConfig.from_mapping(raw)
    # The study's panel is its diseases; the quantitative traits are left out of the template to keep the fit in budget.
    assert (len(config.diseases), len(config.traits), config.fold_count) == (15, 0, 5) and config.truth_calls is None
    # The direct channel reads the CDR's GATK-SV call set, one VCF per chromosome.
    assert config.direct_sv is not None and config.direct_sv.gatksv_calls == (
        "/mnt/disks/cdr/wgs/short_read/structural_variants/vcf/full/AoU_srWGS_SV.v8.{chromosome}.vcf.gz"
    )
    # Every catalogued disease of the panel, in the catalogue's order (the study abstract's five first, hypertension
    # leading); Alzheimer's disease, catalogued next for the APOE locus's regional run, and the wide screen's diseases
    # after it are not part of it.
    assert config.diseases == tuple(definition.canonical_name for definition in DISEASE_DEFINITIONS[:15])
    assert DISEASE_DEFINITIONS[15].canonical_name == "alzheimers_disease"


def test_a_run_of_one_trait_keeps_the_template_s_panel_untested() -> None:
    raw = json.loads(_filled((LAUNCHER / "run_config.template.json").read_text()))
    one = WorkspaceConfig.from_mapping({**raw, "chromosomes": ["chr19"], "diseases": [], "traits": ["ldl_cholesterol"]})
    assert (one.diseases, one.traits) == ((), ("ldl_cholesterol",)) and one.panel is not None and one.panel.weights == ()
    # All of the panel's diseases and one more trait: the test is the planned one, and the trait is no part of it.
    more, planned = WorkspaceConfig.from_mapping({**raw, "traits": ["ldl_cholesterol"]}), WorkspaceConfig.from_mapping(raw)
    assert more.panel == planned.panel and planned.panel is not None and dict(planned.panel.weights) == raw["panel"]["weights"]
    with pytest.raises(ValueError, match="name hypertenson, which neither"):
        WorkspaceConfig.from_mapping({**raw, "panel": {"primary_fold": 0, "weights": {"hypertenson": 1.0}}})


def test_a_config_from_before_the_list_of_people_to_leave_out_is_staged_with_a_word_about_it(tmp_path: Path) -> None:
    """stage.sh's check of a filled config, which any other missing key fails."""
    check = re.search(r"^python3 - .*?^PY$", (LAUNCHER / "stage.sh").read_text(), re.MULTILINE | re.DOTALL)
    assert check is not None
    raw = json.loads(_filled((LAUNCHER / "run_config.template.json").read_text()))
    found = []
    for name, dropped in (("older", "left_out_people"), ("short", "seed")):
        config = tmp_path / f"{name}.json"
        config.write_text(json.dumps({key: value for key, value in raw.items() if key != dropped}))
        found.append(subprocess.run(["bash", "-c", f"config={config}; here={LAUNCHER}\n{check.group()}"], capture_output=True, text=True, timeout=60))
    assert found[0].returncode == 0 and "no left_out_people" in found[0].stderr
    assert found[1].returncode != 0 and "lacks the template's keys ['seed']" in found[1].stderr


def test_staging_reads_the_config_as_the_job_will(tmp_path: Path) -> None:
    check = re.search(r'^"\$work/venv/bin/python" (- .*?^PY)$', (LAUNCHER / "stage.sh").read_text(), re.MULTILINE | re.DOTALL)
    assert check is not None
    raw = json.loads(_filled((LAUNCHER / "run_config.template.json").read_text()))
    config = tmp_path / "config.json"
    for changed, told in (({}, ""), ({"export": ["accuracy.csv"]}, "export names accuracy.csv, which no run writes"), ({"fit_minimum_r2": 3}, "fit_minimum_r2 must be a number in [0, 1)")):
        config.write_text(json.dumps({**raw, **changed}))
        done = subprocess.run(["bash", "-c", f"config={config}\n{sys.executable} {check[1]}"], capture_output=True, text=True, timeout=120, cwd=LAUNCHER.parents[1])
        assert (done.returncode == 0) == (told == "") and told in done.stderr and "Traceback" not in done.stderr, done.stderr


def test_submit_looks_for_the_files_that_the_steps_of_the_job_read_and_no_others(monkeypatch: pytest.MonkeyPatch) -> None:
    text = (LAUNCHER / "run_config.template.json").read_text()
    for root in ("HALF_A_ROOT", "HALF_B_ROOT", "STRATA_ROOT", "BUBBLE_ROOT", "REFERENCE_ROOT", "CDR_COPY"):
        text = text.replace("${" + root + "}", f"/mnt/disks/ops//{root.lower()}/")
    raw = {**json.loads(_filled(text)), "chromosomes": ["chr19", "chr20"], "traits": [{"name": "mine", "table": "/mnt/disks/ops/mine.tsv"}]}
    raw |= {"left_out_people": "/mnt/disks/ops/people.txt", "locus_panel": "/mnt/disks/run/source/panel.json", "fit_variant_sites": "/mnt/disks/ops/sites.tsv"}
    config, read = WorkspaceConfig.from_mapping(raw), {str(path) for path in WorkspaceConfig.from_mapping(raw).trait_tables.values()}
    for module in (samples, store, direct_sv):
        monkeypatch.setattr(module, "each", lambda _identity, paths: [read.add(str(path)) or "" for path in paths])
    monkeypatch.setattr(store, "_store_sample_layout", lambda _config: None)
    for step, inputs in (("samples", samples.samples_inputs), ("store", store.store_inputs), ("direct_sv", direct_sv.direct_sv_inputs)):
        inputs(config)
        if step == "store":  # what it reads beside each manifest, whose digests name the rest (sites.read_strata_sites)
            read |= {f"/mnt/disks/ops/strata_root/{name}" for chromosome in config.chromosomes for name in (f"{chromosome}.strata.tsv.gz", f"_done/{chromosome}.json")}
        assert set(submit.input_files(raw, step)) == read
    assert set(submit.input_files(raw, "export")) == {*read, "/mnt/disks/ops/sites.tsv"}
    # Whoever adds a key with a path says here whether a job can do without its files, and from which step on it can't.
    paths = {key for what, _accepts, _convert, keys in CONFIG_VALUES if what.startswith("a path") for key in keys}
    assert paths == {*submit.NOT_NEEDED, *submit.READ_FROM, "crosswalk", "ancestry", "relatedness", "truth_calls"} - {"direct_sv"}


def test_the_small_first_run_s_two_jobs_are_complete_and_fit_its_cap_together() -> None:
    text, most = (LAUNCHER / "README.md").read_text(), []
    for line in re.findall(r"^    (OWN_CAP=1 .*)$", text, re.MULTILINE):
        *given, _python, _script, job = line.replace("<run>", "small").split()
        settings = submit.settings_of(job, {**{name: "gs://cdr/v8" if name == "CDR_STORAGE_PATH" else "a" for name in submit.WORKSPACE}, **dict(setting.split("=", 1) for setting in given)})
        most.append(budget_guard.most(submit.job_spec(job, settings)))
        assert f"at most ${most[-1]:.2f}:" in text
    assert len(most) == 2 and sum(most) <= budget_guard.OWN_CAP_USD


def test_the_launcher_sends_nothing_outside_the_workspace() -> None:
    text = "\n".join(path.read_text().lower() for path in LAUNCHER.iterdir() if path.is_file())
    # The service account's "email" key names an identity inside the workspace; it sends nothing.
    assert not re.search(r"https?://|curl|wget|webhook|notif|sendmail|smtp|\bmail\b|slack|pubsub|scp |rsync", text)
