"""Plan, start and follow a round of the study's fits: a run for each trait, with a job for each arm, all from one staged source.

    python3 launcher/workspace/round.py ROUND.json [--offline]
    python3 launcher/workspace/round.py ROUND.json --execute
    python3 launcher/workspace/round.py ROUND.json --follow [--execute] [--watch MINUTES]

Never launched by an agent: launching is the user's decision. Without --execute it only reads and prints the plan. README.md in
this folder explains ROUND.json, what a round uses, and which failed jobs --follow submits again.

Standard library only, Python 3.8 or later (the workspace app's). It prints names, sizes and dollars, never a value of the data."""
from __future__ import annotations

import argparse
import ast
import contextlib
import datetime
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

try:
    from launcher.workspace import budget_guard, spend
    from launcher.workspace.cloud import (
        ARMS, COMMAND_SECONDS, COMPLETE, PREPARED, REGIONS, Gcloud, RoundError, holders, left_in, records, reusable, same_versions, step_versions,
        unreleased,
    )
    from launcher.workspace.submit import GPU_EXTRAS, JOB, LOCAL_SSD_GB, WORKSPACE, has_gpus, unfit_disk
except ImportError:  # run as a script, from its own directory
    import budget_guard
    import spend
    from cloud import (
        ARMS, COMMAND_SECONDS, COMPLETE, PREPARED, REGIONS, Gcloud, RoundError, holders, left_in, records, reusable, same_versions, step_versions,
        unreleased,
    )
    from submit import GPU_EXTRAS, JOB, LOCAL_SSD_GB, WORKSPACE, has_gpus, unfit_disk

HERE = Path(__file__).resolve().parent
SLOTS = {"snv_indel": "train-1", "with_sv": "train-2"}
"""The name of each arm's planned job in its run (submit.py's BUDGET_SLOT); --follow's take the next ones (``Follower.free_slot``)."""
CONFIG_OVERRIDES = (
    "fit_minimum_minor_allele_frequency", "fit_minimum_r2", "fit_minimum_sv_minor_allele_frequency", "fit_minimum_sv_r2", "fit_variant_sites",
    "disease_likelihood", "annotated_prior",
    "fit_region", "fit_regions", "export", "mode_orders", "fit_memory_gb", "left_out_people",
)
"""The run config's keys a round may set apart from its base runs' without moving a step before the fit's key: the
fit's, the report's and the export's own, which no step before the fit reads (all_of_us.config.WorkspaceConfig). A key the commit's driver does not name fails the plan."""
ROUNDS = "_rounds"
"""The ops bucket's directory under svpgs/ of each round's one staging (STAGED_SOURCE) and its record (round.json)."""
OPS_MOUNT = "/mnt/disks/ops/svpgs"
"""The ops bucket's svpgs/ as a job's mount shows it (run_step.sh)."""
GPU_TYPES = {"a2-highgpu": "nvidia-tesla-a100", "a2-ultragpu": "nvidia-a100-80gb"}
"""The GPU of each family of A2 machines."""
ONE_GPU = {"machine_type": "a2-highgpu-1g", "gpu_type": "nvidia-tesla-a100", "gpu_count": 1, "run_disk_type": "local-ssd", "run_disk_gb": 4 * LOCAL_SSD_GB}
"""A fit job's shape by default: an arm's resident codes fit one A100 of 40 GB beside the fit's own memory, and the fused sweep is one
serial chain that a second device only shards. Four local SSDs hold an arm of the whole 547 GB store (~830-880 GB)."""
TWO_GPU = dict(ONE_GPU, machine_type="a2-highgpu-2g", gpu_count=2)
"""Every arm's shape but the canaries' while canaries are named, on the same disks."""

# ---------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------
def _text(pattern: str):
    return lambda value: isinstance(value, str) and re.fullmatch(pattern, value) is not None


def _whole(least: int, most: float):
    return lambda value: type(value) is int and least <= value <= most


def _listed(passes):
    """A list, each entry once, that all pass."""
    return lambda value: isinstance(value, list) and all(map(passes, value)) and len(set(value)) == len(value)


_RUN = _text(r"[a-z][a-z0-9-]{0,25}")
SHAPE_KEYS = {
    "machine_type": ("a machine type's name", _text(r"[a-z0-9-]+")),
    "gpu_type": ("a GPU type's name, empty on a machine without GPUs", _text(r"[a-z0-9-]*")),
    "gpu_count": ("a whole number, 0 on a machine without GPUs", _whole(0, math.inf)),
    "run_disk_type": ("local-ssd, pd-balanced or pd-ssd", ("local-ssd", "pd-balanced", "pd-ssd").__contains__),
    "run_disk_gb": ("a positive whole number", _whole(1, math.inf)),
}
"""Each key of a job's shape, what its value is and the test of it; TRAIT_KEYS and SPEC_KEYS likewise."""
TRAIT_KEYS = {
    "name": ("lower-case letters, digits and _, a letter first", _text(r"[a-z][a-z0-9_]*")),
    "code": ("1 to 3 lower-case letters and digits, a letter first", _text(r"[a-z][a-z0-9]{0,2}")),
    "base_run": ("a run's RUN_ID", _RUN),
    **SHAPE_KEYS,
}
SPEC_KEYS = {
    "round": ("1 to 8 lower-case letters and digits, a letter first", _text(r"[a-z][a-z0-9]{0,7}")),
    "source_commit": ("a commit's 7 to 40 hexadecimal digits", _text(r"[0-9a-f]{7,40}")),
    "spend_cap_usd": ("the most in dollars that all of the round's jobs can cost together", lambda value: type(value) in (int, float) and 0 < value < math.inf),
    "traits": ("a list of {name, code, base_run}", lambda value: isinstance(value, list) and value != [] and all(isinstance(trait, dict) for trait in value)),
    "arms": (f"some of {ARMS}, each once", lambda value: value != [] and _listed(ARMS.__contains__)(value)),
    "canaries": ("a list of TRAIT:ARM, each once", _listed(_text(r"[^:]+:[^:]+"))),
    "run_prefix": ("up to 20 lower-case letters, digits and -, a letter first", _text(r"[a-z][a-z0-9-]{0,19}")),
    "env_from": ("a run's RUN_ID", _RUN),
    "config": (f"an object that sets only {CONFIG_OVERRIDES}: any other key moves a reused step's key", lambda value: isinstance(value, dict) and set(value) <= set(CONFIG_OVERRIDES)),
    "provisioning_model": ("SPOT or STANDARD", ("SPOT", "STANDARD").__contains__),
    "through": ("report or export: a round ends with every trait's report, and the steps before the fit alone are submit.py store's", ("report", "export").__contains__),
    "max_retries": ("0 to 10 (Batch's limit)", _whole(0, 10)),
    "max_resubmissions": ("0 to 8: how many jobs in a row --follow submits for a planned one without any having saved something new", _whole(0, 8)),
    "max_run_hours": ("1 to 72 whole hours, the cap of each job's attempt (submit.py's MAX_RUN_HOURS)", _whole(1, 72)),
    **SHAPE_KEYS,
}


def _checked(entry: dict, keys: dict, what: str) -> None:
    unknown = sorted(set(entry) - set(keys))
    if unknown:
        raise RoundError(f"{what} has unknown keys {unknown}")
    for key, value in entry.items():
        meaning, passes = keys[key]
        if not passes(value):
            raise RoundError(f"{what}'s {key} is {meaning}; got {value!r}")


def read_spec(raw: dict) -> dict:
    """The spec with its defaults, checked: a RoundError names the first key that is wrong."""
    spec = {
        **dict.fromkeys(("round", "source_commit", "spend_cap_usd", "traits")), "arms": list(ARMS), "canaries": [], "config": {},
        "provisioning_model": "SPOT", "through": "report", "max_resubmissions": 4, "max_run_hours": 8, "machine_type": ONE_GPU["machine_type"], **raw,
    }
    _checked(spec, SPEC_KEYS, "the spec")
    traits = spec["traits"]
    for trait in traits:
        _checked({**dict.fromkeys(("name", "code", "base_run")), **trait}, TRAIT_KEYS, f"the trait {trait.get('name')!r}")
    for key in ("name", "code"):
        if len({trait[key] for trait in traits}) != len(traits):
            raise RoundError(f"each trait's {key} is its own")
    spec["arms"] = [arm for arm in ARMS if arm in spec["arms"]]
    codes = {**{trait["name"]: trait["code"] for trait in traits}, **{trait["code"]: trait["code"] for trait in traits}}
    canaries = [entry.split(":") for entry in spec["canaries"]]
    if not all(trait in codes and arm in spec["arms"] for trait, arm in canaries):
        raise RoundError(f"a canary is TRAIT:ARM, a trait's code or name and one of the round's arms; got {spec['canaries']}")
    spec["canaries"] = [f"{codes[trait]}:{arm}" for trait, arm in canaries]
    if len(set(spec["canaries"])) != len(canaries):
        raise RoundError("each canary is named once")
    spec.setdefault("run_prefix", f"aou-{spec['round']}")
    spec.setdefault("max_retries", 1 if spec["provisioning_model"] == "SPOT" else 0)
    spec.setdefault("env_from", traits[0]["base_run"])
    spec = {**ONE_GPU, **named_shape(spec["machine_type"]), **spec}
    for run_id, trait, arm in jobs_of(spec):
        shape = shape_of(spec, trait, arm)
        if len({has_gpus(shape["machine_type"]), shape["gpu_type"] != "", shape["gpu_count"] > 0}) > 1:
            raise RoundError(f"{run_id}'s gpu_type and gpu_count are those of its machine_type, \"\" and 0 without GPUs; got {shape}")
        if disk := unfit_disk(shape["machine_type"], shape["run_disk_type"], shape["run_disk_gb"]):
            raise RoundError(f"{run_id}'s run_disk_type and run_disk_gb: {disk}")
    return spec


def jobs_of(spec: dict) -> list:
    """The round's jobs, one per trait and arm: (its run's RUN_ID, which the trait's two jobs share, its trait, its arm)."""
    return [(f"{spec['run_prefix']}-{trait['code']}", trait, arm) for trait in spec["traits"] for arm in spec["arms"]]


def named_shape(machine_type: str) -> dict:
    """What a machine's name says of its shape: an A2 machine's GPUs, or that it has none, and a disk that a C3D machine takes."""
    if not has_gpus(machine_type):
        return {"gpu_type": "", "gpu_count": 0, **({"run_disk_type": "pd-balanced", "run_disk_gb": 2000} if machine_type.startswith("c3d-") else {})}
    a2 = re.fullmatch(r"(a2-\w+)-(\d+)g", machine_type)
    return {"gpu_type": GPU_TYPES[a2[1]], "gpu_count": int(a2[2])} if a2 and a2[1] in GPU_TYPES else {}


def shape_of(spec: dict, trait: dict, arm: str) -> dict:
    """An arm's machine and disk: the round's, but TWO_GPU's for an arm that is not a canary while canaries are named, and
    the trait's own keys over either, a machine of its own with what its name says (``named_shape``)."""
    shape = TWO_GPU if spec["canaries"] and f"{trait['code']}:{arm}" not in spec["canaries"] else spec
    own = {**(named_shape(trait["machine_type"]) if "machine_type" in trait else {}), **trait}
    return {key: own.get(key, shape[key]) for key in SHAPE_KEYS}


# ---------------------------------------------------------------------------
# The source, the base runs and their steps
# ---------------------------------------------------------------------------
def git(repository: Path, *arguments: str) -> bytes:
    return subprocess.run(["git", "-C", str(repository), *arguments], capture_output=True, check=True).stdout


def tree_files(root: Path) -> dict:
    """Every file under ``root``: its size and SHA-256 digest by relative name."""
    return {
        path.relative_to(root).as_posix(): (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
        for path in sorted(root.rglob("*")) if path.is_file() and not path.is_symlink()
    }


def commit_tree(repository: Path, commit: str, into: Path) -> dict:
    """The commit's tree (git archive) extracted into ``into``, and its files (``tree_files``)."""
    archive = git(repository, "archive", "--format=tar", commit)
    into.mkdir(parents=True)
    subprocess.run(["tar", "-x", "-C", str(into)], input=archive, check=True)
    return tree_files(into)


def manifest(files: dict) -> str:
    """source.sha256: sha256sum's check form, one line a file (run_step.sh checks a job's copy with it)."""
    return "".join(f"{digest}  {name}\n" for name, (_size, digest) in sorted(files.items()))


def runtime_key(tree: Path, extras: str) -> str:
    """The shared runtime's key for a staged tree (run_step.sh: from uv.lock, pyproject.toml and the job's extras)."""
    content = (tree / "uv.lock").read_bytes() + (tree / "pyproject.toml").read_bytes() + (extras + "\n").encode()
    return hashlib.sha256(content).hexdigest()[:16]


def config_keys(source: str) -> set:
    """The keys a run config may hold, from the text of all_of_us/config.py: WorkspaceConfig's fields, a popped
    batch's two files as keys of their own and the diseases' definitions in ``diseases``."""
    config = next(entry for entry in ast.parse(source).body if isinstance(entry, ast.ClassDef) and entry.name == "WorkspaceConfig")
    return {entry.target.id for entry in config.body if isinstance(entry, ast.AnnAssign)} - {"popped", "disease_definitions"} | {"strata_directory", "bubble_split"}


def run_config(base: dict, run_id: str, spec: dict) -> dict:
    """A run's config: its base run's, with its own marker directory and the round's fit-only keys."""
    config = dict(base, marker_directory=f"{OPS_MOUNT}/{run_id}/markers")
    config.pop("mode_seed_models", None)  # an older base's key, which a config no longer has
    return {**config, **spec["config"]}


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------
class Plan:
    """The round as planned: its runs, one a trait (each with the steps it keeps and remakes), their fit jobs, one an arm, the
    checks and the notes."""

    def __init__(self, spec: dict) -> None:
        self.spec = spec
        self.staging = f"{ROUNDS}/{spec['round']}"
        self.env_home = spec["env_from"]
        self.own_ledger = ""
        self.work = Path(tempfile.mkdtemp(prefix="round-"))
        self.files: dict = {}
        self.runs: list = []
        self.jobs: list = []
        self.checks: list = []
        self.notes: list = []

    def check(self, passed, text: str, failure: str = "FAIL") -> None:
        self.checks.append(("ok" if passed else failure, text))


def job_environment(spec: dict, run_id: str, arm: str, shape: dict, staging: str, base: str) -> dict:
    """submit.py's variables for an arm's job, but the workspace's (WORKSPACE)."""
    return {
        "RUN_ID": run_id, "BUDGET_SLOT": SLOTS[arm], "FIT_ARMS": arm, "THROUGH": spec["through"], "STAGED_SOURCE": staging, "BASE_RUN": base,
        "MACHINE_TYPE": shape["machine_type"], "GPU_TYPE": shape["gpu_type"], "GPU_COUNT": str(shape["gpu_count"]),
        "PROVISIONING_MODEL": spec["provisioning_model"], "MAX_RETRIES": str(spec["max_retries"]), "MAX_RUN_HOURS": str(spec["max_run_hours"]),
        "RUN_DISK_TYPE": shape["run_disk_type"], "RUN_DISK_GB": str(shape["run_disk_gb"]), "SHARED_RUNTIME": "1",
        "SPEND_ROUND": spec["round"], "SPEND_CAP_USD": str(spec["spend_cap_usd"]),
    }


def _rate(environment: dict) -> float:
    """A job's machine and disk an hour."""
    return budget_guard.hourly(environment["MACHINE_TYPE"], environment["PROVISIONING_MODEL"], [{"type": environment["RUN_DISK_TYPE"], "sizeGb": environment["RUN_DISK_GB"]}])


def _most(environment: dict) -> float:
    """The most a job with these settings can cost."""
    return budget_guard.most_usd(_rate(environment), int(environment["MAX_RUN_HOURS"]), int(environment["MAX_RETRIES"]), int(environment.get("TASK_COUNT", "1")))


def _job(trait: str, arm: str, environment: dict) -> dict:
    """One job: submit.py fit with ``environment``, its rate and the most it can cost."""
    return {"name": f"svpgs-{environment['RUN_ID']}-{environment['BUDGET_SLOT']}", "run_id": environment["RUN_ID"], "trait": trait, "arm": arm,
            "environment": environment, "rate": _rate(environment), "most_usd": _most(environment)}


def at_once(plan: Plan) -> list:
    """The planned jobs that the round's cap pays for side by side, in their order, if each costs the most it can."""
    chosen: list = []
    for entry in plan.jobs:
        if budget_guard.within([job["most_usd"] for job in (*chosen, entry)], plan.spec["spend_cap_usd"]):
            chosen.append(entry)
    return chosen


def reach(plan: Plan) -> str:
    """In one line, whether the round's cap is enough for all of its jobs side by side."""
    cap, count, side = plan.spec["spend_cap_usd"], len(plan.jobs), len(at_once(plan))
    shown = f"${cap:.2f} (spend_cap_usd)"
    every = "the job" if count == 1 else f"all {count} jobs side by side"
    if side == count:
        return f"{shown} is enough for {every}: at most ${math.fsum(entry['most_usd'] for entry in plan.jobs):.2f}"
    dearest = max(entry["most_usd"] for entry in plan.jobs)
    if dearest > cap:
        return f"{shown} is not enough: one job alone can cost ${dearest:.2f}, ${dearest - cap:.2f} more"
    return (f"{shown} is not enough for {every}, which can cost ${math.fsum(entry['most_usd'] for entry in plan.jobs):.2f}: "
            + ("they run one after the other" if side == 1 else f"{side} start at once") + ", and each further one waits until one has ended and its real cost is known")


def submitted(recorded: dict) -> Plan:
    """The plan of one job that submit.py has submitted, from its file (``submit.record``): it has nothing to stage or to submit, only to follow."""
    environment = dict(recorded["job"], SPEND_ROUND=recorded["round"], SPEND_CAP_USD=str(recorded["spend_cap_usd"]))
    plan = Plan({**recorded, "arms": [], "traits": [], "env_from": environment["RUN_ID"]})
    plan.own_ledger = environment["RUN_ID"] if environment.get("OWN_CAP") else ""
    plan.jobs.append(_job("", environment["FIT_ARMS"] if environment["FIT_ARMS"] in ARMS else "", environment))
    return plan


def build(spec: dict, cloud, repository: Path) -> Plan:
    """The round's plan, with every check that reads (the bucket's, unless ``cloud`` is None: --offline)."""
    plan = Plan(spec)
    commit = plan.work / "source"
    try:
        plan.files = commit_tree(repository, spec["source_commit"], commit)
    except subprocess.CalledProcessError:
        shutil.rmtree(plan.work)
        raise RoundError(f"commit {spec['source_commit']} is not in {repository}: fetch it first") from None
    size = sum(size for size, _digest in plan.files.values())
    plan.notes.append(f"source: {spec['source_commit']}, {len(plan.files)} files, {size / 1e6:.1f} MB, staged once at svpgs/{plan.staging}/")
    launcher = sorted(name for name in plan.files if name.startswith("launcher/workspace/") and name != "launcher/workspace/round.py")
    differs = [name for name in launcher if not (repository / name).is_file() or hashlib.sha256((repository / name).read_bytes()).hexdigest() != plan.files[name][1]]
    plan.check(not differs, "launcher: this checkout's launcher/workspace " + (f"differs from the commit's: {', '.join(differs)}" if differs else "is the commit's (submit.py makes each job from it)"))
    listed = jobs_of(spec)
    if spec["canaries"]:
        plan.notes.append(f"canaries: {len(spec['canaries'])} of {len(listed)} arms on {spec['machine_type']} ({', '.join(spec['canaries'])}), the others on "
                          f"{TWO_GPU['machine_type']}: put every arm on {spec['machine_type']} once the canaries' Stage 0, fill and host memory lines are read")
    elif spec["gpu_count"] == 1:
        plan.check(False, f"shape: every arm on one GPU ({spec['machine_type']}), where no arm has run yet: name two canaries first (\"canaries\")", failure="warn")
    bases: dict = {}
    if cloud is None:
        plan.check(False, "offline: the bucket was not read (the base runs, env.tar, the shared runtime, the staging, the runs)", failure="warn")
    else:
        for extras in sorted({GPU_EXTRAS if shape_of(spec, trait, arm)["gpu_count"] else "" for _run_id, trait, arm in listed}):
            key = runtime_key(commit, extras)
            published = any(name.endswith("COMPLETE") for name in cloud.listing(f"_runtime/{key}"))
            plan.check(published, f"runtime: a shared runtime is published for key {key}" + ("" if published else ": none; the first job of the round builds and publishes it"), failure="warn")
        # A run made by a round has no source and no env.tar of its own: both are in that round's staging.
        plan.env_home = (cloud.read(f"{spec['env_from']}/STAGED_SOURCE") or spec["env_from"]).strip()
        same = all(cloud.read(f"{plan.env_home}/source/{name}") == (commit / name).read_text(encoding="utf-8") for name in ("uv.lock", "pyproject.toml"))
        plan.check(same, f"env.tar: {spec['env_from']}'s staged uv.lock and pyproject.toml are the commit's" + ("" if same else ": stage.sh a run at this commit and name it env_from"))
        staged = cloud.sizes(f"{plan.staging}/source")
        recorded = cloud.read(f"{plan.staging}/source.sha256")
        expected = {name: size for name, (size, _digest) in plan.files.items()}
        fresh, ours = not staged and recorded is None, recorded == manifest(plan.files)
        plan.check(fresh or ours, f"staging: svpgs/{plan.staging}/source " + (
            "is new" if fresh else ("holds this tree; kept" if staged == expected else "holds part of this tree; completed") if ours else "holds another tree: name another round"))
        present = cloud.children("")
        existing = sorted({run_id for run_id, _trait, _arm in listed} & present)
        plan.check(not existing, f"runs: the round's {len(spec['traits'])} runs are new" + (f"; these exist already: {', '.join(existing)}" if existing else ""))
        for base in sorted({trait["base_run"] for trait in spec["traits"]}):
            text = cloud.read(f"{base}/run_config.json")
            if text is not None:
                bases[base] = json.loads(text)
        missing = sorted({trait["base_run"] for trait in spec["traits"]} - set(bases))
        plan.check(not missing, "bases: each has its run_config.json" + (f"; these have none: {', '.join(missing)}" if missing else ""))
        for trait in spec["traits"]:
            taken = bases.get(trait["base_run"], {})
            shown = [f"{key} {json.dumps(taken[key])}" for key in CONFIG_OVERRIDES if key in taken and key not in spec["config"] and key != "mode_seed_models"]
            if shown:
                plan.notes.append(f"{trait['name']}'s fits take from {trait['base_run']}'s config, as the spec's names none: {', '.join(shown)}")
    wanted = step_versions((commit / "all_of_us/run.py").read_text(encoding="utf-8"))
    found: dict = {}
    for run_id, trait, arm in listed:
        shape, base = shape_of(spec, trait, arm), trait["base_run"]
        plan.jobs.append(_job(trait["name"], arm, job_environment(spec, run_id, arm, shape, plan.staging, base)))
        if plan.runs and plan.runs[-1]["run_id"] == run_id:
            continue
        if cloud is None:
            made, taken = {"steps": "offline: the base was not read"}, []
        else:
            if base not in found:
                held, elsewhere = holders(cloud, base, PREPARED)
                if elsewhere:
                    plan.notes.append(f"the base {base} names bases in other buckets, not followed: {', '.join(elsewhere)}")
                if left := left_in(cloud, base):
                    plan.notes.append(left)
                found[base] = held, records(cloud, held)
            held, finished = found[base]
            taken, made = reusable(set(held), {step: same_versions(step, record, wanted, bases.get(base, {})) for step, record in finished.items()})
            if "store" not in taken:
                plan.check(False, f"{run_id}: its job would convert the store again ({made['store']}): name a base whose store this commit keeps")
        plan.runs.append({"run_id": run_id, "trait": trait["name"], "base": base, "reuse": taken, "made": made,
                          "config": None if base not in bases else run_config(bases[base], run_id, spec)})
    for run in plan.runs:
        if "phenotypes" in run["made"] and (no := unreleased(run["config"] or {})):
            plan.check(False, f"{run['run_id']}: {no}")
    foreign = sorted({key for run in plan.runs for key in run["config"] or {}} - config_keys((commit / "all_of_us/config.py").read_text(encoding="utf-8")))
    plan.check(not foreign, "config: the commit knows every key of the runs' configs" + (f", but not {', '.join(foreign)}: take them out of the base runs' run_config.json" if foreign else ""))
    unset = [run["run_id"] for run in plan.runs if run["config"] is not None and not run["config"].get("fit_memory_gb")]
    plan.check(not unset, "memory: each run's config sets fit_memory_gb, without which no fit starts" + (f"; not {', '.join(unset)}" if unset else ""))
    named = {run["run_id"]: run["config"].get("disease_likelihood") for run in plan.runs if run["config"] is not None}
    unnamed = [run_id for run_id, likelihood in named.items() if likelihood is None]
    plan.check(not unnamed, "likelihood: each run's config names disease_likelihood, which the cost depends on" + (
        f"; not {', '.join(unnamed)}: name it in the round's config" if unnamed else f": {', '.join(sorted(set(named.values())))}" if named else ""))
    dearest = max(entry["most_usd"] for entry in plan.jobs)
    plan.check(dearest <= spec["spend_cap_usd"], f"the round's money: {reach(plan)}")
    if cloud is not None:
        _generation, ledger = budget_guard.read()
        budget_guard.bring_up_to_date(ledger)
        remaining, shown = budget_guard.left(ledger)
        by_trait = [math.fsum(entry["most_usd"] for entry in plan.jobs if entry["trait"] == trait["name"] and entry["name"] not in ledger["jobs"])
                    for trait in spec["traits"]]
        most = math.fsum(by_trait)
        fits = most <= max(remaining, 0)
        plan.check(fits, f"the study's money: {shown}; the round's jobs not yet in the ledger can cost at most ${most:.2f}, "
                   f"each taking {1 + spec['max_retries']} attempts of {spec['max_run_hours']} h"
                   + ("" if fits else f". That is more than is left. {fitting(by_trait, remaining, spec['max_retries'])}"))
    return plan


def fitting(by_trait: list, remaining: float, max_retries: int) -> str:
    """What of a round that can cost more than is left would fit: its first traits as the spec has them, or every trait
    with fewer attempts a job (``most_usd`` is in proportion to them)."""
    most = math.fsum(by_trait)
    traits = sum(total <= remaining for total in itertools.accumulate(by_trait))
    attempts = next((attempts for attempts in range(max_retries, 0, -1) if most * attempts / (1 + max_retries) <= remaining), 0)
    ways = [f"the first {traits} of its {len(by_trait)} traits"] * (traits > 0) + [f"every trait at {attempts} attempt(s) a job (max_retries {attempts - 1})"] * (attempts > 0)
    return f"What fits: {' or '.join(ways)}" if ways else f"Its cheapest trait alone, at one attempt a job, can cost ${min(filter(None, by_trait)) / (1 + max_retries):.2f}"


def _shown(environment: dict) -> str:
    return " ".join(f"{name}='{value}'" if " " in value or not value else f"{name}={value}" for name, value in environment.items())


def dollars(plan: Plan) -> str:
    """The most the round's planned jobs can cost, each attempt of each one running to its time cap, and the spend cap."""
    spec = plan.spec
    return (f"dollars (VM and disk time at launcher/workspace/spend.py's list prices): the {len(plan.jobs)} fit jobs can cost at most "
            f"${math.fsum(entry['most_usd'] for entry in plan.jobs):.2f}, each taking {1 + spec['max_retries']} attempts of {spec['max_run_hours']} h "
            f"and {budget_guard.STARTUP_HOURS} h to start; what has been spent, what the running jobs still can and a further job's most never go over "
            f"${spec['spend_cap_usd']:.2f} together (spend_cap_usd)")


def render(plan: Plan) -> str:
    spec = plan.spec
    lines = [
        f"round {spec['round']}: {len(plan.runs)} trait{'s' if len(plan.runs) > 1 else ''}, one run each with a job for each of {len(spec['arms'])} arms (FIT_ARMS); the later job finishes the run",
        *plan.notes, "", f"runs ({len(plan.runs)}): each step before the fit kept from the base (BASE_RUN, no copy) or remade by the job:",
        f"  {'RUN_ID':<14} {'base':<12} steps before the fit",
    ]
    for run in plan.runs:
        made = ", ".join(f"{step} ({why})" for step, why in run["made"].items()) or "-"
        lines.append(f"  {run['run_id']:<14} {run['base']:<12} kept: {' '.join(run['reuse']) or '-'}; remade: {made}")
    environments = [entry["environment"] for entry in plan.jobs]
    common = {name: value for name, value in environments[0].items() if all(environment[name] == value for environment in environments)}
    lines += ["", f"jobs ({len(plan.jobs)}), each by submit.py fit with the workspace's settings (" + " ".join(WORKSPACE) + ") from the environment and these:",
              f"  every job: {_shown(common)}"]
    for entry in plan.jobs:
        own = {name: value for name, value in entry["environment"].items() if name not in common}
        lines.append(f"  {entry['name']:<26} ${entry['rate']:.2f}/h  {_shown(own)}")
    lines += ["", dollars(plan)]
    lines += ["", "checks:"] + [f"  [{state}] {text}" for state, text in plan.checks]
    lines.append("  [--execute] the staging's source.sha256 is the commit's (written before its tree) and its names and sizes are the "
                 "commit's files before any job is submitted, and each job checks its copy of the source against source.sha256")
    failed = [text for state, text in plan.checks if state == "FAIL"]
    lines += ["", "dry run: nothing was changed; " + (f"--execute refuses: {len(failed)} check(s) failed" if failed else "--execute stages, writes and submits the above")]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# --execute and --follow
# ---------------------------------------------------------------------------
def stage(plan: Plan, cloud: Gcloud) -> None:
    """The round's one staging: the commit's tree, its digests and env.tar, each checked against what was meant.

    The digests are written before the tree, so a staging is this commit's exactly when its source.sha256 is: names and
    sizes alone pass a same-length edit, and an interrupted copy of this commit's tree is completed rather than refused."""
    expected = {name: size for name, (size, _digest) in plan.files.items()}
    held = cloud.sizes(f"{plan.staging}/source")
    recorded = cloud.read(f"{plan.staging}/source.sha256")
    if (held or recorded is not None) and recorded != manifest(plan.files):
        raise RoundError(f"svpgs/{plan.staging}/source holds another tree: name another round")
    if recorded is None:
        cloud.write(f"{plan.staging}/source.sha256", manifest(plan.files))
    if held != expected:
        cloud.upload(plan.work / "source", plan.staging)
        if cloud.sizes(f"{plan.staging}/source") != expected:
            raise RoundError(f"svpgs/{plan.staging}/source is not the commit's tree after the copy; nothing was submitted")
    environment = cloud.number(f"{plan.env_home}/env.tar", "size")
    if not environment:
        raise RoundError(f"svpgs/{plan.env_home} has no env.tar")
    if cloud.number(f"{plan.staging}/env.tar", "size") != environment:
        cloud.copy(f"{plan.env_home}/env.tar", f"{plan.staging}/env.tar")
        if cloud.number(f"{plan.staging}/env.tar", "size") != environment:
            raise RoundError(f"svpgs/{plan.env_home}/env.tar did not copy whole")


SUBMIT_SECONDS = 1800


def submit(entry: dict, launcher: Path) -> None:
    """submit.py with the job's settings over the workspace's, and its own defaults, never the shell's, for those the plan leaves out. It
    has a process group of its own: one cut short is ended whole, so nothing it started submits the job later."""
    missing = [name for name in WORKSPACE if not os.environ.get(name)]
    if missing:
        raise RoundError(f"the environment lacks the workspace's {missing}")
    environment = {name: value for name, value in os.environ.items() if name not in JOB}
    kind = "store" if entry["environment"]["THROUGH"] in PREPARED else "fit"
    with subprocess.Popen([sys.executable, str(launcher / "submit.py"), kind], env=dict(environment, **entry["environment"]), stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True) as process:
        try:
            _output, errors = process.communicate(timeout=SUBMIT_SECONDS)
        except BaseException as error:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            if isinstance(error, subprocess.TimeoutExpired):
                raise RoundError(f"{entry['name']}: submit.py did not finish in {SUBMIT_SECONDS} s") from None
            raise
    if process.returncode != 0:
        raise RoundError(f"{entry['name']} was not submitted: {errors.strip()[-500:]}")
    print(f"submitted {entry['name']}", flush=True)


def execute(plan: Plan, cloud: Gcloud, launcher: Path) -> None:
    """The round's staging, each run's config and STAGED_SOURCE object, the round's record, and every job that its cap pays for at once (``at_once``).
    --follow submits the others."""
    failed = [text for state, text in plan.checks if state == "FAIL"]
    if failed:
        raise RoundError("refused: " + "; ".join(failed))
    stage(plan, cloud)
    print(f"staged svpgs/{plan.staging}: {len(plan.files)} files, their digests recorded and their names and sizes checked", flush=True)
    for run in plan.runs:
        cloud.write(f"{run['run_id']}/run_config.json", json.dumps(run["config"], indent=2) + "\n")
        cloud.write(f"{run['run_id']}/STAGED_SOURCE", plan.staging + "\n")
        print(f"{run['run_id']}: config written", flush=True)
    record = {"spec": plan.spec, "jobs": [entry["name"] for entry in plan.jobs]}
    cloud.write(f"{plan.staging}/round.json", json.dumps(record, indent=2) + "\n")
    first = at_once(plan)
    for entry in first:
        submit(entry, launcher)
    if waiting := [entry["name"] for entry in plan.jobs if entry not in first]:
        print(f"{reach(plan)}. Only --follow submits those that wait: {', '.join(waiting)}", flush=True)


# ---------------------------------------------------------------------------
# --follow: each job submitted once it may be, and a failed one resubmitted where it can resume
# ---------------------------------------------------------------------------
FOLLOW = "follow"
"""Under the round's staging, --follow's own objects: chains/<job>.json (each job it submitted for a planned job, with
why), follow.log (every action), and STOP, which a person writes to stop every follower of the round."""
KILLED = ("exit-137", "exit-139")
"""run_step.sh's markers of a driver the kernel killed (out of host memory) or that crashed: the same code fails the same
way on the same data, like an error the driver names."""
ON_VM_EXITS = {50001: "preempted", 50003: "preempted", 50006: "preempted", 75: "preempted", 50005: "time-cap", 50002: "vm-lost", 50004: "vm-lost"}
"""A task's last exit that Batch, not the task, chose: its VM went away and Batch's retries ran out (the job templates'
RETRY_TASK codes), its attempt reached maxRunDuration, or its VM stopped answering."""
TASK_EXITS = {"exit-push-stuck": "push-stuck", "exit-no-gpu": "no-gpu", "exit-push": "push", "exit-install": "install", "exit-source": "source",
              "exit-after": "after"}
"""run_step.sh's markers of a task that stopped before or after its driver, and why."""
RESUBMITTED = {"preempted": None, "time-cap": 0, "vm-lost": 1, "push-stuck": 1, "no-gpu": 1, "download": 1, "push": 1}
"""The reasons a failed job is resubmitted for, and how often in a row where none of the jobs saved something new (None: as often as
max_resubmissions allows). A job that did save something (``Follower.saved``) is always followed by another, which goes on from there: a study on Spot
machines may lose any number of them, and money alone ends it (``Follower.send``). Of those that saved nothing, one that reached its time cap is stuck, and a
VM that stopped answering, a push that kept failing, a GPU the task could not reach, a download from the mirror (DownloadFailed) and a last push
that failed are each given one more job. Every other reason (the driver's error, such as an out-of-memory error, an install, a staged source that does not
match, an unknown exit) is this round's code or data failing the same way again: it is never resubmitted, and the
round's next staging is the fix."""
SAVED = re.compile(r"(^|/)(_COMPLETE\.json|(store|direct_sv)/chromosomes/[^/]+\.json)$")
"""What marks a finished piece of a run in its mirror: a unit's or a step's record (sv_pgs/finished.py), or that of a chromosome of a begun store."""
ACTIVE = ("QUEUED", "SCHEDULED", "SCHEDULED_PENDING_QUEUED", "RUNNING", "SUBMITTED", "CANCELLATION_IN_PROGRESS", "DELETION_IN_PROGRESS")
MARKER_TIME = re.compile(r"^(\d{8}T\d{6}Z)_(.+)$")
SUBMITTING_SECONDS = COMMAND_SECONDS + SUBMIT_SECONDS
"""A recorded job Batch does not show is taken as still being submitted for this long: its record's write and its
submission may take no longer."""


def _local_time(seconds: float) -> str:
    """A moment for the follower's log, in the study's time zone (Pacific), never UTC."""
    try:
        from zoneinfo import ZoneInfo

        return datetime.datetime.fromtimestamp(seconds, ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M %Z")
    except Exception:  # noqa: BLE001 - no time zone data: the machine's own zone, named
        return datetime.datetime.fromtimestamp(seconds).astimezone().strftime("%Y-%m-%d %H:%M %Z")


def classify(record: dict, exits: list, markers: list) -> tuple:
    """Why a FAILED job failed, as (reason, detail): its tasks' last exits and its run's markers written since it was
    created (run_step.sh's <time>_task_<event>, the driver's <time>_<step>_failed-<error>). Batch's own exits come first:
    a job whose last attempt was preempted failed for that, whatever an earlier attempt marked."""
    last = [codes[-1] for codes in exits if codes]
    failed = [code for code in last if code != 0]
    # A fan-out's task that failed on its own decides, though another task's VM went away.
    if failed and all(code in ON_VM_EXITS for code in failed):
        return ON_VM_EXITS[failed[-1]], f"exit {failed[-1]}"
    events = [matched.group(2) for matched in map(MARKER_TIME.match, markers) if matched]
    # A store fan-out's task markers carry its chromosome index: task_<index>-<event>.
    task = [re.sub(r"^\d+-", "", event[len("task_"):]) for event in events if event.startswith("task_")]
    # A driver interrupted from outside (run_step.sh's INT) names no error of its own.
    driver = [event for event in events if not event.startswith("task_") and "_failed-" in event and not event.endswith("failed-KeyboardInterrupt")]
    if driver:
        return "download" if driver[-1].endswith("_failed-DownloadFailed") else "driver", driver[-1]
    killed = [marker for marker in task if marker in KILLED]
    if killed or any(code in (137, 139) for code in failed):
        return "killed", killed[-1] if killed else f"exits {failed}"
    if 3 in failed or "exit-push-stuck" in task:
        return "push-stuck", "its pushes kept failing"
    for marker, reason in TASK_EXITS.items():
        if marker in task:
            return reason, marker
    return "unknown", f"exits {failed or last or 'unread'}, state {record.get('status', {}).get('state')}"


class Follower:
    """--follow's view of the round's jobs: each planned job's chain (the job the plan names, then each job --follow
    submitted for it, recorded in FOLLOW/chains/<planned job>.json before it is submitted, with why the one before it ended), the state of each chain's
    latest job and, for a failed one, why; the round's spend against its cap; the log of every action, kept in the
    follower's log file and copied to FOLLOW/follow.log."""

    def __init__(self, plan: Plan, cloud: Gcloud, launcher: Path, project: str, region: str, log=None, clock=time.time) -> None:
        self.plan, self.cloud, self.launcher, self.project, self.region = plan, cloud, launcher, project, region
        self.root, self.log, self.clock = f"{plan.staging}/{FOLLOW}", log, clock
        self.records: dict = {}
        self.chains: dict = {}
        # The generation each chain's record was read at, 0 where there was none.
        self.generations: dict = {}
        self.ended: dict = {}
        # Each job that can't be submitted yet, with why; found anew in every pass.
        self.waiting: list = []
        self.cap = plan.spec["spend_cap_usd"]

    def say(self, action: str, **fields) -> None:
        """One action, printed and appended to the log (with the round's copy in the bucket where --execute)."""
        now = self.clock()
        line = json.dumps({"time": _local_time(now), "action": action, **fields})
        print(line, flush=True)
        if self.log is None:
            return
        with open(self.log, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        if self.cloud.execute:
            try:
                self.cloud.write(f"{self.root}/follow.log", Path(self.log).read_text(encoding="utf-8"))
            except RoundError as error:
                print(f"follow.log not copied to the bucket: {error}", file=sys.stderr, flush=True)

    def reserved(self) -> dict:
        """The jobs of the ledger that the plan's count in: the study's, or its run's own (OWN_CAP)."""
        return self.cloud.reserved(self.plan.own_ledger)

    def record(self, name: str):
        """A job's record, read once a pass (a terminal one once)."""
        if name not in self.records:
            self.records[name] = self.cloud.job(name, self.project, self.region)
        return self.records[name]

    def forget(self) -> None:
        """A new pass: every job not yet ended is read again."""
        self.records = {name: record for name, record in self.records.items() if record and record.get("status", {}).get("state") in ("SUCCEEDED", "FAILED")}
        self.chains, self.waiting = {}, []

    def chain(self, entry: dict) -> list:
        """The planned job's chain: its jobs in order, each {name, slot, environment, reason, time}. Without a job on record, the
        one the plan names where Batch has it."""
        if entry["name"] not in self.chains:
            path = self.path(entry)
            self.generations[entry["name"]] = self.cloud.number(path, "generation")
            text = self.cloud.read(path)
            jobs = json.loads(text)["jobs"] if text is not None else []
            if not jobs and self.record(entry["name"]) is not None:
                jobs = [dict(self.first(entry), time=None)]
            self.chains[entry["name"]] = jobs
        return self.chains[entry["name"]]

    @staticmethod
    def first(entry: dict) -> dict:
        """The planned job as its chain's first."""
        return {"name": entry["name"], "slot": entry["environment"]["BUDGET_SLOT"], "environment": entry["environment"], "reason": "planned"}

    def path(self, entry: dict) -> str:
        return f"{self.root}/chains/{entry['name']}.json"

    def write_chain(self, entry: dict, jobs: list) -> None:
        """The planned job's chain written over the record this pass read, else Contended."""
        path = self.path(entry)
        self.cloud.write(path, json.dumps({"jobs": jobs}, indent=2) + "\n", generation=self.generations[entry["name"]])
        self.generations[entry["name"]] = self.cloud.number(path, "generation")
        self.chains[entry["name"]] = jobs

    def state(self, entry: dict):
        """The chain's state: its latest job's (SUBMITTED for one just submitted), FAILED once it ended failed and will not
        be resubmitted, or None where nothing of it was submitted."""
        if entry["name"] in self.ended:
            return self.ended[entry["name"]][0]
        jobs = self.chain(entry)
        if not jobs:
            return None
        latest = jobs[-1]
        record = self.record(latest["name"])
        if record is None:
            recent = latest["time"] is not None and self.clock() - latest["time"] < SUBMITTING_SECONDS
            return "SUBMITTED" if recent else "DELETED"
        return record.get("status", {}).get("state") or "QUEUED"

    def costs(self) -> tuple:
        """What each of the round's jobs that are over has cost, and the most that each of the others can cost in all, never less than is true and as the study's
        ledger counts them when it reserves the next one (budget_guard.submit). One that is over counts at its cost there; before the ledger has it, at
        what Batch's record of its tasks gives (budget_guard.cost); and where Batch has no whole record of them, or no such job any more, at the most it could
        cost. A record that cannot be read fails the pass. A job the ledger never held and Batch doesn't know was never submitted."""
        ledger, over, going = self.reserved(), [], []
        chained = [job["name"] for entry in self.plan.jobs for job in self.chain(entry)]
        for name in dict.fromkeys([*chained, *(name for name, entry in ledger.items() if entry.get("round") == self.plan.spec["round"])]):
            entry, record = ledger.get(name, {}), self.record(name)
            if "cost_usd" in entry:
                over.append(entry["cost_usd"])
            elif record is not None:
                most = entry["most_usd"] if entry else budget_guard.most(record)
                if record.get("status", {}).get("state") in budget_guard.ENDED:
                    cost = budget_guard.cost(record, self.cloud.tasks(name, self.project, self.region))
                    over.append(most if cost is None else cost)
                else:
                    going.append(max(budget_guard.so_far(record), most))
            elif entry:
                (going if self.clock() - entry.get("reserved_at", 0) < SUBMITTING_SECONDS else over).append(entry["most_usd"])
        return over, going

    def free_slot(self, run: str) -> str:
        """The first of train-3, train-4, ... (after SLOTS) that names no job of ``run`` in Batch or in
        the ledger."""
        reserved = self.reserved()
        return next(slot for slot in (f"train-{number}" for number in itertools.count(3))
                    if f"svpgs-{run}-{slot}" not in reserved and self.record(f"svpgs-{run}-{slot}") is None)

    def left(self, environment: dict) -> dict:
        """The settings of the job that goes on from one with ``environment``: a store's converts the chromosomes whose records the mirror lacks."""
        places = environment.get("STORE_SHARDS", "").split() or [str(place) for place in range(int(environment.get("TASK_COUNT", "1")))]
        if environment["THROUGH"] != "store" or len(places) == 1:
            return environment
        run = environment["RUN_ID"]
        chromosomes = json.loads(self.cloud.read(f"{run}/run_config.json"))["chromosomes"]
        finished = self.cloud.children(f"{run}/run/store/chromosomes")
        shards = [place for place in places if f"{chromosomes[int(place)]}.json" not in finished] or places[:1]
        return dict(environment, STORE_SHARDS=" ".join(shards), TASK_COUNT=str(len(shards)))

    def saved(self, entry: dict, record: dict) -> bool:
        """Whether the run's mirror holds a finished piece (SAVED) written since the job was submitted. What names an arm that the job
        doesn't make is another's, and a step that was set aside is an old one."""
        since, others = spend.moment(record["createTime"]).timestamp(), set(ARMS) - set(entry["environment"].get("FIT_ARMS", "").split() or ARMS)
        return any(stamp > since and SAVED.search(name) and ".superseded-" not in name and not others & set(name.split("/"))
                   for name, (_size, stamp) in self.cloud.listing(f"{entry['run_id']}/run").items())

    def send(self, entry: dict, job: dict) -> bool:
        """``job`` recorded in the entry's chain (``write_chain``), then submitted, with as many of its attempts as the round's cap has room for beside what is
        spent and what the jobs that go on can still cost (``costs``). False where there is no room for one attempt: the job waits as long as another goes on,
        whose real cost can be less, and is ended where none does. budget_guard.py checks the cap once more as it reserves the job, so two followers can't
        both take the same room. A submission that failed is taken off the chain, for the next pass to try again, only where the study's ledger
        lacks the job: each is reserved before it is submitted, so one the ledger holds may be in Batch."""
        over, going = self.costs()
        settings = [dict(job["environment"], MAX_RETRIES=str(retries)) for retries in range(int(job["environment"]["MAX_RETRIES"]), -1, -1)]
        chosen = next((own for own in settings if budget_guard.within([*over, *going, _most(own)], self.cap)), None)
        if chosen is None:
            least = _most(settings[-1])
            short = f"one attempt of it can cost ${least:.2f}, and of the round's ${self.cap:.2f} (spend_cap_usd) ${math.fsum(over):.2f} are spent"
            if going:
                self.waiting.append((job["name"], f"{short} and the jobs that go on can cost ${math.fsum(going):.2f}: it waits until one has ended"))
            else:
                self.say("refused", job=job["name"], why=f"{short}: ${math.fsum([*over, least]) - self.cap:.2f} are missing")
                self.ended[entry["name"]] = ("FAILED", "spend cap")
            return False
        before, job = self.chain(entry), dict(job, environment=chosen)
        self.write_chain(entry, before + [dict(job, time=self.clock(), id=uuid.uuid4().hex)])
        try:
            submit(job, self.launcher)
        except RoundError as error:
            self.say("not submitted", job=job["name"], reason=job["reason"], why=str(error)[-300:])
            if job["name"] not in self.reserved():
                self.write_chain(entry, before)
            raise
        self.say("submitted", job=job["name"], reason=job["reason"], attempts=int(chosen["MAX_RETRIES"]) + 1, most_usd=round(_most(chosen), 2), spent_usd=round(math.fsum(over), 2),
                 going_usd=round(math.fsum(going), 2), cap_usd=self.cap)
        return True

    def send_planned(self, entry: dict) -> None:
        """The planned job submitted where nothing reserved its slot. A slot reserved with no job in Batch and no chain is a job
        someone deleted, or one whose launcher stopped halfway: once the reservation is SUBMITTING_SECONDS old (a submission
        still running has its job by then) it is ended, not submitted again. Before that it waits."""
        reserved = self.reserved().get(entry["name"])
        if reserved is None:
            self.send(entry, self.first(entry))
        elif self.clock() - reserved.get("reserved_at", 0) < SUBMITTING_SECONDS:
            self.waiting.append((entry["name"], "reserved just now, its job not yet in Batch"))
        else:
            why = "it is reserved and Batch has no job for it (deleted, or its submission failed): not submitted again"
            self.ended[entry["name"]] = ("FAILED", why)
            self.say("ended", job=entry["name"], why=why)

    def unfinished(self) -> dict:
        """Each run that both arms' jobs should have finished and whose mirror does not hold it finished, with why. A trait is finished
        by its run's last step alone, never by its jobs' own success: one that made its arm has succeeded."""
        through = self.plan.spec["through"]
        if len(self.plan.spec["arms"]) < len(ARMS):
            return {}
        return {run["run_id"]: f"{run['trait']} is not finished: its run holds no {through}" for run in self.plan.runs
                if through not in {name.rpartition("/")[2] for within in ("", f"{REGIONS}/*/") for name in self.cloud.completed(run["run_id"], within)}}

    def without_signal(self) -> dict:
        """Each trait whose report names an arm that found no genetic signal, with those arms: its difference of the arms is no test of
        SVs (all_of_us/report.py's NULL_VARIANCE)."""
        found: dict = {}
        for run in self.plan.runs:
            for within in ("", f"{REGIONS}/*/"):
                for step in self.cloud.completed(run["run_id"], within):
                    record = self.cloud.read(f"{run['run_id']}/run/{step}/{COMPLETE}") if step.rpartition("/")[2] == "report" else None
                    for trait, arms in json.loads(record or "{}").get("summary", {}).get("no_genetic_signal", {}).items():
                        found[trait] = sorted({*found.get(trait, ()), *arms})
        return found

    def resubmit(self) -> None:
        """Each chain whose latest job FAILED: resubmitted on a free slot of its run where its reason allows (RESUBMITTED), else ended, with
        why. Only the jobs since the last one that saved something new count against what is allowed."""
        limit = self.plan.spec["max_resubmissions"]
        for entry in self.plan.jobs:
            jobs = self.chain(entry)
            if not jobs or entry["name"] in self.ended:
                continue
            state = self.state(entry)
            if state == "DELETED":
                # A follower that stopped, or could not read the ledger, after it recorded the job and before it was reserved.
                if jobs[-1]["name"] not in self.reserved():
                    self.say("never submitted", job=jobs[-1]["name"], why="its ledger never held it: the next pass tries again")
                    if self.cloud.execute:
                        self.write_chain(entry, jobs[:-1])
                    continue
                self.ended[entry["name"]] = ("FAILED", "deleted")
                self.say("ended", job=jobs[-1]["name"], why="Batch no longer has the job (deleted): not resubmitted")
                continue
            if state != "FAILED":
                continue
            latest = jobs[-1]
            record = self.record(latest["name"])
            markers = self.cloud.children(f"{entry['run_id']}/markers/{entry['arm']}")
            created = spend.moment(record["createTime"]).strftime("%Y%m%dT%H%M%SZ") if record.get("createTime") else ""
            since = sorted(name for name in markers if MARKER_TIME.match(name) and name >= created)
            reason, detail = classify(record, self.cloud.exits(latest["name"], self.project, self.region), since)
            saved = reason in RESUBMITTED and self.saved(entry, record)
            # A job's record says why the one before it ended, and whether that one had saved something new.
            fruitless = [job["reason"] for job in itertools.takewhile(lambda job: not job.get("saved"), reversed(jobs[1:]))]
            allowed, why = RESUBMITTED.get(reason), None
            if reason not in RESUBMITTED:
                why = f"{reason} ({detail}) fails the same way on this round's code: not resubmitted"
            elif saved:
                pass
            elif reason == "time-cap":
                why = f"{reason} ({detail}) with nothing new on the mirror since the job was submitted: stuck, not resubmitted"
            elif allowed is not None and fruitless.count(reason) >= allowed:
                why = f"{reason} ({detail}) again, with nothing new on the mirror: resubmitted {fruitless.count(reason)} time(s) for it already"
            elif len(fruitless) >= limit:
                why = f"{reason} ({detail}): {len(fruitless) + 1} jobs in a row saved nothing new (max_resubmissions is {limit})"
            if why is not None:
                self.ended[entry["name"]] = ("FAILED", why)
                self.say("ended", job=latest["name"], reason=reason, why=why)
                continue
            slot = self.free_slot(entry["run_id"])
            if not self.cloud.execute:
                self.say("would resubmit", job=latest["name"], reason=reason, detail=detail, slot=slot, saved_something=saved)
                continue
            # The attempts and the cap are the round's, not what the job before had room for.
            money = {name: entry["environment"][name] for name in ("MAX_RETRIES", "SPEND_ROUND", "SPEND_CAP_USD")}
            self.send(entry, {"name": f"svpgs-{entry['run_id']}-{slot}", "slot": slot, "environment": {**self.left(latest["environment"]), **money, "BUDGET_SLOT": slot},
                              "reason": reason, "saved": saved})


def follow(follower: Follower) -> list:
    """What a pass of --follow --execute does beside the resubmissions: it submits the planned jobs that --execute did not (``at_once``, or a refused
    submission). Returns every job that still waits, with why."""
    plan, cloud = follower.plan, follower.cloud
    if cloud.execute and cloud.read(f"{plan.staging}/round.json") is not None:
        for entry in plan.jobs:
            if not follower.chain(entry) and entry["name"] not in follower.ended:
                follower.send_planned(entry)
    return follower.waiting


def watch(plan: Plan, cloud: Gcloud, launcher: Path, project: str, region: str, minutes: float, directory: Path) -> int:
    """--follow: one pass (resubmissions, then the jobs that wait), and with --watch one every ``minutes`` until every chain has
    ended and nothing waits, or a STOP object, TERM or INT ends it between passes. A pass that fails is logged and tried again. A
    round that ended or was stopped leaves ``directory``/rounds, so ``follow.sh ensure`` does not start it again. Returns 1 where the
    round ended with a job failed or a trait not finished, else 0. HUP is not caught: the follower has its own session."""
    stopping: list = []

    def stop(number, _frame) -> None:
        stopping.append(signal.Signals(number).name)

    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, stop)
    recorded = directory / "rounds" / plan.spec["round"]
    log = directory / f"{plan.spec['round']}.log" if cloud.execute else None
    if log is not None:
        directory.mkdir(parents=True, exist_ok=True)
    follower = Follower(plan, cloud, launcher, project, region, log=log)
    follower.say("follow started", round=plan.spec["round"], pid=os.getpid(), every_minutes=minutes, cap_usd=follower.cap, money=reach(plan))
    failures = 0
    while True:
        try:
            if cloud.read(f"{plan.staging}/{FOLLOW}/STOP") is not None:
                follower.say("follow stopped", why=f"svpgs/{plan.staging}/{FOLLOW}/STOP exists")
                if cloud.execute:
                    recorded.unlink(missing_ok=True)
                return 0
            follower.forget()
            follower.resubmit()
            waiting = follow(follower)
            for name, why in waiting:
                print(f"{name}: {why}", flush=True)
            states = {entry["name"]: follower.state(entry) for entry in plan.jobs}
            active = sorted(name for name, state in states.items() if state in ACTIVE)
            if not waiting and not active:
                failed = {name: follower.ended.get(name, ("FAILED", state or "never submitted (round.py --execute submits it)"))[1]
                          for name, state in states.items() if state != "SUCCEEDED"}
                failed.update(follower.unfinished())
                follower.say("follow ended", succeeded=sum(state == "SUCCEEDED" for state in states.values()), failed=failed,
                             no_genetic_signal=follower.without_signal())
                if cloud.execute:
                    recorded.unlink(missing_ok=True)
                return 1 if failed else 0
            failures = 0
        except Exception as error:  # noqa: BLE001 - a failed pass is tried again
            if minutes <= 0:
                raise
            failures += 1
            follower.say("pass failed", why=f"{type(error).__name__}: {str(error)[-300:]}", failures_in_a_row=failures)
        if minutes <= 0:
            return 0
        # Passes that keep failing (the cloud unreachable) are spaced out to at most an hour.
        deadline = time.time() + min(minutes * 60 * 2 ** min(failures, 6), max(minutes * 60, 3600))
        while time.time() < deadline and not stopping:
            time.sleep(min(5.0, max(deadline - time.time(), 0)))
        if stopping:
            follower.say("follow stopped", why=f"signal {stopping[0]}")
            return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("spec", type=Path, help="The round's spec (ROUND.json), or with --follow the file of one job that submit.py has submitted.")
    parser.add_argument("--offline", action="store_true", help="Plan without reading the bucket (its checks are skipped).")
    parser.add_argument("--execute", action="store_true", help="Stage, write each run's config and submit the jobs (with --follow: the resubmissions).")
    parser.add_argument("--follow", action="store_true", help="Resubmit each failed job that can resume.")
    parser.add_argument("--watch", type=float, default=0.0, help="With --follow: look again every this many minutes until the round has ended.")
    parser.add_argument("--state", type=Path, default=Path.home() / ".svpgs-follow",
                        help="With --follow --execute: the directory of the follower's log (launcher/workspace/follow.sh's).")
    parser.add_argument("--repository", type=Path, default=HERE.parents[1], help="The git checkout holding the source commit.")
    args = parser.parse_args(argv)
    if args.offline and (args.execute or args.follow):
        parser.error("--execute and --follow read the bucket")
    plan = None
    try:
        raw = json.loads(args.spec.read_text(encoding="utf-8"))
        if "job" in raw and not args.follow:
            raise RoundError(f"{raw['round']} is submitted already: --follow follows it")
        spec = raw if "job" in raw else read_spec(raw)
        bucket = os.environ.get("OPS_BUCKET", "")
        if not args.offline and not bucket:
            raise RoundError("OPS_BUCKET names the workspace's ops bucket (or plan --offline)")
        cloud = None if args.offline else Gcloud(bucket, args.execute)
        plan = submitted(spec) if "job" in spec else build(spec, cloud, args.repository)
        if args.follow:
            return watch(plan, cloud, HERE, os.environ.get("PROJECT_ID", ""), os.environ.get("REGION", ""), args.watch, args.state)
        print(render(plan), flush=True)
        if args.execute:
            execute(plan, cloud, HERE)
    except (RoundError, budget_guard.BudgetError, budget_guard.GcloudError) as error:
        print(f"round: {error}", file=sys.stderr)
        return 2
    finally:
        if plan is not None:
            shutil.rmtree(plan.work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
