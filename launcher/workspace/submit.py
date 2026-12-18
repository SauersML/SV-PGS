"""Submit one of the study's jobs to Google Batch, from a terminal inside the workspace (its Workbench app or a VM in its project, as the
workspace's identity). Never launched by an agent: launching is the user's decision.

    python3 launcher/workspace/submit.py store      # the steps samples to direct_sv, on CPUs
    python3 launcher/workspace/submit.py fit        # the steps fit to export, on GPUs or on CPUs alone

A job's settings are environment variables (SETTINGS). It first says which steps the job will keep and which it will run, and the most
that can cost, and asks a person where a finished fit would have to be run again. Then it reserves that cost in the study's ledger and
submits the job (budget_guard.submit) with a task script of its own, run_step.sh behind the job's settings, so another submission
cannot change it underneath a running job."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile

try:
    from launcher.workspace import budget_guard, spend
    from launcher.workspace.cloud import ARMS, PREPARED, STEPS, Gcloud, RoundError, Unavailable, begun_with, left_in, steps_of
except ImportError:  # run as a script, from its own directory
    import budget_guard
    import spend
    from cloud import ARMS, PREPARED, STEPS, Gcloud, RoundError, Unavailable, begun_with, left_in, steps_of

HERE = Path(__file__).resolve().parent
LOCAL_SSD_GB = 375
_WORD, _BUCKET, _COUNT, _RUN = r"[a-zA-Z0-9_./:@+-]+", r"[a-z0-9][a-z0-9._-]*", r"[1-9][0-9]*", r"[a-z][a-z0-9-]{0,25}"
WORKSPACE = {
    "PROJECT_ID": (_WORD, None, "the project the job runs in"),
    "REGION": (_WORD, None, "the region the job runs in, in any zone with capacity"),
    "NETWORK": (_WORD, None, "the workspace's network"),
    "SUBNETWORK": (_WORD, None, "its subnetwork in REGION"),
    "SERVICE_ACCOUNT": (_WORD, None, "the account the job runs as"),
    "OPS_BUCKET": (_BUCKET, None, "the bucket of the runs, without gs://"),
    "GOOGLE_PROJECT": (_WORD, None, "the project that pays for reads of the CDR's bucket"),
    "WORKSPACE_CDR": (_WORD, None, "the CDR's BigQuery dataset"),
    "CDR_STORAGE_PATH": (r"gs://[a-z0-9._-]+(/[A-Za-z0-9._-]+)*/?", None, "the CDR's gs:// path, which holds its GATK-SV calls"),
    "IMPUTED_BUCKET": (_BUCKET, None, "the bucket of the imputed batches and their strata sidecar, without gs://"),
    "PANEL_BUCKET": (_BUCKET, None, "the bucket of the panel's bubble.split sites, without gs://"),
}
"""The settings that are the workspace's, the same for every job: each one's form, its value where the environment has none (None: it has
to be there), and what it is."""
JOB = {
    "RUN_ID": (_RUN, None, "the run's name, a lower-case one of at most 26 characters; a run keeps it in all its jobs"),
    "BUDGET_SLOT": (r"[a-z][a-z0-9-]{0,20}", None, "the job's own short lower-case name in its run, such as train-1, used once"),
    "THROUGH": ("|".join(STEPS), None, f"the job's last step, one of {' '.join(STEPS)}"),
    "MACHINE_TYPE": (_WORD, None, "the job's machine type"),
    "GPU_TYPE": (f"|{_WORD}", "", "the type of a fit job's GPUs; empty on a machine without any"),
    "GPU_COUNT": (f"0|{_COUNT}", "1", "their number, read where GPU_TYPE names them"),
    "RUN_DISK_GB": (_COUNT, None, "the size in GB of the new disk the job works on: the run's stores, with room to write the next, and a fit's genotypes, up to a quarter of a byte for each person and record"),
    # pd-balanced moves 140 MiB/s plus 0.28 MiB/s per GiB, 700 at 2000 GiB: it took the 547 GB whole-genome store in 17 minutes. Four or more
    # local SSDs read 2,650 MiB/s and write 1,400 on a 24-vCPU A2, for less per GiB. No job's disk outlives its VM.
    "RUN_DISK_TYPE": ("pd-balanced|pd-ssd|local-ssd", "pd-balanced", f"pd-balanced, pd-ssd, or local-ssd, whose RUN_DISK_GB is a multiple of {LOCAL_SSD_GB}"),
    "PROVISIONING_MODEL": ("SPOT|STANDARD", None, "SPOT or STANDARD; Batch has no fallback from one to the other"),
    "MAX_RUN_HOURS": ("[1-9][0-9]?", None, "each attempt's cap in whole hours, 1 to 99, which the job's reservation pays for in full"),
    "MAX_RETRIES": ("|[0-9]|10", "", "0 to 10: how often Batch starts a task whose VM went away again (RETRIED); 1 on SPOT and else 0 when empty"),
    "BASE_RUN": (f"|{_RUN}", "", "another run of this bucket, whose finished steps before the fit serve this one; it is only read, and kept as long as this run is"),
    "STAGED_SOURCE": (r"|[a-z_][a-z0-9_-]*(/[a-z0-9][a-z0-9_-]*)*", "", "the directory under svpgs/ whose source/ and env.tar the job builds from, such as _rounds/r7; the run's own when empty"),
    "SHARED_RUNTIME": ("|1", "", "1 to take the environment that another job of the same uv.lock has published, and to publish it where none has"),
    "TASK_COUNT": (_COUNT, "1", "a store job's number of tasks, each converting the chromosome at its place in the run config on a VM of its own"),
    "STORE_SHARDS": (r"|[0-9]+( [0-9]+)*", "", "a store job's chromosomes by their places in the run config, one a task, such as those an earlier job did not finish"),
    "FIT_ARMS": (f"|({'|'.join(ARMS)})( ({'|'.join(ARMS)}))?", "", f"a fit job's arms, {' and/or '.join(ARMS)}; without it the job makes whatever the run still lacks"),
    "FIT_FIRST": (r"|[a-z0-9_]+( [a-z0-9_]+)*", "", "the diseases or traits, by their names in the run config, that a fit job fits before it ends; a later job without it, "
                  "of the same STAGED_SOURCE, keeps them and fits the others"),
    "SPEND_ROUND": ("|[a-z][a-z0-9-]*", "", "the name of the round whose jobs share SPEND_CAP_USD; the job's own when empty"),
    "SPEND_CAP_USD": (r"|[0-9]+(\.[0-9]+)?", "", "the most in dollars that they, or this job and those that go on from it, can cost together; what this job alone can when empty"),
    "QUERY_CAP_USD": (r"[0-9]+(\.[0-9]+)?", "10", "the most in dollars that the run's database queries can cost together in one attempt, on top of its machines: beyond it none of them runs"),
    "OWN_CAP": ("|1", "", f"1 where the job counts against its run's own cap, at most ${budget_guard.OWN_CAP_USD} (budget_guard.py cap --run RUN_ID), and not against the study's"),
    "REFIT": ("|1", "", "1 where the job may set a finished fit aside and fit again: a person is asked"),
    "AFTER_SCRIPT": (r"|(?!.*\.\.)[A-Za-z0-9_][A-Za-z0-9_./-]*\.sh", "", "a .sh file of the staged source, run once the run is finished, such as benchmarks/bench_real/aou_rivals.sh"),
}
"""The settings that are a job's own."""
SETTINGS = {**WORKSPACE, **JOB}
GPU_EXTRAS = "--extra gpu"
"""The extras of a job on GPUs, which key its shared runtime; one on CPUs has none."""
TASK = ("RUN_ID", "THROUGH", "WORKSPACE_CDR", "GOOGLE_PROJECT", "OPS_BUCKET", "TASK_COUNT", "STORE_SHARDS", "FIT_ARMS", "FIT_FIRST", "AFTER_SCRIPT", "SHARED_RUNTIME",
        "BASE_RUN", "STAGED_SOURCE", "REFIT", "GPU_COUNT")
"""The settings run_step.sh reads."""
RETRIED = [50001, 50003, 50006, 75]
"""A task's exits after which Batch starts it again, up to MAX_RETRIES times: its Spot VM was preempted (50001), its VM was rebooted or
recreated under it (50003, 50006: what host maintenance does to a VM with GPUs), or a VM shutting down sent it SIGTERM (run_step.sh's
75). Every other exit fails it at once: its own failures, a VM that stopped reporting or answering (50002, 50004, which a task out of
memory can cause) and an attempt over its cap (50005). A task started again goes on from the mirror, so each preemption costs the job's
start and what was not yet pushed."""


def has_gpus(machine_type: str) -> bool:
    """Whether a machine type comes with GPUs, as the families A and G do."""
    return re.match(r"[ag]\d", machine_type) is not None


def uses_gpus(job: str, settings: dict) -> bool:
    return job == "fit" and settings["GPU_TYPE"] != "" and settings["GPU_COUNT"] != "0"


def unfit_disk(machine_type: str, disk_type: str, disk_gb: int) -> str:
    """Why a machine can't have a run disk, empty where it can."""
    if disk_type != "local-ssd":
        return ""
    if re.fullmatch(r"c3d-\w+-\d+", machine_type):
        return f"{machine_type} takes no local-ssd: its run disk is pd-balanced or pd-ssd"
    return f"a local-ssd run disk is a multiple of {LOCAL_SSD_GB} GB, one local SSD each; got {disk_gb}" if disk_gb % LOCAL_SSD_GB else ""


def settings_of(job: str, environment) -> dict:
    """The ``job``'s settings from ``environment``, each checked."""
    settings = {name: environment.get(name, default) for name, (_form, default, _meaning) in SETTINGS.items()}
    settings["MAX_RETRIES"] = settings["MAX_RETRIES"] or ("1" if settings["PROVISIONING_MODEL"] == "SPOT" else "0")
    if settings["STORE_SHARDS"]:
        settings["TASK_COUNT"] = str(len(settings["STORE_SHARDS"].split()))
    for name, (form, _default, meaning) in SETTINGS.items():
        if settings[name] is None or not re.fullmatch(form, settings[name]):
            raise RoundError(f"{name} is {meaning}; " + ("it is not set" if settings[name] is None else f"got {settings[name]!r}"))
    disk = unfit_disk(settings["MACHINE_TYPE"], settings["RUN_DISK_TYPE"], int(settings["RUN_DISK_GB"]))
    prepares, parted = settings["THROUGH"] in PREPARED, settings["TASK_COUNT"] != "1" or settings["STORE_SHARDS"] != ""
    for wrong, why in (
        (job == "store" and not prepares, f"a store job's THROUGH is a step before the fit, one of {' '.join(PREPARED)}"),
        (job == "fit" and prepares, "a fit job's THROUGH is the fit or a step after it"),
        (job == "fit" and parted, "TASK_COUNT and STORE_SHARDS are a store job's: a fit job has one task"),
        (parted and settings["THROUGH"] != "store", "the THROUGH of a job that converts single chromosomes (TASK_COUNT, STORE_SHARDS) is store"),
        (job == "store" and settings["FIT_ARMS"] + settings["FIT_FIRST"], "FIT_ARMS and FIT_FIRST are a fit job's"),
        (job == "fit" and has_gpus(settings["MACHINE_TYPE"]) != uses_gpus(job, settings), f"GPU_TYPE is {SETTINGS['GPU_TYPE'][2]}, and GPU_COUNT is {SETTINGS['GPU_COUNT'][2]}; "
         f"{settings['MACHINE_TYPE']} comes with{'' if has_gpus(settings['MACHINE_TYPE']) else 'out'} GPUs"),
        (settings["BASE_RUN"] == settings["RUN_ID"], "BASE_RUN is another run than RUN_ID"),
        (disk != "", f"RUN_DISK_TYPE and RUN_DISK_GB: {disk}"),
    ):
        if wrong:
            raise RoundError(why)
    return settings


def mounts(settings: dict) -> dict:
    """The buckets, or folders of one, that a job sees, by the directory each is mounted at."""
    return {
        "/mnt/disks/ops": settings["OPS_BUCKET"], "/mnt/disks/cdr": settings["CDR_STORAGE_PATH"][len("gs://"):].rstrip("/"),
        "/mnt/disks/imputed": settings["IMPUTED_BUCKET"], "/mnt/disks/panel": settings["PANEL_BUCKET"],
    }


def launcher_of(settings: dict) -> str:
    """The folder of the job's task script and logs in the ops bucket."""
    return f"svpgs/{settings['RUN_ID']}/launcher/{settings['BUDGET_SLOT']}"


def task_script(job: str, settings: dict) -> str:
    """run_step.sh behind the settings it reads, and the likelihood for ``expected``. The mounts let it key an input file by its object's generation
    (sv_pgs/finished.py) instead of a pass over its bytes, terabytes for the imputed and GATK-SV calls."""
    values = {
        **{name: settings[name] for name in TASK}, "QUERY_CAP_USD": settings["QUERY_CAP_USD"], "DISEASE_LIKELIHOOD": settings.get("DISEASE_LIKELIHOOD", ""), "UV_EXTRAS": GPU_EXTRAS if uses_gpus(job, settings) else "",
        "SVPGS_GCS_MOUNTS": json.dumps({folder: f"gs://{bucket}" for folder, bucket in mounts(settings).items()}),
    }
    return "".join(f"{name}={shlex.quote(value)}\n" for name, value in values.items()) + (HERE / "run_step.sh").read_text(encoding="utf-8")


def job_spec(job: str, settings: dict) -> dict:
    """The job as Batch takes it. Only the ops bucket can be written to; the job's VM has no external address."""
    folder, project, tasks = f"/mnt/disks/ops/{launcher_of(settings)}", f"projects/{settings['PROJECT_ID']}", int(settings["TASK_COUNT"])
    options = {"/mnt/disks/ops": ["--implicit-dirs"], "/mnt/disks/cdr": ["-o ro", "--implicit-dirs", f"--billing-project={settings['GOOGLE_PROJECT']}"]}
    policy = {
        "machineType": settings["MACHINE_TYPE"], "provisioningModel": settings["PROVISIONING_MODEL"],
        "disks": [{"deviceName": "run", "newDisk": {"type": settings["RUN_DISK_TYPE"], "sizeGb": int(settings["RUN_DISK_GB"])}}],
    }
    if uses_gpus(job, settings):
        policy["accelerators"] = [{"type": settings["GPU_TYPE"], "count": int(settings["GPU_COUNT"])}]
    return {
        "taskGroups": [{
            "taskCount": tasks, "parallelism": tasks, "taskCountPerNode": 1,
            "taskSpec": {
                "runnables": [{"script": {"text": f"bash {folder}/run_step.sh"}}],
                "maxRetryCount": int(settings["MAX_RETRIES"]), "maxRunDuration": f"{int(settings['MAX_RUN_HOURS']) * 3600}s",
                "lifecyclePolicies": [{"action": "RETRY_TASK", "actionCondition": {"exitCodes": RETRIED}}],
                "volumes": [
                    *({"gcs": {"remotePath": bucket}, "mountPath": path, "mountOptions": options.get(path, ["-o ro", "--implicit-dirs"])}
                      for path, bucket in mounts(settings).items()),
                    {"deviceName": "run", "mountPath": "/mnt/disks/run", "mountOptions": "rw,async"},
                ],
            },
        }],
        "allocationPolicy": {
            "instances": [{"policy": policy, **({"installGpuDrivers": True} if uses_gpus(job, settings) else {})}],
            "location": {"allowedLocations": [f"regions/{settings['REGION']}"]},
            "network": {"networkInterfaces": [{
                "network": f"{project}/global/networks/{settings['NETWORK']}",
                "subnetwork": f"{project}/regions/{settings['REGION']}/subnetworks/{settings['SUBNETWORK']}",
                "noExternalIpAddress": True,
            }]},
            "serviceAccount": {"email": settings["SERVICE_ACCOUNT"]},
        },
        "logsPolicy": {"destination": "PATH", "logsPath": f"{folder}/batch.log"},
    }


def part_of(settings: dict) -> set:
    """What a job makes of its run where others may make the rest at the same time: its arms, its first diseases in each arm, or its chromosomes
    by their places in the run config. Empty for a job that makes all there is to make."""
    if settings["TASK_COUNT"] != "1" and not settings["STORE_SHARDS"]:
        return set(range(int(settings["TASK_COUNT"])))
    if settings["FIT_FIRST"]:
        return {(arm, name) for arm in settings["FIT_ARMS"].split() or ARMS for name in settings["FIT_FIRST"].split()}
    return set(settings["FIT_ARMS"].split()) or set(map(int, settings["STORE_SHARDS"].split()))


def settings_in(bucket: str, run: str, slot: str) -> dict:
    """The settings at the head of a job's task script; empty where there is none."""
    script = Gcloud(bucket, False).read(f"{run}/launcher/{slot}/run_step.sh") or ""
    return {name: "".join(shlex.split(value)) for name, value in re.findall(r"^([A-Z_]+)=(.*)$", script.split("\n#", 1)[0], re.M)}


def refuse_a_second_job(settings: dict, jobs: list) -> None:
    """Raise where one of ``jobs`` still works on the run, unless both are of one source and each makes another part of the same step: two
    jobs that make the same part pay twice, and two of different code or config set each other's steps aside."""
    for job in jobs:
        run, slot = spend.run_of(job)
        if run != settings["RUN_ID"] or slot in ("-", settings["BUDGET_SLOT"]) or job.get("status", {}).get("state") in budget_guard.ENDED:
            continue
        theirs = settings_in(settings["OPS_BUCKET"], run, slot)
        if set(TASK) <= set(theirs) and theirs["STAGED_SOURCE"] == settings["STAGED_SOURCE"]:
            own, other = part_of(settings), part_of(theirs)
            if own and other and not own & other and set(map(type, own)) == set(map(type, other)):
                continue
        raise RoundError(f"the job {slot} of {run} has not ended: wait for it or delete it first. Only the run's other arm (FIT_ARMS), other diseases "
                         "(FIT_FIRST beside FIT_FIRST), or other chromosomes of its store (STORE_SHARDS), can be made beside it, from the same STAGED_SOURCE")


def named_in(config: dict) -> list:
    """The names of a run config's diseases and traits."""
    return [entry if isinstance(entry, str) else entry["name"] for key in ("diseases", "traits") for entry in config.get(key, ())]


NOT_NEEDED = ("run_directory", "marker_directory", "baseline_directory", "left_out_people")
"""The paths of a run config that its jobs write themselves, or do without where nothing is there."""
READ_FROM = {
    **dict.fromkeys(("strata_directory", "bubble_split", "genetic_map", "tandem_repeats", "gene_annotation"), "store"),
    "direct_sv": "direct_sv", "fit_variant_sites": "fit", "locus_panel": "effects",
}
"""The first step that reads the files of a key of the run config, for the keys that the first of all doesn't read. A job that ends before that step needs none of them."""
STRATA = ("{chromosome}.strata.tsv.gz", "{chromosome}.json", "_done/{chromosome}.json")
"""What the run config's strata_directory holds for each chromosome (all_of_us/sites.py)."""


def input_files(config: dict, last: str) -> list:
    """The path of every file that a job reads whose last step is ``last``, for each chromosome and batch of its run config. Every start reads the files of
    all its steps, also of the finished ones."""
    found = set()

    def look(value, batches=("",)) -> None:
        # The run disk holds what the job brings along, such as its source.
        if isinstance(value, str) and value.startswith("/") and not value.startswith("/mnt/disks/run/"):
            value = os.path.normpath(value)
            found.update(value.replace("{chromosome}", chromosome).replace("{batch}", str(batch)) for chromosome in config["chromosomes"] for batch in batches)
        elif isinstance(value, dict):
            for part in value.values():
                look(part, value.get("batches", batches))
        elif isinstance(value, list):
            for part in value:
                look(part, batches)

    for key, value in config.items():
        if key == "strata_directory" and value:
            value = [f"{value}/{name}" for name in STRATA]
        if key not in NOT_NEEDED and STEPS.index(READ_FROM.get(key, STEPS[0])) <= STEPS.index(last):
            look(value)
    return sorted(found)


def look_for_inputs(cloud: Gcloud, settings: dict, config: dict) -> None:
    """Raise where a file that the job reads is in none of the job's buckets: the job would find that out one file at a time, on a paid
    machine. A folder that can't be listed from here is only named, as the job's account may see it."""
    seen, missing, folders = mounts(settings), [], {}
    for path in input_files(config, "fit" if settings["FIT_FIRST"] else settings["THROUGH"]):
        mount = next((mount for mount in seen if path.startswith(f"{mount}/")), None)
        if mount is None:
            missing.append(f"{path} (the job sees only {', '.join(seen)})")
        else:
            url = f"gs://{seen[mount]}{path[len(mount):]}"
            folders.setdefault((url.rpartition("/")[0], settings["GOOGLE_PROJECT"] if mount == "/mnt/disks/cdr" else ""), []).append(url)

    def absent(folder: tuple) -> list:
        try:
            return sorted(set(folders[folder]) - cloud.names(*folder))
        except Unavailable as error:
            print(f"{folder[0]} couldn't be listed, so its {len(folders[folder])} files weren't looked for: {error}")
            return []

    with ThreadPoolExecutor(8) as pool:  # by hand: each listing is a gcloud of its own, and a whole genome has some fifty folders
        missing += [url for urls in pool.map(absent, folders) for url in urls]
    if missing:
        more = f"; and {len(missing) - 20} more" if len(missing) > 20 else ""
        raise RoundError(f"{len(missing)} files that this job reads are not where {settings['RUN_ID']}'s run config names them, so nothing is submitted: {'; '.join(missing[:20])}{more}")


def likelihood_of(cloud: Gcloud, run: str, config: dict) -> str:
    """The ``disease_likelihood`` that a run's config names. A run begun before it had to goes on with gaussian_working (``all_of_us.run.read_config``)."""
    if named := config.get("disease_likelihood"):
        return named
    if not cloud.matching(f"{run}/run/**/_*"):
        raise RoundError(f"{run}'s run config has to name disease_likelihood, bernoulli or gaussian_working. docs/biobank.md says what each means and for which "
                         "one the costs are known.")
    return "gaussian_working"


OF_DISEASES = "Fits of yes/no traits are still being repaired: with few cases, ridge regression found more in our tests."
"""What a run with diseases is told before it costs anything. Its report says the same (all_of_us.report). Goes away with the repair."""


def asks_the_database(config: dict) -> bool:
    """Whether a run's phenotypes come from the health records: those of its diseases, and of each measured trait that has no table of its own."""
    return bool(config.get("diseases")) or any(isinstance(entry, str) for entry in config.get("traits") or [])


def expected(settings: dict, jobs: list, config: dict) -> str:
    """What the run's jobs of its first diseases (FIT_FIRST) have cost, and the hours and dollars of this fit job if each of the others
    takes as much in each arm; empty where none is left. Only jobs with this one's DISEASE_LIKELIHOOD count."""
    likelihood = settings["DISEASE_LIKELIHOOD"]
    fitting = f" with disease_likelihood {likelihood}" if config.get("diseases") else ""
    fitted, hours, usd, now = set(), 0.0, 0.0, datetime.datetime.now(datetime.timezone.utc)
    for job in jobs:
        run, slot = spend.run_of(job)
        theirs = settings_in(settings["OPS_BUCKET"], run, slot) if run == settings["RUN_ID"] and slot != "-" else {}
        if theirs.get("FIT_FIRST") and theirs.get("DISEASE_LIKELIHOOD") == likelihood:
            if job.get("status", {}).get("state") == "SUCCEEDED":
                fitted |= {(name, arm) for name in theirs["FIT_FIRST"].split() for arm in theirs["FIT_ARMS"].split() or ARMS}
            hours, usd = hours + spend.job_hours(job, now)[0], usd + budget_guard.so_far(job)
    names = settings["FIT_FIRST"].split() or named_in(config)
    left = {(name, arm) for name in names for arm in settings["FIT_ARMS"].split() or ARMS} - fitted
    if not fitted:
        return (f"Expected bill: no hours measured at this size yet{fitting}. "
                + ("This job measures them." if settings["FIT_FIRST"] else "A job with FIT_FIRST measures them on one disease or trait."))
    if not left:
        return ""
    share = len(left) / len(fitted)
    return (f"{', '.join(sorted({name for name, _arm in fitted}))}: {hours:.1f} h and ${usd:.2f} so far in this run{fitting}. "
            f"At the same cost for each disease and arm, this job's {len({name for name, _arm in left})} others take {hours * share:.1f} h and ${usd * share:.2f} on such a machine. "
            f"Diseases differ, and many fitted together can take longer than one after another. An attempt ends after {settings['MAX_RUN_HOURS']} h, and a job submitted again goes on from the finished models.")


def agreed(settings: dict, most_usd: float, config: dict) -> bool:
    """Say what the job will keep and what it will run, and whether a person says yes to a fit being run again, where a finished or a
    begun one would be. A changed config or input also makes a step again, which only the job can see: it stops before a finished
    store or a fit, and submitted again with REFIT=1 the question is asked whatever this list says."""
    run, base, steps = settings["RUN_ID"], settings["BASE_RUN"], STEPS[: STEPS.index(settings["THROUGH"]) + 1]
    cloud = Gcloud(settings["OPS_BUCKET"], False)
    if unknown := sorted(set(settings["FIT_FIRST"].split()) - set(named_in(config))):
        raise RoundError(f"FIT_FIRST names {', '.join(unknown)}, none of the diseases and traits of {run}'s run config")
    held, why, lost = steps_of(cloud, run, base, settings["STAGED_SOURCE"] or run)
    shown = [name for name in why if name.rpartition("/")[2] in steps]
    for name in shown:
        print(f"  {name:<{max(map(len, shown))}}  " + (f"runs: {why[name]}" if why[name] else f"kept, finished in {held[name]}"))
    again = [name for name in why if why[name] and name in held]
    if "store" in again:
        raise RoundError(f"svpgs/{held['store']}/run/store is not kept ({why['store']}): the job would stop at it. Submit the source it was made by, or "
                         "a run without that store to convert it again.")
    if base and (left := left_in(cloud, base)):
        print(left)
    print(f"This job can cost at most ${most_usd:.2f}." + (f" It fits diseases with disease_likelihood {settings['DISEASE_LIKELIHOOD']}. {OF_DISEASES}" if "fit" in steps and config.get("diseases") else ""))
    if any(why[name] for name in shown if name == "phenotypes"):
        if asks_the_database(config):
            print(f"Its database queries come on top, at most ${settings['QUERY_CAP_USD']} (QUERY_CAP_USD) in each attempt that still lacks tables. all-of-us queries says beforehand what they cost, free of charge.")
        else:
            print("It asks the database nothing, so no queries come on top: every trait of the run has a table of your own.")
    # A step made again before the fit also ends the fit that read it, in a job that goes no further than that step.
    fits = [name for name in again if name.rpartition("/")[2] == "fit"] + lost
    if not settings["REFIT"] and not (fits and any(why[name] for name in shown if name in {*PREPARED, *fits})):
        return False
    question = f"A fit of {run} would have to be run again from the start, and every step after it."
    if lost:
        question = f"{run} has begun {', '.join(lost)} with {begun_with(cloud, run)}. Only that one can finish it. {question}"
    if not sys.stdin.isatty():
        raise RoundError(f"{question} Only a person at a terminal says yes to that; nothing is submitted.")
    print(question, flush=True)
    if input("Type yes to go on: ").strip() != "yes":
        raise RoundError("Nothing is submitted.")
    return True


def record(settings: dict) -> Path:
    """The submitted job in a file that round.py --follow takes in a round's place: its own settings, and what it and the jobs that go on from it can cost together."""
    name = f"svpgs-{settings['RUN_ID']}-{settings['BUDGET_SLOT']}"
    path = Path(os.environ.get("SVPGS_FOLLOW_STATE") or Path.home() / ".svpgs-follow") / "jobs" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    own = {key: settings[key] for key in JOB if key != "REFIT"}  # a job that goes on from this one sets nothing aside
    path.write_text(json.dumps({"round": name, "spend_cap_usd": float(settings["SPEND_CAP_USD"]), "max_resubmissions": 4, "job": own}, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    if sys.argv[1:] not in (["store"], ["fit"]):
        sys.exit("usage: submit.py store|fit, with its settings in the environment:\n" + "\n".join(f"  {name:<20}{meaning}" for name, (_form, _default, meaning) in SETTINGS.items()))
    job = sys.argv[1]
    try:
        settings = settings_of(job, os.environ)
        spec = job_spec(job, settings)
        own = settings["RUN_ID"] if settings["OWN_CAP"] else ""
        budget_guard.read(own)  # a ledger that cannot be read is named before a person is asked anything
        refuse_a_second_job(settings, jobs := budget_guard.jobs())
        print(f"{job} job {settings['BUDGET_SLOT']} of {settings['RUN_ID']}, through {settings['THROUGH']}: {settings['TASK_COUNT']} task(s), "
              f"at most {int(settings['MAX_RETRIES']) + 1} attempts of {settings['MAX_RUN_HOURS']} hours")
        cloud, run = Gcloud(settings["OPS_BUCKET"], False), settings["RUN_ID"]
        staged = cloud.read(f"{run}/run_config.json")
        if staged is None:
            raise RoundError(f"{cloud.url(run)}/run_config.json is not there. stage.sh sends it last, so {run} isn't staged, or not to the end: run stage.sh again")
        config = json.loads(staged)
        look_for_inputs(cloud, settings, config)
        settings["DISEASE_LIKELIHOOD"] = likelihood_of(cloud, run, config)
        if job == "fit" and (bill := expected(settings, jobs, config)):
            print(bill)
        settings["REFIT"] = "1" if agreed(settings, budget_guard.most(spec), config) else ""
        name = f"svpgs-{settings['RUN_ID']}-{settings['BUDGET_SLOT']}"
        settings["SPEND_ROUND"] = settings["SPEND_ROUND"] or name
        settings["SPEND_CAP_USD"] = settings["SPEND_CAP_USD"] or f"{math.ceil(100 * budget_guard.most(spec)) / 100:.2f}"
        with tempfile.TemporaryDirectory() as folder:
            script, described = Path(folder) / "run_step.sh", Path(folder) / "job.json"
            script.write_text(task_script(job, settings), encoding="utf-8")
            described.write_text(json.dumps(spec), encoding="utf-8")
            budget_guard.submit(name, described, (str(script), f"gs://{settings['OPS_BUCKET']}/{launcher_of(settings)}/run_step.sh"), settings["SPEND_ROUND"], float(settings["SPEND_CAP_USD"]), own)
        print(f"To have it go on by itself when its machines are taken away: {HERE / 'follow.sh'} start {record(settings)}")
    except (RoundError, budget_guard.BudgetError, budget_guard.GcloudError) as error:
        sys.exit(f"submit: {error}")


if __name__ == "__main__":
    main()
