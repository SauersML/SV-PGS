"""The study's runs in the ops bucket and its jobs in Batch, read and changed through gcloud, and which of a run's finished steps a
commit keeps. A step is kept where a mirror holds it finished by the version that the commit's source writes
(all_of_us.run.STEP_VERSIONS) and every step it reads is kept too. A changed config or input also makes a step again, which only the
job can see (all_of_us.pipeline._stop_before_repeating).

Standard library only, Python 3.8 or later (the workspace app's)."""
from __future__ import annotations

import ast
import json
import re
import subprocess
import tempfile
from pathlib import Path

try:
    from launcher.workspace import budget_guard, spend
except ImportError:  # run as a script, from its own directory
    import budget_guard
    import spend

ARMS = ("snv_indel", "with_sv")
"""all_of_us.config.ARMS."""
UPSTREAM = {
    "samples": (), "store": (), "phenotypes": (), "cohort": ("samples", "phenotypes"), "measurement": ("samples", "cohort", "store"),
    "direct_sv": ("samples", "cohort", "store", "measurement"), "fit": ("cohort", "measurement", "direct_sv"), "score": ("cohort", "fit"),
    "report": ("cohort", "score"), "effects": ("cohort", "fit", "score"), "export": ("report", "effects"),
}
"""The pipeline's steps in order, each with the steps whose keys its key holds (all_of_us.pipeline._STEPS; tests/test_round.py
checks they agree)."""
STEPS = tuple(UPSTREAM)
PREPARED = STEPS[: STEPS.index("fit")]
REGIONS = "regions"
"""A run's regional fits under run/ (all_of_us.config.REGIONS_DIRECTORY), each with its own restart units and partials."""
COMPLETE = "_COMPLETE.json"
BASES = ".bases"
"""In a run's mirror, an empty object .bases/<bucket>/<prefix> for each base mirror it reads (all_of_us.mirror.BASES)."""
COMMAND_SECONDS = 600
"""The longest one gcloud command may take; a read cut there is Unavailable, and the pass is tried again."""


class RoundError(ValueError):
    """A spec, a check or a cloud state that stops the round before anything is submitted."""


class Unavailable(RoundError):
    """A read of the cloud that failed, not one that found nothing: nothing is decided on it, and a follower's next pass
    reads again."""


class Contended(RoundError):
    """An object that changed since it was read, so it was not written: another follower acted first."""


class Gcloud:
    """The workspace's gcloud, the launcher's way to its runs and jobs. Reads in any mode; a change (a copy, a write, a
    submission) only with --execute."""

    def __init__(self, bucket: str, execute: bool) -> None:
        self.bucket, self.execute = bucket, execute

    def url(self, path: str) -> str:
        return f"gs://{self.bucket}/svpgs/{path}"

    def _run(self, arguments: list, change: bool = False) -> subprocess.CompletedProcess:
        if change and not self.execute:
            raise RuntimeError("a change to the cloud outside --execute")
        try:
            done = subprocess.run(["gcloud", *arguments], capture_output=True, text=True, check=False, timeout=COMMAND_SECONDS)
        except subprocess.TimeoutExpired:
            raise (RoundError if change else Unavailable)(f"gcloud {' '.join(arguments[:3])} did not finish in {COMMAND_SECONDS} s") from None
        if change and done.returncode != 0:
            if budget_guard.PRECONDITION.search(done.stderr):
                raise Contended(f"gcloud {' '.join(arguments[:2])}: the object changed since it was read")
            raise RoundError(f"gcloud {' '.join(arguments[:2])} failed: {done.stderr.strip()[-500:]}")
        return done

    def _read(self, arguments: list):
        """A read's output, or None where what it reads is absent; Unavailable where it failed otherwise."""
        done = self._run(arguments)
        if done.returncode == 0:
            return done.stdout
        if budget_guard.ABSENT.search(done.stderr):
            return None
        raise Unavailable(f"gcloud {' '.join(arguments[:3])} failed: {done.stderr.strip()[-300:]}")

    def read(self, *paths: str):
        """The objects' text, one after the other as named, or None where one is absent."""
        return self._read(["storage", "cat", *map(self.url, paths)])

    def _json(self, arguments: list):
        """A read's JSON, or None where what it reads is absent."""
        shown = self._read([*arguments, "--format=json"])
        try:
            return None if shown is None else json.loads(shown)
        except ValueError:
            raise Unavailable(f"gcloud {' '.join(arguments[:4])}: not JSON") from None

    def number(self, path: str, field: str) -> int:
        """An object's ``field`` (its size or its generation), or 0 where there is no object."""
        shown = self._json(["storage", "objects", "describe", self.url(path)])
        return int(shown[field]) if shown else 0

    def listing(self, path: str) -> dict:
        """Every object under the directory ``path``: by its name relative to it, its size and when it was written
        (seconds since the epoch)."""
        root = self.url(path.rstrip("/") + "/")
        lines = (self._read(["storage", "ls", "-l", "-r", root]) or "").splitlines()
        rows = [re.fullmatch(r"\s*(\d+)\s+(\S+)\s+" + re.escape(root) + "(.*[^/])", line) for line in lines]
        return {row[3]: (int(row[1]), spend.moment(row[2]).timestamp()) for row in rows if row}

    def sizes(self, path: str) -> dict:
        return {name: size for name, (size, _written) in self.listing(path).items()}

    def names(self, folder: str, payer: str = "") -> set:
        """The URL of every object directly under ``folder``, a gs:// URL of any bucket, for ``payer`` where the bucket has its readers pay."""
        paid = [f"--billing-project={payer}"] if payer else []
        return {line.strip() for line in (self._read(["storage", "ls", *paid, folder.rstrip("/") + "/"]) or "").splitlines()}

    def children(self, path: str) -> set:
        """The names directly under the directory ``path`` (one listing, not recursive)."""
        root = self.url(path.rstrip("/") + "/") if path else self.url("")
        lines = (self._read(["storage", "ls", root]) or "").splitlines()
        return {line[len(root):].strip("/") for line in lines if line.startswith(root) and line[len(root):].strip("/")}

    def matching(self, pattern: str) -> list:
        """The path under svpgs/ of every object that ``pattern`` names (a * is any one name), from one listing."""
        root = self.url("")
        return [line[len(root):].strip() for line in (self._read(["storage", "ls", self.url(pattern)]) or "").splitlines() if line.startswith(root)]

    def completed(self, run: str, within: str = "") -> set:
        """The steps a run's mirror holds completed, by their directory under its run/: its own, or those ``within`` its
        regions (REGIONS/*/)."""
        return {path[len(f"{run}/run/"):-len(f"/{COMPLETE}")] for path in self.matching(f"{run}/run/{within}*/{COMPLETE}")}

    def copy(self, source: str, target: str) -> None:
        """One object, server-side."""
        self._run(["storage", "cp", self.url(source), self.url(target)], change=True)

    def upload(self, local: Path, parent: str) -> None:
        """A local directory into the directory ``parent``, under its own name."""
        self._run(["storage", "cp", "-r", str(local), self.url(parent) + "/"], change=True)

    def write(self, target: str, text: str, generation=None) -> None:
        """An object's text; where ``generation`` is given, only over that generation of it (0: where there is none),
        else Contended, unless the object holds ``text``: gcloud sent the write twice, and its second was refused."""
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "object"
            path.write_text(text, encoding="utf-8")
            match = [] if generation is None else [f"--if-generation-match={int(generation)}"]
            try:
                self._run(["storage", "cp", str(path), self.url(target), *match], change=True)
            except Contended:
                if self.read(target) != text:
                    raise

    def job(self, name: str, project: str, region: str):
        """A job's record (gcloud batch jobs describe), or None where there is no such job."""
        return self._json(["batch", "jobs", "describe", name, f"--project={project}", f"--location={region}"])

    def exits(self, name: str, project: str, region: str) -> list:
        """Each task's exit codes, attempt by attempt (its status events'), or [] where the job has no tasks."""
        return [[event["taskExecution"]["exitCode"] for event in task.get("status", {}).get("statusEvents", [])
                 if isinstance(event.get("taskExecution", {}).get("exitCode"), int)] for task in self.tasks(name, project, region)]

    def tasks(self, name: str, project: str, region: str) -> list:
        """A job's tasks as Batch lists them."""
        return self._json(["batch", "tasks", "list", f"--job={name}", f"--project={project}", f"--location={region}"]) or []

    def reserved(self, run: str = "") -> dict:
        """The jobs of the study's ledger, or of ``run``'s own, by name (budget_guard.py)."""
        ledger = budget_guard.ledger_of(run)
        text = self.read(ledger)
        if text is None:
            raise Unavailable(f"there is no ledger at {self.url(ledger)} (budget_guard.py)")
        return json.loads(text)["jobs"]


def holders(cloud: Gcloud, base: str, steps: list) -> tuple:
    """For each of ``steps``, the run whose mirror holds it completed: ``base``'s own, or a base it names (BASES), and
    those the bases name in turn, as a job reads them (all_of_us.mirror.bases_of). And the bases named in another
    bucket, which this does not follow."""
    held, elsewhere, seen, pending = {}, [], set(), [base]
    while pending and len(held) < len(steps):
        run = pending.pop(0)
        if run in seen:
            continue
        seen.add(run)
        complete = cloud.completed(run)
        for step in steps:
            if step not in held and step in complete:
                held[step] = run
        for name in sorted(cloud.listing(f"{run}/run/{BASES}")):
            named = re.fullmatch(r"([^/]+)/svpgs/([a-z][a-z0-9-]{0,25})/run", name)
            if named and named.group(1) == cloud.bucket:
                pending.append(named.group(2))
            else:
                elsewhere.append(name)
    return held, elsewhere


def step_versions(source: str) -> dict:
    """The version of what each step writes, from the text of all_of_us/run.py (its STEP_VERSIONS)."""
    return ast.literal_eval(re.search(r"^STEP_VERSIONS = (\{.*?^\})", source, re.M | re.S)[1])


def reusable(complete: set, same: dict, steps: tuple = PREPARED) -> tuple:
    """Which of ``steps`` a run keeps, and why its job makes each other one: a step's key holds its version and its
    upstream steps' keys, so it is kept only where it is finished, its version is the commit's (``same``, by
    ``same_versions``) and every step it reads is kept too."""
    taken, made = [], {}
    for step in steps:
        blocked = [up for up in UPSTREAM[step] if up not in taken]
        if step not in complete:
            made[step] = "not finished"
        elif not same[step]:
            made[step] = "finished by another version of the code" if same[step] is False else "finished, but its record names no version"
            if step == "store" and same[step] is None:
                made[step] += "; restamp_steps.py, kept outside this repository, checks such a store and gives it today's"
        elif blocked:
            made[step] = f"reads {', '.join(blocked)}, made again"
        else:
            taken.append(step)
    return taken, made


def records(cloud: Gcloud, held: dict) -> dict:
    """The record (_COMPLETE.json) of each step of ``held``, from the mirror of the run that holds it, all in one read."""
    text = cloud.read(*(f"{run}/run/{step}/{COMPLETE}" for step, run in held.items())) if held else ""
    found, decoder = [], json.JSONDecoder()
    while text:
        record, end = decoder.raw_decode(text)
        found.append(record)
        text = text[end:].lstrip()
    if len(found) != len(held):
        raise Unavailable(f"{len(found)} of the {len(held)} records of {', '.join(held)} were read")
    return dict(zip(held, found))


def same_versions(step: str, record: dict, wanted: dict, config: dict) -> bool | None:
    """Whether a finished step's ``record`` names the versions a commit writes (``wanted``, its ``step_versions``) of what the
    run's ``config`` lists; None for a record that names none."""
    traits = config.get("traits") or []
    # A trait is a name, or an entry with a table of the user's own.
    listed = {**config, "traits": [name for name in traits if isinstance(name, str)], "trait_tables": [entry for entry in traits if not isinstance(entry, str)]}
    names = [name for name in wanted if name == step or (name.startswith(f"{step} of ") and listed.get(name.rpartition(" ")[2]))]
    return record["versions"] == {name: wanted[name] for name in names} if record.get("versions") else None


def unreleased(config: dict) -> str:
    """Why no job may make a run's phenotypes yet, empty where one may: for some of the measured traits that the package defines, making their
    values from the raw measurements doesn't end. Goes away with the version of "phenotypes of traits" that mends it."""
    named = [entry for entry in config.get("traits") or [] if isinstance(entry, str)]
    if not named:
        return ""
    return f"{', '.join(named)}: values from raw measurements aren't released yet. Give a table of your own, as {{name, table}} in traits (docs/biobank.md)"


def unfinished_fits(cloud: Gcloud, run: str, within: str = "") -> set:
    """The fits that a run's mirror holds begun and not finished: "fit", or each one ``within`` its regions (REGIONS/*/). Before
    16 December 2026 a fit was begun in fit.partial."""
    begun = {path[len(f"{run}/run/"):-len("/_KEY")] for path in cloud.matching(f"{run}/run/{within}fit*/_KEY")}
    return {name.replace("fit.partial", "fit") for name in begun if name.endswith(("fit", "fit.partial"))} - cloud.completed(run, within)


def begun_with(cloud: Gcloud, run: str) -> str:
    """The source that a run was begun with, in words: a round's record names its commit, and stage.sh records none."""
    staging = (cloud.read(f"{run}/STAGED_SOURCE") or "").strip()
    record = cloud.read(f"{staging}/round.json") if staging else None
    return f"commit {json.loads(record)['spec']['source_commit']}" if record else "the commit that stage.sh staged then, which the bucket does not name"


def left_in(cloud: Gcloud, base: str) -> str:
    """What a person is told before a new run is started from ``base``, whose own fit is not finished."""
    if not unfinished_fits(cloud, base):
        return ""
    return f"The fit begun in {base} is not finished there, and a run based on it fits anew. Only {begun_with(cloud, base)} can go on with that one."


def steps_of(cloud, run: str, base: str, source: str) -> tuple:
    """Each finished step's holder; for each step in order why the job runs it, or None where it is kept; and the begun fits that it
    would start again, since a finished step they were made from is made again. With fit_regions in the run's config the fit and the
    steps after it are each region's own, as regions/<region>/<step>."""
    text = cloud.read(f"{source}/source/all_of_us/run.py")
    if text is None:
        raise RoundError(f"svpgs/{source}/source is not staged")
    wanted, config = step_versions(text), json.loads(cloud.read(f"{run}/run_config.json") or "{}")
    regions = [f"{REGIONS}/{region['name']}/" for region in config.get("fit_regions") or ()]
    within = f"{REGIONS}/*/" if regions else ""
    held = {}
    for named in filter(None, (base, run)):
        held.update(holders(cloud, named, PREPARED)[0])
    held.update(dict.fromkeys(cloud.completed(run, within), run))
    finished_as = records(cloud, held)
    same = {name: same_versions(name.rpartition("/")[2], record, wanted, config) for name, record in finished_as.items()}
    begun, lost, why = unfinished_fits(cloud, run, within), [], {}
    for region in regions or [""]:
        names = {step: step if step in PREPARED else region + step for step in STEPS}
        finished = {step: same[name] for step, name in names.items() if name in held}
        _kept, made = reusable(set(finished), finished, STEPS)
        if names["fit"] in begun:
            again = any(step in made and step in held for step in PREPARED)
            lost += [names["fit"]] if again else []
            made["fit"] += "; begun, and would start again" if again else "; goes on from what it has saved, or stops if that is of another version, config or input"
        why.update({name: made.get(step) for step, name in names.items()})
    return held, why, lost
