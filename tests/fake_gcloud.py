"""A gcloud over the local folder $FAKE_CLOUD, for the launcher's tests: gcs/ holds each bucket's objects as files, jobs/NAME a
Batch job's record (or its state alone, of a job that ran an hour) and jobs/NAME.tasks its tasks'. calls.log lists every command and
submitted.jsonl every job submitted. FAKE_NO_LOGIN holds words of the commands whose login fails, FAKE_SUBMIT how a submission
fails, and FAKE_GCLOUD_TWICE sends each write twice."""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path


def install(folder: Path) -> None:
    """``gcloud`` in ``folder``, for PATH."""
    (folder / "gcloud").write_text(f"#!{sys.executable}\nimport runpy\nrunpy.run_path({str(Path(__file__).resolve())!r}, run_name='__main__')\n")
    (folder / "gcloud").chmod(0o755)


def stored(root: Path, url: str) -> Path:
    """The file that holds the object ``url``."""
    return root / "gcs" / url.removeprefix("gs://")


def put(root: Path, url: str, text: str) -> None:
    stored(root, url).parent.mkdir(parents=True, exist_ok=True)
    stored(root, url).write_text(text)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _job(path: Path) -> dict:
    text = path.read_text().strip()
    return json.loads(text) if text.startswith("{") else {
        "status": {"state": text, "runDuration": "3600s"}, "createTime": _now(), "taskGroups": [{"taskCount": "1"}],
        "allocationPolicy": {"instances": [{"policy": {"machineType": "a2-highgpu-1g", "provisioningModel": "SPOT"}}]},
    }


def _files(path: Path) -> list[Path]:
    return sorted(item for item in path.rglob("*") if item.is_file()) if path.is_dir() else []


def _storage(root: Path, args: list[str], option: dict[str, str]) -> None:
    named = [value for value in args[2:] if not value.startswith("-")]

    def local(value: str) -> Path:
        return stored(root, value) if value.startswith("gs://") else Path(value)

    def show(path: Path) -> str:
        return "gs://" + path.relative_to(root / "gcs").as_posix()

    # Each object's generation, as Cloud Storage keeps it: one written outside this gcloud is at generation 1.
    generations = root / "generations.json"
    known = json.loads(generations.read_text()) if generations.is_file() else {}

    def generation(path: Path) -> int:
        return known.get(str(path), 1) if path.is_file() else 0

    if args[1] == "cat":
        paths = [local(value) for value in named if value.startswith("gs://")]
        if not all(path.is_file() for path in paths):
            _fail(args, "The following URLs matched no objects or files")
        first, last = map(int, args[args.index("-r") + 1].split("-")) if "-r" in args else (0, None)
        for path in paths:
            sys.stdout.buffer.write(path.read_bytes()[first:None if last is None else last + 1])
    elif args[1:3] == ["objects", "describe"]:
        path = local(args[3])
        if not path.is_file():
            _fail(args, f"{args[3]} not found: 404.")
        print(json.dumps({"name": args[3], "generation": str(generation(path)), "size": path.stat().st_size}))
    elif args[1] == "ls":
        url, path = args[-1], local(args[-1])
        if "-l" in args:
            listed = _files(path) if url.endswith("/") and "-r" in args else [path] if path.is_file() else []
            shown = [f"{item.stat().st_size:>10}  {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(item.stat().st_mtime))}  {show(item)}" for item in listed]
        elif "*" in url:
            shown = [show(item) for item in sorted((root / "gcs").glob(url.removeprefix("gs://"))) if item.is_file()]
        else:
            shown = [show(item) + ("/" if item.is_dir() else "") for item in sorted(path.iterdir())] if path.is_dir() else []
        if not shown:
            _fail(args, "One or more URLs matched no objects.")
        print("\n".join([*shown, *([f"TOTAL: {len(shown)} objects"] if "-l" in args else [])]))
    elif args[1] == "cp" and "-r" in args:
        # A directory into a destination ending in "/" lands under its own name, as gcloud storage cp -r does.
        source, target = named
        assert target.endswith("/") and _files(local(source)), args
        shutil.copytree(local(source), local(target.rstrip("/")) / local(source).name, dirs_exist_ok=True)
    elif args[1] == "cp":
        source, target = map(local, named)
        if not source.is_file():
            _fail(args, "The following URLs matched no objects or files")
        # Sent twice: the write arrived, was sent again, and the second is refused.
        for _ in range(2 if os.environ.get("FAKE_GCLOUD_TWICE") else 1):
            if int(option.get("--if-generation-match", generation(target))) != generation(target):
                _fail(args, "HTTPError 412: At least one of the pre-conditions you specified did not hold.")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            known[str(target)] = max(known.values(), default=1) + 1
            generations.write_text(json.dumps(known))
    else:
        sys.exit(f"unexpected gcloud {args}")


def _batch(root: Path, args: list[str], option: dict[str, str]) -> None:
    jobs = root / "jobs"
    if args[1:3] == ["jobs", "describe"]:
        if not (jobs / args[3]).is_file():
            _fail(args, f"Could not fetch resource: Resource 'jobs/{args[3]}' was not found.")
        job = _job(jobs / args[3])
        print(json.dumps(job) if "--format=json" in args else job["status"]["state"])
    elif args[1:3] == ["jobs", "list"]:
        # A job that a test wrote without its name is one it only describes.
        listed = [_job(path) for path in _files(jobs) if path.suffix != ".tasks"]
        print(json.dumps([job for job in listed if "name" in job]))
    elif args[1:3] == ["tasks", "list"]:
        tasks = jobs / f"{option['--job']}.tasks"
        print(tasks.read_text() if tasks.is_file() else "[]")
    elif args[1:3] == ["jobs", "submit"]:
        fault = os.environ.get("FAKE_SUBMIT")
        if fault == "dies":
            os.kill(os.getppid(), signal.SIGKILL)
            sys.exit(1)
        if fault == "refused":
            _fail(args, "PERMISSION_DENIED")
        spec = json.loads(Path(option["--config"]).read_text())
        jobs.mkdir(exist_ok=True)
        (jobs / args[3]).write_text(json.dumps({**spec, "name": f"projects/p/locations/r/jobs/{args[3]}", "createTime": _now(), "status": {"state": "QUEUED"}}))
        with (root / "submitted.jsonl").open("a") as output:
            output.write(json.dumps(spec) + "\n")
        if fault == "unanswered":
            _fail(args, "DEADLINE_EXCEEDED")
    else:
        sys.exit(f"unexpected gcloud {args}")


def _fail(args: list[str], what: str) -> None:
    sys.exit(f"ERROR: (gcloud.{'.'.join(args[:2])}) {what}")


if __name__ == "__main__":
    folder, arguments = Path(os.environ["FAKE_CLOUD"]), sys.argv[1:]
    # One command at a time, as each is atomic.
    with (folder / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (folder / "calls.log").open("a") as log:
            log.write(" ".join(arguments) + "\n")
        if os.environ.get("FAKE_NO_LOGIN") and os.environ["FAKE_NO_LOGIN"] in " ".join(arguments):
            sys.exit("ERROR: (gcloud) There was a problem refreshing your current auth tokens: ('Failed to retrieve http://metadata.google.internal/token from the Google Compute Engine metadata service. Status: 404 Response: Not Found')")
        options = dict(value.split("=", 1) for value in arguments if value.startswith("--") and "=" in value)
        {"storage": _storage, "batch": _batch}[arguments[0]](folder, arguments, options)
