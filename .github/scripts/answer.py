#!/usr/bin/env python3
"""Answers questions about commits of this repository, one after another, on a runner that keeps its environment and its compiled kernels.

A question is the ref refs/ask/questions/NAME, which only somebody who may push here can write: a commit with the files ``question.sh``, ``sha`` (the
commit it asks about), ``minutes`` (its time limit) and ``order`` (0: the check of main, 1: main is broken, 2: the rest). Its answer is the ref refs/ask/answers/NAME:
``state.json``, ``log``, and what the question left in $OUT. While a question is being answered its answer says "started", so a second runner takes another
one. Nearly all questions take less than ``FIRST`` seconds, whatever their limit says. So one that isn't done by then while others wait is ended, its answer
says "long", and it is asked again, with its whole limit, when no question waits that hasn't had its first turn. One with a file ``long`` is known to take
more, so it goes there at once. The runners ``LASTING`` take these before all new ones and end nothing early, so they always get on. The runner ``QUICK`` takes
one only if its limit is ``SHORT`` minutes or less, so a short one never waits there for a long one. Refs outside refs/heads and refs/tags start no workflow,
and no clone fetches them. Whoever asked deletes the answer once it is read; what nobody fetched goes after two days.

Each question finds exactly its commit's files and the packages of its uv.lock, an empty home and an empty $TMPDIR. Only compiled kernels stay, which are
found by what they are made of. It runs as the user QUESTIONS_AS, who may not use sudo and can't look into this process: the token, which comes in on
standard input, stays with the git that talks to refs/ask. It is offline for uv, so it installs nothing but what is here already. ``PRELUDE`` has the
commands it gets on top. While none waits, the runner fits the smallest studies at the newest main, so that its kernels are there, and drops that when a
question comes. Between two questions it goes on as the version of this program that main has by then. It is given back after 20 minutes without a question, before five hours are over, or when its disk is nearly full.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

IDLE, LONGEST, MINUTES, ROOM = 20 * 60, 4.6 * 3600, 15, 6e9
FIRST, LASTING, QUICK, SHORT = 180, ("1", "4"), "2", 10
START, RUN, MACHINE = float(os.environ.get("ANSWERS_SINCE") or time.time()), os.environ.get("GITHUB_RUN_ID", "0"), os.environ.get("MACHINE", "")
ORIGIN = os.environ.get("ORIGIN") or f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"
TEMP = os.environ["RUNNER_TEMP"]
MAIL, PROGRAM = f"{TEMP}/mail.git", f"{TEMP}/program.git"  # questions and answers have a repository of their own here, and so has this program
TOKEN = sys.stdin.readline().strip()
AS = os.environ.get("QUESTIONS_AS", "")
KEPT = ("PATH", "LANG", "CI", "UV_PYTHON", "UV_PYTHON_PREFERENCE", "UV_PYTHON_INSTALL_DIR", "UV_PROJECT_ENVIRONMENT", "UV_CACHE_DIR",
        "NUMBA_CACHE_DIR", "NUMBA_CPU_NAME", "NUMBA_CPU_FEATURES", "OPENBLAS_NUM_THREADS")
"""All that a question sees of this process's environment."""
WRITER = {f"GIT_{who}_{what}": value for who in ("AUTHOR", "COMMITTER") for what, value in (("NAME", "answers"), ("EMAIL", "answers@users.noreply.github.com"))}
if TOKEN:
    WRITER |= {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": f"url.https://x-access-token:{TOKEN}@github.com/.insteadOf", "GIT_CONFIG_VALUE_0": "https://github.com/"}

PRELUDE = r"""# tests FILE...: pytest on four processes; of whole files the fast tests only, a single test (FILE::NAME) also if it is marked slow
tests() {
  case " $* " in *::*|*" -m "*) ;; *) set -- -m "not slow" "$@";; esac
  OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-2} python -m pytest -rfEsx --durations=10 -n 4 --dist worksteal "$@"
}
# study ARGS...: python with what the simulated studies need besides the locked packages
study() { uv run -q --with msprime==1.3.4 --with numpy==1.26.4 python "$@"; }
# git fetch: the commit itself, without the history before it
git() { if [ "$1" = fetch ]; then shift; command git fetch --depth=1 "$@"; else command git "$@"; fi; }
# files_of COMMIT: a folder with that commit's files and nothing else, to compare two commits; COMMIT has all its 40 digits
files_of() {
  local to=$TMPDIR/files-$1
  [ -d "$to" ] || { git fetch -q origin "$1" && mkdir "$to" && git archive "$1" | tar -x -C "$to"; } || return
  echo "$to"
}
"""
AHEAD = r"""python -m pytest -q -x tests/test_smallest_fits.py
study -c 'from pathlib import Path; from benchmarks import compare; compare.warm({"main": str(Path.cwd())}, 150)'
"""
CLEAN = """import os, shutil, sys
left = [path for path in sys.stdin.read().split("\\0") if path]
left += [entry.path for folder in sys.argv[1:] for entry in os.scandir(folder) if entry.stat(follow_symlinks=False).st_uid == os.getuid()]
for path in left:
    shutil.rmtree(path) if os.path.isdir(path) and not os.path.islink(path) else os.unlink(path)
"""


def asker(*command: str, **more: str) -> list[str]:
    """``command`` as the user that questions run as, with a small environment. Where memory runs out, its processes go first and this one stays."""
    seen = {"HOME": os.path.expanduser(f"~{AS}")} | {name: os.environ[name] for name in KEPT if name in os.environ} | more
    return [*(["sudo", "-n", "-H", "-u", AS, "choom", "-n", "800", "--"] if AS else []), "env", "-i", *(f"{name}={value}" for name, value in seen.items()), *command]


def asked(*command: str, given: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(asker(*command), input=given, capture_output=True, text=True)


def mail(*arguments: str, of: str = MAIL) -> subprocess.CompletedProcess:
    done = subprocess.run(["git", "-C", of, *arguments], capture_output=True, text=True, env=os.environ | WRITER)
    if TOKEN:
        done.stderr = done.stderr.replace(TOKEN, "TOKEN")
    return done


def commit(folder: str, before: str = "") -> str:
    """The folder's files as a commit that follows what the answer's ref held before."""
    index = {"GIT_INDEX_FILE": f"{TEMP}/mail.index", "GIT_WORK_TREE": folder}
    if os.path.exists(index["GIT_INDEX_FILE"]):
        os.unlink(index["GIT_INDEX_FILE"])
    for arguments in (["add", "-A", "-f", "."], ["write-tree"]):
        done = subprocess.run(["git", "--git-dir", MAIL, *arguments], cwd=folder, env=os.environ | WRITER | index, capture_output=True, text=True, check=True)
    return mail("commit-tree", done.stdout.strip(), "-m", "answer", *(["-p", before] if before else [])).stdout.strip()


def state(name: str, **facts: object) -> str:
    """A new folder for the answer that holds only what is known by now."""
    folder = f"{TEMP}/answer"
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    with open(f"{folder}/state.json", "w") as file:
        json.dump({"name": name, "run": RUN, "time": int(time.time()), **facts}, file)
    return folder


def look() -> list[tuple[str, str, str, bool]]:
    """The questions that nobody is answering: name, commit, the answer to replace, and whether it had its first turn. A short one goes before a long one that was asked just before it."""
    # The answers first: a question that is answered between the two looks is gone in the second. The other way round it looked open, was done again, and its answer got lost.
    taken = {ref.removeprefix("refs/ask/answers/"): oid for oid, ref in map(str.split, mail("ls-remote", ORIGIN, "refs/ask/answers/*").stdout.splitlines())}
    done = mail("fetch", "-q", "--prune", "--no-tags", ORIGIN, "+refs/ask/questions/*:refs/ask/questions/*")
    if done.returncode:
        print("fetch:", done.stderr.strip(), flush=True)
        return []
    found = []
    for line in mail("for-each-ref", "--format=%(objectname) %(refname) %(creatordate:unix)", "refs/ask/questions").stdout.splitlines():
        oid, ref, when = line.split()
        name = ref.removeprefix("refs/ask/questions/")
        order, minutes, known = (mail("show", f"{oid}:{file}").stdout.strip() for file in ("order", "minutes", "long"))
        long = bool(known)
        if old := taken.get(name, ""):  # someone is at it, unless that runner has died
            mail("fetch", "-q", "--no-tags", ORIGIN, old)
            try:
                said = json.loads(mail("show", f"{old}:state.json").stdout)
                if said["state"] == "started" and time.time() < said["time"] + 60 * said["minutes"] + 600:
                    continue
                long = long or said["state"] == "long"
            except (ValueError, KeyError):  # it couldn't be read just now
                continue
        if long and MACHINE == QUICK and int(minutes) > SHORT:
            continue
        found.append((order, long != (MACHINE in LASTING), int(when) + 60 * int(minutes), name, oid, old, long))
    return [entry[3:] for entry in sorted(found)]


def sweep() -> None:
    """Deletes the answers that nobody fetched for two days."""
    for line in mail("ls-remote", ORIGIN, "refs/ask/answers/*").stdout.splitlines():
        oid, ref = line.split()
        mail("fetch", "-q", "--no-tags", "--filter=blob:none", ORIGIN, oid)
        when = mail("show", "-s", "--format=%ct", oid).stdout.strip()
        if when.isdigit() and time.time() - int(when) > 2 * 86400:
            mail("push", "-q", f"--force-with-lease={ref}:{oid}", ORIGIN, f":{ref}")


def own(folder: str, user: str) -> None:
    """Hands a folder to the user that questions run as, or back."""
    if AS:
        subprocess.run(["sudo", "-n", "chown", "-R", user or str(os.getuid()), folder], check=True)


def ready(sha: str) -> str:
    """Makes the working directory the commit ``sha`` with its packages, and nothing of the last question. Returns what went wrong."""
    if not re.fullmatch("[0-9a-f]{40}", sha):
        return "not a full commit number"
    if asked("git", "cat-file", "-e", f"{sha}^{{commit}}").returncode and (done := asked("git", "fetch", "-q", "--depth=1", ORIGIN, sha)).returncode:
        return done.stderr
    if (done := asked("git", "checkout", "-q", "--force", "--detach", sha)).returncode:
        return done.stderr
    left = asked("git", "ls-files", "-z", "--others", "--directory").stdout
    if (done := asked("python3", "-I", "-c", CLEAN, *(["/tmp", "/var/tmp", "/dev/shm"] if AS else []), given=left)).returncode:
        return done.stderr
    return done.stderr if (done := asked("uv", "sync", "-q", "--locked")).returncode else ""


def end(process: subprocess.Popen, grace: float) -> None:
    """Ends the process and whatever else the questions' user still runs."""
    for name, wait in (("TERM", grace), ("KILL", 1)):
        if AS:
            subprocess.run(["sudo", "-n", "pkill", f"-{name}", "-u", AS])
        else:
            try:
                os.killpg(process.pid, getattr(signal, f"SIG{name}"))
            except (ProcessLookupError, PermissionError):
                pass  # nothing is left
        time.sleep(wait)
    process.wait()


def begun(script: str, name: str, log: object) -> subprocess.Popen:
    """Starts a script with an empty $OUT, home and $TMPDIR."""
    for folder in (f"{TEMP}/out", f"{TEMP}/tmp"):
        if os.path.exists(folder):
            own(folder, "")
            shutil.rmtree(folder)
        os.mkdir(folder)
    os.mkdir(f"{TEMP}/tmp/home")
    for folder in (f"{TEMP}/out", f"{TEMP}/tmp"):
        own(folder, AS)
    with open(f"{TEMP}/question.sh", "w") as file:
        file.write(script)
    places = {"OUT": f"{TEMP}/out", "TMPDIR": f"{TEMP}/tmp", "HOME": f"{TEMP}/tmp/home", "BASH_ENV": f"{TEMP}/prelude.sh"}
    return subprocess.Popen(asker("bash", f"{TEMP}/question.sh", ASK=name, UV_OFFLINE="1", **places), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)


def ended(process: subprocess.Popen, seconds: float, long: bool) -> int | str:
    """Waits for a question: its exit code, "cut off" at its limit, or "long" after its first turn if another one waits for that."""
    began = time.time()
    while (left := began + seconds - time.time()) > 0:
        try:
            return process.wait(min(left, 15))
        except subprocess.TimeoutExpired:
            if not long and MACHINE not in LASTING and time.time() - began > FIRST and any(not tried for *_, tried in look()):
                return "long"
    return "cut off"


def answer(name: str, oid: str, old: str, long: bool) -> None:
    part = lambda file: mail("show", f"{oid}:{file}").stdout  # noqa: E731
    sha, minutes = part("sha").strip(), min(int(part("minutes") or MINUTES), MINUTES)
    facts = {"sha": sha, "minutes": minutes, "waited": int(time.time()) - int(mail("show", "-s", "--format=%ct", oid).stdout)}
    claim = commit(state(name, state="started", **facts), old)
    if mail("push", "-q", f"--force-with-lease=refs/ask/answers/{name}:{old}", ORIGIN, f"{claim}:refs/ask/answers/{name}").returncode:
        return  # another runner was faster
    print(f"== {name} at {sha}, waited {facts['waited']} s", flush=True)
    began, folder = time.time(), state(name, state="answered", **facts)
    script = mail("show", f"{oid}:question.sh")
    trouble = "" if script.stdout.strip() else f"the question's script is empty or can't be read: {script.stderr}"
    if not trouble and (missing := ready(sha)):
        trouble = f"the commit's files or packages can't be had: {missing}"
    prepared = round(time.time() - began)
    with open(f"{folder}/log", "w") as log:
        if trouble:
            log.write(trouble)
            code: int | str = 128
        else:
            process = begun(script.stdout, name, log)
            code = ended(process, 60 * minutes, long)
            end(process, 10 if code == "cut off" else 1)
            own(f"{TEMP}/out", "")
    if code == "long":
        print(f"== {name}: goes behind the others after {time.time() - began:.0f} s", flush=True)
        mail("push", "-q", f"--force-with-lease=refs/ask/answers/{name}:{claim}", ORIGIN, f"{commit(state(name, state='long', **facts), claim)}:refs/ask/answers/{name}")
        return
    with open(f"{folder}/log", errors="replace") as file:
        text = file.read()
    if len(text) > 4e6:
        with open(f"{folder}/log", "w") as file:
            file.write(f"{text[:1_000_000]}\n[... cut ...]\n{text[-3_000_000:]}")
    size = 0 if trouble else sum(os.lstat(os.path.join(place, file)).st_size for place, _, files in os.walk(f"{TEMP}/out") for file in files)
    if 0 < size < 50e6:
        shutil.copytree(f"{TEMP}/out", f"{folder}/out", symlinks=True)
    with open(f"{folder}/state.json") as file:
        said = json.load(file)
    processor = asked("sed", "-n", r"s/^model name.*: //p;T;q", "/proc/cpuinfo").stdout.strip()
    said |= {"machine": f"{os.cpu_count()} x {processor}", "exit": code, "seconds": round(time.time() - began), "prepared": prepared, "out": size, "free": shutil.disk_usage(".").free}
    with open(f"{folder}/state.json", "w") as file:
        json.dump(said, file)
    print(text[-20000:])
    print(f"== {name}: {code}, {said['seconds']} s, {prepared} of them for files and packages, {said['free'] / 1e9:.1f} GB free", flush=True)
    for wait in (5, 20, 60, 0):
        done = mail("push", "-q", "--atomic", f"--force-with-lease=refs/ask/answers/{name}:{claim}", f"--force-with-lease=refs/ask/questions/{name}:{oid}",
                    ORIGIN, f"{commit(folder, claim)}:refs/ask/answers/{name}", f":refs/ask/questions/{name}")
        if done.returncode == 0:
            return
        print("push:", done.stderr.strip(), flush=True)
        there = mail("ls-remote", ORIGIN, f"refs/ask/questions/{name}")
        if there.returncode == 0 and not there.stdout:  # it was withdrawn
            mail("push", "-q", f"--force-with-lease=refs/ask/answers/{name}:{claim}", ORIGIN, f":refs/ask/answers/{name}")  # never another runner's answer
            return
        time.sleep(wait)


def newer(at: str) -> str:
    """The program as main has it at ``at``, if that is another one and can be read."""
    done = mail("fetch", "-q", "--depth=1", "--no-tags", "--filter=blob:none", "origin", at, of=PROGRAM)
    text = "" if done.returncode else mail("show", f"{at}:.github/scripts/answer.py", of=PROGRAM).stdout
    with open(__file__) as file:
        if not text or text == file.read():
            return ""
    try:
        compile(text, "answer.py", "exec")
    except SyntaxError as error:
        print(f"main's version of this program can't be read: {error}", flush=True)
        return ""
    return text


def go_on_as(text: str) -> None:
    print("goes on as main's version of this program", flush=True)
    with open(__file__, "w") as file:
        file.write(text)
    out, into = os.pipe()
    os.write(into, f"{TOKEN}\n".encode())
    os.close(into)
    os.dup2(out, 0)
    os.environ["ANSWERS_SINCE"] = str(START)
    os.execv(sys.executable, [sys.executable, "-u", __file__])


def main() -> None:
    for place in (MAIL, PROGRAM):
        subprocess.run(["git", "init", "-q", "--bare", place], check=True)
    mail("config", "remote.origin.url", ORIGIN, of=PROGRAM)
    with open(f"{TEMP}/prelude.sh", "w") as file:
        file.write(PRELUDE)
    sweep()
    last, ahead, at, looked = time.time(), None, "", ""
    while time.time() - last < IDLE and time.time() - START < LONGEST and shutil.disk_usage(".").free > ROOM:
        newest = mail("ls-remote", ORIGIN, "refs/heads/main").stdout[:40]
        if newest and newest != looked:
            looked = newest
            if text := newer(newest):
                if ahead:
                    end(ahead, 1)
                go_on_as(text)
        if waiting := look():
            if ahead:
                if ahead.poll() is None:
                    at = ""  # dropped, so it is done again
                end(ahead, 1)
                ahead = None
            answer(*waiting[0])
            last = time.time()
            continue
        if newest and newest != at and (ahead is None or ahead.poll() is not None):
            at = newest
            if not ready(newest):
                print(f"fits the smallest studies at main {newest} ahead", flush=True)
                ahead = begun(AHEAD, "ahead", subprocess.DEVNULL)
        time.sleep(15)
    if ahead:
        end(ahead, 1)
    print(f"ends after {(time.time() - START) / 60:.0f} min, {shutil.disk_usage('.').free / 1e9:.1f} GB free")


if __name__ == "__main__":
    main()
