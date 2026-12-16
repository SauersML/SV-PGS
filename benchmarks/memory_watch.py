"""The memory a running program holds, sampled every two seconds over its whole process tree (Linux).

    python benchmarks/memory_watch.py PID LOG OUT

Anonymous, file-backed and shared memory apart: a mapped file's pages can be dropped, the others the machine has to hold.
Every new peak is printed with LOG's last line at that moment and the kernel's own peak, which also has what fell between
two samples; at the end come the peaks after each kind of line. OUT gets every sample.
"""
import collections, os, re, sys, time
root, log, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
def status(pid):
    try: return dict(line.split(":", 1) for line in open(f"/proc/{pid}/status") if line.startswith(("Name", "PPid", "RssAnon", "RssFile", "RssShmem", "VmHWM")))
    except OSError: return {}
def tree():
    every = {int(p): status(p) for p in os.listdir("/proc") if p.isdigit()}
    children = collections.defaultdict(list)
    for pid, facts in every.items(): children[int(facts.get("PPid", 0))].append(pid)
    found, todo = {}, [root]
    while todo:
        pid = todo.pop(); found[pid] = every.get(pid, {}); todo += children[pid]
    return found
def size(facts, name): return int(facts.get(name, "0").split()[0]) / 2**20
def current():
    try:
        with open(log, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 6000)); lines = [l for l in f.read().decode(errors="replace").splitlines() if l.strip()]
        return lines[-1][:230] if lines else ""
    except OSError: return ""
def rollup(pid):
    try: return {k: int(v.split()[0]) / 2**20 for k, v in (l.split(":", 1) for l in open(f"/proc/{pid}/smaps_rollup") if ":" in l and l.split()[0] in ("Rss:", "Pss:", "Anonymous:", "Shared_Clean:", "Private_Clean:"))}
    except OSError: return {}
top, best, noted, kinds = 0.0, (0.0,), 0.0, {}
with open(out, "w") as f:
    while os.path.exists(f"/proc/{root}"):
        found = tree(); line = current()
        anon, file, shm = (sum(size(x, n) for x in found.values()) for n in ("RssAnon", "RssFile", "RssShmem"))
        big = max(found, key=lambda p: size(found[p], "RssAnon") + size(found[p], "RssFile"), default=root); high = max((size(x, "VmHWM") for x in found.values()), default=0.0)
        print(f"{time.time():.0f}\t{anon:.2f}\t{file:.2f}\t{shm:.2f}\t{high:.2f}\t{len(found)}\t{line[:120]}", file=f, flush=True)
        kind = re.sub(r"[-+\d.e]+", "#", re.sub(r"^\[[^\]]*\] ", "", line))[:60]
        entry = kinds.setdefault(kind, [0.0, 0.0, 0]); entry[0] = max(entry[0], anon); entry[1] = max(entry[1], anon + file + shm); entry[2] += 1
        top = max(top, anon + file + shm)
        if anon > best[0]: best = (anon, file, shm, len(found), line)
        if anon > 1.1 * noted + 0.2:
            noted = anon; print(f"MEMORY new peak: anonymous {anon:.1f} GiB, files {file:.1f}, shared {shm:.1f}, processes {len(found)}, kernel's own peak {high:.1f}; {rollup(big)} | {line}", flush=True)
        time.sleep(2)
print("MEMORY highest anonymous (GiB), files, shared, processes, line:", best, "| highest total", round(top, 1), "| kernel's peak of one process", round(high, 1))
for kind, (a, b, n) in sorted(kinds.items(), key=lambda kv: -kv[1][0])[:25]: print(f"MEMORY after line: anonymous {a:.1f}, total {b:.1f}, samples {n}: {kind}")
