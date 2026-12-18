# The task of a Batch job, never launched by an agent. submit.py puts the job's settings (its TASK) before this file. The task builds
# the locked environment offline with uv from what a person staged in the ops bucket (the source tree, and env.tar: the uv binary, a uv
# cache holding every locked wheel, and a uv-installed CPython 3.12), then runs the pipeline through THROUGH. The VM has no external
# address, and the image's own Python is not the 3.12 sv-pgs needs, so nothing is fetched and the image's Python is never used. Its
# status goes only to empty marker files in the ops bucket.
set -uo pipefail
# The whole task is one group, which bash reads to its closing brace before it runs any of it. The task runs this file from the ops
# bucket's mount, and bash reads a script by byte offset as it goes: a copy of it changed while the task runs would otherwise be read at
# the old offsets once the driver ends, and skip the final push.
{
OPS=/mnt/disks/ops/svpgs/${RUN_ID}
RUN=/mnt/disks/run
# The source and the environment may be a round's one staging. The run's config, markers, launcher and mirror are its own either way.
STAGED="$OPS"
[ -z "$STAGED_SOURCE" ] || STAGED="$(dirname "$OPS")/$STAGED_SOURCE"
# A store job's task converts one chromosome of the run config on its own VM: the task's own place among STORE_SHARDS, or among all of
# them. The mirror carries it to the next job. Its markers carry the chromosome's place.
shard=()
tag=""
shards=($STORE_SHARDS)
if [ "$TASK_COUNT" != 1 ] || [ "${#shards[@]}" != 0 ]; then
  index="${shards[$BATCH_TASK_INDEX]:-$BATCH_TASK_INDEX}"
  shard=(--store-shard "$index"); tag="${index}-"
fi
# An arm's job keeps its markers in a directory named after the arm, as its driver does (all_of_us.pipeline.run_pipeline).
fit_arm=()
MARKERS="$OPS/markers"
for arm in $FIT_ARMS; do fit_arm+=(--fit-arm "$arm"); done
[ -z "$FIT_ARMS" ] || MARKERS="$MARKERS/${FIT_ARMS// /+}"
fit_first=()
for trait in $FIT_FIRST; do fit_first+=(--fit-first "$trait"); done
refit=()
[ "$REFIT" != 1 ] || refit=(--refit)
mark() { mkdir -p "$MARKERS" && : > "$MARKERS/$(date -u +%Y%m%dT%H%M%SZ)_task_${tag}$1"; }
# Google gives a machine that it takes away about 30 seconds. The fits are then saved where they next can be (USR2), and what they have finished and
# saved is sent as often as there is time: at once what is there, and again for the save that comes meanwhile. It may not be enough, so nothing
# depends on it: without it the machine costs what was done since the last save.
NOTICE_SECONDS=25
driver=""
notice() {
  local until=$((SECONDS + NOTICE_SECONDS))
  trap '' TERM
  mark "terminated"
  if [ -n "$driver" ]; then
    kill -USR2 "$driver" 2>/dev/null
    stop_pushing "$pusher"; stop "$progressor"
    while (( SECONDS < until )); do PUSH_LIMIT=$((until - SECONDS)) push --ending; sleep 1; done
    kill -KILL "$driver" 2>/dev/null
  fi
  exit 75
}
trap notice TERM
mark started
# The environment runs from this task's own copy of the source: the editable build writes sv_pgs.egg-info into it, and 22 tasks writing
# that on the bucket's mount failed with "Stale file handle".
rm -rf "$RUN/source" && cp -r "$STAGED/source" "$RUN/source" || { mark "exit-install"; exit 1; }
# A round's staging lists its files' digests: a copy that was cut short, or a file changed since, stops the job here.
if [ -f "$STAGED/source.sha256" ]; then
  (cd "$RUN/source" && sha256sum --quiet --strict -c "$STAGED/source.sha256") || { mark "exit-source"; exit 1; }
fi
# With SHARED_RUNTIME, the environment ($RUN/venv and $RUN/python) comes prebuilt from svpgs/_runtime/<key>/<publisher>/, if a job has
# published one there for this uv.lock, pyproject.toml and extras. Its parts (runtime_pack.py) are extracted at once, where env.tar is
# one stream. A job that built its own publishes it once its GPU check has passed. The code it runs is each job's own source.
unpack() {
  local parts part pids=() failed=0
  read -r parts < "$1/COMPLETE" && [ "$(ls "$1"/part-*.tar | wc -l)" = "$parts" ] || return 1
  for part in "$1"/part-*.tar; do tar -xf "$part" -C "$RUN" & pids+=($!); done
  for part in ${pids[@]+"${pids[@]}"}; do wait "$part" || failed=1; done
  return "$failed"
}
runtime=""
prebuilt=""
if [ "$SHARED_RUNTIME" = 1 ]; then
  key=$( { cat "$RUN/source/uv.lock" "$RUN/source/pyproject.toml"; echo "$UV_EXTRAS"; } | sha256sum | cut -c1-16)
  runtime="$(dirname "$OPS")/_runtime/$key"
  if [ ! -f "$RUN/tools/runtime-$key" ]; then
    for published in "$runtime"/*/COMPLETE; do
      [ -f "$published" ] || continue
      # The marker is written last, so an extraction a preemption cut short is redone.
      rm -rf "$RUN/venv" "$RUN/python" && mkdir -p "$RUN/tools" && unpack "$(dirname "$published")" \
        && : > "$RUN/tools/runtime-$key" && break
    done
  fi
  [ ! -f "$RUN/tools/runtime-$key" ] || prebuilt=1
fi
if [ -z "$prebuilt" ]; then
  if [ ! -f "$RUN/tools/staged" ]; then
    # One tarball in one stream: copied file by file from the bucket's mount, the cache took over 20 minutes. Its marker, too, is last.
    rm -rf "$RUN/tools" "$RUN/bin" "$RUN/python" "$RUN/uv-cache" && mkdir -p "$RUN/tools" && tar -xf "$STAGED/env.tar" -C "$RUN" \
      && mv "$RUN/bin/uv" "$RUN/tools/uv" && chmod +x "$RUN/tools/uv" "$RUN"/python/*/bin/* && : > "$RUN/tools/staged" \
      || { mark "exit-install"; exit 1; }
  fi
  # Every start that builds syncs: a retried task can find the venv a preempted attempt left half built.
  UV_OFFLINE=1 UV_CACHE_DIR="$RUN/uv-cache" UV_PYTHON_INSTALL_DIR="$RUN/python" UV_PROJECT_ENVIRONMENT="$RUN/venv" UV_LINK_MODE=copy \
    "$RUN/tools/uv" sync --project "$RUN/source" --frozen --no-dev --python 3.12 $UV_EXTRAS \
    || { mark "exit-install"; exit 1; }
fi
case "$UV_EXTRAS" in
  # The CUDA libraries come from the gpu extra's nvidia-* wheels, which CuPy does not search: the Batch image has the driver and no
  # toolkit ("CuPy failed to load libnvrtc.so.12"). A fit job stops here where its driver would use fewer cards than the job pays for
  # (GPU_COUNT), or one of them adds wrongly: it would fit on what is left, the CPUs at worst, at the whole VM's price until its cap.
  *gpu*) export LD_LIBRARY_PATH="$(ls -d "$RUN"/venv/lib/python3.12/site-packages/nvidia/*/lib | paste -sd:)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
         "$RUN/venv/bin/python" -c "import cupy, sys; from sv_pgs.compute_budget import detect_compute_budget; cards = detect_compute_budget().device_ids
sys.exit(len(cards) != $GPU_COUNT or not all(cupy.cuda.Device(card).use() or float(cupy.eye(2).sum()) == 2.0 for card in cards))" \
           || { mark "exit-no-gpu"; exit 1; } ;;
esac
# The markers' times split a start into its parts: the VM's boot to "started", the environment to "env-ready".
mark env-ready
publisher=""
if [ -n "$runtime" ] && [ -z "$prebuilt" ] && ! ls "$runtime"/*/COMPLETE > /dev/null 2>&1; then
  "$RUN/venv/bin/python" "$RUN/source/launcher/workspace/runtime_pack.py" --root "$RUN" --into "$runtime/$(hostname)-$$" \
    > "$RUN/runtime-publish.log" 2>&1 &
  publisher=$!
fi
export WORKSPACE_CDR GOOGLE_PROJECT QUERY_CAP_USD SVPGS_GCS_MOUNTS TMPDIR="$RUN/tmp"
mkdir -p "$TMPDIR"
# google-auth 2.4x reaches the metadata server over mTLS when the VM offers its certificates, and the Batch image's do not verify
# ("CERTIFICATE_VERIFY_FAILED"): the job then had no credentials. Plain HTTP to it never leaves the VM.
export GCE_METADATA_MTLS_MODE=none
# numpy's OpenBLAS keeps a buffer table of 128 threads: its own workers hold one each, and every thread that calls it takes one more. The
# stage-0 host pool calls it from one thread per CPU: on 128 vCPUs the table overflowed with 127 workers and with 63, and the fit died
# 20 s in; on 64 with 63 it ran. Its workers get the room the pool leaves, at most one per CPU.
cpus=$(nproc)
room=$(( 128 - cpus ))
export OPENBLAS_NUM_THREADS=$(( room < 1 ? 1 : room < cpus ? room : cpus ))
# A driver that dies on a signal writes every thread's Python stack to the task log.
export PYTHONFAULTHANDLER=1
# Each traced GPU operation waits for its devices, and the first CUDA error logs the last 128 operations with their threads
# (sv_pgs/gpu_guard.py): the launch fault recurred on db70b15. The arithmetic and the fit's keys are unchanged.
export SVPGS_GPU_GUARD=sync
# The driver hashes the files it brings from the mirror as it writes them and keeps the digests here (sv_pgs/finished.py): the
# fit's digest of its store then reads none of its 547 GB again.
export SVPGS_RESTORED_DIGESTS="$RUN/restored-digests"
# The driver's log also holds, once a minute to the driver's end, a line of the VM's use of its GPUs, CPUs, memory, disk and network
# (sample_resources.py): with the driver's timing lines it is a profile of the run, which benchmarks/profile_log.py reads. Every writer
# appends, so no line overwrites another, and the sampler stops with the task whichever way that ends.
: > "$RUN/driver.log"
"$RUN/venv/bin/python" "$RUN/source/launcher/workspace/sample_resources.py" --every 60 --gpu-every 5 --disk "$RUN" >> "$RUN/driver.log" 2>&1 &
sampler=$!
trap 'kill "$sampler" 2>/dev/null' EXIT
# Batch cannot write to an existing disk, so this job's disk is new and the run lives in the ops bucket (all_of_us/mirror.py). The driver
# finds what is finished there, or, of the steps before the fit, in BASE_RUN's mirror, and brings here only what it reads. A push every
# minute sends what changed, and one more follows the driver's end: a preemption loses what was saved since.
export MIRROR="gs://${OPS_BUCKET}/svpgs/${RUN_ID}/run"
run=(--config "$OPS/run_config.json" --mirror "$MIRROR" ${fit_arm[@]+"${fit_arm[@]}"})
[ -z "$BASE_RUN" ] || run+=(--base "gs://${OPS_BUCKET}/svpgs/${BASE_RUN}/run")
# One push at a time (flock), each given PUSH_SECONDS: one hung on a stalled stream would hold the lock every later push waits on, and the
# 150 GB LD store of a whole-genome Stage 0 took 10 minutes. timeout signals the push's whole process group. A push cut short leaves
# each unit whole or absent on the mirror, and the next sends the rest.
PUSH_SECONDS=3600
push() {
  local seconds="${PUSH_LIMIT:-$PUSH_SECONDS}"
  flock -w "$seconds" "$RUN/push.lock" timeout -k 60 "$seconds" "$RUN/venv/bin/all-of-us" push "${run[@]}" "$@"
}
# A loop's sleep goes first: killed alone, the subshell left it running, and the task ended only when the sleep did.
stop() { pkill -x -P "$1" sleep 2>/dev/null; kill "$1" 2>/dev/null; }
# And the pusher's push under way, which could keep the lock, and every push after it, for an hour.
stop_pushing() {
  local sending
  sending=$(pgrep -x -P "$1" flock)
  stop "$1"
  [ -z "$sending" ] || pkill -x -P "$sending" timeout
}
# After a failed push the pusher waits twice as long as before, up to PUSH_BACKOFF_CAP, and marks the 1st, 2nd, 4th, 8th ... failure in a
# row. A run whose pushes keep failing has its progress on this disk only, where a preemption loses it, at a GPU VM's price: after
# PUSH_GIVE_UP_FAILURES in a row over PUSH_GIVE_UP_SECONDS the pusher marks "push-stuck" and signals the task (USR1), which stops the
# driver and ends with status 3. Batch does not retry that, and round.py --follow submits such a job again once at most.
PUSH_EVERY=60
PUSH_BACKOFF_CAP=900
PUSH_GIVE_UP_FAILURES=4
PUSH_GIVE_UP_SECONDS=2400
push_loop() {
  local failures=0 wait=$PUSH_EVERY since=$SECONDS
  while sleep "$wait"; do
    if push; then
      [ "$failures" = 0 ] || mark "push-recovered-$failures"
      failures=0 wait=$PUSH_EVERY since=$SECONDS
      continue
    fi
    failures=$((failures + 1))
    (( failures & (failures - 1) )) || mark "push-failed-$failures"
    wait=$(( wait * 2 < PUSH_BACKOFF_CAP ? wait * 2 : PUSH_BACKOFF_CAP ))
    if (( failures >= PUSH_GIVE_UP_FAILURES && SECONDS - since >= PUSH_GIVE_UP_SECONDS )); then
      mark "push-stuck"
      kill -USR1 $$
      return
    fi
  done
}
stuck=""
# A driver told to stop (TERM) that has not ended in DRIVER_GRACE seconds is killed; the watch ends with the driver.
DRIVER_GRACE=300
halt() {
  kill -TERM "$1" 2>/dev/null || return 0
  ( for _ in $(seq 1 "$DRIVER_GRACE"); do kill -0 "$1" 2>/dev/null || break; sleep 1; done; ! kill -0 "$1" 2>/dev/null || kill -KILL "$1" ) > /dev/null 2>&1 &
}
trap 'stuck=1; [ -z "$driver" ] || halt "$driver"' USR1
push_loop &
pusher=$!
# Batch writes the task log to the bucket only when the task ends. The driver's log is copied beside it every 5 minutes: its last lines,
# and the whole of it, the run's timeline.
progress="$(dirname "$0")/progress-task${BATCH_TASK_INDEX}.log"
copy_progress() { tail -n 300 "$RUN/driver.log" > "$progress" 2>/dev/null; cp "$RUN/driver.log" "${progress%.log}.full.log" 2>/dev/null; }
( while sleep 300; do copy_progress; done ) &
progressor=$!
# The driver runs in the background and is waited for, so the TERM and USR1 traps run at once. A wait that a trap ended is waited out to
# the driver's own end. No driver starts after the pusher gave up.
drive() {
  [ -z "$stuck" ] || return 3
  "$RUN/venv/bin/all-of-us" workspace-run "${run[@]}" --through "$THROUGH" ${shard[@]+"${shard[@]}"} ${fit_first[@]+"${fit_first[@]}"} \
    ${refit[@]+"${refit[@]}"} 2> >(tee -a "$RUN/driver.log" >&2) &
  driver=$!
  # The pusher gave up between the check above and here: the trap saw no driver to stop.
  [ -z "$stuck" ] || halt "$driver"
  local code
  wait "$driver"; code=$?
  while kill -0 "$driver" 2>/dev/null; do wait "$driver"; code=$?; done
  driver=""
  return "$code"
}
drive
status=$?
# Status 4 (all_of_us.pipeline.PART): this job made its part, a store shard's or its arm's, and the run is not finished. An arm's job sends its
# part and only then looks, by driving once more, whether the other arm's is in the mirror too. The later of the two jobs so always finds
# the other's, and finishes the run. The other's work is never waited for: a driver marks the arm it leaves the rest to
# ("fit_left-to-<arm>"). A part that was not sent fails the job, or both could leave it to the other. A job of the first diseases
# (FIT_FIRST) leaves the rest to a later one.
if [ "$status" -eq 4 ] && [ "${#fit_arm[@]}" != 0 ] && [ "${#fit_first[@]}" = 0 ]; then
  if push; then drive; status=$?; else mark "exit-push"; status=1; fi
fi
part=""
[ "$status" -ne 4 ] || { part=1; status=0; }
# How much memory the fits will take, counted from the steps that are now finished: their machine is chosen by it.
if [ "$status" -eq 0 ] && [ "$THROUGH" = direct_sv ]; then
  "$RUN/venv/bin/all-of-us" memory --config "$OPS/run_config.json" 2>&1 | tee -a "$RUN/driver.log" || mark "memory-unknown"
fi
kill "$sampler" 2>/dev/null
stop "$progressor"
copy_progress
# AFTER_SCRIPT runs once the run is finished, with RUN, OPS, MIRROR and THROUGH set, its output beside the progress log.
if [ "$status" -eq 0 ] && [ -n "$AFTER_SCRIPT" ]; then
  if [ -n "$part" ]; then
    mark "after-deferred"
  else
    mark "after-started"
    RUN="$RUN" OPS="$OPS" THROUGH="$THROUGH" bash "$RUN/source/$AFTER_SCRIPT" > "$(dirname "$0")/after-task${BATCH_TASK_INDEX}.log" 2>&1 \
      && mark "after-done" || { mark "exit-after"; status=1; }
  fi
fi
stop "$pusher"
# A run whose last push failed did not keep its results: the job fails even if the driver finished. It waits for the lock as long as a push
# may run. After the pusher gave up, the last push has 10 minutes, and the job ends with status 3 unless the driver had finished and that
# push went through.
if [ -n "$stuck" ]; then
  if ! PUSH_LIMIT=600 push || [ "$status" -ne 0 ]; then
    mark "exit-push-stuck"
    status=3
  fi
else
  push || { mark "exit-push"; [ "$status" -ne 0 ] || status=1; }
fi
# A publication still writing is let finish, for PUBLISH_GRACE seconds at most: one cut short leaves no COMPLETE, so no job reads it, but
# its parts stay; it is not the task's result.
PUBLISH_GRACE=900
if [ -n "$publisher" ]; then
  for _ in $(seq 1 $((PUBLISH_GRACE / 5))); do kill -0 "$publisher" 2>/dev/null || break; sleep 5; done
  kill "$publisher" 2>/dev/null || true
  wait "$publisher" 2>/dev/null || true
fi
mark "exit-${status}"
exit "$status"
}
