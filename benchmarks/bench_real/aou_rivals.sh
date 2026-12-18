#!/bin/bash
# The other methods on the run a Batch job's driver left (run_step.sh's AFTER_SCRIPT, with RUN, OPS, MIRROR and THROUGH set): R with bigsnpr
# from the packed environment in the ops bucket (svpgs/reference/renv.tar.gz, conda-forge's r-bigsnpr packed with conda-pack:
# the job has no internet), then aou_rivals.py, whose files go to $OPS, with the scores the report reads in $OPS/baselines and
# each fold's fit in $OPS/rivals-units. Then the driver makes the report again, with these methods beside both arms, where the run
# config's baseline_directory is $OPS/baselines. Scores and fits are participant-level: they stay in the workspace bucket, beside the
# run's mirror, which does not carry them.
set -euo pipefail
rm -rf "$RUN/renv" && mkdir -p "$RUN/renv"
tar -xzf "$OPS/../reference/renv.tar.gz" -C "$RUN/renv"
# conda-unpack's shebang asks for a python on PATH, and the Batch image has none: the packed environment's own runs it
"$RUN/renv/bin/python" "$RUN/renv/bin/conda-unpack"
cd "$RUN/source"
PATH="$RUN/renv/bin:$PATH" "$RUN/venv/bin/python" -m benchmarks.bench_real.aou_rivals --config "$OPS/run_config.json" --mirror "$MIRROR" --out "$OPS" \
  --baselines "$OPS/baselines" --units "$OPS/rivals-units"
"$RUN/venv/bin/all-of-us" workspace-run --config "$OPS/run_config.json" --mirror "$MIRROR" --through "$THROUGH"
