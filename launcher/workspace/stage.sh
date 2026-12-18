#!/bin/bash
# Never run by an agent: staging is the user's step, from a Workbench app with internet access inside the workspace.
# Stages what every Batch job builds its environment from under gs://${OPS_BUCKET}/svpgs/${RUN_ID}/:
#   source/          this repository at HEAD (git archive)
#   env.tar          bin/uv (the uv binary), python/ (a uv-installed CPython 3.12) and uv-cache/ (every locked
#                    wheel, the gpu extra and the dev group: the GPU check's pytest), as one tarball
#   run_config.json  the filled run_config.template.json, refused while a ${PLACEHOLDER} or a template key is missing
#
#   OPS_BUCKET=... RUN_ID=... launcher/workspace/stage.sh my_run_config.json
set -euo pipefail
: "${OPS_BUCKET:?}" "${RUN_ID:?}"
config=${1:?usage: stage.sh RUN_CONFIG.json}
here=$(cd "$(dirname "$0")" && pwd)
command -v uv > /dev/null || { echo "stage.sh needs uv on the PATH: the jobs build their environment with it" >&2; exit 2; }
python3 - "$config" "$here/run_config.template.json" <<'PY'
import json, re, sys
filled_text = open(sys.argv[1]).read()
if "${" in filled_text:
    # outside the f-string: a backslash in an f-string expression needs Python 3.12, and this is the app's python3
    placeholders = sorted(set(re.findall(r'\$\{[A-Z_0-9]+\}', filled_text)))
    sys.exit(f"{sys.argv[1]} still holds placeholders: {placeholders}")
filled = json.loads(filled_text)
template = json.loads(re.sub(r'\$\{[A-Z_0-9]+\}', "0", open(sys.argv[2]).read()))
missing = sorted(set(template) - set(filled) - {"left_out_people"})
if missing:
    sys.exit(f"{sys.argv[1]} lacks the template's keys {missing}")
if filled.get("left_out_people") is None:
    print(f"{sys.argv[1]} names no left_out_people: the report will have no main number until it does", file=sys.stderr)
PY
# The wheels and the interpreter must be the Batch VMs' platform.
[ "$(uname -sm)" = "Linux x86_64" ] || { echo "stage from Linux x86-64, the Batch VMs' platform" >&2; exit 2; }
root=$(git -C "$here" rev-parse --show-toplevel)
[ -z "$(git -C "$root" status --porcelain --untracked-files=no)" ] || { echo "commit or discard local changes: git archive stages HEAD only" >&2; exit 2; }
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/source" "$work/bin"
git -C "$root" archive HEAD | tar -x -C "$work/source"
cp "$(command -v uv)" "$work/bin/uv"
export UV_PYTHON_INSTALL_DIR="$work/python" UV_CACHE_DIR="$work/uv-cache"
uv python install 3.12
# Fills the cache; the venv it builds here is not staged (each job builds its own from the cache, offline).
(cd "$work/source" && UV_PROJECT_ENVIRONMENT="$work/venv" uv sync --frozen --extra gpu --python 3.12)
# The job's own reader, before anything is sent: what it refuses stops here and not on a paid machine.
"$work/venv/bin/python" - "$config" <<'PY'
import sys
from all_of_us.run import read_config
try:
    read_config(sys.argv[1])
except ValueError as error:
    sys.exit(f"{sys.argv[1]}: {error}")
PY
cp "$config" "$work/run_config.json"
destination="gs://${OPS_BUCKET}/svpgs/${RUN_ID}"
# One tarball, which a job reads in one stream rather than file by file over the bucket mount.
tar -C "$work" -cf "$work/env.tar" bin python uv-cache
# Removed before its copy, so a restage at a later commit leaves no file of the earlier one behind.
if gcloud storage ls "$destination/source" > /dev/null 2>&1; then gcloud storage rm -r "$destination/source"; fi
gcloud storage cp -r "$work/source" "$destination/"
gcloud storage cp "$work/env.tar" "$destination/env.tar"
gcloud storage cp "$work/run_config.json" "$destination/run_config.json"
echo "staged $(git -C "$root" rev-parse --short HEAD) at $destination"
