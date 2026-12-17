"""The pilot of a study: its run config with one of its diseases and one model for each arm, everything else as it is.

    python3 launcher/workspace/pilot.py run_config.json type2_diabetes aou-pilot > pilot.json

Staged and submitted as a run of its own (aou-pilot), it says what a fit of the study takes before the study pays for all of them."""
from __future__ import annotations

import json
from pathlib import Path
import sys


def pilot(config: dict, disease: str, run_id: str) -> dict:
    """``config`` for the run ``run_id`` of ``disease`` alone, which is a name in its ``diseases`` or that of a definition there."""
    kept = [entry for entry in config["diseases"] if disease == (entry if isinstance(entry, str) else entry["name"])]
    if not kept:
        raise SystemExit(f"{disease} is none of the config's diseases")
    panel = config["panel"] and {**config["panel"], "weights": {disease: 1.0}}
    return {**config, "diseases": kept, "traits": [], "panel": panel, "cross_fit": False, "marker_directory": f"/mnt/disks/ops/svpgs/{run_id}/markers"}


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    print(json.dumps(pilot(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), *sys.argv[2:]), indent=2))
