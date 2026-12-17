"""The passes over the records that whole fits take in strong LD, with this commit's engine and with an earlier one's."""
import os
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EARLIER = "ddc6839d52aeba5f0b220012915e8030d7a8cd2b"
SECONDS = 690
TOLD = ("eb outer: model", "eb hyper step", "eb plan")


def _unpacked(commit, folder):
    folder.mkdir()
    packed = subprocess.run(["git", "archive", commit, "sv_pgs"], stdout=subprocess.PIPE, check=True, cwd=ROOT).stdout
    subprocess.run(["tar", "-x", "-C", str(folder)], input=packed, check=True)
    return folder


@pytest.mark.parametrize("seeds", ((44, 24), (67, 15)))
def test_the_passes_of_whole_fits(tmp_path, seeds):
    subprocess.run(["git", "fetch", "-q", "--depth", "1", "origin", EARLIER], check=True, cwd=ROOT)
    trees = {"earlier": _unpacked(EARLIER, tmp_path / "earlier"), "new": _unpacked("HEAD", tmp_path / "new")}
    single = os.environ | {name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS")}

    def fitted(job):
        name, seed = job
        ended = subprocess.run([sys.executable, str(ROOT / "tests/draw_passes.py"), str(seed), str(SECONDS)], cwd=trees[name], env=single, capture_output=True, text=True)
        said = [line.split("] ", 1)[-1] for line in ended.stderr.splitlines() if any(words in line for words in TOLD)]
        again = sum("searched again with it" in line for line in said)
        return f"DRAW {name} {ended.stdout.strip() or ended.stderr[-1500:]} | searched again {again} times", said[-14:]

    with ThreadPoolExecutor(4) as pool:
        for head, said in pool.map(fitted, [(name, seed) for seed in seeds for name in trees]):
            warnings.warn("\n".join([head, *(f"    LOG {line[:420]}" for line in said)]), stacklevel=1)
