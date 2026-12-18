"""The package as somebody installs it: a built wheel, away from the source folder."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
_LOOK = """
import json, sys
sys.path.insert(0, sys.argv[1])
from sv_pgs import known_genes
genes = known_genes.read_known_genes(known_genes.FILE, "chr17").genes
print(json.dumps([str(known_genes.FILE), len(genes)]))
"""


def test_an_installed_package_has_every_file_that_its_code_reads(tmp_path: Path) -> None:
    tree, installed = tmp_path / "tree", tmp_path / "installed"
    tree.mkdir()  # a copy, since a build leaves folders beside the code
    for name in ("pyproject.toml", "LICENSE"):
        shutil.copy(SOURCE / name, tree)
    shutil.copytree(SOURCE / "sv_pgs", tree / "sv_pgs", ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run(["uv", "build", "--quiet", "--wheel", "--out-dir", str(tmp_path), str(tree)], check=True)
    (wheel,) = tmp_path.glob("*.whl")
    subprocess.run(["uv", "pip", "install", "--quiet", "--no-deps", "--python", sys.executable, "--target", str(installed), str(wheel)], check=True)
    for path in (tree / "sv_pgs").rglob("*"):
        if path.is_file():
            assert (installed / path.relative_to(tree)).read_bytes() == path.read_bytes(), path.name
    looked = subprocess.run([sys.executable, "-I", "-c", _LOOK, str(installed)], cwd=tmp_path, check=True, capture_output=True, text=True)
    table, genes = json.loads(looked.stdout)
    assert Path(table).resolve() == (installed / "sv_pgs" / "known_genes.npz").resolve() and genes > 500
