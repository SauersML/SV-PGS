"""A whole in-workspace run with the package's own fit, on genes that the made-up records really change."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from all_of_us.config import WorkspaceConfig, workspace_bindings
from all_of_us.pipeline import run_pipeline
from all_of_us.run import STEP_NAMES
from benchmarks import profile_log
from sv_pgs import known_genes
from sv_pgs.gene_changes import Transcript
from tests.workspace import BUDGET, workspace  # noqa: F401  (workspace: a fixture)


def _parts(*bounds: tuple[int, int]) -> np.ndarray:
    return np.array(bounds, dtype=np.int64)


def _made_up_genes(path: Path) -> None:
    """On chr21 one gene that the deletion at 1000 cuts and one inside the copy number at 7000; on chr22 one that the insertion at 6000 breaks."""
    genes = {
        "chr21": [Transcript("GA", True, _parts((990, 1320), (1980, 2030)), _parts((1000, 1320), (1980, 2010))), Transcript("GB", False, _parts((7100, 7400), (11000, 11900)), _parts((7150, 7400), (11000, 11800)))],
        "chr22": [Transcript("GC", True, _parts((5900, 6100)), _parts((5905, 6088)))],
    }
    elements = {
        "chr21": {"promoters": _parts((2900, 3100)), "enhancers": _parts((3990, 4100))},
        "chr22": {"promoters": _parts((1900, 2100)), "enhancers": _parts((4900, 5100), (5900, 6100))},
    }
    arrays = {
        f"{chrom}.{name}": values for chrom in genes
        for name, values in known_genes._arrays(SimpleNamespace(genes=genes[chrom], tolerance={"GA": 0.3, "GB": 1.5}, elements={kind: tuple(bounds.T) for kind, bounds in elements[chrom].items()}, sequence="A" * 12_000)).items()
    }
    with path.open("wb") as handle:
        np.savez_compressed(handle, build=np.array(known_genes.BUILD), sources=np.array(json.dumps({})), **arrays)


def test_a_run_tells_every_fit_what_its_records_do_to_genes(workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    _made_up_genes(tmp_path / "genes.npz")
    monkeypatch.setattr(known_genes, "FILE", tmp_path / "genes.npz")
    synthetic, client = workspace
    config = WorkspaceConfig.from_mapping(synthetic.raw | {
        "cross_fit": False, "direct_sv": {"gatksv_calls": synthetic.gatksv_pattern},
        "panel": {"primary_fold": 0, "weights": {name: 1.0 for name in synthetic.raw["diseases"] + synthetic.raw["traits"]}},
    })
    run_pipeline(config, dataclasses.replace(workspace_bindings(), bigquery_client=lambda: client), BUDGET)
    lines = capsys.readouterr().err.splitlines()
    steps = [(phase.name, phase.extra["state"]) for phase in profile_log.parse(lines).phases if phase.name.startswith("step_")]
    assert steps == [(f"step_{step}", "computed") for step in STEP_NAMES]
    told = [line for line in lines if "what the records do to genes" in line]
    assert told and all("copy lost" in line and "copy added" in line for line in told)
    # A yes/no trait's prior and a measured trait's law, each with and without the structural variants.
    for what in ("annotation columns in", "the law of a trait's effects has"):
        named = [line for line in lines if what in line]
        print("\n".join(named))
        assert len(named) == 2 and all(any(column in line for column in ("gene_change", "coding_share", "gene_tolerance", "promoters", "enhancers")) for line in named), named
