"""Step ``phenotypes``: each disease's and trait's sample table."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from all_of_us.config import WorkspaceConfig
from all_of_us.phenotypes import disease_named, phenotype_fingerprint, prepare_sample_table, trait_named
from all_of_us.run import Run


def phenotype_inputs(config: WorkspaceConfig) -> Any:
    return {
        "diseases": [(name, phenotype_fingerprint(disease_named(name))) for name in config.diseases],
        "traits": [(name, phenotype_fingerprint(trait_named(name))) for name in config.traits],
        "cdr": os.environ.get("WORKSPACE_CDR"),
    }


def phenotypes_step(run: Run, directory: Path) -> dict[str, Any]:
    """Each configured disease's and trait's sample table from the CDR."""
    client = run.bindings.bigquery_client()
    for definition in (*map(disease_named, run.config.diseases), *map(trait_named, run.config.traits)):
        prepare_sample_table(definition, directory / f"{definition.canonical_name}.tsv", client)
    return {"diseases": list(run.config.diseases), "traits": list(run.config.traits)}
