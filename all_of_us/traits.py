"""Step ``phenotypes``: each disease's and trait's sample table."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from all_of_us.config import WorkspaceConfig
from all_of_us.run import Run
from sv_pgs.all_of_us import (
    phenotype_fingerprint,
    prepare_all_of_us_disease_sample_table,
    prepare_all_of_us_measurement_sample_table,
    resolve_disease_definition,
    resolve_measurement_definition,
)



def phenotype_inputs(config: WorkspaceConfig) -> Any:
    return {
        "diseases": [(name, phenotype_fingerprint(resolve_disease_definition(name))) for name in config.diseases],
        "traits": [(name, phenotype_fingerprint(resolve_measurement_definition(name))) for name in config.traits],
        "cdr": os.environ.get("WORKSPACE_CDR"),
    }


def phenotypes_step(run: Run, directory: Path) -> dict[str, Any]:
    """Each configured disease's and trait's sample table from the CDR (``all_of_us``)."""
    client = run.bindings.bigquery_client()
    for disease in run.config.diseases:
        prepare_all_of_us_disease_sample_table(disease, directory / f"{disease}.tsv", client=client)
    for trait in run.config.traits:
        prepare_all_of_us_measurement_sample_table(trait, directory / f"{trait}.tsv", client=client)
    return {"diseases": list(run.config.diseases), "traits": list(run.config.traits)}
