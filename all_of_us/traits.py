"""Step ``phenotypes``: each disease's and trait's sample table."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from all_of_us.config import WorkspaceConfig
from all_of_us.mirror import fetch_restart
from all_of_us.phenotypes import prepare_sample_table
from all_of_us.trait_definitions import DISEASE_DEFINITIONS, DiseaseDefinition, MeasurementDefinition, trait_named
from all_of_us.trait_queries import check_diagnosis_codes, phenotype_fingerprint
from all_of_us.run import RESTART_DIRECTORY, STEP_VERSIONS, TABLES, Run
from sv_pgs.finished import Unit, clean, empty, facts

if TYPE_CHECKING:
    from google.cloud import bigquery


def phenotype_inputs(config: WorkspaceConfig) -> Any:
    return {
        "diseases": [(definition.canonical_name, phenotype_fingerprint(definition)) for definition in config.disease_definitions],
        "traits": [(name, phenotype_fingerprint(trait_named(name))) for name in config.traits],
        "cdr": os.environ.get("WORKSPACE_CDR"),
    }


def _table(definition: DiseaseDefinition | MeasurementDefinition, finished: Path, client: bigquery.Client) -> Path:
    """The folder in ``finished`` with the definition's sample table, made where no start has yet: of a disease the config defines
    once its codes are found in the CDR."""
    kind = "diseases" if isinstance(definition, DiseaseDefinition) else "traits"
    table = Unit.named(finished, facts({
        "definition": phenotype_fingerprint(definition), "cdr": os.environ.get("WORKSPACE_CDR"), "version": STEP_VERSIONS[f"phenotypes of {kind}"],
    }))
    if table.record() is None:
        with table.make() as folder:
            if isinstance(definition, DiseaseDefinition) and definition not in DISEASE_DEFINITIONS:
                check_diagnosis_codes(definition, client)
            prepare_sample_table(definition, folder / f"{definition.canonical_name}.tsv", client)
    return table.place


def phenotypes_step(run: Run, directory: Path) -> dict[str, Any]:
    """Each configured disease's and trait's sample table from the CDR. What stops one is told once every other was tried, and the
    others stay in TABLES for the next start, whatever else its config names, until a step has all of its own."""
    client, failed = run.bindings.bigquery_client(), []
    finished = run.config.run_directory / RESTART_DIRECTORY / TABLES
    if run.mirror is not None:
        fetch_restart(run.mirror, run.config.run_directory, TABLES)
    clean(finished)
    for definition in (*run.config.disease_definitions, *map(trait_named, run.config.traits)):
        try:
            table = _table(definition, finished, client)
            for file in table.glob(f"{definition.canonical_name}.tsv*"):
                shutil.copyfile(file, directory / file.name)
        except ValueError as error:
            failed.append(f"{definition.canonical_name}: {error}")
    if failed:
        raise ValueError(
            f"{len(failed)} of the run config's diseases and traits have no sample table; take them out of it. The other tables are kept. {'; '.join(failed)}"
        )
    empty(finished)
    return {"diseases": list(run.config.diseases), "traits": list(run.config.traits)}
