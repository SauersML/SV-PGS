"""Step ``phenotypes``: each disease's and trait's sample table."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from all_of_us.config import WorkspaceConfig
from all_of_us.mirror import fetch_restart
from all_of_us.phenotypes import prepare_sample_table, write_own_table
from all_of_us.query_cost import LimitedClient, cost_lines, sizes_of
from all_of_us.trait_definitions import DISEASE_DEFINITIONS, DiseaseDefinition, MeasurementDefinition, trait_named
from all_of_us.trait_queries import check_diagnosis_codes, phenotype_fingerprint
from all_of_us.run import RESTART_DIRECTORY, STEP_VERSIONS, TABLES, Run
from sv_pgs.finished import Unit, bytes_digest, clean, empty, facts

if TYPE_CHECKING:
    from google.cloud import bigquery

LOGGER = logging.getLogger(__name__)


def definitions_of(config: WorkspaceConfig) -> tuple[DiseaseDefinition | MeasurementDefinition, ...]:
    """The definitions of the config's diseases and traits, which the CDR is asked for: all but those with a table of the user's own."""
    return (*config.disease_definitions, *(trait_named(name) for name in config.traits if name not in config.trait_tables))


def phenotype_inputs(config: WorkspaceConfig) -> Any:
    return {
        "diseases": [(definition.canonical_name, phenotype_fingerprint(definition)) for definition in config.disease_definitions],
        "traits": [
            (name, {"table": bytes_digest(config.trait_tables[name])} if name in config.trait_tables else phenotype_fingerprint(trait_named(name)))
            for name in config.traits
        ],
        "cdr": os.environ.get("WORKSPACE_CDR"),
    }


def _unit(definition: DiseaseDefinition | MeasurementDefinition, finished: Path) -> Unit:
    """The definition's sample table in ``finished``, whether a start has made it or not."""
    kind = "diseases" if isinstance(definition, DiseaseDefinition) else "traits"
    return Unit.named(finished, facts({
        "definition": phenotype_fingerprint(definition), "cdr": os.environ.get("WORKSPACE_CDR"), "version": STEP_VERSIONS[f"phenotypes of {kind}"],
    }))


def _table(definition: DiseaseDefinition | MeasurementDefinition, finished: Path, client: bigquery.Client | LimitedClient) -> Path:
    """The folder in ``finished`` with the definition's sample table, made where no start has yet: of a disease the config defines
    once its codes are found in the CDR."""
    table = _unit(definition, finished)
    if table.record() is None:
        with table.make() as folder:
            if isinstance(definition, DiseaseDefinition) and definition not in DISEASE_DEFINITIONS:
                check_diagnosis_codes(definition, client)
            prepare_sample_table(definition, folder / f"{definition.canonical_name}.tsv", client)
    return table.place


def phenotypes_step(run: Run, directory: Path) -> dict[str, Any]:
    """Each configured disease's and trait's sample table, from the user's own table or from the CDR, whose queries stay under a limit
    (``LimitedClient``). What stops one is told once every other was tried, and the CDR's others stay in TABLES for the next start,
    whatever else its config names, until a step has all of its own."""
    failed: list[str] = []
    finished = run.config.run_directory / RESTART_DIRECTORY / TABLES
    if run.mirror is not None:
        fetch_restart(run.mirror, run.config.run_directory, TABLES)
    clean(finished)
    for name, path in run.config.trait_tables.items():
        try:
            write_own_table(path, directory / f"{name}.tsv")
        except ValueError as error:
            failed.append(f"{name}: {error}")
    if definitions := definitions_of(run.config):
        client = run.bindings.bigquery_client()
        sizes = sizes_of(client, [definition for definition in definitions if _unit(definition, finished).record() is None])
        LOGGER.info("the database queries: %s", "; ".join(cost_lines(sizes)))
        limited = LimitedClient(client, sizes)
    for definition in definitions:
        try:
            table = _table(definition, finished, limited)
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
