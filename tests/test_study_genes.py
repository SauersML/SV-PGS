"""What a run's fit is told of the genes that its records change."""
from __future__ import annotations

import dataclasses
import gzip

import numpy as np
import pytest

from all_of_us import genes
from all_of_us.config import WorkspaceConfig
from all_of_us.direct_sv import ROW_SOURCE, final_store
from all_of_us.genes import with_genes
from all_of_us.pipeline import run_pipeline
from all_of_us.run import Run
from sv_pgs.function_annotations import GENE_CHANGES
from sv_pgs.variant_typing import REPLACED_BASE, replaced_bases
from tests.test_workspace_plain_vcf import BEAGLE, GLIMPSE2, _plain, _with_direct_calls
from tests.workspace import BUDGET, CHROMOSOMES, RECORDS, _Recorder, _bindings, workspace  # noqa: F401 (workspace: a fixture)

BASES = replaced_bases([ref for _position, ref, *_rest in RECORDS], [alt for _position, _ref, alt, *_rest in RECORDS])


def _opened(config: WorkspaceConfig, client) -> Run:
    bindings = _bindings(_Recorder(), client)
    run_pipeline(config, bindings, BUDGET, through="direct_sv")
    return Run(config, bindings, BUDGET, {})


def test_the_strata_say_which_base_each_record_replaces_also_among_direct_rows(workspace) -> None:  # noqa: F811
    synthetic, client = workspace
    run = _opened(_with_direct_calls(synthetic), client)
    assert np.count_nonzero(BASES) == 2
    with with_genes(run, final_store(run)) as store:
        found = store.variant_table.annotations
        direct = np.asarray(found[ROW_SOURCE]) == 1
        assert direct.any() and not found[REPLACED_BASE][direct].any() and "gene_change" in found
        np.testing.assert_array_equal(found[REPLACED_BASE][~direct], np.tile(BASES, len(CHROMOSOMES)))


@pytest.mark.parametrize("tool, named", [(BEAGLE, np.ones(len(RECORDS), dtype=bool)), (GLIMPSE2, np.arange(len(RECORDS)) % 2 == 1)])
def test_a_plain_file_says_it_in_the_ids_that_name_the_alleles(workspace, tool, named) -> None:  # noqa: F811
    """The one tool writes no IDs, so the store names every record by its alleles; the other gives every second record an rs number, whose bases stay open."""
    synthetic, client = workspace
    run = _opened(WorkspaceConfig.from_mapping(_plain(synthetic, {"A": tool, "B": tool}, truth_calls=None).raw), client)
    with with_genes(run, final_store(run)) as store:
        np.testing.assert_array_equal(store.variant_table.annotations[REPLACED_BASE], np.tile(np.where(named, BASES, 0), len(CHROMOSOMES)))


def test_strata_of_other_records_stop_the_fit(workspace) -> None:  # noqa: F811
    synthetic, client = workspace
    run = _opened(WorkspaceConfig.from_mapping(synthetic.raw), client)
    path = run.config.popped.strata_directory / f"{CHROMOSOMES[1]}.strata.tsv.gz"
    lines = gzip.decompress(path.read_bytes()).decode().splitlines()
    path.write_bytes(gzip.compress(("\n".join(lines[:-1]) + "\n").encode()))
    with final_store(run) as store, pytest.raises(ValueError, match="not those that the store was made from"):
        with_genes(run, store)


@pytest.mark.parametrize("plain", [False, True])
@pytest.mark.parametrize("change, share", [("amino acids", "4 of 4"), ("coding base", "0 of 4")])
def test_strata_with_another_reference_than_the_genome_stop_the_fit(workspace, monkeypatch, caplog, plain: bool, change: str, share: str) -> None:  # noqa: F811
    """A known base in a coding sequence is a "coding base" only where REF isn't the genome's. By a sidecar's digests that is another genome build; a plain
    file's IDs may only name the alleles the other way round."""
    synthetic, client = workspace
    config = _plain(synthetic, {"A": BEAGLE, "B": BEAGLE}).raw if plain else synthetic.raw
    run = _opened(WorkspaceConfig.from_mapping(config), client)

    def coding(store) -> None:
        table = store.variant_table
        said = np.where(table.annotations[REPLACED_BASE] > 0, GENE_CHANGES.index(change), GENE_CHANGES.index("outside exons"))
        store.variant_table = dataclasses.replace(table, annotations=table.annotations | {"gene_change": said})

    monkeypatch.setattr(genes, "add_gene_columns", coding)
    caplog.set_level("INFO")
    with final_store(run) as store:
        if change == "coding base" and not plain:
            with pytest.raises(ValueError, match="another genome build"):
                with_genes(run, store)
        else:
            with_genes(run, store)
    assert f"the bases of 4 of 4 records with one letter for one are known; in coding sequences {share} have the genome's as REF" in caplog.text
