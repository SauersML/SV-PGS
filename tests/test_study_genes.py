"""What a run's fit is told of the genes that its records change."""
from __future__ import annotations

import gzip

import numpy as np
import pytest

from all_of_us.config import WorkspaceConfig
from all_of_us.direct_sv import ROW_SOURCE, final_store
from all_of_us.genes import with_genes
from all_of_us.pipeline import run_pipeline
from all_of_us.run import Run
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
    run = _opened(WorkspaceConfig.from_mapping(_plain(synthetic, {"A": tool, "B": tool}).raw), client)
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
