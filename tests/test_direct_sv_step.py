"""The directly called structural variants: their rows, and what stops them."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from all_of_us import direct_sv as direct_sv_step
from all_of_us import measurement_model
from all_of_us.config import ARMS, WorkspaceConfig
from all_of_us.gatksv_store_rows import gatksv_block_rows
from all_of_us.pipeline import run_pipeline
from all_of_us.run import STEP_NAMES
from sv_pgs.dosage_store import DosageStore, VARIANT_CLASS_LEGEND
from tests.workspace import (  # noqa: F401 (fixtures)
    BUDGET,
    CHROMOSOMES,
    GATKSV_QUALITY,
    GATKSV_RECORDS,
    RECORDS,
    TRUTH,
    _Recorder,
    _bindings,
    _completed_at,
    _identifier,
    _info,
    _research_of,
    _sequencing_names,
    before_the_fit,
    fitting,
    workspace,
)


def _store_research_ids() -> list[str]:
    """Each store sample's research ID in store column order: the imputed halves' through the crosswalk, then TRUTH."""
    return [_research_of(name) for half in _sequencing_names() for batch in half for name in batch] + list(TRUTH)


def _fills_of_two_groups(values: np.ndarray, parity: np.ndarray) -> np.ndarray:
    """What a person without a call (NaN) gets in each of two groups: its called mean drawn towards the common one. For two groups
    the variance between them that accounts for their means' distance has this closed form."""
    called = [values[(parity == group) & np.isfinite(values)] for group in (0, 1)]
    means = np.array([own.mean() for own in called])
    errors = np.concatenate(called).var() / np.array([own.size for own in called])
    between = max(((means[0] - means[1]) ** 2 - errors.sum()) / 2.0, 0.0)
    common = np.average(means, weights=1.0 / (between + errors))
    return common + between / (between + errors) * (means - common)


def test_a_gatksv_call_set_adds_direct_rows_that_only_with_sv_fits(fitting) -> None:
    """The direct read-based channel on the dry-run cohort: every kept GATK-SV record a store row in coordinate order,
    filled no-calls, its reported r^2 from its calls' and fills' errors, left out of snv_indel and fitted by
    with_sv, and carried by the effects tables with its class and length; a rerun skips every completed step."""
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "direct_sv": {"gatksv_calls": synthetic.gatksv_pattern}})
    recorder = _Recorder()
    # Two threads: the chromosomes are merged in two processes.
    summaries = run_pipeline(config, _bindings(recorder, client), dataclasses.replace(BUDGET, cpu_threads=2), through="effects")
    run = config.run_directory
    direct = summaries["direct_sv"]
    kept = [record for record in GATKSV_RECORDS if record[3] in ("PASS", "MULTIALLELIC")]
    assert direct["store"] == "direct_sv/store" and direct["measurement_model"] == "direct_sv/measurement_model.npz"
    assert direct["direct_rows"] == len(kept) * len(CHROMOSOMES)
    assert direct["skipped_records"] == {"FILTER UNRESOLVED": len(CHROMOSOMES), "FILTER HIGH_NCR": len(CHROMOSOMES)}
    # The insertion is imputed record 8's own event: it pairs one to one and fills its no-calls from that DS.
    assert direct["pairs"] == len(CHROMOSOMES) and direct["filled_from_paired_imputed_ds"] == len(CHROMOSOMES)
    assert direct["pairs_in_conflict"] == 0
    assert direct["reliability_rules"]["hard_call"] == 3 * len(CHROMOSOMES) and direct["reliability_rules"]["copy_number_quality"] == len(CHROMOSOMES)
    certificate = json.loads((run / "direct_sv" / "certificate.json").read_text())
    assert "hard-call ALT count" in certificate["reliability_source"] and "CNQ" in certificate["reliability_source"]

    store_ids = _store_research_ids()
    parity = np.array([int(person) % 2 for person in store_ids])
    with DosageStore.open(run / "store" / "store") as before, DosageStore.open(run / "direct_sv" / "store") as after:
        table = after.variant_table
        assert after.n_variants == before.n_variants + direct["direct_rows"]
        assert after.manifest_attributes["direct_calls"]["rows"] == direct["direct_rows"]
        assert after.manifest_attributes["half_measurements"] == before.manifest_attributes["half_measurements"]
        assert table.annotation_legends["row_source"] == ("imputed", "direct")
        is_direct = np.asarray(table.annotations["row_source"]) == 1
        # Each direct row after the imputed records at its POS: on chr21, after record 0 (POS 1000) and record 8 (POS 6000).
        assert np.flatnonzero(is_direct[: len(RECORDS) + len(kept)]).tolist() == [1, 10, 11, 12]
        assert np.all(np.diff(table.position[: len(RECORDS) + len(kept)]) >= 0)
        # The imputed records keep their codes, classes and annotations.
        np.testing.assert_array_equal(after.read_codes(0, after.n_variants)[~is_direct], before.read_codes(0, before.n_variants))
        np.testing.assert_array_equal(table.variant_class[~is_direct], before.variant_table.variant_class)
        np.testing.assert_array_equal(table.annotations["sv_length"][~is_direct], before.variant_table.annotations["sv_length"])
        rows = np.flatnonzero(is_direct)[: len(kept)]
        assert [VARIANT_CLASS_LEGEND[code] for code in table.variant_class[rows]] == ["deletion", "insertion", "copy_number", "duplication"]
        assert table.annotations["sv_length"][rows].tolist() == [300.0, 52.0, 5000.0, 40.0]
        assert table.variant_ids(rows) == [f"{record[1]}_chr21" for record in kept]
        # The pair is one unbreakable group with imputed record 8.
        assert table.group_first[rows[1]] == table.group_first[9]
        codes = after.read_codes(0, after.n_variants)[rows]
        for row, (_position, _identifier, _alt, _filter, _info, kind) in enumerate(kept):
            record = GATKSV_RECORDS.index(kept[row])
            calls = [synthetic.gatksv_calls.get(("chr21", person), (None,) * len(GATKSV_RECORDS))[record] for person in store_ids]
            called = np.array([value is not None for value in calls])
            values = np.array([0 if value is None else value for value in calls])
            unit = int(table.codes_per_unit[rows[row]])
            # A called entry is stored exactly; a copy number at floor(254 / its largest called copy number) per copy.
            assert unit == (254 // values[called].max() if kind == "copy_number" else 127)
            np.testing.assert_array_equal(codes[row][called], values[called] * unit)
            if kind != "paired":
                # An unpaired record's no-calls, absent people's included.
                for group, fill in enumerate(_fills_of_two_groups(np.where(called, values, np.nan), parity)):
                    np.testing.assert_array_equal(codes[row][~called & (parity == group)], int(np.floor(fill * unit + 0.5)))
        assert int(table.value_origin[rows[2]]) == -2
        # The reported r^2: the filled row's variance within the groups, of which the calls' error (CNQ; none for a hard
        # call) is no part of the genotype's, against the fills' error (their group's called variance, shrunk to the pooled
        # one by its sampling error, less the calls' error). A paired record's DS adds to it.
        reported = np.load(run / "direct_sv" / "rows" / "chr21.npz")["reported_reliability"]
        for row, record in enumerate(kept):
            calls = [synthetic.gatksv_calls.get(("chr21", person), (None,) * len(GATKSV_RECORDS))[GATKSV_RECORDS.index(record)] for person in store_ids]
            values = np.array([np.nan if value is None else value for value in calls])
            miscall = 10.0 ** (-GATKSV_QUALITY / 10.0) if record[-1] == "copy_number" else 0.0
            called = [values[(parity == group) & np.isfinite(values)] for group in (0, 1)]
            missing = np.array([np.count_nonzero((parity == group) & ~np.isfinite(values)) for group in (0, 1)])
            squares = [own.size * own.var() for own in called]
            counted = sum(own.size for own in called)
            pooled = sum(squares) / (counted - 2)
            fourth = sum(np.sum((own - own.mean()) ** 4) for own in called) / counted
            variances = np.array([own.var(ddof=1) for own in called])
            noise = (fourth - pooled**2) / np.array([own.size for own in called])
            between = max(variances.var(ddof=1) - noise.mean(), 0.0)
            unexplained = missing @ np.maximum(pooled + between / (between + noise) * (variances - pooled) - miscall, 0.0)
            filled = np.where(np.isfinite(values), values, _fills_of_two_groups(values, parity)[parity])
            signal = sum(np.count_nonzero(parity == group) * filled[parity == group].var() for group in (0, 1))
            shared = signal - counted * miscall
            expected = shared**2 / (signal * (shared + unexplained))
            if record[-1] == "paired":
                assert expected < reported[row] <= 1.0
            else:
                assert reported[row] == pytest.approx(expected)

    # snv_indel leaves every direct row out, the 40 bp duplication included; with_sv fits them.
    model = measurement_model.MeasurementModel.load(run / "direct_sv" / "measurement_model.npz")
    imputed_model = measurement_model.MeasurementModel.load(run / "measurement" / "measurement_model.npz")
    np.testing.assert_array_equal(model.log_reliability[~is_direct], imputed_model.log_reliability)
    assert np.all(np.isfinite(model.log_reliability[is_direct]))
    arms = set()
    for call in recorder.fit_calls:
        assert call.log_variance_offset.shape == (is_direct.shape[0],)
        arm = "snv_indel" if np.all(np.isneginf(call.log_variance_offset[is_direct])) else "with_sv"
        arms.add(arm)
        if arm == "with_sv":
            np.testing.assert_array_equal(call.log_variance_offset, model.log_reliability)
    assert arms == set(ARMS)
    for trait in ("atrial_fibrillation", "total_bilirubin"):
        for arm in ARMS:
            effects = pd.read_csv(run / "effects" / f"{trait}.{arm}.tsv.gz", sep="\t")
            own = effects[effects["row_source"] == "direct"]
            if arm == "snv_indel":
                assert own.empty
            else:
                assert set(own["variant_class"]) == {"deletion", "insertion", "copy_number", "duplication"}
                assert set(own["length"]) == {300.0, 52.0, 5000.0, 40.0}

    # A rerun skips every completed step.
    finished = {step: _completed_at(run, step) for step in STEP_NAMES[: STEP_NAMES.index("effects") + 1]}
    rerun = _Recorder()
    run_pipeline(config, _bindings(rerun, client), BUDGET, through="effects")
    assert {step: _completed_at(run, step) for step in finished} == finished and not rerun.fit_calls


def test_a_null_direct_sv_adds_no_row_and_says_so(fitting) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "direct_sv": None})
    summaries = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="direct_sv")
    direct = summaries["direct_sv"]
    assert direct["direct_rows"] == 0 and direct["store"] == "store/store"
    assert direct["measurement_model"] == "measurement/measurement_model.npz" and "direct_sv is null" in direct["gatksv_calls"]
    certificate = json.loads((config.run_directory / "direct_sv" / "certificate.json").read_text())
    assert certificate["gatksv_calls"] == direct["gatksv_calls"] and not (config.run_directory / "direct_sv" / "store").exists()


@pytest.mark.parametrize("contradicting", [CHROMOSOMES[:1], CHROMOSOMES])
def test_direct_sv_stops_where_most_pairs_contradict_their_rows_r2(workspace, monkeypatch, contradicting) -> None:
    """Each chromosome has one pair: a single contradiction is counted, and more than half of all pairs stop the step."""
    synthetic, client = workspace
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "direct_sv": {"gatksv_calls": synthetic.gatksv_pattern}})
    built = gatksv_block_rows

    def block_rows(gatksv, imputed, groups):
        rows, evidence = built(gatksv, imputed, groups)
        assert np.all(evidence.conflicts < 1.0)
        return rows, dataclasses.replace(evidence, conflicts=evidence.conflicts + 6.0 * (gatksv.chromosomes[0] in contradicting))

    monkeypatch.setattr(direct_sv_step, "gatksv_block_rows", block_rows)
    if contradicting == CHROMOSOMES:
        with pytest.raises(ValueError, match="2 of the 2 rows that have an imputed record of the same SV"):
            run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="direct_sv")
    else:
        direct = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="direct_sv")["direct_sv"]
        assert (direct["pairs"], direct["pairs_in_conflict"]) == (2, 1)


def test_direct_sv_takes_the_call_sets_path_pattern_and_nothing_else(workspace) -> None:
    synthetic, _client = workspace
    for named in ({}, {"gatksv_calls": synthetic.gatksv_pattern, "copy_numbers": "calls.tsv"}):
        with pytest.raises(ValueError, match="names gatksv_calls and nothing else"):
            WorkspaceConfig.from_mapping({**synthetic.raw, "direct_sv": named})
    for calls in ("calls.vcf.gz", None):
        with pytest.raises(ValueError, match=r"over \{chromosome\}"):
            WorkspaceConfig.from_mapping({**synthetic.raw, "direct_sv": {"gatksv_calls": calls}})
    # A missing direct_sv says where the CDR keeps the call set.
    with pytest.raises(ValueError, match=r"AoU_srWGS_SV\.v8\.\{chromosome\}\.vcf\.gz"):
        WorkspaceConfig.from_mapping({key: value for key, value in synthetic.raw.items() if key != "direct_sv"})
