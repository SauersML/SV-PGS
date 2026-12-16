"""Step ``store``: the dosage store from the imputed batches."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import multiprocessing
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from all_of_us.config import WorkspaceConfig
from all_of_us.run import Run, StepPart, each, genotype_file_fingerprint, json_digest, remove_own, write_json, write_marker
from all_of_us.samples import Samples, header_samples, read_samples
from all_of_us.sites import (
    ChromosomeSites,
    GeneIntervals,
    plain_chromosome_sites,
    popped_chromosome_sites,
    read_gene_annotation,
    read_tandem_repeats,
    store_core_spans,
    store_group_first,
    store_variant_classes,
    strata_complexity_legend,
    strata_manifest,
)
from sv_pgs._typing import I64Array
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.content_identity import bytes_digest
from sv_pgs.copy_number import allele_count_decode
from sv_pgs.dosage_store import (
    DosageStore,
    HalfSamples,
    VariantTable,
    chromosome_number,
    dosage_array_directory,
    sites_md5,
    statistic_column_directory,
    write_column,
    write_variant_columns,
)
from sv_pgs.feature_identity import IDENTITY_FILE, chromosome_identity
from sv_pgs.store_converter import (
    ExpectedSites,
    TrLoci,
    assemble_half,
    decode_called_batch,
    encoding_flattened,
    gene_overlap,
    no_call_fill,
    tr_loci,
    write_store_manifest,
)
from sv_pgs.units import sync


@dataclass(frozen=True, slots=True)
class _DecodeTask:
    half: int
    batch: int
    path: Path
    decoder: Callable[..., Any]
    groups: I64Array
    codes_path: Path
    statistics_path: Path

    @property
    def called(self) -> bool:
        return self.decoder is decode_called_batch


_DECODER: dict[str, Any] = {}


def _start_decoder(expected: ExpectedSites, group_count: int) -> None:
    _DECODER.update(expected=expected, group_count=group_count)


def _decode(task: _DecodeTask) -> None:
    """Decode one batch file and write its codes, then its statistics, whose presence marks the batch done."""
    decoded = task.decoder(task.path, _DECODER["expected"], task.groups, _DECODER["group_count"], task.codes_path)
    temporary = task.statistics_path.with_name(task.statistics_path.stem + ".partial.npz")
    np.savez(
        temporary,
        group_sums=decoded.group_sums,
        group_counts=decoded.group_counts,
        zeroed=decoded.zeroed,
        unmatched_low=decoded.unmatched_low,
        no_calls=decoded.no_calls,
        sample_ids=np.array(decoded.sample_ids),
        reported_info=decoded.reported_info,
        sites_md5=np.array(decoded.sites_md5),
        dosage_range=decoded.dosage_range,
        code_range=decoded.code_range,
    )
    sync(task.codes_path, temporary)
    os.replace(temporary, task.statistics_path)


def _decode_all(tasks: Sequence[_DecodeTask], expected: ExpectedSites, group_count: int, budget: ComputeBudget) -> None:
    """Decode every batch whose statistics are not written yet, one process per CPU thread."""
    pending = [task for task in tasks if not task.statistics_path.is_file()]
    if not pending:
        return
    workers = min(budget.cpu_threads, len(pending))
    if workers == 1:
        _start_decoder(expected, group_count)
        for task in pending:
            _decode(task)
        return
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=_start_decoder, initargs=(expected, group_count)
    ) as pool:
        list(pool.map(_decode, pending))


def _decode_tasks(
    config: WorkspaceConfig, directory: Path, chromosome: str, samples: Samples, decoder: Callable[..., Any]
) -> list[_DecodeTask]:
    """Every batch file of the chromosome, each imputed batch decoded by ``decoder`` and the long-read calls by
    ``decode_called_batch``."""
    batches = directory / "batches" / chromosome
    batches.mkdir(parents=True, exist_ok=True)
    tasks = []
    for half_index, half in enumerate(config.imputed_halves):
        start = 0
        for batch_index, batch in enumerate(half.batches):
            path = half.path(chromosome, batch)
            width = len(header_samples(path))
            tasks.append(
                _DecodeTask(
                    half_index, batch_index, path, decoder, samples.groups[half_index][start : start + width],
                    batches / f"half{half_index}.batch{batch_index}.npy", batches / f"half{half_index}.batch{batch_index}.statistics.npz",
                )
            )
            start += width
    if config.truth_calls is not None:
        half_index = len(config.imputed_halves)
        tasks.append(
            _DecodeTask(
                half_index, 0, config.truth_path(chromosome), decode_called_batch, samples.groups[half_index],
                batches / f"half{half_index}.batch0.npy", batches / f"half{half_index}.batch0.statistics.npz",
            )
        )
    return tasks


def _chromosome_arrays(root: Path, chromosome: str, half_count: int) -> list[Path]:
    """The folders of the store at ``root`` that hold a chromosome's arrays."""
    halves = [
        directory for half_index in range(half_count)
        for directory in (dosage_array_directory(root, half_index, chromosome), statistic_column_directory(root, half_index, chromosome, "sum_code").parent)
    ]
    return [*halves, root / "variants" / chromosome, root / "loci" / chromosome]


def clear_chromosome(root: Path, chromosome: str, half_count: int, owner: Path) -> None:
    """Remove a chromosome's store arrays left by an interrupted attempt, so it is written again from the start."""
    for directory in _chromosome_arrays(root, chromosome, half_count):
        remove_own(directory, owner)


def record_chromosome(directory: Path, chromosome: str, half_count: int, fact: Mapping[str, Any], beside: Sequence[str]) -> None:
    """Write the fact file that marks a chromosome of the step in ``directory`` done, after its arrays and the files the step wrote
    ``beside`` the store are on the disk."""
    sync(*_chromosome_arrays(directory / "store", chromosome, half_count), *(directory / name for name in beside))
    write_json(directory / "chromosomes" / f"{chromosome}.json", fact)


def _write_loci(root: Path, chromosome: str, loci: TrLoci) -> None:
    """The chromosome's TR loci table."""
    for name, values in (
        ("tr_start", loci.starts),
        ("tr_end", loci.ends),
        ("n_intervals", loci.interval_counts),
        ("n_records", loci.record_counts),
        ("n_dlen_nonzero", loci.length_changing_record_counts),
    ):
        write_column(root / "loci" / chromosome / name, np.asarray(values, dtype=np.int64))


def _gather_calibration(tasks: Sequence[_DecodeTask], samples: Samples, directory: Path, chromosome: str) -> None:
    """Every calibration pair's stored imputed codes and long-read codes, the latter before any no-call fill
    (MISSING_CODE marks a no-call), read from the decoded batches in one pass over each batch."""
    if not samples.pairs:
        return
    by_half: dict[int, list[_DecodeTask]] = {}
    for task in tasks:
        by_half.setdefault(task.half, []).append(task)
    record_count = int(np.load(tasks[0].codes_path, mmap_mode="r").shape[0])
    dosage = np.empty((record_count, len(samples.pairs)), dtype=np.uint8)
    truth = np.empty((record_count, len(samples.pairs)), dtype=np.uint8)
    truth_codes = np.load(by_half[len(samples.halves) - 1][0].codes_path, mmap_mode="r")
    truth[:] = truth_codes[:, [pair.truth_column for pair in samples.pairs]]
    for half_index, half_tasks in by_half.items():
        if half_index == len(samples.halves) - 1:
            continue
        start = 0
        for task in half_tasks:
            codes = np.load(task.codes_path, mmap_mode="r")
            wanted = [
                (position, pair.column - start) for position, pair in enumerate(samples.pairs)
                if pair.half == half_index and start <= pair.column < start + codes.shape[1]
            ]
            if wanted:
                dosage[:, [position for position, _column in wanted]] = codes[:, [column for _position, column in wanted]]
            start += codes.shape[1]
    np.savez(directory / "calibration" / f"{chromosome}.npz", dosage=dosage, truth=truth)


def _variant_columns(
    chromosome: str, sites: ChromosomeSites, repeats: tuple[I64Array, I64Array], genes: GeneIntervals
) -> tuple[dict[str, Any], TrLoci]:
    """The chromosome's variant table (``VariantTable``) but for its code sums, and its TR loci: each record's class, length, site
    group and annotations, from its alleles and the reference bases it changes (``store_core_spans``)."""
    positions, records = sites.expected.positions, sites.records
    ref_lengths = np.array([len(ref) for ref in records.refs], dtype=np.int64)
    alt_lengths = np.array([len(alt) for alt in records.alts], dtype=np.int64)
    starts, ends = store_core_spans(positions, records)
    loci = tr_loci(*repeats, starts, ends, alt_lengths - ref_lengths)
    classes, lengths = store_variant_classes(records, positions, loci.record_locus)
    gene_columns = gene_overlap(genes.gene_starts, genes.gene_ends, genes.exon_starts, genes.exon_ends, genes.tss, starts, ends)
    # Every record the driver stores is an ALT count from the imputed batches: its value is code / 127.
    codes_per_unit, value_origin = allele_count_decode(positions.shape[0])
    encoded_ids = [identifier.encode() for identifier in sites.expected.identifiers]
    return {
        "chromosome": np.full(positions.shape[0], chromosome_number(chromosome), dtype=np.int8),
        "position": positions,
        "genetic_position_cm": records.genetic_position_cm,
        "ref_length": ref_lengths.astype(np.int32),
        "alt_length": alt_lengths.astype(np.int32),
        "variant_class": classes,
        "codes_per_unit": codes_per_unit,
        "value_origin": value_origin,
        "group_first": store_group_first(sites.bubble, positions, classes, loci.record_locus),
        "annotations": {**sites.annotations, "tr_locus": loci.record_locus.astype(np.uint32), "sv_length": lengths, **gene_columns},
        "annotation_legends": dict(sites.annotation_legends),
        "id_bytes": np.frombuffer(b"".join(encoded_ids), dtype=np.uint8),
        "id_offsets": np.concatenate([[0], np.cumsum([len(identifier) for identifier in encoded_ids])]).astype(np.int64),
    }, loci


def _decoded_statistics(tasks: Sequence[_DecodeTask], samples: Samples, chromosome: str, sites_md5: str) -> list[Any]:
    """Each decoded batch's statistics, once every half's batches list its manifest's samples and every imputed batch has
    ``sites_md5``."""
    statistics = [np.load(task.statistics_path) for task in tasks]
    for half_index, half in enumerate(samples.halves):
        decoded_names = tuple(name for task, values in zip(tasks, statistics) if task.half == half_index for name in values["sample_ids"].tolist())
        if decoded_names != half.names:
            raise ValueError(f"{chromosome}: half {half_index}'s batches list other samples than its manifest.")
    for task, values in zip(tasks, statistics):
        if not task.called and str(values["sites_md5"]) != sites_md5:
            raise ValueError(f"{task.path}: its records' site lines differ from the site list's; every imputed batch holds the same records in order.")
    return statistics


def _convert_chromosome(
    run: Run, directory: Path, root: Path, chromosome: str, samples: Samples, repeats: Mapping[str, tuple[I64Array, I64Array]],
    genes: Mapping[str, GeneIntervals], complexity_legend: tuple[str, ...] | None,
) -> dict[str, Any]:
    """Decode a chromosome's batches and write its codes, variant table and loci into the store, and its no-call fills, reported r^2
    and calibration pairs beside it. Returns what the store step reports of it."""
    config = run.config
    sites = plain_chromosome_sites(config, chromosome) if config.popped is None else popped_chromosome_sites(config.popped, config, chromosome, complexity_legend)
    columns, loci = _variant_columns(chromosome, sites, repeats[chromosome], genes[chromosome])
    tasks = _decode_tasks(config, directory, chromosome, samples, sites.decoder)
    _decode_all(tasks, sites.expected, len(samples.legend), run.budget)
    statistics = _decoded_statistics(tasks, samples, chromosome, sites.sites_md5)
    fill = no_call_fill(sum(values["group_sums"] for values in statistics), sum(values["group_counts"] for values in statistics))
    np.save(directory / "fill" / f"{chromosome}.npy", fill)
    # Descriptive sample-weighted batch quality, NOT pooled IMPUTE INFO (its denominator is not additive). Each
    # above 1 (Minimac4's R2, a variance ratio, exceeds it) set to 1 and counted in the facts.
    imputed = [(len(values["sample_ids"]), values["reported_info"]) for task, values in zip(tasks, statistics) if not task.called]
    np.save(
        directory / "reported" / f"{chromosome}.npy", sum(width * np.minimum(info, 1.0) for width, info in imputed) / sum(width for width, _info in imputed)
    )
    sums, squares = map(sum, zip(*(
        assemble_half(
            root, half_index, chromosome, [np.load(task.codes_path, mmap_mode="r") for task in tasks if task.half == half_index],
            samples.groups[half_index], None, fill, codec=config.codec, threads=run.budget.cpu_threads,
        )
        for half_index in range(len(samples.halves))
    )))
    _gather_calibration(tasks, samples, directory, chromosome)
    table = VariantTable(**columns, sum_code=sums.astype(np.uint64), sum_code2=squares.astype(np.uint64))
    record_count = table.position.shape[0]
    write_variant_columns(root, chromosome, table, slice(0, record_count))
    _write_loci(root, chromosome, loci)
    return {
        "feature_identity": chromosome_identity(
            genome_build=config.genome_build, chromosome=chromosome, positions=table.position,
            refs=sites.records.refs, alts=sites.records.alts, identifiers=sites.expected.identifiers,
            ends=sites.records.ends, sv_types=sites.records.sv_types, sv_lengths=sites.records.sv_lengths,
            codes_per_unit=table.codes_per_unit, value_origin=table.value_origin,
        ),
        "records": record_count,
        "sites_md5": sites_md5(table.position, table.ref_length, table.alt_length),
        "background_zeroed": int(sum(int(values["zeroed"].sum()) for values in statistics)),
        "no_calls": int(sum(int(values["no_calls"].sum()) for values in statistics)),
        # Records whose dosages vary but whose 8-bit codes do not (DS 0.001-0.003 all store as 0): stored monomorphic.
        "encoding_flattened": int(encoding_flattened([values["dosage_range"] for values in statistics], [values["code_range"] for values in statistics]).shape[0]),
        "reported_r2_above_one": int(sum(int((info > 1.0).sum()) for _width, info in imputed)),
        "reported_r2_largest": max(float(info.max(initial=0.0)) for _width, info in imputed),
        **sites.facts,
    }


def store_inputs(config: WorkspaceConfig) -> Any:
    popped = config.popped
    tandem_repeats, gene_annotation = each(bytes_digest, [config.tandem_repeats, config.gene_annotation])
    return {
        "input": "plain" if popped is None else "popped",
        "genome_build": config.genome_build,
        "chromosomes": config.chromosomes,
        "halves": [
            (half.label, half.batches, each(genotype_file_fingerprint, [half.path(chromosome, batch) for chromosome in config.chromosomes for batch in half.batches]))
            for half in config.imputed_halves
        ],
        "truth": None if config.truth_calls is None else each(genotype_file_fingerprint, [config.truth_path(chromosome) for chromosome in config.chromosomes]),
        "strata": None if popped is None else each(bytes_digest, [strata_manifest(popped.strata_directory, chromosome) for chromosome in config.chromosomes]),
        "bubble_split": None if popped is None else each(genotype_file_fingerprint, [popped.bubble_split_path(chromosome) for chromosome in config.chromosomes]),
        "genetic_map": None if config.genetic_map is None else each(bytes_digest, [config.genetic_map_path(chromosome) for chromosome in config.chromosomes]),
        "tandem_repeats": tandem_repeats,
        "gene_annotation": gene_annotation,
        "codec": config.codec,
        "samples": _store_sample_layout(config),
    }


def _store_sample_layout(config: WorkspaceConfig) -> str:
    """A digest of what the store reads of the samples step: each half's typed manifest, its samples' ancestry groups and the
    calibration pairs. The store depends on these alone, so new folds, a new seed or another relatedness file does not rebuild
    it."""
    directory = config.run_directory / "samples"
    record = json.loads((directory / "samples.json").read_text(encoding="utf-8"))
    return json_digest({
        "halves": record["halves"],
        "groups": record["groups"],
        "calibration_pairs": record["calibration_pairs"],
        "group_files": [bytes_digest(directory / f"groups_half{index}.npy") for index in range(len(record["halves"]))],
    })


def _store_gates(config: WorkspaceConfig, facts: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """The MANIFEST's gate results, each saying what it checked: G4 only where a batch file writes GP, the strata md5s
    only for popped input, and the reported r^2 values above 1 that were set to 1."""
    checked = sum(fact["probability_checked_batches"] for fact in facts)
    batch_files = sum(fact["imputed_batches"] for fact in facts)
    above_one = sum(fact["reported_r2_above_one"] for fact in facts)
    strata = "PASS" if config.popped is not None else "NOT_APPLICABLE: plain input has no strata sidecar"
    return {
        "G2_lockstep": "PASS",
        "G4_format": "PASS" if checked == batch_files else (
            f"NOT_CHECKED on {batch_files - checked} of {batch_files} imputed batch files, which write no FORMAT/GP; PASS on the other {checked}"
        ),
        "strata_sites_md5": strata,
        "strata_ids_md5": strata,
        "reported_r2": "PASS" if above_one == 0 else (
            f"TRUNCATED: {above_one} reported r^2 values above 1 (largest {max(fact['reported_r2_largest'] for fact in facts):.6g}) set to 1"
        ),
    }


def finish_store(config: WorkspaceConfig, root: Path, facts: Sequence[Mapping[str, Any]], halves: tuple[HalfSamples, ...], **manifest: Any) -> None:
    """Write the feature identities and the ``manifest`` of the store at ``root`` from its chromosomes' ``facts``, and open it: its
    samples are ``halves``."""
    write_json(root / IDENTITY_FILE, {chromosome: fact["feature_identity"] for chromosome, fact in zip(config.chromosomes, facts)})
    write_store_manifest(
        root, chromosomes=config.chromosomes, record_counts=[fact["records"] for fact in facts], chromosome_sites_md5=[fact["sites_md5"] for fact in facts],
        half_sample_counts=[len(half.names) for half in halves], half_samples=halves, **manifest,
    )
    with DosageStore.open(root) as store:
        if store.half_samples() != halves:
            raise ValueError("the written store's sample manifests differ from those it was made of.")


def chromosome_facts(directory: Path, chromosomes: Sequence[str]) -> list[dict[str, Any]]:
    """The fact file of each chromosome of the step in ``directory`` (``record_chromosome``)."""
    return [json.loads((directory / "chromosomes" / f"{chromosome}.json").read_text(encoding="utf-8")) for chromosome in chromosomes]


def store_step(run: Run, directory: Path) -> dict[str, Any]:
    """The dosage store, with its variant table, from popped BCFs checked against their strata sidecar, or from plain imputed
    VCF/BCFs checked against the first batch's records."""
    config = run.config
    samples = read_samples(run)
    root = directory / "store"
    for subdirectory in ("chromosomes", "fill", "calibration", "reported"):
        (directory / subdirectory).mkdir(exist_ok=True)
    repeats = read_tandem_repeats(config.tandem_repeats)
    genes = read_gene_annotation(config.gene_annotation)
    # Both must name the store's chromosomes as it does: from one that writes "21" no record would have a locus or a gene.
    for name, table in (("tandem_repeats", repeats), ("gene_annotation", genes)):
        absent = [chromosome for chromosome in config.chromosomes if chromosome not in table]
        if absent:
            raise ValueError(f"{name} has no record on {absent}; its chromosomes are named {sorted(table)[:3]}..., the store's {list(config.chromosomes[:3])}...")
    complexity_legend = None if config.popped is None else strata_complexity_legend(config.popped.strata_directory, config.chromosomes)
    # A store shard (run.store_chromosomes) converts its own chromosomes and leaves the rest to the shards that hold them;
    # the run that finds every chromosome converted (the run mirror carries each shard's to it) writes the store.
    for chromosome in config.chromosomes if run.store_chromosomes is None else run.store_chromosomes:
        done = directory / "chromosomes" / f"{chromosome}.json"
        if not done.is_file():
            clear_chromosome(root, chromosome, len(samples.halves), directory)
            fact = _convert_chromosome(run, directory, root, chromosome, samples, repeats, genes, complexity_legend)
            beside = [f"fill/{chromosome}.npy", f"reported/{chromosome}.npy", *([f"calibration/{chromosome}.npz"] if samples.pairs else [])]
            record_chromosome(directory, chromosome, len(samples.halves), fact, beside)
            write_marker(config, "store", f"converted-{chromosome}")
        # Also where an earlier run was stopped after it wrote the record: what stays here is a part of the finished store.
        remove_own(directory / "batches" / chromosome, directory)
    remaining = [chromosome for chromosome in config.chromosomes if not (directory / "chromosomes" / f"{chromosome}.json").is_file()]
    if remaining:
        raise StepPart(f"the store holds {len(config.chromosomes) - len(remaining)} of its chromosomes; {remaining} are another shard's.")
    facts = chromosome_facts(directory, config.chromosomes)
    measurements = ["imputed_dosage"] * len(config.imputed_halves) + (["long_read_calls"] if config.truth_calls is not None else [])
    gates = _store_gates(config, facts)
    finish_store(config, root, facts, samples.halves, half_measurements=measurements, gates=gates, recalibrated=False)
    return {
        "input": "plain" if config.popped is None else "popped",
        "records": int(sum(fact["records"] for fact in facts)),
        "halves": measurements,
        "recalibrated": False,
        "background_zeroed": int(sum(fact["background_zeroed"] for fact in facts)),
        "no_calls": int(sum(fact["no_calls"] for fact in facts)),
        "encoding_flattened": int(sum(fact["encoding_flattened"] for fact in facts)),
        "gates": gates,
        "genetic_position": {chromosome: fact["genetic_position"] for chromosome, fact in zip(config.chromosomes, facts)},
        "reported_r2_fields": sorted({field for fact in facts for field in fact["reported_r2_fields"]}),
        "reported_r2_above_one": int(sum(fact["reported_r2_above_one"] for fact in facts)),
    }
