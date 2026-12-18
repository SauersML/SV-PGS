"""The samples and store steps, and which records a fit reads."""
from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from all_of_us import store as store_step
from all_of_us.config import WorkspaceConfig
from all_of_us.direct_sv import direct_sv_inputs
from all_of_us.fit import fit_filtered
from all_of_us.measurement import _group_code_moments
from all_of_us.mirror import push
from all_of_us.pipeline import run_pipeline
from all_of_us.run import COMPLETE_FILE, Run
from all_of_us.samples import samples_inputs
from all_of_us.sites import StrataSites, path_counts, read_tandem_repeats, store_group_first, strata_manifest
from all_of_us.store import store_inputs
from all_of_us.store_converter import tr_loci
from sv_pgs import finished
from sv_pgs.config import VariantClass
from sv_pgs.dosage_store import DosageStore, VARIANT_CLASSES, VariantTable
from sv_pgs.finished import AWAY, away, tree_digest
from sv_pgs.function_annotations import GENE_CHANGES
from tests.directory_remote import DirectoryRemote
from tests.workspace import (  # noqa: F401 (fixtures)
    BUDGET,
    CHROMOSOMES,
    HALVES,
    RECORDS,
    _Recorder,
    _bindings,
    _two_counts_and_three_copy_numbers,
    _write_inputs,
    before_the_fit,
    fitting,
    workspace,
)

NO_FLOOR = (0.0, 0.0)
"""Every record's least frequency and r^2, so all of them stay."""


def test_a_sidecar_that_disagrees_with_the_popped_records_stops_the_store(workspace) -> None:
    synthetic, client = workspace
    manifest = synthetic.root / "strata" / "chr22.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "ids_md5": "0" * 32}))
    with pytest.raises(ValueError, match="md5"):
        run_pipeline(WorkspaceConfig.from_mapping(synthetic.raw), _bindings(_Recorder(), client), BUDGET, through="store")


def test_store_shards_on_their_own_disks_meet_in_the_mirror_and_make_the_store_one_run_makes(workspace, monkeypatch) -> None:
    """A fan-out store job's tasks (store_shard) start on new disks from one mirror, each converts its chromosome and
    pushes it without completing the step; the next job writes from the mirror the store that a single run writes
    and converts nothing again."""
    synthetic, client = workspace
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    run = config.run_directory
    whole = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="store")
    # Every file but the completion record, whose time differs (its summary is compared).
    tree = lambda root: {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file() and path.name != COMPLETE_FILE}
    expected = tree(run / "store")
    shutil.rmtree(run)
    remote = DirectoryRemote(run.with_name("mirror"))
    run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="samples")
    push(run, remote)
    shutil.rmtree(run)
    shards = []
    for shard, chromosome in enumerate(CHROMOSOMES):
        summaries = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="export", store_shard=shard, mirror=remote)
        assert list(summaries) == ["samples"] and not (run / "store" / COMPLETE_FILE).exists()
        assert sorted(path.name for path in (run / "store" / "chromosomes").iterdir()) == [f"{chromosome}.json"]
        shards.append(run.rename(run.with_name(f"shard{shard}")))
    events = {path.name.split("_", 1)[1] for path in config.marker_directory.iterdir()}
    assert {f"store_converted-{chromosome}" for chromosome in CHROMOSOMES} | {"store_part-done"} <= events
    for directory in shards:
        push(directory, remote)
    monkeypatch.setattr(store_step, "_convert_chromosome", lambda *arguments: pytest.fail("a mirrored chromosome was converted again"))
    merged = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="store", mirror=remote)
    assert merged["store"] == whole["store"] and tree(run / "store") == expected
    with pytest.raises(ValueError, match="store_shard"):
        run_pipeline(config, _bindings(_Recorder(), client), BUDGET, store_shard=len(CHROMOSOMES))


def test_codes_that_are_still_away_are_an_error_or_come_when_they_are_read_and_never_read_as_zeros(workspace) -> None:
    """A finished store on new disks. The first machine has to bring all of it to know which store it is; a later one knows that from the mirror, and each
    chromosome's codes come when they are read. A reader that nobody told where they are gets an error that names the chromosome, and codes that
    are not those the mirror's digests name are an error that names the file."""
    synthetic, client = workspace
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="store")
    place, remote = config.run_directory / "store", DirectoryRemote(config.run_directory.with_name("mirror"))
    with DosageStore.open(place / "store") as store:
        expected, digest = store.read_codes(0, store.n_variants).copy(), tree_digest(place / "store")
        spans = {chromosome: slice(*store.chromosome_starts[index : index + 2].tolist()) for index, chromosome in enumerate(store.chromosomes)}
    push(config.run_directory, remote)

    def machine() -> Run:
        shutil.rmtree(config.run_directory)
        config.run_directory.mkdir()
        return Run(config, _bindings(_Recorder(), client), BUDGET, {}, mirror=remote)

    run = machine()
    with DosageStore.open(run.output("store", codes=False) / "store") as store:
        for chromosome, span in spans.items():
            with pytest.raises(FileNotFoundError, match=chromosome):
                store.read_codes(span.start, span.stop)
    with pytest.raises(FileNotFoundError, match="has no digest without"):
        tree_digest(place / "store")
    assert list(run.arriving("store", list(spans))) == list(spans)
    assert tree_digest(place / "store") == digest and not (place / AWAY).exists()

    first = machine()
    with first.open_store("store/store") as store:
        assert not (place / AWAY).exists()
    first.close()

    later, last = machine(), list(spans)[-1]
    with later.open_store("store/store") as store:
        assert len(away(place)) >= len(spans) and None not in away(place).values() and tree_digest(place / "store") == digest
        push(config.run_directory, remote)  # a step that is here in part takes nothing from the mirror
        np.testing.assert_array_equal(store.read_codes(spans[last].start, spans[last].stop), expected[spans[last]])
        np.testing.assert_array_equal(store.read_codes(0, store.n_variants), expected)
    assert later.output("store") == place and not (place / AWAY).exists() and tree_digest(place / "store") == digest
    later.close()

    another = machine()
    with another.open_store("store/store") as store:
        name = next(name for name in away(place) if last in name)
        changed = config.run_directory.with_name("mirror") / "store" / name
        content = changed.read_bytes()
        changed.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
        with pytest.raises(RuntimeError, match=re.escape(name)):
            store.read_codes(spans[last].start, spans[last].stop)
        assert not (place / name).exists() and name in away(place)
    another.close()


def test_the_code_moments_split_over_threads_are_the_exact_moments_of_each_group_s_columns(fitting) -> None:
    synthetic, client = fitting
    config = WorkspaceConfig.from_mapping(synthetic.raw)
    run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="store")
    with DosageStore.open(config.run_directory / "store" / "store") as store:
        codes = store.read_codes(0, store.n_variants).astype(np.int64)
        columns = np.arange(1, store.n_samples, 2)
        groups = np.arange(columns.shape[0]) % 3
        for threads in (1, 3, 64):
            budget = dataclasses.replace(BUDGET, cpu_threads=threads)
            sums, squares = map(np.concatenate, zip(*(_group_code_moments(store, chromosome, columns, groups, 4, budget) for chromosome in store.chromosomes)))
            for group in range(4):
                values = codes[:, columns[groups == group]]
                assert np.array_equal(sums[:, group], values.sum(axis=1)) and np.array_equal(squares[:, group], (values * values).sum(axis=1))


def test_popped_records_without_info_cm_take_their_genetic_positions_from_the_genetic_map(workspace) -> None:
    """AoU's popped batches declare INFO/CM but carry it on no record: the store interpolates every record's genetic
    position from genetic_map and says so, and stops naming genetic_map where it is null."""
    synthetic, client = workspace
    for label, batches in HALVES:
        for batch, _width in batches:
            for chromosome in CHROMOSOMES:
                path = synthetic.root / label / f"{chromosome}.{batch}.vcf"
                path.write_text(re.sub(r";CM=[0-9.]+", "", path.read_text()))
    with pytest.raises(ValueError, match=r"chr21: the batches' records lack INFO/CM.*genetic_map"):
        run_pipeline(WorkspaceConfig.from_mapping(synthetic.raw), _bindings(_Recorder(), client), BUDGET, through="store")
    (synthetic.root / "maps").mkdir()
    for chromosome in CHROMOSOMES:
        (synthetic.root / "maps" / f"plink.{chromosome}.GRCh38.map").write_text(f"{chromosome} . 0.0 1\n{chromosome} . 20.0 10001\n")
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "genetic_map": str(synthetic.root / "maps" / "plink.{chromosome}.GRCh38.map")})
    summaries = run_pipeline(config, _bindings(_Recorder(), client), BUDGET, through="store")
    assert summaries["store"]["genetic_position"] == {
        chromosome: f"genetic_map plink.{chromosome}.GRCh38.map, as INFO/CM is on 0 of {len(RECORDS)} records" for chromosome in CHROMOSOMES
    }
    with DosageStore.open(config.run_directory / "store" / "store") as store:
        np.testing.assert_allclose(store.variant_table.genetic_position_cm, [0.002 * (position - 1) for position, *_rest in RECORDS] * len(CHROMOSOMES))


def _strata(identifiers, carried, totals) -> StrataSites:
    count = len(identifiers)
    zeros = np.zeros(count, dtype=np.int64)
    return StrataSites(zeros, tuple(identifiers), zeros.astype(np.uint64), zeros, zeros, np.array(carried), np.array(totals), zeros.astype(float), None, "", "")


def test_path_counts_count_only_the_first_kept_paths_and_check_the_sidecar() -> None:
    bubble = [frozenset({"x"})] + [frozenset({"y"})] * 10 + [frozenset({"x", "y"})]
    counts = path_counts(_strata(["x", "y", "z"], [2, 11, 1], [12, 12, 1]), [bubble])
    assert counts.kept.tolist() == [10, 10, 1] and counts.carrying.tolist() == [1, 9, 1] and counts.bubble.tolist() == [0, 0, -1]
    with pytest.raises(ValueError, match="sidecar says"):
        path_counts(_strata(["x"], [3], [12]), [bubble])
    with pytest.raises(ValueError, match="no bubble.split path"):
        path_counts(_strata(["w"], [1], [2]), [bubble])


def test_overlapping_repeats_are_refused_with_the_file_and_chromosome_when_they_are_read(tmp_path: Path) -> None:
    repeats = tmp_path / "repeats.bed"
    repeats.write_text("chr1\t10\t20\nchr2\t5\t9\nchr2\t8\t12\n")
    with pytest.raises(ValueError, match="repeats.bed: intervals on chr2 .*overlap"):
        read_tandem_repeats(repeats)
    repeats.write_text("chr2\t8\t12\nchr2\t5\t8\n")
    assert read_tandem_repeats(repeats)["chr2"][0].tolist() == [5, 8]


def test_a_record_spanning_several_repeats_chains_no_unsplittable_group_past_the_block_cap() -> None:
    """Three repeats of 40 TR indels each with SNVs between them, and one long deletion over all three: the deletion
    is inside no repeat (``tr_loci``), so it is a deletion, not a TR, and bridges nothing; each locus groups its TR
    records alone, and every unsplittable group fits a block cap of one repeat's records. Merging bridged intervals
    and grouping every record of a locus chained the public chr22 panel sites into a 34,180-record group."""
    repeats = (np.array([1_000, 3_000, 5_000]), np.array([1_200, 3_200, 5_200]))
    tr_positions = np.concatenate([start + 5 + 4 * np.arange(40) for start in repeats[0]])
    snv_positions = np.arange(1_500, 5_000, 500)
    positions = np.sort(np.concatenate([tr_positions, snv_positions, [900]]))
    is_tr = np.isin(positions, tr_positions)
    deletion = positions == 900
    core_starts = positions - 1
    core_ends = np.where(deletion, 5_500, core_starts + np.where(is_tr, 2, 1))
    changes = np.where(is_tr, -2, np.where(deletion, -4_600, 0))
    loci = tr_loci(*repeats, core_starts, core_ends, changes)
    assert loci.record_locus[deletion][0] == np.iinfo(np.uint32).max
    code = {variant_class: index for index, variant_class in enumerate(VARIANT_CLASSES)}
    classes = np.where(is_tr, code[VariantClass.STR_VNTR_REPEAT], np.where(deletion, code[VariantClass.DELETION], code[VariantClass.SNV]))
    group_first = store_group_first(np.full(positions.shape[0], -1), positions, classes, loci.record_locus)
    assert np.diff(np.flatnonzero(np.diff(group_first, prepend=-1, append=-1))).max() <= 40
    assert np.unique(group_first[is_tr]).shape[0] == 3


def test_fit_keeps_listed_substitutions_and_every_structural_record(tmp_path: Path, workspace) -> None:
    # (chromosome, POS, ID, REF length, ALT length, SVLEN): a listed A/G site's A>G (kept) and A>T (other alleles),
    # an rsID substitution at a listed position (kept on position), an unlisted substitution, an indel at a listed
    # position, a substitution listed on the other strand (kept), and an unlisted structural record (kept).
    records = (
        (2, 100, "chr2:100:A:G", 1, 1, 0.0), (2, 100, "chr2:100:A:T", 1, 1, 0.0), (2, 200, "rs7", 1, 1, 0.0), (2, 300, "chr2:300:C:T", 1, 1, 0.0),
        (2, 400, "chr2:400:AT:A", 2, 1, 1.0), (5, 100, "chr5:100:G:A", 1, 1, 0.0), (5, 150, "sv1", 1, 1, 5000.0),
    )
    chromosome, position, ids, ref_length, alt_length, sv_length = zip(*records)
    count = len(records)
    table = VariantTable(
        chromosome=np.array(chromosome, dtype=np.int8), position=np.array(position, dtype=np.int64), genetic_position_cm=np.zeros(count),
        ref_length=np.array(ref_length, dtype=np.int32), alt_length=np.array(alt_length, dtype=np.int32),
        variant_class=np.full(count, VARIANT_CLASSES.index(VariantClass.SNV), dtype=np.uint8), codes_per_unit=np.full(count, 254, dtype=np.uint8),
        value_origin=np.zeros(count, dtype=np.int64), group_first=np.arange(count, dtype=np.int64), sum_code=np.full(count, 254 * 40, dtype=np.uint64),
        sum_code2=np.zeros(count, dtype=np.uint64), annotations={"sv_length": np.array(sv_length), "gene_change": np.zeros(count, dtype=np.uint8)}, annotation_legends={},
        id_bytes=np.frombuffer("".join(ids).encode(), dtype=np.uint8), id_offsets=np.concatenate([[0], np.cumsum([len(name) for name in ids])]).astype(np.int64),
    )
    sites = tmp_path / "sites.tsv"
    sites.write_text("chromosome\tposition\tallele_a\tallele_b\n2\t100\tA\tG\n2\t200\tC\tT\n2\t400\tA\tT\n5\t100\tC\tT\n")
    log_reliability = np.log(np.linspace(0.9, 0.6, count))
    kept = fit_filtered(table, 100, log_reliability, NO_FLOOR, NO_FLOOR, sites)
    assert np.isfinite(kept).tolist() == [True, False, True, False, False, True, True]
    np.testing.assert_array_equal(kept[np.isfinite(kept)], log_reliability[[0, 2, 5, 6]])
    np.testing.assert_array_equal(fit_filtered(table, 100, log_reliability, NO_FLOOR, NO_FLOOR), log_reliability)
    synthetic, _client = workspace
    assert WorkspaceConfig.from_mapping({**synthetic.raw, "fit_variant_sites": str(sites)}).fit_variant_sites == str(sites)
    assert WorkspaceConfig.from_mapping(synthetic.raw).fit_variant_sites is None
    with pytest.raises(ValueError, match="fit_variant_sites"):
        WorkspaceConfig.from_mapping({**synthetic.raw, "fit_variant_sites": 7})


def test_the_steps_name_their_input_files_by_the_same_values_when_read_together(tmp_path: Path, monkeypatch, capsys) -> None:
    """The samples, store and direct_sv keys name each input file as one file at a time did, in the config's order: the
    keys of steps a finished run holds must not move when their files are read on several threads."""
    synthetic = _write_inputs(tmp_path / "inputs")
    config = WorkspaceConfig.from_mapping({**synthetic.raw, "direct_sv": {"gatksv_calls": synthetic.gatksv_pattern}})

    def whole(path) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def fingerprint(path) -> tuple[int, str]:
        return Path(path).stat().st_size, whole(path)

    chromosomes = config.chromosomes
    assert samples_inputs(config) == {
        "chromosomes": chromosomes,
        "halves": [(half.label, half.batches, [fingerprint(half.path(chromosome, batch)) for chromosome in chromosomes for batch in half.batches]) for half in config.imputed_halves],
        "truth": [fingerprint(config.truth_path(chromosome)) for chromosome in chromosomes],
        "crosswalk": (whole(config.crosswalk), config.crosswalk_columns),
        "ancestry": whole(config.ancestry),
        "relatedness": (whole(config.relatedness), config.relatedness_columns),
        "folds": (config.fold_count, config.seed),
    }
    monkeypatch.setattr(store_step, "_store_sample_layout", lambda _config: "the samples step's layout")
    assert store_inputs(config) == {
        "input": "popped",
        "genome_build": config.genome_build,
        "chromosomes": chromosomes,
        "halves": [(half.label, half.batches, [fingerprint(half.path(chromosome, batch)) for chromosome in chromosomes for batch in half.batches]) for half in config.imputed_halves],
        "truth": [fingerprint(config.truth_path(chromosome)) for chromosome in chromosomes],
        "strata": [whole(strata_manifest(config.popped.strata_directory, chromosome)) for chromosome in chromosomes],
        "bubble_split": [fingerprint(config.popped.bubble_split_path(chromosome)) for chromosome in chromosomes],
        "genetic_map": None,
        "tandem_repeats": whole(config.tandem_repeats),
        "gene_annotation": whole(config.gene_annotation),
        "codec": config.codec,
        "samples": "the samples step's layout",
    }
    paths = [config.direct_sv.gatksv_path(chromosome) for chromosome in chromosomes]
    assert direct_sv_inputs(config) == {
        "gatksv_calls": [(path.name, fingerprint(path)) for path in paths], "codec": config.codec, "genome_build": config.genome_build,
    }
    # Each batch of identities has its timing line: which identity, its files and its slowest file's seconds.
    timed = [line.split("timing: ", 1)[1].split() for line in capsys.readouterr().err.splitlines() if "timing: " in line]
    assert timed and all(fields[2] == "s" and fields[3].startswith("files=") and fields[4].startswith("slowest=") for fields in timed)
    assert timed[0][:1] + timed[0][3:4] == ["bytes_digest", "files=3"]
    assert {fields[0] for fields in timed} == {"bytes_digest", "genotype_file_fingerprint"}
    # Whole 256 KiB pieces, a part piece and no piece at all.
    generator = np.random.default_rng(5)
    for size in (0, 1, 2**18, 3 * 2**18 + 5):
        path = tmp_path / f"bytes_{size}"
        path.write_bytes(generator.integers(0, 256, size, dtype=np.uint8).tobytes())
        assert finished.bytes_digest(path) == whole(path)


def test_a_mounted_input_file_is_hashed_from_its_object_and_never_through_the_mount(tmp_path: Path, monkeypatch) -> None:
    """A step key's whole-file digest of a file on a bucket mount is the SHA-256 of the object's bytes at the generation
    its metadata names, the bytes the mount shows, read through the storage API; a gzip-encoded object, which the API
    would decompress, is read through the mount as before."""
    generator = np.random.default_rng(11)
    stored = generator.integers(0, 256, 3 * 2**18 + 5, dtype=np.uint8).tobytes()
    compressed = gzip.compress(b"chr1\t10\t20\tTR\n")
    mount = tmp_path / "mount"
    (mount / "cdr").mkdir(parents=True)
    (mount / "cdr" / "ancestry.tsv").write_bytes(stored)
    (mount / "cdr" / "repeats.bed.gz").write_bytes(compressed)
    objects = {("ops-bucket", "copies/cdr/ancestry.tsv"): (stored, None), ("ops-bucket", "copies/cdr/repeats.bed.gz"): (compressed, "gzip")}
    downloads, mounted = [], []

    def blob(bucket: str, name: str, user_project: str | None):
        if (bucket, name) not in objects:
            return None
        content, encoding = objects[(bucket, name)]

        def download_as_bytes(**options):
            downloads.append((bucket, name, user_project, options))
            return content if encoding is None else gzip.decompress(content)

        return SimpleNamespace(generation=5, size=len(stored), content_encoding=encoding, download_as_bytes=download_as_bytes)

    client = SimpleNamespace(bucket=lambda bucket, user_project=None: SimpleNamespace(get_blob=lambda name: blob(bucket, name, user_project)))
    monkeypatch.setattr(finished, "_storage_client", lambda: client)
    monkeypatch.setenv("GOOGLE_PROJECT", "workspace-project")
    monkeypatch.setenv(finished.GCS_MOUNTS, json.dumps({str(mount): "gs://ops-bucket/copies"}))
    opened = Path.open

    def recorded(self, *args, **kwargs):
        if self.resolve().is_relative_to(mount.resolve()):
            mounted.append(self.name)
        return opened(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", recorded)
    assert finished.bytes_digest(mount / "cdr" / "ancestry.tsv") == hashlib.sha256(stored).hexdigest()
    assert downloads == [("ops-bucket", "copies/cdr/ancestry.tsv", "workspace-project", {"if_generation_match": 5})] and mounted == []
    assert finished.bytes_digest(mount / "cdr" / "repeats.bed.gz") == hashlib.sha256(compressed).hexdigest()
    assert len(downloads) == 1 and mounted == ["repeats.bed.gz"]
    # Files off the mounts are read from the disk, as before.
    (tmp_path / "local.tsv").write_bytes(b"local bytes")
    assert finished.bytes_digest(tmp_path / "local.tsv") == hashlib.sha256(b"local bytes").hexdigest() and len(downloads) == 1
    with pytest.raises(FileNotFoundError, match="gs://ops-bucket/copies/cdr/absent.tsv"):
        finished.bytes_digest(mount / "cdr" / "absent.tsv")
    # A download short of the size the metadata gives is refused.
    objects[("ops-bucket", "copies/cdr/ancestry.tsv")] = (stored[:-1], None)
    with pytest.raises(RuntimeError, match="bytes of its"):
        finished.bytes_digest(mount / "cdr" / "ancestry.tsv")


def test_the_frequency_floor_reads_a_copy_number_by_its_variance() -> None:
    samples = 1000
    # An ALT count and a duplication (mode 2) at one frequency, below and above a floor of 0.01: 16 and 24 heterozygotes.
    # Then a copy number of many states whose highest, one person's 254, leaves one code per copy.
    rare, common = np.repeat([1, 0], [16, 984]), np.repeat([1, 0], [24, 976])
    many = np.concatenate([np.repeat([1, 2, 3, 4], [250, 400, 249, 100]), [254]])
    units = np.array([127, 127, 84, 84, 1])
    codes, table = _two_counts_and_three_copy_numbers([rare, common, rare + 2, common + 2, many], units)
    reliability = np.zeros(5)
    # The duplications are kept exactly where the ALT counts are, and the common copy number of many states is kept.
    assert np.isfinite(fit_filtered(table, samples, reliability, (0.01, 0.0), (0.01, 0.0))).tolist() == [False, True, False, True, True]
    # Read as allele frequencies, the mean codes kept the rare duplication and dropped the common copy number.
    mean = codes.mean(axis=1) / 254
    assert mean[2] > 0.6 and mean[4] < 0.01
    assert np.isfinite(fit_filtered(table, samples, reliability, NO_FLOOR, NO_FLOOR)).all()


def test_structural_variants_have_floors_of_their_own() -> None:
    """The rare duplication, which the small variants' floors would take out, stays under its own, and those take no small variant out."""
    rare, common = np.repeat([1, 0], [16, 984]), np.repeat([1, 0], [24, 976])
    _codes, table = _two_counts_and_three_copy_numbers([rare, common, rare + 2, common + 2, common + 2], np.array([127, 127, 84, 84, 84]))
    reliability = np.log([0.9, 0.2, 0.2, 0.05, 0.2])
    assert np.isfinite(fit_filtered(table, 1000, reliability, (0.01, 0.3), (0.0001, 0.1))).tolist() == [False, False, True, False, True]
    assert np.isfinite(fit_filtered(table, 1000, reliability, NO_FLOOR, (0.01, 0.3))).tolist() == [True, True, False, False, False]


def test_a_small_variant_that_breaks_a_gene_is_read_from_the_svs_frequency_on() -> None:
    """Of two small variants with one frequency, .008, only the one that costs a gene a copy is under the SVs' floor, and it keeps the small variants'
    floor of r^2. A copy number that costs one stays structural."""
    rare = np.repeat([1, 0], [16, 984])
    _codes, table = _two_counts_and_three_copy_numbers([rare, rare, rare + 2, rare + 2, rare + 2], np.array([127, 127, 84, 84, 84]))
    lost = GENE_CHANGES.index("copy lost")
    table = dataclasses.replace(table, annotations=table.annotations | {"gene_change": np.array([0, lost, 0, lost, 0], dtype=np.uint8)})

    def kept(r2: float, small: tuple[float, float], structural: tuple[float, float]) -> list[bool]:
        return np.isfinite(fit_filtered(table, 1000, np.full(5, np.log(r2)), small, structural)).tolist()

    assert kept(0.9, (0.01, 0.3), (0.0001, 0.1)) == [False, True, True, True, True]
    assert kept(0.2, (0.01, 0.3), (0.0001, 0.1)) == [False, False, True, True, True]
    assert kept(0.9, (0.01, 0.3), (0.009, 0.1)) == [False] * 5
    # The SVs' floor never takes out a small variant that its own would keep.
    assert kept(0.9, NO_FLOOR, (0.009, 0.1)) == [True, True, False, False, False]
