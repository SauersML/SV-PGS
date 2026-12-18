"""Synthetic dosage stores, and one trait's full-data fit on one, as several test files need them."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

import numpy as np

from sv_pgs import store_block_source
from sv_pgs.code_arrays import CodeShardWriter, create_code_array, write_column
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import (
    CODES_PER_DOSAGE,
    VARIANT_CLASS_LEGEND,
    DosageStore,
    dosage_array_directory,
    encode_dosage_milli,
    sites_md5,
    statistic_column_directory,
    variant_column_directory,
    write_manifest,
    write_variant_ids,
)
from sv_pgs.finished import IDENTITY_FILE, chromosome_identity
from sv_pgs.fit_model import FitRequest
from sv_pgs.full_data_fit import fit_empirical_bayes, stage0_lattice
from sv_pgs.scale_mixture import ScaleMixturePrior, scale_mixture_prior
from sv_pgs.shared_codes import TrainingCodes
from sv_pgs.side_by_side import StreamedDualSource
from sv_pgs.store_block_source import GenotypeSufficientStatistics, StoreGenotypeBlockSource
from sv_pgs.trait_data import DualGaussian
from sv_pgs.trait_fit import FullDataFit
from tests.budgets import cpu_budget
from tests.stage0_support import mosaic_codes

SHARD_ROWS = 128
INNER_ROWS = 16
SAMPLES = 500
TRAINING = 400
BLOCK_CAP = 64
DRAWS = 16
WORKSPACE_BYTES = 1 << 26


def write_store(root: Path, milli_by_half: list[dict[str, np.ndarray]], codec: str = "raw") -> None:
    """A store of these dosages (thousandths of an allele, records x samples), one dict of chromosomes per half of the samples."""
    chromosomes = list(milli_by_half[0])
    record_counts = [milli_by_half[0][chromosome].shape[0] for chromosome in chromosomes]
    digests, identities = [], {}
    for chromosome, record_count in zip(chromosomes, record_counts):
        positions = np.arange(1, record_count + 1, dtype=np.int64) * 100
        lengths = np.ones(record_count, dtype=np.int32)
        columns = {
            "pos": (positions, {}),
            "ref_len": (lengths, {}),
            "alt_len": (lengths, {}),
            "cm": (positions / 1e6, {}),
            "variant_class": (np.zeros(record_count, dtype=np.uint8), {"legend": VARIANT_CLASS_LEGEND}),
            "codes_per_unit": (np.full(record_count, CODES_PER_DOSAGE, dtype=np.uint8), {}),
            "value_origin": (np.zeros(record_count, dtype=np.int16), {}),
            "group_first": (np.arange(record_count, dtype=np.int64), {}),
            "class": (np.zeros(record_count, dtype=np.uint8), {"legend": ["SNV", "INDEL", "SV"]}),
            "has_pl": (np.arange(record_count) % 3 == 0, {}),
            "panel_af": (np.full(record_count, 0.25, dtype=np.float32), {}),
        }
        for name, (values, attributes) in columns.items():
            write_column(variant_column_directory(root, chromosome, name), values, attributes)
        names = [f"{chromosome}-{position}-allele0-1" for position in positions]
        write_variant_ids(root, chromosome, names)
        identities[chromosome] = chromosome_identity(
            genome_build="made-up", chromosome=chromosome, positions=positions, refs=["A"] * record_count, alts=["C"] * record_count, identifiers=names, ends=positions,
            sv_types=[None] * record_count, sv_lengths=np.full(record_count, np.nan), codes_per_unit=columns["codes_per_unit"][0], value_origin=columns["value_origin"][0],
        )
        digests.append(sites_md5(positions, lengths, lengths))
    (root / IDENTITY_FILE).write_text(json.dumps(identities))
    write_manifest(
        root,
        chromosomes=chromosomes,
        record_counts=record_counts,
        half_sample_counts=[half[chromosomes[0]].shape[1] for half in milli_by_half],
        chromosome_sites_md5=digests,
    )
    for half_index, half in enumerate(milli_by_half):
        for chromosome, milli in half.items():
            codes = encode_dosage_milli(milli)
            directory = dosage_array_directory(root, half_index, chromosome)
            layout = create_code_array(
                directory, codes.shape[0], codes.shape[1], codec=codec, shard_rows=SHARD_ROWS, inner_rows=INNER_ROWS
            )
            for shard_index in range(layout.shard_count):
                with CodeShardWriter(directory, layout, shard_index) as writer:
                    shard_rows = codes[shard_index * SHARD_ROWS : (shard_index + 1) * SHARD_ROWS]
                    for start in range(0, shard_rows.shape[0], 37):
                        writer.write_rows(shard_rows[start : start + 37])
            wide = codes.astype(np.int64)
            write_column(statistic_column_directory(root, half_index, chromosome, "sum_code"), wide.sum(axis=1).astype(np.uint64))
            write_column(
                statistic_column_directory(root, half_index, chromosome, "sum_code2"), (wide * wide).sum(axis=1).astype(np.uint64)
            )


def made_up_trait(generator: np.random.Generator, dosage: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A trait with 15 causal variants of ``dosage`` [samples, variants] (h2 = 0.5): its covariate, the trait and its genetic part."""
    causal = generator.choice(dosage.shape[1], size=15, replace=False)
    effects = np.zeros(dosage.shape[1])
    effects[causal] = generator.standard_normal(15)
    genetic = (dosage - dosage.mean(axis=0)) @ effects
    genetic *= np.sqrt(0.5) / np.std(genetic)
    covariate = generator.standard_normal(dosage.shape[0])
    return covariate, 0.3 * covariate + genetic + np.sqrt(0.5) * generator.standard_normal(dosage.shape[0]), genetic


def genotypes_written() -> None:
    """Waits for the copy of its genotypes that a fit writes beside itself."""
    for thread in threading.enumerate():
        if thread.name == "keeping-genotypes":
            thread.join()


def trait_store(root: Path, seed: int, tied: bool = False, counts: tuple[int, int] = (180, 140)):
    """Two chromosomes of mosaic dosages in one store half, and ``made_up_trait`` on them: the store, the covariate, the trait
    and its genetic part. With ``tied``, every tenth record repeats its predecessor and every
    tenth one after it is its predecessor's negation (dosage 2 - d): exact training ties of both signs, as a
    hard-genotype store has by the tens of thousands."""
    generator = np.random.default_rng(seed)
    codes = {name: mosaic_codes(generator, SAMPLES, count) for name, count in zip(("chr21", "chr22"), counts)}
    if tied:
        for values in codes.values():
            values[1::10] = values[0::10][: values[1::10].shape[0]]
            values[6::10] = 254 - values[5::10][: values[6::10].shape[0]]
    milli = {name: np.rint(values.astype(np.float64) / 127.0 * 1000.0).astype(np.int64) for name, values in codes.items()}
    write_store(root, [milli])
    store = DosageStore.open(root)
    dosage = np.concatenate([store.read_codes(0, store.n_variants).astype(np.float64)]).T / 127.0
    return store, *made_up_trait(generator, dosage)


def trait_request(store: DosageStore, covariate: np.ndarray, target: np.ndarray, training: np.ndarray, work_dir: Path, /, **changes: Any) -> FitRequest:
    """``fit_model.fit``'s request for one quantitative trait on the samples ``training``, adjusted for one covariate, in the folder
    ``work_dir``, which is made; the other samples are held out, and their values are left out of it. ``changes`` replace its fields."""
    work_dir.mkdir(parents=True, exist_ok=True)
    fields: dict[str, Any] = dict(
        store=store, store_columns=np.arange(store.n_samples, dtype=np.int64), covariates=covariate[:, None], covariate_names=("covariate",),
        covariate_columns=np.ones((1, 1), dtype=bool), targets=np.where(training, target, 0.0)[:, None], training=training[:, None],
        model_names=("trait/fold0",), trait_types=(TraitType.QUANTITATIVE,), research_ids=tuple(f"person{index}" for index in range(store.n_samples)),
        log_variance_offset=None, budget=cpu_budget(), work_dir=work_dir, seed=3,
    )
    return FitRequest(**{**fields, **changes})


def all_codes(store: DosageStore) -> TrainingCodes:
    """Everybody's codes of every record."""
    return TrainingCodes(store, np.arange(store.n_variants), np.arange(store.n_samples))


def statistics_of(
    store: DosageStore, codes: TrainingCodes, covariates: np.ndarray, targets: np.ndarray, seed: int, budget: ComputeBudget, workspace_bytes: int, counted: np.ndarray | None = None,
) -> GenotypeSufficientStatistics:
    """Stage 0 of one set of people, all where ``counted`` is None."""
    own = store_block_source.TrainingSet(np.ones(codes.people, dtype=bool) if counted is None else counted, covariates, targets, seed)
    found, = store_block_source.compute_product_statistics(store, codes, [own], budget, workspace_bytes)
    return found


def training_statistics(store: DosageStore, covariate: np.ndarray, targets: np.ndarray) -> GenotypeSufficientStatistics:
    """Stage 0 on the first ``TRAINING`` samples, in blocks of at most ``BLOCK_CAP`` records: ``targets`` one trait or a column per
    trait, the covariates a constant and ``covariate`` (one or several columns)."""
    training = np.arange(TRAINING)
    with patch.object(store_block_source, "BLOCK_RECORDS", BLOCK_CAP):
        return statistics_of(
            store, TrainingCodes(store, np.arange(store.n_variants), training), np.column_stack([np.ones(TRAINING), covariate[training]]),
            targets.reshape(SAMPLES, -1)[training], 1, cpu_budget(), WORKSPACE_BYTES,
        )


def covariate_residual_variance(targets: np.ndarray, training: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    """(M,): each trait's variance about its covariates' least squares fit, over the n - rank(C) directions of its training people."""
    noise = np.empty(targets.shape[1])
    for model, weights in enumerate(training.T):
        chosen = weights != 0.0
        coefficients, _, rank, _ = np.linalg.lstsq(covariates[chosen], targets[chosen, model], rcond=None)
        residual = targets[chosen, model] - covariates[chosen] @ coefficients
        noise[model] = float(residual @ residual) / (np.count_nonzero(chosen) - rank)
    return noise


def fit_full_data(**problem: Any) -> FullDataFit:
    """``fit_empirical_bayes`` and every model's mode search."""
    return fit_empirical_bayes(**problem).search(range(problem["gaussian"].model_count))


@dataclass(frozen=True)
class TraitProblem:
    """One trait's fit on the first ``TRAINING`` samples of a store, the rest held out."""

    store: DosageStore
    targets: np.ndarray
    genetic: np.ndarray
    covariates: np.ndarray
    training: np.ndarray
    statistics: GenotypeSufficientStatistics
    prior: ScaleMixturePrior
    source: StreamedDualSource

    def gaussian(self) -> DualGaussian:
        return DualGaussian(source=self.source, training=self.training, targets=self.targets[:, None], covariates=self.covariates)

    def fit(self, gaussian: DualGaussian | None = None, engine: Callable = fit_full_data, **continuation):
        """``engine``'s mean-field fit, on ``gaussian`` or on a likelihood of its own."""
        return engine(
            gaussian=self.gaussian() if gaussian is None else gaussian, statistics=self.statistics, prior=self.prior, draw_count=DRAWS,
            working_bytes=1 << 26, seed=13, **continuation,
        )

    def standardized(self) -> np.ndarray:
        """Every sample's standardized dosages of the fitted variants, read from the store."""
        signed = self.store.read_codes(0, self.store.n_variants).astype(np.float64) - 127.0
        return ((signed[self.statistics.active_rows] - self.statistics.means[:, None]) / self.statistics.scales[:, None]).T


def _every_fifth(count: int) -> np.ndarray:
    return (np.arange(count) % 5 == 0).astype(np.int64)


def trait_problem(
    directory: Path, seed: int, *, tied: bool = False,
    offsets: Callable[[int], np.ndarray] = np.zeros, classes: Callable[[int], np.ndarray] = _every_fifth,
) -> TraitProblem:
    """``trait_store``'s trait, Stage 0, and a prior of these log variance offsets and classes per fitted variant."""
    store, covariate, targets, genetic = trait_store(directory / "store", seed, tied)
    statistics = training_statistics(store, covariate, targets)
    count = statistics.active_rows.shape[0]
    covariates = np.column_stack([np.ones(SAMPLES), covariate])
    training = np.zeros((SAMPLES, 1))
    training[:TRAINING] = 1.0
    # The single-variant likelihoods that set the lattice take the covariate-only residual variance as the noise.
    start_noise = float(covariate_residual_variance(targets[:, None], training, covariates)[0])
    log_variance_offset = offsets(count)
    nodes, floor, top = stage0_lattice(statistics, 0, start_noise, log_variance_offset, 0.5 / DRAWS)
    prior = scale_mixture_prior(
        class_index=classes(count), log_variance_offset=log_variance_offset, annotation_design=np.zeros((count, 0)), annotation_groups=(),
        nodes=nodes, floor=floor, top=top,
    )
    source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(all_codes(store), statistics, cpu_budget(), WORKSPACE_BYTES))
    return TraitProblem(store, targets, genetic, covariates, training, statistics, prior, source)
