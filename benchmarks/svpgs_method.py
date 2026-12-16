"""SV-PGS as a bench-sim method: ``fit(train) -> model`` and ``model.score(test)``.

The training view becomes a one-chromosome dosage store holding the harness's public variant table as the store's prior
columns (codes are dosage x 127, the store's own format); ``sv_pgs.fit_model.fit`` fits one model on every training
sample, and the test codes go through the production scorer (``fast_scoring.score_genetic``), read straight from the
harness's code view. The store carries the arm's imputation r^2 as its ``quality`` column (``bench_sim_annotations``);
``log_variance_offset=None`` in ``_fit_one`` means that column (``stage2_wiring.store_log_reliability``), not perfect
measurement. Covariate effects are left out of the score, as the harness adjusts for covariates itself.

The harness loads this file without registering it as a module, so it has no ``from __future__ import annotations``:
dataclasses would then look the module up to resolve its string annotations, and fail.
"""

import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from sv_pgs import fit_model
from sv_pgs.compute_budget import ComputeBudget, detect_compute_budget
from sv_pgs.copy_number import allele_count_decode
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.dosage_store import (
    DEFAULT_INNER_CHUNK_ROWS,
    MAXIMUM_CODE,
    DosageStore,
    VariantTable,
    chromosome_number,
    write_dosage_store,
)
from sv_pgs.fast_scoring import ScoringModel, ScoringPlan, score_genetic
from sv_pgs.store_converter import overlap_group_first

_CLASS_CODES = {variant_class: index for index, variant_class in enumerate(VariantClass)}


def _length_class(reference_length: np.ndarray, alternate_length: np.ndarray) -> np.ndarray:
    """A small variant's class from its allele lengths."""
    classes = np.full(reference_length.shape[0], _CLASS_CODES[VariantClass.OTHER_COMPLEX_SV], dtype=np.uint8)
    classes[reference_length > alternate_length] = _CLASS_CODES[VariantClass.DELETION]
    classes[reference_length < alternate_length] = _CLASS_CODES[VariantClass.INSERTION]
    classes[(reference_length == 1) & (alternate_length == 1)] = _CLASS_CODES[VariantClass.SNV]
    return classes


def _informative_annotations(annotations: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The annotations that vary over the table; a constant one carries no prior information."""
    return {name: values for name, values in annotations.items() if np.unique(values).shape[0] > 1}


def write_store(
    root: Path,
    *,
    chromosome: str,
    position: np.ndarray,
    genetic_position_cm: np.ndarray,
    reference_length: np.ndarray,
    alternate_length: np.ndarray,
    variant_class: np.ndarray,
    annotations: Mapping[str, np.ndarray],
    annotation_legends: Mapping[str, tuple[str, ...]],
    code_rows: Callable[[slice], np.ndarray],
    sample_count: int,
) -> DosageStore:
    """Write a one-half store of ``code_rows`` (uint8 codes [rows, samples] of a row slice) and open it."""
    count = position.shape[0]
    if np.any(np.diff(position) < 0):
        raise ValueError("store rows must be in position order.")
    blocks = [slice(start, min(start + DEFAULT_INNER_CHUNK_ROWS, count)) for start in range(0, count, DEFAULT_INNER_CHUNK_ROWS)]
    sums = np.zeros(count, dtype=np.uint64)
    squares = np.zeros(count, dtype=np.uint64)
    for block in blocks:
        codes = code_rows(block).astype(np.int64)
        if codes.shape != (block.stop - block.start, sample_count) or codes.min(initial=0) < 0 or codes.max(initial=0) > MAXIMUM_CODE:
            raise ValueError(f"code rows must be codes 0..{MAXIMUM_CODE} of shape [rows, {sample_count}].")
        sums[block] = codes.sum(axis=1)
        squares[block] = np.einsum("ij,ij->i", codes, codes)
    identifiers = "".join(f"{chromosome}-{row}" for row in range(count)).encode()
    lengths = np.array([len(f"{chromosome}-{row}") for row in range(count)], dtype=np.int64)
    table = VariantTable(
        # bench-sim's harness codes are ALT dosages x 127: every record decodes as an ALT count (DS = code / 127).
        codes_per_unit=allele_count_decode(count)[0],
        value_origin=allele_count_decode(count)[1],
        chromosome=np.full(count, chromosome_number(chromosome), dtype=np.int8),
        position=np.asarray(position, dtype=np.int64),
        genetic_position_cm=np.asarray(genetic_position_cm, dtype=np.float64),
        ref_length=np.asarray(reference_length, dtype=np.int32),
        alt_length=np.asarray(alternate_length, dtype=np.int32),
        variant_class=np.asarray(variant_class, dtype=np.uint8),
        # Records whose reference spans overlap, a same-POS set among them, are one unbreakable group: the site key
        # (``store_converter.overlap_group_first``).
        group_first=overlap_group_first(np.asarray(position), np.asarray(position) + np.asarray(reference_length)),
        sum_code=sums,
        sum_code2=squares,
        annotations=dict(annotations),
        annotation_legends=dict(annotation_legends),
        id_bytes=np.frombuffer(identifiers, dtype=np.uint8),
        id_offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
    )
    write_dosage_store(root, sample_count, table, (code_rows(block) for block in blocks), codec="raw")
    return DosageStore.open(root)


def _fit_one(store: DosageStore, covariates: np.ndarray, covariate_names: Sequence[str], phenotype: np.ndarray, trait_type: TraitType, work_dir: Path, budget: ComputeBudget) -> ScoringModel:
    sample_count = phenotype.shape[0]
    research_ids = [f"train{sample}" for sample in range(sample_count)]
    model = fit_model.fit(
        fit_model.FitRequest(
            store=store,
            store_columns=np.arange(sample_count, dtype=np.int64),
            covariates=covariates,
            covariate_names=tuple(covariate_names),
            covariate_columns=np.ones((1, len(covariate_names)), dtype=bool),
            targets=np.asarray(phenotype, dtype=np.float64)[:, None],
            training=np.ones((sample_count, 1), dtype=bool),
            model_names=("trait",),
            trait_types=(trait_type,),
            research_ids=research_ids,
            log_variance_offset=None,
            budget=budget,
            work_dir=work_dir,
            seed=fit_model.cohort_seed(store.root, research_ids),
        )
    )
    return model.scoring[0]


def _restricted(scoring: ScoringModel, members: np.ndarray) -> ScoringModel:
    """The part of a model's genetic score carried by the rows ``members`` (a mask over its store rows)."""
    return replace(
        scoring,
        store_rows=scoring.store_rows[members],
        signed_means=scoring.signed_means[members],
        signed_scales=scoring.signed_scales[members],
        coefficients=scoring.coefficients[members],
        posterior_draws=scoring.posterior_draws.subset(members),
    )


# ---------------------------------------------------------------------------
# bench-sim
# ---------------------------------------------------------------------------


def _bench_sim_class(variants: Mapping[str, np.ndarray], name: str) -> np.ndarray:
    """Rows of the public class ``name`` (SNV, INDEL, TR or SV, in the table's ``class_names``)."""
    return np.asarray(variants["cls"]) == [str(value) for value in variants["class_names"]].index(name)


def bench_sim_classes(variants: Mapping[str, np.ndarray]) -> np.ndarray:
    """SV-PGS classes of bench-sim's public classes: an INDEL or SV by its allele lengths, a TR as a repeat."""
    classes = _length_class(np.asarray(variants["ref_len"]), np.asarray(variants["alt_len"]))
    classes[_bench_sim_class(variants, "TR")] = _CLASS_CODES[VariantClass.STR_VNTR_REPEAT]
    return classes


def bench_sim_annotations(variants: Mapping[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The store's prior columns and the rows kept.

    ``quality`` is the arm's imputation r^2 (GLIMPSE2 INFO or Beagle DR2), which the prior reads as the measurement
    reliability (``stage2_wiring.store_log_reliability``). A record at r^2 = 0 carries no information about its genotype (its
    standardized prior variance r^2 Var(G) tau^2 is 0), so its effect is exactly zero
    and the record is left out.
    """
    quality = np.asarray(variants["imputation_info"], dtype=np.float64)
    if not np.all((quality >= 0.0) & (quality <= 1.0)):
        raise ValueError("imputation_info must be an r^2 in [0, 1] for every record.")
    kept = np.flatnonzero(quality > 0.0)
    annotations = {
        "quality": quality,
        "in_gene": np.asarray(variants["in_gene"], dtype=bool),
        "in_exon": np.asarray(variants["in_exon"], dtype=bool),
        "in_repeat": np.asarray(variants["in_repeat"], dtype=bool),
        "log_tss_distance": np.asarray(variants["log_tss_distance"], dtype=np.float64),
        "log_sv_length": np.asarray(variants["log_sv_length"], dtype=np.float64),
        "len_change": np.asarray(variants["len_change"], dtype=np.float64),
    }
    return _informative_annotations({name: values[kept] for name, values in annotations.items()}), kept


class _HarnessCodes:
    """A harness view's ``codes(rows)`` as ``fast_scoring.CodeBlockSource``, over the view's own samples."""

    def __init__(self, view: Any, records: np.ndarray) -> None:
        self.view = view
        self.records = records

    @property
    def sample_count(self) -> int:
        return int(self.view.n_samples)

    def iter_code_blocks(self, variant_ranges: Sequence[tuple[int, int]], buffers: Sequence[np.ndarray]) -> Iterator[tuple[int, int, np.ndarray]]:
        for start, stop in variant_ranges:
            yield start, stop, np.ascontiguousarray(self.view.codes(self.records[start:stop]))


@dataclass(frozen=True)
class BenchSimModel:
    total: ScoringModel
    structural: ScoringModel | None
    records: np.ndarray
    budget: ComputeBudget

    def score(self, test: Any) -> dict[str, np.ndarray]:
        models = [self.total] if self.structural is None else [self.total, self.structural]
        genetic = score_genetic(_HarnessCodes(test, self.records), ScoringPlan.from_models(models), self.budget, draws="none")
        structural = genetic.means[:, 1] if self.structural is not None else np.zeros(test.n_samples)
        return {"total": genetic.means[:, 0], "structural": structural}


def fit(train: Any) -> BenchSimModel:
    """bench-sim: fit SV-PGS on the training view."""
    budget = detect_compute_budget()
    variants = train.variants
    annotations, kept = bench_sim_annotations(variants)
    with tempfile.TemporaryDirectory(prefix="svpgs-bench-sim.") as scratch:
        store = write_store(
            Path(scratch) / "store",
            chromosome="chr22",
            position=np.asarray(variants["pos"])[kept],
            genetic_position_cm=np.asarray(variants["cm"])[kept],
            reference_length=np.asarray(variants["ref_len"])[kept],
            alternate_length=np.asarray(variants["alt_len"])[kept],
            variant_class=bench_sim_classes(variants)[kept],
            annotations=annotations,
            annotation_legends={},
            code_rows=lambda rows: np.ascontiguousarray(train.codes(kept[rows])),
            sample_count=train.n_samples,
        )
        # The store is closed before its directory is removed: on a network filesystem (the task's TMPDIR on
        # /scratch.global) a file still open or mapped is silly-renamed to a .nfs* file on unlink, and the directory
        # holding it cannot be removed ("Directory not empty").
        with store:
            (Path(scratch) / "work").mkdir()
            trait_type = TraitType(train.trait_type)
            scoring = _fit_one(store, train.covariates, train.covariate_names, train.phenotype, trait_type, Path(scratch) / "work", budget)
    structural = (_bench_sim_class(variants, "TR") | _bench_sim_class(variants, "SV"))[kept][scoring.store_rows]
    return BenchSimModel(
        total=scoring,
        structural=_restricted(scoring, structural) if structural.any() else None,
        records=kept,
        budget=budget,
    )
