"""bench-sim submission: SV-PGS (``sv_pgs.fit_model.fit``) on the arm's observed codes.

The training people's codes become a dosage store with the public per-record fields as its variant table and the arm's
reported imputation r2 as its ``quality``. The structural part of a score is that of the TR and SV records. A binary
trait is fitted as its 0/1 values with the Gaussian likelihood, and the harness scores its total on the liability scale.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from sv_pgs import fit_model
from sv_pgs.artifact import model_subset
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.copy_number import allele_count_decode
from sv_pgs.dosage_store import VARIANT_CLASSES, DosageStore, VariantTable, code_sums, write_dosage_store
from sv_pgs.fast_scoring import SIGNED_CODE_OFFSET, ScoringModel
from sv_pgs.model_acceptance import acceptance, require_scorable
from sv_pgs.store_converter import overlap_group_first

BLOCK_ROWS = 4096
CHROMOSOME = 22
SEED = 20260922
SNV, INDEL, TR, SV = range(4)
"""bench-sim's classes (``cls``); a TR is an indel in a repeat."""
ANNOTATIONS = ("in_gene", "in_exon", "in_repeat", "log_tss_distance", "log_sv_length", "len_change")


def variant_classes(cls: np.ndarray, len_change: np.ndarray) -> np.ndarray:
    """The store's class code of each record: indels and SVs are deletions or insertions by the sign of their change in
    length, and an SV without one is a complex SV."""
    cases = ((cls == SNV, VariantClass.SNV), (cls == TR, VariantClass.STR_VNTR_REPEAT), ((cls == SV) & (len_change == 0), VariantClass.OTHER_COMPLEX_SV),
             (len_change < 0, VariantClass.DELETION))
    return np.select([members for members, _ in cases], [VARIANT_CLASSES.index(name) for _, name in cases], VARIANT_CLASSES.index(VariantClass.INSERTION)).astype(np.uint8)


def store_annotations(variants) -> dict[str, np.ndarray]:
    """``quality``, 1 where the arm reports no imputation r2, and the public annotations that vary over the records."""
    info = np.asarray(variants["imputation_info"], dtype=np.float64)
    columns = {name: np.asarray(variants[name], dtype=np.float64) for name in ANNOTATIONS}
    return {"quality": np.where(np.isfinite(info), np.clip(info, 0.0, 1.0), 1.0),
            **{name: values for name, values in columns.items() if np.unique(values[np.isfinite(values)]).size > 1}}


def site_group_first(position: np.ndarray, reference_length: np.ndarray, cls: np.ndarray, repeat_locus: np.ndarray) -> np.ndarray:
    """The first row of each row's unbreakable group: records whose reference spans overlap, and the TR records of one
    repeat locus. A locus's other records join only by overlap, or chains of loci would outgrow every LD block."""
    position = np.asarray(position, dtype=np.int64)
    locus = np.where(np.asarray(cls) == TR, np.asarray(repeat_locus, dtype=np.int64), -1)
    return overlap_group_first(position, position + np.asarray(reference_length, dtype=np.int64), locus)


def build_store(train, path: Path) -> np.ndarray:
    """Write the training people's codes to the store ``path`` in position order; returns each store row's harness row."""
    count, variants = train.n_variants, train.variants
    order = np.argsort(variants["pos"], kind="stable").astype(np.int64)
    blocks = [order[first : first + BLOCK_ROWS] for first in range(0, count, BLOCK_ROWS)]
    sums, squares = map(np.concatenate, zip(*(code_sums(train.codes(rows)) for rows in blocks)))
    codes_per_unit, value_origin = allele_count_decode(count)
    ids = [f"v{row}".encode() for row in order]
    table = VariantTable(
        chromosome=np.full(count, CHROMOSOME, dtype=np.int8),
        position=np.asarray(variants["pos"], dtype=np.int64)[order],
        genetic_position_cm=np.asarray(variants["cm"], dtype=np.float64)[order],
        ref_length=np.asarray(variants["ref_len"], dtype=np.int32)[order],
        alt_length=np.asarray(variants["alt_len"], dtype=np.int32)[order],
        variant_class=variant_classes(np.asarray(variants["cls"]), np.asarray(variants["len_change"]))[order],
        codes_per_unit=codes_per_unit, value_origin=value_origin,
        group_first=site_group_first(*(np.asarray(variants[name])[order] for name in ("pos", "ref_len", "cls", "repeat_locus"))),
        sum_code=sums, sum_code2=squares,
        annotations={name: values[order] for name, values in store_annotations(variants).items()}, annotation_legends={},
        id_bytes=np.frombuffer(b"".join(ids), dtype=np.uint8), id_offsets=np.cumsum([0, *map(len, ids)]),
    )
    write_dosage_store(path, train.n_samples, table, (train.codes(rows) for rows in blocks), codec="raw")
    return order


class Model:
    def __init__(self, scoring: ScoringModel, order: np.ndarray, structural: np.ndarray, verdict: dict) -> None:
        self.scoring, self.order, self.structural, self.acceptance = scoring, order, structural, verdict

    def score(self, test) -> dict:
        """The whole score, and the part of it that the TR and SV records carry."""
        scoring, rows = self.scoring, self.order[self.scoring.store_rows]
        total, structural = np.zeros((2, test.n_samples))
        for first in range(0, rows.size, BLOCK_ROWS):
            block = slice(first, first + BLOCK_ROWS)
            codes = np.asarray(test.codes(rows[block]), dtype=np.float64)
            standardized = (codes - SIGNED_CODE_OFFSET - scoring.signed_means[block, None]) / scoring.signed_scales[block, None]
            weights, members = scoring.coefficients[block], self.structural[rows[block]]
            total += weights @ standardized
            structural += weights[members] @ standardized[members]
        return {"total": total, "structural": structural}


def fit(train) -> Model:
    (outcome,) = fit_phenotypes(train, train.phenotype[:, None])
    if isinstance(outcome, Exception):
        raise outcome
    return outcome


def fit_phenotypes(train, phenotypes: np.ndarray) -> list[Model | ValueError]:
    """One model per column of ``phenotypes``, fitted together, so that each pass over the codes serves all of them. An
    uncertified model is scored, with its verdict in ``acceptance``; one that cannot be scored is returned as its error."""
    phenotypes = np.asarray(phenotypes, dtype=np.float64)
    people, count = phenotypes.shape
    names = tuple(f"model{index}" for index in range(count))
    with tempfile.TemporaryDirectory(prefix="svpgs_full_") as folder:
        order = build_store(train, Path(folder) / "store")
        (Path(folder) / "fit").mkdir()
        with DosageStore.open(Path(folder) / "store") as store:
            fitted = fit_model.fit(fit_model.FitRequest(
                store=store, store_columns=np.arange(people), research_ids=tuple(map(str, range(people))),
                covariates=train.covariates, covariate_names=train.covariate_names, covariate_columns=np.ones((count, len(train.covariate_names)), dtype=bool),
                targets=phenotypes, training=np.ones((people, count), dtype=bool), model_names=names, trait_types=(TraitType.QUANTITATIVE,) * count,
                log_variance_offset=None, budget=detect_compute_budget(), work_dir=Path(folder) / "fit", seed=SEED,
            ))
    structural = np.asarray(train.variants["cls"]) >= TR
    outcomes: list[Model | ValueError] = []
    for name in names:
        own = model_subset(fitted, [name])
        try:
            require_scorable(own)
            outcomes.append(Model(own.scoring[0], order, structural, acceptance(own.certificate, own.refusals)))
        except ValueError as error:
            outcomes.append(error)
    return outcomes
