"""One step of SV-PGS on a simulated cohort (``benchmarks/simulate.py``), by the package that is first on the path.

    python run_commit.py store COHORT WORK                 write the dosage store
    python run_commit.py fit   COHORT WORK TRAIT [ROUTE]   fit a trait; older commits also had the route "band"
    python run_commit.py whole COHORT WORK PEOPLE CAP ORDERS TRAIT...   fit traits on the first PEOPLE training people alone
    python run_commit.py score COHORT WORK TRAIT           score the test people

``benchmarks/compare_commits.py`` runs these as separate processes so that each has its own time and peak memory. It
takes this file from the commit it measures. Whoever changes the interface of the store, the fit or the scoring changes this
file in the same commit. A commit that has no such file is measured with the caller's, so this one also fits the baseline.
"""
import inspect
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np


def _run(step: Callable[..., dict[str, str]], *paths: Path) -> None:
    """End the process with ``step``, its log on stderr; its status is not 0 where a trait has no fit."""
    from sv_pgs.cli import FAILED_FITS, run
    from sv_pgs.compute_budget import detect_compute_budget

    sys.exit(run(lambda _given: FAILED_FITS * bool(step(*paths, detect_compute_budget())), None))


def overlap_group_first(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Each record's ``group_first``, by which a store keeps records together that no block may part, where no converter gave one: the first of the
    records whose reference spans [start, max(end, start + 1)) overlap. ``starts`` are those of one chromosome's records in position order."""
    starts = np.asarray(starts, dtype=np.int64)
    if np.any(starts[1:] < starts[:-1]):
        raise ValueError("overlap_group_first needs records in position order.")
    reach = np.maximum.accumulate(np.maximum(np.asarray(ends, dtype=np.int64), starts + 1))
    rows = np.arange(starts.size, dtype=np.int64)
    # A record that starts before the furthest end reached so far opens no group.
    rows[1:][starts[1:] < reach[:-1]] = 0
    return np.maximum.accumulate(rows)


def made_up_alleles(table: Any) -> Iterator[tuple[str, str]]:
    """REF and ALT for the made-up records of a ``VariantTable``, as long as it says and the same at every run."""
    return (("A" * ref, "C" * alt) for ref, alt in zip(table.ref_length.tolist(), table.alt_length.tolist()))


def store(cohort: Path, work: Path) -> None:
    from sv_pgs.config import VariantClass
    from sv_pgs.copy_number import allele_count_decode
    from sv_pgs.dosage_store import VARIANT_CLASSES, VariantTable, write_dosage_store

    codes, records = np.load(cohort / "codes.npy", mmap_mode="r"), dict(np.load(cohort / "records.npz"))
    count, people = codes.shape
    classes = {
        "snv": VariantClass.SNV, "deletion": VariantClass.DELETION, "insertion": VariantClass.INSERTION, "str_vntr_repeat": VariantClass.STR_VNTR_REPEAT,
        "sv_deletion": VariantClass.DELETION, "sv_insertion": VariantClass.INSERTION_MEI, "sv_duplication": VariantClass.DUPLICATION, "sv_inversion": VariantClass.INVERSION,
        "sv_other_insertion": VariantClass.INSERTION, "sv_complex": VariantClass.OTHER_COMPLEX_SV,
    }
    legend = np.array([VARIANT_CLASSES.index(classes[str(name)]) for name in records["class_names"]], dtype=np.uint8)
    blocks = [slice(start, min(start + 4096, count)) for start in range(0, count, 4096)]
    sums = [(np.sum(codes[block], axis=1, dtype=np.int64), np.einsum("ij,ij->i", codes[block], codes[block], dtype=np.int64)) for block in blocks]
    groups = np.zeros(count, dtype=np.int64)
    for chromosome in np.unique(records["chromosome"]):
        rows = np.flatnonzero(records["chromosome"] == chromosome)
        position = records["position"][rows]
        groups[rows] = rows[0] + overlap_group_first(position, position + records["ref_length"][rows])
    ids = [f"v{record}".encode() for record in range(count)]
    codes_per_unit, value_origin = allele_count_decode(count)
    table = VariantTable(
        chromosome=records["chromosome"].astype(np.int8), position=records["position"], genetic_position_cm=records["centimorgans"],
        ref_length=records["ref_length"].astype(np.int32), alt_length=records["alt_length"].astype(np.int32), variant_class=legend[records["kind"]],
        codes_per_unit=codes_per_unit, value_origin=value_origin, group_first=groups,
        sum_code=np.concatenate([part[0] for part in sums]), sum_code2=np.concatenate([part[1] for part in sums]),
        annotations={"quality": records["quality"], "sv_length": records["sv_length"].astype(float),
                     **{str(name): records[str(name)] for name in records.get("annotation_names", ("log_tss_distance", "in_gene", "in_exon"))}},
        annotation_legends={}, id_bytes=np.frombuffer(b"".join(ids), dtype=np.uint8), id_offsets=np.cumsum([0, *map(len, ids)]),
    )
    write_dosage_store(work / "store", people, table, made_up_alleles(table), (np.asarray(codes[block]) for block in blocks), genome_build="made-up", codec="zstd")


def fit(cohort: Path, work: Path, trait: str, route: str = "free") -> None:
    from sv_pgs.fit_model import write_model

    if route == "band":
        raise ValueError("every fit of this commit goes over the samples")
    people, traits = np.load(cohort / "people.npz"), np.load(cohort / "traits.npz")
    count, covariates = people["training"].size, people["covariates"]
    np.savez(
        work / "cohort.npz", research_ids=np.array([f"person{person}" for person in range(count)]), store_columns=np.arange(count),
        covariates=covariates, covariate_names=people["covariate_names"], covariate_columns=np.ones((1, covariates.shape[1]), dtype=bool),
        targets=np.where(people["training"], traits[trait], 0.0)[:, None], training=people["training"][:, None],
        model_names=np.array([trait]), trait_types=np.array(["binary" if np.isin(traits[trait], (0, 1)).all() else "quantitative"]),
    )
    _run(write_model, work / "store", work / "cohort.npz", work / "model")


def whole(cohort: Path, work: Path, count: str, cap: str, orders: str, *names: str) -> None:
    """``benchmarks/speed.py``: the traits ``names`` in one fit. ``cap`` is for older commits, whose LD blocks are as wide as memory and
    disk allow: at most so many records. Later ones have blocks of one size, and any other ``cap`` is an error there. The search for other
    solutions tries ``orders`` orders; "all" leaves it as it is."""
    from sv_pgs import fit_model, stage2_wiring

    if hasattr(stage2_wiring, "_block_cap"):  # an older commit
        widest = stage2_wiring._block_cap
        stage2_wiring._block_cap = lambda *given: min(int(cap), widest(*given))
    else:
        from sv_pgs.store_block_source import BLOCK_RECORDS

        if int(cap) != BLOCK_RECORDS:
            sys.exit(f"the blocks of this commit have {BLOCK_RECORDS} records, and a cap of {cap} changes nothing")
    if orders != "all":
        if "mode_orders" not in inspect.signature(fit_model.fit_models).parameters:
            sys.exit(f"this commit doesn't search for other solutions, so {orders} orders change nothing: leave them out")
        models = fit_model.fit_models
        fit_model.fit_models = lambda *given, **named: models(*given, **(named | {"mode_orders": int(orders)}))
    people, traits = np.load(cohort / "people.npz"), np.load(cohort / "traits.npz")
    rows = np.flatnonzero(people["training"])[: int(count)]
    covariates = people["covariates"][rows]
    np.savez(
        work / "cohort.npz", research_ids=np.array([f"person{person}" for person in rows]), store_columns=rows, covariates=covariates,
        covariate_names=people["covariate_names"], covariate_columns=np.ones((len(names), covariates.shape[1]), dtype=bool),
        targets=np.column_stack([traits[name][rows] for name in names]), training=np.ones((rows.size, len(names)), dtype=bool), model_names=np.array(names),
        trait_types=np.array(["binary" if np.isin(traits[name], (0, 1)).all() else "quantitative" for name in names]),
    )
    _run(fit_model.write_model, work / "store", work / "cohort.npz", work / "model")


def score(cohort: Path, work: Path, trait: str) -> None:
    from sv_pgs.artifact import write_predictions

    people = np.load(cohort / "people.npz")
    test = np.flatnonzero(~people["training"])
    # The baseline's score command refuses the covariates' names; later ones ask for them.
    named = "covariate_names" in inspect.getsource(write_predictions)
    np.savez(work / "people.npz", sample_indices=test, covariates=people["covariates"][test], **({"covariate_names": people["covariate_names"]} if named else {}))
    _run(write_predictions, work / "model", work / "store", work / "people.npz", work / "scores.npz")


if __name__ == "__main__":
    {"store": store, "fit": fit, "whole": whole, "score": score}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
