"""One step of SV-PGS on a simulated cohort (``benchmarks/simulate.py``), by the package that is first on the path.

    python run_commit.py store COHORT WORK                 write the dosage store
    python run_commit.py fit   COHORT WORK TRAIT [ROUTE]   sv-pgs fit; a quantitative one over the samples or the band
    python run_commit.py whole COHORT WORK PEOPLE CAP ORDERS TRAIT...   sv-pgs fit of the first PEOPLE training people alone
    python run_commit.py score COHORT WORK TRAIT           sv-pgs score on the test people

``benchmarks/compare_commits.py`` runs these as separate processes so that each has its own time and peak memory. It
takes this file from the commit it measures. Whoever changes the store's or the command line's interface changes this
file in the same commit. A commit that has no such file is measured with the caller's, so this one also fits the baseline.
"""
import inspect
import sys
from pathlib import Path

import numpy as np


def store(cohort: Path, work: Path) -> None:
    from sv_pgs.config import VariantClass
    from sv_pgs.copy_number import allele_count_decode
    from sv_pgs.dosage_store import VARIANT_CLASSES, VariantTable, code_sums, write_dosage_store
    from sv_pgs.store_converter import overlap_group_first

    codes, records = np.load(cohort / "codes.npy", mmap_mode="r"), dict(np.load(cohort / "records.npz"))
    count, people = codes.shape
    classes = {
        "snv": VariantClass.SNV, "deletion": VariantClass.DELETION, "insertion": VariantClass.INSERTION, "str_vntr_repeat": VariantClass.STR_VNTR_REPEAT,
        "sv_deletion": VariantClass.DELETION, "sv_insertion": VariantClass.INSERTION_MEI, "sv_duplication": VariantClass.DUPLICATION, "sv_inversion": VariantClass.INVERSION,
        "sv_other_insertion": VariantClass.INSERTION, "sv_complex": VariantClass.OTHER_COMPLEX_SV,
    }
    legend = np.array([VARIANT_CLASSES.index(classes[str(name)]) for name in records["class_names"]], dtype=np.uint8)
    blocks = [slice(start, min(start + 4096, count)) for start in range(0, count, 4096)]
    sums = [code_sums(np.asarray(codes[block])) for block in blocks]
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
    write_dosage_store(work / "store", people, table, (np.asarray(codes[block]) for block in blocks), codec="zstd")


PASS_COSTS = {"samples": (0.0, float("inf")), "band": (float("inf"), 0.0)}
"""An older commit's fit takes the route whose pass costs less: these costs, over the samples and over the band, settle it. Later ones have
only the samples, and cut their blocks at a fixed width."""


def fit(cohort: Path, work: Path, trait: str, route: str = "free") -> None:
    from sv_pgs import stage2_wiring
    from sv_pgs.cli import main

    if route != "free" and hasattr(stage2_wiring, "pass_costs"):
        costs = PASS_COSTS[route]
        inspect.signature(stage2_wiring.pass_costs).bind(None, None, None)  # an error where the engine asks otherwise
        stage2_wiring.pass_costs = lambda band, source, array_module: costs

    people, traits = np.load(cohort / "people.npz"), np.load(cohort / "traits.npz")
    count, covariates = people["training"].size, people["covariates"]
    np.savez(
        work / "cohort.npz", research_ids=np.array([f"person{person}" for person in range(count)]), store_columns=np.arange(count),
        covariates=covariates, covariate_names=people["covariate_names"], covariate_columns=np.ones((1, covariates.shape[1]), dtype=bool),
        targets=np.where(people["training"], traits[trait], 0.0)[:, None], training=people["training"][:, None],
        model_names=np.array([trait]), trait_types=np.array(["binary" if np.isin(traits[trait], (0, 1)).all() else "quantitative"]),
    )
    sys.exit(main(["fit", str(work / "store"), str(work / "cohort.npz"), str(work / "model")]))


def whole(cohort: Path, work: Path, count: str, cap: str, orders: str, *names: str) -> None:
    """``benchmarks/speed.py``: the traits ``names`` in one fit. An older commit takes quantitative ones over the band, with LD blocks at
    most ``cap`` records wide where memory and disk allow wider. The search for other solutions tries ``orders`` orders; "all" leaves it as it is."""
    from sv_pgs import fit_model, stage2_wiring
    from sv_pgs.cli import main

    if hasattr(stage2_wiring, "pass_costs"):
        widest = stage2_wiring._block_cap
        stage2_wiring._block_cap = lambda *given: min(int(cap), widest(*given))
        stage2_wiring.pass_costs = lambda *given: PASS_COSTS["band"]
    if orders != "all":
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
    sys.exit(main(["fit", str(work / "store"), str(work / "cohort.npz"), str(work / "model")]))


def score(cohort: Path, work: Path, trait: str) -> None:
    from sv_pgs.artifact import write_predictions
    from sv_pgs.cli import main

    people = np.load(cohort / "people.npz")
    test = np.flatnonzero(~people["training"])
    # The baseline's score command refuses the covariates' names; later ones ask for them.
    named = "covariate_names" in inspect.getsource(write_predictions)
    np.savez(work / "people.npz", sample_indices=test, covariates=people["covariates"][test], **({"covariate_names": people["covariate_names"]} if named else {}))
    sys.exit(main(["score", str(work / "model"), str(work / "store"), str(work / "people.npz"), str(work / "scores.npz")]))


if __name__ == "__main__":
    {"store": store, "fit": fit, "whole": whole, "score": score}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
