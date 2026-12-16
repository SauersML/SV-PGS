"""The full-data fit on simulated traits, trait by trait against stored results of earlier fits.

A trait: 300 people and 200 variants, two AR(1) haplotypes per person (correlation 0.8 between neighbours), allele
frequencies uniform on 0.05-0.5, standard normal effects per standard deviation on all 200 variants (polygenic) or 10 of
them (sparse), heritability 0.4, one covariate. The error is the mean squared error of the genetic value in 3,000 other
people, whose true genetic value the simulation knows.

polygenic_traits.csv holds the errors measured at 8bb5754c (this script there, on cef3f026's sv_pgs; e379ec04 has the
noise, the weights and the certificates). "small" is that commit's small-sample solver, small_n.py, whose mixture has a
component with a Gaussian prior, weighted by its exact evidence; "without component" leaves it out, "ELBO weights" weighs
the other modes by their ELBO alone, and "component alone" is the Gaussian prior's own posterior. An empty field is a fit
that had not finished after 600 s; seed 29 is left out here for that reason.

  python benchmarks/polygenic_traits.py --workers 8
"""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
TRAINING, OTHERS, VARIANTS, HERITABILITY, CORRELATION = 300, 3000, 200, 0.4, 0.8
CAUSAL = {"polygenic": VARIANTS, "sparse": 10}
DRAWS = 64
STORED = Path(__file__).with_suffix(".csv")


def simulate(trait: str, seed: int):
    from scipy.stats import norm

    from sv_pgs.config import VariantClass

    generator, total = np.random.default_rng([seed, 4]), TRAINING + OTHERS
    cut = norm.ppf(generator.uniform(0.05, 0.5, VARIANTS))
    dosage = np.zeros((total, VARIANTS), dtype=np.int64)
    for _haplotype in range(2):
        latent = np.empty((total, VARIANTS))
        latent[:, 0] = generator.standard_normal(total)
        for column in range(1, VARIANTS):
            latent[:, column] = CORRELATION * latent[:, column - 1] + np.sqrt(1 - CORRELATION**2) * generator.standard_normal(total)
        dosage += latent < cut
    effects, causal = np.zeros(VARIANTS), CAUSAL[trait]
    where = generator.choice(VARIANTS, causal, replace=False)
    effects[where] = generator.standard_normal(causal)
    genetic = ((dosage - dosage.mean(0)) / np.maximum(dosage.std(0), 1e-9)) @ effects
    genetic *= np.sqrt(HERITABILITY) / genetic.std()
    covariate = generator.standard_normal(total)
    target = genetic + 0.4 * covariate + np.sqrt(1 - HERITABILITY) * generator.standard_normal(total)
    names = list(VariantClass)
    classes = np.full(VARIANTS, names.index(VariantClass.SNV), dtype=np.uint8)
    classes[::5] = names.index(VariantClass.DELETION)
    return (dosage * 127).astype(np.uint8), np.column_stack([np.ones(total), covariate]), target, genetic, classes


def fit(codes, covariates, target, classes):
    from sv_pgs.compute_budget import ComputeBudget
    from sv_pgs.config import TraitType
    from sv_pgs.dosage_store import DosageStore, VariantTable, write_dosage_store
    from sv_pgs.stage2_wiring import fit_models

    people, variants = codes.shape
    rows, names = codes.T.astype(np.uint64), [f"v{column}" for column in range(variants)]
    table = VariantTable(
        chromosome=np.full(variants, 22, dtype=np.int8), position=np.arange(variants, dtype=np.int64) * 1000 + 1000,
        genetic_position_cm=np.arange(variants) * 1e-3, ref_length=np.ones(variants, dtype=np.int32), alt_length=np.ones(variants, dtype=np.int32),
        variant_class=classes, codes_per_unit=np.full(variants, 127, dtype=np.uint8), value_origin=np.zeros(variants, dtype=np.int64),
        group_first=np.arange(variants, dtype=np.int64), sum_code=rows.sum(1), sum_code2=(rows * rows).sum(1), annotations={}, annotation_legends={},
        id_bytes=np.frombuffer("".join(names).encode(), dtype=np.uint8), id_offsets=np.cumsum([0, *map(len, names)]).astype(np.int64),
    )
    budget = ComputeBudget(device_kind="cpu", device_ids=(), device_names=(), device_bytes=(), device_compute_capabilities=(), host_bytes=4 << 30, cpu_threads=1)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        write_dosage_store(Path(folder) / "store", people, table, iter([codes.T.copy()]), codec="raw")
        (Path(folder) / "fit").mkdir()
        with DosageStore.open(Path(folder) / "store") as store:
            fitted = fit_models(
                store=store, store_columns=np.arange(people), covariates=covariates, covariate_columns=np.ones((1, 2), dtype=bool), targets=target[:, None],
                training=np.ones((people, 1), dtype=bool), trait_types=[TraitType.QUANTITATIVE], log_variance_offset=None, budget=budget,
                work_dir=Path(folder) / "fit", seed=0, draw_count=DRAWS, inference="mean_field", annotated_prior=False,
            )
    return fitted.scoring[0]


def error(trait: str, seed: int) -> float:
    codes, covariates, target, genetic, classes = simulate(trait, seed)
    scoring = fit(codes[:TRAINING], covariates[:TRAINING], target[:TRAINING], classes)
    others = (codes[TRAINING:][:, np.asarray(scoring.store_rows)].astype(np.float64) - 127.0 - scoring.signed_means) / scoring.signed_scales
    return round(float(np.var(others @ scoring.coefficients - genetic[TRAINING:])), 5)  # as stored


def main() -> None:
    from scipy.stats import ttest_rel

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=1)
    workers = parser.parse_args().workers
    with open(STORED, newline="") as rows:
        stored = [row for row in csv.DictReader(rows) if row["full mean field"]]
    with ProcessPoolExecutor(workers) as pool:
        errors = np.array(list(pool.map(error, [row["trait"] for row in stored], [int(row["seed"]) for row in stored])))
    print("this fit's error less the stored fit's, over the same traits")
    for trait in CAUSAL:
        for name in list(stored[0])[2:]:
            pairs = np.array([(now, float(row[name])) for row, now in zip(stored, errors, strict=True) if row["trait"] == trait and row[name]])
            if not pairs.size:
                continue
            now, then = pairs.T
            print(f"{trait:9} {name:24} {len(now):3} traits  {now.mean():.4f} against {then.mean():.4f}  difference {np.mean(now - then):+.5f} "
                  f"(SE {np.std(now - then, ddof=1) / np.sqrt(len(now)):.5f}, p {ttest_rel(now, then).pvalue:.1e})  worse in {int(np.sum(now > then))}")


if __name__ == "__main__":
    main()
