"""Write a genotype store, a cohort and people to score, all simulated, into the current directory.

docs/formats.md explains every field.
"""

import numpy as np

from sv_pgs.code_arrays import code_sums
from sv_pgs.config import VariantClass
from sv_pgs.copy_number import allele_count_decode
from sv_pgs.dosage_store import VARIANT_CLASSES, VariantTable, encode_dosage_milli, write_dosage_store

people, records = 2000, 500
rng = np.random.default_rng(1)

# Genotypes: ALT-allele dosages [records, people] from 0 to 2, one record in ten a deletion.
dosages = rng.binomial(2, rng.uniform(0.05, 0.5, records)[:, None], (records, people))
codes = encode_dosage_milli(1000 * dosages)
sum_code, sum_code2 = code_sums(codes)
codes_per_unit, value_origin = allele_count_decode(records)
deletion = rng.random(records) < 0.1
length = np.where(deletion, rng.integers(50, 5000, records), 1)
ids = [f"variant{record}".encode() for record in range(records)]

table = VariantTable(
    chromosome=np.full(records, 22, dtype=np.int8),
    position=20_000_000 + 10_000 * np.arange(records),
    genetic_position_cm=0.01 * np.arange(records),
    ref_length=np.where(deletion, length + 1, 1).astype(np.int32),
    alt_length=np.ones(records, dtype=np.int32),
    variant_class=np.where(
        deletion, VARIANT_CLASSES.index(VariantClass.DELETION), VARIANT_CLASSES.index(VariantClass.SNV)
    ).astype(np.uint8),
    codes_per_unit=codes_per_unit,
    value_origin=value_origin,
    group_first=np.arange(records),
    sum_code=sum_code,
    sum_code2=sum_code2,
    annotations={"sv_length": length.astype(float), "quality": np.ones(records)},
    annotation_legends={},
    id_bytes=np.frombuffer(b"".join(ids), dtype=np.uint8),
    id_offsets=np.cumsum([0, *map(len, ids)]),
)
write_dosage_store("store", people, table, [codes], codec="zstd")

# A trait that is half genetic, but for the effect of age; four people in five train the model.
effects = np.where(rng.random(records) < 0.1, rng.normal(size=records), 0.0)
genetic = effects @ dosages
age = rng.normal(size=people)
trait = genetic / genetic.std() + 0.3 * age + rng.normal(size=people)
training = rng.random(people) < 0.8

np.savez(
    "cohort.npz",
    research_ids=np.array([f"person{person}" for person in range(people)]),
    store_columns=np.arange(people),
    covariates=age[:, None],
    covariate_names=np.array(["age"]),
    covariate_columns=np.array([[True]]),
    targets=trait[:, None],
    training=training[:, None],
    model_names=np.array(["trait"]),
    trait_types=np.array(["quantitative"]),
)
np.savez(
    "people.npz",
    sample_indices=np.flatnonzero(~training),
    covariates=age[~training, None],
    covariate_names=np.array(["age"]),
)
