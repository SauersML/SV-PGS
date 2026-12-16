# SV-PGS

SV-PGS trains Bayesian polygenic scores on SNVs, short indels, structural variants, tandem repeats and copy
numbers in one model. Every record gets a prior whose variance is learned from the data: a density per variant
class, and smooth functions of the record's annotations (its length, its frequency, and any other column of the
genotype store). No variant is dropped for being rare unless you ask for a floor.

It covers quantitative and binary traits, adjusts for covariates, and fits several models (traits, or folds of one
trait) in one run.

## Install

Linux and Python 3.12 or later. The package reads the machine's memory and CPUs from `/proc`, so it does not run on
macOS or Windows.

```bash
git clone https://github.com/SauersML/SV-PGS
cd SV-PGS
uv sync                # CPU
uv sync --extra gpu    # NVIDIA GPU, CUDA 12
uv run sv-pgs version
```

A GPU is used when one is present. Expect to need one for a whole-genome cohort.

## Fit and score

The three steps are a genotype store, a fit and a score:

```bash
uv run sv-pgs fit   store cohort.npz model
uv run sv-pgs score model store people.npz scores.npz
```

Neither command overwrites its output. The script below writes `store`, `cohort.npz` and `people.npz` for simulated
people. It shows the formats; it is not a benchmark. On 12 CPU threads its fit took 29 seconds with
`OPENBLAS_NUM_THREADS=1` set and 68 to 76 seconds without it, with the same scores; scoring took 5 to 7 seconds. A
larger fit (12,000 people, 8,000 records, 4 CPU threads) got further in the same time without it.

```python
import numpy as np
from sv_pgs.config import VariantClass
from sv_pgs.copy_number import allele_count_decode
from sv_pgs.dosage_store import VARIANT_CLASSES, VariantTable, code_sums, encode_dosage_milli, write_dosage_store

people, records = 2000, 500
rng = np.random.default_rng(1)
# ALT-allele dosages [records, people] from 0 to 2: hard calls here; for imputed dosages see below.
dosages = rng.binomial(2, rng.uniform(0.05, 0.5, records)[:, None], (records, people))
codes = encode_dosage_milli(1000 * dosages)
sum_code, sum_code2 = code_sums(codes)
codes_per_unit, value_origin = allele_count_decode(records)
deletion = rng.random(records) < 0.1
length = np.where(deletion, rng.integers(50, 5000, records), 1)
ids = [f"variant{record}".encode() for record in range(records)]

table = VariantTable(
    chromosome=np.full(records, 22, dtype=np.int8),
    position=20_000_000 + 10_000 * np.arange(records),       # ascending within a chromosome
    genetic_position_cm=0.01 * np.arange(records),
    ref_length=np.where(deletion, length + 1, 1).astype(np.int32),
    alt_length=np.ones(records, dtype=np.int32),
    variant_class=np.where(
        deletion, VARIANT_CLASSES.index(VariantClass.DELETION), VARIANT_CLASSES.index(VariantClass.SNV),
    ).astype(np.uint8),
    codes_per_unit=codes_per_unit,
    value_origin=value_origin,
    group_first=np.arange(records),                          # first row of records that must stay in one LD block
    sum_code=sum_code,
    sum_code2=sum_code2,
    annotations={
        "sv_length": length.astype(float),                   # any numeric column is a prior annotation
        "quality": np.ones(records),                         # reported imputation r^2; 1 for measured genotypes
    },
    annotation_legends={},
    id_bytes=np.frombuffer(b"".join(ids), dtype=np.uint8),
    id_offsets=np.cumsum([0, *map(len, ids)]),
)
write_dosage_store("store", people, table, [codes], codec="zstd")

effects = np.where(rng.random(records) < 0.1, rng.normal(size=records), 0.0)
genetic = effects @ dosages
age = rng.normal(size=people)
trait = genetic / genetic.std() + 0.3 * age + rng.normal(size=people)
training = rng.random(people) < 0.8

np.savez(
    "cohort.npz",
    research_ids=np.array([f"person{person}" for person in range(people)]),
    store_columns=np.arange(people),                         # each person's column in the store
    covariates=age[:, None],                                 # [people, covariates], no intercept
    covariate_names=np.array(["age"]),
    covariate_columns=np.array([[True]]),                    # [models, covariates]: the covariates each model uses
    targets=trait[:, None],                                  # [people, models]; binary traits are 0 and 1
    training=training[:, None],                              # [people, models]: the rows each model trains on
    model_names=np.array(["trait"]),
    trait_types=np.array(["quantitative"]),                  # or "binary"
)
np.savez(
    "people.npz",
    sample_indices=np.flatnonzero(~training),                # store columns: integers, each once, in any order
    covariates=age[~training, None],                         # [people, covariates], no intercept
    covariate_names=np.array(["age"]),                       # the model's, in any order
)
```

Imputed dosages must be posterior means, such as the DS field of GLIMPSE2 or Beagle. A drawn or best-guess genotype is
not calibrated, and the fit does not correct it: its effects come out too small. State how well each record is imputed
in the `quality` column, as the squared correlation r² of its dosage with the true genotype (Beagle's DR2, GLIMPSE2's
INFO). Without that column every record counts as measured exactly.

Points to know:

- **Held-out people.** A model reads a person's target only where `training` is true. Relatives of test people
  should be left out of training too; the fit does not check for them.
- **One store for everyone.** Put the people you will score in the same store as the training people. A model scores
  another store only when both were built by the pipeline below, name their genome build, and hold the same variants
  and alleles in the same order and dosage units. Anything else is refused, never scored in part.
- **Covariates by name.** `people.npz` names its covariates, so that columns in another order are put right. A model
  without covariates needs no `covariate_names`. `score` refuses a file without them and prints the line to add,
  `covariate_names=np.array([...])` with the model's names in the model's order. If the file's columns are in another
  order, give the names in that order.
- **Missing genotypes.** The store holds no missing value. Fill a no-call before writing it, for example with the
  record's mean dosage.
- **Copy numbers.** `sv_pgs.copy_number` encodes integer copy numbers; such a record's effect is per copy.
- **Output.** `scores.npz` holds `model_names`, `sample_indices` as you gave them and, per person and model,
  `genetic_mean` and `genetic_variance` (the score), `linear_predictor` (with the intercept and covariates), and
  `predictive_mean` and `predictive_variance`. For a binary trait `predictive_mean` is the probability of being a case.
  `genetic_variance` is an estimate from 64 random draws of the effects, which alone leaves it uncertain by about 18%,
  and by more where a few large effects make up the score.
  `converged` says, per model, whether every stage of its fit reached its own stopping criterion, which does not include
  the numerical error of the steps it is made of. Where it is false, the scores are the best state the fit reached, not
  its solution, and both variances are NaN, so no interval can be made from them; `fit` and `score` both print a warning
  with the reason and the stage. Where it is true, the fit converged at the place it reached, which need not be the best
  one. Each part of the prior, such as an annotation, starts switched off, and its penalty weight can release it.
  `never_tried` counts those of a model's `penalty_weights` that the fit never tried to release: it says nothing about
  these parts, and the same warning gives the count. A try is one look at the middle of a weight's range, not a search over
  it, so a part that was tried and stayed off can still have something to add.
- **Models saved before `model.json` had `noise_variance_of`.** Their `predictive_variance` is wrong for a quantitative
  trait whose fit found several modes. `uv run python tools/correct_noise.py MODEL CORRECTED` writes a corrected copy.
- **From Python.** `sv_pgs.artifact.load_model` and `predict` do what `score` does.

## The biobank pipeline

`sv-pgs workspace-run --config run_config.json` goes from imputed VCF or BCF batches to held-out accuracy. It was
written for the All of Us Researcher Workbench and expects that programme's phenotype tables, ancestry predictions
and sample crosswalk. It converts the genotypes to a store, builds phenotypes and family-aware folds, calibrates the
imputed dosages where long-read calls exist to calibrate them on, can add directly called structural variants, fits
every trait with and without structural variants, and compares the two on held-out people. Each step is checkpointed,
so a rerun resumes where the last one stopped.

- The steps and their outputs: the docstring of [`sv_pgs/workspace_pipeline.py`](sv_pgs/workspace_pipeline.py)
- A config to start from: [`launcher/workspace/run_config.template.json`](launcher/workspace/run_config.template.json).
  It leaves `direct_sv` null: a directly called variant that few people have a call for is still read as measured exactly.
- The other commands: `uv run sv-pgs --help`

## Tests

```bash
uv run pytest -m "not slow"
```

CI runs these on the CPU for every push to `main` and every pull request. Tests that need a GPU are skipped where
there is none.

## License

AGPL-3.0-or-later
