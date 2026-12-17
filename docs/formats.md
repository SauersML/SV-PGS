# Input and output files

[`examples/simulate.py`](../examples/simulate.py) writes one of each. Every file is checked when it is read, and one that
does not fit is refused with a message that says why.

## The genotype store

`sv_pgs.dosage_store.write_dosage_store` writes a store from blocks of codes `[records, people]` and a `VariantTable` with
one row per record, in ascending order of chromosome and position. Put the people you will score in the same store as
those you train on.

**Genotypes** are dosages of the ALT allele from 0 to 2, which `encode_dosage_milli` turns into codes.

- *Imputed dosages* must be posterior means, such as the DS field of GLIMPSE2 or Beagle. A drawn or best-guess genotype
  is not calibrated, and the fit does not correct it: its effects come out too small.
- *Missing genotypes* have no code. Fill a no-call before writing it, for example with the record's mean dosage.
- *Copy numbers* are encoded by `sv_pgs.copy_number`; such a record's effect is per copy.

| `VariantTable` | |
|---|---|
| `chromosome`, `position`, `ref_length`, `alt_length` | where the record is and how long its alleles are |
| `genetic_position_cm` | its place on the genetic map |
| `variant_class` | its index in `VARIANT_CLASSES`; every class learns its own prior density |
| `codes_per_unit`, `value_origin` | how a code becomes a value: `allele_count_decode` for dosages, `sv_pgs.copy_number` for copy numbers |
| `group_first` | the first row of the records that must stay in one LD block with it; its own row if there are none |
| `sum_code`, `sum_code2` | `code_sums` of its codes |
| `annotations` | columns the prior variance is learned from, by any name; a text column holds codes, and its names are in `annotation_legends` |
| `id_bytes`, `id_offsets` | the record IDs, end to end, and where each one starts |

The annotation `quality` is special: it states how well the record is imputed, as the squared correlation r² of its dosage
with the true genotype (Beagle's DR2, GLIMPSE2's INFO). Without it every record counts as measured exactly.

## The cohort: `sv-pgs fit`

An NPZ file for `people` rows and one or more models. A model is one trait on one set of training people, so the folds of
a trait are several models.

| | shape | |
|---|---|---|
| `research_ids` | people | a distinct name for each person |
| `store_columns` | people | each person's column in the store |
| `covariates`, `covariate_names` | people × covariates | without an intercept, which every model gets |
| `covariate_columns` | models × covariates | true where the model adjusts for the covariate |
| `targets` | people × models | the trait; 0 and 1 for a binary one |
| `training` | people × models | true where the model trains on the person |
| `model_names`, `trait_types` | models | `quantitative` or `binary` |

A model reads a person's target only where `training` is true. Leave relatives of test people out of training too: the fit
does not look for them.

## The fitted model

`fit` writes a folder with two files: `model.json` holds the names, the trait types, the format and what the model was made
from, `arrays.npz` everything else. The folder scores people without the fit that made it. A model in another format than the
installed version writes is refused: fit it again.

`sv-pgs draws store cohort.npz model output` writes the same model into a new folder, with draws of all its effects together
in place of the draws of each effect on its own. It reads the genotypes many times and is never part of a fit. `score` takes
either folder: the scores are the same, and the variances differ, and with them the probabilities of a binary trait, which
are averages over them. A trait whose fit did not converge gets no draws, and its variances stay NaN.

## The people to score: `sv-pgs score`

An NPZ file with `sample_indices`, the people's columns in the store, each once and in any order; `covariates`, people ×
covariates without an intercept; and `covariate_names`, the model's names in the order of the file's columns. A model
without covariates needs no names.

A model scores another store only when both were built by the biobank pipeline, name their genome build, and hold the same
variants and alleles in the same order and dosage units. Anything else is refused, never scored in part.

## The scores

`scores.npz` holds `model_names`, `sample_indices` as they were given, and one value per person and model of:

- `genetic_mean`, `genetic_variance`: the score. The variance is an estimate from 64 random draws of the effects, which
  alone leaves it uncertain by about 18%, and by more where a few large effects make up the score.
- `linear_predictor`: the score with the intercept and the covariates.
- `predictive_mean`, `predictive_variance`: the trait. For a binary trait the mean is the probability of being a case.

`converged` says, per model, whether its fit reached its own stopping criterion, which does not include the numerical error
of the steps it is made of. Where it is false, the scores are the best state the fit reached, not its solution, and both
variances are NaN. Where it is true, it speaks for the place the fit reached, which need not be the best one. `never_tried`
counts those of a model's `penalty_weights` that the fit never tried to release; each can switch on a part of the prior, such
as an annotation. `fit` and `score` print a warning with the reasons and with what is left open.

A converged fit can also find no genetic variance it can measure: all effects together are then worth less than the tolerance
the fit is solved to. Its scores stay, near 0, but `genetic_variance` is NaN, because a value near 0 would claim that they are
known exactly. `predictive_variance` stays too: what the fit does not explain is part of its noise.
