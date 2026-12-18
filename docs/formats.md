# The files of the Python functions and of the biobank pipeline

Whoever uses the command `sv-pgs` needs [another page](files.md). Here is what lies below it: the store, and the arrays that `sv_pgs.fit_model.write_model`,
`sv_pgs.artifact.write_predictions` read and write. Every file is checked when it is read, and one that does not fit is refused with a message
that says why.

## The genotype store

`sv_pgs.dosage_store.write_dosage_store` writes a store from blocks of codes `[records, people]`, a `VariantTable` with
one row per record, in ascending order of chromosome and position, and each record's REF and ALT, by which a model knows
its records in another store. `sv-pgs import` makes one from VCF, BCF, PLINK and BGEN files, with `sites.vcf.gz`, its
records without genotypes, in it. Such a store names its people as the files do.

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

## What each variant does

A fit adds the columns `gene_change`, `coding_share`, `gene_tolerance`, `log_tss_distance`, `promoters` and `enhancers` below by itself where the store's files are of
genome build GRCh38, from a table that comes with the package (`sv_pgs.known_genes`). They are in memory only, and one that the store has already stays. What one replaced base
does to the protein, it tells from the store's column `replaced_base` and the table's coding sequences. `sv-pgs import` writes that column: 1 + 4 × REF + ALT for a single base in place of
another, counted as A 0, C 1, G 2, T 3, and 0 for every other record. No fit learns from it. In a store without it, and where REF isn't the genome's base, one replaced base of a coding sequence is a
`coding base`, whether or not it changes the protein.

```
sv-pgs annotate store tables
```

writes annotations into a store that `sv-pgs import` made, from which the prior can learn how large effects are. For any other store,
`sv_pgs.function_annotations.annotate_store` takes a VCF with the store's records in the store's order, one ALT allele each. `tables` is a folder with the public tables that
`sv-pgs annotate --help` lists with their addresses, versions and terms, all for genome build hg38. The largest, the
conservation of each base, has 9.6 GB. A VCF of another build is refused, because its reference bases differ.

SVs and small variants share the columns. An SV is described by all the bases that it removes or doubles, a small variant by
those that it changes, an insertion by the two bases that it comes between, and an inversion by the two at each of its ends.

| | |
|---|---|
| `gene_change` | what happens to a gene, the last that applies: `outside exons`, `untranslated`, `synonymous`, `coding base`, `amino acids`, `part doubled`, `copy added`, `copy lost` |
| `coding_share` | log(1 + the share of a gene's coding sequence that is removed, doubled, changed or no longer read, summed over genes) |
| `gene_tolerance` | how well the gene tolerates losing a copy (gnomAD's LOEUF; low means badly): the least tolerant gene changed, or else the gene with the nearest start |
| `log_tss_distance` | log(1 + bases to the nearest start of a protein-coding gene), 0 for an SV that contains one |
| `conservation` | the highest conservation (phyloP over 241 mammalian genomes) of the changed bases; missing where no other mammal has them |
| `conserved_bases` | log(1 + the number of changed bases with a phyloP of 2.27 or more, a false discovery rate of 5%) |
| `promoters`, `enhancers` | log(1 + the number of promoter-like and of enhancer-like elements touched, by ENCODE) |
| `duplicated_share` | the share of the changed bases in segmental duplications |
| `sv_length` | the variant's length, only where the store has none yet |

None of the tables was made from associations with traits. An annotation that was would hand the fit a part of its answer.

**The gene table** `genes.tsv.gz`, in the store, has a line for each record and gene whose coding sequence or splice sites the record changes:
the `record`'s row in the store, `chromosome`, `position`, `gene`, `change`, `working_copies` and `coding_share`.
`working_copies` is what one allele adds: -1 for a broken or removed gene, 1 for a gene doubled as a whole. It is empty where the
effect isn't known: amino acids changed, a part of the gene doubled, or a stop or shifted frame so near the end that the cell keeps
the RNA. A record without a line isn't known to change a protein, which doesn't mean that it is harmless. Everything refers to
the gene's MANE Select transcript; a variant can spare it and break another one.

## The cohort: `write_model`

An NPZ file for `people` rows and one or more models. A model is one trait on one set of training people, so the folds of
a trait are several models.

| | shape | |
|---|---|---|
| `research_ids` | people | a distinct name for each person |
| `store_columns` | people | each person's column in the store |
| `covariates`, `covariate_names` | people × covariates | without an intercept, which every model gets |
| `covariate_columns` | models × covariates | true where the model adjusts for the covariate |
| `targets` | people × models | the trait; 0 and 1 for a binary one; NaN where it isn't known |
| `training` | people × models | true where the model trains on the person |
| `model_names`, `trait_types` | models | `quantitative` or `binary` |

A model reads a person's target only where `training` is true. Someone with a target who isn't trained on is held out: nothing of
them is read for that model, not even their genotypes. Someone without a target just doesn't count for the model. Binary traits
that differ only in who doesn't count are fitted side by side, which is much faster than one after the other. Leave relatives of test people out of training too: the fit
does not look for them.

## The fitted model

`write_model` writes a folder with two files: `model.json` holds the names, the trait types, the format and what the model was made
from, `arrays.npz` everything else. The folder scores people without the fit that made it. A model in another format than the
installed version writes is refused: fit it again.

## The people to score: `write_predictions`

An NPZ file with `sample_indices`, the people's columns in the store, each once and in any order; `covariates`, people ×
covariates without an intercept; and `covariate_names`, the model's names in the order of the file's columns. A model
without covariates needs no names.

A model scores another store only when both have the same genome build, variants and alleles in the same order and
dosage units. Anything else is refused. `sv_pgs.other_records.carried_over` makes the model for a store with other
records, as `sv-pgs score` does, if both have their `sites.vcf.gz`. A store without recorded alleles can be fitted, and its
model scores that store and no other.

## The scores

`scores.npz` holds `model_names`, `sample_indices` as they were given, and one value per person and model of:

- `genetic_mean`, `genetic_variance`: the score. The variance is an estimate from 64 random draws of the effects, which
  alone leaves it uncertain by about 18%, and by more where a few large effects make up the score. For a yes/no trait, whose
  effects are not sampled, it is usually too small. With fits of that kind, on simulated traits of 1,000 people and 600 records, the score plus or minus 1.64 standard deviations held the true
  genetic value of 66 to 78% of the people, not of 90% ([the runs](../benchmarks/results/correctness/README.md)).
  Those of a measured trait, whose effects are sampled, held 80 to 89% in the same kind of data.
- `genetic_low`, `genetic_high`: the ends of the score's 90% range, straight from the same 64 draws, so it can be lopsided. It is a range for the person's genetic value, as far as the store's
  variants carry it, and not for the trait, which varies much more. It holds the truth a little more often than the score plus or minus 1.64 standard deviations (measured traits: .5 to 1.1 points).
  The 90% is an average over traits, not a promise for each. A trait with little to find in a small study gets less even where the law of its effects is known, because how much there is to find
  is not: with 1,000 people, 600 records and a heritability of .05 the range then holds about 85%, with one of .5 about 90%.
- `linear_predictor`: the score with the intercept and the covariates.
- `predictive_mean`, `predictive_variance`: the trait. For a binary trait the mean is the probability of being a case.

A model whose fit failed has no column, and nothing stands in for it: `failed` names it and `failed_reasons` says why. The other
models are scored as usual. Where every fit failed, nothing is written.

`converged` says, per model, whether its fit settled. A trait learns the law of its effects twice, from starts far from each other, and its score is the average. A measured trait has settled where
that score no longer changes: the certificate's `law_change` is the r2 it lost between its last two passes over the genome and the two before, with its standard error `law_change_error`, and
`law_alike` the correlation of the two scores. More than .01, by three errors, is not settled; another seed changes r2 by about as much. Nor has it settled where one start is stuck so far from the
other that the average loses more than that. A yes/no trait has settled where both starts give the same scores
or the trait can't tell the two laws apart, and neither still moves. The certificate's `law_apart` is the r2 lost between the two starts, with its standard error
`law_apart_error`, `law_evidence` the nats by which the trait tells their laws apart, `law_chance` the r2 lost to chance in the chains, and `law_drift` how many standard errors the numbers still moved.
Where it has not settled, the scores are those of the laws it had, with their variances.

For a yes/no trait `converged` says whether the search for its prior reached its own stopping criterion, which does not include the numerical error
of the steps it is made of, with every part of the prior tried. Where it is false, the scores are the best state the fit
reached, not its solution. Where it is true, it speaks for the place the fit reached, which need not be the best one.
`never_tried` counts those of a model's `penalty_weights` that the fit never tried to release, or for which no trial gave the evidence a value; each can switch on a part of
the prior, such as an annotation, and a fit with one left has not converged. If that is all it lacks, its scores keep their
variances. If its search stopped short of the criterion, both variances are NaN. Fitting and scoring print a warning with the
reasons and with what is left open, these weights by name.

`converged` does not speak for the sampling of a measured trait's posterior, whose own error is the model's `chains_error`: a share of the score's variance, and a warning above 1/64.

A converged fit can also find no genetic variance it can measure: all effects together are then worth less than the tolerance
the fit is solved to. Its scores stay, near 0, but `genetic_variance` and the range are NaN, because a value near 0 would claim that they are
known exactly. `predictive_variance` stays too: what the fit does not explain is part of its noise.
