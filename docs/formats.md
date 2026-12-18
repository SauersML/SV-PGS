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

## What each variant does: `sv-pgs annotate`

```
sv-pgs annotate store sites.vcf.gz tables genes.tsv.gz
```

writes annotations into a store, from which the prior can learn how large effects are. `sites.vcf.gz` has the store's records
in the store's order, with one ALT allele each; its genotypes aren't read. `tables` is a folder with the public tables that
`sv-pgs annotate --help` lists with their addresses, versions and terms, all for genome build hg38. The largest, the
conservation of each base, has 9.6 GB. A VCF of another build is refused, because its reference bases differ.

SVs and small variants share the columns. An SV is described by all the bases that it removes or doubles, a small variant by
those that it changes, an insertion by the two bases that it comes between, and an inversion by the two at each of its ends.

| | |
|---|---|
| `gene_change` | what happens to a gene, the last that applies: `outside exons`, `untranslated`, `synonymous`, `amino acids`, `part doubled`, `copy added`, `copy lost` |
| `coding_share` | log(1 + the share of a gene's coding sequence that is removed, doubled, changed or no longer read, summed over genes) |
| `gene_tolerance` | how well the gene tolerates losing a copy (gnomAD's LOEUF; low means badly): the least tolerant gene changed, or else the gene with the nearest start |
| `log_tss_distance` | log(1 + bases to the nearest start of a protein-coding gene), 0 for an SV that contains one |
| `conservation` | the highest conservation (phyloP over 241 mammalian genomes) of the changed bases; missing where no other mammal has them |
| `conserved_bases` | log(1 + the number of changed bases with a phyloP of 2.27 or more, a false discovery rate of 5%) |
| `promoters`, `enhancers` | log(1 + the number of promoter-like and of enhancer-like elements touched, by ENCODE) |
| `duplicated_share` | the share of the changed bases in segmental duplications |
| `sv_length` | the variant's length, only where the store has none yet |

None of the tables was made from associations with traits. An annotation that was would hand the fit a part of its answer.

**The gene table** `genes.tsv.gz` has a line for each record and gene whose coding sequence or splice sites the record changes:
the `record`'s row in the store, `chromosome`, `position`, `gene`, `change`, `working_copies` and `coding_share`.
`working_copies` is what one allele adds: -1 for a broken or removed gene, 1 for a gene doubled as a whole. It is empty where the
effect isn't known: amino acids changed, a part of the gene doubled, or a stop or shifted frame so near the end that the cell keeps
the RNA. A record without a line isn't known to change a protein, which doesn't mean that it is harmless. Everything refers to
the gene's MANE Select transcript; a variant can spare it and break another one.

## The cohort: `sv-pgs fit`

`sv-pgs memory store cohort.npz` says how much memory the fit of such a file takes, and fits nothing. It doesn't grow with the number of traits: a finished one
waits on the disk. `fit` says the same before it begins, and ends at once where the machine or its graphics card is too small.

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

`fit` writes a folder with two files: `model.json` holds the names, the trait types, the format and what the model was made
from, `arrays.npz` everything else. The folder scores people without the fit that made it. A model in another format than the
installed version writes is refused: fit it again.

## What a model says about types of variants: `sv-pgs effects`

Experimental: estimates without intervals, because the intervals of the present fit are too narrow (`benchmarks/results/variant_effects`,
with all definitions). The command reads a model,
its store and an NPZ file with `sample_indices`, the people the variance is taken over; a few thousand of the training people are enough. The file of the people to score will do.
`prevalence`, one value per model, puts the effects of yes/no traits on the liability scale (NaN for measured traits).

It writes one row per model, type of variant and quantity, with an estimate. Effects are in standard deviations of what the covariates leave of the trait:

| `quantity` | |
|---|---|
| `genetic_variance` | how much of that variance people's genetic values have |
| `share` | the type's share of the genetic variance; `share_with_others` is the part of it that it holds together with linked variants of other types |
| `share_per_variant` | the share over the type's share of the variants: 1 for an average type |
| `ratio_to_small` | its mean squared effect over that of SNVs and short indels of the same frequency; no number where the data leave it open by more than a factor of 100 |
| `variance_beyond_small` | how much more variance its variants have than as many SNVs and short indels of the same frequency would, each variant's counted alone; below 0 if they have less |
| `variants_with_50%`, `_80%`, `_95%` | the fewest variants that hold so much of the type's variance; `effective_variants` says in one number how many share it |
| `above_0.01`, `above_0.03`, `above_0.1` | the share of its variants whose effect per allele is larger |
| `slope_with_frequency`, `slope_with_length` | how the log of the mean squared effect changes with that of 2p(1 - p), p the frequency, and with the log10 of an SV's length |

A variance or a share is the mean over draws of all effects, so the shares of all types add up to 1; a ratio, a slope or a count is the median. All of it comes from the effects after the data, none from what the learned prior expects. A note says so if the fit did not settle, and a
model that found no genetic variance it can measure gets a single row. The table draws no conclusions, such as that one type matters more than another, and its
numbers don't support any yet.

**A number can come from where the fit starts.** The effects are drawn under a prior that is learned from the same trait. It starts from a published slope with frequency of -0.5, flatter below a frequency of about 0.6%, and from no difference between
kinds of variants or between short and long ones. A weak trait hardly moves it. So a ratio near 1 can mean "not learned from this trait", and a slope near -0.5 can be the published one. The rows
say so. For a measured trait, whose law of effects is learned from samples, two columns tell how much it learned about the ratio and the slopes:

- `left_of_prior`: how wide the interval of the law's own number for this still is after the data, in units of its width before them.
- `chance_it_matters`: the chance that the law needs this number at all. Before the data it is 0.5.

Near 1 and 0.5 the trait said nothing about it. A small width alone is no finding: together with a small chance it says that the number stayed close to where it started. The number for the ratio is one for all
types of SVs together and another for repeats, each against SNVs alone, while the ratio itself counts short indels among the small variants. That for the length is one for all SVs. `nan` stands where the
law has no such number: for yes/no traits.

**The variances usually come out too small.** Over 285 simulated traits whose effects evolved ([`evolved_traits`](../benchmarks/results/evolved_traits/README.md)), the
variants' own variances added up to 70% of the truth for single letters, 66% for indels and 57% for deletions. So the share of deletions comes out too low as well, by about a sixth in
these sums. With the true prior given it was 92, 85 and 67%: for small variants most of the gap comes from the learned prior, for deletions most of it doesn't.

## The people to score: `sv-pgs score`

An NPZ file with `sample_indices`, the people's columns in the store, each once and in any order; `covariates`, people ×
covariates without an intercept; and `covariate_names`, the model's names in the order of the file's columns. A model
without covariates needs no names.

A model scores another store only when both were built by the biobank pipeline, name their genome build, and hold the same
variants and alleles in the same order and dosage units. Anything else is refused, never scored in part.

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
models are scored as usual. `fit`, `score` and `effects` then write their output, name the failed models once more and end with
exit status 3 instead of 0. Where every fit failed, `score` and `effects` write nothing and end with 1.

`converged` says, per model, whether its fit settled. A measured trait learns the law of its effects twice, from starts far from each other: it has settled where
both give the same scores or the trait can't tell the two laws apart, and their numbers have stopped moving. The certificate's `law_apart` is the r2 lost between the two starts, with its standard error
`law_apart_error`, `law_evidence` the nats by which the trait tells their laws apart, `law_chance` the r2 lost to chance in the chains, and `law_drift` how many standard errors the numbers still moved.
Where it has not settled, the scores are those of the laws it had, with their variances.

For a yes/no trait `converged` says whether the search for its prior reached its own stopping criterion, which does not include the numerical error
of the steps it is made of, with every part of the prior tried. Where it is false, the scores are the best state the fit
reached, not its solution. Where it is true, it speaks for the place the fit reached, which need not be the best one.
`never_tried` counts those of a model's `penalty_weights` that the fit never tried to release, or for which no trial gave the evidence a value; each can switch on a part of
the prior, such as an annotation, and a fit with one left has not converged. If that is all it lacks, its scores keep their
variances. If its search stopped short of the criterion, both variances are NaN. `fit` and `score` print a warning with the
reasons and with what is left open, these weights by name.

`converged` does not speak for the sampling of a measured trait's posterior, whose own error is the model's `chains_error`: a share of the score's variance, and a warning above 1/64.

A converged fit can also find no genetic variance it can measure: all effects together are then worth less than the tolerance
the fit is solved to. Its scores stay, near 0, but `genetic_variance` and the range are NaN, because a value near 0 would claim that they are
known exactly. `predictive_variance` stays too: what the fit does not explain is part of its noise.
