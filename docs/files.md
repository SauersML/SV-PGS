# What you give and what you get

`sv-pgs example demo` writes one of each input file. A file that doesn't fit is refused with a message that says what is wrong with it.
The files of the Python functions and of the biobank pipeline are on [another page](formats.md).

## Genotypes: `sv-pgs import FILE... STORE`

| File | What is read |
|---|---|
| `.vcf`, `.vcf.gz`, `.bcf` | the imputed dosages (`DS`) where a record has them, else the calls (`GT`). Copy numbers (`CN`) of `<CNV>` records. With an index (`bcftools index`) all processors read, without one only one |
| `.bed` with its `.bim` and `.fam` | PLINK 1. The first allele of the `.bim` counts as ALT, as PLINK 2 writes it |
| `.bgen` | version 1.2 or 1.3, with its `.sample` if it doesn't name the people. The first allele counts as REF |

- **Several files**, such as one for each chromosome or one for the SVs, are put together by their variants, for the people whom all of
  them have. To put different people together, use `bcftools merge` first.
- **Chromosomes 1 to 22 and X** are used. A record with several ALT alleles becomes several variants.
- **A man's one copy of X** counts as two, because in a woman one of her two is silent in most cells. It makes no difference whether a file writes his
  copy as `1`, `1/1` or a dosage up to 1 or up to 2. Who has one copy is read from the genotypes. With too few common SNVs on X it is
  taken from the `.fam` or `.sample` file, or you give a table with the columns `id` and `sex` (`--sex`). People who stay unclear get the likelier number, unless that would be wrong for more than about 1 in 100 of all people: then the import stops and asks for the table. `x_copies.tsv` in the store says who was taken to have how many. The
  ends of X that Y has too are like any other chromosome.
- **Imputed genotypes must be dosages.** A best guess hides how unsure it is, and its effects come out too small. How well each variant is
  imputed is read from `DR2`, `R2` or `INFO`; where the file doesn't say, it is estimated from the dosages.
- **A missing genotype** gets the mean of the other people's.
- **Structural variants** are recognised in a VCF by their alleles, `SVTYPE`, `SVLEN` and `END`. PLINK and BGEN files can say no more than an allele such as `<DEL>`, in either order:
  without a length a fit takes the SV to be of average length. To say more, give a table with `--svs`, with the columns `id` (as in the genotype file), `type` (`DEL`, `DUP`, `INS`, `INV` and so on) and `length`.
  Letters such as `A` and `B` in place of their alleles will do, also for new people's files: see [below](#new-people-sv-pgs-score-result-new_store-people-scores).
- **The genome build** is recognised from the positions of common SNVs, for GRCh37 (hg19) and GRCh38 (hg38). Files with fewer than 25 of the known ones can't tell: there it is read from a VCF's header, where it gives the length of a chromosome, or you
  say it with `--build GRCh38` (or `GRCh37`, `T2T-CHM13`). For GRCh38 a fit knows what each variant does to genes; for the others it does without.

At the end the command says how many variants of each type it found, how well they are imputed, and what it left out and why.

## People: `people.tsv`

A line for each person, with the columns' names in the first line; tabs, semicolons, commas or spaces between them. Between semicolons, `1,5` is read as 1.5; if every comma
could as well set thousands apart, as in `1,750`, write a point or no comma.

| Column | |
|---|---|
| `id` | the person's name in the genotype files. `IID` does as well |
| the traits | a number; or 0 and 1, `no` and `yes`, `control` and `case`, or PLINK's 1 and 2 for a yes/no trait. PLINK's 0 for a missing value has to be `NA`; its -9 is known where nobody else is below 0 |
| the covariates | a number, or a word for a group, such as `female` or a centre's name |
| `family` | optional, `FID` does as well: people with the same one are held out together or not at all |

Write `NA` where a value isn't known. Who lacks a trait doesn't count for it; who lacks a covariate is left out of the fit. Somebody with several lines counts once,
with the mean of the numbers, and nothing where the words, the families or a yes and a no differ. A trait that is the same for everybody is left out, and the others are fitted.
Where one person's value outweighs all others, as a height of 1750000 does, the fit says so: such a value hides everybody else's.

**A table of new people**, for `sv-pgs score`, writes groups and yes/no traits as the table of the fit did. A group that the fit doesn't know is refused: `male` isn't `M`, and where a covariate has only two numbers, such as a
sex of `1` and `2`, a `0` isn't one of them. But a table in which everybody has a `1` fits both ways of writing, so words such as `female` are safer. Somebody from a centre that wasn't
in the fit gets `NA` for it, and then a score but no prediction.

**What belongs among the covariates:** age, sex, whatever differs between batches or centres, and the first principal components of the
genotypes, which `plink2 --pca` makes. Without them a score can learn where people come from instead of what their variants do.

**Relatives** make a score look better than it is if one trains and the other is held out. The fit doesn't look for them. Give them the same
`family`, or leave one of each pair out.

## A published score: `--published-score FILE`

A trait with few cases says little about its variants by itself. A score that others made from a large study can say more, and the fit can build on it: it learns from your people how much the
score counts for each of your traits, and their own effects beside it. Give the option once for each score. A score of a related trait does as well.

- **The file** is one of the [PGS Catalog](https://www.pgscatalog.org), as you download it, packed or not. For genotypes on GRCh38 take the one that ends with `_hmPOS_GRCh38.txt.gz`. A file on another
  build is refused, not converted.
- **One of your own** has the same form: a line `#genome_build=GRCh38`, then a table with the columns `chr_name`, `chr_position`, `effect_allele`, `other_allele` and `effect_weight`, the weight for each copy
  of the effect allele. For a yes/no trait these are logarithms of odds ratios.
- **Association results are no score.** A table with `beta` and `p_value` counts what linked variants share many times over. Give a score that was made from it.
- **Nobody of your people may have been in the study behind the score.** Then the score knows them already: the accuracy comes out too high, and the score counts for too much in new people as well. With made-up
  people an r2 of .27 looked like .29 when a tenth of those held out had been in the study, and like .56 when all of them had. No file says who was in a study, so the program can't see it.
- **What to expect:** about the accuracy of the score itself, in your trait's own unit, as long as the study behind it is much larger than your cohort. With 1,000 made-up people and a study of
  10,000, a measured trait had an r2 with the true genetic value of .08 without the score and .55 with it, and the score alone had .55 too. **The ranges were too narrow there:** those of 90 % held the
  true value of 72 % of new people. For yes/no traits neither is measured yet ([the study](../benchmarks/results/published_gain)).
- **On chromosome X** a man's one copy counts as two here. If the score was made with one, its variants there count for twice as much in men as they should. Its file mostly doesn't say, so the command says how
  much of the score is on X.
- **The variants** are found by position and both alleles. The command says how many are there and how much of the score they carry. One that your genotypes lack is missing for new people too.
- **Files that say less are fine too.** If a file names only the effect allele of a single letter, your genotypes tell the other one. If some of its variants name the other strand, they are turned, and those where
  that can't be seen, with A and T or C and G, count for less, by how often it happens in this file. The command says how many lines it left out and why.
- **In the model** the score is part of the variants' effects, so `sv-pgs score` needs no file. `summary.txt` says how much each score counts for each trait, with the standard error. A score that says
  nothing about a trait gets a weight near 0 and costs about as much as one more covariate. Where your people say nothing beyond the published scores that the fit can measure, the trait still has scores
  from these, but no range, and `summary.txt` says so.

## The result: `sv-pgs fit STORE PEOPLE RESULT`

The traits are fitted twice. **A first model** learns without one in five people and is measured on these. **The model itself** then learns from everybody. So the accuracy is that of a model from four fifths
of the people. The final one should be a little better, but nobody is left to measure that.

Who is held out is drawn from their names, so they are the same in every run and for every trait. `--hold-out 0.1` holds out a tenth, `--hold-out COLUMN` those whom a column marks with 1. With
`--hold-out 0` there is only the fit on everybody, and nothing says how good it is.

`summary.txt` has the result in words. It is written last: if it is there, the run is finished. All tables have tabs between their
columns and `NA` where there is no value.

### `accuracy.tsv`: how good the first model is in the people held out from it

| Column | |
|---|---|
| `trait`, `kind` | the trait, and whether it is `measured` or `yes/no` |
| `people`, `cases` | how many people were held out, and how many of them have a yes/no trait |
| `from` | what predicts: the genetic `score` alone, the `covariates` alone, or `both` |
| `measure` | `r2`, the share of the variance explained, for a measured trait: for the score, of what the covariates leave. `auc` for a yes/no trait: the chance that a case has a higher value than somebody who isn't one, 0.5 for a useless prediction |
| `value`, `low`, `high` | the measure and its 95% range, which says how much the people held out leave open. An r2 below 0 means that the prediction goes the wrong way |
| `learned_from` | how many people the model that was measured learned from |
| `note` | why there is no value |

### `held_out_scores.tsv`, and the table that `sv-pgs score` writes

A line for each person and trait. **For a study on the same people take `held_out_scores.tsv`**, which has the scores of the first model for the people it didn't see. The final model learned from
everybody in the fit, so the scores that it gives these people look better than they are.

| Column | |
|---|---|
| `id`, `trait` | |
| `score` | the genetic score, against the average of the people in the fit: in the trait's own unit, or in log odds for a yes/no trait |
| `score_low`, `score_high` | the score's 90% range: how unsure the genetic score is, not the trait, which varies much more. **Too narrow for yes/no traits**: see below |
| `prediction` | what score and covariates say together: the trait, or the chance to have it. `NA` for who lacks a covariate |
| `observed` | the trait as the table of people has it |
| `used_as` | what they were to the model that gives the score: `training`, `held out`, `new` for people whom the fit didn't know, or `not told` where the model is a version to give away, which doesn't say who trained it |

**For measured traits the range is about right.** In simulated traits with a heritability of .5, learned from about 700 to 2,000 people, it held the true genetic value of 89 to 93% of new people
([the runs](../benchmarks/results/ranges_of_scores/README.md)). A trait with little to find in a small study gets less: about 85% with 1,000 people and a heritability of .05.
**For yes/no traits it is too narrow:** it held 66 to 78% ([the runs](../benchmarks/results/correctness/README.md)).

The chance in `prediction` is that of people like those in the table. Where cases were collected on purpose, it is higher than in the
population.

### `variant_types.tsv`: what each type of variant contributes

**Experimental: estimates without ranges**, because the ranges of the present fit are too narrow
([the runs and all definitions](../benchmarks/results/variant_effects/README.md)). The table draws no conclusions, such as that one type
matters more than another, and its numbers don't support any yet.

| Column | |
|---|---|
| `trait`, `status` | |
| `type`, `variants` | the type of variant, and how many of them the fit used |
| `quantity`, `estimate` | what is estimated, from the table below. Effects are in standard deviations of what the covariates leave of the trait; with `--prevalence`, in those of a yes/no trait's liability |
| `assumed_low`, `assumed_high` | in the rows `model_...`: the range that the model expected before it saw the trait |
| `left_of_prior`, `chance_it_matters` | in the same rows: how much the trait said about it, see below |
| `note` | what to know about this number |

| `quantity` | |
|---|---|
| `genetic_variance` | how much of that variance people's genetic values have |
| `share` | the type's share of the genetic variance; `share_with_others` is the part of it that it holds together with linked variants of other types |
| `share_through_genes` | the part of the share that comes through effects which all variants changing the same gene have in common; the rest of the share is the variants' own ([how](model.md)). Only where the fit knew the genes |
| `share_per_variant` | the share over the type's share of the variants: 1 for an average type |
| `ratio_to_small` | its mean squared effect over that of SNVs and short indels of the same frequency; no number where the data leave it open by more than a factor of 100 |
| `variance_beyond_small` | how much more variance its variants have than as many SNVs and short indels of the same frequency would, each variant's counted alone; below 0 if they have less |
| `variants_with_50%`, `_80%`, `_95%` | the fewest variants that hold so much of the type's variance; `effective_variants` says in one number how many share it |
| `above_0.01`, `above_0.03`, `above_0.1` | the share of its variants whose effect per allele is larger |
| `slope_with_frequency`, `slope_with_length` | how the log of the mean squared effect changes with that of 2p(1 - p), p the frequency, and with the log10 of an SV's length |
| `model_ratio`, `model_slope_with_frequency`, `model_slope_with_length` | no result: what the model assumed about the ratio and the slopes, see below |

A variance or a share is the mean over draws of all effects, so the shares of all types add up to 1; a ratio, a slope or a count is the median.
All of it comes from the effects after the data, none from what the learned prior expects. A note says so if the fit did not settle, and a
trait in which the fit found no genetic variance it can measure gets a single row. The variances of a yes/no trait and its counts of effects above a
size need its share in the population, which the people in the table don't tell where cases were collected on purpose. If you know it, say so with `--prevalence TRAIT=SHARE`, such as
`--prevalence diabetes=0.1`. A finished result takes it too: the same command with this option keeps the models and makes only this table and `summary.txt` anew. Without it these rows are missing.

**A number can come from where the fit starts.** The effects are drawn under a prior that is learned from the same trait. It starts from a published
slope with frequency of -0.5, for yes/no traits flatter below a frequency of about 0.6%, and from no difference between kinds of variants or between short and
long ones. A weak trait hardly moves it. So a ratio near 1 can mean "not learned from this trait", and a slope near -0.5 can be the published one. The rows
say so. For a measured trait the rows `model_...` tell what the model assumed before it saw the trait. Its number for the ratio is one for all types of SVs together and another for repeats, each
against SNVs alone, while the ratio itself counts short indels among the small variants. That for the frequency is one for all variants, that for the length one for all SVs.

- `assumed_low`, `assumed_high`: before the data, this number lay between these two with a chance of 95%. An estimate within them can be little more than what was assumed.
- `left_of_prior`: how wide the interval of this number still is after the data, in units of its width before them, both on the log scale for the ratio.
- `chance_it_matters`: the chance that the law needs this number at all. Before the data it is 0.5.

With `left_of_prior` near 1 and `chance_it_matters` near 0.5, the trait said nothing about this number. **`left_of_prior` often makes a trait look more telling than it was:**
the interval after the data is still too short, which is also why the table doesn't give that interval. A small width alone is no finding either: together with a small chance it says that the number stayed close to where it started. A yes/no trait has no such rows.

**The table shows too little for SVs that are typed with errors.** An SV typed with an r2 of 0.9 gives on average about half of its variance to the small variants that are inherited with it, and
the table counts that part for them: 62% of a deletion's variance, 58% of an insertion's, 36% of that of an SV in a tandem repeat. The common SVs make this average. The typical SV is rare and gives away 12%.
The row `all_structural` has the SVs outside of repeats, which give away 59%: if they hold 5% of the genetic variance (assumed) and are typed with an r2 of 0.9 (assumed), it shows 1.9%.
Of what is booked on small variants, about 2.5% belongs to SVs, if all SVs, those in repeats included, hold 5% (assumed): about 1.0% to deletions, 0.6% to insertions and 0.8% to SVs in tandem repeats.
With 10% in place of 5% (assumed) all of this is about twice as much. How well your SVs are typed, the fit doesn't know. These numbers are
[calculated from public genomes](../benchmarks/results/sv_neighbours/README.md) for very many people, not measured in a fit. With today's learned prior the SVs' share comes out too low even where they are
typed well ([the runs](../benchmarks/results/ranges_by_type/README.md)).

**The variances usually come out too small.** Over 285 simulated traits whose effects evolved
([`evolved_traits`](../benchmarks/results/evolved_traits/README.md)), the variants' own variances added up to 70% of the truth for single letters,
66% for indels and 57% for deletions. So the share of deletions comes out too low as well, by about a sixth in these sums. With the true prior given it
was 92, 85 and 67%: for small variants most of the gap comes from the learned prior, for deletions most of it doesn't.

### The other files

| File | |
|---|---|
| `people.tsv` | for each trait who trained both models (`training`), who was `held out first` and trained only the final one, and `NA` for who lacks the trait |
| `model/` | the model for `sv-pgs score`, with every variant. One of another version of the package is refused: fit it again |
| `first_model/` | the first model, which the accuracy is of. `sv-pgs share` measures its price on it |
| `columns.tsv` | how the table of people was read, for `sv-pgs score` to read another one alike: which value of a yes/no trait means yes, and the groups of each covariate, first the one that the others are compared with, or its numbers if it has no more than two |
| `sites.vcf.gz` | the variants that the model knows, without genotypes |
| `neighbours.npz` | for each variant that carries the scores, a few beside it that stand in where new people's files lack it, for `sv-pgs score` |
| `log.txt` | everything the run said, with times and memory |
| `gene_effects.tsv` | for each trait and each variant that breaks or adds a whole gene: which `genes`, with a minus before one that it takes a copy from; its `effect` per allele and the standard `error` of that; and what of the effect is its `own` and what comes `through_genes`, so is shared by all that change the same genes. Only where the fit knows the genes ([what each variant does](formats.md#what-each-variant-does)) |

## New people: `sv-pgs score RESULT NEW_STORE PEOPLE SCORES`

Import their files like any others. They needn't come from the same laboratory, array or imputation, only from the same genome build. `score` finds the
model's variants among theirs and says how many are there, and how much of the score's variance those carry at least.

- **The same variant** has the same position and the same two alleles. An SV without a sequence, such as `<DEL>`, also needs the same end or length. One that is only near counts
  as missing.
- **Letters for an SV,** such as `A` and `B` in a PLINK file: the SV is found by its position and its ID, or by its position, type and length if `sv-pgs import` got them with `--svs`. Which letter is
  the SV follows from how common each is, and from the rule that the file's other SVs show. Where neither settles it, the SV counts as missing. `score` says how many SVs are missing, and how much of
  the score's variance they carry at most.
- **The other allele counted,** as PLINK does where it is rarer, or the other strand: recognised and turned round. Where that can't be told, as for an A/T variant in a file with
  strands mixed, the variant counts as missing.
- **A missing variant** gets what is expected of it, for everybody: the average of the people in the fit. If the file lists only what somebody has, as a VCF of one person does, a variant that
  isn't in it is most likely not there, and counts like that. Which it is, the file's own variants tell.
- **Its neighbours** in the file, the variants close to it, carry the part of its effect that they tell. Which they are and how well they do it, the fit learned from its own people.
- **The range** grows by what stays unknown. In people of other ancestry the neighbours can be further off than in the people of the fit. `score` measures that for each person, on variants that
  the file does have, makes their range as wide as it says, and tells you how much of the missing variants the neighbours bring back in these people.

Impute an array's genotypes before you import them: that brings most small variants back.

## A version to give away: `sv-pgs share RESULT STORE PEOPLE OUTPUT --carriers N`

The full model holds rare variants, so make this version before you pass it on. `STORE` and `PEOPLE` are those of the fit, whose result stays as it is.

- **A variant stays** for a trait if at least `N` of the people who trained it carry the rarer allele. A dosage counts as the nearest number of copies, and of a copy number those count who
  have another one than most.
- **A trait is left out** if fewer than `N` people trained it, are its cases or aren't, or tell the effect of one of its covariates, such as a small centre. The command says which.
- **`OUTPUT` holds** `model/`, `columns.tsv` and `sites.vcf.gz` with what stays, `accuracy.tsv` and `summary.txt`, which says how many variants went and what that costs: the accuracy of the first model
  without the same variants, in the people held out from it, beside that with all. No table there counts fewer than `N` people, none lists anybody, and the model has no fingerprints of the data.

`sv-pgs score OUTPUT ...` takes it like the result of a fit. What the rare variants would add is missing for everybody, so the range is wider. Who was in the fit it can't tell, and in those people a score
looks better than it is. So where the table has the trait too, the accuracy is measured only with `--new`, by which you say that nobody in it was in the fit.

## When a fit did not settle

A trait is learned twice, from starts far from each other, and its score is the average. The fit of a measured trait has settled where that score hardly
changes any more in the last passes over the genome. `log.txt` says for every trait by how much it did, and how well the two scores correlate. A
yes/no trait has settled where both starts give the same scores, or the trait can't tell their two laws apart, and neither still moves. Otherwise
`summary.txt` says so. The scores are then those of the state the fit reached, and can be far from the best ones. The accuracy in the people held out is true of the first model as it is. Where the final
model didn't settle, it need not be as good.

A trait can also have **no fit** at all, for example with fewer people than covariates. It has no scores, the tables give the reason, the other traits
are fitted as usual, and the command ends with exit status 3 instead of 0.
