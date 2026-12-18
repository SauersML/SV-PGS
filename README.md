# SV-PGS

A polygenic score predicts a trait from a person's genome. SV-PGS learns one from people whose genotypes and trait are known. It puts all kinds of variants into one Bayesian
model, SNVs and short indels as well as structural variants and copy numbers, and learns from the data how large the effects of each kind tend to be.

**Worth it** if you have structural variants for the same people, called or imputed, and thousands of people. In simulations an SV adds its full effect to a score once the number of
people times the share of the trait's variance that it explains is about 30: with 100,000 people, an SV that explains 0.03% ([when SVs help](docs/when_svs_help.md)).

**Not worth it** if your SVs act no more often and no more strongly than other variants: then not even the best possible score gains from them. For traits in which very many variants have a small effect,
LDpred2 explained 0.014 more of the variance in our [comparison](benchmarks/results/yardstick/README.md), which was made with an earlier version.

**Not finished:** yes/no traits with few cases, where ridge regression finds more today, and every statement of how sure a score or an effect is. Both are being repaired. How long a fit of 100,000 people
with millions of variants takes hasn't been measured yet.

## Install

On Linux with Python 3.12 or later. For an NVIDIA card, put `sv-pgs[gpu] @ ` before the address.

```bash
python3 -m venv sv && source sv/bin/activate
pip install "git+https://github.com/SauersML/SV-PGS"
```

## Try it

The first line writes made-up data: 2,000 people whose height is known, and 200 new ones. The others learn a score from the first and give it to the new ones:

```bash
sv-pgs example demo
sv-pgs import demo/genotypes.vcf.gz demo/store
sv-pgs fit demo/store demo/people.tsv demo/result --traits height --covariates age,sex
sv-pgs import demo/new_genotypes.vcf.gz demo/new_store
sv-pgs score demo/result demo/new_store demo/new_people.tsv demo/new_scores.tsv
```

On four processors that took about three minutes, nearly all of it because a machine compiles the fit's loops the first time. The same `fit` once more took five seconds. `fit` ends with what it found:

```
height, in 405 people held out from a first model, which learned from 1,595 others: share of the variance explained
  age, sex alone: 0.464 (95% range 0.391 to 0.533)
  with the genetic score: 0.663 (95% range 0.606 to 0.714)
Of what age, sex leave, the genetic score explains: 0.364 (95% range 0.289 to 0.438)
The final model learned from everybody. It should be a little better than that, but nobody is left to measure it.

height, share of the genetic variance by type of variant (experimental, an estimate without a range):
  deletion: 29.7% from 57 variants, 9.5% of all
  snv: 70.3% from 543 variants, 90.5% of all
```

In these data the truth is known: genes make half of what age and sex leave of height, so no score could explain more than 0.5, and the deletions make 40% of that half. The
fit found 29.7%: [such shares usually come out too small](docs/files.md#variant_typestsv-what-each-type-of-variant-contributes). If a fit did not settle, it says so, and [this is what it means](docs/files.md#when-a-fit-did-not-settle).

**What it means.** `fit` learns twice. A first model learns without one in five people and then predicts their height: the first lines say how well, and that is how good the score is for people like
yours. The model itself then learns from everybody. **In a study on these same people** use `held_out_scores.tsv`, the first model's scores for the people it didn't see: the final model has seen
everybody, so its scores for them look too good.

For people of other ancestries a score can be much worse: in simulations one from 10,000 Europeans explained 0.290 of a trait in admixed Africans, and one from as many people of five groups 0.565
([what drives accuracy](docs/what_drives_accuracy.md)).

`demo/result` holds these numbers and the models, and `demo/new_scores.tsv` has a line for each new person. The tables open in any spreadsheet. [Every column is explained here](docs/files.md).

## Your own files

- **Genotypes:** VCF, BCF, PLINK 1 (`.bed`) or BGEN; several files at once if you have one for each chromosome. Imputed genotypes must be dosages, not best guesses.
- **SVs** in a VCF are recognised by themselves. For PLINK and BGEN, `--svs` takes a table with the columns `id`, `type` and `length`, and `--build GRCh38` says that the positions are of that genome build, for which a fit knows what each variant does to genes.
- **People:** a table with a column `id`, the traits and the covariates, and `NA` where a value isn't known. A yes/no trait is 1 or 0. Always give age, sex and the first principal components of the genotypes (`plink2 --pca` makes them) as covariates.
- **Relatives:** give them the same value in a column `family`, so that they are held out together. Otherwise the score looks better than it is.
- **New people:** a store and a table of their own, as in the example, with the covariates written as in the fit's table. `score` finds the variants by position and alleles, and says how much of the score
  their files carry at least.
- **To pass a model on:** the full one holds rare variants, so first make a version without them, `sv-pgs share demo/result demo/store demo/people.tsv demo/shared --carriers N`. It keeps the variants that at least `N` of the people in
  the fit carry, and says what the others cost. The rules of your data say how large `N` must be: where counts up to 20 may not be shown, it is 21.

`sv-pgs fit ... --check` says who would be used and how much memory it needs, and stops. A run that was stopped goes on when you give the same command again. [More on running it](docs/running.md).

## More

[The model](docs/model.md) · [what drives accuracy](docs/what_drives_accuracy.md) · [comparisons and timings](benchmarks/README.md) · [the All of Us pipeline](docs/biobank.md) · [working on the code](docs/developing.md)

AGPL-3.0-or-later
