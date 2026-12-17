# What does a score lose when genotypes are estimated instead of measured, and does SV-PGS treat the uncertain ones rightly?

*Design, expectations and rules, written before the first fit. Not known yet.*

Most genotypes in large studies are estimated: imputed from an array, or called from few reads. Each comes as a dosage with a quality, the squared correlation with the true genotype.
Three questions, for structural variants (SVs, 50 bp or more) and for small variants:

1. **Loss.** How much r2 goes at a quality of 0.9, 0.7, 0.5 and 0.3?
2. **Size.** Do uncertain variants get too large or too small effects?
3. **Telling.** Does it help to tell the fit each variant's quality?

[`sv_pays`](../sv_pays) has shown the first for SVs called as 0, 1 or 2. Small variants, dosages, and questions 2 and 3 are new.

## What is done

Mosaics of public haplotypes: 10,000 people in training, 5,000 held out, 10,000 records of 5 Mb of chromosome 22 with all 176 SVs. Three measured traits with 16 seeds each: 10% of the SVs
and 1% of the others causal, a causal SV with 10 times the variance, at a heritability of 0.05 and of 0.2; and every record causal, at 0.2. The first at 0.2 also as a yes/no trait with 10% cases.
People, effects and noise stay the same; only the genotypes change.

| Genotypes | Quality | Errors |
|---|---|---|
| `exact` | 1 | none |
| `svs_Q`, `small_Q`, `all_Q` | 0.9, 0.7, 0.5 or 0.3 for the SVs, the others, or all | everybody's own; the dosage is the mean of the genotype given a reading |
| `mixed` | each record's own, evenly from 0.3 to 1 | the same |
| `mixed_guesses` | the same | the same readings as 0, 1 or 2 instead of dosages |
| `imputed` | what comes out; below 0.3 left out | those of imputation from 250 common SNVs per megabase: they follow the haplotype |
| `imputed_alone` | as in `imputed`, record by record | everybody's own |

Each is fitted by the package (`told`), by ridge regression, and scored with the true effects (`known_effects`). For `mixed` and `imputed` the package is also given every quality as 1 (`untold`), or the
quality as an annotation too (`annotated`). `true_prior` has the prior that the effects were drawn from, for `exact`, `mixed` and both imputed ones. Everyone held out is scored twice, with estimated and with measured genotypes.

*Added after the ridge fits were read and before any score of the package was: `one_prior`, the package with one learned prior for all records, on every set. It takes a tenth of the time, so all sets get all their seeds. It reads no
quality at all, so it says nothing about question 3. The rules hold for it as for the whole package.*

**How size is read.** The score is split by the records' quality, in thirds, SVs and others apart. The true genetic value is regressed on all parts together. A right posterior gives every part a slope of 1,
whatever the errors. **Above 1 the effects of that part are too small, below 1 too large.** `kept` is another thing: the share of a part's own true effects that the score leaves with it. It has to fall with the quality,
as weaker data shrink more and neighbours take over.

## What theory says

- **A dosage tells its quality itself.** If it is the mean of the genotype given what was seen, its variance is the quality times the genotype's, and the effect per allele is the same. Less spread is less evidence, so the fit
  shrinks it more by itself. The number adds only the genotype's own variance, for the curve over frequency. A best guess is the same column stretched, so its effect per allele is smaller by the square root of the quality, and nothing tells the fit.
- **What is lost.** A variant that explains a share v of the trait among N people in training, without neighbours, keeps Q² (1 + Nv) / (1 + QNv) of what it gave the score: Q where the evidence is strong, Q² where it is weak. One Q is lost in
  the people scored, the other in training.
- **Neighbours** make up for errors that are everybody's own, since each has its own. They can't for imputation: every dosage is made of the same array, and what the array doesn't know no neighbour knows.

## What is expected

r2 of the package with estimated genotypes, in brackets the range that I'd not be surprised by:

| Trait | exact | SVs 0.9 | 0.7 | 0.5 | 0.3 | small 0.9 | 0.7 | 0.5 | 0.3 | all 0.9 | 0.7 | 0.5 | 0.3 | mixed | imputed | imputed, own errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| few causal, 0.2 | .85 | .81 | .74 | .70 | .67 | .84 | .82 | .80 | .76 | .79 | .69 | .59 | .44 | .68 | .70 (.60-.78) | .75 (.65-.80) |
| few causal, 0.05 | .65 | .61 | .54 | .48 | .44 | .64 | .63 | .61 | .59 | .59 | .49 | .38 | .24 | .48 | .50 (.40-.60) | .54 (.45-.62) |
| all causal, 0.2 | .75 | .75 | .74 | .74 | .74 | .74 | .70 | .64 | .54 | .73 | .68 | .61 | .50 | .67 | .65 (.55-.72) | .70 (.62-.74) |

Ranges for the others: .05 either way. And:

- **Size.** Slopes in `mixed` and `imputed`: .98 to 1.02 for the small variants of every third; for the SVs .95 in the lowest third and 1 in the highest. With `mixed_guesses` .9 for the SVs of the lowest third.
- **Telling.** `told` less `untold`: below .001. `annotated` less `told`: +.001. Guesses less dosages: -.005.
- **Measured genotypes in the scored people** raise r2 by .1 at `all_0.5`; slopes fall to .92 there, as effects lent to neighbours are then counted twice. With `imputed` they stay at 1.

## Rules, set before the fits

1. **Rightly treated** if in `mixed` and in `imputed`, for each trait, every third's slope lies between .9 and 1.1 and the lowest and highest third differ by at most .1, or by less than two standard errors. Otherwise the fit
   gives them too large or too small effects, and gets repaired.
2. **Telling helps** if it raises r2 by at least 1% of r2 and by two standard errors, in one trait at least. If neither `told` nor `annotated` does, the package needs no number for the quality.
3. **Uncertainty costs the fit nothing extra** if `told` reaches at least the share of `true_prior`'s r2 that it reaches with exact genotypes, less .02.
4. A fit that hasn't converged stays in every average, and is counted.

What it can't show: mosaics of about 3,000 haplotypes know each other better than real people do, so imputation errors here can partly be learned from neighbours; and 5 Mb hold much stronger single effects than a genome.

## Command

    uv run python -m benchmarks.prior_study.cohort small FOLDER
    uv run python -m benchmarks.prior_study.traits --cohort FOLDER/small --scenarios sv_10_often infinitesimal sv_10_often_binary_10 --heritabilities 0.05 0.2 --first 40 --seeds 16
    uv run python -m benchmarks.estimated_genotypes impute FOLDER
    uv run python -m benchmarks.estimated_genotypes fit FOLDER --genotypes mixed --method told --trait sv_10_often_h0.2 --out FITS
    uv run python -m benchmarks.estimated_genotypes read FITS
