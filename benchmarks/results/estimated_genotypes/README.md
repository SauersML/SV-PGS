# What does a score lose when genotypes are estimated instead of measured, and does SV-PGS treat the uncertain ones rightly?

**Answer.** A lot where few variants carry the trait. With every SV at a quality of 0.5, SV-PGS loses 18% and 25% of its r2 in the two traits with few causal variants, and nothing where all records are causal.
With every small variant at 0.5 it loses 17%, 17% and 30%. Uncertain SVs get effects of the right size where few variants are causal; with all records causal, 16 seeds can't tell.
**Uncertain small variants are trusted too much where all records are causal:** in the third with the lowest quality the slope is .74 (.03), and .65 (.04) with imputed genotypes, where 1 is right. Ridge regression has the same
fault (.72 and .69). Telling the fit each record's quality raises r2 by 0.5% at most; as an annotation too, by 1.2% in one of four comparisons.

*Design, expectations and rules below were written before the first fit.*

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

## What came out

Standard errors in brackets, over 16 seeds. r2 of the package with exact genotypes, and the share of it that is lost, in %, with estimated genotypes in training and in the people scored:

| Genotypes | few causal, 0.2 | few causal, 0.05 | all causal, 0.2 |
|---|---|---|---|
| `exact`, r2 | .874 | .668 | .657 |
| `svs_0.9` | 5.1 (0.3) | 6.7 (0.8) | 0.0 (0.0) |
| `svs_0.7` | 11.9 (0.7) | 17.1 (1.4) | 0.0 (0.0) |
| `svs_0.5` | 17.6 (1.3) | 25.1 (2.2) | 0.1 (0.1) |
| `svs_0.3` | 22.4 (1.8) | 30.0 (2.9) | 0.1 (0.1) |
| `small_0.9` | 4.0 (0.4) | 4.3 (0.8) | 5.0 (0.2) |
| `small_0.7` | 11.5 (1.1) | 11.3 (1.7) | 16.4 (0.5) |
| `small_0.5` | 17.4 (1.6) | 16.7 (2.6) | 29.8 (0.7) |
| `small_0.3` | 24.7 (2.3) | 22.4 (3.5) | 47.8 (0.7) |
| `all_0.9` | 9.4 (0.3) | 11.9 (0.6) | 5.2 (0.2) |
| `all_0.7` | 26.1 (0.8) | 32.1 (1.4) | 16.7 (0.5) |
| `all_0.5` | 41.4 (1.1) | 51.9 (2.0) | 30.3 (0.7) |
| `all_0.3` | 59.2 (1.5) | 70.9 (2.8) | 49.5 (0.7) |
| `mixed` | 27.5 (1.6) | 32.7 (2.6) | 16.4 (0.5) |
| `mixed_guesses` | 27.6 (1.6) | 32.8 (2.6) | 18.1 (0.6) |
| `imputed` | 33.7 (2.3) | 34.9 (3.6) | 5.9 (0.3) |

What errors in the SVs cost is about what was expected. Errors in the small variants cost more than expected: at 0.3 a quarter of r2 in the first trait, where a tenth was expected.

**Size of the effects.** Slopes, where 1 is right and below 1 the effects are too large. "True effects" is the score with the true effects: where it is below 1 the dosages themselves claim too much.

| Genotypes, trait | Records | Lowest third: true effects | package | ridge | Middle third: package | Highest third: package |
|---|---|---|---|---|---|---|
| `mixed`, few causal, 0.2 | SVs | .99 (.02) | .96 (.04) | 3.17 (.51) | .98 (.02) | .99 (.02) |
| | small | .99 (.01) | .92 (.05) | .65 (.04) | .97 (.03) | 1.01 (.02) |
| `mixed`, few causal, 0.05 | SVs | .99 (.02) | .92 (.05) | 6.06 (1.90) | .93 (.05) | .98 (.04) |
| | small | .99 (.01) | **.68 (.09)** | .70 (.06) | .89 (.11) | 1.00 (.04) |
| `mixed`, all causal, 0.2 | SVs | .97 (.13) | .94 (.21) | .93 (.20) | .70 (.31) | .91 (.13) |
| | small | .98 (.02) | **.74 (.03)** | .72 (.03) | .95 (.02) | 1.10 (.01) |
| `imputed`, few causal, 0.2 | SVs | .69 (.02) | .94 (.04) | 5.86 (.83) | .97 (.02) | 1.03 (.02) |
| | small | .79 (.02) | .85 (.17) | .63 (.14) | .93 (.03) | .99 (.01) |
| `imputed`, few causal, 0.05 | SVs | .69 (.02) | .95 (.08) | 9.79 (4.07) | .96 (.06) | 1.07 (.06) |
| | small | .79 (.02) | .62 (.52) | .38 (.16) | .91 (.10) | .94 (.04) |
| `imputed`, all causal, 0.2 | SVs | .72 (.05) | .51 (.26) | .57 (.30) | .94 (.18) | 1.02 (.19) |
| | small | .80 (.01) | **.65 (.04)** | .69 (.04) | .88 (.04) | 1.02 (.02) |

Bold: more than two standard errors below .9.

**Measured genotypes in the people scored**, with the effects learned from estimated ones, raise r2 by 44.8% (2.1), 57.6% (4.4) and 29.1% (0.7) of itself at `all_0.5`, in the order of the traits above. The slope of the whole score falls to
.73, .75 and .65 there, not to .92 as expected. With `imputed` they raise it by 14.4% (1.6), 13.1% (1.8) and 2.6% (0.2), and the slope stays between 1.00 and 1.03.

**Telling the quality.** Change of r2 in % of itself, paired by seed:

| Genotypes, trait | `told` less `untold` | `annotated` less `untold` | `annotated` less `told` |
|---|---|---|---|
| `mixed`, few causal, 0.05 | +0.30 (0.18) | +0.58 (0.20) | +0.28 (0.15) |
| `mixed`, all causal, 0.2 | +0.54 (0.05) | **+1.22 (0.13)** | +0.68 (0.13) |
| `imputed`, few causal, 0.05 | +0.28 (0.26) | +0.20 (0.15) | -0.08 (0.30) |
| `imputed`, all causal, 0.2 | -0.02 (0.03) | +0.11 (0.06) | +0.13 (0.05) |

## By the rules

1. **Not rightly treated.** Three slopes of small variants, all in the lowest third, are more than two standard errors below .9. In `mixed` the dosages are right (true effects give .98 and .99), so the error arises in the fit. In
   `imputed` the dosages themselves claim too much (.80), and the fit adds to it (.65). Ridge regression shows the same, so the learned prior alone isn't the cause. The cause isn't known.
2. **Telling helps, but only as an annotation and in one comparison of four:** `mixed` with all records causal. With imputed genotypes it doesn't.
3. **Not judged.** `true_prior` wasn't run.

**Not run:** `true_prior`; `imputed_alone` after its genotypes turned out void (39% of the values imputed before 1fc9080c weren't numbers and were stored as 0; `imputed` was made and fitted again); `untold` and `annotated` for few causal, 0.2.
The slopes' standard errors aren't paired by seed, as `parts.tsv` holds sums over seeds.

**Not converged:** 38 of the 896 SV-PGS fits (`told` 32 of 768, `untold` 3 of 64, `annotated` 3 of 64), all with few causal variants. They stay in every average.

What it can't show: mosaics of about 3,000 haplotypes know each other better than real people do, so imputation errors here can partly be learned from neighbours; and 5 Mb hold much stronger single effects than a genome.

## Command

    uv run python -m benchmarks.prior_study.cohort small FOLDER
    uv run python -m benchmarks.prior_study.traits --cohort FOLDER/small --scenarios sv_10_often infinitesimal sv_10_often_binary_10 --heritabilities 0.05 0.2 --first 40 --seeds 16
    uv run python -m benchmarks.estimated_genotypes impute FOLDER
    uv run python -m benchmarks.estimated_genotypes fit FOLDER --genotypes mixed --method told --trait sv_10_often_h0.2 --out FITS
    uv run python -m benchmarks.estimated_genotypes read FITS

`fit` runs once for each set of genotypes, method and trait, and fits the trait's 16 seeds (40 to 55) together. Every SV-PGS fit was made at commit 591f4350; ridge regression and the known effects at 3fb44416, and at 591f4350 for the imputed genotypes made again.

| Fit of 16 seeds together | Cores | Seconds | Highest memory |
|---|---|---|---|
| SV-PGS | 16 | 171 to 286 | 2.2 GB |
| SV-PGS, two of the 56 | 8 | 204 and 245 | 2.2 GB |
| Ridge regression | 8 or 16 | 21 to 84 | 1.9 GB |

`seconds` in `fits.tsv` is the time of all 16 together, repeated in each of their rows.
