# Is SV-PGS right about how sure it is?

<!-- version -->
*Made with 39fd5627 (2026-12-16), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Question.** If effects are drawn from the model's own prior, an exact posterior's 90% interval holds the truth in 90% of the draws, however little the
data say. Do SV-PGS's intervals? And where they don't, is it the prior variance it learned, or the shape of its posterior?

**Compared.** 1,000 people in training and 500 to score, 600 records in blocks of 10, one structural variant in each block, a third of the blocks rare
(0.5 to 2%). Blocks without LD or with strong LD; every record causal or one in twenty; quantitative traits of heritability .05 and .2, and yes/no
traits with 30% and 5% cases. 100 draws of people, effects and trait in each of the 12 settings, the same ones for every method:

| `method` | |
|---|---|
| `exact` | samples of the exact posterior under the true prior and noise; quantitative traits only. It checks the measuring |
| `true_prior` | SV-PGS with the prior the effects were drawn from; it learns the noise |
| `package` | SV-PGS as it is, with the prior it learns |
| `corrected` | SV-PGS where the learning corrects its bound on the evidence for LD. It was predicted but never fitted: that correction was given up |
| `best_variance` | closed form: the exact posterior at the variance and noise of the highest exact evidence. No fit that learns them from one trait can do better |
| `true_variance`, `bound`, `corrected_bound` | closed forms that predict `true_prior`, `package` and `corrected`; since the chains draw their law's size and the noise, `averaged` predicts `true_prior` |

SV-PGS always fits over the samples here. Its own choice between that route and the one over the band goes by the clock, and the two can end at
different solutions of the same model. So this says nothing about the band.

| Column of `fits.tsv` | |
|---|---|
| `people_variance` | share of people whose true genetic value lies within the score plus or minus 1.64 standard deviations, from the score's variance as a user of `scores.npz` has it |
| `people_interval` | the same with the interval between the draws' own quantiles |
| `people_error`, `error_ratio` | the score's root mean square error over the true values' spread, and over the standard deviation the posterior states: above 1 it is too sure, below 1 not sure enough |
| `sv`, `rare`, `common`, `strongest` | share of effects inside their intervals: structural variants, the other rare and common records, and the ten records with the largest posterior |
| `learned_variance`, `noise` | the learned prior variance and noise over the true ones |
| `chains` | for `exact`, how far its four chains' mean scores lie apart, over the posterior's standard deviation |

**Answer.** No, it is too sure. Its 90% intervals for a person's score hold the truth in 66 to 85% of the people, depending on the setting (standard errors of
up to 2.9 over 100 draws), where samples of the exact posterior hold 90 to 91%. The main reason is that it learns too small a prior variance, for structural
variants above all; with the true prior it holds 84 to 98%.

## What came out

Percent of the true values inside their 90% intervals, with the standard error over the draws, at commit 39fd5627. `best_variance` and `predicted` (the
closed form `bound`) exist only where every record has an effect.

| Setting | `exact` | `true_prior` | `best_variance` | predicted | `package` | its SV effects | rare | common | learned variance, median |
|---|---|---|---|---|---|---|---|---|---|
| no LD, all causal, .05 | 90 | 89 | 78 (2.5) | 74 (2.5) | **68** (2.7) | 55 | 77 | 77 | .65 |
| no LD, all causal, .2 | 90 | 88 | 89 (.4) | 83 (.5) | **80** (.6) | 67 | 68 | 83 | .69 |
| no LD, 1 in 20 causal, .05 | 91 | 89 | | | **70** (2.9) | 93 | 89 | 93 | 1.2 |
| no LD, 1 in 20 causal, .2 | 90 | 87 | | | **85** (.8) | 95 | 91 | 96 | 3.7 |
| strong LD, all causal, .05 | 90 | 95 | 86 (1.3) | 78 (1.4) | **74** (1.5) | 50 | 76 | 76 | .38 |
| strong LD, all causal, .2 | 90 | 98 | 89 (.4) | 86 (.6) | **81** (.6) | 39 | 60 | 68 | .32 |
| strong LD, 1 in 20 causal, .05 | 90 | 89 | | | **76** (1.7) | 93 | 89 | 94 | .38 |
| strong LD, 1 in 20 causal, .2 | 90 | 85 | | | **79** (.9) | 93 | 90 | 93 | 15 |
| strong LD, all causal, .2, 30% cases | | 97 | 89 (.5) | 85 (.7) | **78** (.8) | 41 | 63 | 70 | .33 |
| strong LD, all causal, .2, 5% cases | | 94 | 83 (1.9) | 75 (1.9) | **71** (1.9) | 52 | 78 | 77 | .40 |
| strong LD, 1 in 20 causal, .2, 30% cases | | 86 | | | **76** (1.2) | 93 | 90 | 94 | .75 |
| strong LD, 1 in 20 causal, .2, 5% cases | | 88 | | | **66** (2.5) | 92 | 89 | 94 | .31 |

- **The posterior itself is not the main fault.** With the prior the effects came from, the same fit holds 84 to 98%.
- **Even perfect learning would not reach 90% everywhere.** One trait of heritability .05 says little about its own variance: `best_variance` holds 78 and
  86% there.
- **Where one record in twenty has an effect,** the intervals of single effects hold because most of those effects are zero. And the learned variance says
  little there: it probably depends on a long tail that few records use.
- **Many fits did not converge:** 473 of 1,200, five of them without a score, against 11 of 1,200 with the true prior. Converged fits hold no more than the
  others.
- **Some fits learn a wrong prior, and the certificate doesn't show it.** With strong LD, all records causal and heritability .2, 10 of 98 fits learned more
  than 1.4 times the true variance, up to 392 times. Five of the ten are converged. Their r2 is .135 below that of `true_prior`; for the other 88 fits it is
  .036 below. With 30% cases it is 3 of 100 fits. Why is not known yet.

### Why it holds less than predicted

Scores hold 3 to 7 points less than `bound` predicts. Two more runs show where that comes from, both at commit 39fd5627.

**With effects of the same size for every kind of record, nothing is missing** (`equal_sizes.tsv`, 100 draws). At heritability .05 `package` holds 70.8% without
LD, where 71.4% are predicted, and 76.7% with strong LD, where 77.8% are. The effects of structural variants, rare and common records are each within 0.6
points. In the main runs a structural variant's effect has four times the variance, and rare records have larger effects per allele.

**The fit learns little of how much larger those effects are** (`parts.tsv`, 190 of 200 fits had a score). Medians of learned over true variance:

| | all records | structural variants | rare | common |
|---|---|---|---|---|
| no LD, .05 | .73 | .24 | .36 | .99 |
| no LD, .2 | .68 | .25 | .30 | .84 |
| strong LD, .05 | .37 | .12 | .18 | .51 |
| strong LD, .2 | .32 | .10 | .16 | .44 |

That split of the variance over the records costs structural variants' own effects 19 to 23 points of coverage. It costs a person's score at most 1.1. A score
loses 0.8 to 2.4 points through the learned total and 0.4 to 1.3 through the posterior, as medians over the draws. We had expected the split to be the large part
for scores too. With strong LD at .2 the posterior's mean is larger, 4.8 points,
because of 7 of the 49 draws, in which the fit learned 1.5 to 24 times the true total; without them it is 2.1.

### What was expected, and what happened

The numbers are those of the list below.

1. Right: `exact` holds 90% in `people_interval` and for every kind of effect, 90 to 91% in `people_variance`.
2. Right about the variance. Wrong that effects always lose more than scores: common ones without LD hold more than the scores do.
3. Right.
4. Right with strong LD, where the scores' intervals are too wide (94 to 98%). Without LD they hold 88 and 89%, a little less than expected.
5. It did not look right by accident: 74 and 81%.
6. Right.
7. Partly. With the true prior the ten strongest effects hold 85 to 92%, not far less than 90.

The learned noise is within 2% of the closed forms', so no fit was repeated with the noise given.

### What it does not show

- Anything about more people or more records, or about real genotypes. LD lies inside blocks of ten.
- Whether later commits do better. These are the fits of one commit.
- What the choice of the route changes; see above.

## What is expected

`predicted.tsv` holds the numbers for the settings where every record has an effect. They come from the closed forms on the same draws, before any
fit of the package. The mean-field posterior has the exact mean there, but it treats the records of a block as independent. The main ones, in percent
of the true values held, with standard errors of up to 2.5 at heritability .05 and of 0.6 or less at .2; the yes/no rows have errors of up to 2:

| | variance learned by `package` | scores: `package` | `corrected` | `best_variance` | single common effects: `package` | `corrected` |
|---|---|---|---|---|---|---|
| no LD, heritability .05 | .67 | 74 | 78 | 78 | 79 | 82 |
| no LD, .2 | .71 | 83 | 88 | 89 | 84 | 88 |
| strong LD, .05 | .43 | 78 | 91 | 86 | 74 | 86 |
| strong LD, .2 | .35 | 86 | 98 | 89 | 67 | 85 |
| strong LD, .2, 30% cases | .38 | 85 | 97 | 89 | 69 | 86 |
| strong LD, .2, 5% cases | .45 | 75 | 88 | 84 | 75 | 85 |

A second program, written independently and with its own draws, gives the same numbers for the first four rows to within two standard errors.

1. `exact` holds 90% in `people_interval` and for every kind of effect. If not, the measuring is wrong and nothing below counts. `people_variance` is 90%
   only where the posterior is normal; with few effects it is compared with `exact`'s own row.
2. `package` learns too small a variance, and the smaller the more LD there is. That makes its intervals too narrow, for effects more than for scores.
3. Even `best_variance` stays below 90% at heritability .05: in some draws the best estimate of the variance is close to zero, and then nothing is held.
4. With the variance right, scores without LD come out at 90%. With strong LD their intervals become too **wide**, because the negative correlations
   between neighbours' effects are missing; single effects stay too narrow.
5. So with strong LD `package` can look right by accident: a variance that is too small and a spread that is too wide cancel. That is why the score's
   error stands beside its coverage.
6. For yes/no traits the same directions.
7. For few large effects there is no closed form. In small exact examples the posterior's variance of a single effect was .39 to .81 of its real squared
   error, and that of a person's score .72 to 1.35: too wide within one solution and too narrow between several, which can cancel. So 90% of the scores
   held would not show that the posterior is right there; the single effects decide, `strongest` above all, and `true_prior` falls short of them too.

## How it will be judged

- The unit is the draw, not the person: the people of a draw share its effects. A share counts as different from another if it is more than three
  standard errors over the draws away, and matters if it is more than 5 points away.
- A fit without a score, or that didn't converge, is counted and named; its row stays in the means where it has a score.
- `package` against `best_variance` is what better learning can bring; `best_variance` against 90% is what one trait of this size can't tell.
- If `corrected` closes less than half of the distance between `package` and `corrected_bound`, something beyond the learned variance is at work, and
  that is looked for next.
- The learned noise is compared with the closed forms' noise. Only where it differs by more than 5% are the fits repeated with the noise given.

## To run it again

The first two commands take three minutes on 8 processors, the third about six hours on 16, with 2 processors and less than 1 GB for each fit. Rows are written
as fits end, so it can be split by `--draws` and started again. The fits of this page have COMMIT = 39fd5627.

    uv run python benchmarks/correctness.py fits OUT --methods true_variance=HEAD bound=HEAD corrected_bound=HEAD best_variance=HEAD --draws 0 100 --at-once 8
    uv run python benchmarks/correctness.py predicted OUT
    uv run python benchmarks/correctness.py fits OUT --methods exact=COMMIT true_prior=COMMIT package=COMMIT --draws 0 100 --at-once 8

`equal_sizes.tsv` is the same with `SV_FOLD = 1.0` and `FREQUENCY_POWER = 0.0` in `benchmarks/correctness.py`, for the two settings at heritability .05 with all
records causal, and takes 20 minutes on 8 processors. The script behind `parts.tsv` is not in main; the tag `experiment/correctness/6f25ce44` holds it. It takes an
hour on 8 processors:

    git fetch origin tag experiment/correctness/6f25ce44
    git checkout 39fd5627
    git show 6f25ce44:benchmarks/coverage_parts.py > benchmarks/coverage_parts.py
    uv run python benchmarks/coverage_parts.py OUT --draws 0 50 --at-once 4
