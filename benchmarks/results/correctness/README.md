# Is SV-PGS right about how sure it is?

*The fits have not been run. Everything on this page was written before any of their results was seen.*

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
| `corrected` | SV-PGS where the learning corrects its bound on the evidence for LD (not in main yet) |
| `best_variance` | closed form: the exact posterior at the variance and noise of the highest exact evidence. No fit that learns them from one trait can do better |
| `true_variance`, `bound`, `corrected_bound` | closed forms that predict `true_prior`, `package` and `corrected` |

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

**Answer.** Not known yet.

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

    uv run python benchmarks/correctness.py fits OUT --methods true_variance=HEAD bound=HEAD corrected_bound=HEAD best_variance=HEAD --draws 0 100 --at-once 8
    uv run python benchmarks/correctness.py predicted OUT
    uv run python benchmarks/correctness.py fits OUT --methods exact=COMMIT true_prior=COMMIT package=COMMIT --draws 0 100 --at-once 8

The first two take three minutes on 8 processors, the third about six hours on 16, with 2 processors and less than 1 GB for each fit. Rows are written as
fits end, so it can be split by `--draws` and started again.
