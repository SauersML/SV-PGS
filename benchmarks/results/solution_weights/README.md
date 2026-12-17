# Should a fit weigh its solutions by more than their bound?

*The third round's rule and forecast were written before any of its fits.*

**Answer.** Not known yet for the form that is left. Five fixed shapes for the prior beside the fitted one, weighed by bound and determinant, are dropped: they raise r2 by .009 and .010 on average over
eight settings, but lower it by .004 and .003 where every record has a small effect, h2 is .05 and there is no LD (two rounds of 100 traits a setting). The fitted prior alone, averaged over a factor on
all its variances and weighed in the same way, raised r2 by .004 on average and lowered it in one setting, by .0006. It wasn't the candidate of that round, so it is tested again on new traits.

## The question

A fit in strong LD ends in several solutions, and each counts by exp(bound). The bound treats the effects as independent, so it lies below the evidence, and by more the larger the prior's variances
are: for a Gaussian prior by exactly

    T = -1/2 log |I + A (R - I) A|,   a_j^2 = v_j x_j'x_j / noise,

with v_j the posterior variances and R the correlations of the columns after the covariates. In a yes/no trait both are taken in the metric of the trait's weights. The bound therefore prefers small variances,
and solutions that rest on them. Does r2 rise if each solution counts by exp(bound + T), and does it help to average the prior's overall level, or its shape, by the same weights?

At a solution where the search stopped early the matrix can have a negative eigenvalue, so here a_j^2 is at most 1. The limit belongs to this experiment only.

## What is compared

Data sets of `benchmarks/correctness.py`: 600 records in 60 blocks of 10, 1,000 people in training, 500 scored, r2 with the true genetic value. LD within a block none or .98, every record causal or 5 %, h2 .05
or .2. Each data set is fitted once, and every method weighs solutions made from that fit.

| Method | Prior | Weights |
|---|---|---|
| `fitted` | as fitted | bound: what the package does |
| `level` | times a factor on all variances, averaged | bound |
| `fitted_term` | the same | bound + T, in the walk over the factor, among the solutions and in the average |
| `places` | as fitted | bound, one weight for each solution and LD block |
| `places_term` | times a factor, averaged | bound + T, one weight for each solution and LD block at each factor |
| `five_shapes` | five fixed shares of records with an effect, 1.6 % to all, with the fitted mean variance of each class; each over the factor | equal shares |
| `six_shapes_late` | these and the fitted one | bound + T, but the walk over the factor by the bound |
| `six_shapes` | the same | bound + T everywhere |

## First and second round: what came out

r2 less that of `fitted` on the same traits (standard error), 100 traits in each setting and round:

| | `five_shapes`, first | `six_shapes_late`, first | `six_shapes`, second | `fitted_term`, second |
|---|---|---|---|---|
| strong LD, all causal, h2 .2 | -.037 (.004) | +.017 (.004) | +.0300 (.0030) | +.0156 (.0013) |
| strong LD, 5 % causal, h2 .2 | +.020 (.003) | +.012 (.002) | +.0097 (.0025) | +.0036 (.0005) |
| strong LD, all causal, h2 .05 | -.015 (.003) | -.001 (.003) | -.0003 (.0022) | +.0070 (.0008) |
| strong LD, 5 % causal, h2 .05 | +.026 (.004) | +.024 (.003) | +.0200 (.0033) | +.0017 (.0012) |
| no LD, all causal, h2 .2 | -.069 (.003) | +.003 (.001) | +.0046 (.0014) | +.0002 (.0001) |
| no LD, 5 % causal, h2 .2 | -.003 (.003) | +.007 (.001) | +.0043 (.0009) | -.0006 (.0001) |
| no LD, all causal, h2 .05 | -.011 (.002) | -.004 (.001) | -.0033 (.0012) | +.0003 (.0002) |
| no LD, 5 % causal, h2 .05 | +.014 (.008) | +.013 (.002) | +.0144 (.0030) | +.0015 (.0006) |

- **First round.** Its rule was: in no setting lower by more than two standard errors, and coverage nearer to 90 % over all settings. `five_shapes` loses up to .069. `six_shapes_late` gains most and fails in the setting without LD
  where all records are causal and h2 is .05.
- **Second round, new traits, for `six_shapes`.** The same rule and the same failure. **Dropped.** Two of its 800 data sets are left out: one fit failed, one took over 40 minutes.
- `fitted_term` was among the second round's numbers without being the candidate. By that rule it fails too, by .0006 (.0001) in one setting: a loss that is certain and far too small to matter. So the next rule says how large a
  loss may be.

Share of true genetic values inside the 90 % intervals in the second round:

| | `fitted` | `six_shapes` | `fitted_term` |
|---|---|---|---|
| strong LD, all causal, h2 .2 | 82.0 % | 94.6 % | 92.5 % |
| strong LD, 5 % causal, h2 .2 | 78.0 % | 80.9 % | 79.8 % |
| strong LD, all causal, h2 .05 | 77.2 % | 87.2 % | 89.7 % |
| strong LD, 5 % causal, h2 .05 | 74.9 % | 84.3 % | 84.9 % |
| no LD, all causal, h2 .2 | 81.5 % | 82.8 % | 82.3 % |
| no LD, 5 % causal, h2 .2 | 87.2 % | 85.9 % | 86.9 % |
| no LD, all causal, h2 .05 | 76.1 % | 79.6 % | 82.3 % |
| no LD, 5 % causal, h2 .05 | 75.3 % | 83.4 % | 83.8 % |

## Third round: the rule (written before any fit)

New traits only, seeds 200 to 399 in each of the eight settings. Two more settings:

- **`runaway`:** seeds 1, 4, 15, 24, 32, 44, 49, 67, 75 and 76 of strong LD, all records causal, h2 .2. There the first round's fits put far too much variance on a few records. They are old traits, chosen for that.
- **Few cases:** about 40 cases among 2,000 people, strong LD, 5 % of the records causal, h2 .2 of the logit; 2,000 people scored, seeds 200 to 599.

`fitted_term` replaces `fitted` if all three hold:

1. In every setting its mean loss in r2 is below .001, **and** the upper end of the loss's 95 % interval is below .002. The interval is 1.96 standard errors of the paired differences either way, 2.26 for the ten `runaway` traits.
2. The average over the settings is a gain, and its 95 % interval lies above 0. Each setting counts the same; `runaway` doesn't count here.
3. Coverage is nowhere worse: the share of true genetic values inside the 90 % intervals is in no setting further from 90 % than with `fitted`, by half a percentage point or more.

If one fails, `fitted_term` is dropped, and there is no further wording of this rule.

**On top of weights for each place.** `places_term` is held against `places` by the same three points in the eight settings. If it fails them, the factor and T add nothing to weights for each place, and the cheaper one of `places` and
`fitted_term` is taken, as long as the other isn't better by more than .001 on average.

A data set whose fit doesn't end within 50 minutes, or gives no solution at all, is left out of every method and counted.

### Added: weaker traits, and ridge regression beside them

*Written after the ten `runaway` traits had been read and before any of the other settings.*

In another comparison, with real haplotypes, the package lay .020 below ridge regression in a measured trait where every record acts and h2 is .05. So three settings are added in which every record is causal, with seeds 200 to
399: strong LD with h2 .02 and .008, and no LD with h2 .02. They count for points 1 and 3 of the rule and not for the average in point 2, which stays that of the eight settings.

In these three and in the four settings above where every record is causal, two ridge regressions are fitted to the same traits: one variance for all standardized genotypes, and one per allele, each with the variance and the
noise that maximize the evidence.

**The target:** in none of these seven settings does the form that is taken lie surely below the first ridge regression, that is, with the whole 95 % interval of the paired difference below 0.

**Expected:** `fitted` misses the target in strong LD at h2 .05, .02 and .008, by .003 to .01. `places_term` meets it at h2 .2 and .05 and not at .008, where the fitted prior itself puts almost no variance on any record.

## What is expected

| | `fitted_term` less `fitted` |
|---|---|
| strong LD, all causal, h2 .2 / .05 | +.015 / +.007 |
| strong LD, 5 % causal, h2 .2 / .05 | +.004 / +.002 |
| no LD, all causal, h2 .2 / .05 | .000 / .000 |
| no LD, 5 % causal, h2 .2 / .05 | -.001 / +.002 |
| `runaway` | +.02 |
| few cases | +.002 |

- The upper end of the loss is most likely to fail with few cases and with 5 % causal at h2 .05, where r2 varies most between traits.
- `places` gains about as much as `fitted_term` in strong LD and nothing without LD. `places_term` gains about .005 on top in strong LD.

## What this doesn't show

Every fit has 600 records. With 60 blocks and no links between them, a place is known; in a genome it has to be found. T is worked out from the whole matrix here, which costs the cube of the number of records.

## The command

The scripts are in the commit under the tag `experiment/solution_weights/a95c676d`. Its package is the one that made the fits.

    python benchmarks/solution_weights_shapes.py 8 0 100 SETTING...          # first round
    python benchmarks/solution_weights_candidate.py 8 100 200 SETTING...     # second round
    python benchmarks/solution_weights.py 8 200-400 SETTING...               # third round
    python benchmarks/solution_weights_table.py a95c676d fits.tsv OUTPUT...       # their output as fits.tsv

100 traits of one setting take 5 to 15 minutes on 8 cores and less than 20 GB.
