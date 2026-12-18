# Should a fit weigh its solutions by more than their bound?

<!-- version -->
*Made with 77d4d209 (2026-12-17), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*The third round's rule and forecast were written before any of its fits.*

**Answer.** It looks like a small yes, and it isn't settled. `fitted_term`, the fitted prior averaged over a factor on all its variances with each solution weighed by bound and determinant, raises r2 by .0040 on
average over eight settings of new traits (standard error .0002), by up to .016 in strong LD where every record acts, and its largest loss is .0008. That met the rule below, **but the pass is withdrawn**: the
determinant was taken with a limit that doesn't belong there, and the limit acted in more than half of the traits looked at again (see "The limit"). The form without it has to pass on new traits.

It misses the target against ridge regression. Where every record acts, ridge with one variance per allele is surely better than `fitted_term` in six of seven settings, by .0025 to .015.

Five fixed shapes for the prior beside the fitted one are dropped: they raise r2 by .009 and .010 on average, but lower it by .004 and .003 where every record has a small effect, h2 is .05 and there is no LD.

## The question

A fit in strong LD ends in several solutions, and each counts by exp(bound). The bound treats the effects as independent, so it lies below the evidence, and by more the larger the prior's variances
are: for a Gaussian prior by exactly

    T = -1/2 log |I + A (R - I) A|,   a_j^2 = v_j x_j'x_j / noise,

with v_j the posterior variances and R the correlations of the columns after the covariates. In a yes/no trait both are taken in the metric of the trait's weights. The bound therefore prefers small variances,
and solutions that rest on them. Does r2 rise if each solution counts by exp(bound + T), and does it help to average the prior's overall level, or its shape, by the same weights?

In all three rounds a_j^2 was limited to 1, because the matrix can have a negative eigenvalue. That was a mistake, see "The limit".

## What is compared

**Where the rows are.** `fits.tsv` holds the third round's fits by `fitted`, `fitted_term` and `ridge_per_allele`, which the answer rests on. The two earlier rounds and the other methods, 13,000 more rows, are in the
same file at commit 77d4d209:

    git show 77d4d209:benchmarks/results/solution_weights/fits.tsv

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
- **Second round, new traits, for `six_shapes`.** The same rule and the same failure. **Dropped.** Two of its 800 data sets are left out: one fit failed, one took over 40 minutes. One of the first round's 800 is left out as well.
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

## Third round: what came out

r2 on the same traits (standard error), and the share of true genetic values inside the 90 % intervals:

| | `fitted_term` less `fitted` | `places` less `fitted` | `places_term` less `places` | coverage: `fitted` | `fitted_term` | `places_term` |
|---|---|---|---|---|---|---|
| strong LD, all causal, h2 .2 | +.0163 (.0009) | +.0005 (.0002) | +.0173 (.0009) | 83.1 % | 94.2 % | 94.4 % |
| strong LD, 5 % causal, h2 .2 | +.0033 (.0005) | +.0039 (.0007) | +.0063 (.0006) | 79.1 % | 81.0 % | 83.9 % |
| strong LD, all causal, h2 .05 | +.0059 (.0007) | .0000 (.0001) | +.0061 (.0007) | 77.5 % | 89.8 % | 89.8 % |
| strong LD, 5 % causal, h2 .05 | +.0053 (.0008) | +.0006 (.0003) | +.0060 (.0008) | 73.1 % | 85.0 % | 85.3 % |
| no LD, all causal, h2 .2 | +.0001 (.0000) | .0000 (.0000) | +.0001 (.0000) | 81.3 % | 81.8 % | 81.8 % |
| no LD, 5 % causal, h2 .2 | -.0008 (.0001) | .0000 (.0000) | -.0008 (.0001) | 87.8 % | 87.5 % | 87.5 % |
| no LD, all causal, h2 .05 | +.0003 (.0001) | .0000 (.0000) | +.0003 (.0001) | 73.5 % | 81.8 % | 81.8 % |
| no LD, 5 % causal, h2 .05 | +.0014 (.0004) | .0000 (.0000) | +.0014 (.0004) | 75.7 % | 84.0 % | 84.0 % |
| `runaway` | +.0087 (.0026) | +.0066 (.0010) | +.0197 (.0048) | 75.0 % | 77.0 % | 80.4 % |
| few cases | +.0057 (.0015) | - | - | 66.7 % | 79.7 % | - |
| strong LD, all causal, h2 .02 | +.0038 (.0007) | .0000 (.0000) | +.0038 (.0007) | 67.7 % | 89.9 % | 89.9 % |
| strong LD, all causal, h2 .008 | +.0021 (.0010) | .0000 (.0000) | +.0021 (.0010) | 55.5 % | 94.7 % | 94.7 % |
| no LD, all causal, h2 .02 | -.0001 (.0001) | .0000 (.0000) | -.0001 (.0001) | 64.2 % | 89.6 % | 89.6 % |
| **average of the first eight** | +.0040 (.0002) | +.0006 (.0001) | +.0046 (.0002) | | | |

- **`fitted_term` met all three points, with the limit on a_j^2.** The pass is withdrawn (next section). The largest loss is .0008 (upper end .0010), without LD, 5 % causal, h2 .2. Coverage there is .24 points further from 90 %, and nearer everywhere else.
- **On top of weights for each place** the factor and T pass as well. `places` alone gains .0006, so it doesn't replace them.
- **Left out:** 5 of 2,610 data sets, each without any result. In three the fit found no certified start. In the other two an undefined name in the package at this
  commit hides the cause, probably the limit of 50 minutes.
- **Against the forecast:** `fitted_term` came out within .0015 in seven of the eight settings. It gained more in strong LD with 5 % causal at h2 .05 (.0053, not .002) and with few cases (.0057, not .002), and less in
  `runaway` (.009, not .02). `places` was expected to gain about as much in strong LD and did so only with 5 % causal at h2 .2.

### The limit

*Added after the third round.*

At fixed means the bound is largest at the posterior variances V, and there its curvature in the means is -V^(-1/2) J V^(-1/2), with J the matrix in T. So J has no negative eigenvalue at a maximum of the bound, however large
the a_j^2 are. A negative one says that the bound still rises along that direction: the search has stopped at a saddle. The cure is to go on along it, not to limit a_j^2. J must also be made from the variances of one
solution, never from those of an average over several.

- **How often the limit acted:** of 159 traits of the third round, 32 from each of five settings less one without a fit, 90 have a solution with a_j^2 above 1 under `fitted_term`. T, averaged over a trait's solutions,
  moved by up to 1.9 nats. In the two settings with 5 % causal and h2 .2 the median is .17 and .34 nats, in the other three it is 0.
- **How often a search had stopped at a saddle:** 152 of 1,527 solutions with any weight have one negative direction. They hold 3.6 % of the weight in `fitted_term`.
- **Searched to the end there is none.** In three larger simulated traits, one LD region each under the true prior, 39 searches from different starts end in 14 solutions, with a_j^2 up to 3.8 and no negative eigenvalue. An average
  over eleven of these solutions has seven.

### Beside ridge regression

| | `fitted` less standardized | `fitted_term` less standardized | `fitted` less per allele | `fitted_term` less per allele |
|---|---|---|---|---|
| strong LD, all causal, h2 .2 | -.0143 (.0031) | +.0020 (.0030) | -.0312 (.0024) | -.0149 (.0026) |
| strong LD, all causal, h2 .05 | +.0280 (.0046) | +.0339 (.0043) | -.0175 (.0036) | -.0115 (.0034) |
| no LD, all causal, h2 .2 | +.0553 (.0028) | +.0554 (.0028) | +.0029 (.0024) | +.0030 (.0024) |
| no LD, all causal, h2 .05 | +.0191 (.0019) | +.0194 (.0019) | -.0041 (.0014) | -.0037 (.0014) |
| strong LD, all causal, h2 .02 | +.0324 (.0039) | +.0362 (.0036) | -.0112 (.0025) | -.0074 (.0023) |
| strong LD, all causal, h2 .008 | +.0262 (.0033) | +.0283 (.0030) | -.0052 (.0015) | -.0031 (.0012) |
| no LD, all causal, h2 .02 | +.0085 (.0012) | +.0085 (.0012) | -.0025 (.0008) | -.0025 (.0008) |

- **The target counts against the stronger of the two, and is missed.** As written it named ridge on standardized genotypes, and against that it is met: `fitted_term` is nowhere surely below it. `fitted` is, in strong LD at h2 .2, and not in the weaker settings where that was expected.
- **Why that one was too easy.** In these traits an effect's variance per allele goes as the genotype variance to the power -.38, which is nearer to ridge per allele (0) than to ridge on standardized genotypes (-1). Ridge per allele is the stronger of the two on these traits, and it is the one the package is held against elsewhere in this repository. Against it `fitted_term` is surely lower in every one of these
  settings but one: no LD, h2 .2.

## What this doesn't show

Every fit has 600 records. With 60 blocks and no links between them, a place is known; in a genome it has to be found. T is worked out from the whole matrix here, which costs the cube of the number of records.

## The command

The scripts are in the commit under the tag `experiment/solution_weights/66a5776c`. Its package is the one that made the fits.

    python benchmarks/solution_weights_shapes.py 8 0 100 SETTING...          # first round
    python benchmarks/solution_weights_candidate.py 8 100 200 SETTING...     # second round
    python benchmarks/solution_weights.py 8 200-400 SETTING...               # third round
    python benchmarks/solution_weights_ridge.py 8 200-400 SETTING...         # both ridge regressions, SETTING as strong/1/0.05
    python benchmarks/solution_weights_table.py 66a5776c fits.tsv OUTPUT...       # their output as fits.tsv

100 traits of one setting take 5 to 15 minutes on 8 cores and less than 20 GB.
