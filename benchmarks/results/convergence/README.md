# Does the search of the learned prior settle, and on something?

**Answer.** Mostly, but not reliably: with 10,000 people and 10,000 records, 19 of 24 fits of the full learned prior to fresh traits
with a signal converged, 3 ended at "no effect" (1 of them converged), 1 was cut off after 1.5 hours, and none gave a score ten times too large (commit
`bf1e0094`). Two of those three are traits in which one Gaussian prior with an exact posterior finds a signal. The search has changed
since, and learning one variance first, taken alone, made it worse: 10 of the 24 converged.

With 30,000 and 99,999 people the fits are not here yet. `predicted.tsv` says what was expected of them.

## What is compared

- **Five seeds of every trait, 5,000 people** (commit `66a2022b`): how often a fit converges and how often it finds nothing.
  The table of counts is `summary.tsv`.
- **The ten hard cases** (commit `d8ded4db`): do the failures still happen? They were chosen because they had failed at
  `66a2022b`, so they say whether it still happens, not how often.
- **Fresh traits, 10,000 people** (commits `bf1e0094` and `506a8515`): 24 with a signal and 3 without, none looked at before, the same at
  every number of people. They say how often.

"Converged" means that every stage of the search ended with a certificate. "Found nothing" means that the score is at least ten
times too small (the absolute slope of the true genetic value on it is above 10), or that it is missing.

## The fresh traits

At `bf1e0094` the search starts at a broad density. At `506a8515` it learns one variance first and goes on from there, which was meant to
keep a weak signal from being lost.

| 24 traits with a signal | `bf1e0094` | `506a8515`, one variance first |
|---|---|---|
| Converged | 19 | 10 |
| Ended at no effect | 3 | 2 |
| of them, the exact fit finds a signal | 2 | 1 |
| Cut off after 1.5 hours | 1 | 0 |
| Mean lead in r2 over the exact fit of one Gaussian | 0.171 (standard error 0.040), 23 traits | 0.130 (0.037) |

- **The first stage alone does harm.** 11 fits that had converged no longer did, and 2 others now do. In the 23 traits with both fits r2 is
  0.034 lower (standard error 0.018), and in 11 of them the bound on the evidence is lower too, by up to 35 nats. The largest loss is wrong, 0.05,
  seed 6: r2 falls from 0.711 to 0.337. The likely reason: one variance is an edge of the full prior, and the search often can't take its first step away from it.
- A later commit gives such fits a second start of their own. Its fits are not here yet.
- **How it compares with the prediction.** Expected were 14 converged fits (8 to 19) and 5 (1 to 9) at no effect against the exact fit.
- Without a signal all three fits end at no effect, as they should, and one of them converged.

## The ten

None of them converged, and none was cut off by a time limit. The exact fit is `exact_gaussian`: one Gaussian, its variance by restricted
maximum likelihood.

| Trait | Prior | Slope (1 is right) | r2 | r2 of the exact fit | Learned variance of the exact fit over the true one |
|---|---|---|---|---|---|
| infinitesimal, 0.007, seed 1 | full | 2,178 | 0.006 | 0.136 | 0.39 |
| infinitesimal, 0.007, seed 2 | full | 443 | 0.066 | 0.160 | 0.32 |
| infinitesimal, 0.007, seed 4 | full | 14,387 | 0.010 | 0.033 | 0.84 |
| sparse, 0.007, seed 4 | full | 4,162 | 0.067 | 0.050 | 1.34 |
| sv_per_base, 0.007, seed 1 | full | 503 | 0.046 | 0.068 | 1.08 |
| annotated, 0.007, seed 4 | full | 37 | 0.000 | 0.011 | 0.82 |
| annotated, 0.007, seed 4 | one density | 37 | 0.000 | 0.011 | 0.82 |
| structured, 0.007, seed 0 | full | 261 | 0.010 | 0.031 | 0.84 |
| wrong, 0.007, seed 3 | full | 45 | 0.012 | 0.001 | 1.56 |
| wrong, 0.05, seed 1 | full | 179,196 | 0.019 | 0.119 | 0.29 |

- **They end at no effect, not at a huge one.** `learned_variance` in `fits.tsv` is 200,000 to 26 million times the true one in these
  fits, but a tail of the density with next to no weight carries it. Nearly all of the density is at the smallest variance.
- **A certificate can hide it.** At `66a2022b` the last stage of the fit with one density to annotated, 0.007, seed 4 was certified,
  after an earlier stage that wasn't. The columns `last_stage_certified` and `converged` keep the two apart.
- **Our fit can hold the signal.** With the true prior given (`oracle`) it converged in all nine traits, and r2 is 0.012 to 0.222 in
  eight of them. In wrong, 0.007, seed 3 no method predicts anything.

In traits without any signal the full prior ends at no effect in all 8 fits, as it should, but only 3 of them converged.

## What it does not show

- None of these commits is the present engine. Main has since gained a second start and a repair of a rounding error in the curvature.
- The full prior was not fitted to 10 of the 94 traits that `oracle` was fitted to. 5 of the 10 are quantitative and have a signal.
- The yes/no traits (`binary_5`, `binary_20`) were fitted with a bound that has been replaced since. No exact fit stands beside them.
- The Python version and the processor of the older fits are not known.
- The people are mosaics of public haplotypes, so SVs are tagged better than in real people.

## Make it again

The ten, from the public files to the table. It ends with status 1 as long as one of the ten doesn't converge or finds nothing:

    uv run python -m benchmarks.prior_study.convergence FOLDER

A fit took 2 to 13 minutes on 4 cores and at most 2.7 GB. As many run at a time as the processors allow.

The fresh traits, each number of people with a run of its own:

    uv run python -m benchmarks.prior_study.convergence FOLDER --people 10000

The five seeds at the older commit, on the people and traits made at the present one, for each `ARM` of `oracle`, `full`, `one_density`,
`one_gaussian` and `full_sparse_start`:

    uv run python -m benchmarks.prior_study.cohort small COHORTS
    uv run python -m benchmarks.prior_study.traits --cohort COHORTS/small
    git fetch origin tag experiment/convergence/66a2022b
    git checkout experiment/convergence/66a2022b
    export UV_PYTHON=3.12
    uv run python -m benchmarks.prior_study.arms fit --cohort COHORTS/small --arm ARM --train 5000 --scenarios infinitesimal sparse --out OUT

After new rows in `fits.tsv`: `uv run python -m benchmarks.summarize`.
