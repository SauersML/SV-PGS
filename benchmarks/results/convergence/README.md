# Does the search of the learned prior settle, and on something?

<!-- version -->
*Made with 22f9c7f3 (2026-12-16), the newest of 8 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Not reliably, and less often with more people. On main of 16 December 2026, with 10,000 records and 24 fresh traits with a signal,
21 fits converged with 10,000 people and 17 with 30,000. None ran away to a score ten times too large, and 0 and 1 were cut off, after 1.5 and
2 hours. With 10,000 people 1 fit ended at "no effect" although an exact fit of one Gaussian prior finds a signal; with 30,000 none did. With 99,999
people it isn't known, and nothing here says how it goes with millions of records.

## What is compared

- **Five seeds of every trait, 5,000 people** (commit `66a2022b`): how often a fit converges and how often it finds nothing.
  The table of counts is `summary.tsv`.
- **The ten hard cases** (commits `d8ded4db` and `7ebc3d52`): do the failures still happen? They were chosen because they had failed at
  `66a2022b`, so they say whether it still happens, not how often.
- **Fresh traits** (10,000 people: `bf1e0094`, `506a8515`, `7ebc3d52`; 30,000 people: `89fcd77b`, whose package is that of `7ebc3d52`): 24 with a
  signal and 3 without, none looked at before, the same at every number of people. They say how often.
- **One start in place of two** (`22f9c7f3` against its parent `94c9d4b9`), on the same 27 with 10,000 people.

"Converged" means that every stage of the search ended with a certificate; a search that the fit throws away for a better one doesn't count. "Found nothing" means that the score is at least ten
times too small (the absolute slope of the true genetic value on it is above 10), or that it is missing.

## The fresh traits

At `bf1e0094` the search starts at a broad density. At `506a8515` it learns one variance first and goes on from there, which was meant to
keep a weak signal from being lost. Main (`7ebc3d52`, `89fcd77b`) does that too, and where the search then ends without a certificate it also starts at the
broad density and keeps the better end. In brackets: standard error, then the number of traits.

| 24 traits with a signal | `bf1e0094`, 10,000 people | `506a8515`, one variance first | main, 10,000 people | main, 30,000 people |
|---|---|---|---|---|
| Converged | 19 | 10 | 21 | 17 |
| Ended at no effect | 3 | 2 | 2 | 1 |
| of them, the exact fit finds a signal | 2 | 1 | 1 | 0 |
| Cut off | 1 | 0 | 0 | 1 |
| Lead in r2 over the exact fit of one Gaussian | 0.171 (0.040), 23 | 0.130 (0.037), 24 | 0.161 (0.039), 24 | 0.209 (0.038), 23 |
| Share of people in the 90% intervals, 0.007, % | 77 (3), 9 | 82 (8), 3 | 78 (3), 10 | 72 (6), 9 |
| the same at 0.05, % | 81 (2), 9 | 81 (2), 6 | 80 (2), 10 | 80 (3), 7 |
| Seconds on 4 cores: median; longest | 118; 5,400 | 97; 1,998 | 78; 2,092 | 146; 7,200 |

The intervals are those of the converged fits that found something.

- **More people make it harder to settle.** With 30,000 people six fits end without a certificate and a seventh, `infinitesimal` 0.05 seed 7, was cut off after
  2 hours; with 10,000 it took 195 s. The prediction itself gets better in every trait: r2 is 0.180 higher (standard error 0.025, 23 pairs).
- **The 90% intervals are too narrow**, and more people don't help. [`interval_coverage`](../interval_coverage) says what widens them.
- **Where every record has a small effect the learned prior costs a little.** In `infinitesimal`, for which one Gaussian is the right prior, r2 is 0.010 lower than the exact
  fit's with 10,000 people (standard error 0.006, 6 traits) and 0.012 lower with 30,000 (0.003, 5 traits). In the other three it is 0.17 to 0.28 higher.
- **One signal is still lost with 10,000 people:** `annotated` 0.007 seed 5. The score is 338 times too small, where the exact fit has r2 0.032. The evidence hardly
  tells the ends apart: that of the two starts differs by 0.007 nats.
- **A near miss with 30,000:** in `sparse` 0.007 seed 5 the score is 9.7 times too small, just short of the ten that count as nothing. The exact fit ends at no effect there.
- **The second start repairs what the first stage alone had broken.** Against `bf1e0094` main's r2 is 0.001 lower (standard error 0.001, 23 pairs); with the stage alone it was
  0.034 lower (0.018), by up to 0.374 in one trait. [`first_stage`](../first_stage) has main with and without the stage.
- **How it compares with the prediction**, which was made for `bf1e0094`: 14 converged fits expected with 10,000 people (8 to 19) and 10 with 30,000 (4 to 16), 5 (1 to 9) and
  2 (0 to 5) at no effect against the exact fit. `bf1e0094` had 19 and 2. Main has 21 and 1, and 17 and 0: more fits converge than expected.
- Without a signal all fits end at no effect, as they should. On main 1 of 3 converges with 10,000 people and all 3 with 30,000.

## One start in place of two

`22f9c7f3` searches once. Before that it looks for the place and the width of one log-normal density for all effects, and starts there. The rule was set before the fits.
It can take the second start's place if, on the 24 traits with a signal,

1. no trait that finds something with two starts ends at no effect against the exact fit,
2. at most one more fit ends without a certificate,
3. the mean r2 isn't lower by more than two standard errors of the paired difference,
4. in no trait it has more than one nat less evidence than a certified end of two starts. If this alone fails, the traits are named and it still can.

And the three traits without a signal mustn't take more than twice as long.

| | two starts, `94c9d4b9` | one start, `22f9c7f3` |
|---|---|---|
| Converged | 21 | 21 |
| Ended at no effect; of them against the exact fit | 2; 1 | 2; 1 |
| r2, one start less two (standard error) | | -0.005 (0.005) |
| Seconds for all 27 on 4 cores; median | 5,829; 74 | 5,008; 56 |

**It can, with three traits named.** Points 1 to 3 and the time hold. Point 4 fails in `sparse` 0.05 seed 7 (12.7 nats less), `annotated` 0.05 seed 6 (2.6) and `sparse` 0.007 seed 5
(1.9). Their r2 is 0.802 against 0.803, 0.725 in both, and 0.026 in both. In `sparse` 0.05 seed 5 one start has 1.1 nats more.

- r2 moves by at most 0.005 in 23 of the 24 traits. In the other, `annotated` 0.007 seed 5, it falls from 0.170 to 0.040, but both scores are far too small to use, 338 and 25 times.
- **`annotated` 0.007 seed 5 stays open; it is no loss of the one start.** The evidence of its ends differs by 0.007 nats, so no search for a single end can settle it.
  With an average over the prior's variance the score is still 10 times too small ([`interval_coverage`](../interval_coverage)).
- **A certificate doesn't say that an end is the best one.** Two certified ends of `sparse` 0.05 seed 7 lie 12.7 nats apart.

## The ten

At `d8ded4db` none of them converged, all ended at no effect, and none was cut off by a time limit. The exact fit is `exact_gaussian`: one Gaussian, its variance by restricted
maximum likelihood.

| Trait | Prior | Slope at `d8ded4db` (1 is right) | r2 there | Slope on main, `7ebc3d52` | r2 there | Converged there | r2 of the exact fit | Learned variance of the exact fit over the true one |
|---|---|---|---|---|---|---|---|---|
| infinitesimal, 0.007, seed 1 | full | 2,178 | 0.006 | 4.82 | 0.136 | yes | 0.136 | 0.39 |
| infinitesimal, 0.007, seed 2 | full | 443 | 0.066 | 6.15 | 0.160 | no | 0.160 | 0.32 |
| infinitesimal, 0.007, seed 4 | full | 14,387 | 0.010 | 1.59 | 0.035 | yes | 0.033 | 0.84 |
| sparse, 0.007, seed 4 | full | 4,162 | 0.067 | 0.65 | 0.051 | yes | 0.050 | 1.34 |
| sv_per_base, 0.007, seed 1 | full | 503 | 0.046 | 1.87 | 0.086 | yes | 0.068 | 1.08 |
| annotated, 0.007, seed 4 | full | 37 | 0.000 | 0.89 | 0.011 | no | 0.011 | 0.82 |
| annotated, 0.007, seed 4 | one density | 37 | 0.000 | 0.89 | 0.011 | no | 0.011 | 0.82 |
| structured, 0.007, seed 0 | full | 261 | 0.010 | 1.87 | 0.032 | yes | 0.031 | 0.84 |
| wrong, 0.007, seed 3 | full | 45 | 0.012 | 0.07 | 0.000 | yes | 0.001 | 1.56 |
| wrong, 0.05, seed 1 | full | 179,196 | 0.019 | 0.66 | 0.220 | yes | 0.119 | 0.29 |

- **On main none of the ten ends at no effect,** and 7 of them converge. r2 is at most 0.0004 below the exact fit's. The first stage does it: without it six still
  end at no effect ([`first_stage`](../first_stage)). But the 90% intervals hold only 72% of the people on average, against 84% for the exact fit.
- **At `d8ded4db` they ended at no effect, not at a huge one.** `learned_variance` in `fits.tsv` is 200,000 to 26 million times the true one in these
  fits, but a tail of the density with next to no weight carries it. Nearly all of the density is at the smallest variance.
- **A certificate can hide it.** At `66a2022b` the last stage of the fit with one density to annotated, 0.007, seed 4 was certified,
  after an earlier stage that wasn't. The columns `last_stage_certified` and `converged` keep the two apart.
- **Our fit can hold the signal.** With the true prior given (`oracle`) it converged in all nine traits, and r2 is 0.012 to 0.222 in
  eight of them. In wrong, 0.007, seed 3 no method predicts anything.

In traits without any signal the full prior ends at no effect in all 8 fits, as it should, but only 3 of them converged.

## What it does not show

- Main has changed since: from 17 December every fit reads the genotypes in one way, where a clock used to choose between two, and its search
  and its average over priors have changed.
- All of it is with 10,000 records. How often a fit settles with millions isn't known.
- Two starts, or two numbers of people, are compared on 24 traits. A difference of a few fits is within chance.
- The full prior was not fitted to 10 of the 94 traits that `oracle` was fitted to. 5 of the 10 are quantitative and have a signal.
- The yes/no traits (`binary_5`, `binary_20`) were fitted with a bound that has been replaced since. No exact fit stands beside them.
- The Python version and the processor of the older fits are not known.
- The people are mosaics of public haplotypes, so SVs are tagged better than in real people.

## Make it again

The ten, from the public files to the table. It ends with status 1 as long as one of the ten doesn't converge or finds nothing:

    uv run python -m benchmarks.prior_study.convergence FOLDER

On main it took 12 minutes on 16 cores, from the download to the table: a fit takes 21 to 197 s on 4 cores and at most 3.8 GB. As many run at a time as the processors allow.

The fresh traits, each number of people with a run of its own:

    uv run python -m benchmarks.prior_study.convergence FOLDER --people 10000 --hours 1.5 --jobs 4
    uv run python -m benchmarks.prior_study.convergence FOLDER --people 30000 --hours 2 --jobs 4

On main that took 41 minutes and 2 hours 17 minutes on 16 cores, at most 5.2 and 6.1 GB a fit. For a commit that isn't in main, here the one start, the study
is that of `7b2dfff0` and only the package is taken from the commit:

    git checkout 7b2dfff0
    git fetch origin tag experiment/convergence/22f9c7f3 && git checkout 22f9c7f3 -- sv_pgs

The five seeds at the older commit, on the people and traits made at the present one, for each `ARM` of `oracle`, `full`, `one_density`,
`one_gaussian` and `full_sparse_start`:

    uv run python -m benchmarks.prior_study.cohort small COHORTS
    uv run python -m benchmarks.prior_study.traits --cohort COHORTS/small
    git fetch origin tag experiment/convergence/66a2022b
    git checkout experiment/convergence/66a2022b
    export UV_PYTHON=3.12
    uv run python -m benchmarks.prior_study.arms fit --cohort COHORTS/small --arm ARM --train 5000 --scenarios infinitesimal sparse --out OUT

After new rows in `fits.tsv`: `uv run python -m benchmarks.summarize`.
