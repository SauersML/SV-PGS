# When does a structural variant pay, beyond the people times the variance it explains?

<!-- version -->
*Made with 7b27ce2f (2026-12-18), the newest of 5 versions here.*
<!-- /version -->

**Answer.** All of this is from simulated people. What SVs add falls with the errors in their calls: calls that agree with the truth with an r2 of 0.95 keep 0.88 of the gain, with 0.8 a little more than half and
with 0.5 a fifth. A neighbour that is nearly or exactly the same record as the SV in the training people no longer costs anything that can be measured, neither at home nor in an ancestry where it says nothing about
the SV: 0.003 (0.002) of r2 there, where older fits lost 0.122 (0.032). A thousand admixed Africans among 10,000 training people raise what SVs add there per share of the variance from 0.19 to 0.29. These three were
measured at 7b27ce2f. At 7b27ce2f no yes/no trait is fitted: the part on few cases comes from older fits, which are being repaired, so it says nothing about the package now.

**Question.** [`docs/when_svs_help.md`](../../../docs/when_svs_help.md) says when a structural variant (SV, 50 bp or more) can be found at all: people in training times the share of the trait's variance that it explains should be
about 30. That rule takes the SV's genotypes as true and says nothing about its neighbours, about who takes part or about yes/no traits. Four things are asked here:

1. **Errors.** How much of the gain is left if the SVs' genotypes are misread, as short reads misread them? From where on isn't an SV worth having?
2. **Credit.** When does a fit give an SV's effect to a neighbour? At home that hardly costs anything. In another ancestry, where the neighbour says nothing about the SV, the effect is lost.
3. **Who takes part.** SVs that nobody in training carries bring nothing. How many people of an ancestry have to be among the training people before SVs pay there?
4. **Few cases.** How many people count if all that is known of them is who is ill?

## What is changed

One thing at a time, on the same people, causal variants, effects and noise. The people and traits are those of [`sv_gain`](../sv_gain/README.md): 10,000 people in training, 10,000 records of 5 Mb with all 176 SVs,
a heritability of 0.05, 10% of the SVs causal with 10 times the variance. Parts 1 to 3 were fitted again with the whole package (`full`, 7b27ce2f), on the same people and traits, at the values that
have a new number below. Part 4 and all other values are older fits with one density for all records (`one_density`).

| | Changed | Values | Trained in | Traits |
|---|---|---|---|---|
| 1 | r2 between an SV's calls and its true genotype | 1, 0.95, 0.8, 0.5, 0.2 with alleles lost and false ones added; 0.8 and 0.5 also with alleles only lost | all groups | seeds 0 to 17 |
| 2 | r2 between each SV and its nearest neighbour in Europeans; in every other group it is 0 | 0, 0.5, 0.8, 0.9, 0.95, 0.99, 1 | Europeans | seeds 0 to 13 |
| 3 | admixed Africans among the 10,000 people, the others Europeans | 0, 100, 300, 1,000, 3,000 | Europeans and them | seeds 0 to 13 |
| 4 | what is known of the trait | its value; or yes for the highest 5,000, 1,000 or 200 of 10,000 | all groups | seeds 0 to 17 |

The fits of 1, 3 and 4 are made with the SVs and without them. In 4 the heritability is 0.2, as at 0.05 200 cases would find nothing, and each fit is also made with the true prior. That separates what the data don't say
from what the fit doesn't learn. `benchmarks/prior_study/altered.py` makes the changes.

## What came out

Every value beside its expectation, with standard error and verdict, is in `verdicts.tsv`. Expectations and rules were written down before the fits.

**1. Errors: as expected at every value.** 18 traits, part of the gain that is left:

| r2 of the calls | 0.95 | 0.8 | 0.5 | 0.2 |
|---|---|---|---|---|
| expected | 0.84 | 0.55 | 0.22 | 0.04 |
| alleles lost and false ones added | 0.88 (0.02) | 0.56 (0.03) | 0.20 (0.03) | 0.02 (0.01) |
| the same, older fits | 0.87 (0.01) | 0.54 (0.03) | 0.22 (0.02) | 0.03 (0.02) |
| alleles only lost, older fits | | 0.56 (0.03) | 0.18 (0.04) | |

It doesn't matter which kind of error it is, only how well the calls agree with the truth. On average even bad calls didn't make a score worse than leaving the SVs out.

**2. Credit: the loss abroad that older fits had is gone.** 14 traits, change in r2 against a neighbour that says nothing:

| r2 with the neighbour in Europeans | 0.9 | 0.99 | 1 |
|---|---|---|---|
| scored in Europeans | -0.004 (0.002) | 0.000 (0.002) | 0.000 (0.002) |
| scored in admixed Africans | -0.004 (0.002) | -0.002 (0.002) | -0.003 (0.002) |
| admixed Africans, older fits | -0.014 (0.006) | -0.100 (0.032) | -0.122 (0.032) |
| expected in admixed Africans | -0.032 | -0.080 | -0.104 |

On the same traits the loss at an r2 of 1 is smaller by 0.119 (0.033). Two things differ between the fits: today's samples the effects, and it learns a law for each type of variant, where the older ones had one law for
all records. The neighbour here is never an SV itself, so a law of their own may be what lets SVs keep their effect. Which of the two did it hasn't been measured, and nothing here says what happens if the neighbour is an SV
too. The older fits at 0.5, 0.8 and 0.95 are in `fits.tsv`, and `held.tsv` shows which SVs lost their effect in them.

**3. Who takes part: with 1,000 admixed Africans SVs pay clearly more there, as expected.** 14 traits:

| Admixed Africans among 10,000 | 0 | 1,000 | 3,000 |
|---|---|---|---|
| gain per share in admixed Africans | 0.19 (0.05) | 0.29 (0.04) | 0.34 (0.05) |
| expected | 0.17 | 0.23 | 0.29 |
| change against none, trait by trait | | +0.095 (0.033) | +0.144 (0.042) |
| expected change | | +0.059 | +0.126 |
| change, older fits | | +0.015 (0.016) | +0.061 (0.034) |
| r2 of the whole score in admixed Africans | 0.30 | 0.47 | 0.61 |
| the same without SVs | 0.19 | 0.30 | 0.41 |

The older fits stayed below what was expected at 1,000; today's don't. In Europeans the gain per share doesn't change measurably (-0.002 (0.025) with 3,000). The older fits with 100 and 300 are in `fits.tsv`.

**4. Few cases: the data still hold nearly all of the gain, but the learned prior loses more of it the fewer the cases.** 18 traits with a heritability of 0.2, gain per share:

| Cases among 10,000 | measured | 5,000 | 1,000 | 200 |
|---|---|---|---|---|
| count as so many people with a measured trait | 10,000 | 6,400 | 3,400 | 1,200 |
| true prior, expected | 0.44 | 0.43 | 0.41 | 0.35 |
| true prior, the fits | 0.41 (0.04) | 0.41 (0.04) | 0.39 (0.03) | 0.38 (0.05) |
| learned prior, expected | 0.42 | 0.39 | 0.34 | 0.21 |
| learned prior, the fits | 0.40 (0.04) | 0.36 (0.04) | 0.31 (0.03) | 0.28 (0.05) |
| learned less true prior, trait by trait | -0.013 (0.006) | -0.058 (0.017) | -0.082 (0.018) | -0.101 (0.022) |
| r2 of the whole score, learned prior | 0.85 | 0.76 | 0.63 | 0.43 |
| the same without SVs | 0.63 | 0.56 | 0.46 | 0.28 |

With the true prior the expectation is right in all four columns. For all three yes/no traits it counts as shown that the learned prior is what fails.

Part of the SVs' effect that the scores hold, with the people counted as in the first table's second row:

| People times variance | Prior | measured | 5,000 | 1,000 | 200 |
|---|---|---|---|---|---|
| above 30 | true | 0.99 | 0.98 | 0.97 | 0.97 |
| above 30 | learned | 0.99 | 0.99 | 0.96 | 0.95 |
| 5 to 30 | true | 0.88 | 0.81 | 0.73 | 0.79 |
| 5 to 30 | learned | 0.69 | 0.64 | 0.42 | 0.53 |
| 0 to 5 | true | 0.30 | 0.28 | 0.27 | 0.26 |
| 0 to 5 | learned | 0.05 | 0.10 | 0.06 | 0.07 |

- **The rule of 30 holds for yes/no traits too, if the people are counted this way.** Above it both priors keep 0.95 or more of the effect.
- **What the learned prior loses are the medium and weak SVs.** With 1,000 cases it holds 0.42 of the medium ones, and the true prior 0.73.
- **What I had expected of the learned prior was partly wrong.** It was to stay below the calculation. With 5,000 and 1,000 cases it is 0.03 to 0.04 lower, about one standard error, and with 200 it is higher. The reason I gave,
  that every effect is shrunk too much, isn't seen either: the slopes of the scores with SVs lie between 0.97 and 1.03.
- **29 of the 288 fits didn't converge,** 16 of them fits of the measured trait with the learned prior. They stay in the averages. With 1,000 cases all of them converged, and the learned prior's loss is shown there as well.

## What is expected

**1. Errors.** Let the other records predict an SV with a squared correlation T, and let its calls have q. If the errors have nothing to do with the neighbours, then of what the SV adds with true genotypes there is left, with
very many people,

    q (1 - T) / (1 - q T)

| r2 of the calls | nothing predicts it (T = 0) | T = 0.5 | T = 0.8 | T = 0.95 |
|---|---|---|---|---|
| 0.95 | 0.95 | 0.90 | 0.79 | 0.49 |
| 0.9 | 0.90 | 0.82 | 0.64 | 0.31 |
| 0.8 | 0.80 | 0.67 | 0.44 | 0.17 |
| 0.5 | 0.50 | 0.33 | 0.17 | 0.05 |

In words: an SV's own genotypes are worth having as long as they miss less of it than its neighbours do. If both miss the same, about half of the gain is left. It never falls below zero, so by itself an SV with errors is no
reason to leave it out. With 10,000 people the effect also has to be learned from calls with q times the signal, which costs more at medium strength. Both together, for the SVs of these traits:

| r2 of the calls | 1 | 0.95 | 0.8 | 0.5 | 0.2 |
|---|---|---|---|---|---|
| gain per share of the genetic variance in SVs | 0.31 (measured in `sv_gain`) | 0.26 | 0.17 | 0.07 | 0.01 |
| of the gain with true genotypes | all | 0.84 | 0.55 | 0.22 | 0.04 |

Only the r2 of the calls should count, not whether alleles are lost or added.

**2. Credit.** Two records with correlation r can only be told apart by the part of the signal that they don't share, people times variance times (1 - r2). If it is below about 5, a fit that treats all records alike
divides the effect between them. So for an SV with people times variance of 30, that starts at an r2 of about 0.85, and for one with 100 at 0.95. Change in r2 against a neighbour that says nothing, from a calculation that has seen
no fit:

| r2 with the neighbour in Europeans | 0.5 | 0.8 | 0.9 | 0.95 | 0.99 | 1 |
|---|---|---|---|---|---|---|
| scored in Europeans | 0.000 | +0.002 | +0.004 | +0.005 | +0.009 | +0.010 |
| scored in admixed Africans | -0.003 | -0.017 | -0.032 | -0.047 | -0.080 | -0.104 |

So the loss would be invisible at home and, from an r2 of about 0.9 on, large abroad, where the whole score has an r2 of about 0.27.

**3. Who takes part.** An SV that only Africans carry is learned from them alone, so it needs its 30 from the Africans in training. Gain per share of the genetic variance in SVs, from the same calculation:

| Admixed Africans among 10,000 | 0 | 100 | 300 | 1,000 | 3,000 |
|---|---|---|---|---|---|
| scored in admixed Africans | 0.17 | 0.17 | 0.18 | 0.23 | 0.29 |
| scored in Europeans | 0.32 | 0.32 | 0.33 | 0.34 | 0.33 |

So a few hundred wouldn't help yet, a thousand would, and the Europeans would lose nothing.

**4. Few cases.** Where a share K of the people are cases, a yes or no tells as much about a small effect on the liability as φ² / (K (1 - K)) people whose liability was measured, with φ the height of the normal curve at the
threshold. The rule should then hold with these people in place of all:

| Cases among 10,000 | 5,000 | 1,000 | 200 | 100 | 50 |
|---|---|---|---|---|---|
| count as so many people with a measured trait | 6,400 | 3,400 | 1,200 | 720 | 420 |

The gain per share that follows from this for these 18 traits, calculated before any of their fits was made. The first column is the same traits measured:

| Cases among 10,000 | measured | 5,000 | 1,000 | 200 |
|---|---|---|---|---|
| with the true prior | 0.44 | 0.43 | 0.41 | 0.35 |
| with one learned density | 0.42 | 0.39 | 0.34 | 0.21 |
| r2 without SVs, true prior | 0.62 | 0.56 | 0.46 | 0.28 |

So 200 cases should still give four fifths of what SVs add to a measured trait if the prior is right, and half of it with one density.

With the true prior I expect the fits to agree with this. With a learned one I expect them to stay below it: fits of yes/no traits find only 0.3 to 0.8 of the genetic variance ([`binary`](../binary/README.md)), so
they shrink every effect too much. How far below is the price of that fault for SVs.

`predicted.tsv` has all of these, and `verdicts.tsv` sets the fits beside them by the rules that follow.

## How it will be judged

- Everything is paired by trait. Errors leave out one trait at a time.
- **1:** the gain with errors over the gain with true genotypes. A value is right within 0.1 or two standard errors, not decided if two standard errors are above 0.2, and otherwise wrong. The kind of error doesn't
  matter if the two gains per share differ by less than 0.05 or two standard errors.
- **2:** right if the change in r2 in admixed Africans lies within 0.01 or two standard errors of the expected one at every value, and the change in Europeans too. If the loss abroad stays below two standard errors at every
  value, the worry about credit is unfounded for scores of this kind.
- **3:** the gain per share in admixed Africans, right within 0.05 or two standard errors, not decided if two standard errors are above 0.15.
- **4:** the gain per share with the true prior, by the same rule as 3. That the learned prior is what fails counts as shown if its gain per share is lower than the true prior's by more than two standard errors, paired by
  trait, and more so than where the trait is measured.

## A first run that doesn't count

It was made at 125a8730, where a fit first learned one variance for all effects and went on from there. Of its first 165 fits 33 stayed at that one variance, all of them in the traits 1, 5
and 13, and 50 converged. With true SVs trait 1 fell from an r2 of 0.51, published in [`sv_gain`](../sv_gain/README.md), to 0.15. The whole run was dropped for this, after a comparison with the published r2 and before any gain was computed.
All fits were made again at b69653a6, which doesn't have that stage. Everything on this page comes from those.

## What this can't show

- **How many cases a real trait needs.** A heritability of 0.2 from 5 Mb is far more than a region has in a real trait, so 200 cases say more here than they would there. What carries over is how the people are counted.
- **Errors that follow the neighbours.** Callers and imputation use nearby reads and haplotypes, so real errors aren't independent of them. The genotypes can then add less than expected here.
- **How good real calls are.** That has to come from people sequenced with long reads as well.
- **Real neighbours.** A tag that says nothing abroad is the worst case. Most real ones still say something there.

## Run it again

[`run.toml`](run.toml) has the commands. The scripts of the expectations and the verdicts are no longer on main but at `4416905699a0`.
