# Where does the fit lose accuracy: in the prior it learns, or in its approximation?

<!-- version -->
*Made with 00588216 (2026-12-16), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*Answered for one kind of trait, `sv_10_often` at heritability .05. The fits of the other kinds weren't made before the package began to sample measured traits.
What was expected of them stays below; it was written before any fit.*

**Answer.** So far for traits where a tenth of the structural variants have large effects: in the prior. Of .078 (standard error .007) in r2 below the
best possible score, the approximation costs only .005 (.002) to .010 (.002). Three quarters of what the learned prior loses, .053 (.008) of .070, is that
one density for all records can't say that these variants differ. With a class of their own, the prior with the highest evidence comes within .003 (.001).

## What was found

32 traits of `sv_10_often`, 10,000 people, one density for all records. The exact scores under the learned prior (B) are there for 16 of them, seeds 8 to 23.
Differences in r2 with their standard errors:

| | Traits | Difference |
|---|---|---|
| The whole loss, A - D | 32 | .078 (.007) |
| The prior's part, A - B and C - D | 16, 32 | .070 (.008), .073 (.007) |
| The approximation's part, A - C and B - D | 32, 16 | .005 (.002), .010 (.002) |

Inside the prior's part (the steps are explained below), on the 16 traits that have them all:

| Step | One density | Its share, and what was expected | SVs in their own class |
|---|---|---|---|
| (a) the family can't express it | .053 (.008) | .76, .6 (.4 to .8) | |
| (b) the data can't tell | .006 (.003) | .09, .2 (.05 to .4) | (a) and (b): .003 (.001), 32 traits |
| (c) and (d) the criterion misleads, the search stops early | .011 (.005) | .15, .2 | not measured |

So the repair is a prior that can tell structural variants from the others, not a better search. How many such variants that takes, and what it costs where
they don't differ, is in `../own_class`.

Learning a share and one normal variance, averaged over what the data leave open, gives the same picture: .068 (.007) below the best score with one prior
for all records, .009 (.002) with one for each of the two classes.

**The limits of this:**

- The fits D and C are from a commit before the search began with one variance for all effects, and before it searched twice. So (c) and (d) aren't those of today's fit.
- (c) and (d) aren't separated yet.
- In 7 of 32 traits the two chains of the highest evidence with two classes differ by .005 to .010 in r2. Without them the difference to the best score is .003 (.001) as well.

## What is compared

The same traits, people and genotypes in five scores:

| | Prior | Posterior | Score |
|---|---|---|---|
| A | the true one | exact | `exact`, the best possible |
| B | what the fit D learned | exact | `exact_under_full` |
| C | the true one | the package's | `oracle` |
| D | learned | the package's | `full`, as shipped |
| E | one normal density for all, its variance by restricted maximum likelihood | exact | `exact_gaussian`, ridge regression |

A less D is the whole loss. It has two parts, and each can be measured in two ways: the **prior's** is A - B or C - D, the **approximation's** A - C or B - D.
The table gives all four, and for each part the mean of its two, which add up to the whole. D less E is what the package brings over ridge.

All five put the variance on the effect per allele. B takes every record's variance from the fit itself, with the part that depends on its frequency.
A ladder with one side per allele and the other per standardized genotype would compare two models.

## The traits

The set `wide` of `benchmarks/prior_study`: 10,000 records with 176 structural variants, 10,000 people in training, 20,001 held out.

- **Quantitative:** `infinitesimal`, `sparse`, `classes`, `annotated`, `wrong` (heavy tails) and `sv_10_often`, each at heritability .05 and .005, eight traits
  a cell. The first five take seeds 2 to 9. The prior was developed on seeds 0 to 4, so 5 to 9 are also given alone. Seeds from 20 on stay closed.
- **Yes/no:** `cases_50`, `cases_10` and `cases_2` at .05, seeds 0 to 7. A seed has the same liability in all three, so only the share of cases differs.
  At 2% there are 200 cases.
- **Then more people:** `annotated`, `sv_10_often` and `cases_2` with 99,999 people, all that aren't held out, if the first table leaves the question open.

## How large the exact solver can go

- **Quantitative, 10,000 records:** two chains take about 25 seconds a score and 5 GB. After the genotypes' products are formed the work depends on the
  number of records, not of people, so 99,999 people should be possible. It hasn't been tried.
- **All 72,508 records of the region:** open. The first attempt has given no score after two hours.
- **Yes/no:** there is no exact solver for linked variants yet. It has to draw every person's liability in each sweep. It is built first, and
  checked on problems small enough to integrate.

Yes/no traits are drawn on the liability scale, and the package works in log odds. What one unit of liability is worth there is calculated for each trait:
the best slope of a logistic model of everybody's risk (`arms.log_odds_per_liability`). It is near f(t) / (K (1 - K)), with K the share of cases, t the
threshold and f the normal density: 1.60 at 50% cases, 1.95 at 10% and 2.47 at 2%. `oracle` gives the true prior in these units.

## What is expected

Differences in r2, mean over eight traits, with a range for that mean. `predicted.tsv` has the same numbers.

| Trait | Heritability | Whole loss, A - D | The prior's part of it | Over ridge, D - E |
|---|---|---|---|---|
| `infinitesimal` | .05 | .025 (.01 to .045) | .8 (.5 to 1) | -.02 (-.035 to -.005) |
| `sparse` | .05 | .03 (.01 to .06) | .7 (.4 to 1) | .40 (.25 to .50) |
| `classes` | .05 | .07 (.03 to .12) | .85 (.6 to 1) | .40 (.25 to .50) |
| `annotated` | .05 | .07 (.03 to .12) | .85 (.6 to 1) | .32 (.20 to .45) |
| `wrong` | .05 | .05 (.02 to .10) | .8 (.5 to 1) | .40 (.20 to .55) |
| the six together | .005 | .04 (.01 to .08) | .9 (.6 to 1) | .03 (-.02 to .10) |
| `cases_50` | .05 | .08 (.03 to .14) | .8 (.5 to 1) | .08 (.02 to .16) |
| `cases_10` | .05 | .06 (.02 to .12) | .8 (.5 to 1) | .03 (-.02 to .10) |
| `cases_2` | .05 | .03 (.005 to .07) | .8 (.5 to 1) | 0 (-.03 to .03) |

The reason: the approximation is good where few records share a signal, and a prior has to be learned from the few records that show an effect. The
fewer there are, the more is lost. Ridge's distance comes from other traits of the same kinds (`../contest`).

## How it will be read

1. The larger part is repaired first, for each kind of trait and over all. If the two are within two standard errors of their difference, both are named.
2. A part below .005 in r2 isn't worked on.
3. Fits that didn't converge stay in the table, and it is given again without them. So are traits whose two exact chains differ by .005 or more.
4. Every fit's row also has its seconds by part, its memory, and whether it is certified.
5. Yes/no traits are also judged by the log loss and slope of the risks, as in `../../CONTEST.md`.

After a change to the package only B, C and D are made again. A and E stay, so the next table shows what the change brought.

## Inside the prior's part

On `sv_10_often` at .05 nearly the whole loss is the learned prior. A - B is split into four steps on the same traits, all with the exact posterior, so
they add up:

| Step | From | To |
|---|---|---|
| (a) the family can't express it | the true prior | the best prior of the fit's family: its density is the average of all records' true ones |
| (b) the data can't tell | that prior | the prior of the family with the highest exact evidence |
| (c) the criterion misleads | that prior | the best place of the fit's own criterion, found from any start with every weight tried |
| (d) the search stops early | that place | where the fit ended |

It is done for one density for all records, and for a fit that gives the SVs a class of their own, which can express the truth of these traits: its (a) is zero.

**Expected**, as shares of A - B:

| Step | One density | SVs in their own class |
|---|---|---|
| (a) | .6 (.4 to .8) | 0 |
| (b) | .2 (.05 to .4) | .6 (.3 to .9) |
| (c) | .1 (0 to .3) | .2 (0 to .4) |
| (d) | .1 (0 to .3) | .2 (0 to .5) |

With the SVs in their own class A - B itself should be .03 (.015 to .05) in r2. The step with the largest mean is worked on next; if another is within two standard
errors of the difference, both are named. If it is (b), no repair of the fit helps. Then only averaging over priors or knowledge from outside can.

Seen before this was written: the r2 of the fits under three priors for seeds 0 to 27, and for three seeds the exact scores that learn a share and a variance
for the SVs by themselves. None of the scores of this table.

## What was known before

- `sv_10_often` at .05, 28 traits, at an earlier commit and with one density for all records: the whole loss is .0752 (standard error .0073). Of it C - D is
  .0716 (.0071) and A - C .0036 (.0019). The 22 traits whose fits all converged give .0782, .0745 and .0037. B wasn't known.
- `binary_20` at .05, five traits: A .3101, C .3063 and D .2515, so C - D is .0547 (.0166) and A - C .0038. The true prior was in log odds in both.

## What it can't show

- B's prior was learned with the approximation. What a bad approximation does to the learning counts as the prior's part here. `../medium_svs` separates
  the two for one kind of trait.
- Anything about a whole genome. The heritability of .05 in one region is far more than a real trait has there.
