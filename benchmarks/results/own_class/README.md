# How many structural variants does it take before a prior of their own pays?

*Written before any trait of this comparison was drawn. Known before: on 16 traits with 176 SVs that differ as in the row `apart`, at
heritability .05, exact learning with a share and a variance for the SVs of their own came .061 closer to the best possible r2 than with one for all.*

**Answer.** Not known yet.

## What is compared

A trait has a class of 11, 44 or 176 structural variants among 10,000 records. The class can differ from the other records in three ways:

| | Share of the class with an effect | Variance of one, against another record's |
|---|---|---|
| `alike` | 1%, as everywhere | the same |
| `between` | 3% | 3 times |
| `apart` | 10% | 10 times |

Four exact posteriors see the same people. `best` is told the true prior. The others learn it with the effects:

- `together`: one share and one variance for all records.
- `own`: a share and a variance for the class, and for the others.
- `either`: at every step of the sampling, the evidence of the effects at hand decides between these two. Both were as likely before.
  So a class leans on the others as far as the data don't speak against it.

Nothing else is learned: all know how the variance falls with the frequency. So this is about the class alone, and not about how the package searches or approximates.

**Data:** the set `wide` of `benchmarks/prior_study`, 10,000 people in training and 20,001 held out, heritability .05 and .005, 12 seeds in each of the 18 cells.
The lower heritability stands for weak power: to first order, few cases tell as much as fewer people with a measured trait.

## What is expected

Differences in r2, mean over the seeds, with a range for that mean:

| Class | Its size | `own` - `together`, .05 | `either` - `together`, .05 | `own` - `together`, .005 | `either` - `together`, .005 |
|---|---|---|---|---|---|
| apart | 176 | 0.06 (0.04 to 0.08) | 0.06 (0.04 to 0.08) | 0.03 (0 to 0.06) | 0.025 (0 to 0.06) |
| apart | 44 | 0.03 (0.01 to 0.06) | 0.03 (0.01 to 0.06) | 0.01 (-0.01 to 0.03) | 0.01 (-0.003 to 0.03) |
| apart | 11 | 0.008 (-0.005 to 0.025) | 0.006 (-0.002 to 0.02) | 0 (-0.01 to 0.015) | 0.001 (-0.003 to 0.01) |
| between | 176 | 0.008 (0 to 0.02) | 0.007 (0 to 0.02) | 0.002 (-0.01 to 0.015) | 0.002 (-0.003 to 0.01) |
| between | 44 | 0.001 (-0.003 to 0.008) | 0.001 (-0.001 to 0.006) | 0 (-0.01 to 0.01) | 0 (-0.002 to 0.004) |
| between | 11 | 0 (-0.004 to 0.004) | 0 (-0.001 to 0.002) | 0 (-0.005 to 0.005) | 0 (-0.002 to 0.002) |
| alike | 176 | -0.002 (-0.006 to 0.001) | 0 (-0.001 to 0.001) | -0.005 (-0.02 to 0.002) | -0.001 (-0.004 to 0.001) |
| alike | 44 | -0.001 (-0.004 to 0.001) | 0 (-0.001 to 0.001) | -0.003 (-0.015 to 0.002) | 0 (-0.003 to 0.001) |
| alike | 11 | -0.001 (-0.003 to 0.001) | 0 (-0.001 to 0.001) | -0.002 (-0.01 to 0.002) | 0 (-0.002 to 0.001) |

The reason: how much a class can bring grows with its part of the heritability, and with how surely its share can be read from the few members whose effect shows.
A share that was as likely to be 1 as 0 gives a small class many small effects that aren't there.

## Effects of another form

The traits above follow the very form that is learned here, so they show the best case. A second set of 16 traits doesn't (`share_quantitative`, heritability .05).
There a record has its own chance of an effect and its own variance, from what it changes: exons, conserved sequence, regulatory elements.
Nothing is said about SVs as such. Still, an SV has an effect with probability .068 on average, against .010 for the other records, and about 11 times the variance per allele if it has one.
SVs differ from each other in both, which a class's one share and one variance can't say. All 176 are the class.

Expected in r2: `own` - `together` .05 (.03 to .07), `either` - `together` and `leaning` - `together` the same, and `own` .03 (.01 to .06) below the best possible score.
If `own` - `together` is above .03 by more than two standard errors, the gain of a class doesn't hang on the form of the effects. Below .015 it does.

## Where the package is fitted too

16 traits of `sv_1` (heritability .05, seeds 0 to 15) are also fitted by the package, with and without a class of the SVs' own (`prior_sv_class` at 372fbf2d).
There SVs are like the other records, as in `alike` with 176 variants, so the same is expected: `own` - `together` -.002 (-.006 to .001), `either` - `together` 0 (-.001 to .001).

The 32 traits of `sv_10_often` (heritability .05, seeds 0 to 31) are fitted by the package as well. They are `apart` with 176 variants, and `own` is known to gain about .054 over `together` on the first 24.
So `leaning` - `together` is expected to be .055 (.04 to .07) there, and on `sv_1` 0 (-.002 to .001).

## Leaning by degrees

*Added after the first 12 seeds at heritability .005 were in, and before any at .05.* There `own` cost .012 to .024 in r2 where the class is like the others, more than expected.
`either` cost nothing, but had only half of what `own` gains at 176 variants that are `apart`. Between one prior and two there is nothing in it.

`leaning` has that: the class's log odds of an effect and its log variance are normal around the others', with a standard deviation of .1, .3, 1 or 3 that is learned as well.
The package's densities lean on a shared one in the same spirit, with a learned weight on the difference.
Because `leaning` was thought of with those results in view, it is judged on the fresh seeds 12 to 23, where all five run. Expected for `leaning` - `together`:

| Class | Its size | .05 | .005 |
|---|---|---|---|
| apart | 176 | 0.06 (0.04 to 0.08) | 0.07 (0.03 to 0.11) |
| apart | 44 | 0.03 (0.01 to 0.06) | 0.05 (0.01 to 0.1) |
| apart | 11 | 0.008 (-0.002 to 0.025) | 0.02 (0 to 0.05) |
| between | 176 | 0.008 (0 to 0.02) | 0.002 (-0.005 to 0.01) |
| between | 44 | 0.001 (-0.002 to 0.008) | -0.002 (-0.01 to 0.005) |
| between | 11 | 0 (-0.002 to 0.003) | -0.002 (-0.006 to 0.002) |
| alike | 176 | 0 (-0.002 to 0.001) | -0.003 (-0.01 to 0.001) |
| alike | 44 | 0 (-0.002 to 0.001) | -0.003 (-0.01 to 0.001) |
| alike | 11 | 0 (-0.002 to 0.001) | -0.003 (-0.01 to 0.001) |
| larger | 176 | 0.001 (-0.002 to 0.004) | -0.002 (-0.01 to 0.003) |
| larger | 44 | 0 (-0.002 to 0.002) | -0.003 (-0.01 to 0.001) |
| larger | 11 | 0 (-0.002 to 0.001) | -0.003 (-0.01 to 0.001) |

A fourth kind runs on the fresh seeds too. In `larger` the class has an effect as seldom as the others, 1%, but with 3 times the variance. Real SVs may well lie there, and it is where a wrong lean would show.
`own` - `together` is expected to be 0 at .05 and -.012 to -.018 at .005: too little to be told apart, so a prior of its own costs as much as for `alike`.

## Do the chains find everything?

*Added after all rows but one seed of the weak traits were in, and before any of this was run.* On the fresh seeds at .005 `leaning` cost nothing, but where SVs are `apart` with 176 variants
it had only .015 (.008) of the .091 (.024) that `own` gains. .07 was expected. Both chains of every fit had begun with the class like the others.
So they can agree because neither has left that place, and then the number says nothing about leaning.

Four chains of 6,000 sweeps, four times as long, now see the same traits: two begin with the class like the others and two with 30% of it having an effect.
`either` and `leaning` are run on the fresh seeds at .005 (`apart` with 176 and 44, `between` and `alike` with 176), and at .05 (`apart` with 176).

- Expected: the two ends agree within .005 in mean r2 in every cell, and `leaning` - `together` for `apart` with 176 at .005 stays at .015 (0 to .04). I'm not sure of it.
- **If the ends differ by more than .005 on average in a cell, or if the longer chains' mean differs from the first ones' by more than .005**, the first rows of that method at that heritability aren't used for any verdict.

## How it will be read

1. **`own` costs too much** where it is below `together` by more than .003 on average and by more than two standard errors.
2. **A class is large enough** from the smallest size at which `own` is above `together` by more than two standard errors in `apart`.
3. **`either`, or `leaning`, is the better default** if it is nowhere below `together` by more than .003 and has at least four fifths of what `own` brings at 176 variants that are `apart`.
4. Traits whose two chains differ by .005 or more in r2 stay in, and the table is given again without them.

## What it can't show

- Whether the package gets there. It learns a density for each class and not a share and a variance, and it decides between the two by a penalty's weight. Its fits belong beside this.
- Yes/no traits. They are only stood in for by the lower heritability.
- Classes that differ in another way than in the share and the size of their effects.

## How to run it

    uv run python -m benchmarks.prior_study.own_class --cohort COHORT --heritability 0.05 --seeds 12 --out rows.jsonl

and again with `--heritability 0.005`. Each is planned for four cores, 32 GB and half an hour.
