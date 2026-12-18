# How many structural variants does it take before a prior of their own pays?

<!-- version -->
*Made with e976bc07 (2026-12-16), the newest of 3 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*Everything from "What is compared" to "How it will be read" was written before the fits that it speaks of. Known before: on 16 traits with 176 SVs that differ as in the row `apart`, at
heritability .05, exact learning with a share and a variance for the SVs of their own came .061 closer to the best possible r2 than with one for all.*

**Answer.** In exact sampling at heritability .05, from about 44 SVs on if they clearly differ from the other records (a tenth has an effect, with ten times the
variance): r2 rises by .012 (standard error .003) with 44 SVs and by .052 (.010) with 176, and costs about .002 where they don't differ. A class that leans on the others
costs nothing measurable there and keeps .98 of the gain. For heritability .005 there is no answer: all ways there had a prior that rules out the true size of an effect.

**The fault at .005,** found on 18 December: every learned prior here holds the variance of an effect for as likely as two effects of ten times the noise make it. At .005 the true variance
of an ordinary effect is 20 to 55 times smaller, which that prior gives a chance below 1e-8. So the columns for .005 below compare ways that are all wrong about the effects' size, and rules 1 to 3
say nothing there. At .05 it is 2 to 6 times smaller, with a chance of .14 (`alike`) to .004 (`apart`, 176 SVs); how much that matters there isn't measured. `../shared_class` repeats
`together`, `own` and leaning alone (`of_1`) at both heritabilities with a wide prior.

## What was found

Differences in r2 from `together`, one prior for all records, on 12 fresh traits a cell (seeds 12 to 23), with their standard errors. 0 is below .0005. `verdict.tsv` has every digit.

| Class | Its size | `own`, .05 | `either`, .05 | `leaning`, .05 | `own`, .005 | `either`, .005 | `leaning`, .005 |
|---|---|---|---|---|---|---|---|
| apart | 176 | +.052 (.010) | +.051 (.010) | +.051 (.011) | +.091 (.024) | +.035 (.013) | +.015 (.008) |
| apart | 44 | +.012 (.003) | +.008 (.003) | +.009 (.004) | +.003 (.005) | +.006 (.003) | +.002 (.002) |
| apart | 11 | +.004 (.002) | +.003 (.002) | +.003 (.002) | +.008 (.012) | +.013 (.011) | +.003 (.003) |
| between | 176 | +.007 (.002) | +.005 (.002) | +.005 (.002) | +.010 (.010) | +.002 (.001) | +.002 (.001) |
| between | 44 | +.001 (.001) | 0 (.001) | 0 (.001) | -.013 (.004) | 0 (0) | -.001 (.001) |
| between | 11 | -.001 (.001) | 0 (.001) | +.001 (.001) | -.014 (.005) | -.003 (.002) | 0 (0) |
| larger | 176 | 0 (.002) | +.001 (.001) | 0 (0) | -.007 (.007) | -.001 (.001) | 0 (0) |
| larger | 44 | -.001 (.001) | 0 (0) | 0 (0) | -.014 (.005) | 0 (.001) | 0 (.001) |
| larger | 11 | -.002 (.001) | 0 (.001) | +.001 (0) | -.017 (.006) | -.003 (.003) | +.001 (0) |
| alike | 176 | -.002 (.002) | 0 (0) | 0 (0) | -.008 (.006) | -.001 (.002) | 0 (.001) |
| alike | 44 | -.002 (.001) | 0 (.001) | 0 (0) | -.013 (.005) | 0 (.001) | +.001 (.001) |
| alike | 11 | -.002 (.001) | 0 (0) | 0 (0) | -.016 (.006) | -.003 (.002) | 0 (.001) |

By the rules below:

1. **`own` costs too much** at .005 with 11 and 44 SVs, in `alike`, `larger` and `between`. Nowhere at .05.
2. **A class is large enough** from 44 SVs on at .05, and with 176 at .005.
3. **At .05 `either` and `leaning` are both the better default:** they keep .97 and .98 of the gain and cost at most .0005.
   **At .005 neither is.** They keep .38 and .16 of it, where four fifths were asked for.
4. Without the traits whose chains differ, `between` with 11 SVs leaves the first list. All other verdicts stay.

**The chains found everything.** Those that begin with the class like the others and those that begin far from it agree: their means differ by at most .003 in the ten cells.
Four times as many sweeps change no mean by more than .002. So the lean's small gain at .005 comes from the prior and the data, not from chains that got stuck.

### On traits from elsewhere, heritability .05, 176 SVs

| Traits | Seeds | `own` | `either` | `leaning` |
|---|---|---|---|---|
| `sv_10_often` | 32 | +.050 (.005) | +.049 (.005) | +.050 (.005) |
| `share_quantitative` | 16 | +.028 (.006) | +.028 (.006) | +.028 (.006) |
| `sv_1` | 16 | -.003 (.001) | 0 (0) | 0 (0) |

`share_quantitative`, where effects have another form, stays undecided by its rule: the gain is neither above .03 by two standard errors nor below .015. The best score
is still .054 (.008) higher than `own` there. `../function_annotations` has the same 16 traits under given priors, which splits that:

- **Learning the shares and variances costs .004 (.002).** That is `own` against the true average share and variance of each class.
- **One share and one variance a class cost .050 (.008),** because SVs differ from each other. Three SVs, the same in all 16 traits, hold 91% of the expected variance of the SVs, so this number is mostly about those three.

### Which expectations were wrong

Of 73 ranges written down before, 59 hold the mean of the table's traits. The 14 others:

- **At .005 a prior of its own does more, both ways.** With 176 `apart` it gains .091, not 0 to .06. It costs more than its range with 11 `alike` and with 11 and 44 `between`.
  `either` lies just below its range with 11 `alike` and `between`, and above it with 11 `apart`.
- **At .005 the lean gains far less** with 176 `apart` (.015, not .03 to .11) and with 44 (.002, not .01 to .1).
- **At .05** `either` and `leaning` gain slightly less than .01 with 44 `apart`.
- **On `share_quantitative`** all three gain .028, just below .03 to .07.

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

`leaning` was added later, see "Leaning by degrees".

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

16 traits of `sv_1` (heritability .05, seeds 0 to 15) are also fitted by the package, with and without a class of the SVs' own (`prior_sv_class` at 6337da87).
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

- Whether the package gets there. When this was run it learned a density for each class and not a share and a variance, and decided between the two by a penalty's weight.
  Since then it samples measured traits, and none of its fits are here.
- What a real trait would gain. The heritability of .05 in one region is far more than a real trait has there, and .005 is still more than most.
- Yes/no traits. They are only stood in for by the lower heritability.
- Classes that differ in another way than in the share and the size of their effects.

## How to run it

The experiment is finished, and its two scripts have left main. They are at `e4737871`, where the tables here were made again from `fits.tsv` without a change; the fits themselves are from
the older commits that `fits.tsv` names.

    git checkout e4737871
    uv run python -m benchmarks.prior_study.own_class --cohort COHORT --heritability 0.05 --seeds 12 --out rows.jsonl

and again with `--heritability 0.005`, and both with `--first-seed 12`. The rows of `leaning_long` and `either_long` are

    uv run python -m benchmarks.prior_study.own_class --cohort COHORT --heritability 0.005 --first-seed 12 --seeds 12 --kinds apart between alike --sizes 176 \
        --methods leaning either --chains 4 --sweeps 6000 --out long.jsonl

with the other cells named above. Traits that exist already come in with `--traits FOLDER...`: `sv_10_often` and `sv_1` are drawn by
`benchmarks.prior_study.traits`, `share_quantitative` by the script that `../function_annotations` names.

Each run took less than half an hour on four cores with 32 GB. A fit takes 4 to 10 seconds of one core for two chains, and 30 to 50 for the four long ones.
`uv run python -m benchmarks.summarize own_class` makes `summary.tsv`, over all seeds, and `verdict.tsv`, over the fresh ones.
