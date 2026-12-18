# What can the traits of one cohort tell each other about a class of variants?

<!-- version -->
*Made with 6c422876 (2026-12-18), the newest of 3 versions here.*
<!-- /version -->

*A trial on one draw (draw 0) showed a fault in the first version, see "What the trial showed". Everything from "What is compared" on was then written anew, before any other
draw. The page as it stood before the trial is at 4d134c08.*

**Answer.** Much, if the class differs in all of them: with 176 structural variants at heritability .005, fifteen traits together get .95 (standard error .05) of the r2 that knowing each trait's
distance gains, and a trait that leans alone gets .59 (.05). Whether joining costs something where the class is like all other records stays open: r2 changes there by -.003 (.003), and .002 is the
limit. How much traits differ in what the class does (.5 in the log of its enrichment) is assumed.

## What was found

At heritability .005 with 176 SVs, in r2 over `together`, one prior for all records of a trait. Errors are over blocks of 15 traits, from one or two draws of the class; those of `of_60` are a little too small.
`summary.tsv` has every comparison.

| | `same`: the class differs in all traits | `half`: the traits where it differs | `half`: the traits where it doesn't | `none`: it differs in no trait |
|---|---|---|---|---|
| Draws, traits | 2, 120 | 2, 60 | 2, 60 | 1, 60 |
| `best` | +.088 (.006) | +.102 (.011) | +.017 (.004) | +.010 (.003) |
| `given` | +.071 (.007) | +.088 (.012) | 0 | 0 |
| `own` | +.049 (.005) | +.060 (.010) | +.002 (.003) | -.002 (.002) |
| `of_1` | +.042 (.004) | *+.050 (.007)* | +.002 (.003) | .000 (.002) |
| `of_5` | *+.052 (.006)* | *+.042 (.010)* | .000 (.002) | .000 (.001) |
| `of_15` | +.067 (.005) | *+.052 (.010)* | *-.004 (.004)* | -.003 (.003) |
| `of_60` | +.069 (.006) | +.066 (.010) | -.007 (.005) | .000 (.002) |
| `odd_15` | +.064 (.006) | *+.051 (.009)* | -.002 (.002) | -.001 (.001) |

*Slanted:* the chains from the two beginnings differ by more than .005 on average, so by rule 4 the number isn't used.

By the rules below:

1. **It works: yes.** `of_15` has .95 (.05) of `given`'s gain, 1.00 in one draw and .91 in the other, and is .026 (.004) above `of_1`.
2. **It does no harm: open.** In `none` -.003 (.003), and in `half` over all traits -.002 (.003) below `of_1`. Neither is a loss that counts by the rule, and neither rules out one of .008. The third number,
   for the traits of `half` whose class is like the others, falls to rule 4.
3. **Odd traits: can't be judged.** `odd_15` less `of_15` is -.001 (.003) in the traits that differ, but both numbers fall to rule 4.
5. **How much hangs on the assumed difference between traits: not known.** `wider` and the 44 SVs weren't reached.

**The run was stopped by its time limit** after five of 28 settings, because a setting took 23 minutes on 16 processors and not the 4 that were expected. The settings that are here are whole, and which ones
they are was fixed by their order. No second run: to see a loss of .002 at two standard errors takes about eight times as many traits as `none` has here, and `half` needs longer chains besides.

**Where the expectations were wrong:** learning alone gets more than expected (.47 of `best`'s gain instead of .3), so do fifteen traits (.76 instead of .6, at the upper end of the range), and `best` gains
half as much in `none` (.010 instead of .02).

## What hangs on it

One weak trait can't tell how a class of variants differs. If fifteen traits of a cohort bring back at least half of what knowing it gains, and nobody else is harmed, sharing between traits is the
remedy, and a way of joining that gains clearly less than this loses it itself. If they don't, the evidence has to come from more of the genome or from outside.

## What is compared

60 traits of the same people, whose effects are drawn independently. In each trait .18 to 5.6% of the ordinary records have an effect, evenly in the logarithm, so traits
differ in it as much as 44 real ones do (Zeng et al. 2021). A class of 44 or 176 structural variants (SVs), the same for all 60, lies among 10,000 records. In four worlds:

- `same`: in every trait the class differs, in each by a distance of its own. In the middle a tenth of the class has an effect where 1% of the other records have one, with 10 times the
  variance. Around that the traits have a standard deviation of .4 in the log odds and .3 in the log variance, drawn independently: .5 in the log of the class's enrichment.
- `wider`: the same with .8 and .6, which is 1 in the log of the enrichment, only for 176 SVs. **How much traits differ in what SVs do is assumed in both worlds, chosen by hand.**
  Nobody has measured it. This one shows how much hangs on it.
- `half`: as `same` in every second trait. In the others the class is like all other records.
- `none`: in all traits the class is like the other records.

A trait's class has a distance from its other records, in the log odds of an effect and in the log variance of one. Exact posteriors see the same data and differ in what they know of it:

| | The class's distance | The trait's share of other records with an effect |
|---|---|---|
| `together` | 0: one prior for all records of a trait | learned alone |
| `own` | learned alone, normal around 0 with standard deviation 3 | learned alone |
| `of_1`, `of_5`, `of_15`, `of_60` | learned by so many traits together: normal around a middle, and the middle around 0, both standard deviations learned (.1, .3, 1 or 3) | learned alone |
| `odd_15` | the same, but a trait may be odd: its distance is then normal around 0 with standard deviation 1. The share of odd traits is learned | learned alone |
| `given` | the true one | learned alone |
| `best` | the true one | the true one, and the true variance. Nothing can bring more |

How large its effects are every trait learns alone, with a log variance that is normal around that of an effect ten times the noise, standard deviation 3. That and the prior of
the share are the package's (`effect_law.PRIOR_SPREAD`). `of_1` is a trait that leans alone.

**Data:** the set `wide` of `benchmarks/prior_study`, 10,000 people in training and 20,001 held out, heritability .005. A draw is one class with its 60 traits, in every world and size; four were planned.
The trial had .05 and 11 SVs as well. At .05 a trait alone had .88 of what the true distance gains, and with 11 SVs even the true distance gained only .002 (.002), so nothing hangs on them.

## The bar

15 traits decide, and each setting counts for itself. Rules 1 to 4 are the old ones.

1. **It works** if in `same` at .005 with 176 SVs `of_15` has at least half of what `given` gains over `together`, and more than `of_1` by over two standard errors.
2. **It does no harm** if `of_15` is nowhere more than .002 below `together` in `none`, nor in those traits of `half` whose class is like the other records;
   and if in `half`, over all traits, it is nowhere more than .002 below `of_1`. A loss counts if it is larger than that by its standard error.
3. **Odd traits earn their place** if in `half` at .005 with 176 SVs, over the traits that differ, `odd_15` is above `of_15` by more than two standard errors, and rule 2 holds for it too.
4. Chains begin at two ends. Where their means differ by more than .005 for a way, that number isn't used.
5. If rule 1 holds in `same` and not in `wider`, the answer is that it hangs on how much traits differ, and somebody has to measure that first.

## What is expected

What `best` gains over `together`, and which part of it comes back:

| World, heritability | SVs | `best`, in r2 | `given` | `of_1` | `of_5` | `of_15` | `of_60` |
|---|---|---|---|---|---|---|---|
| `same`, .005 | 176 | .09 (.05 to .13) | .8 | .3 | .5 | .6 (.35 to .8) | .65 |
| `same`, .005 | 44 | .04 (.02 to .07) | .6 | .1 | .25 | .35 (.1 to .6) | .45 |
| `wider`, .005 | 176 | .09 (.05 to .13) | .8 | .3 | .45 | .55 (.3 to .8) | .6 |
| `none`, .005 | 44, 176 | .02 (.01 to .035) | 0 | 0 | 0 | 0 (-.05 to .05) | 0 |

- **`half`** at .005 with 176 SVs: the traits that differ get .5 (.25 to .7) of `best`'s gain with `of_15`, and `odd_15` is within .005 of it, so rule 3 fails. The others lose .001 (0 to .003).
- **The reason:** each weak trait has a little evidence about the class and about its own share, and it adds up over the traits. What stays is what truly differs between them.

## What the trial showed

One draw, 60 traits at .005 with 176 SVs, in `same`, under the first version's prior:

| | gain in r2 over `together` |
|---|---|
| `of_1` | .032 (.007) |
| `given` | .046 (.009) |
| `of_15` | .066 (.011) |
| `of_60` | .079 (.011) |
| `best` | .100 (.013) |

- **`given` was no ceiling.** Traits that learned together were better than those that knew the distance.
- **The reason is a fault in the first version's prior,** which came from `../own_class`. It held the variance of an ordinary effect for as likely as two effects of ten times the noise make it.
  At .005 the true one is 20 to 55 times smaller, which that prior gives a chance below 1e-8. A trait then believed in too few and too large effects, and the traits together found a distance
  that made up for a part of it. Now that prior is wide, as the package's.
- **Traits had the same share of acting records,** so sharing it would have looked too good. Now they differ.
- **Single chains hung:** from the two ends r2 differed by up to .07 in a trait. A step was added that moves the effects and their variance together.
- **Yes/no traits have to wait.** They went in with their likelihood to second order around no effects, which lets all traits share one table of products. Beside chains with the likelihood itself
  (three traits, 1% cases, 99,999 people, true prior) r2 was .311, .425 and .016 against .310, .470 and .020. The mean difference is .016, where .005 was the limit. So that part is gone from the
  program, and comes back when every step is accepted by the people's own likelihood.

**A second trial** on the same draw, with the prior repaired and still with equal distances. Again 60 traits with 176 SVs in `same`:

| | .005: gain in r2 over `together` | of `best`'s | two ends differ by | .05: of `best`'s |
|---|---|---|---|---|
| `of_1` | .026 (.005) | .26 | -.001 (.003) | .81 |
| `of_15` | .076 (.010) | .77 | .004 (.003) | .91 |
| `given` | .083 (.011) | .84 | .004 (.005) | not run |
| `best` | .099 (.013) | 1 | .000 (.000) | 1 |

- `given` now is above every way to learn, as it should be.
- **Two ways left the study here:** traits that also share how many of their other records have an effect, by 15 and by 60. By 15 the two ends differed by .022 (.006) at .005, so that number says nothing.
  With them a rule went that was only about them. The expectations above are those from before this trial.

## What it can't show

- What traits gain that share their acting variants. Here only the prior is common, so `../shared_effects` is another question.
- What a package gets there with a learned density or with many annotations at a time. This is one class, and the form of the prior is right except in `half`.
- What traits gain that also share their share of acting records. Here each learns it alone.
- Correlated noise between traits, as of traits measured in the same blood sample. Here it is independent.
- Yes/no traits.

## How to run it

The scripts have left main with their answer. Commit 6c422876ff36a7644523bb512068af102f2066d8 has them.

    python -m benchmarks.prior_study.shared_class --cohort COHORT --heritabilities 0.005 --sizes 44 176 --cohorts 1 2 3 4 --out traits.tsv
    python -m benchmarks.prior_study.shared_class --cohort COHORT --heritabilities 0.005 --sizes 176 --worlds wider --cohorts 1 2 3 4 --out traits.tsv

Draw 0 is the trial. It is in no number of the answer. The rows here are the first command with `--sizes 176`, stopped after 1.9 hours on 16 processors with 48 GB asked for, at commit cd5d69a1.
There `python -m benchmarks.summarize shared_class` makes `summary.tsv` from `traits.tsv`.
