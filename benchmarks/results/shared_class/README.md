# What can the traits of one cohort tell each other about a class of variants?

*A trial on one draw (draw 0) showed a fault in the first version, see "What the trial showed". Everything from "What is compared" on was then written anew, before any other
draw. The page as it stood before the trial is at 4d134c08.*

**Answer.** Not known yet.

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

**Data:** the set `wide` of `benchmarks/prior_study`, 10,000 people in training and 20,001 held out, heritability .005. A draw is one class with its 60 traits, in every world and size; there are four.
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

    python -m benchmarks.prior_study.shared_class --cohort COHORT --heritabilities 0.005 --sizes 44 176 --cohorts 1 2 3 4 --out traits.tsv
    python -m benchmarks.prior_study.shared_class --cohort COHORT --heritabilities 0.005 --sizes 176 --worlds wider --cohorts 1 2 3 4 --out traits.tsv

Draw 0 is the trial. It is in no number of the answer. The run stops itself after 1.9 hours on 16 processors, with 44 SVs last. If that is too short, the last draws with 44 SVs are missing, and
what is there is whole.
