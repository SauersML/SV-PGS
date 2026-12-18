# What can the traits of one cohort tell each other about a class of variants?

*A trial on one draw (draw 0) showed a fault in the first version, see "What the trial showed". Everything from "What is compared" on was then written anew, before any other
draw. The page as it stood before the trial is at 4d134c08.*

**Answer.** Not known yet.

## What is compared

60 traits of the same people, whose effects are drawn independently. In each trait .18 to 5.6% of the ordinary records have an effect, evenly in the logarithm, so traits
differ in it as much as 44 real ones do (Zeng et al. 2021). A class of 11, 44 or 176 structural variants (SVs), the same for all 60, lies among 10,000 records. In three worlds:

- `same`: in every trait the class differs. Where 1% of the other records have an effect, a tenth of the class has one, with 10 times the variance.
- `half`: so in every second trait. In the others the class is like all other records.
- `none`: in all traits the class is like the other records.

A trait's class has a distance from its other records, in the log odds of an effect and in the log variance of one. Exact posteriors see the same data and differ in what they know of it:

| | The class's distance | The trait's share of other records with an effect |
|---|---|---|
| `together` | 0: one prior for all records of a trait | learned alone |
| `own` | learned alone, normal around 0 with standard deviation 3 | learned alone |
| `of_1`, `of_5`, `of_15`, `of_60` | learned by so many traits together: normal around a middle, and the middle around 0, both standard deviations learned (.1, .3, 1 or 3) | learned alone |
| `odd_15` | the same, but a trait may be odd: its distance is then normal around 0 with standard deviation 1. The share of odd traits is learned | learned alone |
| `all_15`, `all_60` | as `of_15`, `of_60` | learned together, in the same form |
| `given` | the true one | learned alone |
| `best` | the true one | the true one, and the true variance. Nothing can bring more |

How large its effects are every trait learns alone, with a log variance that is normal around that of an effect ten times the noise, standard deviation 3. That and the prior of
the share are the package's (`effect_law.PRIOR_SPREAD`). `all_15` shares what `benchmarks/averages/join_laws.py` shares. `of_1` is a trait that leans alone.

**Data:** the set `wide` of `benchmarks/prior_study`, 10,000 people in training and 20,001 held out, heritability .005 and .05. A draw is one class with its 60 traits, in every world and size.

## The bar

15 traits decide, and each setting counts for itself. Rules 1 to 4 are the old ones.

1. **It works** if in `same` at .005 with 176 SVs `of_15` has at least half of what `given` gains over `together`, and more than `of_1` by over two standard errors.
2. **It does no harm** if `of_15` is nowhere more than .002 below `together` in `none`, nor in those traits of `half` whose class is like the other records;
   and if in `half`, over all traits, it is nowhere more than .002 below `of_1`. A loss counts if it is larger than that by its standard error.
3. **Odd traits earn their place** if in `half` at .005 with 176 SVs, over the traits that differ, `odd_15` is above `of_15` by more than two standard errors, and rule 2 holds for it too.
4. Chains begin at two ends. Where their means differ by more than .005 for a way, that number isn't used.
5. **Sharing the share of acting records earns its place** if at .005 `all_15` is above `of_15` by more than two standard errors in `none` and in `same`, over all sizes, and nowhere below it by more than .002.

## What is expected

What `best` gains over `together`, and which part of it comes back:

| World, heritability | SVs | `best`, in r2 | `given` | `of_1` | `of_5` | `of_15` | `of_60` | `all_15` | `all_60` |
|---|---|---|---|---|---|---|---|---|---|
| `same`, .005 | 176 | .09 (.05 to .13) | .8 | .3 | .5 | .65 (.4 to .85) | .7 | .7 (.45 to .9) | .8 |
| `same`, .005 | 44 | .04 (.02 to .07) | .6 | .1 | .25 | .4 (.15 to .65) | .5 | .5 (.2 to .75) | .6 |
| `same`, .005 | 11 | .025 (.01 to .04) | .3 | 0 | .05 | .1 (-.1 to .3) | .2 | .25 (0 to .5) | .4 |
| `none`, .005 | all | .02 (.01 to .035) | 0 | 0 | 0 | 0 (-.05 to .05) | 0 | .2 (0 to .4) | .3 |
| `same`, .05 | 176 | .055 (.04 to .07) | .97 | .9 | .95 | .96 (.9 to 1) | .97 | .97 (.9 to 1) | .98 |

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

## What it can't show

- What traits gain that share their acting variants. Here only the prior is common, so `../shared_effects` is another question.
- What a package gets there with a learned density or with many annotations at a time. This is one class, and the form of the prior is right except in `half`.
- Traits whose classes differ by unequal distances. In `same` every trait has exactly the same one, which is the kindest case for traits that learn together. `half` is the other
  end. Nothing between them is measured.
- Traits that are odd in their share of acting records. `odd_15` lets a trait be odd in the class's distance only.
- Correlated noise between traits, as of traits measured in the same blood sample. Here it is independent.
- Yes/no traits.

## How to run it

    python -m benchmarks.prior_study.shared_class --cohort COHORT --heritabilities 0.005 0.05 --cohorts 1 2 3 4 --out traits.tsv

Draw 0 is the trial. It is in no number of the answer.
