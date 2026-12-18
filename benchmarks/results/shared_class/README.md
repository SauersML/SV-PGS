# What can the traits of one cohort tell each other about a class of variants?

*Everything below was written before any trait of this comparison was drawn. Known before is `../own_class`: with 176 structural variants (SVs) that clearly
differ, a prior of their own gains .091 in r2 at heritability .005. A trait that decides by itself how far to lean on its other records gets .015 of it.*

**Answer.** Not known yet.

## What is compared

60 traits of the same people, whose effects are drawn independently. A class of 11, 44 or 176 SVs, the same for all 60, among 10,000 records. In three worlds:

- `same`: in every trait a tenth of the class has an effect, with 10 times the variance. Of the other records 1% have one. This is `apart` in `../own_class`.
- `half`: so in every second trait. In the others the class is like all other records.
- `none`: in all traits the class is like the other records.

A trait's class has a distance from its other records, in the log odds of an effect and in the log variance of one. Exact posteriors see the same data and differ in what they know of it:

| | The class's distance |
|---|---|
| `together` | 0: one prior for all records of a trait |
| `own` | learned by every trait alone, any share and any variance as likely before |
| `of_1`, `of_5`, `of_15`, `of_60` | learned by so many traits together: normal around a middle, and the middle around 0, both standard deviations learned (.1, .3, 1 or 3) |
| `odd_15`, `odd_60` | the same, but a trait may be odd: its distance is then normal around 0 with standard deviation 1. The share of odd traits is learned |
| `given` | the true one. No sharing can bring more |
| `best` | the true one, and the rest of the true prior too |

A trait keeps its own share, variance and distance; only the middle and the spread are common. Each trait is in one group of every size, so all sizes are compared on the same
traits. `of_1` is a trait that leans alone.

**Data:** the set `wide` of `benchmarks/prior_study`, 10,000 people in training and 20,001 held out, heritability .005 and .05. A draw is one class with its 60 traits, in every world and size.

## The bar

15 traits decide, and each setting counts for itself.

1. **It works** if in `same` at .005 with 176 SVs `of_15` has at least half of what `given` gains over `together`, and more than `of_1` by over two standard errors.
2. **It does no harm** if `of_15` is nowhere more than .002 below `together` in `none`, nor in those traits of `half` whose class is like the other records;
   and if in `half`, over all traits, it is nowhere more than .002 below `of_1`. A loss counts if it is larger than that by its standard error.
3. **Odd traits earn their place** if in `half` at .005 with 176 SVs, over the traits that differ, `odd_15` is above `of_15` by more than two standard errors, and rule 2 holds for it too.
4. Chains begin with the class like the others and far from it. Where their means differ by more than .005 for a way, that number isn't used.

## What is expected

What `given` gains over `together`, and which part of it comes back:

| World, heritability | SVs | `given`, in r2 | `of_1` | `of_5` | `of_15` | `of_60` |
|---|---|---|---|---|---|---|
| `same`, .005 | 176 | .10 (.06 to .13) | .15 | .6 | .85 (.6 to 1) | .95 |
| `same`, .005 | 44 | .035 (.01 to .06) | .1 | .4 | .7 (.4 to 1) | .9 |
| `same`, .005 | 11 | .02 (0 to .04) | .1 | .25 | .5 (.1 to .9) | .8 |
| `same`, .05 | 176 | .055 (.04 to .07) | .97 | .99 | 1 (.97 to 1.02) | 1 |
| `same`, .05 | 44 | .015 (.005 to .03) | .7 | .85 | .9 (.7 to 1.05) | .95 |
| `same`, .05 | 11 | .006 (0 to .015) | .5 | .7 | .85 (.5 to 1.1) | .95 |
| `half`, .005, traits that differ | 176 | .10 (.06 to .13) | .15 | .35 | .45 (.25 to .7) | .5 |

- **Harm:** `of_15` - `together` is -.0003 (-.001 to .0005) in `none`, and -.001 (-.003 to 0) at .005 in the traits of `half` whose class is like the others, with 176 SVs.
- **The reason:** each weak trait has a little evidence about the class, and it adds up over the traits. Where they truly differ, the learned spread stays wide.
  A trait then has to tell by itself on which side it is, and what it gains is that a large distance is no longer a surprise.
- **What I'm least sure of:** `half`. Its traits lie at two points, which a normal spread describes badly.
- **Odd traits:** in `half` at .005 with 176 SVs the traits that differ get .5 (.3 to .75) of what `given` gains with `odd_15`, only a little more than with `of_15`, so rule 3 fails.
  Another forecast, by whoever proposed the form, is .6. In `same` and `none` the two are within .001 of each other.

## Yes/no traits with 1% cases

*Also written before the first of them was drawn.*

The same 60 traits as liabilities, whose highest 1% are the cases, in 99,999 people (1,000 cases), at heritability .005 of the liability. Each case and control goes in as
the null model sees them: the likelihood to second order around no effects. All traits then share one table of products, and the same chains run.

- **Is that likelihood good enough?** `shared_class_likelihood` samples the same traits under the whole true prior with the yes/no likelihood itself. If the mean difference in r2 over
  the traits is beyond .005, the numbers here count for the second-order likelihood only. I expect the second order to be .002 (0 to .005) below, from rare records with few cases among their carriers.
- **The bar** is the one above, with the same limits.
- **What is expected.** At 1% cases a person tells .072 of what a measured liability would. So 99,999 people at .005 know what 7,200 know of a measured trait, a little less than
  the 10,000 above. With 176 SVs in `same`, `given` gains .08 (.04 to .11), and `of_1`, `of_5`, `of_15`, `of_60` get .1, .5, .8 (.5 to 1) and .93 of it. In `half` the traits that differ
  get .4 (.2 to .65) with `of_15`. Harm as for measured traits.
- **Should a measured trait of the same people join them?** It knows its class about as well as one at .05 above does. `beside_apart` is fifteen diseases and a measured trait whose class
  differs, `beside_alike` the same with one whose class doesn't. It should join if in `same` with 176 SVs the first gains more over `of_15` than the second loses, and if in `none`
  the first is nowhere more than .002 below `together`. I expect .88 of `given`'s gain with the first and .7 with the second, so a close call, and -.001 in `none`.

## What it can't show

- What traits gain that share their acting variants. Here only the prior is common, so `../shared_effects` is another question.
- What a package gets there with a learned density or with many annotations at a time. This is one class, and the form of the prior is right except in `half`.
- Correlated noise between traits, as of traits measured in the same blood sample. Here it is independent.
- Yes/no traits with strong single effects or few people. There the second order fails, and it is checked only where it is used.

## How to run it

    python -m benchmarks.prior_study.shared_class --cohort COHORT --heritabilities 0.005 0.05 --cohorts 1 2 3 4 --out traits.tsv
    python -m benchmarks.prior_study.shared_class --cohort COHORT --cases 0.01 --people 99999 --heritabilities 0.005 --cohorts 1 2 3 4 --out traits.tsv
    python -m benchmarks.prior_study.shared_class_likelihood --cohort COHORT --cases 0.01 --people 99999 --heritability 0.005 --out likelihood.tsv

Draw 0 is the trial of the program. It is in no number here.
