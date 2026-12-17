# Can all yes/no traits of a cohort share one Gram matrix, and how wide can a block be?

**Answer.** Yes, with the weights and the prior held. Blocks of 1,024 records with one unweighted correlation for all eight traits took 65 passes and ended at the
same solution as panels of 32 with each trait's own Gram, which took 66. Four rounds in a block halve the passes; the r2 in new people stays the
same (+.00003, standard error .003, over four orders of the records).

## The question

A mean-field fit of a yes/no trait weighs the people by its own case probabilities, so each trait has its own X'WX, and it changes whenever the weights move. For 128
traits those matrices are most of what a pass costs beside the products with the genotypes. A block's update starts from exact products, though, and the residual then moves by
the true genotypes: the Gram has no part where every step is zero. Can it be one for all traits, the genotypes' correlation, scaled by each trait's exact x'Wx?

## What is compared

20,000 people of three ancestries, 1,000 new people, 20,000 simulated records on 7 megabases, 200 of them causal. Eight traits: 50, 10, 2 and .5 % cases, each with covariates
that explain little of it and with covariates so strong that the weights follow ancestry and age. Weights, noise and prior are held, so this is a fit's inner problem and not a
whole fit.

| Column | Meaning |
|---|---|
| `block`, `gram` | the records of a block; `own` = each trait's X'WX, `common` = one correlation for all |
| `rounds`, `beside` | the rounds in a block before the residual moves; how many of its records step at once |
| `passes` | passes over the genotypes until all eight traits stand still |
| `objective` | the negative ELBO at the end; lower is better |
| `passes_to_0.001` | passes until the trait's objective is within .001 of its end |
| `apart_from_reference` | the scores' distance from the reference's, in the scores' own size; the reference is the first method that ran |
| `rises` | blocks that made the objective worse |
| `largest_curvature_ratio` | the true curvature of a block's step over the one the Gram foresaw; above 2 a step can make things worse |

`passes.tsv` has one order of the records, `orders.tsv` five random ones for one round and four for four rounds. The second run was planned with eight orders and ended at its
time limit.

## What came out

- **No block ever made an objective worse.** The largest curvature ratio was 1.66.
- **One round, one after the other: the same solution** as the package's panels, to 2e-6 of the scores. In panels of 32 the common Gram led one trait of eight to another
  solution, 2.6 log units better.
- **Four rounds are systematically better, not only faster.** Over 32 pairs the objective was the same 17 times, better 14 times and worse once, by 3.7 log units on
  average (standard error .3 over the orders). The slowest trait needed 18 to 33 passes to within .001 instead of 48 to 133. The expectation before the run was: no
  systematic difference.
- **Eight records at once** save passes, too, but the objective goes both ways, from 27 log units better to 20 worse, and r2 fell by .010 (.006).
- **The order of the records alone moves r2 a lot:** with 10 % cases and strong covariates from .10 to .26, with 2 % cases from .16 to .28, and in both a
  better objective didn't mean a better r2. A single solution is one draw, which is why a fit averages over several.

## What this does not show

Whole fits, in which prior and weights move, haven't been compared. Nothing here ran on a card. 20,000 records are one stretch of a chromosome, and the effects are strong.

## The command

    git fetch origin tag experiment/wide_blocks/19378293 && git checkout experiment/wide_blocks/19378293
    uv run --with msprime==1.4.5 python -m benchmarks.wide_blocks WORK > passes.tsv
    git fetch origin tag experiment/wide_blocks/e7f6aada && git checkout experiment/wide_blocks/e7f6aada
    uv run --with msprime==1.4.5 python -m benchmarks.wide_blocks WORK --orders 8 > orders.tsv

27 minutes each on 3 cores of an AMD EPYC 7763, with at most 32 GB; both stop where the time ends and keep the rows they have.
