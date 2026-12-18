# Can all yes/no traits of a cohort share one Gram matrix, and how wide can a block be?

<!-- version -->
*Made with e7f6aada (2026-12-16). Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Yes, with the weights and the prior held. Blocks of 1,024 records with one unweighted correlation for all eight traits took 65 passes and ended at the
same solution as panels of 32 with each trait's own Gram, which took 66. Four rounds in a block halve the passes; the r2 in new people stays the
same (+.00003, standard error .003, over four orders of the records). Four blocks from far apart can step before the residual moves once for all of them: that costs at most a
tenth more passes, with few cases none, and never raised an objective.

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

## Can several blocks step before the residual moves?

On a card the arrays of people cross the memory after every block, which costs more than the products themselves. In `together.tsv` 1, 2, 4 or 8 blocks step from the same
residual, each with its own correlation, and it then moves once for all of them. The blocks lie as far apart on the 7 megabases as they can. Three random orders of the records
inside the blocks, eight traits each; where the true curvature is above the foreseen one, a trait's step is shortened to a length that can't raise its objective.

| Rounds | Blocks together | Passes to within .001, mean (slowest trait of each order) | Objective against one block: same / better / worse, mean | r2 in new people against one block (standard error) |
|---|---|---|---|---|
| 4 | 1 | 10.6 (14, 34, 15) | | |
| 4 | 2 | 10.0 (14, 32, 16) | 12 / 10 / 2, -4.9 | +.003 (.003) |
| 4 | 4 | 11.5 (17, 35, 14) | 5 / 14 / 5, -6.8 | +.006 (.003) |
| 4 | 8 | 12.7 (20, 29, 20) | 7 / 15 / 2, -6.8 | -.007 (.007) |
| 1 | 1 | 20.2 (82, 54, 48) | | |
| 1 | 4 | 22.0 (84, 63, 56) | 8 / 9 / 7, -3.4 | +.004 (.002) |

- **Four blocks together cost about a tenth more passes** and end in better solutions more often than in worse ones. No step of any run raised an objective.
- **Eight are too many for 20,000 people:** one order took 119 passes until everything stood still, against 39 with one block. What unrelated records correlate by chance grows
  with records over people, so 100,000 people should bear more; that isn't tested.
- **Diseases with few cases bear it as well** (`few.tsv`): 60,000 people, 1, .3 and .1 % cases, one round. Few people count there, between a sixth and less than a hundredth of all by their weights, so
  blocks far apart correlate more by chance. Four blocks still took fewer passes to within .001 than one, 13.1 against 15.9 (slowest trait 20 to 23 against 18 to 82), and no
  objective rose. Of 18 objectives 6 stayed the same, 8 were better and 4 worse, by 2.9 log units better in the mean. The r2 in new
  people fell from .0133 to .0123, nearly all of it in the traits with 1 and .3 % cases and mild covariates, where the solutions differ; these are three orders of the same people,
  so that says little. Expected before the run: up to a third more passes.
- Expected before the first run: as many passes within 10 % for two and four blocks, up to 20 % more for eight, and no systematic difference in the objective. The last was wrong.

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

One round a block is what the fits use, although four halve the passes here: in a later run with 60,000 people and twelve traits, one round ended in the solutions of
the traits' own Grams and four rounds in others, better and worse. Whole fits, in which prior and weights move, haven't been compared. Nothing here ran on a card. 20,000 records are one stretch of a chromosome, and the effects are strong.

## The command

    git fetch origin tag experiment/wide_blocks/19378293 && git checkout experiment/wide_blocks/19378293
    uv run --with msprime==1.4.5 python -m benchmarks.wide_blocks WORK > passes.tsv
    git fetch origin tag experiment/wide_blocks/e7f6aada && git checkout experiment/wide_blocks/e7f6aada
    uv run --with msprime==1.4.5 python -m benchmarks.wide_blocks WORK --orders 8 > orders.tsv

    git fetch origin tag experiment/wide_blocks/31916431 && git checkout experiment/wide_blocks/31916431
    uv run --with msprime==1.4.5 python -m benchmarks.wide_blocks WORK --orders 3 --together > together.tsv
    uv run --with msprime==1.4.5 python -m benchmarks.wide_blocks WORK --orders 3 --few > few.tsv

The first two: 27 minutes each on 3 cores of an AMD EPYC 7763, with at most 32 GB; both stop where the time ends and keep the rows they have. The others took
20 minutes on 8 cores of an EPYC 7702 and 11 on 8 of a 7763.
