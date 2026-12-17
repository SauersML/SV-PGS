# Can the same few functions of the people stand in for every yes/no trait's weights?

**Answer.** Not known yet. The question, the rule and what is expected were written before the run.

## Why it matters

In a logistic model a person counts with the weight p (1 - p), so sums over people such as x'Wx have to be made again for each trait and each time its predictor moves.
If the weights were a combination of about 16 functions of age, sex and ancestry, those sums could be made once for a cohort and combined for every trait. A trait's
own genetic score can't be among the functions, because it is another one for every trait.

## What is compared

30,000 people and eight windows of 1,024 records out of 100,000. 20 made-up traits with 1 to 50 % cases, a weak or a strong effect of age, and a score that adds .3 or .8 log odds a
standard deviation. Four stand-ins for the weights: a constant, 6 functions of ancestry, 16 functions of ancestry, age and sex, and the best that covariates could do, the
weights without the score. Nothing is fitted, so this says nothing about a score's accuracy.

    uv run --with msprime==1.4.5 python -m benchmarks.many_traits cohort WORK
    uv run python -m benchmarks.weight_functions WORK

## How it will be judged

1. **As a step.** A sweep steps with the stand-in while its residual follows the true weights, so an error costs sweeps and not accuracy. Good enough if in every window a
   step leaves at most half of any error (`worst_step` at most .5).
2. **As the norm itself.** x'Wx also sets how sure an effect is. Good enough if 99 % of the records with a minor allele frequency of 1 % or more are within 2 % (`common_99`). At an effect of
   five standard errors that moves the log odds between two sizes of effect by at most .25.

## What is expected

The first holds with 6 functions already, since age and sex have nothing to do with the genotypes. The second fails with few cases: what the functions
don't know about the weights acts like noise over people, and at 1 % cases a record with 1 % minor alleles should be off by several percent. More functions don't help there, because
the rest is the trait's own score. With 100,000 people that noise is 1.8 times smaller.
