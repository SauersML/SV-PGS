# Can the same few functions of the people stand in for every yes/no trait's weights?

*The question, the rule and what is expected were written before the run.*

**Answer.** No. With 16 functions of ancestry, age and sex, a step with the stand-in leaves at most half of any error for only 4 of 20 simulated traits and can make it larger for 10, and 99 % of the
common records' norms are within 2 % for only 3 of 20. Only how the predictor's variance differs between people follows such functions, to an r2 of .97, if every record's effect is equally uncertain.

## Why it matters

In a logistic model a person counts with the weight p (1 - p), so sums over people such as x'Wx have to be made again for each trait and each time its predictor moves.
If the weights were a combination of about 16 functions of age, sex and ancestry, those sums could be made once for a cohort and combined for every trait. A trait's
own genetic score can't be among the functions, because it is another one for every trait.

## What was compared

30,000 people and eight windows of 1,024 records out of 100,000, all simulated. 20 traits with 1 to 50 % cases, a weak or a strong effect of age, and a score that adds .3 or .8 log odds a
standard deviation. Four stand-ins for the weights: a constant, 6 functions of ancestry, 16 functions of ancestry, age and sex, and the best that covariates could do, the
weights without the score. Nothing is fitted, so this says nothing about a score's accuracy.

| Stand-in | Traits whose step leaves at most half | Traits whose step can make an error larger | Traits with 99 % of the common norms within 2 % |
|---|---|---|---|
| a constant | 1 | 16 | 0 |
| 6 functions of ancestry | 2 | 13 | 3 |
| 16 functions of ancestry, age and sex | 4 | 10 | 3 |
| the covariates' own part | 5 | 9 | 0 |

`norms.tsv` has a row for each trait and stand-in: the errors of the norms x'Wx beyond the covariates (the median and the 99 % point, for records with a minor allele frequency of 1 % or more and
for the others), and `worst_step`, the most of an error that a step can leave.

## How it is judged

1. **As a step.** A sweep steps with the stand-in while its residual follows the true weights, so an error costs sweeps and not accuracy. Good enough if in every window a
   step leaves at most half of any error (`worst_step` at most .5).
2. **As the norm itself.** x'Wx also sets how sure an effect is. Good enough if 99 % of the records with a minor allele frequency of 1 % or more are within 2 % (`common_99`). At an effect of
   five standard errors that moves the log odds between two sizes of effect by at most .25.

## What was expected

The first holds with 6 functions already, since age and sex have nothing to do with the genotypes. The second fails with few cases: what the functions
don't know about the weights acts like noise over people, and at 1 % cases a record with 1 % minor alleles should be off by several percent. More functions don't help there, because
the rest is the trait's own score.

**What came out differently:**
- The first fails too, for 18 of 20 traits with 6 functions and for 16 of 20 with 16.
- The second fails for common diseases as well: with 16 functions it holds for 2 of 4 traits with 50 % cases, 1 of 4 with 20 % and none with fewer.

## What this can't show

- Whether a shared sum is good enough to precondition a solver that uses the true weights in its residual.
- The errors at 100,000 people. What acts like noise over people should be 1.8 times smaller there.

## Making it again

    git fetch origin tag experiment/weight_functions/6d8c265a && git checkout experiment/weight_functions/6d8c265a
    uv run --with msprime==1.4.5 python -m benchmarks.many_traits cohort WORK
    uv run python -m benchmarks.weight_functions WORK
