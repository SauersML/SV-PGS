# With 1,000 or 100 cases among 100,000 people, how close does SV-PGS come to the best possible score, and is it ahead of ridge regression?

*Written before the first of these studies was fitted. A trial with other seeds is measuring what they cost; it prints no accuracy.*

## What is done

64 simulated studies, each with 1 % and again with .1 % cases: 100,000 people in training, 3,000 others to judge, 2,000 records (5 % of them SVs), one disease. Everything else moves at once and evenly over its
range, as in [`drivers`](../drivers): heritability from .01 to .5 on the liability scale, from .5 % of the records causal to all of them, the SVs' part of the genetic variance, LD, errors in the genotypes, annotations and ancestry.
A study has the same people and the same liability with both shares of cases.

Each study gets four scores: the package's as shipped, the package's with the SVs hidden, ridge regression, and the best possible one, the exact posterior mean under the law that drew the effects. r2 is with the
true genetic value of the people held out, as the exact posterior expects it, which takes out most of the luck of a single study. Predicted risks are judged against the true ones.

Studies where the best score's two samplers differ by more than .01 in r2 have no sure ceiling and stand in a row of their own. The question is read from those where the best r2 is at least .02.

## How it will be judged

1. **Not behind ridge regression** if the 95 % interval of the mean difference in r2 lies above -.01, at each share of cases by itself. Ahead if it lies above 0.
2. **Close to the best** if the package reaches four fifths of the best mean r2 with 1,000 cases and two thirds with 100.
3. **Risks that can be used** if the log loss saved against the covariates alone is above 0 by two standard errors, and at most one study in ten is worse than the covariates.

A fit without a score, because it failed or took more than 40 minutes, is counted and named; it is in no mean.

## What is expected

| | 1,000 cases | 100 cases |
|---|---|---|
| Best r2, mean | .35 (.25 to .45) | .12 (.06 to .2) |
| Package less best | -.04 (-.08 to -.02) | -.04 (-.08 to -.01) |
| Package less ridge | +.02 (-.01 to +.06) | -.005 (-.03 to +.02) |
| What the SVs add | .04 (.02 to .08) | .015 (0 to .04) |
| Studies in which the package finds nothing | 1 in 10 | 1 in 3 |
| Studies worse than the covariates | 1 in 10 | 1 in 4 |

Known before: with 40 cases among 2,000 people ridge regression was ahead of the package ([`forty_cases`](../forty_cases)), and so it was in all three small yes/no studies of a trial of the commands (2,000 people).

## What this can't show

- **What a whole genome gives.** Here all of the heritability lies in 2,000 records, so each has far more signal than in a real disease. With 100 cases and a whole genome even the best score from a cohort's own data has an
  r2 of .0007 ([`few_cases_sources`](../few_cases_sources)). The studies ask whether the package takes what is there, not how much is there.
- **Other tools.** With 2 % cases LDpred2 and the elastic net are compared in the setting `real_few_cases` of [`yardstick`](../yardstick).

## Command

    for cases in 0.01 0.001; do
      uv run --with msprime==1.4.5 python -m benchmarks.drivers --points 0 64 --move people=100000 --move records=2000 --move traits=1 --move cases=$cases --workers 2 --threads 4 --out $cases.jsonl
    done
    uv run python -m benchmarks.drivers_map fits benchmarks/results/few_cases 0.01.jsonl 0.001.jsonl
    uv run python -m benchmarks.summarize few_cases
