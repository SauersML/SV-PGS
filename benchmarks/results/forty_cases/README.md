# With 40 cases among 2,000 people, is there more to find than SV-PGS finds?

*Nothing has been fitted yet but one of the eleven diseases, `own`: at two commits SV-PGS reached an r2 of 0.006 there. The question, the rule and
the expectation were written down before all other fits.*

**Question.** One such fit had an r2 of 0.006 with the true genetic value and didn't converge. That is fine only if nobody could get more from
these people. So: what do ridge regression and the best possible score get from the same people, and does SV-PGS say "nothing" where ridge
regression finds something?

## What is compared

- **People and records:** 2,000 simulated people in training, all held-out people of the same cohort to score, 20,000 records in one stretch of a
  chromosome, dosages with errors as an imputation makes them.
- **Diseases:** eleven, 2% of all people ill, which makes about 40 cases in training. Heritability 0.05 on the liability scale, all of it in this
  stretch, which is far more than a real disease has in one. `rare` are ten with causes of their own, `own` is the one above.
- **Methods:** `svpgs`; `ridge` and `gblup`, ridge regression on the zeros and ones with one variance per dosage and per standard deviation;
  `logistic_ridge`, ridge regression on the log odds; and `best`, the exact posterior mean under the prior that the causes came from. Nobody can
  have `best` on real people: it is told how likely each record is to be causal and how large its effect then is.

All eleven share the same people and records, so an interval says what other diseases would give here, and nothing about other people.

## The rule

`r2` is that of the score with the true genetic value in the held-out people, both beyond the covariates, and negative if the score points the wrong
way. Over the ten `rare` diseases, as pairs:

1. **SV-PGS loses something** if the 95% t interval of its r2 less that of `logistic_ridge`, or less that of `gblup`, lies below zero. It is level if the
   interval holds zero, and then the width of the interval says how much could still be hidden.
2. **SV-PGS says "nothing" wrongly** in every disease where one of the three ridge methods has an r2 of 0.01 or more and SV-PGS's score is the same
   for everybody or below 0.001. One such disease is a fault to repair, whatever the mean says.
3. **There is more to get** if the interval of `best` less `svpgs` lies above zero.

A fit that doesn't converge counts with the score it gave, and is counted.

## Expected

Forty cases tell about as much about the liability as 260 measured people would. With a heritability of at most 0.05 and one to three hundred
independent stretches of records, an r2 near 0.03 is all there is.

| Method | r2, mean of the ten | Low | High |
|---|---|---|---|
| `best` | 0.035 | 0.015 | 0.07 |
| `gblup` | 0.025 | 0.01 | 0.05 |
| `logistic_ridge` | 0.025 | 0.01 | 0.05 |
| `svpgs` | 0.018 | 0.005 | 0.04 |

SV-PGS says "nothing" wrongly in one to three of the ten, and few of its fits converge.

## The command

    uv run --with msprime python -m benchmarks.simulate 5k 1 COHORT
    uv run --with msprime python -m benchmarks.rare_disease prepare --cohort COHORT --people 2000 --cases 0.02 --traits 10 --seed 61 --out ILL
    uv run --with msprime python -m benchmarks.rare_disease best --cohort ILL --out OUT --workers 5
    uv run --with msprime python -m benchmarks.contest fit --cohort ILL --out OUT --traits '*' --limit 3000 --methods svpgs ridge gblup logistic_ridge --commit COMMIT --workers 4
    uv run --with msprime python -m benchmarks.contest rows --cohort ILL --out OUT --traits '*' --methods svpgs ridge gblup logistic_ridge best > fits.tsv
