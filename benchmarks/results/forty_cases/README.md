# With 40 cases among 2,000 people, is there more to find than SV-PGS finds?

**Answer.** Yes. The best possible score reaches an r2 of 0.018 on average, logistic ridge regression 0.015 and SV-PGS 0.011, and SV-PGS misses a signal
that ridge regression finds in two of ten diseases. None of its fits converged. This is to be repaired; the fits are those of commit 4186cf79.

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

## What came out

r2 with the true genetic value, by the rule below:

| | `best` | `logistic_ridge` | `ridge` | `gblup` | `svpgs` |
|---|---|---|---|---|---|
| mean of the ten | 0.0179 | 0.0151 | 0.0131 | 0.0102 | 0.0110 |
| `rare`, seed 5 | 0.0220 | 0.0111 | 0.0099 | 0.0181 | none |
| `rare`, seed 9 | 0.0095 | 0.0088 | 0.0096 | 0.0121 | 0.0002 |
| `own`, not among the ten | 0.0292 | 0.0252 | 0.0267 | 0.0281 | 0.0035 |

1. **SV-PGS loses to `logistic_ridge`** by 0.0042 (95% 0.0004 to 0.0079) if the disease without a score counts as 0, as it does in the table. The rule
   didn't say how to count it, and that was decided after the results were known. Over the nine others the difference is 0.0034 (-0.0004 to 0.0071), which
   is what `summary.tsv` has. It is level with `gblup` and `ridge`, but up to 0.008 and 0.007 could be hidden there.
2. **It says "nothing" wrongly in two of the ten.** With seed 9 there is a score, but it says almost nothing about the genetic value. With seed 5 the fit was
   stopped after 50 minutes; the others took 4 to 23.
3. **There is more to get:** `best` is 0.0069 ahead (0.0025 to 0.0113), 0.0052 (0.0027 to 0.0078) over the nine.

Each method got 0.4 to 0.6 of what was expected. Two diseases with a wrong "nothing" are within the expected one to three.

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

COMMIT was 4186cf79c679a7caa317a045c67ee0ac9ecf8e13.

    uv run --with msprime python -m benchmarks.simulate 5k 1 COHORT
    uv run --with msprime python -m benchmarks.rare_disease prepare --cohort COHORT --people 2000 --cases 0.02 --traits 10 --seed 61 --out ILL
    uv run --with msprime python -m benchmarks.rare_disease best --cohort ILL --out OUT --workers 5
    uv run --with msprime python -m benchmarks.contest fit --cohort ILL --out OUT --traits '*' --limit 3000 --methods svpgs ridge gblup logistic_ridge --commit COMMIT --workers 4
    uv run --with msprime python -m benchmarks.contest rows --cohort ILL --out OUT --traits '*' --methods svpgs ridge gblup logistic_ridge best > fits.tsv
