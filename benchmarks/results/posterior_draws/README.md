# Do the intervals hold when all effects are drawn together?

**Answer.** No, though they hold more than the fit's own: a 90% interval of a person's score holds the truth in 83% of the people where the fit has a
certificate (standard error 1.4, 55 fits) and in 82% where it has none (1.1, 89 fits), against 76% in both with the fit's own law, which takes the
records as independent. The package therefore has no such draws, and its own intervals are too narrow in these data sets.

**Compared.** Each data set is fitted once, and that one fit is judged with several laws for its effects. The data sets are those of
[`correctness`](../correctness): 1,000 people in training and 500 to score, 600 records in blocks of 10 with one structural variant each, effects drawn
from a known prior, twelve settings with twelve data sets each (seeds 1000 to 1011). All effects are drawn together by Gibbs sampling that starts at the fit,
with the shape of the learned prior held, while a level for each type of variants and the noise move.

| `method` | |
|---|---|
| `package` | the fit's own law: records independent, prior and noise known |
| `draws` | all effects together, with a level for structural variants and one for the others |
| `one_level` | the same with one level for all |
| `wide` | `draws` with twice the prior spread between the two levels |
| `short`, `long` | `draws` with half and with five times the reads |
| `true_shape` | `draws` with the shape of the prior that the effects came from in place of the learned one |

## By setting

Percent of 90% intervals that hold the truth, with the standard error over the data sets. The variance is that of all structural variants together among the
people in training: one interval for each data set, so its numbers are coarse, and an error of 0 only says that all twelve agree.

| Setting | Fits | with a certificate | A person's score: `package` | `draws` | `true_shape` | The SVs' variance: `package` | `draws` | `true_shape` |
|---|---|---|---|---|---|---|---|---|
| no LD, every record causal, heritability 0.05 | 12 | 9 | 75 (8) | 83 (3) | 86 (2) | 0 (0) | 92 (8) | 100 (0) |
| no LD, every record causal, heritability 0.2 | 12 | 2 | 81 (2) | 86 (1) | 88 (1) | 58 (15) | 100 (0) | 100 (0) |
| no LD, one in twenty causal, heritability 0.05 | 12 | 7 | 78 (6) | 81 (5) | 83 (3) | 58 (15) | 92 (8) | 92 (8) |
| no LD, one in twenty causal, heritability 0.2 | 12 | 5 | 87 (1) | 89 (2) | 88 (1) | 100 (0) | 100 (0) | 100 (0) |
| strong LD, every record causal, heritability 0.05 | 12 | 5 | 72 (3) | 83 (3) | 85 (2) | 17 (11) | 75 (13) | 92 (8) |
| strong LD, every record causal, heritability 0.2 | 12 | 1 | 79 (1) | 84 (1) | 87 (1) | 0 (0) | 58 (15) | 83 (11) |
| strong LD, one in twenty causal, heritability 0.05 | 12 | 4 | 71 (5) | 81 (3) | 82 (3) | 25 (13) | 58 (15) | 67 (14) |
| strong LD, one in twenty causal, heritability 0.2 | 12 | 6 | 78 (2) | 82 (3) | 86 (1) | 42 (15) | 83 (11) | 83 (11) |
| strong LD, every record causal, heritability 0.2, 30% cases | 12 | 3 | 74 (2) | 81 (2) | 88 (1) | 0 (0) | 50 (15) | 100 (0) |
| strong LD, every record causal, heritability 0.2, 5% cases | 12 | 5 | 69 (7) | 81 (4) | 74 (6) | 0 (0) | 58 (15) | 75 (13) |
| strong LD, one in twenty causal, heritability 0.2, 30% cases | 12 | 5 | 78 (2) | 84 (2) | 87 (2) | 42 (15) | 75 (13) | 75 (13) |
| strong LD, one in twenty causal, heritability 0.2, 5% cases | 12 | 3 | 72 (5) | 77 (4) | 72 (6) | 17 (11) | 25 (13) | 50 (15) |
| **all with a certificate** | 55 | 55 | 76 (3) | 83 (1) | 84 (2) | 31 (6) | 75 (6) | 91 (4) |
| **all without one** | 89 | 0 | 76 (1) | 82 (1) | 84 (1) | 29 (5) | 71 (5) | 81 (4) |

- **Part of the gap is the learned shape.** In the ten settings without 5% cases the true shape holds 86.0% for a person's score and the learned one 83.4%, a
  gain of 2.6 points (standard error 0.5) where 6.6 are missing. Before the run we expected 90% with the true shape and 80% with the learned one.
- **With 5% cases the true shape makes it worse:** 73% against 79% (difference 6.0, standard error 1.7). There the draws replace the likelihood of a yes/no trait
  by a quadratic, which may be the reason. That isn't tested.
- **More reads don't help,** and half of them do as well for a person's score. So it isn't too short a chain.
- **Each type needs a level of its own.** With one level for all, the interval of the SVs' variance holds in 49 and 33% of the fits, with two in 75 and 71%.

## What it does not show

- Where the rest of the gap comes from. The level's prior, the learned noise and the sampler itself are not held at the truth here.
- Anything about more people or records than these, or about real genotypes. LD lies inside blocks of ten.
- `slope` is meaningless where a fit found almost nothing: the score then hardly varies.

## To repeat it

The draws and this comparison are not in main. The tag `experiment/posterior_draws/cf3fdc0f` holds both, on the package as it was then:

    git fetch origin tag experiment/posterior_draws/cf3fdc0f
    git checkout cf3fdc0f
    uv run python -m benchmarks.posterior_draws fits OUT --draws 1000 1012 --at-once 15

The run took 69 minutes on 16 cores (EPYC 9534), with 15 fits at a time and at most 0.9 GB for each.
