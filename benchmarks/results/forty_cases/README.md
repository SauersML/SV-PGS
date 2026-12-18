# With 40 cases among 2,000 people, is there more to find than SV-PGS finds?

<!-- version -->
*Made with 6e763e4f (2026-12-17), the newest of 14 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Yes. The best possible score reaches an r2 of 0.018 on average, logistic ridge regression 0.015 and SV-PGS 0.011 to 0.0125, and it misses a signal that ridge
regression finds. The loss is in the choice of the prior: with the true one, SV-PGS's own solver gets 0.017. Averaging the learned prior with one variance for every effect is level with
logistic ridge regression (0.0146) and leaves no disease without a score; it is not in the package yet. All fits are from before a repair of the evidence, which can come out far too high.

**Question.** One such fit had an r2 of 0.006 with the true genetic value and didn't converge. That is fine only if nobody could get more from
these people. So: what do ridge regression and the best possible score get from the same people, does SV-PGS say "nothing" where ridge
regression finds something, and which change to SV-PGS helps?

## What is compared

- **People and records:** 2,000 simulated people in training, all held-out people of the same cohort to score, 20,000 records in one stretch of a
  chromosome, dosages with errors as an imputation makes them.
- **Diseases:** eleven, 2% of all people ill, which makes about 40 cases in training. Heritability 0.05 on the liability scale, all of it in this
  stretch, which is far more than a real disease has in one. `rare` are ten with causes of their own, `own` is the one above.
- **Methods:** `svpgs`; `ridge` and `gblup`, ridge regression on the zeros and ones with one variance per dosage and per standard deviation;
  `logistic_ridge`, ridge regression on the log odds; and `best`, the exact posterior mean under the prior that the causes came from. Nobody can
  have `best` on real people: it is told how likely each record is to be causal and how large its effect then is.
- **Versions of SV-PGS**, each under a name of its own in `fits.tsv`; their commits are in the table below. Those that are not on main have a tag, `experiment/forty_cases/...`.

All eleven share the same people and records, so an interval says what other diseases would give here, and nothing about other people.

## The first fits

r2 with the true genetic value, by the rule below; `svpgs` is commit 4186cf79:

| | `best` | `logistic_ridge` | `ridge` | `gblup` | `svpgs` |
|---|---|---|---|---|---|
| mean of the ten | 0.0179 | 0.0151 | 0.0131 | 0.0102 | 0.0110 |
| `rare`, seed 5 | 0.0220 | 0.0111 | 0.0099 | 0.0181 | none |
| `rare`, seed 9 | 0.0095 | 0.0088 | 0.0096 | 0.0121 | 0.0002 |
| `own`, not among the ten | 0.0292 | 0.0252 | 0.0267 | 0.0281 | 0.0035 |

1. **SV-PGS loses to `logistic_ridge`** by 0.0041 (95% 0.0004 to 0.0079) if the disease without a score counts as 0, as it does in the table. The rule
   didn't say how to count it, and that was decided after the results were known. Over the nine others the difference is 0.0034 (-0.0004 to 0.0071), which
   is what `summary.tsv` has. It is level with `gblup` and `ridge`, but up to 0.008 and 0.007 could be hidden there.
2. **It says "nothing" wrongly in two of the ten.** With seed 9 there is a score, but it says almost nothing about the genetic value. With seed 5 the fit was
   stopped after 50 minutes; the others took 4 to 23.
3. **There is more to get:** `best` is 0.0069 ahead (0.0025 to 0.0113), 0.0052 (0.0027 to 0.0078) over the nine.

Each method got 0.4 to 0.6 of what was expected. Two diseases with a wrong "nothing" are within the expected one to three.

## Is the signal lost in the prior or in the solve?

In the prior. SV-PGS's own solver, on commit 1cc1fb89, under a prior that is given to it (`true_prior`, `one_variance` for every effect) and under one that it learns
(`one_density` for all records):

| | mean r2 of the ten |
|---|---|
| `best`, the exact answer under the true prior | 0.0179 |
| `true_prior` | 0.0172 |
| `logistic_ridge` | 0.0151 |
| `one_variance` | 0.0150 |
| `one_density` | 0.0124 |

With 40 cases the data can hardly tell one prior from another, and the learned one is worse than the simplest.

## Which change helps

A bar for later versions, set once the first fits were known: on average no lower than `logistic_ridge`, a usable score in every disease, and nowhere under half of the best ridge
method where that has 0.01 or more. A stopped fit counts as 0. "No usable score" is a stopped fit, or an r2 below 0.001 where a ridge method has 0.01.

| Version | Commit | Mean r2 | Less `logistic_ridge` (95%) | No usable score, seeds | Log loss saved, millionths |
|---|---|---|---|---|---|
| `logistic_ridge` | | 0.0151 | | none | -16 |
| `svpgs`, main | 4186cf79 | 0.0110 | -0.0041 (-0.0079 to -0.0004) | 5 (stopped), 9 | -312 (nine) |
| `main_later` | caf32d97 | 0.0125 | -0.0026 (-0.0060 to +0.0008) | 2 | -303 |
| `average` of the learned prior and one variance, each over its overall variance | d3707deb | 0.0144 | -0.0007 (-0.0028 to +0.0013) | none | -128 |
| `average_ld`: its weights also count what independent effects leave out in LD | 8e76919d | 0.0146 | -0.0005 (-0.0025 to +0.0015) | none | -131 |
| `average_main`: `average` on a later main | 6e763e4f | 0.0146 | -0.0005 (-0.0021 to +0.0011) | none | -132 |
| `average_main_equal`: the same fits, half the weight for each prior | 6e763e4f | 0.0151 | +0.0000 (-0.0017 to +0.0017) | none | -100 |
| `search_goes_on`: the prior's search goes on while its objective rises | b430d377 | 0.0073 | -0.0078 (-0.0147 to -0.0009) | 4 (stopped), 9 | -492 (nine) |
| `average_search_goes_on` | 5ea3aea0 | 0.0119 | -0.0032 (-0.0057 to -0.0007) | 4 (stopped) | -217 (nine) |
| `average_ld_search_goes_on` | c624fee2 | 0.0124 | -0.0027 (-0.0049 to -0.0004) | 4 (stopped) | -234 (nine) |
| `climb`: further repairs of the search, one start, and it climbs where the evidence has no value | 9258a8a8 | 0.0028 | -0.0123 (-0.0202 to -0.0044) | 1, 2, 7 (stopped), 9 | -720 (nine) |
| `average_one_start`: `average` and those repairs without the climb | c9e1bc5a | 0.0080 | -0.0071 (-0.0126 to -0.0016) | 2 | -454 |
| `average_climb`: `average` and `climb` | d1e5ccc7 | 0.0058 | -0.0093 (-0.0156 to -0.0031) | 1, 2, 7 (stopped) | -462 (nine) |
| `average_climb_narrow`: the same with a narrow second prior | 361636e6 | 0.0073 | -0.0078 (-0.0134 to -0.0023) | 0, 7 (stopped), 2 | -241 (eight) |

1. **The average is what helps.** It is level with `logistic_ridge`, and a loss of up to 0.003 could be hidden there. No version meets the whole bar: with seed 4 every version stays under half of `gblup`,
   and so does `logistic_ridge`. In `own` the average has 0.006 where `logistic_ridge` has 0.025.
2. **A longer search for the prior makes these diseases worse**, alone and together with the average: it ends at a prior that predicts worse, and some fits
   run into the time limit. [trial_budget](../trial_budget/README.md) has one more such change on the same diseases; seed 6 breaks its rule.
3. **As probabilities all of these scores do harm.** On average every version's log loss is higher than without a score, the averages' least. `logistic_ridge` does nearly none, because in five of the ten its
   score has less than a hundredth of the true genetic value's size: it ranks people and says next to nothing about their risk.
4. **Half the weight for each prior isn't kept,** though it has the highest mean here: on other yes/no traits it lost 0.05 in one trait and gained at most half of that in another.

Of the 120 fits of these versions on the ten diseases three count as converged, and since commit 2ba1e8b8 that word asks for more than before, so it is no measure between versions. Twenty-nine fits were run twice
(`repeated.tsv`): on one kind of processor they are the same to the last digit, on another one they differ by up to 0.0025, with seed 2 of `average`.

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

COMMIT is any of those above, in full in `fits.tsv`; the first fits had 4186cf79c679a7caa317a045c67ee0ac9ecf8e13.

    uv run --with msprime python -m benchmarks.simulate 5k 1 COHORT
    uv run --with msprime python -m benchmarks.rare_disease prepare --cohort COHORT --people 2000 --cases 0.02 --traits 10 --seed 61 --out ILL
    uv run --with msprime python -m benchmarks.rare_disease best --cohort ILL --out OUT --workers 5
    uv run --with msprime python -m benchmarks.rare_disease priors --cohort ILL --out OUT --workers 4
    uv run --with msprime python -m benchmarks.contest fit --cohort ILL --out OUT --traits '*' --limit 3000 --methods svpgs ridge gblup logistic_ridge --commit COMMIT --workers 4
    uv run --with msprime python -m benchmarks.contest rows --cohort ILL --out OUT --traits '*' --methods svpgs ridge gblup logistic_ridge best > fits.tsv

The rows of `priors` were put into `fits.tsv` from what it prints. Those ending in `_equal` can't be repeated with these commands: a script outside this repository gave each of the two priors half the weight
in the same fits. The log loss is against each person's true risk, which `prepare` writes since commit 527102e1.
