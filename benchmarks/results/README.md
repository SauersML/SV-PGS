# Results

Each folder is one experiment. Everything in it can be made again from a clean checkout with the commands in its `run.toml` or its README, on
simulated or public data. Fits that failed and predictions that were wrong are in the tables too.

A finished experiment's own script stays in main only if a second experiment imports it. Otherwise it leaves, and the folder's
`run.toml` or `README.md` names the commit that holds it.

| File | What it holds |
|---|---|
| `README.md` | The question as its title. A paragraph that begins with `**Answer.**`, one to three sentences with the uncertainty; without it the overview says "Not known yet". Then what was compared, what the result does not show, and the command, with the time, cores and memory it takes. |
| `run.toml` | How to make it again, in steps. A step's `commit` is the checkout it runs in, `with` lists packages beside the locked ones, and `run` holds its command lines. With `each`, `run` is repeated for every combination of the values, each put in for its name in braces; `"0-17"` means 0 to 17. `$DATA` is a folder for public files and cohorts that other experiments can use too, `$OUT` one for this experiment. |
| `fits.tsv` | One row for each fit and group of people it was scored in. Nothing is averaged. |
| `compare.tsv` | Which methods are compared: `first` less `second`, in `measure`, a column of `fits.tsv`. If `per` names another one, the difference is also given per unit of it. |
| `summary.tsv` | Made from the files above. Never edit it. |
| `predicted.tsv` | Only if there was a prediction before the fits: `scenario`, `heritability`, `trained`, `people`, `scored`, `measure` and `what` as in `summary.tsv`, the value `predicted`, and the `commit` that wrote it down. |
| `repeated.tsv` | Fits made again by somebody else from this repository alone, with the columns of `fits.tsv`. |

After a change to any of them, run

    uv run python -m benchmarks.summarize

It writes every `summary.tsv` and the overview in `benchmarks/README.md`. With folders' names behind it, it makes only those and the
overview. A test checks that all of them are up to date.

## The columns of `fits.tsv`

The file is tab-separated. An unknown value stays empty. An experiment can add columns of its own. Every fit of SV-PGS also has the
columns under "Where the time went, and is it right?".

| Column | Meaning |
|---|---|
| `scenario`, `heritability`, `seed` | The simulated trait. Fits with the same seed are compared as pairs. The heritability also counts genetic differences between ancestries, so it is not the most that a score measured beyond the ancestry components can reach. |
| `trained`, `people` | Who the score was trained on (`all` or an ancestry group), and how many they were. |
| `records`, `variants` | How many variants the method was given, and which: `all`, `without SVs`, `with errors`. |
| `method` | The method or the setting compared. In `compare.tsv` and `summary.tsv` its name has the variants behind it where they aren't `all`: `ldpred2, without SVs`. |
| `scored` | The held-out people it was scored in: `all` or an ancestry group. |
| `r2` | The squared correlation of the score with the true genetic value, or with what the README names, both beyond the covariates. It is negative for a score that points the wrong way, so that chance alone gives 0 on average (`benchmarks/judge.py`). Most fits judged before 18 December 2026 have it without the sign: there it is negative where the slope is. |
| `slope` | The slope of that value on the score, for a yes/no trait the slope of its log odds on the genetic score beside the covariates; 1 is right. |
| `converged` | `yes`, `no`, or `failed` for a fit without a solution, whose model has no genetic effects; empty if the method doesn't say. |
| `seconds`, `peak_gb`, `cores` | The fit's time, peak memory and cores. |
| `commit` | The commit of SV-PGS that made the fit. One that isn't in main has a tag: `git fetch origin tag experiment/FOLDER/COMMIT`, with its first eight digits. Commits that contain `d5dec3e5` but not `86eab340`, both of 17 December 2026, judge the penalty weights by another evidence than all others: compare their fits with each other, not with older or newer ones. Such fits are in `one_strong_record`, `prior_one_start` and, as `repaired`, in `yardstick`. |
| `tool` | The version of another method's program. |
| `python`, `processor` | What it ran on. |
| `note` | Why a fit has no number, for example `out of memory`. |

### Where the time went, and is it right?

These come from the fit's own log and its saved model. `benchmarks.profile_log.row(text)` gives them as a dictionary, and
`benchmarks.profile_log.verdict(folder)` gives `converged`, `open_gain` and `best_other`. For one fit by hand:

    uv run python -m benchmarks.profile_log fit.log --row --model MODEL

| Column | Meaning |
|---|---|
| `seconds_whole` | The length of the fit's log. The parts below add up to it, to about a second. |
| `seconds_data` | Reading the genotypes and making their LD, outside the parts below. |
| `seconds_curvature`, `seconds_means`, `seconds_prior` | The rounds of the fit: solving for the prior's curvature, solving for the effects' means, and the rest, which is the prior's own work. The average over the prior's overall variance, after the search, counts as the prior's. |
| `seconds_modes` | The search for other solutions or, where the posterior is sampled (`posterior_chains` in the log), the sampling. A log from before 62c9cb66 names only its solves, and they are counted; empty there if the fit was stopped. |
| `seconds_closing` | Building the scoring models after the search. Empty before 62c9cb66. |
| `seconds_unnamed` | The rest, for which none of the columns before speaks. Where the law is learned from samples, as a measured trait's is since 3148e3c1, the learning is in here (`law_learning` in the log). In a fit that was stopped, this includes all the time since its last finished round. |
| `rounds`, `sweeps`, `products` | How often the objective was evaluated, the sweeps over the records in all solves for the means, and the products with the genotypes. `products` is empty before 62c9cb66. A fit that learns its law from samples has none of the three: `rounds` and `sweeps` are 0. |
| `open_gain` | What the last check still saw to gain, in nats. Empty for a law learned from samples: it has no search, and `converged` says whether its starts agree. |
| `best_other` | How far the best other solution that the search found lies above the fit's own, in nats. Above 0 the prior was learned at a solution that isn't the best one found. That doesn't have to mean a worse score. Empty if it found no other. |
| `residual_off` | How far the carried residual is from one formed anew, relative to the trait. Empty before 62c9cb66. |

Traits fitted together share one log, so their rows show the time of all of them.

## How `summary.tsv` is made

- `what` is a method, or a comparison `first - second`. A comparison uses only the seeds that both have.
- `mean` is over the seeds and `se` is its standard error. Per unit of a column, `mean` is the sum of the differences over the sum
  of that column, with a jackknife error.
- `median_seconds` and `converged`, the share that did, are over the same fits as the method's `mean`.
- `left_out` counts the fits or pairs without a number, and `why` gives the reasons.
- If a fit did not converge, the row stands there twice: over `all` fits with a number, and over the `converged` ones.

An experiment whose question needs another table has a function `tables(folder)` in its own module, named in `OWN_TABLES` of
`benchmarks/summarize.py`. It returns each table's file name and text, made from the files in the folder alone.
