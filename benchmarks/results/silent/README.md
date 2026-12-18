# Does SV-PGS return nothing where ridge regression finds something?

<!-- version -->
*Made with b85dbb88 (2026-12-17), the newest of 5 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** It did, and no version tested passed. On 8 traits `0c139f4c` gave nothing where ridge regression has a score. With three starts of the search all 8 got one (`9f6549b8`), with 95% of ridge regression's mean `r2`, but the traits beside them lost 0.019, two thirds of it at 0.1% cases.
All these versions are from before the package sampled effects. 38 of the 42 traits are yes/no, and how sampled yes/no traits do here isn't known: the next version's column in
[`contest_sizes`](../contest_sizes) fits all 120 traits these come from, and its fourth condition says on how many it gives nothing where ridge regression has a score.

A small fixed test of one fault. It said whether a change repairs it, and what the repair costs.

## What was found

Mean `r2`, a fit that didn't end counted as 0. The three later versions had only the 8 silent traits that count and 8 beside them, for which `0c139f4c` has 0.011 and 0.082 and ridge regression 0.055 and 0.082.

| Version | Traits | Nothing where ridge regression has a score, silent and beside | Mean `r2`, silent | Mean `r2`, beside |
|---|---|---|---|---|
| `f1518758`, one start | 42 | 7 of 8 silent; beside them 5 of 21 without a score, whatever ridge regression has | 0.023 (ridge 0.045) | 0.088 (before 0.119) |
| `9f6549b8`, three starts | 16 | 0 of 8, 0 of 7 | 0.052 | 0.063 |
| `b85dbb88`, one start at the densities | 16 | 1 of 8, 0 of 7 | 0.052 | 0.063 |
| `1c86a69e`, an average over laws, withdrawn and not on `main` | 16 | 1 of 8, 0 of 7 | 0.041 | 0.060 |

`f1518758` left 19 of all 21 silent traits without a score. The first `b85dbb88` and `1c86a69e` lack is a fit that reached the test's limit of 20 minutes, on a trait with 0.1% cases.

## The traits

They come from the comparison of three sizes ([`contest_sizes`](../contest_sizes)), 10,000 people and heritability 0.008, where the signal is weak. On 120 such traits SV-PGS `0c139f4c` was
refused three times by its own check, because the covariates separate the few cases, and 18 times it returned a score of practically no size where ridge or logistic ridge regression has an `r2` of
at least 0.01.

- **Silent:** these 21.
- **Beside them:** 21 traits on which the same version had a score, so that a repair which only makes noise larger is seen. For each silent trait it is the lowest seed of the same kind that isn't
  taken yet and where a ridge regression has an `r2` of at least 0.01; where there is none, the lowest seed with a score. The rule was written before the traits were looked up.

`stored.tsv` has both fits of each trait: SV-PGS `0c139f4c`, and ridge regression, for yes/no traits the logistic one. `r2` is taken with the true genetic value beyond the covariates.
A score is empty if it varies less than a hundredth as much as the true genetic value.

**On 13 of the 21 silent traits ridge regression's own score is empty too.** `r2` doesn't see a score's size, so a score of practically no size can have an `r2` of 0.07. The fault proper is
therefore smaller than the count of 21 says: on 8 traits (three refused, five empty) SV-PGS gave nothing where the stored ridge regression gave a score.

## Passed

Written before the result of any version but `0c139f4c` was read. The first condition asked for a score on all 42 traits until 11:45 (US Central) on 17 December 2026, when the paragraph above was
found; it would have asked for scores that ridge regression doesn't give either. All four, in both groups where they apply:

1. No trait on which ridge regression has a score is without a fit or with an empty score.
2. The silent traits' mean `r2` reaches at least 90% of ridge regression's.
3. The mean `r2` of the traits beside them falls by at most 0.005.
4. No more scores than ridge regression's predict people worse than no score at all: log loss for yes/no traits, a slope below one half for measured ones.

The test was for development: whoever repaired the fault could look at these traits as often as needed. That a repair passes would therefore have been no evidence of accuracy elsewhere.

## Run it

The script left `main` with these results. Commit `4dfa9824ed50c4352905c0c8b26155461ff1c447` has it as it was last changed; run the lines below there.

```
uv run python -m benchmarks.prior_study.cohort wide FOLDER
uv run python -m benchmarks.prior_study.traits --cohort FOLDER/wide --first 330 --seeds 12 --heritabilities 0.008 --scenarios sparse infinitesimal \
  $(for kind in sparse infinitesimal; do for cases in 0.1 1 5 50; do echo ${kind}_binary_$cases; done; done)
uv run python -m benchmarks.contest prepare --source FOLDER/wide --training 10000 --out FOLDER/size10000
uv run --with h5py --with msprime python -m benchmarks.silent --cohort FOLDER/size10000 --out FOLDER/silent --commit COMMIT --workers 8
```

The last line alone is the test once the cohort is there. It took 64 minutes on 16 cores for a version of 17 December 2026; with `--short` it fits only the 8 silent traits that count and 8 beside them. Use a new `--out` for each commit: what is done there is skipped.
