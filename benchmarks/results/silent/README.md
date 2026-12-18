# Does SV-PGS return nothing where ridge regression finds something?

<!-- version -->
*Made with d4a9190a (2026-12-17), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

A small fixed test of one fault. It says whether a change repairs it, and what the repair costs.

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

The test is for development: whoever repairs the fault may look at these traits as often as needed. That a repair passes is therefore no evidence of accuracy elsewhere.

## Run it

```
uv run python -m benchmarks.prior_study.cohort wide FOLDER
uv run python -m benchmarks.prior_study.traits --cohort FOLDER/wide --first 330 --seeds 12 --heritabilities 0.008 --scenarios sparse infinitesimal \
  $(for kind in sparse infinitesimal; do for cases in 0.1 1 5 50; do echo ${kind}_binary_$cases; done; done)
uv run python -m benchmarks.contest prepare --source FOLDER/wide --training 10000 --out FOLDER/size10000
uv run --with h5py --with msprime python -m benchmarks.silent --cohort FOLDER/size10000 --out FOLDER/silent --commit COMMIT --workers 8
```

The last line alone is the test once the cohort is there. It took 64 minutes on 16 cores for a version of 17 December 2026; with `--short` it fits only the 8 silent traits that count and 8 beside them. Use a new `--out` for each commit: what is done there is skipped.
