# What do structural variants add to a score?

**Question.** Does a polygenic score get better when it sees structural variants (SVs) of 50 bp or more beside SNVs, indels and short
repeats? When does an SV help, and does it help more in ancestries the score wasn't trained on?

**What was compared.** The same simulated people, traits and noise, fitted with the SVs and without them, under three priors: the
package's default (`full`), one density for all records (`one_density`) and the prior the effects were drawn from (`oracle`). The
traits have a heritability of 0.05, 1% of the records are causal, and a causal SV has 10 times the variance of a causal SNV. In `sv_10`
1% of the SVs are causal, in `sv_10_often` 10%.

**Answer.** ANSWER

**What it doesn't show.**
- One region of 5 Mb with one in seven of its records, but every SV. SVs lack neighbours there, so the gain most likely comes out too
  large. [`docs/when_svs_help.md`](../../../docs/when_svs_help.md) has the numbers.
- Some fits of `full` ended without converging. They are in every mean and marked in `fits.tsv`. The answer rests on `one_density`, whose
  fits all converged. Where both of two priors converged to the same one, r2 agrees to 0.0002.

**Files.**
- `fits.tsv` has a row per fit and group of people scored, `svs.tsv` one per causal SV and group. Both come from the fits.
- `compare.tsv` says which fits are compared. `summary.tsv`, `recovered.tsv` and `groups.tsv` are made from the others.
- The columns are explained in `benchmarks/prior_study/sv_gain.py`.

**Again,** from a clean checkout of the commit in `fits.tsv`. `COHORT` is the cohort `wide` of `benchmarks/prior_study/README.md`, `FITS` and
`TAGS` are folders of your own:

```
uv run python -m benchmarks.prior_study.traits --cohort COHORT --seeds 32 --scenarios sv_10 sv_10_often --heritabilities 0.05
uv run python -m benchmarks.prior_study.arms fit --cohort COHORT --arm one_density --measurement truth --train 10000 \
    --train-group all --scenarios sv_10_often --heritabilities 0.05 --seeds 3 --out FITS
```

The second command makes one fit, `trained all, seed 3, method one_density, variants all`. `--measurement without_svs` leaves the SVs out, and
every other row is the same command with its own values. Then the tables:

```
uv run python -m benchmarks.prior_study.tagging --cohort COHORT --vcf PANEL --ped PEDIGREE --out TAGS
uv run python -m benchmarks.prior_study.sv_gain --cohort COHORT --results FITS --tagging TAGS/tagging.npz --out benchmarks/results/sv_gain
```

**Time.** TIME
