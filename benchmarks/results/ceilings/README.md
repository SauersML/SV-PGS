# How much can structural variants add at most, and how close does the fit come?

<!-- version -->
*Made with da5fcc69 (2026-12-16), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Given the genotypes of the structural variants (SVs), the best possible score reaches an r2 of .64 instead of .42 where 10% of the SVs have an
effect, and .60 instead of .55 where 1% do. The package's fit loses SVs of medium strength: where people x (share of the trait's variance that the SV
explains) is 3 to 10, it holds .17 (standard error .05) of an SV and the best score .53 (.06); at 10 to 30 it holds .53 (.08) against .79 (.06). From 30 on
both hold all of it, and below 3 there is little to hold. With a signal about as weak as a real trait's (heritability .0008 here), the best score's r2 is
.062 instead of .013 where 10% of the SVs have an effect; where 1% do, the gain of .027 (.018) isn't clear of chance.

## What is compared

The best score anybody can make is the exact posterior mean of the effects, given the prior they were drawn from. A sampler that keeps exact zeros
calculates it, with two chains for each trait. For each trait there are three such scores from the same people:

- `exact`: all records, the SVs (50 bp or more) with their true genotypes.
- `exact, without SVs`: the other records alone.
- `exact, guessed SVs`: the other records, and each SV as they predict it, with the SV's own prior. This is what a reference panel gives.

Beside them stand the package's fits of the same traits: `one_density` learns one density of effects for all records, `full` one for each class of
variant.

120,000 simulated people of five ancestry groups, mosaics of the public 1000 Genomes haplotypes; 10,000 of them train and 20,001 are held out.
10,000 records in 5 Mb of chromosome 22, among them all 176 SVs, but only one in seven of the others. A causal SV's effect has 10 times the
variance of another causal record's. 1% of the records are causal (`sv_10`), or 10% of the SVs and 1% of the others (`sv_10_often`). There are 32
traits of each kind, each at heritability 0.05 and again with a weaker signal, 0.005 and 0.0008. At 0.05 there are also 32 with 30 times the variance
(`sv_30`). What the best score holds of an SV that has near copies is in `../sv_copies`, with 64 other traits.

## The tables

- `fits.tsv` and `summary.tsv`: r2 with the true genetic value in the held-out people, in all and in each ancestry group. `sv_share` is the part of the
  trait's genetic variance that its causal SVs explain. An exact score counts as converged where its two chains differ by less than .005 in r2.
- `svs.tsv`: a row for each causal SV of each trait. `people_x_h2` is its strength, `r2_from_snps` how well the other records predict it. `recovered` is
  how much the best score holds of the part that they don't predict, `one_density` and `full` how much the fits hold; 1 is all of it.
- `fitted.tsv`: the SVs that have both, by strength and by `r2_from_snps`: 345 SVs of 24 traits. The errors are over the seeds.
- `recovered.tsv`: all SVs with an exact score, grouped the same way and by near copies.

**The measure was corrected once.** The recovered part is measured in the held-out people on what the neighbours don't predict of the SV. Where they
predict it almost perfectly there is hardly anything to measure on, and the result is noise: one SV pulled the mean of its group to -6.4. So each SV
now counts by the variance of that part (`weight`).

## What this does not show

- **The size of the gain in real people.** Two things pull in opposite directions. Only one in seven of the other records is here, and they miss about
  twice as much of an SV as all records do (.49 against .23), so the gain is too large. But the people are mosaics of few haplotypes, and the
  neighbours recognise whose haplotype it is: SVs whose alleles were shuffled among the haplotypes, which nothing should predict, are still predicted
  with an r2 of .116 here (the real ones .610), and of .400 with all records (.834). That makes the gain too small. We expect the truth to lie between
  the two sets, but haven't shown it.
- **A real trait's signal.** A heritability of .05 in 5 Mb is about 60 times what a real trait has there; .0008 is about right.
- **That a repeated fit gives the same digits.** The package's fits ran with four threads. On another trait, in strong LD, the package ended in two
  different places when only the rounding differed (r2 .422 and .527). Whether that happens to these traits hasn't been tested here. The exact scores,
  sampled again with another program version, differed by at most .0006 in r2.

## Predictions that were wrong

- That guessing the SVs from their neighbours would bring less than a tenth of the gain. It brings 27% (`sv_10`) and 39% (`sv_10_often`) at a
  heritability of 0.05.
- That a simple formula gives the gain: h(1 - R2), reached at the rate of a single causal record (`python -m benchmarks.sv_value` at
  commit 4b595f44). It gives about half of it.

## Run it again

The people and the traits come from `benchmarks/prior_study`: the cohort `wide`, and `traits.py` with 32 seeds of `sv_10_often`, `sv_10` and `sv_30`. The
package's fits of them are those in `../sv_gain`. With `$C` for the cohort's folder and `$T` for a new one:

    for s in $(seq 0 31); do TRAITS="$TRAITS $C/study/sv_10_often_h0.05_s$s"; done
    uv run python -m benchmarks.prior_study.tagging --cohort $C --out $T --workers 16
    uv run python -m benchmarks.prior_study.ceiling --cohort $C --tagging $T/tagging.npz --traits $TRAITS --heritabilities 0.05 0.005 0.0008 \
        --workers 16 --out often.jsonl
    uv run python -m benchmarks.prior_study.ceiling_tables --cohort $C --ceilings often.jsonl --commit da5fcc69 \
        --fits benchmarks/results/sv_gain --out benchmarks/results/ceilings
    uv run python -m benchmarks.summarize

The same for `sv_10` and `sv_30`, all outputs together behind `--ceilings`. On 16 cores the tagging takes about 2 minutes and the 96 scores of 32 traits at one heritability at most 16; 5 GB of memory are
enough.
