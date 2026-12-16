# How much can structural variants add at most, and how close does the fit come?

**Answer.** Given the genotypes of the structural variants (SVs), the best possible score reaches an r2 of .64 instead of .42 where 10% of the SVs have an
effect, and .60 instead of .55 where 1% do. The package's fit loses SVs of medium strength: where people x (share of the trait's variance that the SV
explains) is 3 to 10, it holds .18 (standard error .10) of an SV and the best score .53 (.08); at 10 to 30 it holds .52 (.18) against .74 (.12). From 30 on
both hold all of it, and below 3 there is little to hold. With a signal about as weak as a real trait's (heritability .0008 here), the best score's r2 is
.062 instead of .013 where 10% of the SVs have an effect; where 1% do, the gain of .027 (.018) isn't clear of chance.

*The 64 fresh traits further down have been run and are being read by the rule given there. A first table of theirs was seen before that, after the rule
was fixed; it used the measure that the rule had already dropped.*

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
traits of each kind, each at heritability 0.05 and again with a weaker signal, 0.005 and 0.0008.

## The tables

- `fits.tsv` and `summary.tsv`: r2 with the true genetic value in the held-out people, in all and in each ancestry group. `sv_share` is the part of the
  trait's genetic variance that its causal SVs explain. An exact score counts as converged where its two chains differ by less than .005 in r2.
- `svs.tsv`: a row for each causal SV of each trait. `people_x_h2` is its strength, `r2_from_snps` how well the other records predict it. `recovered` is
  how much the best score holds of the part that they don't predict, `one_density` and `density_per_class` how much the fits hold; 1 is all of it.
- `fitted.tsv`: the SVs that have both, by strength and by `r2_from_snps`: 159 SVs of nine traits. The errors are over the traits.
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
- That a simple formula gives the gain: h(1 - R2), reached at the rate of a single causal record (`benchmarks/sv_value.py`). It gives about half of it.

## Written down before the fresh traits were seen

*This part has stood here since commit 54b1ec4e. Since then only the two forms' names in `svs.tsv` were added, and the paragraph about the corrected
measure moved up to the tables. That correction was made before these traits were seen, too.*

**The traits:** seeds 100 to 163, drawn by `ceiling.py --draw 64 --first-seed 100`, with a causal SV's variance 10, 30 and 1 times
another record's, at heritability 0.05, 0.005 and 0.0008, 10,000 people in training.

**The question:** what does the best score hold of a causal SV that has near copies among its neighbours? Two forms are compared, both
calculated for each SV at its real effect by the same program:

- **One causal record** (`one`, in `svs.tsv` `one_causal_record`): the SV and its neighbours compete to be the one record with an effect. Close copies
  can't be told apart, so part of the effect goes to them.
- **Averaged neighbours** (`one_by_q1`, in `svs.tsv` `averaged_neighbours`): the neighbours only take away the part of the signal that a ridge
  regression with their average variances gives them.

They part where a causal SV explains at least 10 / people of the variance the noise leaves, less than 4 / people of it beyond what the
neighbours predict, has at least one neighbour with r2 above 0.9, and no second causal record among those with r2 of at least 0.1.

**The reading:** the mean over these SVs of what the exact posterior recovers, less each form's value for the same SVs, with the error
taken over the seeds. A form holds if this difference is within 2 standard errors of 0 and the other form's isn't. Anything else is
"not decided".

**What had been seen when this was written:** the same comparison in the two finished sets, where it isn't decided.

## Run it again

The people, the traits and the package's fits come from `benchmarks/prior_study`: the cohort `wide`, `traits.py` with 32 seeds of `sv_10_often` and
`sv_10`, and `arms.py`. With `$C` for the cohort's folder, `$F` for the fits' and `$T` and `$G` for new ones:

    for s in $(seq 0 31); do TRAITS="$TRAITS $C/study/sv_10_often_h0.05_s$s"; done
    uv run python -m benchmarks.prior_study.tagging --cohort $C --out $T --workers 16
    uv run python -m benchmarks.prior_study.ceiling --cohort $C --tagging $T/tagging.npz --traits $TRAITS --heritabilities 0.05 0.005 0.0008 \
        --workers 16 --out often.jsonl
    uv run python -m benchmarks.prior_study.sv_gain --cohort $C --results $F --tagging $T/tagging.npz --out $G
    uv run python -m benchmarks.prior_study.ceiling_tables --cohort $C --ceilings often.jsonl --commit da5fcc69 \
        --fits $F --fits-svs $G/svs.tsv --fits-commit 13864218 --out benchmarks/results/ceilings
    uv run python -m benchmarks.summarize

The same for `sv_10`. On 16 cores the tagging takes about 2 minutes and the 96 scores of 32 traits at one heritability at most 16; 5 GB of memory are
enough.
