# How much can structural variants add at most, and how close does the fit come?

*Two sets of traits are finished; their rows follow in `fits.tsv` and `svs.tsv`. The 64 fresh traits below are still running, and
nobody has seen a result of theirs. What is expected of them was written down here first.*

## What is compared

The best score anybody can make: the exact posterior mean of the effects, given the prior they were drawn from. For each trait three
scores from the same people:

- `with`: all records, the structural variants (SVs, 50 bp or more) with their true genotypes.
- `without`: the other records alone.
- `guessed`: the other records, and each SV as they predict it, with the SV's own prior. This is what a reference panel gives.

120,000 simulated people of five ancestry groups, mosaics of the public 1000 Genomes haplotypes; 10,000 of them train and 20,001 are
held out. 10,000 records in 5 Mb of chromosome 22, among them all 176 SVs, but only one in seven of the others. A causal SV's effect
has 10 times the variance of another causal record's. 1% of the records are causal (`sv_10`), or 10% of the SVs and 1% of the others
(`sv_10_often`).

## Written down before the fresh traits were seen

**The traits:** seeds 100 to 163, drawn by `ceiling.py --draw 64 --first-seed 100`, with a causal SV's variance 10, 30 and 1 times
another record's, at heritability 0.05, 0.005 and 0.0008, 10,000 people in training.

**The question:** what does the best score hold of a causal SV that has near copies among its neighbours? Two forms are compared, both
calculated for each SV at its real effect by the same program:

- **One causal record** (`one`): the SV and its neighbours compete to be the one record with an effect. Close copies can't be told
  apart, so part of the effect goes to them.
- **Averaged neighbours** (`one_by_q1`): the neighbours only take away the part of the signal that a ridge regression with their
  average variances gives them.

They part where a causal SV explains at least 10 / people of the variance the noise leaves, less than 4 / people of it beyond what the
neighbours predict, has at least one neighbour with r2 above 0.9, and no second causal record among those with r2 of at least 0.1.

**The reading:** the mean over these SVs of what the exact posterior recovers, less each form's value for the same SVs, with the error
taken over the seeds. A form holds if this difference is within 2 standard errors of 0 and the other form's isn't. Anything else is
"not decided".

**The measure was corrected once, before these traits were seen.** The recovered part is measured in the held-out people on what the
neighbours don't predict of the SV. Where they predict it almost perfectly there is hardly anything to measure on, and the result is
noise: one SV pulled the mean of its group to -6.4. So each SV now counts by the variance of that part.

**What had been seen when this was written:** the same comparison in the two finished sets, where it isn't decided.

## Run it again

The commands and the data's sources follow with the rows. The program is `benchmarks/prior_study/ceiling.py`, the SVs' prediction from
their neighbours is `benchmarks/prior_study/tagging.py`.
