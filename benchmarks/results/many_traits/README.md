# Are many yes/no traits of the same people as good when fitted at once, and how much cheaper?

*The first fits are running. This page was written before any of them was read, except for how r2, slope and `apart` are measured: after the first
lone fits, that was changed to the scores beyond the covariates, as everywhere else in these results. Before, two populations' difference, about which
the data say little, counted too. The rows made before are measured again from their saved scores.*

**Question.** A biobank has the same people's genotypes for hundreds of diseases. Fitted one after another, each disease reads all genotypes again
and again for itself. As one job, each still has its own fit, with its own weights and its own missing people, but the fits wait for each other before
they read, and one read answers all of them. Does every trait get the scores it gets alone, and what does it then cost?

**Compared.** 32 simulated traits of the same 30,000 people with 100,000 records, a chromosome of 35 megabases. In turn, 5, 10, 20 and 50% are cases.
1% of the records have an effect, and all of them together explain 10% of the liability. Traits 0 to 7 are fitted alone and as one job of eight, then
all 32 as one job. Each fit searches for other solutions with 4 random orders instead of the package's 64. The scores are compared in 5,000 other
people.

## How it will be judged

1. Each trait's scores differ from those of its fit alone by at most 1/8 of their spread (`apart`, root mean square over the new people, both beyond the covariates).
2. r2 is not lower by more than .001 on average over the eight traits.
3. One failed trait stops no other and is named as failed.
4. The cost is `core_hours_a_trait`. Fits are compared only on the same processor and the same commit.

Traits stay together only if 1 to 3 hold. If 1 fails for a trait whose search ended in another solution, both fits' evidence is compared before
anything else is blamed.

## What was expected

| Traits in the job | Seconds, 16 cores | Core-hours a trait |
|---|---|---|
| 1 | 1,300 | 5.8 |
| 8 | 4,000 | 2.2 |
| 32 | 12,400 | 1.7 |

The first row is a measured fit of another trait with 10% cases (`84a23460`, 1,269 s). The others add up its parts: the statistics before the fit
once for all, a sweep at .45 and .3 of its price alone, the products of the curvature at .3 and .2, no saving in the correlations within a panel, and
15% for waiting. The least certain part is the learning of the prior, which every fit does for itself on its share of the cores.

`apart` is expected below .02 and the mean difference in r2 below .0005, because the updates are the same but for rounding. One or two of the eight may
be further apart, if rounding leads their search to another solution.

## Tried and dropped

**Keeping a panel's correlations while a trait's weights move.** A sweep needs the products of the records within each panel of 32, and they change with the weights. The
idea was to keep them as long as no person's weight had moved against another's by more than a 32nd, because then the steps are provably still good. In two fits with 15,000
people and 30,000 records (`d0df6722`) that was hardly ever so: they would have been formed again at 79 of 82 moves for a trait with 10 % cases, and at all 16 for one with
5 %. The typical move changes some person's weight by 15 % and 70 %. With a bound of .1 it would be 52 of 82 and 15 of 16, with .3 it would be 25 and 12, but then nothing says the
steps are still good. So the products are formed once for each move, as before.

## What this can't show

- Traits with 1% cases.
- 100,000 people or a million records.
- Whether traits could also learn from each other. Here they share only the work.

## Again

The first fits, alone and eight at once, are made with `d0df6722`. There, correlations within a panel are computed in a way that is about four times as slow
for one trait and as fast as before for eight. So those seconds of the lone fits don't count for the cost, and lone fits with a later commit will replace them.

    uv run --with msprime==1.4.5 python -m benchmarks.many_traits cohort WORK
    uv run python -m benchmarks.many_traits fits WORK 0 1      # and 1 1 to 7 1
    uv run python -m benchmarks.many_traits fits WORK 0 8
    uv run python -m benchmarks.many_traits fits WORK 0 32
