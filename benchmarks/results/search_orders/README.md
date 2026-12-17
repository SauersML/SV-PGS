# May the search's random orders stay inside runs of 1,024 records, or even keep panels of 32 together?

**Answer.** Not known yet. The question, the rule and what is expected were written before any fit was made.

## Why it matters

After the prior is learned, a fit is solved again in 64 random orders of the records, because linked records can share an effect in several ways
([mode_search](../mode_search/README.md)). Today an order moves a record anywhere inside its block of up to 8,192 records. If it moved it only inside fixed runs of
1,024 neighbours, all orders of all traits would use the same pieces of the genotypes and could share one pass over them.

A sweep takes its records 32 at a time, a panel, and needs the products of the records within each. If an order also kept the 32 neighbours of a panel together, and shuffled
only the panels of a run and the records inside each, all orders could use one set of products too.

## What is compared

30,000 people, 100,000 records in 35 million bases, so a run covers about 360,000 bases. Yes/no traits with 10, 20 and 50 % cases, six in all. Each is fitted once. From
its fitted prior the search is made four times: 64 orders inside blocks, 64 others inside blocks, 64 inside runs, and 64 with whole panels. Scores are compared in 5,000 new
people, beyond the covariates.

    uv run --with msprime==1.4.5 python -m benchmarks.many_traits cohort WORK
    uv run python -m benchmarks.search_orders WORK FOLDER TRAIT

## How it will be judged

Runs of 1,024 are good enough if

1. the scores of a search in runs are no further from those of the two searches in blocks than these are from each other, averaged over the traits, give or
   take a tenth of that distance, and
2. the mean difference in r2 with the genetic value, runs less the mean of the two in blocks, isn't below -.002.

Panels are judged by the same rule. (They were added before any search had run, in place of a second search in runs.)

The number of solutions, what they are worth by their weights and the evidence they add are shown beside it and decide nothing.

## What is expected

Both hold, for runs and for panels. Most linked pairs lie closer together than a tenth of a run, so few are parted by an edge. Two records on either side of an edge are always visited in the
same order, and that is where a loss would come from.

## What this can't show

- Regions with linkage over millions of bases, which these records don't have.
- Measured (quantitative) traits: only yes/no traits are fitted here.
