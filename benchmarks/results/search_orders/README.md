# May the search's random orders stay inside runs of 1,024 records, or even keep panels of 32 together?

**Answer.** By accuracy yes, by the scores themselves no, as far as three of the six planned traits can tell. With orders inside runs or with whole panels r2 changed by +.001 and
+.000 on average. But for one trait both found 16 solutions where orders of whole blocks found about 40, and its scores moved two to three times as far as from one draw of 64 orders to
the next. So by the rule set beforehand they aren't an equal replacement.

*The question, the rule and what was expected were written before any fit was made.*

## Why it matters

After the prior is learned, a fit is solved again in 64 random orders of the records, because linked records can share an effect in several ways
([mode_search](../mode_search/README.md)). Today an order moves a record anywhere inside its block of up to 8,192 records. If it moved it only inside fixed runs of
1,024 neighbours, all orders of all traits would use the same pieces of the genotypes and could share one pass over them.

A sweep takes its records 32 at a time, a panel, and needs the products of the records within each. If an order also kept the 32 neighbours of a panel together, and shuffled
only the panels of a run and the records inside each, all orders could use one set of products too.

## What was compared

30,000 people, 100,000 records in 35 million bases, so a run covers about 360,000 bases. Six yes/no traits were planned; three ended within the time. Each is fitted once. From
its fitted prior the search is made four times: 64 orders inside blocks, 64 others inside blocks, 64 inside runs, and 64 with whole panels. Scores are compared in 5,000 new
people, beyond the covariates.

## What came out

r2 is with the genetic value. "Worth" is how many equally weighted solutions the found ones amount to.

| Trait | Cases | Orders inside | Solutions | Worth | Evidence, nats | r2 |
|---|---|---|---|---|---|---|
| 1 | 10 % | blocks | 38 | 14.7 | 2.4 | .2167 |
| | | blocks, others | 42 | 18.5 | 2.5 | .2222 |
| | | runs | 16 | 3.0 | .6 | .2230 |
| | | panels | 16 | 3.0 | .6 | .2230 |
| 5 | 10 % | blocks | 63 | 20.1 | 3.9 | .2781 |
| | | blocks, others | 59 | 23.2 | 4.2 | .2758 |
| | | runs | 60 | 19.9 | 4.1 | .2759 |
| | | panels | 59 | 21.4 | 4.4 | .2746 |
| 2 | 20 % | any | 1 | 1.0 | 0 | .3459 |

How far apart the scores are, as a share of their spread:

| Trait | Blocks and other blocks | Blocks and runs | Blocks and panels |
|---|---|---|---|
| 1 | .056 | .137 and .104 | .137 and .104 |
| 5 | .029 | .037 and .028 | .063 and .053 |
| 2 | 0 | 0 | 0 |
| mean | **.028** | **.051** | **.059** |

1. The scores may be no further apart than two searches in blocks are, give or take a tenth: at most .031. **Missed**, by runs and by panels.
2. The mean difference in r2 may not be below -.002. **Met**: +.0008 for runs, +.0004 for panels.

**Expected:** both conditions hold for both. The first doesn't, because of trait 1. Why runs find fewer solutions there and not for trait 5 isn't known.

`searches.tsv` and `distances.tsv` have all numbers, with the seconds of each search.

## What this can't show

- Whether the mean over many traits looks the same. Three are few, one of them has a single solution however it is searched, and the first condition fails on one trait alone.
- Regions with linkage over millions of bases, which these records don't have.
- Measured (quantitative) traits: only yes/no traits are fitted here.

## Making it again

The commit isn't part of the main branch, since only this experiment needs the other kinds of orders.

    git fetch origin tag experiment/search_orders/32aaeb7b && git checkout experiment/search_orders/32aaeb7b
    uv run --with msprime==1.4.5 python -m benchmarks.many_traits cohort WORK
    uv run python -m benchmarks.search_orders WORK FOLDER TRAIT

A trait takes one to two hours on 16 cores once it is fitted, and the fit itself from 10 minutes to several hours.
