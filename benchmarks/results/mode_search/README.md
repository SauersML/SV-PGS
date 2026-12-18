# How long does a fit have to search for other solutions?

<!-- version -->
*Made with f614e62c (2026-12-16), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Four random orders are not enough. For one trait at 30,000 people they give scores that differ from those after 64 orders by .16 of their standard deviation (at most .125 was allowed), and an r2 with the genetic value of .242 instead of .259. How many are enough is not known yet.

*The questions, the rule and what was expected were written before any result was seen. What was measured since stands under "What came out" and "Corrected".*

## What came out

**One trait, 30,000 people and 99,263 records,** 1,000 of them causal, fitted twice on the same kind of processor (AMD EPYC 9534, 16 cores) at `f614e62c`. Its heritability is .05,
of which .016 is left beside the covariates, since most of it lies between the three ancestries. A perfect score would have an r2 of .0196 with this trait:

| Orders | Solutions | Worth, by their weights | Search, seconds | Whole fit, seconds | r2, genetic value | r2, trait |
|---|---|---|---|---|---|---|
| 64 | 38 | 13.5 | 272 | 900 | .2588 | .00451 |
| 4 | 5 | 2.3 | 26 | 756 | .2423 | .00407 |

The scores correlate at .987. Their difference has .1595 of the standard deviation of the full fit's scores, and the rule allows .125. The five solutions are the first five of the 38. A short
search finds no wrong ones. It misses many that weigh about as much. By the rule below, four orders don't become the default.

## The question

Between variants in strong linkage a fit has several solutions that explain a trait about equally well, and which one it reaches depends on the order in
which it visits the variants. So after the prior is learned, the fit is solved again from a ridge fit and from zero in 64 random orders, and the score averages over
the different solutions by their evidence. At 30,000 people and 100,000 records that takes 272 of a fit's 900 seconds. So there are two questions:

1. How many orders does a score need?
2. If it needs many: how long does the search take when all orders are solved side by side, in the same reads of the genotypes?

## What is compared

1. **The number of orders.** 56 simulated traits, 28 polygenic and 28 sparse (`benchmarks/polygenic_traits.py` as it was at `13058112`, seeds 100 to 127), each fitted once by main at `f614e62c`.
   From the same fitted prior the search is made with 0, 1, 2, 4, 8, 16, 32 and 64 orders; the first ones are the same each time. Then one trait at 30,000 people and
   100,000 records with the full search, where the solutions found after the first four orders are counted.
2. **Side by side.** That same trait at 30,000 people with today's search and with the shared one, on the same kind of processor.

## How it will be judged

**Four orders become the default,** and the rest of the search goes away, if after four orders

- the mean r2 lies within .001 of that after 64 for both kinds of traits,
- no trait's scores differ from those after 64 orders by more than 1/8 of their standard deviation, which is what the 64 draws of a saved model resolve, and
- the trait at 30,000 people keeps to the same 1/8.

If four aren't enough but 8 or 16 are, the smallest number that is enough takes its place.

**Otherwise the shared search goes in,** if at 30,000 people it takes no longer than learning the prior did, gives the same scores to within the same 1/8, and needs no more
than one and a half times the memory.

**Why this is not the first bar.** The first one asked the shared search to save 58 seconds at 2,000 people and 10,000 records, half of what it had saved on an
older version of the package. Main has become faster there since: in the first of two such cohorts a fit takes 113 seconds, and the shared search saves 24 of them. But a
fit of that size says little about this question. The bar was changed after the first of the two cohorts was read and before the second. Both are in the table when it is
made.

## Corrected

This page first said that the search takes 2.8 hours at 30,000 people, 9 hours at 100,000, and more than four fifths of a fit. Those times came from a version of the package without its
present fast reads of the genotypes. Measured at `f614e62c`, all 65 solves take 272 seconds at 30,000 people, three tenths of the fit. At 100,000 people they are not measured.
The expectation of 10 to 40 minutes for the shared search was made from the old times too.

## What is expected

- Polygenic traits: the scores are the same after no order at all, to within a hundredth of their standard deviation.
- Sparse traits: after four orders the mean r2 is within .001, but one to four of the 28 traits still move by more than 1/8. Then four are not enough.
- The shared search takes 10 to 40 minutes at 30,000 people.

## What this can't show

- Anything about yes/no traits: their search stays one order at a time, because each order has its own weights for the people.
- Whether the average over several solutions predicts better than the best one. It is taken as given here.
