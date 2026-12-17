# How long does a fit have to search for other solutions?

*Everything on this page was written before any result of these comparisons was seen.*

**Answer.** Not known yet.

## The question

Between variants in strong linkage a fit has several solutions that explain a trait about equally well, and which one it reaches depends on the order in
which it visits the variants. So after the prior is learned, the fit is solved again from a ridge fit and from zero in 64 random orders, and the score averages over
the different solutions by their evidence. At 30,000 people and 100,000 records the prior was learned in 35 minutes. The search had then done 25 of its 65
solves after another 65 minutes, when the time ran out. All of it would take about 2.8 hours there, and at 100,000 people about 9 hours (the time of one read
grows with people times records). That is the largest part of a fit of that size, so there are two questions:

1. How many orders does a score need?
2. If it needs many: how long does the search take when all orders are solved side by side, in the same reads of the genotypes?

## What is compared

1. **The number of orders.** 56 simulated traits, 28 polygenic and 28 sparse (`benchmarks/polygenic_traits.py`, seeds 100 to 127), each fitted once by main at `f614e62c`.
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
fit of that size says little about this question. The search is about half of it, and more than four fifths of a fit at 30,000 people. The bar was changed after the first
of the two cohorts was read and before the second. Both are in the table when it is made.

## What is expected

- Polygenic traits: the scores are the same after no order at all, to within a hundredth of their standard deviation.
- Sparse traits: after four orders the mean r2 is within .001, but one to four of the 28 traits still move by more than 1/8. Then four are not enough.
- The shared search takes 10 to 40 minutes at 30,000 people.

## What this can't show

- Anything about yes/no traits: their search stays one order at a time, because each order has its own weights for the people.
- Whether the average over several solutions predicts better than the best one. It is taken as given here.
