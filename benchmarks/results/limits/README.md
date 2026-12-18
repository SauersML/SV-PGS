# How far is each part of a fit from what the hardware can do?

<!-- version -->
*Made with 2d45d552 (2026-12-17), the newest of 8 versions here.*
<!-- /version -->

**Answer.** Far. A whole fit of a measured trait takes about 16 times as long as 16 processors need to move its bytes and do its arithmetic, by an estimate that is good to a factor of two.
Most of the time above the limit goes into the draws of the effects and what surrounds them, then into the products with the genotypes, the tables of the records' products and reading the
genotypes. On a graphics card the products are within 3 times their limit; the draws are 37 times above it for 100 traits and 310 times for one.

A part's limit is the longer of two times: its bytes over the bandwidth of where they come from, and its instructions over what the machine can do in a second. The ratio is the measured time over the limit.
The goal for each part of a read is a ratio of 3.

**What is measured and what is counted.** The seconds are measured, on busy machines and with the commit in `limits.tsv` behind each. The bytes and instructions are counted from the code and the size of the
genotypes in memory, by hand: 6.31 GB for a million records of 100,000 people, 60 % of the records with a minor allele below 1 %. No counter of the processor has confirmed them yet. Three things to know:

- The machine of the limit is one kind of processor, an EPYC 7702, and the times come from others. An EPYC 9534 can do more, so its true ratios are higher than those shown.
- The million-record table joins three measurements: the fit's own times for reading, Stage 0, learning and sampling; a read split into its parts; and a table's time, which was measured over three pieces. A fit
  has 65 rounds of learning, which read an eighth of the genome each but for the first, so 10 whole reads with 8 chains, and then 10 whole reads with 32 chains. A read passes ten times over each piece.
- That fit had not settled after its 65 rounds, and the commit of the split read is not the fit's. Since then a law begins on a tenth of the genome, so a fit of a million records that settles at the first try
  learns in 4.9 whole reads, by the code (40277262), and not in 10.

**A row addition** is the unit of the products: one person's (or one shared row's) numbers for all chains, added to another row. For a million records it is taken as 4e9; the memory that the genotypes take says it lies between
2.1e9 and 6.3e9. A visit of a record in the draws
reads its line of 1,024 products, 2 bytes each, and about 300 bytes of its own, and takes about 500 instructions of 32 bytes; for a yes/no trait about 1,200. A read makes eleven visits: ten passes and the trades
between neighbours. The limit of the genotypes from the disk is their unpacking, 10 s for a million records, which was measured by itself on 16 threads and is written as instructions. The sum of the parts of a read is not a whole read: the parts are medians.

## A measured trait, 100,000 people and a million records, 16 processors

<!-- measured 1000000 processors -->
| Part | Chains | GB read | GB written | Vector instructions, billions | Limited by | Limit, s | Measured, s | Ratio | Times in a fit | Seconds in a fit | As planned, s (calculated) | Next step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Genotypes from the disk |  | 7.5 | 0 | 800 | instructions | 10 | 68.1 | 6.8 | 1 | 68 | 68 | unpacking and packing in compiled loops (d4816e2e, 9f010044), not timed yet |
| Sums with covariates and trait |  | 6.3 | 0 | 24 | instructions | 0.3 | 11.8 | 39 | 2 | 24 | 24 | together with the reading |
| Tables of the records' products |  | 6.3 | 1.1 | 240 | instructions | 3 | 68 | 23 | 1 | 68 | 68 | count pairs of rows, not people |
| Learning: way back X'r | 8 | 6.3 | 0.06 | 8 | bytes, memory | 0.12 | 2.48 | 20 | 10 | 25 | 25 | one pass over the people for these three (`handed_over`), not timed in a fit yet |
| Learning: forward X d | 8 | 6.3 | 0 | 8 | bytes, memory | 0.12 | 1.46 | 12 | 10 | 15 | 15 | one pass over the people for these three (`handed_over`), not timed in a fit yet |
| Learning: residuals | 8 | 9.4 | 3.1 | 0.5 | bytes, cache | 0.039 | 1.97 | 50 | 10 | 20 | 20 | one pass over the people for these three (`handed_over`), not timed in a fit yet |
| Learning: draws | 8 | 207 | 0 | 44 | bytes, cache | 0.65 | 11.25 | 17 | 10 | 112 | 112 | all chains in one instruction; more threads than chains |
| Learning: around the draws | 8 | 1.3 | 2.3 | 1 | bytes, memory | 0.071 | 6.41 | 91 | 10 | 64 | 64 | no copies, no Python between pieces |
| Learning: the law's own steps, by difference |  | 0.1 | 0.1 | 10 | instructions | 0.12 | 70.9 | 567 | 1 | 71 | 71 | a profile |
| Sampling: way back X'r | 32 | 6.3 | 0.25 | 32 | instructions | 0.4 | 5.17 | 13 | 10 | 52 | 22 | one pass over the people for these three (`handed_over`), not timed in a fit yet |
| Sampling: forward X d | 32 | 6.3 | 0 | 32 | instructions | 0.4 | 3.46 | 8.6 | 10 | 35 | 12 | one pass over the people for these three (`handed_over`), not timed in a fit yet |
| Sampling: residuals | 32 | 38 | 12 | 2 | bytes, cache | 0.16 | 3.66 | 23 | 10 | 37 | 20 | one pass over the people for these three (`handed_over`), not timed in a fit yet |
| Sampling: draws | 32 | 826 | 0 | 176 | bytes, cache | 2.6 | 29.11 | 11 | 10 | 291 | 93 | all chains in one instruction |
| Sampling: around the draws | 32 | 4.2 | 5.2 | 4 | bytes, memory | 0.18 | 7.53 | 41 | 10 | 75 | 38 | no copies, no Python between pieces |
| Digest of the files, journal, results |  | 7.5 | 0 | 8 | bytes, memory | 0.15 | 15.3 | 105 | 1 | 15 | 15 | a profile |
| **Together, in a fit** | | | | | | **61** | | **16** | | **971** | **665** | |
<!-- /measured 1000000 processors -->

**As planned** is a calculation, not a measurement: sampling with 16 chains and 2 + 4 reads in place of 32 chains and 10 reads, each read as long as one with 16 chains took (11dfdba0), everything else as it is.
Whether so few reads are accurate enough is being measured.

## A measured trait, 100,000 people and 100,000 records, 16 processors

The whole fit took 81.0 seconds, with 7.7 of the 16 processors at work on average. It settled in its first 65 rounds.

<!-- measured 100000 processors -->
| Part | Chains | GB read | GB written | Vector instructions, billions | Limited by | Limit, s | Measured, s | Ratio | Times in a fit | Seconds in a fit | Next step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Genotypes from the disk |  | 0.75 | 0 | 80 | instructions | 1 | 5.8 | 5.8 | 1 | 5.8 | as above |
| Sums with covariates and trait |  | 0.63 | 0 | 2.4 | instructions | 0.03 | 1.75 | 58 | 2 | 3.5 | together with the reading |
| Tables of the records' products |  | 0.63 | 0.11 | 24 | instructions | 0.3 | 5.8 | 19 | 1 | 5.8 | count pairs of rows, not people |
| Way back X'r, all 20 reads | 8, 32 | 13 | 0.3 | 40 | instructions | 0.5 | 13.3 | 27 | 1 | 13 | one pass over the people for these three (`handed_over`), not timed in a fit yet |
| Forward X d, all 20 reads | 8, 32 | 13 | 0 | 40 | instructions | 0.5 | 5.6 | 11 | 1 | 5.6 | one pass over the people for these three (`handed_over`), not timed in a fit yet |
| Residuals, all 20 reads | 8, 32 | 47 | 16 | 2.5 | bytes, cache | 0.2 | 4.1 | 21 | 1 | 4.1 | one pass over the people for these three (`handed_over`), not timed in a fit yet |
| Draws, all 20 reads | 8, 32 | 1033 | 0 | 220 | bytes, cache | 3.2 | 23.6 | 7.3 | 1 | 24 | all chains in one instruction |
| A piece's table from its products, all 20 reads |  | 8.2 | 2.1 | 1 | bytes, cache | 0.032 | 1.0 | 31 | 1 | 1 | keep it, or only its rows that act |
| Outside the kernels, digest and journal in it |  | 2.4 | 0.1 | 3 | bytes, memory | 0.049 | 18.3 | 373 | 1 | 18 | a profile |
| **Together, in a fit** | | | | | | **5.9** | | **14** | | **81** | |
<!-- /measured 100000 processors -->

## Eight traits together, 100,000 records

One read of the sampling, 32 chains a trait. The seconds are the middle of 36 and 50, from two runs. What the 256 chains hold for the people is 307 MB and stays in no cache, so all of it counts as memory traffic.

<!-- 8 measured 100000 processors -->
| Part | Chains | GB read | GB written | Vector instructions, billions | Limited by | Limit, s | Measured, s | Ratio | Times in a fit | Seconds in a fit | Next step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A read of the sampling, 8 traits | 256 | 73 | 28 | 181 | instructions | 2.3 | 43 | 19 |  | 43 | people in tiles that stay in the cache, both products in one pass |
<!-- /8 measured 100000 processors -->

## What a yes/no trait has in place of these, a million records

Its tables are at its own people's weights. The time of the draws is calculated from 2.0 microseconds a visit, measured on real haplotypes with .5 to 20 % cases, for 8 chains on 8 processors and 32 on 16. In 7 of 24
groups of records a visit took more than a hundred, because the likelihood was not written anew there as a fit does; they are left out. No whole fit of a yes/no trait has been timed with this draw.

<!-- yes/no 1000000 processors -->
| Part | Chains | GB read | GB written | Vector instructions, billions | Limited by | Limit, s | Measured, s | Ratio | Times in a fit | Seconds in a fit | Next step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tables at the people's weights, a trait |  | 6.3 | 1.1 | 240 | instructions | 3 | 75 | 25 | 3 | 225 | traits with nearly the same weights share them |
| Learning: draws of a read | 8 | 207 | 0 | 106 | instructions | 1.3 | 20 | 15 | 10 | 200 | one loop for all points (ee91532d), not timed yet |
| Sampling: draws of a read | 32 | 826 | 0 | 422 | instructions | 5.3 | 40 | 7.6 | 10 | 400 | the same |
<!-- /yes/no 1000000 processors -->

## Graphics cards, a read of ten passes

98,304 records of made-up people, one chain a trait, four pieces at once and a law of 136 nodes, where fits have about 20. The limits are the data sheet's, and the table's "instructions" are 8 numbers in single
precision or 64 in half. No whole fit of this size has been timed on a card. The seconds of the last three rows are calculated: tables and packing from the 7.44 s that both took together, the yes/no tables from one product.

<!-- measured 98304 v100 -->
| Part | Chains | GB read | GB written | Vector instructions, billions | Limited by | Limit, s | Measured, s | Ratio | Times in a fit | Seconds in a fit | Next step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Draws | 1 | 2 | 0 | 0.54 | bytes, memory | 0.0022 | 0.694 | 310 |  | 0.69 | columns that share a table read its rows together |
| Decoding | 1 | 2.5 | 20 | 0 | bytes, memory | 0.025 | 0.0713 | 2.9 |  | 0.071 | none |
| Way back X'r | 1 | 20 | 0 | 0.31 | bytes, memory | 0.022 | 0.0385 | 1.8 |  | 0.038 | none |
| Forward X d | 1 | 20 | 0 | 0.31 | bytes, memory | 0.022 | 0.0573 | 2.6 |  | 0.057 | none |
| Residuals | 1 | 0.067 | 0.029 | 0 | bytes, memory | 0.00011 | 0.0037 | 35 |  | 0.0037 | none |
| Draws | 100 | 2 | 0 | 54 | instructions | 0.062 | 2.27 | 37 |  | 2.3 | columns that share a table read its rows together |
| Decoding | 100 | 2.5 | 20 | 0 | bytes, memory | 0.025 | 0.0714 | 2.9 |  | 0.071 | none |
| Way back X'r | 100 | 20 | 0 | 31 | instructions | 0.035 | 0.0826 | 2.4 |  | 0.083 | none |
| Forward X d | 100 | 20 | 0 | 31 | instructions | 0.035 | 0.0531 | 1.5 |  | 0.053 | none |
| Residuals | 100 | 6.7 | 2.9 | 0 | bytes, memory | 0.011 | 0.0232 | 2.2 |  | 0.023 | none |
| Tables of everybody for two layouts, once a fit | 100 | 39 | 0 | 118 | instructions | 0.13 | 1.5 | 11 |  | 1.5 | each pair once, whole numbers without doubles |
| Genotypes packed and sent, kernels compiled, once a fit | 100 | 2.5 | 2.5 | 0 | bytes, memory | 0.0055 | 5.94 | 1082 |  | 5.9 | the three apart |
| Tables of 100 yes/no traits at their own weights | 100 | 0 | 0 | 15800 | instructions | 18 | 42.2 | 2.4 |  | 42 | arithmetic is the limit: another way to calculate |
<!-- /measured 98304 v100 -->

A million records on a newer card, the limit alone:

<!-- measured 1000000 a100 -->
| Part | Chains | GB read | GB written | Vector instructions, billions | Limited by | Limit, s | Measured, s | Ratio | Times in a fit | Seconds in a fit | Next step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A read | 8 | 6.3 | 0.06 | 57 | instructions | 0.047 |  |  |  |  | to be measured |
| A read | 32 | 6.3 | 0.25 | 226 | instructions | 0.19 |  |  |  |  | to be measured |
<!-- /measured 1000000 a100 -->

## Which steps leave processors idle, a million records

A fit of a measured trait of 100,000 people with a million records keeps 7.8 of its 16 processors busy (2d45d552 on an EPYC 9534). With all 16 at work the same work would take about 235 seconds instead of 481,
by calculation. Other programs on the machine don't take the processors: while it learned and sampled, the fit's threads waited 0.3 seconds in all for one. They make each processor slower. The same fit, with the same scores to the last digit, took

- **481 seconds** at a load of 43 to 76 on the machine's 128 cores, and
- **593 seconds** at a load of 82 to 97.

So a time counts only with the processor and the load beside it, and a gain only from two versions in turns on one machine.

| Step | Seconds | Processors busy, of 16 | Instructions, billions | Instructions a cycle |
|---|---|---|---|---|
| Reading and packing the genotypes | 39.2 | 8.3 | 2402 | 2.06 |
| Digest of the store | 11.8 | 1.1 | 37 | 1.15 |
| Sums with covariates and trait, and the screening before the fit | 14.3 | 8.5 | 565 | 1.73 |
| Learning: draws | 27.8 | 7.7 | 1865 | 2.36 |
| Learning: way back X'r | 11.0 | 13.7 | 820 | 2.15 |
| Learning: forward X d | 4.0 | 11.0 | 484 | 3.36 |
| Learning: residuals | 4.7 | 10.5 | 579 | 3.39 |
| Learning: tables of the records' products | 20.6 | 13.3 | 1802 | 1.82 |
| Learning: correlations with the steps | 2.2 | 5.9 | 113 | 2.57 |
| Learning: between the loops | 27.3 | 1.0 |  |  |
| Sampling: draws | 148.7 | 10.4 | 13361 | 2.34 |
| Sampling: way back X'r | 24.6 | 14.0 | 1270 | 1.46 |
| Sampling: forward X d | 17.4 | 12.3 | 2024 | 2.75 |
| Sampling: residuals | 24.7 | 8.8 | 1268 | 1.64 |
| Sampling: correlations with the steps | 4.0 | 5.7 | 232 | 3.05 |
| Sampling: between the loops | 51.3 | 1.0 |  |  |

Processors busy are the processor seconds of the fit during a step over the step's seconds. The draws of a chain have one thread, and a fit leaves one processor free, so 8 chains can't keep more than 8 busy.
Between the loops one thread works alone. About 13 seconds of measuring lie there too and are left out. Instructions are those outside the system, counted by the processor in one call of a loop out of eight.
It is one fit of one trait, and the numbers are in `busy.tsv`.

## Making it again

`parts.tsv` holds what was counted and measured, `machines.tsv` the speeds. `limits.tsv` and the tables above come from

    python -m benchmarks.summarize limits
