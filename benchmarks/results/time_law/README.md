# What drives the time and memory of a fit, and can small fits predict a large one?

*Written before any fit of this folder. The two large fits in `predicted_runs.tsv` were running, and `seen` says what was known of them.
The rounds of `a` had ended a few minutes before, which was seen only afterwards; its search for other solutions was still running.*

**Question.** A fit reads the genotypes, then goes round between the means of the effects, the curvature of the evidence and the prior,
and at the end searches for other solutions. How do the seconds of each part grow with the people, the records, the width of the LD, the
share of causal records, the traits and the cores? If fits of a few minutes give that law, it says what a large fit will take. Where a large
fit takes longer than the law says, there is a cost that nobody knows.

**Two layers.** The seconds of a part are how often it does something times what doing it once costs. The cost of one time should depend on
sizes alone, and is fitted from the small fits. How often depends on the trait and on the path of the search, and is counted.

| Part | Counted | What one time should cost |
|---|---|---|
| reading and LD | once | people x records x width |
| curvature: the factor of the LD | forms | records x width^2, no people |
| curvature: its solves | forms x products x columns | records x width x columns, no people |
| curvature: products with the genotypes | products | people x records x columns |
| means | sweeps | records x width, and a smaller part people x records |
| prior | objectives | records, no people |
| search for other solutions | 65 solves and their sweeps | as for the means |

**What is expected to fail.** (1) The LD of more people is wider, because a correlation counts as LD from a limit that falls as 1/people, so
the parts "without people" grow with them all the same. (2) The factor of one and the same matrix has taken 12 to 33 s within a single fit.
(3) More signal needs more sweeps and more forms, so the counts grow with the people.

## Design

- **One cohort**, simulated as in `speed_100k`, with the same density of records: 40,000 people and 5,000 more to be scored, 40,000 records.
  Smaller sizes are its first people and its first records, so nothing but the size changes.
- **From one middle size, one knob at a time:** 10,000 people, 10,000 records, LD blocks at most 2,048 wide, 1% causal, one quantitative trait,
  two cores. People 2,500 to 40,000, records 2,500 to 40,000, width 512 to 8,192, causal share 0.1% to 10%, traits 1 to 8, cores 1 to 16.
  The heritability is 0.25 for each 100,000 records, so a causal record explains as much at every size: people x explained variance of one is
  2.5 at the middle size, and in the large fits 1.5 and 5.
- **Four random orders** in the search for other solutions instead of 64. What one costs is the question here.
- **Each fit gives three answers:** its accuracy in the people held out, its seconds by part with the counts, and whether it was accepted.
- **All of one knob on one machine**, one fit after the other, upwards for one trait and downwards for the next. Three traits each.

## The rule, fixed before the first fit

The law of a part is a product of powers of the knobs, by least squares on the logarithms, from the fits with at most 20,000 people and
20,000 records and one knob moved. It holds if it is within 25% of three sizes that had no part in it: 40,000 people, 40,000 records, and both at
once. For the large fits, a part outside `low` to `high` is a miss: the page then names the cause or says that it is unknown. Wrong predictions
stay in the table.

## Where the two predictions came from

**30,000 people: 900 s predicted, 894 s observed. This is a weaker success than it looks.**
- *Seen before:* the reading (108 s) and seven rounds, 172 of the 458 s of all rounds.
- *Copied, not derived:* how the rest of the path goes. The same trait had been fitted before by an older version (b68b8537), and the prediction
  took over its number of forms (11, one of them on about 940 columns) and its one long plan of the prior.
- *Counted:* the search for other solutions, 65 solves of 0.9 s and nine sweeps of 0.45 s each.
- *Errors that cancelled:* the rounds took 28 s more than predicted and the search for other solutions 44 s less.

So the 900 s show that the same trait takes the same path twice. They say little about a trait or a size that nobody has fitted.

**100,000 people: the same recipe with less to copy.** Only four rounds were seen, and no finished fit of this size gave a path. Three assumptions
carry it, and each can fail by itself:
- *A sweep costs what it costs at 30,000 people.* That holds for a sweep over the stored LD. A sweep over the genotypes reads the people:
  0.60 s at 30,000 and 0.91 s at 100,000 (84a23460). The search for other solutions used the first kind of cost.
- *The prior's plans cost the same at both sizes*, because no people occur in them. Their number may still grow with the people.
- *About 22 forms.*

## Why the same factor takes 1 s one time and 26 s another

**Our own threads wait for each other. When two of them share a processor, all the others compute in vain until those two are done.** This is the
second thing that was expected to fail, and it has a cause and a repair.

One band of three blocks of 3,333 records was factored again and again on 16 processors, one thing changed at a time (`factor.tsv`, summary in
`factor_arms.tsv`). The determinant was the same every time, so the quick ones did the whole work. On an EPYC 7763 with other programs on the
machine, 12 factors in each cell, median and slowest in seconds:

| | nothing beside it | beside one busy program | beside two |
|---|---|---|---|
| as in a fit, 15 threads | 1.6 (26) | 20 (31) | 22 (30) |
| 15 threads, each kept on a processor of its own | 1.1 (1.5) | 1.2 (3.6) | 1.6 (2.7) |
| 8 threads | 1.3 (2.0) | 1.4 (5.4) | 1.5 (3.9) |
| 4 threads | 2.0 (2.2) | 2.0 (2.1) | 2.0 (2.4) |
| 1 thread | 4.5 (4.9) | 4.5 (4.9) | 4.5 (5.0) |
| 16 threads, one for each processor | 11 (30) | 25 (36) | 24 (35) |

- *Where the time goes:* into LAPACK's Cholesky step, `spotrf`. In it the threads wait for each other many times a call, and they compute while they wait.
- *Who takes the processors:* mostly we do. In the slowest factor with nothing beside it (26 s) our threads together waited 28 s for a processor, while
  all other programs used 2.8 s on our 16. That two threads shared one is concluded from this, not seen directly.
- *What it is not:* new memory, a parallel loop right before the factor, or how the waiting threads go to sleep. None of these removed the slow ones.
- *On a quieter machine* (EPYC 7702, 25 factors in each setting) the median was 1.4 s, and still single factors took up to 11 s, nearly all in the first rounds.

**What a whole fit loses** depends on the machine. Of three fits with 30,000 people and 100,000 records, measured against as many of their own quickest factors, one
lost 22 of 894 s, one 277 s, and one 616 of 2,595 s. The last two are upper limits, because other programs ran on the machine as well.

*Limits.* The band is made up. Its LD is so strong that the first attempt at each factor fails and a second one is made, so a factor here is two
attempts; the fits needed one. Only one width was measured.

*Again.* The factor and its script have left main, since the curvature no longer factors a band. The last commit with both is `4468c180`:

    git checkout 4468c180
    uv run python -m benchmarks.factor_spread --rounds 25 > factor.tsv
