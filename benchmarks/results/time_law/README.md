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
