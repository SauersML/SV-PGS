# What must not change a score, and does it?

*The fits that count have not been run. The rules and expectations were written before any fit. Since then one other draw, number 1000, was run to try
the script; in one of four settings
other units and another order of the people moved the scores by most of their spread, in a fit that had not converged. After that all twelve settings,
ten draws, the change of the last digit and the count of converged fits apart were added. No rule and no expectation was changed.*

**Question.** Does a score stay the same when the data are written down differently, and nothing about the trait has changed?

**Compared.** The twelve settings of [correctness](../correctness/README.md), each with ten draws: 1,000 people in training and 500 to score, 600 records in
blocks of 10. No LD and strong LD, every record causal or one in twenty, quantitative traits of heritability .05 and .2, yes/no traits with 30% and 5%
cases. The public fit runs once on each draw as it is, and once after every change. All fits take the route over the samples, except in `the band's route`: which route a
fit takes by itself goes by the clock today, so two runs of the same call can differ by more than anything on this page.

| `kind` | The rule, for the largest change of any of the 500 scores |
|---|---|
| `rounding` | at most 1e-4 of the scores' spread. The fit does the same arithmetic in another order |
| `bounded` | at most .18 posterior standard deviations of that person. The fit may end at another state, but it certifies that it stopped within 1/128 nat of its optimum, and two such states are at most sqrt(2 x 2/128) apart |
| `measured` | none. The change says something about the trait; how far the scores move is the result |
| `wrong` | must break both rules, or the comparison notices nothing |

**Answer.** Not known yet.

## What is expected

1. All of `rounding` holds: the same run again, saved and loaded, one thread, another last digit in the
   trait of half the people, people in another order, the other allele counted, other units of the trait
   (cases and controls exchanged for a yes/no trait), covariates in other units and given twice, records that don't vary.
2. `records in another order`, `another seed` and `the band's route` hold where a trait has one optimum. With one record in twenty causal and strong LD
   there can be several, and then the certificate holds for each of them and the scores still differ. That would be a limit of the certificate, and it
   counts as broken here.
3. `beside a trait of noise` and `twice in a group` break the rule. Traits fitted together share a start and a lattice, and earlier fits have shown
   differences between a trait alone and in a group.
4. `exact copies of records` should hold: how often a site is written down says nothing about its effect. It is not known whether it does.
5. `near copies` (r about .99, one per block) and `records of noise` (10% more records) move the scores by less than one posterior standard deviation
   and don't change r2 by more than .01 on average.
6. `the trait given to other people` leaves a trait without signal. The variance of the highest evidence is then zero in about half of the traits, and
   SV-PGS tends to learn less than that. So in at least half of them the scores' spread falls below a tenth of what it was.

| Column of `changes.tsv` | |
|---|---|
| `largest_of_spread`, `root_mean_square_of_spread` | the change of the 500 scores over their standard deviation |
| `largest_in_deviations` | the largest change of a person's score over its posterior standard deviation |
| `holds` | whether the rule of its `kind` holds |
| `spread_changed` | the scores' standard deviation after the change over the one before |
| `r2`, `r2_changed` | squared correlation with the true genetic values, before and after |
| `converged`, `converged_changed` | whether each of the two fits says it converged |

One record, records without LD, and few records with LD have exact answers in `tests/test_exact_posterior.py`, against sums over the whole prior and long
Gibbs runs. They are not repeated here.

**Again:** `uv run python benchmarks/harmless.py OUT --draws 0 10 --at-once 8`
