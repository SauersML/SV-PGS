# What must not change a score, and does it?

<!-- version -->
*Made with 2ba1e8b8 (2026-12-17), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Question.** Does a score stay the same when the data are written down differently, and nothing about the trait has changed?

**Answer.** Yes, where the fit converged: of 738 such comparisons 733 stay within 1e-4 of the scores' spread, and the largest change is .15% of it. Where the fit
did not converge (38 of 120), one in twelve moves further, up to 25%. Records given twice are different: every copy gets an effect of its own, which moves
someone's score by more than the allowed .18 posterior standard deviations in 33 of 73 converged fits and costs .003 in r2 on average.

**Compared.** The twelve settings of [correctness](../correctness/README.md), each with ten draws: 1,000 people in training and 500 to score, 600 records in
blocks of 10. No LD and strong LD, every record causal or one in twenty, quantitative traits of heritability .05 and .2, yes/no traits with 30% and 5%
cases. The public fit runs once on each draw as it is, and once after every change. All fits are of ecf34d31. It still had a second route, over the LD of neighbouring records (`the band's route`); a fit has one
way now, over the genotypes. "Converged" means that the search for the prior ended by its own criterion; since 2ba1e8b8 the package also asks that it
tried every penalty weight.

| `kind` | The rule, for the largest change of any of the 500 scores |
|---|---|
| `rounding` | at most 1e-4 of the scores' spread. The fit does the same arithmetic in another order |
| `bounded` | at most .18 posterior standard deviations of that person. The fit may end at another state, but it certifies that it stopped within 1/128 nat of its optimum, and two such states are at most sqrt(2 x 2/128) apart |
| `measured` | none. The change says something about the trait; how far the scores move is the result |
| `wrong` | must break both rules, or the comparison notices nothing |

## What was found

How often each rule holds, and the median and largest change: of the scores' spread for `rounding`, in posterior standard deviations of the person for the rest.

| Change | both fits converged | | | one or both did not | | |
|---|---|---|---|---|---|---|
| | holds | median | largest | holds | median | largest |
| again | 82 of 82 | 0 | 0 | 38 of 38 | 0 | 0 |
| saved and loaded | 82 of 82 | 0 | 0 | 38 of 38 | 0 | 0 |
| one thread | 82 of 82 | 0 | 0 | 38 of 38 | 0 | 0 |
| the last digit of the trait | 82 of 82 | 2e-12 | 3e-5 | 33 of 38 | 8e-12 | 0.11 |
| people in another order | 81 of 82 | 4e-12 | 1.5e-3 | 31 of 38 | 2e-11 | 0.25 |
| the other allele counted | 81 of 82 | 3e-8 | 1.5e-4 | 34 of 38 | 3e-8 | 0.027 |
| other units | 81 of 82 | 5e-12 | 1.5e-3 | 31 of 38 | 4e-11 | 0.08 |
| covariates in other units, and twice | 80 of 82 | 2e-12 | 1.3e-3 | 32 of 38 | 2e-11 | 0.067 |
| records that don't vary | 82 of 82 | 0 | 0 | 38 of 38 | 0 | 0 |
| records in another order | 74 of 78 | 9e-4 | 0.77 | 34 of 42 | 2e-3 | 3.5 |
| another seed | 78 of 82 | 1e-7 | 0.74 | 34 of 38 | 6e-6 | 1.7 |
| the band's route | 81 of 82 | 3e-3 | 1.2 | 38 of 38 | 0 | 0.13 |
| beside a trait of noise | 81 of 81 | 5e-12 | 0.044 | 38 of 39 | 6e-11 | 1.6 |
| twice in a group | 82 of 82 | 1e-12 | 3e-3 | 38 of 38 | 6e-12 | 0.11 |
| exact copies of records | 40 of 73 | 0.17 | 2 | 28 of 47 | 0.16 | 5.2 |
| near copies of records | no rule | 0.15 | 1.2 | no rule | 0.2 | 2.9 |
| records of noise | no rule | 0.28 | 0.96 | no rule | 0.38 | 24 |
| the trait given to other people | no rule | 2 | 2.7e+04 | no rule | 2.9 | 6.5 |
| the trait's sign lost | must not | 3.8 | 15 | must not | 5.9 | 13 |

- **Fits with more than one optimum.** Between converged fits, all four breaks of `records in another order` and two of the four of `another seed` are
  quantitative traits with one causal record in twenty, strong LD and heritability .2. The other two are the yes/no form of that and a trait with every record causal.
  r2 moves by .025 at most there. In two yes/no traits that did not converge the other order loses far more: .397 to 0 and .641 to .499.
- **Copies.** A near copy moves the scores as much as an exact one, so nothing jumps where two records become the same. Without LD a tenth more records of either
  kind costs .002 to .018 in r2: copies double the variance the prior gives to a site.
- **No signal.** With the trait given to other people the scores' spread falls below a tenth of what it was in 93 of 120.

## What was expected

Written before any fit; the outcome in italics. One other draw, number 1000, had been run to try the script. After it all twelve settings, ten draws, the change of
the last digit and the count of converged fits apart were added, and no rule or expectation was changed.

1. All of `rounding` holds: the same run again, saved and loaded, one thread, another last digit in the
   trait of half the people, people in another order, the other allele counted, other units of the trait
   (cases and controls exchanged for a yes/no trait), covariates in other units and given twice, records that don't vary. *All but 5 of 738, where the fits
   converged.*
2. `records in another order` and `another seed` hold where a trait has one optimum. With one record in twenty causal and strong LD
   there can be several, and then the certificate holds for each of them and the scores still differ. That would be a limit of the certificate, and it
   counts as broken here. *So it was, in 8 of 160.*
3. `beside a trait of noise` and `twice in a group` break the rule. Traits fitted together share a start and a lattice, and earlier fits have shown
   differences between a trait alone and in a group. *Wrong: all 163 hold.*
4. `exact copies of records` should hold: how often a site is written down says nothing about its effect. It is not known whether it does. *It does not, in 33 of 73.*
5. `near copies` (r about .99, one per block) and `records of noise` (10% more records) move the scores by less than one posterior standard deviation
   and don't change r2 by more than .01 on average. *Yes in 147 of 148 converged fits and 72 of 92 others; r2 falls by .004 and .008.*
6. `the trait given to other people` leaves a trait without signal. The variance of the highest evidence is then zero in about half of the traits, and
   SV-PGS tends to learn less than that. So in at least half of them the scores' spread falls below a tenth of what it was. *93 of 120.*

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
