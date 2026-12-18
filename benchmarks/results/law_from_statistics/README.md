# Can the effects' law be learned from the test statistics alone, without a fit?

<!-- version -->
*This page doesn't say with which version of the package its numbers were made.*
<!-- /version -->

**Answer.** Not well enough at 10,000 people and 10,000 records. With annotations the learned law's r2 was .047, .197 and .069 below the true law's on three simulated traits, and .020 to .052 below that of the same
learner without annotations. Without them it was .003, .014 and .173 below the best that is possible without annotations. There is one draw of each trait, so these are
examples and no averages.

## The question

A fit has to know how likely each record is to have an effect and how large it then is: the law of the effects. Our fits learn it while they estimate the effects, which takes much of their time. Each record's own test
statistic also depends on that law, through the record's LD with others. So the law could be learned first, in a minute or two, whatever the number of people. For polygenicity and heritability this is known to work with whole
genomes and large studies (MiXeR; Holland et al. 2020, PLoS Genet 16:e1008612). Does it also work for a law with annotations, and is the law good enough for a score?

## The learner

A record acts with a chance whose log odds are linear in the annotations. Its effect is then normal, with a variance whose log is linear in the annotations and in the log of the genotype's variance. A statistic is the
sum of the effects near it, weighted by LD, and a normal error, so its density follows from its characteristic function by a Fourier sum. The learner maximizes the sum of the log densities, each divided by the record's
LD score, plus normal priors on the 23 numbers, or 5 without annotations. The errors come from the scatter of the slopes over 40 stretches of the genome.

## What is compared

Four of the traits of `benchmarks/law_test.py`, whose true law is known. Every law goes through the same test: the exact posterior means under it, by Gibbs sampling, and their r2 with the true genetic value of
people outside the training set. So two laws differ in nothing but the law. The two chains of a law differ by .003 at most.

| Law | `measured_0` | `published_0` | `cases5_0`, 5% cases | `nothing_0` |
|---|---|---|---|---|
| true | .766 | .764 | .485 | 0 |
| true, for someone who doesn't know the annotations | .750 | .760 | .483 | 0 |
| one law for all records, true mean chance and variance | .737 | .703 | .495 | 0 |
| **learned, with annotations** | .718 | .567 | .417 | 0 |
| **learned, without annotations** | .747 | .587 | .469 | 0 |

About 100 records act in `measured_0` and `cases5_0`, 14 in `published_0` and none in `nothing_0`. The heritability is .05 in the first three.

- **It learns noise from the annotations.** `in_gene`, which has no effect, got a factor of 6.7 in one trait (95% interval 2.1 to 22). SVs got 158 in another, where 9 is true. Of the 33 stated 95% intervals in the three traits
  9 don't hold the truth; about two would be normal.
- **Few acting records are the hard case.** In `published_0` the law hangs on where 14 records happen to lie. The learned laws expect .021 and .018 of the variance to be explained, where .05 is true.
- **It rates its own laws above the true one,** where something is to be found by 12 to 19 units of log likelihood with annotations and by 3 to 8 without. Choosing 23 or 5 numbers freely would give about 12 and 2.5.
- **Where nothing is to be found** it expects .015 of the variance to be explained with annotations and .005 without. The score then does harm: its squared error is .0021 and .0008 of the trait's variance.
- **Time:** 93 to 135 seconds with annotations and 40 to 80 without, on four cores.

## One known fault

The sum of log densities counts linked records several times, and dividing by the LD score corrects that only roughly. So the learner estimates how much the sum is really worth. It does this at the law it
has just learned, where the slopes add up to zero by construction, and gets 1.0 to 3.0, the upper limit. Records counted several times should give less than 1. Too high a value makes the priors too weak, which is probably part of the reason
for the noise that it learns. We didn't repair it. A learner that takes the law from samples of the effects uses the same data without this approximation, and it is what we go on with.

## What this doesn't show

- Averages: there is one draw of each trait.
- Anything about large studies. With 100,000 people and 100,000 records ten times as many records act, and each statistic says more. A run at that size was planned and then dropped, for the reason above.
- How the package's own fit does on these traits.

## Again

The learner is in the commit with the tag `experiment/law_from_statistics/89458026`, not in main. `laws.tsv` has a row for each law, with every factor and its interval; `benchmarks/law_test.py` explains the columns.

    git fetch origin tag experiment/law_from_statistics/89458026 && git checkout experiment/law_from_statistics/89458026
    uv run --with msprime python -m benchmarks.simulate 100k 1 SOURCE
    uv run python -m benchmarks.law_test cohort SOURCE COHORT --people 10000 --records 10000
    uv run python -m benchmarks.law_test products COHORT
    uv run python -m benchmarks.law_from_statistics COHORT OUT measured_0 published_0 nothing_0 cases5_0
    uv run python -m benchmarks.law_test test COHORT laws.tsv measured_0=OUT/laws/measured_0.statistics.npz measured_0=OUT/laws/measured_0.statistics_no_annotation.npz

The last line is the same for the other traits. The source has 100,000 training people and takes 40 GB of memory. It was drawn with these numbers by an earlier version of the same simulator; we haven't checked that
a fresh draw gives the same genotypes to the last bit. Its LD beyond 100 kb is lower than in people, and the dosages' errors are independent for each person and record.
