# Is a score of a measured trait as unsure as it says, and do imputed records that nobody carries change that?

<!-- version -->
*Made with fdef82f4 (2026-12-18), the newest of 2 versions here.*
<!-- /version -->

**Answer.** Nearly, in simulated traits of 2,000 people and 5,000 records: the 90% range holds the true genetic value of 89 to 91% of new people. If the fit is told the true law of the effects, the variance of its draws is 1.002 ± .019 times the
squared error, so the draws themselves are right. 3,000 more imputed records that hardly anybody carries make the variance 10% larger (.0047 ± .0007) and the score no measurably better or worse. That comes from learning the law, and its cause isn't known yet.

**What is compared.** Each trait is one draw of a known law on the dosages that the fit reads: a record acts with a chance of its own, 60 are expected to, and its effect is then normal. The heritability is .5. A fit that is given this law
has the right posterior, so over many cohorts the mean variance of its draws has to be the mean squared error of its score. R is the first over the second, both beyond the covariates; ± is one standard error, over cohorts. The same trait is
learned from 2,000 people, from a random third of them and from one sex, and scored in 2,000 others.

- `true`: the fit is given the law that drew the effects.
- `own`: it learns the law, as the package does.
- `all` and `weighted`: two changes of how it learns, below.

The added records are like those that fill imputed files: nearly everybody has a dosage of about .001 to .02, half of the records have no true carrier and half have one. They have no effect.

## The draws

60 cohorts under the true law. The rule from before the runs: a fault if R lies outside .98 to 1.02 by more than two standard errors.

| Learned from | R | inside the 90% range | r2 |
|---|---|---|---|
| everybody | 1.032 ± .019 | .903 ± .003 | .886 |
| a third | .990 ± .023 | .898 ± .004 | .727 |
| one sex | 1.002 ± .026 | .902 ± .004 | .799 |
| together | 1.002 ± .019 | | |

No fault. An R below .942 would have been seen. Twelve cohorts before had given .923 ± .030, which was the reason for these sixty and is not counted in them.

## The added records

25 cohorts, the law learned, each trait with and without the 3,000 records:

| Learned from everybody | without | with | change |
|---|---|---|---|
| mean variance of the draws | .0479 | .0526 | +.0047 ± .0007, up in 22 of 25 |
| squared error | .0443 | .0450 | +.0008 ± .0005 |
| r2 | .875 | .874 | -.002 ± .001 |
| inside the 90% range | .914 | .925 | +.011 ± .003 |
| R | 1.082 ± .036 | 1.167 ± .035 | |
| ordinary records that the law expects to act, from the start with few | 70.5 | 67.5 | -3.1 ± 2.3 |
| the same, from the start with many | 74.0 | 94.1 | +20.0 ± 5.1, up in 21 of 25 |

Learned from a third of the people the variance rises by .0043 ± .0021 of .112, and from one sex by .0067 ± .0017 of .079. The added records themselves hold about 1% of the score's variance, so it is the ordinary records that become less sure.

**What it isn't:**

- **The draws.** Under the true law the added records change nothing, in twelve cohorts: -.0002 ± .0006 in the variance.
- **The point at which the law is anchored.** The law's columns are measured from their mean over all records, which thousands of records without a chance of an effect could move. `weighted` takes these means by the variance that each record's
  effect is expected to have beforehand. The rise stays, at 109% of the package's. The rule had asked for half of it or less, so the change isn't in main.

**What may lead to it.** With the added records the fit's two starts end farther apart: their numbers of acting ordinary records differ by a factor of 1.39 on average, without them by 1.10. Where the second number grows most, the variance grows most
(correlation .68 over the 25 cohorts). This was looked at after the runs and proves nothing. One of the 300 fits said that it hadn't settled.

## Whose frequencies the law takes

A trait known in a third of the people has its own frequencies there. The package takes those. With the frequencies of all training people (`all`) r2 is the same (+.0003 ± .0009, twelve cohorts), but by the rule from before the runs it is worse
in one of twelve comparisons: R lies .039 ± .011 farther from 1 where the trait is known in a third. So the package keeps each trait's own.

## Withdrawn

The first twelve cohorts of all (`withdrawn.tsv`) gave variances 1.13 to 1.45 times the squared error, which looked like ranges far too wide. That was measured wrongly: the variance had the covariates' part in it and the error didn't, and the traits came from the
true genotypes while the fit reads dosages. The first mistake alone turns the .99, .89 and .92 of the true law on ordinary records, in the twelve cohorts after them, into 1.23, 1.19 and 1.15. Differences of r2 between fits in this table hold.

## What this doesn't show

- Yes/no traits, more people, weaker traits or real data. One heritability, one number of acting records and one kind of added records were tried.
- Whether some people's ranges are too wide and others' too narrow: all numbers are means over people.

## Again

| Table | Cohorts | Laws | Rule |
|---|---|---|---|
| `true_law.tsv` | 24 to 83 | `true` | `judge_draws.py` |
| `added.tsv` | 84 to 108 | `own`, `weighted` | `judge_anchor.py` |
| `first_twelve.tsv` | 12 to 23 | `true`, `own`, `all` | `judge_fresh.py` |
| `withdrawn.tsv` | 0 to 11 | | `judge_part.py`; made by `measured_in_part.py` |

The scripts have their answers and are no longer on main. They ran with the package at fdef82f4, the withdrawn table at f948bbdf:

    git checkout fdef82f4
    git checkout 92e648793a68a149e7fc194817f06f2ba99405cc -- benchmarks/true_law.py benchmarks/judge_draws.py
    uv run --with msprime python -m benchmarks.true_law true_law.tsv --seeds 24 84 --records ordinary --laws true
    uv run --with msprime python -m benchmarks.true_law added.tsv --seeds 84 109 --laws own weighted
    uv run --with msprime python -m benchmarks.true_law first_twelve.tsv --seeds 12 24
    python benchmarks/judge_draws.py true_law.tsv

On 4 processors the three take about 5, 13 and 8 minutes, nearly all of it for the fits.
