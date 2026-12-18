# Is a score of a measured trait as unsure as it says, and does it stay so when 3,000 imputed records that nobody carries are added?

<!-- version -->
*Made with fdef82f4 (2026-12-18), the newest of 2 versions here.*
<!-- /version -->

**Answer.** Nearly, in simulated traits of 2,000 people and 5,000 records: the 90% range holds the true genetic value of 89 to 91% of new people. If the fit is told the true law of the effects, the variance of its draws is 1.002 ± .019 times the
squared error, so the draws themselves are right. With 3,000 more imputed records that hardly anybody carries the variance is 10% larger (.0047 ± .0007) and the score no measurably better or worse. Most of that comes from the larger genome and not from the kind of records: the law is learned in a fixed number of rounds, and each stretch of a larger genome moves in fewer of them. With three times the rounds .0012 ± .0004 is left. It isn't repaired yet.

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

**What it is, for the most part: the law arrives too late.** The law is learned in 65 rounds, and what is kept is the mean over their second half. One of eight sets of the genome's stretches moves in a round, or one of as many sets as there are stretches:
four with 5,000 records and six with 8,000, as read in the code. So with the added records each stretch moves 1.5 times less often. The start that begins with many acting records then comes down about 20 rounds later, and the kept mean still holds
a part of its way. Three changes of the learner on the same 25 cohorts, with the rule from before each run that at least half of the rise has to go, by more than two paired errors:

| The variance's rise with the added records, learned from | everybody | a third | one sex | ordinary records that act, from the start with many |
|---|---|---|---|---|
| as in the package | +.0047 ± .0007 | +.0043 ± .0021 | +.0067 ± .0017 | +20.0 ± 5.1 |
| three times the rounds, with and without the records | +.0012 ± .0004 | +.0005 ± .0017 | +.0008 ± .0008 | -1.7 ± 1.3 |
| each stretch moves as often as without the records | +.0019 ± .0006 | -.0016 ± .0020 | +.0009 ± .0011 | +.7 ± 2.2 |
| a damped step, beside the package's fits made again (+.0051 ± .0007) | +.0058 ± .0012 | +.0062 ± .0022 | +.0039 ± .0016 | +21.4 ± 6.0 |

The first two pass: .0034 ± .0008 and .0027 ± .0008 of the rise go. The damped step fails. Three things stay open:

- **A small rest.** Learned from everybody, .0012 to .0019 is left, about three standard errors, without an explanation. It may be the added records' own doing.
- **Ordinary records in place of the added ones** should do the same, if the size is what counts. That wasn't run.
- **Larger genomes.** From eight stretches on, each moves in one round of eight, still less often than here. Whether their ranges are too wide for this reason hasn't been measured: each round then also tells more about the law.

One of the 300 fits in `added.tsv` said that it hadn't settled, so the check for that doesn't see a law that arrives late.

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
| `learner.tsv` | 84 to 108 | `long`, `quarter`, `damped`, and `own` again | `judge_learner.py` |
| `first_twelve.tsv` | 12 to 23 | `true`, `own`, `all` | `judge_fresh.py` |
| `withdrawn.tsv` | 0 to 11 | | `judge_part.py`; made by `measured_in_part.py` |

The scripts have their answers and are no longer on main. They ran with the package at fdef82f4, the withdrawn table at f948bbdf:

    git checkout fdef82f4
    git checkout 92e648793a68a149e7fc194817f06f2ba99405cc -- benchmarks/true_law.py benchmarks/judge_draws.py
    uv run --with msprime python -m benchmarks.true_law true_law.tsv --seeds 24 84 --records ordinary --laws true
    uv run --with msprime python -m benchmarks.true_law added.tsv --seeds 84 109 --laws own weighted
    uv run --with msprime python -m benchmarks.true_law first_twelve.tsv --seeds 12 24
    python benchmarks/judge_draws.py true_law.tsv

The three changes of the learner are in later versions of the script:

    git checkout f7ad67ad5ae324003c1ed21fb6a4dd285d702065 -- benchmarks/true_law.py benchmarks/true_law_damped.py benchmarks/judge_learner.py
    uv run --with msprime python -m benchmarks.true_law long.tsv --seeds 84 109 --laws long
    uv run --with msprime python -m benchmarks.true_law quarter.tsv --seeds 84 109 --records imputed --laws quarter
    uv run --with msprime python -m benchmarks.true_law_damped damped.tsv --seeds 84 109 --laws own damped

On 4 processors the first three take about 5, 13 and 8 minutes, and these about 12, 5 and 13, nearly all of it for the fits.
