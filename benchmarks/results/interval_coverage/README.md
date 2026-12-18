# Are the 90% intervals too narrow because the fit takes its learned prior as known?

<!-- version -->
*Made with c8f9eb78 (2026-12-16), the newest of 3 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Averaging over the prior alone doesn't widen them: with 10,000 people and 10,000 records they hold 80% of the people at heritability .007 and 80% at .05, against
78% and 80% without it (paired difference +1.4 points, standard error 1.1, and -0.2, 0.3). If each part of the average is also weighed by how the records of an LD block act together, read from full tables, they hold
88% and 86%, about as many as with the true prior (87% and 88%). So the weights seem to be at fault more than the use of a single prior; such tables can't be kept for millions of records.

*The question, the rule and what was expected were written before any of these results was seen.*

**Why the question.** A score comes with a 90% interval for each person's genetic value. In 24 fresh traits at 10,000 people
([`convergence`](../convergence), commit `bf1e0094`) all 18 certified fits that found something held less: 77% of the people on average at
heritability .007 (standard error 3) and 81% at .05 (standard error 2). In nine weak traits ([`weak_signal`](../weak_signal)) the same
posterior with the true prior given held 86%, and the exact posterior 88%. So most of what is missing seems to come with learning the prior. The
fit learns one prior and goes on as if it were known exactly.

**Compared,** each on the same data and the same machine:

| Commit | What it does with the learned prior |
|---|---|
| `975db33a` | Takes it as known. |
| `4f41fd8b` | Averages over it and one variance for all effects, and over a factor on all variances of each, weighed by the evidence and by a prior on the heritability. |
| `c8f9eb78` | The same average, with the full-table term: upper limit, not for the package. Each part is weighed by its evidence bound plus what a joint law of each LD block adds to it, which reads the products of every two records of a block. |
| `975db33a`, arm `oracle` | Is given the true prior. This shows what perfect knowledge of the prior would bring. |

Apart from the average, the two packages differ only in how a yes/no trait is fitted, and there is none here.

The traits are the 27 of `convergence`: `infinitesimal`, `sparse`, `annotated` and `wrong` at heritabilities .007 and .05, and `null`, seeds 5 to 7;
10,000 people in training, 10,000 records, true genotypes, 20,001 people held out. An interval counts as right in a person if it holds their true
genetic value.

## The rule

For each heritability apart, in the traits whose fit at `975db33a` is certified and found something:

1. **Better:** with the average the intervals hold more, by more than two standard errors of the paired difference.
2. **As good as knowing the prior:** they don't hold less than with the true prior by more than two standard errors.
3. **No harm:** over all 24 traits with a signal, r2 isn't lower by more than two standard errors.

If 1 and 3 hold and 2 doesn't, the average helps and isn't the whole answer; then the page says which part of the gap it closes. The intervals
themselves are right only if their mean lies within two standard errors of 90%. Nothing in the average is set by these numbers, and whatever is
changed after they are seen is judged on other seeds.

The verdict is about `4f41fd8b`. `c8f9eb78` gets none, since a table of every two records can't be kept for millions of them. It shows the most that
its term can add: the bound alone favours variances that are too small. Its difference from `4f41fd8b` is given with its standard error.

For a quantitative trait the fit times two ways through the data and takes the faster one. Traits in which two columns took different ways are named
beside the result, and the rule is read over all of them.

## What was found

In brackets: standard error. 10 traits at .007 and 11 at .05 meet the rule's condition.

| | known (`975db33a`) | averaged (`4f41fd8b`) | with the full-table term (`c8f9eb78`) | true prior |
|---|---|---|---|---|
| People held, heritability .007 | 78% (3) | 80% (3) | 88% (2) | 87% (2) |
| People held, heritability .05 | 80% (2) | 80% (1) | 86% (2) | 88% (1) |
| Slope (1 is right), .007 | 1.06 (0.17) | 1.10 (0.20) | 0.80 (0.14) | 0.99 (0.16) |
| Slope (1 is right), .05 | 1.15 (0.07) | 1.16 (0.07) | 0.97 (0.05) | 1.00 (0.03) |
| Converged, of the 24 with a signal | 22 | 22 | 22 | |
| Seconds for all 27 on 4 cores; median | 7,235; 91 | 7,307; 101 | 13,611; 288 | |

| Difference in people held, points | .007 | .05 |
|---|---|---|
| averaged less known | +1.4 (1.1) | -0.2 (0.3) |
| averaged less true prior | -6.9 (2.4) | -8.3 (1.7) |
| full-table term less averaged | +8.7 (2.6) | +6.2 (1.9) |
| full-table term less true prior | +1.7 (2.1) | -2.2 (1.3) |

- **By the rule the average (`4f41fd8b`) doesn't help the intervals.** Point 1 fails at both heritabilities, and so does point 2. Point 3 holds: r2 changes by +0.0011 (0.0015).
- **The term is what widens them.** With it they are about as good as with the true prior at both. r2 changes by +0.0019 (0.0013) against the average. It is an upper limit and takes nearly twice
  the time. On 17 December `main` changed how it weighs its solutions and how its evidence counts records that act together. The intervals of that version are not in this test.
- **At .007 the term may go too far in the scores:** their slope is 0.80 (0.14), less than two standard errors below 1. At .05 it is 0.97 (0.05).
- **Knowing the prior isn't quite enough either.** At .007 its intervals hold 3.3 points less than 90%, a little over two standard errors.
- **The average brings back one signal.** In `wrong` .007 seed 6 the fit had found nothing; with the average the slope is 1.55 and r2 0.032. In `annotated` .007 seed 5 no form does:
  the score stays 338, 10 and 7 times too small. Both are left out of the table above, as is `wrong` .05 seed 7, whose fit has no certificate.
- **The forecast was wrong for the average:** 83% was expected at both.
- No two columns took different ways through the data: all 81 fits read the genotypes.

## What was expected

| Share of people held | known (`975db33a`) | averaged (`4f41fd8b`) | true prior |
|---|---|---|---|
| Heritability .007 | 77% | 83% | 86% |
| Heritability .05 | 81% | 83% | 87% |

At .05 one variance for all effects has far less evidence than the learned prior in most of these traits. Then only the factor on the variances is
left to widen the intervals, so more than half of the gap should stay open there. With the full-table term the intervals should be wider than without it,
by an amount nobody has forecast.

## What it does not show

- Other sizes: all of it is with 10,000 people and 10,000 records. With millions of records nothing is known.
- Yes/no traits, and genotypes with errors.
- What an average does whose weights come from anything cheaper than the full tables.

## Making it again

From a clean checkout, on Linux. The study is that of `6a61fa83`, which reads fits with one prior and with several; the package comes from the commit
compared, here `4f41fd8b`, and in a second checkout from `975db33a`, which is on `main` (`c8f9eb78` has a tag of its own like `4f41fd8b`):

    git checkout 6a61fa83
    git fetch origin tag experiment/interval_coverage/4f41fd8b && git checkout 4f41fd8b -- sv_pgs
    uv run --locked python -m benchmarks.prior_study.convergence FOLDER --people 10000 --jobs 4

and with the true prior, in the checkout with `975db33a`, on the people and traits that this has made in `FOLDER/wide`:

    uv run --locked python -m benchmarks.prior_study.arms fit --cohort FOLDER/wide --arm oracle --train 10000 --scenarios infinitesimal sparse annotated wrong --seeds 5 6 7 --out FOLDER/oracle

On 16 cores the 27 fits took 47 minutes at `975db33a` and at `4f41fd8b`, 78 at `c8f9eb78`, and 7 with the true prior; a fit needs at most 6.6 GB. In `fits.tsv` `known` is `975db33a`, `averaged`
`4f41fd8b`, `full_table_term` `c8f9eb78`, `true_prior` the arm `oracle`, whose times weren't kept, and `certified` says whether the end that a fit returned has a certificate.
