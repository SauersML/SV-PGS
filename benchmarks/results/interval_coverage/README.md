# Are the 90% intervals too narrow because the fit takes its learned prior as known?

*The fits have not been run. Everything on this page was written before any of their results was seen.*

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

## What is expected

| Share of people held | known (`975db33a`) | averaged (`4f41fd8b`) | true prior |
|---|---|---|---|
| Heritability .007 | 77% | 83% | 86% |
| Heritability .05 | 81% | 83% | 87% |

At .05 one variance for all effects has far less evidence than the learned prior in most of these traits. Then only the factor on the variances is
left to widen the intervals, so more than half of the gap should stay open there.

## Making it again

From a clean checkout, on Linux. The study is that of `6a61fa83`, which reads fits with one prior and with several; the package comes from the commit
compared, here `4f41fd8b`, and in a second checkout from `975db33a`, which is on `main`:

    git checkout 6a61fa83
    git fetch origin tag experiment/interval_coverage/4f41fd8b && git checkout 4f41fd8b -- sv_pgs
    uv run --locked python -m benchmarks.prior_study.convergence FOLDER --people 10000 --jobs 4

and with the true prior, in the checkout with `975db33a`, on the people and traits that this has made in `FOLDER/wide`:

    uv run --locked python -m benchmarks.prior_study.arms fit --cohort FOLDER/wide --arm oracle --train 10000 --scenarios infinitesimal sparse annotated wrong --seeds 5 6 7 --out FOLDER/oracle
