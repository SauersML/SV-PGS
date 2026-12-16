# Where does a weak signal get lost?

In nine simulated traits the exact posterior under one Gaussian prior finds a signal, but the full learned prior ends at "no
effect". This experiment asks which part of the method loses it. The fits are not here yet.

## What is compared

Every method is fitted to the same nine traits, 5,000 people and 10,000 records, and its score is compared with the true
genetic value of 5,000 other people.

| Method | Prior | Posterior |
|---|---|---|
| `exact_oracle` | the true one, given | exact, by Gibbs sampling |
| `oracle` | the true one, given | SV-PGS |
| `full` | learned | SV-PGS |
| `full_near_start` | learned, begun near what `exact_gaussian` finds | SV-PGS |
| `one_gaussian` | one Gaussian, its variance learned | SV-PGS |
| `exact_gaussian` | one Gaussian, its variance by restricted maximum likelihood (ridge regression) | exact |

The rule for reading it was fixed before the fits:

- If `oracle` finds the signal and `full` does not, learning the prior loses it.
- If `oracle` finds nothing either, the approximate posterior loses it.
- If `one_gaussian` or `exact_gaussian` finds it and `full` does not, the richer prior is worse than a simple one here.

A method "found nothing" if its score is at least ten times too small. `predicted.tsv` holds what was expected before the
fits, with a range. `full`, `full_near_start` and `exact_gaussian` had been fitted to these traits at an earlier commit, so
their numbers were known.

## What it does not show

The traits were chosen because `full` found nothing in them. So this doesn't say how often that happens, and the lead of the
other methods over `full` is larger than in traits chosen at random.

## Make it again

    uv run python -m benchmarks.prior_study.convergence FOLDER --arms exact_oracle oracle full full_near_start one_gaussian
    cp FOLDER/fits.tsv benchmarks/results/weak_signal/
    uv run python -m benchmarks.summarize
