# Where does a weak signal get lost?

**Answer.** In learning the rich prior, not in the approximate posterior. With the true prior given, SV-PGS finds the signal (mean
r2 0.083 over the nine traits), and one learned Gaussian finds it in all five traits it was fitted to; with the full prior learned it
ends at "no effect" in all nine (0.026, which is 0.057 less, standard error 0.024).

The nine simulated traits were chosen because the full prior had failed in them although the exact posterior under one Gaussian finds
a signal, so this doesn't say how often it happens. In one of them (wrong, 0.007, seed 3) no method predicts anything.

The fits so far are from an older commit, `66a2022b` (`git fetch origin tag experiment/convergence/66a2022b`). On `d8ded4db` the full
prior gives the same r2 in all nine to four digits (`../convergence`). The methods without a row below are still to come.

## What is compared

Every method is fitted to the same nine traits, 5,000 people and 10,000 records, and its score is compared with the true
genetic value of 5,000 other people.

| Method | Prior | Posterior |
|---|---|---|
| `exact_oracle` | the true one, given | exact, by Gibbs sampling |
| `oracle` | the true one, given | SV-PGS |
| `full` | learned | SV-PGS |
| `full_near_start` | learned, begun near what `exact_gaussian` finds | SV-PGS |
| `one_density` | one density for all variants, learned, without annotations | SV-PGS |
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
