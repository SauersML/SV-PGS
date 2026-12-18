# Where does a weak signal get lost?

<!-- version -->
*Made with bf1e0094 (2026-12-16). Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** In learning the rich prior, not in the approximate posterior. In nine weak traits SV-PGS with the true prior given is
as accurate as the exact posterior (mean r2 0.082 and 0.085, difference 0.002, standard error 0.004), but with the full prior
learned it ends at "no effect" in five of the nine from each of two starts, where one learned Gaussian finds the signal in all nine.

The nine simulated traits were chosen because the full prior had failed in them although the exact posterior under one Gaussian finds
a signal. So this doesn't say how often it happens.

All fits are from commit `bf1e0094`. Since then the fit learns one variance before the full prior, and these rows don't show what that changes.

## What was found

| Method | Mean r2 | Ends at no effect | Converged |
|---|---|---|---|
| `exact_oracle` | 0.0849 | 0 of 9 | - |
| `oracle` | 0.0824 | 0 of 9 | 9 of 9 |
| `full_near_start` | 0.0720 | 5 of 9 | 3 of 9 |
| `one_gaussian` | 0.0679 | 0 of 9 | 9 of 9 |
| `exact_gaussian` | 0.0677 | 0 of 9 | - |
| `full` | 0.0490 | 5 of 9 | 4 of 9 |

- **The search misses a better prior it could have had.** In all five traits where `full` ends at no effect, the bound on the evidence is
  higher for `one_gaussian`, by 0.08 to 0.21 nats, although the full prior can come very close to one Gaussian.
- **The start decides.** `full` and `full_near_start` fail in five traits each, and only three of them are the same.
- **A score can be right in its order and useless in its size.** A fit at no effect can still have an r2 near that of the others, because
  r2 ignores the scale; its slope is then beyond 10.
- **One Gaussian loses little to the approximate posterior here:** `one_gaussian` and `exact_gaussian` differ by 0.0002 in r2 (standard
  error 0.0005). But `one_gaussian` learns only 0.42 to 0.64 of the variance that `exact_gaussian` learns.
- **What the true prior is worth** rests on one trait. `oracle` leads `exact_gaussian` by 0.015 (standard error 0.011), and by 0.004 (0.003)
  without wrong, 0.05, seed 1.
- In wrong, 0.007, seed 3 no method predicts anything.

Every value in `predicted.tsv` was met within its range. `traits.tsv` has the r2 of every method in every trait.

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

The traits were chosen because `full` found nothing in them at an older commit. So this doesn't say how often that happens, and the lead of the
other methods over `full` is larger than in traits chosen at random.

- Three repairs of the search have come since `bf1e0094`: the first stage, a second start, and a rounding error in the curvature. Which fits
  converge depends on them.

## Make it again

    uv run python -m benchmarks.prior_study.convergence FOLDER --arms exact_oracle oracle full full_near_start one_gaussian
    cp FOLDER/fits.tsv benchmarks/results/weak_signal/
    uv run python -m benchmarks.summarize

A fit took 3 to 83 minutes on 4 cores and at most 3.9 GB, an exact one with the true prior up to 111 minutes and 11.2 GB.
