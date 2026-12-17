# In strong LD the fit prefers a wrong prior. What cures it?

**Question.** SV-PGS learns its prior by maximizing a bound on the log evidence. The bound treats linked records as independent. Does it still have its
highest value near the right prior? And if not, which change of the fit brings the lost accuracy back?

**Compared.** Twenty data sets of [`correctness`](../correctness): 1,000 people in training and 500 to score, 600 records in 60 blocks with strong LD, an effect in
every record, a quantitative trait of heritability .2. In ten of them, the *runaway* draws, main at 39fd5627 learned more than 1.4 times the true prior variance,
up to 392 times. The ten *ordinary* draws are the first ten others.

| `method` | |
|---|---|
| `main` | SV-PGS at ecf34d31, as it is |
| `main, true_prior` | the same with the prior the effects were drawn from |
| `main, near_start` | the same, begun at the variance that an exact normal model learns from these people |
| `before_average`, `average`, `joint` | 48cd041b; afa72066, which averages over factors on the prior's variances, weighed by the bound; 438e008b, which adds to each weight what a joint law of each LD block gains |

| Column of `fits.tsv` | |
|---|---|
| `bound`, `evidence` | the bound where the search ended, and the same less the penalty on the prior's shape, by which the fit compares two ends |
| `linked`, `linked_128`, `linked_32` | what the bound leaves out because it treats linked records as independent, -1/2 log\|I + V^1/2 C V^1/2\|: V the effects' posterior variances, C the products of the genotypes over the noise without the diagonal; over all pairs of records, or those at most 128 or 32 apart. Several solutions of weights w, the first of which `bound` belongs to: log sum (w / w_first) exp(part). Empty where the matrix of a solution isn't positive definite, and for a fit with several priors |
| `linked_most` | the log of the largest summand among the solutions that have one |
| `nodewise`, `nodewise_most` | the same two with the mean part over draws of every effect's component of the prior, V being the variance given the components. It always exists, and for each solution `bound` + part is at most the exact evidence |
| `nodewise_sd`, `nodewise_move_sd` | that part's standard deviation from one draw of the components to the next, and that of its change when every variance of the prior grows by a tenth and the random numbers stay; for the solution where each is largest |
| `capped`, `capped_most` | the same two with the least of V and the variance that the widest component of the effect's prior alone would leave. It always exists too |
| `solutions`, `unfactored`, `variance_most` | the number of a fit's solutions, the weight of those whose matrix isn't positive definite, and the largest posterior variance of an effect in units of the noise over its genotype's square: at most 1 under a normal prior, and above 1 the matrix can fail |
| `exact` | the exact log evidence of the true prior, computed without the fit. `bound` + `linked` must be the same up to one constant |
| `sampled`, `sampled_error` | the exact log evidence of the prior the fit ended with, by chains over powers of the likelihood and not by the fit, and its Monte Carlo error (`--sampled SWEEPS`) |
| `learned_variance` | the learned prior variance, summed over the records, over the true one |
| `people_genetic` | the genetic variance among the scored people under the posterior, over the true one |
| `widest` | the share of the learned prior variance in its widest components, those that hold at most 1% of the records |

**Answer.** Not known yet.

## The rule for a cure, and what is expected

Written before any fit of `average` or `joint` on these draws was seen.

- **A cure** wins back at least half of the r2 that `main` loses to the true prior in the runaway draws, learns a variance within a factor of two of the true one
  in at least eight of the ten, and loses nothing in the ordinary draws (no more than .005 in r2 on average).
- The runaway draws were chosen because the fit failed there. So whatever passes here is confirmed on new draws, 100 to 199 of the same setting, before it counts.
- **`average`** wins back less than a tenth. Its weights come from the same bound.
- **`joint`** wins back a tenth to a third. Its weights are better, but it weighs only priors that the search has found, stretched by a factor, and the search finds the
  wrong shape from both starts.

## To run it again

    uv run python benchmarks/wrong_priors.py OUT --methods main=ecf34d31 --arms own true_prior near_start --at-once 4
    uv run python benchmarks/wrong_priors.py OUT --methods NAME=COMMIT --at-once 4

A second start leaves out the fits that have a row.
