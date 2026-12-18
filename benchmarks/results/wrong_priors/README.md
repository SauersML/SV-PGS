# In strong LD the fit prefers a wrong prior. What cures it?

<!-- version -->
*Made with 4a2078f9 (2026-12-17), the newest of 4 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Question.** SV-PGS learns its prior by maximizing a bound on the log evidence. The bound treats linked records as independent. Does it still have its
highest value near the right prior? And if not, which change of the fit brings the lost accuracy back?

**Answer.** No, the bound puts the learned prior about 21 nats above the true one; with the exact evidence in its place the true one is ahead in 18 of 20 data sets.
What the bound leaves out explains the difference, to within .2 nats wherever the fit ends in one solution. None of the three changes tried so far is a cure: the best wins back
30% of the lost r2 where the fit runs away and 38% elsewhere, and half was asked for.

**Compared.** Twenty data sets of [`correctness`](../correctness): 1,000 people in training and 500 to score, 600 records in 60 blocks with strong LD, an effect in
every record, a quantitative trait of heritability .2. In ten of them, the *runaway* draws, main at 39fd5627 learned more than 1.4 times the true prior variance,
up to 392 times. The ten *ordinary* draws are the first ten others.

| `method` | |
|---|---|
| `main` | SV-PGS at ecf34d31, as it is |
| `main, true_prior` | the same with the prior the effects were drawn from |
| `main, near_start` | the same, begun at the variance that an exact normal model learns from these people |
| `average` | afa72066, which averages over factors on the prior's variances, weighed by the bound |
| `joint` | 438e008b, which adds to each of those weights what a joint law of each LD block gains |
| `joint_32` | 4a2078f9, the same with a joint law of each record's 32 neighbours |

## What the three changes bring

Mean r2 against `main` with its standard error over ten draws, the share of the loss to the true prior that comes back, and how often the 90% interval of a
person's score holds the truth.

| | runaway: r2 | back | held | ordinary: r2 | back | held |
|---|---|---|---|---|---|---|
| `main` | .585 | | 74% | .653 | | 79% |
| `average` | +.003 (.003) | 2% | 75% | +.004 (.005) | 10% | 79% |
| `joint` | +.042 (.010) | 30% | 82% | +.015 (.005) | 38% | 93% |
| `joint_32` | +.028 (.008) | 20% | 79% | +.009 (.004) | 23% | 85% |
| `main, near_start` | +.006 (.009) | 4% | 76% | +.006 (.007) | 15% | 79% |
| `main, true_prior` | +.141 (.016) | all | 98% | +.040 (.012) | all | 98% |

A better start doesn't help, so the search isn't what fails. In draws 49 and 67 even the exact evidence puts the wrong prior first, by .9 and 1.1 nats: no
better approximation of the evidence can cure those two. (All such comparisons are less the penalty on the prior's shape, .0 to 1.2 nats, as in the fit itself.
Without it these two are 1.0 and 2.0, and draw 76 is a tie.)

## What the bound leaves out

For normal effects the exact evidence is the bound plus -1/2 log|I + V^1/2 C V^1/2|, with V the effects' posterior variances and C the products of the genotypes
over the noise, without the diagonal. At the true prior the sum is within .1 nats of the exact evidence in all twenty draws.

- **One solution** (8 of the ordinary draws): within .2 nats of the exact evidence of the fit's own prior too, which chains give without the fit.
- **Several solutions** (6 to 66 in the runaway draws, and draws 3 and 10): the matrix isn't positive definite in 102 of the 403 solutions, so the part has no
  value there. That can only happen where an effect's posterior variance is above the noise over its genotype's square, which no normal prior allows.
- **Near that edge nothing blows up.** Of the 301 solutions with a value, none has bound + part more than .1 nats above the exact evidence. The largest part is 15
  nats. But the least stable solution comes first in draws 4, 44 and 49.
- **It is no better as a weight of the solutions.** The people's scores are .16 standard deviations away from the exact posterior's under the same prior in the
  runaway draws, whether a fit's solutions are weighed by the bound or by bound + part (.159 and .162; r2 .585 and .586), and less than .01 where there is one
  solution. So the solutions themselves miss something of the posterior. The part can only help to choose the prior.

Two replacements that always have a value (`forms.tsv`) are too low where they are needed, at the fit's own end in the runaway draws. Drawing each effect's component
of the prior and averaging the part given the components misses 6.4 nats. Capping V at what the widest component alone would leave misses 3.1 nats; it names the
true prior in all ten, but in draws 49 and 67 only through that error. Drawn components also lose accuracy under strong effects.

| Column of `fits.tsv` | |
|---|---|
| `bound`, `evidence` | the bound where the search ended, and the same less the penalty on the prior's shape, by which the fit compares two ends |
| `linked` | the part the bound leaves out. Several solutions of weights w, the first of which `bound` belongs to: log sum (w / w_first) exp(part). Empty where a solution has no value, and for a fit with several priors |
| `linked_most` | the log of the largest summand among the solutions that have one |
| `solutions`, `unfactored`, `variance_most` | the number of a fit's solutions, the weight of those without a value, and the largest posterior variance of an effect in units of the noise over its genotype's square |
| `exact` | the exact log evidence of the true prior, computed without the fit. `bound` + `linked` must be the same up to one constant |
| `sampled`, `sampled_error` | the exact log evidence of the prior the fit ended with, by chains over powers of the likelihood and not by the fit, and its Monte Carlo error |
| `apart`, `apart_factored`, `apart_linked` | the distance of the people's scores from those of the exact posterior under the fit's own prior, over the latter's standard deviation: with the fit's weights of its solutions, without the solutions that have no value, and those times exp(part) |
| `r2_factored`, `r2_linked`, `apart_chains` | r2 with the last two weights, and the Monte Carlo error of the exact scores |
| `learned_variance` | the learned prior variance, summed over the records, over the true one |
| `people_genetic` | the genetic variance among the scored people under the posterior, over the true one |
| `widest` | the share of the learned prior variance in its widest components, those that hold at most 1% of the records |

`solutions.tsv` has the solutions of `main` one by one: `weight`, its bound less the first one's (`above_first`), `variance_most`, the least eigenvalue of the matrix,
and the part.

## The rule for a cure, and what was expected

Written before any fit of `average` or `joint` on these draws was seen.

- **A cure** wins back at least half of the r2 that `main` loses to the true prior in the runaway draws, and loses nothing in the ordinary draws (no more than .005
  in r2 on average). It was also to learn a variance within a factor of two of the true one in at least eight of the ten; that is only a warning now, since a prior
  with a few very wide components can score well with a wrong total. `cures.tsv` still counts it.
- The runaway draws were chosen because the fit failed there. So whatever passes here is confirmed on new draws, 100 to 199 of the same setting, before it counts.
- **`average`** wins back less than a tenth. Its weights come from the same bound. *It was 2%.*
- **`joint`** wins back a tenth to a third. Its weights are better, but it weighs only priors that the search has found, stretched by a factor, and the search finds the
  wrong shape from both starts. *It was 30%.*

**Not shown.** One setting, small data, quantitative traits only. The part was added after the fit had ended; no fit has yet learned with it.

## To run it again

These versions need the study code of their time, which the tag has. One fit takes 3 seconds to six minutes, with its chains up to 20 minutes on one core.

    git fetch origin 'refs/tags/experiment/wrong_priors/*:refs/tags/experiment/wrong_priors/*'
    git checkout experiment/wrong_priors/1267177f
    uv run python benchmarks/wrong_priors.py OUT --methods main=ecf34d31 --arms own true_prior near_start --at-once 4 --sampled 3000
    uv run python benchmarks/wrong_priors.py OUT --methods average=afa72066 joint=438e008b joint_32=4a2078f9 --at-once 4

`cures.tsv` comes from `fits.tsv` by `python -m benchmarks.summarize wrong_priors` at 22b24f47, the last version on the main branch that has the script.

Later versions don't search for the prior of a measured trait: they learn the law of its effects from samples, and this question doesn't arise there. A second start leaves out the fits that have a row. Fits of ecf34d31 depended on the
clock (repaired since): one of the twenty, draw 3, differed between two runs, by .4 in its bound and .001 in r2. `seconds` is the fit's alone for
`main` and `main, true_prior`; for the others it includes making the data and the columns.
