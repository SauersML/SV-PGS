# Should each place in the genome have its own weights when a fit averages over its solutions?

**Answer.** Yes, in a small model where the prior is known, wherever the genome is cut at links of .9 or weaker: 16 solutions with a weight at each place come nearer to the exact
score than 64 with one weight each, by 6 to 22 standard errors in seven settings on fresh traits. With 64 places r2 rises by .004 to .010. Four solutions, as first planned, were too few, and
cuts straight through strong linkage (.97) made the score worse, tested with 16 places only. Whole fits aren't measured here.

## The question

Between records in strong linkage a fit has several solutions that explain a trait about equally well. Today it is solved again in up to 64 random orders, and
every whole solution gets one weight, exp(ELBO). In a longer genome every order makes its own choice at every ambiguous place. Whole solutions then differ in endless
combinations, their ELBOs lie further and further apart, and the weight falls on a few of them: the average stops averaging. With a weight for each solution **at each
place**, a few orders already give every combination of what they found.

Does that hold, and what does it cost that places are not quite independent?

## What is compared

The script and every trait's row are under the tag `experiment/place_weights/dac8df51`, means and standard errors in `means.tsv`. A genome of 1 to 64 places of 12 records (neighbours correlate at .97), 4,000 people, effects that are large with
probability 1/12 and small otherwise. Prior and noise are known, so only the averaging differs. Every place carries the same signal at every length. The same 66 solutions
(from zero, from the ridge means, from zero in 64 random orders) are averaged with one weight each (`whole`), place by place (`alone`), place by place with the others' average moves taken into account
(`settled`), and with neighbouring places summed exactly (`chain`). The yardstick is the exact posterior, from a sampler that draws 12 records at a time from all
their 4,096 combinations. Three harder cases: 1,000 people; places correlated at .5 across the cuts; and cuts straight through strong linkage (.97).

`off` is the root mean square distance of a score from the exact one, in standard deviations of the exact posterior. `spread` is the score's own standard deviation as a share of the exact one.

## How the first round is judged (written before any run)

Weights per place are the design to build if

- at 16 places they come at least as near to the exact score after **4** orders as whole-solution weights after **64**, on average over the traits, where the cuts carry no
  linkage and where they carry .5; and
- their distance from the exact score grows by at most .05 from 1 to 16 places.

If cuts through strong linkage miss the first point with `alone` but not with `chain`, neighbours have to be summed exactly. If `chain` misses it too, cuts must avoid linkage.

## What was expected in the first round (written before any run)

| | 1 place | 4 places | 16 places |
|---|---|---|---|
| off, first solution alone | .45 | .45 | .45 |
| off, `whole`, 64 orders | .25 | .32 | .40 |
| off, `alone`, 64 orders | .25 | .25 | .25 |
| off, `alone`, 4 orders | .28 | .28 | .28 |
| spread, `whole`, 64 orders | .80 | .72 | .65 |
| spread, `alone`, 64 orders | .80 | .80 | .80 |
| slope, `whole` / `alone` | .99 / .99 | .985 / .99 | .98 / .99 |

- r2 with the genetic value at 16 places: `alone` .015 above `whole`, both after 64 orders.
- With one place, all ways are the same number, by construction.
- What ties two places without linkage is a chance correlation of their fitted values, so its size in nats should be the root of D D' / n, with D the weighted variance of a place's fitted
  values in units of the noise and n the people: about .02 at 4,000 people, twice that at 1,000. Measured within 10 % of the formula.
- Cuts through strong linkage: `alone` at least .05 further off than `chain`; `chain` within .01 of the sum over all combinations. Cuts with .5: `settled` within .02 of `chain`.

## First round: what came out

Distance from the exact score (`off`), means over 240, 80 and 40 traits; standard errors .010 to .025 with 1 place, .015 to .029 with 4 and .012 to .023 with 16:

| | 1 place | 4 places | 16 places | 16 places, .5 across the cuts |
|---|---|---|---|---|
| one solution | .402 | .588 | .568 | .599 |
| `whole`, 64 orders | .192 | .273 | .349 | .342 |
| `alone`, 4 orders | .243 | .340 | .340 | .365 |
| `alone`, 16 orders | .204 | .272 | .276 | .303 |
| `alone`, 64 orders | .192 | .251 | .254 | .283 |

The same traits compared pair by pair, less `whole` with 64 orders (standard error):

| at 16 places | off, `alone` 4 orders | off, `alone` 16 orders | r2, `alone` 16 orders |
|---|---|---|---|
| no linkage across the cuts | -.009 (.010) | -.073 (.013) | +.0034 (.0009) |
| .5 across the cuts | +.022 (.007) | -.040 (.008) | +.0029 (.0008) |
| no linkage, 1,000 people | +.011 (.008) | -.051 (.009) | +.0023 (.0010) |
| cuts through strong linkage | +.124 (.015) | +.101 (.014) | -.0078 (.0017) |

- **The rule is not met.** Four orders hold the first point without linkage across the cuts, but not with .5. The second point fails: from 1 to 16 places the distance grows by .098 with
  4 orders and .062 with 64. All of that growth lies between 1 and 4 places; from 4 to 16 it is .000 and .003, while `whole` grows by another .077.
- **Weight doesn't pile up on one solution.** The number of whole solutions the weights are worth grows from 1.6 to 7.5 with the genome. That is just far fewer than the combinations there are.
- **Cuts have to avoid strong linkage.** `chain` was meant to rescue cuts through it and doesn't: with 64 orders .475 at 16 places, against .468 for `alone` and .379 for `whole`.
- **Elsewhere the simplest way is enough:** `settled` and `chain` come at most .005 nearer than `alone`.
- **Forecasts that were wrong:** one solution alone is further off (.57, not .45); 4 orders are worse (.34, not .28); r2 gains .005, not .015; and scores claim too much spread, 1.2 to 1.3 times
  the exact one, where .65 to .80 was expected. The couplings between places without linkage agree with the formula to 4 % at 4,000 people and 16 places.

## Second round: the rule and the forecast (written before it was run)

Sixteen orders were picked after seeing the first round, so they need fresh traits: seeds 1000 to 1039, 16 and 64 places, no linkage or .5 across the cuts.

`alone` with 16 orders replaces `whole` with 64 if, in all four settings, it is nearer to the exact score by more than two paired standard errors, its r2 is not lower by more than two, and its
distance grows by at most .03 from 16 to 64 places.

| forecast of `off` | 16 places | 64 places | 16 places, .5 | 64 places, .5 |
|---|---|---|---|---|
| `whole`, 64 orders | .35 | .42 | .34 | .41 |
| `alone`, 16 orders | .28 | .28 | .30 | .30 |

r2 of `alone` with 16 orders less `whole` with 64: +.003 at 16 places, +.005 at 64.

## Second round: what came out

The rule is met in all four settings. Distance from the exact score (`off`), 40 fresh traits each, standard errors .005 to .012 (first line .011 to .022):

| | 16 places | 64 places | 16 places, .5 | 64 places, .5 |
|---|---|---|---|---|
| one solution | .596 | .584 | .580 | .600 |
| `whole`, 16 orders | .372 | .458 | .372 | .462 |
| `whole`, 64 orders | .334 | .444 | .329 | .452 |
| `alone`, 16 orders | .261 | .290 | .280 | .298 |
| `alone`, 64 orders | .238 | .269 | .261 | .275 |

`alone` with 16 orders less `whole` with 64, trait by trait (standard error):

| | 16 places | 64 places | 16 places, .5 | 64 places, .5 |
|---|---|---|---|---|
| off | -.073 (.011) | -.155 (.008) | -.048 (.008) | -.153 (.007) |
| r2 | +.0020 (.0007) | +.0092 (.0011) | +.0036 (.0010) | +.0092 (.0012) |

- From 16 to 64 places `alone` moves away by .029 (.012) and .018 (.013), just inside the .03 allowed; `whole` with 64 orders by .111 and .123.
- **With 64 places more orders hardly help whole-solution weights:** .458 with 16, .444 with 64. A stopping rule that waits until their average stands still would stop, and be wrong.
- The forecasts of `off` were right within .03 but one: `whole` with 64 orders at 64 places and .5 is at .45, not .41. r2 gains more at 64 places than expected (.009, not .005).
- Intervals stay too wide in every average: spreads 1.20 to 1.27 times the exact one, 92 to 96 % of true values inside 90 % intervals.

## Third round: the rule and the forecast (written before it was run)

In real genomes the strongest link across a well-chosen cut usually lies between .7 and 1. So, with 64 places and seeds 2000 to 2039: .8 across every cut, .9 across every cut, and .9 across
every fourth cut with none elsewhere.

Weights per place are built if `alone` with 16 orders is, with .8 and with every fourth cut at .9, not further from the exact score than `whole` with 64 orders and not lower in r2, each by more
than two paired standard errors. If only .9 across every cut fails, cuts are chosen so that few carry that much. If .8 fails, neighbouring places need one weight together.

| forecast of `off` | .8 everywhere | .9 everywhere | .9 at every fourth |
|---|---|---|---|
| `whole`, 64 orders | .45 | .45 | .45 |
| `alone`, 16 orders | .34 | .41 | .32 |

r2 of `alone` with 16 orders less `whole` with 64: +.006, +.002 and +.008.

## Third round: what came out

The rule is met, and the case that was allowed to fail, .9 across every cut, holds as well. Distance from the exact score (`off`), 40 fresh traits each, standard errors .005 to .014:

| | .8 everywhere | .9 everywhere | .9 at every fourth |
|---|---|---|---|
| one solution | .623 | .633 | .620 |
| `whole`, 16 orders | .485 | .498 | .470 |
| `whole`, 64 orders | .466 | .484 | .460 |
| `alone`, 16 orders | .375 | .428 | .315 |
| `alone`, 64 orders | .355 | .408 | .293 |
| `settled`, 16 orders | .347 | .391 | .304 |
| `chain`, 16 orders | .338 | .403 | .297 |

`alone` with 16 orders less `whole` with 64, trait by trait (standard error):

| | .8 everywhere | .9 everywhere | .9 at every fourth |
|---|---|---|---|
| off | -.092 (.008) | -.057 (.008) | -.145 (.009) |
| r2 | +.0054 (.0010) | +.0042 (.0011) | +.0097 (.0009) |

- **Strong links cost part of the gain, not all of it.** With .9 across every cut the gain in distance is about a third of what it is without linkage (-.155).
- Taking the neighbours into account (`settled`, `chain`) brings the score .01 to .04 nearer. The simplest way is enough to start with.
- The forecasts were right within .035. r2 gains .002 more than expected with .9.
- Intervals stay too wide: with `alone`, spreads are 1.26 to 1.29 times the exact one, and 94 to 95 % of true values lie inside 90 % intervals.
