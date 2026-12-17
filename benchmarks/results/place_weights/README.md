# Should each place in the genome have its own weights when a fit averages over its solutions?

*Everything here was written before any result was seen.*

## The question

Between records in strong linkage a fit has several solutions that explain a trait about equally well. Today it is solved again in up to 64 random orders, and
every whole solution gets one weight, exp(ELBO). In a longer genome every order makes its own choice at every ambiguous place. Whole solutions then differ in endless
combinations, their ELBOs lie further and further apart, and the weight falls on a few of them: the average stops averaging. With a weight for each solution **at each
place**, a few orders already give every combination of what they found.

Does that hold, and what does it cost that places are not quite independent?

## What is compared

`benchmarks/place_weights.py`: a genome of 1, 4 or 16 places of 12 records (neighbours correlate at .97), 4,000 people, effects that are large with
probability 1/12 and small otherwise. Prior and noise are known, so only the averaging differs. Every place carries the same signal at every length. The same 66 solutions
(from zero, from the ridge means, from zero in 64 random orders) are averaged with one weight each (`whole`), place by place (`alone`), place by place with the others' average moves taken into account
(`settled`), and with neighbouring places summed exactly (`chain`). The yardstick is the exact posterior, from a sampler that draws 12 records at a time from all
their 4,096 combinations. Three harder cases: 1,000 people; places correlated at .5 across the cuts; and cuts straight through strong linkage (.97).

`off` is the root mean square distance of a score from the exact one, in standard deviations of the exact posterior. `spread` is the score's own standard deviation as a share of the exact one.

## How it will be judged

Weights per place are the design to build if

- at 16 places they come at least as near to the exact score after **4** orders as whole-solution weights after **64**, on average over the traits, where the cuts carry no
  linkage and where they carry .5; and
- their distance from the exact score grows by at most .05 from 1 to 16 places.

If cuts through strong linkage miss the first point with `alone` but not with `chain`, neighbours have to be summed exactly. If `chain` misses it too, cuts must avoid linkage.

## What is expected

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
