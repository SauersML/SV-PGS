# Can one pass over the records tell which switched-off parts of the prior are worth trying?

*Eleven of the fourteen fits are running. Everything on this page was written before any fit was read, except the section "After the first three traits".*

**Question.** A fit begins with every part of the prior beyond one common density switched off (its penalty weight at infinity), and its search tries each of
them in turn: it opens one weight in the middle of its range, solves for the prior again and compares V. In a plan with 99,537 records and 16 weights, V was
final after 36 of 1,297 passes over the records. The others were tries that found nothing, and each pass takes time in proportion to the number of records. At the place
where all these weights are closed, one pass gives the slope and the curvature of the evidence in every coefficient at once. The quadratic model made of
them says for each weight, and for each value of it, how much V would rise. Is that good enough to skip the tries that find nothing?

**Compared.** For every try in 14 whole fits: what the model promises at the middle of the range and at its own best of 17 values along the range, and
what the full try finds at both. The fits are those of the version that tries every weight (`b1eb88a0`): the set `wide` of `benchmarks/prior_study`, 10,000
people in training, 10,000 records, heritability 0.05; sparse, annotated, classes and sv_10_often with seeds 0 and 1, wrong, sv_per_record, infinitesimal and
binary_5 with seed 0, binary_20 with seeds 0 and 1. The fits' own path is not changed.

**Answer.** Not known yet.

## How it will be judged

The model decides which weights are tried, and where, if all of these hold:

1. Of the tries that raise V by more than the tolerance (.0078 nats), the model misses none that is worth more than .1 nats: its best promise along the range is at least
   -.5 nats there.
2. At least four of five tries have a lower promise, so that they can be skipped.
3. Where the model's best value of the weight isn't the middle, V there is on average not lower than in the middle.

A skipped weight stays without a proof that nothing was missed, as today, where a try sees one value only. So before a fit is certified, every weight that is still off is
tried once in full. If 1 fails, the misses are listed and the model is not used.

## After the first three traits

Read: sparse, seeds 0 and 1, and annotated, seed 0, with 353 tries. Not read when this was written: the other eleven traits.

**The rule above fails on its second point.** No rise is missed, but only 3 of the 353 tries promise less than -.5 nats, where four of five were asked for. The
threshold was a mistake: at the upper end of its range a weight is as good as closed, so the best promise along the range is never far below zero.

| Skipped if the best promise is below | Tries skipped | Of the fits' passes | Rises missed | The largest of them |
|---|---|---|---|---|
| 0 | 14% | 23% | 0 | |
| .001 | 59% | 49% | 0 | |
| .0078, the tolerance | 63% | 52% | 3 of 24 | .019 nats |
| .05 | 69% | 58% | 13 of 24 | .070 nats |

**The second rule, for the eleven traits that are not read yet.** A weight isn't tried if its best promise along the range is below the tolerance. The model is used for
that if on those eleven traits both of these hold:

1. No skipped try is worth more than .1 nats.
2. The skipped tries hold at least 40% of the passes of all tries.

Expected: both hold, with about half of the passes saved. So the model can at best halve this part of the work; the large factor hoped for above isn't there, because many
tries promise a rise that the full solution doesn't keep.

## What was expected

1 holds, 2 holds with about nine of ten, and 3 holds clearly for the weights of the density, where the best place is known to lie far from the middle in some traits.
The model should fail most for the density, because the evidence is far from quadratic there, and least for annotations.

## What this can't show

- The gain in time. That needs whole fits of both versions, one after the other on the same processors.
- Whether a higher V predicts better.
