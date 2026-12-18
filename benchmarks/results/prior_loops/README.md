# Is the rewritten search of the prior better than the one in main?

<!-- version -->
*Made with 268bf873 (2026-12-16), the newest of 4 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*Everything on this page except the answer and the section "Results" was written before the fits that count were seen, and all but "Changed after
the first results" before any.*

**Question.** The search that learns the prior was written a second time, as the ascent of one function in four kinds of moves. It is shorter and
easier to follow, and it certifies a fit only after every annotation has been tried. Does it predict better than main's search, or as well in the
same time?

**Compared.** Main at `e02d51091` and the rewritten search at `268bf8732` (at first `619035497`, see below), each with the full prior, on the same simulated people and traits, one
after the other on the same seven processors; which of the two goes first changes from trait to trait. Twelve traits at 10,000 people (annotated,
sparse, classes and sv_10_often with seeds 0 and 1; wrong, infinitesimal, sv_per_record and binary_20 with seed 0) and two at 30,000 (annotated and
sv_10_often, seed 0), all with heritability 0.05. A second group of eight at 10,000 people is weak or yes/no: sparse,
annotated and classes at heritability 0.007 and sv_10_often at 0.008; binary_5 (seed 0) and binary_20 (seed 1) at 0.05, and both at 0.007, seed 0.
It was added before any result was seen, because few cases and weak signals are where the package has to be most accurate. r2 is measured on 20,001 people who are in no fit, against their true genetic value.

**Answer.** No. Over the 6 of twelve traits that both searches finished, r2 is -.0037 (95% interval -.0248 to +.0173); the rule asked for +.01 with the whole
interval above zero. The rewritten search ran over 3,000 seconds on the other 6, of which main finishes 5 in 175 to 1,410 seconds, and took 2.7 times as long on
those it finished. Main keeps its search, and the rewritten one was never part of it.

## Results

Only the fits with the repaired last step. V is read where each search ended, for a fit over its limit at the last end it wrote down. Every fit, the first round's
too, is in `fits.tsv`.

| Trait | r2, main | r2, rewritten | Difference | V, rewritten less main | Main ends | Rewritten ends | Seconds, main | Seconds, rewritten |
|---|---|---|---|---|---|---|---|---|
| sparse, seed 0 | .5617 | .5207 | -.0410 | +.72 | certified | certified | 154 | 2,003 |
| sparse, seed 1 | .8386 | .8371 | -.0015 | +.39 | certified | open | 279 | 1,509 |
| annotated, seed 0 | .6277 | .6278 | +.0001 | +.01 | open, an earlier state returned | certified | 908 | 566 |
| annotated, seed 1 | .4852 | .4857 | +.0006 | +1.32 | open | open | 376 | 1,783 |
| classes, seed 0 | .7043 |  |  | +6.90 | certified | over the limit | 280 | > 3,000 |
| classes, seed 1 | .5956 | .5945 | -.0011 | +.56 | open, an earlier state returned | open, an earlier state returned | 1,402 | 1,574 |
| sv_10_often, seed 0 | .5650 |  |  | +.00 | certified | over the limit | 175 | > 3,000 |
| sv_10_often, seed 1 | .5122 |  |  | -.07 | certified | over the limit | 209 | > 3,000 |
| wrong, seed 0 | .8926 |  |  | +.00 | certified | over the limit | 207 | > 3,000 |
| infinitesimal, seed 0 |  |  |  | -.04 | over the limit | over the limit |  | > 3,000 |
| sv_per_record, seed 0 | .4605 |  |  | +.00 | open | over the limit | 1,410 | > 3,000 |
| binary_20, seed 0 | .1066 | .1270 | +.0204 | +1.32 | open, an earlier state returned | open | 614 | 1,114 |

The weak and yes/no traits that were fitted again. The rewritten search ran over the limit on 4 of 4, so they say nothing about its accuracy there:

| Trait | r2, main | r2, rewritten | Difference | V, rewritten less main | Main ends | Rewritten ends | Seconds, main | Seconds, rewritten |
|---|---|---|---|---|---|---|---|---|
| binary_20, seed 1 | .4052 |  |  | +.00 | certified | over the limit | 271 | > 3,000 |
| binary_5, heritability .007, seed 0 | .0001 |  |  | +.00 | certified | over the limit | 181 | > 3,000 |
| binary_20, heritability .007, seed 0 | .0000 |  |  |  | open | over the limit | 255 | > 3,000 |
| sparse, heritability .007, seed 0 | .0003 |  |  | +.00 | certified | over the limit | 125 | > 3,000 |

**What was learned.**

- **A higher V of about one nat says nothing about r2 at this size.** The rewritten search ended at a V higher by more than .01 on 6 of the 6 traits it finished, by up
  to 1.3 nats. One of them predicts clearly better (binary_20, seed 0) and one clearly worse (sparse, seed 0).
- **The last step blurs three pairs.** Main still had the old one here, and it put an earlier state back on annotated, seed 0; classes, seed 1; binary_20, seed 0. So the gain on binary_20
  may come from the repaired last step and not from the search.
- **It releases penalty weights of pure noise columns that main keeps closed:** annotated, seed 1; classes, seed 0; sparse, seed 0. A release that is accepted for any rise in V above its numerical error lets such columns in.
- **On classes, seed 0, it found a V 6.9 nats above main's** before it ran over the limit, with noise columns among the released ones. What that
  place predicts isn't known from these fits.
- **It certifies fewer fits:** 2 of twelve, main 6. Main's certificate doesn't say that every annotation was tried; the rewritten one's did.

**100,000 people.** One simulated trait, measured apart from these fits, each version once. Neither has been scored yet, so it says nothing about accuracy.
[`rounds_100k.tsv`](rounds_100k.tsv) has every round: V, its error, and the released weights as `block:value` (7 is the density's place and width, 8 is `in_exon`).

- Both first searches ended at the same V, -139,980.97.
- The rewritten search (`619035497`, 64 processors) was stopped after 12,341 s in its second search. It stood at V -139,971.0 (error 1.2) with two weights
  released: the density's place and width, and `in_exon`. Records in exons are five times as likely to be causal in this simulation, so that release is right.
- Main (`8d4c36ac`, 16 processors) tried the same release and ended its second search after 7,827 s without it, uncertified, at V -139,981.0 (error .04). Its last plan
  promised 1,829 nats, and none of eight trials gave a certified rise. So main left a true annotation closed, about 10 nats lower. This is a fault of main's search. It was
  repaired in several places after this version, and whether today's main releases `in_exon` here isn't known yet.
- Main then fitted the trait a second time, from the start. Its first fit had been prepared with the band. At its end an earlier state was put back, because its ELBO was the highest,
  and the acceptance check refused the fit. That was one of five reasons, and the fit was uncertified without it too. So the trait was fitted again without the band, in about
  2,740 of the run's 13,658 s. This second fit, `search_number` 2 in the table, is the one main returned: V -139,981.83, no weight released, not converged.
- The two fits' V can't be compared to a tenth of a nat. Where neither has a released weight, the first stands at -139,981.61 and the second at -139,981.83, with errors near .001.
  So about .2 of the .86 between their ends comes from the way they were computed.
- The seconds are no comparison of speed: the processors differ in number, and this main has two speedups that the rewritten version lacks (`a3e7abe5`, `0c052506`).
  In the table above neither version has them; both rest on the same main, `abbf7fb2`.

## How it was judged

The rewritten search replaces main's if one of these holds, and is given up for good if neither does:

1. It predicts better: the mean paired difference in r2 is above zero with its whole 95% interval.
2. It is not slower: the geometric mean of the ratios of seconds is at most 1 on the traits where main tried its annotations, and it predicts no
   worse (the interval of the mean paired difference in r2 lies above -.002).

The weak and yes/no traits are read by themselves as well. A mean gain in r2 there, with its whole 95% interval above zero, is a reason for the
rewritten search like the first one; a mean loss of more than .002 there is a reason against it, whatever the twelve show.

Two traits stay outside all averages because they were picked for a fault: wrong, seeds 1 and 2, at 10,000 people. On seed 1 main is known to lose its
way at 5,000 people.

A fit that doesn't end within its limit (3,000 s at 10,000 people, 12,000 s at 30,000) counts with the limit as its time and stays out of the
comparison of r2. V, the criterion both searches climb, is reported at both ends with its numerical error, and so is whether each fit was certified.

Main certifies some fits without ever trying their annotations. Those traits stay out of the comparison of time, and their number is given.

## Changed after the first results

The first fits showed a fault outside both searches. After the search, the fit put back the state with the highest ELBO seen on the way. The ELBO
lacks the price that V charges for a released penalty weight, so the fit could return a place that its search had left for a higher V. That
happened in all three fits the rewritten search had finished, and in none of main's four beside them. So their r2 is not that of the place the
search found:

| Trait | r2, main | r2, rewritten (state put back) | V, rewritten less main | Seconds, main | Seconds, rewritten |
|---|---|---|---|---|---|
| sparse, seed 0 | .5617 | .5247 | +.725 | 156 | 2,458 |
| sparse, seed 1 | .8386 | .8364 | +.393 | 239 | 1,469 |
| wrong, seed 1 (outside the averages) | .3873 | .4167 | no V at its end | 184 | 1,661 |

The rewritten search also ran over its limit on sv_per_record, seed 0 (main 810 s, r2 .4605, not certified) and on wrong, seed 2 (main 204 s, r2
.7443).

`268bf8732` repairs this: a search that has ranked its places by V keeps its answer. Nothing else differs from `619035497`. All traits are fitted
again with both versions, and only those fits count. Main keeps the old last step in this comparison, because its fits here were not touched by it;
wherever one is, the table will say so.

**A stricter rule, set before any of the new fits was seen.** The times above are out of reach for 100,000 people and very many traits, even at half
of them, which is the most the repair can save. So the second way to win, by speed, is gone. The rewritten search replaces main's only if its r2 is
higher by .01 or more on average, with the whole 95% interval above zero. These are its last runs: the twelve traits at 10,000 people, and of the
second group binary_20 (seed 1) at .05, binary_5, binary_20 and sparse at .007. The rest of the second group, the two traits at 30,000 people and wrong,
seeds 1 and 2, are not fitted again.

## What was expected

Several smaller comparisons had been seen before: the rewritten search ended at the same r2 and was slower. In numbers, written down before the fits, with what came out beside them:

| What | Expected | Range | Came out |
|---|---|---|---|
| r2, rewritten less main, mean over the traits both finish | 0 | -.002 to .002 | -.0037, on six traits |
| Seconds, rewritten over main, geometric mean where main tried its annotations | 2 | 1.3 to 5 | 2.7 on all six, whether main tried them or not |
| r2, rewritten less main, mean over the weak and yes/no traits | 0 | -.002 to .004 | not known: the rewritten search finished none |
| V at the end, rewritten less main, the lowest of all traits | | above -.1 | -.07 |
| Of twelve traits, certified by main | 10 | 8 to 12 | 6 |
| Of twelve traits, certified by the rewritten search | 8 | 5 to 12 | 2 |

Both searches certified far fewer fits than expected.

## What this can't show

- Anything about 100,000 people, where both searches are measured separately.
- Whether single parts of the rewritten search would help main's. Each of them has to be judged by itself.

## Command

The two versions are the tags `experiment/prior_loops/61903549` and `experiment/prior_loops/268bf873`; main is `e02d51091`. The cohort is made as for
[`prior_range`](../prior_range). For each trait and each version, in turn on the same seven processors:

    python -m benchmarks.prior_study.arms fit --cohort COHORT --arm full --train 10000 --scenarios sparse \
        --heritabilities 0.05 --seeds 0 --band --out OUT

`--band` is left out for yes/no traits. `fits.tsv` has each fit's seconds, cores, memory, processor, V and released weights.
