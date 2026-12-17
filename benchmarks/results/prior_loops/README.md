# Is the rewritten search of the prior better than the one in main?

*The fits are running. Everything on this page was written before any of their results was seen, except the section "Changed after the first
results".*

**Question.** The search that learns the prior was written a second time, as the ascent of one function in four kinds of moves. It is shorter and
easier to follow, and it certifies a fit only after every annotation has been tried. Does it predict better than main's search, or as well in the
same time?

**Compared.** Main at `e02d51091` and the rewritten search at `268bf8732` (at first `619035497`, see below), each with the full prior, on the same simulated people and traits, one
after the other on the same seven processors; which of the two goes first changes from trait to trait. Twelve traits at 10,000 people (annotated,
sparse, classes and sv_10_often with seeds 0 and 1; wrong, infinitesimal, sv_per_record and binary_20 with seed 0) and two at 30,000 (annotated and
sv_10_often, seed 0), all with heritability 0.05. A second group of eight at 10,000 people is weak or yes/no: sparse,
annotated and classes at heritability 0.007 and sv_10_often at 0.008; binary_5 (seed 0) and binary_20 (seed 1) at 0.05, and both at 0.007, seed 0.
It was added before any result was seen, because few cases and weak signals are where the package has to be most accurate. r2 is measured on 20,001 people who are in no fit, against their true genetic value.

**Answer.** Not known yet.

## How it will be judged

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

Several smaller comparisons had been seen before: the rewritten search ended at the same r2 and was slower. The expectations are in `predicted.tsv`.

## What this can't show

- Anything about 100,000 people, where both searches are measured separately.
- Whether single parts of the rewritten search would help main's. Each of them has to be judged by itself.

The table and the script that makes it come with the results.
