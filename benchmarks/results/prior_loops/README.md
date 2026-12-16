# Is the rewritten search of the prior better than the one in main?

*The fits are running. Everything on this page was written before any of their results was seen.*

**Question.** The search that learns the prior was written a second time, as the ascent of one function in four kinds of moves. It is shorter and
easier to follow, and it certifies a fit only after every annotation has been tried. Does it predict better than main's search, or as well in the
same time?

**Compared.** Main at `e02d51091` and the rewritten search at `619035497`, each with the full prior, on the same simulated people and traits, one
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

## What was expected

Several smaller comparisons had been seen before: the rewritten search ended at the same r2 and was slower. The expectations are in `predicted.tsv`.

## What this can't show

- Anything about 100,000 people, where both searches are measured separately.
- Whether single parts of the rewritten search would help main's. Each of them has to be judged by itself.

The table and the script that makes it come with the results.
