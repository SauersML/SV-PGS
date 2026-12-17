# What do structural variants add when every variant is there and the signal is as weak as in a real trait?

*The fits are running. The question and what is expected were written down before the first result.*

**Question.** In [`sv_gain`](../sv_gain/README.md) the structural variants (SVs, 50 bp or more) had only one in seven of their neighbours and
a far stronger signal than in a real trait. What is left of their gain when every record of the region is there, and when each variant
explains as little as in a study of 100,000 people?

**What is compared.** The same people, traits and noise with the SVs and without them, under the package's default prior (`full`), one
density for all records (`one_density`) and the prior the effects were drawn from (`oracle`). The difference between the first two and the
last says what the fit loses, the gain under the last what the data can give.

- **Records:** all 72,508 in 5 Mb of chromosome 22, 176 of them SVs.
- **Traits:** `sv_10_often`, seeds 200 to 215. 1% of the other records and 10% of the SVs are causal, a causal SV has 10 times the
  variance. In earlier seeds the SVs hold 15% of the genetic variance on average.
- **People:** 10,000 to train, from all ancestry groups or Europeans only, and 20,001 held out in five groups.
- **Strength of the signal:** heritability 0.05 and 0.008 for the region. With 10,000 people, 0.008 says as much about each variant as
  0.0008 does with 100,000, which is the region's part of a trait with heritability 0.5. A few traits with 99,999 people at 0.0008
  check that.

**How it will be read.**
- The gain is the difference in r2 with the true genetic value, paired by trait, and that difference per share of the genetic variance
  in SVs. It counts as shown if it is above two standard errors.
- A fit that doesn't converge stays in the mean and is counted; the converged ones stand beside it.
- 10,000 people at 0.008 and 99,999 at 0.0008 count as interchangeable if their gains differ by less than two paired standard errors.

**What is expected** is in `predicted.tsv`, each value between a low and a high end, from two sources.

*True prior:* exact posterior means under the true prior, for the same drawn effects with other noise and other people of the same recipe.
Low and high are two standard errors over the 16 traits. The true prior's gain counts as predicted right if it is within 0.05 per unit of
the share or two standard errors of the difference, as wrong if it is further off than both, and as not decided if two standard errors are
above 0.10. With one density or the default prior 0.6 to 1 times that gain is expected at 0.05, and less than half of it at 0.008.

*One density and the default prior, trained on all groups:* a judgement from `sv_gain`. The gain per share with one density comes to about
a third of the
one in `sv_gain`, and the fit with one density gets about half of the gain that the true prior gets (0.2 to 0.8 of it). The reason:
SVs that SNPs predict well have little left to add, and here SNPs predict them better than in real people, because all people come
from a few thousand haplotypes. So this set gives a lower end of the gain, as `sv_gain` gives an upper one.

*A third prediction* was made trait by trait, by somebody who hadn't seen this table, and is in [`theory`](../theory/README.md) with its verdict. For the true prior, trained on Europeans at 0.05, it gave a gain per share of
0.34 in Europeans and 0.20 in admixed Africans. That is twice what the fits gain, so it is wrong there. It treats the other records as many small effects, where the prior knows that few have one. Trained on all groups at
0.008 it was right.

**Two predictions disagree.** For the true prior, trained on all groups, the judgement had been a gain of 0.035 (0.015 to 0.06) at 0.05 and
of 0.004 (0 to 0.01) at 0.008. The calculation came later, with the judgement known to its author, and gives the same 0.035 at 0.05 but 0.026
at 0.008. When it was written down, fits trained on all groups were already running, and nobody had read a result of them. The one trained
on Europeans was written down before any such fit was started.
