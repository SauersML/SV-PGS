# What do structural variants add when every variant is there and the signal is as weak as in a real trait?

<!-- version -->
*Made with cd0941b2 (2026-12-16), the newest of 4 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*The question and what is expected were written down before the first result. The fits with the package's default prior are still missing.*

**Answer.** The data hold a clear gain from SVs, but a prior with one density for all records finds little of it. With the prior the effects were
drawn from, r2 rises by 0.21 (standard error 0.03) per share of the genetic variance that sits in SVs, trained on all ancestry groups at heritability
0.05, and by 0.09 (0.04) where the signal is as weak as in a real trait of 100,000 people. Trained on Europeans it is 0.12 (0.05) and 0.12 (0.03).
With one density it is 0.03 (0.02) and 0.002 (0.001), trained on Europeans 0.04 (0.02) and 0.002 (0.001).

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
a third of the one in `sv_gain`, and the fit with one density gets about half of the gain that the true prior gets (0.2 to 0.8 of it). The reason:
SVs that SNPs predict well have little left to add, and here SNPs predict them better than in real people, because all people come
from a few thousand haplotypes. So this set gives a lower end of the gain, as `sv_gain` gives an upper one.

*A third prediction* was made trait by trait, by somebody who hadn't seen this table, and is in [`theory`](../theory/README.md) with its
verdict. For the true prior at 0.05 it gave a gain per share of 0.34 in Europeans and 0.20 in admixed Africans, trained on Europeans, and 0.32
in both, trained on all groups. That is 1.5 to 2.3 times what the fits gain, so it is wrong there. It treats the other records as many small effects, where the prior knows that few have one. At
0.008 it was right, trained on all groups and on Europeans, though always a little high.

**Two predictions disagree.** For the true prior, trained on all groups, the judgement had been a gain of 0.035 (0.015 to 0.06) at 0.05 and
of 0.004 (0 to 0.01) at 0.008. The calculation came later, with the judgement known to its author, and gives the same 0.035 at 0.05 but 0.026
at 0.008. When it was written down, fits trained on all groups were already running, and nobody had read a result of them. The one trained
on Europeans was written down before any such fit was started.

## What came out

Scored in all held-out people, 16 traits each. Gain in r2 from the SVs, and per share of the genetic variance in SVs (standard error):

| Trained on | Heritability | True prior | per share | calculated | One density | per share |
|---|---|---|---|---|---|---|
| all groups | 0.05 | +0.030 (0.006) | 0.21 (0.03) | 0.25 | +0.004 (0.003) | 0.03 (0.02) |
| all groups | 0.008 | +0.013 (0.006) | 0.09 (0.04) | 0.19 | +0.0003 (0.0001) | 0.002 (0.001) |
| Europeans | 0.05 | +0.017 (0.007) | 0.12 (0.05) | 0.11 | +0.006 (0.003) | 0.04 (0.02) |
| Europeans | 0.008 | +0.016 (0.006) | 0.12 (0.03) | 0.12 | +0.0002 (0.0001) | 0.002 (0.001) |

- **With the true prior the gain is shown in all four cases.** With one density it is above two standard errors at 0.008 trained on all groups, where it is tiny, and just so at 0.05
  trained on Europeans.
- **One density gets less than expected.** At 0.05, trained on all groups, it gains 0.004 where 0.015 (0.005 to 0.035) was expected, an eighth of the true prior's gain and not half. Trained on Europeans it is a third.
  At 0.008 it is about a fiftieth.
- **What is missing is in the prior, not in the working out.** On the same traits at 0.008, trained on all groups, the exact posterior means gain 0.0127 and the fits 0.0126
  ([`exact_posterior`](../exact_posterior/README.md)). Trained on Europeans they gain 0.0150 and 0.0162, a difference of 0.0012 (standard error 0.0010). There the fits without SVs may lose a
  little, 0.0015 (0.0007) in r2.
- **At 0.008, trained on all groups, the calculated gain is twice the fitted one.** It was calculated for the same effects with other noise. With the fits' own noise it
  is the fits' value, so the two differ by the luck of the noise. The best number for these traits is their mean, about 0.019 in r2.
- **In every group.** With the true prior the gain per share at 0.05, trained on all groups, lies between 0.17 (0.04) in Europeans and 0.25 (0.04) in South Asians. Trained on Europeans at
  0.008 it is 0.19 (0.06) in Europeans and 0.08 (0.02) in admixed Africans.
- **Not converged:** none of the fits with the true prior, 11 of 32 with one density at 0.008 trained on all groups, 8 trained on Europeans, 5 and 2 at 0.05. They stay in the means.

**Still missing:** the default prior, which is what a user gets, and the traits with 99,999 people.
