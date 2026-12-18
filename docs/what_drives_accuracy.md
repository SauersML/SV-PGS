# What drives accuracy

<!-- version -->
*7 of the 10 results behind this page were made before d0c49a9b (2026-12-17). Since then measured traits are fitted in another way, so the page says how the package did, and not how it does now.*
<!-- /version -->

What the experiments in [`benchmarks/results`](../benchmarks/README.md#results) say when they are put side by side. First
what lies in the people and their genotypes, whatever the method, then what the fit itself loses.

Accuracy is r2, the squared correlation of the score with the true genetic value in people who weren't used for
training. Newer results give it a minus sign where the score points the wrong way. ± is one standard error over the
simulated traits. A finding is *shown* if its 95% interval stays clear of zero on ten traits or more, *likely* if it does
so on fewer, and otherwise *a hint*.

All of it comes from simulated traits, unless it says otherwise. Most of them lie in one region of chromosome 22 that
explains about 60 times as much of the trait as such a region does in reality
([`ceilings`](../benchmarks/results/ceilings)). The order of the findings should carry over better than their sizes.

## 1. It matters most whom the score was trained on

With 10,000 people from five ancestry groups in training instead of 10,000 Europeans, r2 in admixed Africans rises from
0.290 to 0.565, by 0.275 ± 0.043. Europeans lose 0.080 ± 0.019, because fewer of them train. Over everybody it is a gain
of 0.146 ± 0.034.

- **How sure:** shown, on 14 traits. In all of them a variant has the same effect in every group. If real effects
  differ, the gain is smaller.
- **What follows:** a score meant for several ancestries should be trained on all of them.
- **Where:** [`sv_gain`](../benchmarks/results/sv_gain), `fits.tsv`: method `full` with all variants, `trained` `all`
  less `EUR`, paired by seed.

## 2. A variant counts once it is strong enough to be found

What decides is the number of people in training times the share of the trait's variance that the variant explains. It
was measured on structural variants (SVs, 50 bp or more): how much of the part of an SV's effect that its neighbours
can't carry does the best possible score hold? That is the exact posterior mean under the prior that drew the effects.

| People x share of the variance | Held by the best possible score |
|---|---|
| 1 to 3 | 0.19 ± 0.03 |
| 3 to 10 | 0.53 ± 0.06 |
| 10 to 30 | 0.79 ± 0.06 |
| 30 to 100 | 0.97 ± 0.03 |

- **How sure:** shown, on 227 SVs of 18 traits. Where the region explained a tenth as much of the trait, even the best
  score held less of a strong SV than this table says. An earlier fit held less than half as much as the best score
  between 3 and 10, and as much above 30. Today's hasn't been measured.
- **What follows:** with 100,000 people, expect little of an SV that explains less than 0.003% of the trait's variance,
  and nearly all of one that explains 0.03% or more.
- **Where:** [`ceilings`](../benchmarks/results/ceilings), `fitted.tsv`.

## 3. SVs help if their effects are larger than other variants', and then with every method

Where SVs hold 57% of the genetic variance, giving them to the score raises r2 from 0.43 to 0.60, by 0.18 ± 0.02. Three
other methods gain 0.11 to 0.17 on traits of the same kind, so the gain lies in the data and not in the method. But
where SVs are neither more often causal than other variants nor stronger, even the best possible score gains nothing.
With 1% of all variants causal it gains:

| Variance of a causal SV, against another causal variant's | Strong signal | Signal of a real trait |
|---|---|---|
| the same | 0.002 ± 0.001 | 0.000 |
| 10 times | 0.041 ± 0.007 | 0.006 ± 0.006 |
| 30 times | 0.088 ± 0.014 | 0.012 ± 0.007 |

These gains count only if the fit can win them. With every neighbour there and the signal of a real trait, SVs that are
10 times as often causal and then have 10 times the variance could still add 0.013 ± 0.006. A fit with one density for
all variants gained 0.0003 ± 0.0001. So the fit has to learn how strong SVs are, apart from other variants.

SVs that are guessed from their neighbours, as a reference panel does it, bring less than half of what their true
genotypes bring: 0.09 of 0.22 where they matter most. SVs that were called in only a quarter of the people bring an
eighth, 0.013 ± 0.001 of 0.106, and show no effects where there are none. That was measured with a simpler model, one
variance for each kind of variant.

Over 102 small simulated studies, in which SVs hold up to 80% of the genetic variance, they add 0.032 of r2 (95% interval
0.019 to 0.044; fit of 667d2a80, 18 December). In the third of the studies with the fewest errors in the SVs' genotypes it
is 0.051 (0.024 to 0.078), in the third with the most 0.010 (-0.004 to 0.025).

In real people nothing of this has been seen yet: over the expression of 319 genes in 730 people SVs added -0.0001 of
the variance on average (95% interval -0.008 to 0.003).

- **How sure:** shown, on 17 traits for the fit and 64 for each row of the table. With every neighbour, on 16 traits, it
  is shown that one density gains no more than 0.0005; that 0.013 could be had is a hint. The sizes in the table aren't
  sure: only one in seven of the SVs' neighbours was there, which makes the gain too large, and the simulated people are
  mosaics of few haplotypes, which makes it too small. That fewer errors in the SVs' genotypes help is likely: the
  thirds differ in other things too.
- **What follows:** the rule in [`when_svs_help.md`](when_svs_help.md).
- **Where:** [`sv_gain`](../benchmarks/results/sv_gain), [`contest`](../benchmarks/results/contest),
  [`ceilings`](../benchmarks/results/ceilings), [`called_svs`](../benchmarks/results/called_svs),
  [`sv_gain_all_records`](../benchmarks/results/sv_gain_all_records),
  [`expression`](../benchmarks/results/expression), `summary.tsv`; [`drivers`](../benchmarks/results/drivers).

## 4. In a small study, a measured trait loses most by what the fit has to learn

Over 102 simulated studies of 1,000 to 8,000 people r2 is 0.450, where the best possible score has 0.490 and ridge
regression 0.333. So the fit loses 0.039 (95% interval 0.031 to 0.048), more where the heritability is low: 0.054 in the
third of the studies with the lowest, 0.019 in that with the highest. Its lead over ridge regression is largest where few
variants have an effect: 0.165 in the third with the fewest, 0.082 in that with the most.

Most of the loss is in the learning. A fit learns from the trait itself how many variants have an effect and how large the
effects are. With 1,000 people that costs 0.015 to 0.067 of r2, against the same fit that is told, and more without
linkage disequilibrium (LD) than with it. The rest costs next to nothing: told the law of the effects, the fit's r2 is within 0.005 of the exact answer's.
With 100,000 people and 100,000 variants r2 under the learned law is within 0.006 of that under the true one.

The learning can also fail. In 3 of 480 traits it ended at 41 times the true variance or far more, all three in strong
LD where every variant has an effect, and the fit still counted as converged.

- **How sure:** the loss is shown, on 241 traits, with the fit of 667d2a80 (18 December). That it lies in the learning is
  shown for 1,000 people and 600 variants, on 60 traits in each of eight settings, with the fit as it was when it began to sample the effects;
  how it learns has changed since. For 100,000 people it is a hint, from two traits.
- **What follows:** with 2,000 people and a heritability of 0.5 a 90% interval of a person's score holds the truth for 89
  to 91% of new people. With 1,000 people and a heritability of 0.05 or 0.2 it held 81 to 89%, with the older fit. Trust
  the interval of a single SV less: where every variant has an effect it held 64 to 70%.
- **Where:** [`drivers`](../benchmarks/results/drivers); [`correctness`](../benchmarks/results/correctness), `sampled.tsv`;
  [`ranges_of_scores`](../benchmarks/results/ranges_of_scores);
  [`learn_on_genotypes`](../benchmarks/results/learn_on_genotypes).

## 5. For yes/no traits the fit learns too little, and ridge regression can be better

Yes/no traits are still fitted by a search for one best prior. Where every variant has a small effect it finds 0.3 to 0.8
of the genetic variance, and ridge regression that is told the true variance is better by 0.020 ± 0.002 with 50% cases
and by 0.012 ± 0.001 with 10%. With about 40 cases among 2,000 people the fit reached an r2 of 0.011, logistic ridge
regression 0.015 and the best possible score 0.018. Told the true prior the same fit reached 0.017, so the loss is in the
learning. The scores are also too sure of themselves: their 90% intervals hold the truth in 66 to 78% of the people.

- **How sure:** likely, on two times four traits with many cases and ten with few. The search was repaired several times
  since, and these traits weren't fitted again.
- **What follows:** with a few hundred cases, compare with logistic ridge regression before you trust a score. The
  repair is to sample the effects of yes/no traits too, as for measured ones.
- **Where:** [`binary`](../benchmarks/results/binary), [`forty_cases`](../benchmarks/results/forty_cases),
  [`correctness`](../benchmarks/results/correctness).

## What we had expected, wrongly

- **SVs would add more in other ancestries than in the one that trained,** because an SV's effect carries over better
  than its neighbours do. They add less: per unit of their share of the variance 0.18 in admixed Africans against 0.32
  in Europeans. Half of the SV variance there lies in SVs that no European in training carries
  ([`sv_gain`](../benchmarks/results/sv_gain)).
- **SVs guessed from their neighbours would bring less than a tenth of the gain.** They bring 27% to 39% of it
  ([`ceilings`](../benchmarks/results/ceilings)).
