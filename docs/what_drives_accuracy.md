# What drives accuracy

What the experiments in [`benchmarks/results`](../benchmarks/README.md#results) say when they are put side by side, the largest effect first.

Accuracy is r2, the squared correlation of the score with the true genetic value in people who weren't used for training. ± is one standard
error over the simulated traits. A finding is *shown* if its 95% interval stays clear of zero on ten traits or more, *likely* if it does so on
fewer, and otherwise *a hint*.

All of it comes from simulated traits, most of them in one region of chromosome 22, where a variant explains far more than in a real trait.
The order of the findings should carry over better than their sizes.

## 1. It matters most whom the score was trained on

With 10,000 people from five ancestry groups in training instead of 10,000 Europeans, r2 in admixed Africans rises from 0.290 to 0.565, by
0.275 ± 0.043. Europeans lose 0.080 ± 0.019, because fewer of them train. Over everybody it is a gain of 0.146 ± 0.034.

- **How sure:** shown, on 14 traits. In all of them a variant has the same effect in every group. If real effects differ, the gain is smaller.
- **What follows:** a score meant for several ancestries should be trained on all of them.
- **Where:** [`sv_gain`](../benchmarks/results/sv_gain), `fits.tsv`: method `full` with all variants, `trained` `all` less `EUR`, paired by seed.

## 2. A variant counts once it is strong enough to be found

What decides is the number of people in training times the share of the trait's variance that the variant explains. It was measured on structural
variants (SVs, 50 bp or more): how much of the part of an SV's effect that its neighbours can't carry does the score get right?

| People x share of the variance | SV-PGS | SV-PGS, told the true prior |
|---|---|---|
| 1 to 3 | -0.01 ± 0.04 | 0.14 ± 0.06 |
| 3 to 10 | 0.35 ± 0.07 | 0.60 ± 0.11 |
| 10 to 30 | 0.71 ± 0.07 | 0.85 ± 0.05 |
| 30 to 100 | 0.92 ± 0.08 | 0.92 ± 0.10 |

- **How sure:** shown. The first column has 127 SVs of 14 traits, the second 93 SVs of ten of them, all trained on Europeans. With all groups in
  training the steps are similar.
- **What follows:** with 100,000 people, an SV that explains less than 0.003% of the trait's variance adds next to nothing, and one that explains
  0.03% nearly all it has.
- **Where:** [`sv_gain`](../benchmarks/results/sv_gain), `recovered.tsv`.

## 3. SVs add accuracy if they carry variance, and with every method

Where SVs hold 57% of the genetic variance, giving them to the score raises r2 from 0.43 to 0.60, by 0.18 ± 0.02. That is about 0.03 for every
tenth of the variance. Three other methods gain 0.11 to 0.17 on traits of the same kind, so the gain lies in the data and not in the method.

- **How sure:** shown, on 17 traits. Its size isn't: the simulated SVs had only one in seven of their neighbours, and nobody knows how much of the
  variance real SVs hold. In real people the neighbours miss 47% of an SV rarer than 1% and 17% of one from 5% on. With many people in training
  an SV adds no more than that part of its effect.
- **What follows:** the rule in [`when_svs_help.md`](when_svs_help.md). The same with every neighbour there is being measured in
  [`sv_gain_all_records`](../benchmarks/results/sv_gain_all_records), and real gene expression in [`expression`](../benchmarks/results/expression).
- **Where:** [`sv_gain`](../benchmarks/results/sv_gain), [`contest`](../benchmarks/results/contest).

## 4. Inside the fit, the learned prior loses the most

The prior says how many variants have an effect and how large the effects are. The fit learns it from the data, and two kinds of trait lose by that.

**SVs that have an effect more often than other variants, and a larger one.** With the true prior r2 is 0.018 ± 0.007 higher over everybody. On the
same traits without the SVs it isn't higher at all (-0.004 ± 0.006). So the loss sits in the SVs: it is the gap between the two columns above.

**Many causal variants in strong linkage disequilibrium (LD).** The fit reaches 0.479 where a simpler search reaches 0.545. That search assumes effects of one
size per standardized genotype, as these traits have them. The fit starts from one size per allele, and between two variants of a trait the two
can differ by a factor of 2,000. Its curve over frequency could correct that but stayed switched off in 15 of 16 fits. In the other one r2 was 0.53 instead of 0.42.

- **How sure:** the first loss is shown, on ten traits. The second is likely, but smaller on average than here: the four traits were chosen
  because they lose most. That the curve is the reason is a hint, from one fit.
- **What follows:** a repair that tries every curve before a fit may end is being tested in [`prior_untried`](../benchmarks/results/prior_untried).
  [`medium_svs`](../benchmarks/results/medium_svs) measures what a prior of their own is worth to SVs, and
  [`prior_parts`](../benchmarks/results/prior_parts) looks for the same loss in yes/no traits.
- **Where:** [`sv_gain`](../benchmarks/results/sv_gain), [`prior_starts`](../benchmarks/results/prior_starts).

## 5. The approximate posterior costs about 0.02

The fit treats variants as independent once the data are seen, and averages over several solutions. In strong LD the exact posterior under the same
prior is better by 0.022 ± 0.003. The averaging pays where a few effects are large: there it is 0.026 ± 0.010 better than the first solution
alone. Where all effects are small it changes nothing.

- **How sure:** the first is likely, on six traits in strong LD. The second is a hint, on five.
- **What follows:** Gibbs sweeps after the fit would win back the first, but may harm traits with a few large effects (-0.009 ± 0.006), so they
  stayed out. [`mode_search`](../benchmarks/results/mode_search) measures how many solutions a score needs.
- **Where:** [`prior_sweeps`](../benchmarks/results/prior_sweeps).

## 6. Where every variant has a small effect, the fit learns too little variance, and ridge regression wins

Two experiments agree. For quantitative traits of this kind the fit finds 0.5 to 0.75 of the genetic variance, and ridge regression is 0.020 better
(95% interval 0.005 to 0.035). With few causal variants it finds all of the variance. For yes/no traits of this kind it finds 0.3 to 0.8, and ridge
regression that is told the true variance is better by 0.020 ± 0.002 with 50% cases and by 0.012 ± 0.001 with 10%.

- **How sure:** likely, on five quantitative and two times four yes/no traits.
- **What follows:** if you expect thousands of small effects, try ridge regression too. A repair is being tested that estimates what the fit's bound on
  the evidence leaves out. It brings the learned variance of yes/no traits to 0.5 to 1.5, but r2 rises by only 0.007 ± 0.004 with 50% cases and 0.0005 with 10%.
- **Where:** [`contest`](../benchmarks/results/contest), [`binary`](../benchmarks/results/binary).

## What made little or no difference

| What | Change in r2 |
|---|---|
| a better starting density in strong LD ([`prior_starts`](../benchmarks/results/prior_starts)) | -0.001 ± 0.001 |
| 1,600 Gibbs sweeps instead of 100 in strong LD ([`prior_sweeps`](../benchmarks/results/prior_sweeps)) | below 0.001 |
| fitting a yes/no trait as numbers ([`binary`](../benchmarks/results/binary)) | +0.001 ± 0.001 in AUC |
| the default prior instead of one density for all variants, on traits with strong SVs ([`sv_gain`](../benchmarks/results/sv_gain)) | +0.009 ± 0.004 |

The last row says nothing about annotations: every one of these fits that converged had left them untried.

## What drives the time

No fit of 100,000 people and 100,000 variants has converged yet. In the two newest ones, 65% of the time spent on the prior went into the curvature of
the evidence. With 30,000 people the prior was learned in 35 minutes, and the search for other solutions had done 25 of its 65 solves after another
65 minutes. So the longest part of a large fit is the one that, by the fifth finding, helps only where a few effects are large
([`speed_100k`](../benchmarks/results/speed_100k)).

## What we had expected, wrongly

- **A better start would repair the loss in strong LD.** None of five predictions came true in full.
- **SVs would add more in other ancestries than in the one that trained,** because an SV's effect carries over better than its neighbours do. They
  add less: per unit of their share of the variance 0.18 in admixed Africans against 0.32 in Europeans. Half of the SV variance there lies in SVs that no
  European in training carries.
- **Gibbs sweeps after the fit would harm no kind of trait.** See the fifth finding.
