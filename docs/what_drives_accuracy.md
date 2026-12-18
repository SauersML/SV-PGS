# What drives accuracy

<!-- version -->
*18 of the 19 results behind this page were made before d0c49a9b (2026-12-17). Since then measured traits are fitted in another way, so the page says how the package did, and not how it does now.*
<!-- /version -->

What the experiments in [`benchmarks/results`](../benchmarks/README.md#results) say when they are put side by side, the
largest effect first.

Accuracy is r2, the squared correlation of the score with the true genetic value in people who weren't used for
training. ± is one standard error over the simulated traits. A finding is *shown* if its 95% interval stays clear of
zero on ten traits or more, *likely* if it does so on fewer, and otherwise *a hint*.

All of it comes from simulated traits, most of them in one region of chromosome 22 that explains about 60 times as much
of the trait as such a region does in reality ([ceilings](../benchmarks/results/ceilings)). The order of the findings should carry over better than their sizes.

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
can't carry does the score hold? The best possible score is the exact posterior mean under the prior that drew the
effects.

| People x share of the variance | SV-PGS | The best possible score |
|---|---|---|
| 1 to 3 | 0.09 ± 0.03 | 0.19 ± 0.03 |
| 3 to 10 | 0.24 ± 0.06 | 0.53 ± 0.06 |
| 10 to 30 | 0.66 ± 0.09 | 0.79 ± 0.06 |
| 30 to 100 | 1.01 ± 0.03 | 0.97 ± 0.03 |

- **How sure:** shown, on 227 SVs of 18 traits. Where the region explained a tenth as much of the trait, even the best
  score held less of a strong SV than this table says.
- **What follows:** with 100,000 people, don't expect anything of an SV that explains less than 0.003% of the trait's
  variance, and nearly all of one that explains 0.03% or more.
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
all variants gained 0.0003 ± 0.0001.

SVs that are guessed from their neighbours, as a reference panel does it, bring less than half of what their true
genotypes bring: 0.09 of 0.22 where they matter most. SVs that were called in only a quarter of the people bring an
eighth, 0.013 ± 0.001 of 0.106, and show no effects where there are none. That was measured with a simpler model, one
variance for each kind of variant.

- **How sure:** shown, on 17 traits for the fit and 64 for each row of the table. With every neighbour, on 16 traits, it
  is shown that one density gains no more than 0.0005; that 0.013 could be had is a hint. The sizes in the table aren't
  sure: only one in seven of the SVs' neighbours was there, which makes the gain too large, and the simulated people are
  mosaics of few haplotypes, which makes it too small.
- **What follows:** the rule in [`when_svs_help.md`](when_svs_help.md). Whether real SVs have such effects is being
  measured on gene expression in [`expression`](../benchmarks/results/expression). What the default prior gets where
  every neighbour is there is still running in [`sv_gain_all_records`](../benchmarks/results/sv_gain_all_records).
- **Where:** [`sv_gain`](../benchmarks/results/sv_gain), [`contest`](../benchmarks/results/contest),
  [`ceilings`](../benchmarks/results/ceilings), [`sv_copies`](../benchmarks/results/sv_copies),
  [`called_svs`](../benchmarks/results/called_svs), [`sv_gain_all_records`](../benchmarks/results/sv_gain_all_records),
  `summary.tsv`.

## 4. Inside the fit, the learned prior loses the most

The prior says how many variants have an effect and how large the effects are, and the fit learns it from the data. On
traits with strong SVs the fit stays 0.063 ± 0.009 below the best possible score, and 0.026 ± 0.005 on the same traits
without the SVs. Nearly all of that is the prior: given the true one, the same fit was only 0.004 ± 0.002 below the
best. Four reasons are known so far, the largest first.

1. **It starts from the wrong size of effects and doesn't find the way back.** The fit starts from one size per allele.
  In traits with one size per standardized genotype its curve over frequency has to correct that, but in strong linkage
  disequilibrium (LD) the fit learned this curve in only 1 of 16 traits. It reached 0.514, where the best possible score
  has 0.630. Told the right size, it reached 0.583, better by 0.069 (95% interval 0.051 to 0.086). No version finds the
  right size reliably by itself yet. One that had to try every part of the prior seemed to, with 0.586, but 12 of its 16
  fits returned a state that their search had already left, without proof that it was the best. Where the end of the
  search was kept, 0.534 remained, a gain of 0.020 that isn't certain (95% interval -0.002 to 0.042). A fit that learns
  the size over frequency before anything else does find it: 0.585. But these traits are the extreme case. At the size
  that real traits have on average the gain was 0.008 (0.003 to 0.014), and outside strong LD it isn't settled.
2. **On yes/no traits it learns the wrong density of effect sizes.** With the true prior, given in log odds as the fit
  needs it, r2 is 0.31 instead of 0.25 at 20% cases and 0.13 instead of 0.07 at 5%, of 10,000 people. Two of the five
  fits with 5% cases ran away: they learned thousands of times the true variance. Their bound on the evidence is higher
  than at the true prior, so a better search alone doesn't help them.
3. **SVs have no prior of their own.** A long deletion shares one with all short deletions. In these traits one SV in
  ten has an effect, but only one in 86 of all variants, so the fit wants more evidence for an SV than it should. That
  is the gap between the two columns in the second finding.
4. **Annotations are often never tried.** A fit starts with them switched off and may end before it has tried them.
  Without LD it used the annotation in 5 of 144 problems, and in 90 once it had to try every part. That raised r2 by
  0.004 ± 0.001, and by up to 0.014 where the annotation says much. It also took 33 seconds instead of 5.

- **How sure:** the loss, the first reason and the last are shown, on 18 traits, 16 traits and 144 problems. The first
  costs less in real traits: on the scale where 0 is one size per allele, the fit's start, and -1 one size per
  standardized genotype, 25 of them were at -0.38 on average (Schoech et al. 2019). That the loss is nearly all the
  prior is shown on 28 traits with an earlier version. The yes/no part is a hint, from five traits of each kind, and so
  is the SVs' missing prior until [`medium_svs`](../benchmarks/results/medium_svs) is done.
- **What follows:** a fit now learns two numbers before anything else, the size of effects over frequency and the SVs'
  own size. Both have a prior of their own from published traits: -0.5 ± 0.15 for the first, where it flattens below a
  frequency of about 1%, and for the second a size
  that may differ from other variants' by a factor of 4.5 either way. Neither is measured in whole fits yet. In traits
  whose effects don't depend on frequency the first costs a little; no such trait is among the 69 published ones. An
  earlier version changed r2 by -0.003 (95% interval -0.009 to 0.003) on 68 traits outside strong LD
  ([`prior_slope`](../benchmarks/results/prior_slope)). Trying every part before a fit may end goes into the package only if it also helps SVs and harms no other kind of trait
  ([`prior_untried`](../benchmarks/results/prior_untried)). With a few hundred cases, compare with ridge regression
  before you trust a score. [`error_profile`](../benchmarks/results/error_profile) will measure the same loss on more
  kinds of trait.
- **Where:** [`ceilings`](../benchmarks/results/ceilings), [`prior_untried`](../benchmarks/results/prior_untried),
  [`prior_unlinked`](../benchmarks/results/prior_unlinked), [`prior_parts`](../benchmarks/results/prior_parts),
  [`error_profile`](../benchmarks/results/error_profile) under "What was known before".

## 5. The approximate posterior costs 0.02 in strong LD, and little elsewhere

The fit treats variants as independent once the data are seen, and averages over several solutions. In strong LD the
exact posterior under the same prior is better by 0.022 ± 0.003, against 0.004 in the region of the fourth finding. The
averaging pays where a few effects are large: there it is 0.026 ± 0.010 better than the first solution alone. Where all
effects are small it changes nothing.

- **How sure:** the first is likely, on six traits in strong LD. The second is a hint, on five.
- **What follows:** Gibbs sweeps after the fit would win back the first, but may harm traits with a few large effects
  (-0.009 ± 0.006), so they stayed out. [`mode_search`](../benchmarks/results/mode_search) measures how many solutions a
  score needs.
- **Where:** [`prior_sweeps`](../benchmarks/results/prior_sweeps).

## 6. Where every variant has a small effect, the fit learns too little variance, and ridge regression wins

Two experiments agree. For quantitative traits of this kind the fit finds 0.5 to 0.75 of the genetic variance, and ridge
regression is 0.020 better (95% interval 0.005 to 0.035). With few causal variants it finds all of the variance. For
yes/no traits of this kind it finds 0.3 to 0.8, and ridge regression that is told the true variance is better by
0.020 ± 0.002 with 50% cases and by 0.012 ± 0.001 with 10%.

- **How sure:** likely, on five quantitative and two times four yes/no traits.
- **What follows:** if you expect thousands of small effects, try ridge regression too. Since these fits were made, the
  package's search for the prior has been repaired several times. What that gives here hasn't been measured.
  Another repair is being tested that estimates what the fit's bound on the evidence leaves out. It brings the learned
  variance of yes/no traits to 0.5 to 1.5, but r2 rises by only 0.007 ± 0.004 with 50% cases and 0.0005 with 10%.
- **Where:** [`contest`](../benchmarks/results/contest), [`binary`](../benchmarks/results/binary).

## What made little or no difference

| What | Change in r2 |
|---|---|
| a better starting density in strong LD ([`prior_starts`](../benchmarks/results/prior_starts)) | -0.001 ± 0.001 |
| 1,600 Gibbs sweeps instead of 100 in strong LD ([`prior_sweeps`](../benchmarks/results/prior_sweeps)) | below 0.001 |
| fitting a yes/no trait as numbers ([`binary`](../benchmarks/results/binary)) | +0.001 ± 0.001 in AUC |
| a rewritten search for the prior ([`prior_loops`](../benchmarks/results/prior_loops)) | -0.004 (95% interval -0.025 to 0.017), on the 6 of 12 traits it finished in time |
| the default prior instead of one density for all variants, on traits with strong SVs ([`sv_gain`](../benchmarks/results/sv_gain)) | +0.009 ± 0.004 |

The last row says nothing about annotations: every one of these fits that converged had left them untried (the fourth
finding).

## What drives the time

No fit of 100,000 people and 100,000 variants has converged yet. In the two newest ones, 65% of the time spent on the
prior went into the curvature of the evidence. With 30,000 people the prior was learned in 35 minutes, and the search
for other solutions had done 25 of its 65 solves after another 65 minutes. So the longest part of a large fit is the one
that, by the fifth finding, helps only where a few effects are large ([`speed_100k`](../benchmarks/results/speed_100k)).

Trying each part of the prior at many places of its range, and not at one, makes the search for the prior six times as
long. On two traits it ended higher in one and lower in the other, so it stays out
([`prior_range`](../benchmarks/results/prior_range)).

## What we had expected, wrongly

- **A better starting density would repair the loss in strong LD.** It changes nothing. What was wrong is the size of
  the effects at the start.
- **Trying every part of the prior would win back the loss in strong LD.** It seemed to, by 0.071. Of that 0.020 remain
  when a fit has to keep the end of its search, and even those aren't certain ([prior_untried](../benchmarks/results/prior_untried)).
- **More evidence for a prior would mean a better score.** A rewritten search ended up to 1.3 nats higher on six traits.
  One of them was predicted clearly better, one clearly worse and four the same ([prior_loops](../benchmarks/results/prior_loops)).
- **SVs would add more in other ancestries than in the one that trained,** because an SV's effect carries over better
  than its neighbours do. They add less: per unit of their share of the variance 0.18 in admixed Africans against 0.32
  in Europeans. Half of the SV variance there lies in SVs that no European in training carries
  ([sv_gain](../benchmarks/results/sv_gain)).
- **Gibbs sweeps after the fit would harm no kind of trait.** See the fifth finding.
- **On yes/no traits the prior would lose by what it says of each variant's frequency, length and annotations.** It
  loses by the density of effect sizes. Without the rest r2 stays the same ([prior_parts](../benchmarks/results/prior_parts)).
- **SVs guessed from their neighbours would bring less than a tenth of the gain.** They bring 27% to 39% of it ([ceilings](../benchmarks/results/ceilings)).
