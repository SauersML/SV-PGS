# Which part of the learned prior costs accuracy on yes/no traits?

<!-- version -->
*Made with 3a8b2712 (2026-12-16). Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** The learned density of effect sizes, not what the records' frequency, length and annotations say. With the true density in its place r2 rises
by .014 for 20% cases and by .057 for 5% cases, but each number rests on one or two of five traits, and neither is clearly above zero. In the two traits
where the learned variance ran away, the bound on the evidence is higher than at the true prior, so a better search alone would keep the bad fit.

Ten traits: 20% and 5% cases, seeds 0 to 4, 10,000 people, 10,000 records of chromosome 22, SV-PGS at commit 3a8b2712.

## What came out

r2 with the true genetic value in 5,000 other people, mean of five traits:

| | 20% cases | 5% cases |
|---|---|---|
| **The package's fit** | .252 | .073 |
| the same with the true prior given | .306 | .126 |
| **Gibbs sweeps, every version at the true prior's overall level** | | |
| learned prior | .279 | .072 |
| true scales of the records, learned density | .287 | .070 |
| learned scales, true density | .293 | .129 |
| no scales at all, true density | .293 | .129 |
| true prior | .314 | .130 |

- **The density comes first** by the rule below: it gives back 39% of the loss for 20% cases and 98% for 5%. With 20% cases that is mostly seed 1, with 5%
  seeds 1 and 2.
- **The learned scales are worth nothing.** Without them r2 is the same in all ten traits, to .003. Beside the true density the true scales bring .022
  (standard error .008, up in all five) for 20% cases.
- **The right overall level** brings .013 (.008) for 20% cases.
- **The two fits that ran away,** 5% cases with seeds 1 and 2, learned 2,600 and 41,000 times the true variance. Their bounds are 3.9 and 3.6 nats above the
  one at the true prior. In seed 2 almost no score is left. The true variance with the learned density
  (`sweeps_learned_prior_true_variance`) doesn't help either of them: .011 and .000.
- **A start at a few large effects** ended elsewhere, with r2 up in seven of nine traits and bounds within 3.1 nats of the first fit's. None of these fits
  converged, so by the rule below they say nothing about the criterion. No start beside the true prior was made: the time ran out.

*Slopes.* The traits are drawn on the liability scale and SV-PGS works in log odds. `slope` counts one unit of liability as 1.795 in log odds for 20% cases
and 2.182 for 5%, the best logistic slope of the drawn risk. The true prior is given on the scale of log odds too.

## How it was to be judged

Written before any of the results:

1. The part whose replacement alone gives back the largest share of the loss, averaged over the five seeds of a kind, is repaired first. A share under
   a fifth isn't worked on.
2. If another start ends with a V more than 0.5 nats above that of the fit's own start, and more than both numerical errors, the search missed a
   better place in that trait. If the fit's own V is the highest although its r2 is lower, the criterion prefers the worse prior.
3. If a fit could still gain more than 0.5 nats by its own estimate, its comparison stays open.
4. The r2 of the fits from their own start must come out as in earlier fits of the same traits, to three decimals. Otherwise the measuring has
   changed the fit, and the run doesn't count. (It did come out so.)

Expected were (`predicted.tsv`) at least .03 from the true scales, about .01 from the level and at most .01 from the true density, for 20% cases. Only the
level was right.

## What this can't show

- How much a repair of the density would win. Nobody can give a fit the true one, and about a hundred weak causal records may not be able to teach it.
- What later versions do. This one hardly ever tried the records' scales (`../prior_untried`).
- Anything about other kinds of traits, or about more people.

`squares` is the sum of the posterior mean squared effects over that under the true prior, `level` what was added to every log variance to match it,
`bound` the fit's bound on the evidence and `variance_ratio` the learned prior variance over the true one.

## Do it again

The people and their traits are those of `../prior_sweeps`, made by the first commands there. Then, with the package of 3a8b2712 and these scripts:

    git fetch origin tag experiment/prior_parts/77ccc7f5 && git checkout experiment/prior_parts/77ccc7f5
    export ACC_LONG=0
    uv run python benchmarks/sweeps_after_fit/ladder.py COHORT/small 10000 0.05 binary_20,binary_5 0,1,2,3,4 OUT 4 oracle,learned,parts,sparse_start

Four fits run at a time, and `parts` alone reached 4.8 GB of memory; with 16 GB for all four it was killed in both traits tried. It takes 19 to 27
minutes a trait on four processors.
