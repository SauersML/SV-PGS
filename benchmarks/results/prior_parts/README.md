# Which part of the learned prior costs accuracy on yes/no traits?

*The fits have to be repeated, see the correction. Everything below it was written before any result was seen.*

**Correction.** What this page calls the true prior is too narrow. The traits are drawn on the liability scale and SV-PGS works in log odds, but nothing
converted the one into the other. At heritability .05 the variances of the true effects have to be 3.2 times as large for 20% cases and 4.8 times for 5%
cases. So .306 isn't what SV-PGS reaches with the true prior, that r2 isn't known, and the 35 times below are about 11 times. Versions whose overall level was
matched to this prior got too low a level as well. Nothing here is judged until the fits have been repeated with the right scale.

*The factor.* It is the square of the slope of the best logistic model of a person's risk, as it was drawn, on the true genetic value and the covariates.

**Correction, 16 December 2026.** The "true prior" behind the .306 below wasn't the true one. These traits are drawn on the liability scale, and the fit
works in log odds. One unit of liability is worth 1.75 in log odds at 20% cases and 2.17 at 5%, so the variances it was given were 3.1 and 4.7 times too
small. The value with the right variances is being measured. Whatever uses the true overall level here has to be made again.

**Question.** With the true prior given, SV-PGS predicts traits with 20% cases at an r2 of .306. With the prior it learns, it reaches .252. Which part of
the learned prior loses the difference, and does the fit miss a better prior or prefer a worse one?

**Compared.** Ten traits: 20% and 5% cases, seeds 0 to 4, 10,000 people and 10,000 records of chromosome 22, SV-PGS at commit 3a8b2712.

*Parts.* After each fit its prior is taken apart into the records' scales (what frequency, length and annotations say about each record) and the
shape of the density of effects. Each part is replaced by the true one while the other stays. Every version gets its own overall level, such that the
summed posterior mean of the squared effects is the same as under the true prior. All versions are judged by Gibbs sweeps on the same data.

*Starts.* The same traits are fitted from two more starts: a density of a few large effects, and a place beside the true prior. V, the whole criterion
that a fit maximizes, is compared at the ends.

**Answer.** Not known yet.

## How it will be judged

1. The part whose replacement alone gives back the largest share of the loss, averaged over the five seeds of a kind, is repaired first. A share under
   a fifth isn't worked on.
2. If another start ends with a V more than 0.5 nats above that of the fit's own start, and more than both numerical errors, the search missed a
   better place in that trait. If the fit's own V is the highest although its r2 is lower, the criterion prefers the worse prior.
3. If a fit could still gain more than 0.5 nats by its own estimate, its comparison stays open.
4. The r2 of the fits from their own start must come out as in earlier fits of the same traits, to three decimals. Otherwise the measuring has
   changed the fit, and the run doesn't count.

## What was known before, and what was expected

The r2 with the learned and the true prior was known for 20% cases, by seed. In one of these traits (seed 3) the learned prior has 35 times the true
variance, and the bound on the evidence is 9.2 nats lower than at the true prior. The expectations are in `predicted.tsv`: the records' scales should
matter most, the overall level little.

## What this can't show

- That the whole loss can be won back. About a hundred weak causal records may not be able to teach a fit the true curves.
- Anything about other kinds of traits, or about more people.

The command and the scripts come with the results.
