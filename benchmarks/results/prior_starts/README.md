# Does the fit miss a better prior because of where its search starts?

<!-- version -->
*Made with a4c61bcf (2026-12-16), the newest of 3 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** No. From a better starting density four traits in strong LD end at most 4.1 nats higher, and r2 doesn't change (mean -.0007, from .4789), while a
simpler search on the same data reaches .545. The likely reason was found afterwards and is not shown here: the simpler search assumes another size of effects,
which the fit could only learn with its curve over frequency, and it never tried that curve.

**Question.** In strong LD the prior that a fit learns predicts clearly worse than the best one. Is that because the search starts in the wrong place
and stops at a poorer maximum of its own criterion, or because the criterion itself prefers the poorer prior?

**Compared.** Four traits (seeds 9, 10, 13, 15): 3,000 people, 1,800 records in strong LD, 10% of them causal, heritability 0.2. Each is fitted twice
with one version of SV-PGS: from its own start (`package`), and from the density where a simpler search on the same data ended (`better_start`). That
`simpler_search` learns the density alone, on the exact Gram matrix. Everything is done for two versions: the one where the loss was first measured (`_first`),
and a recent state of main. V is the whole criterion that a fit maximizes: the bound on the evidence, the smoothness penalty and its determinants (`criterion`).

## What was found

V from the better start less V from its own, and r2 (own start, better start, simpler search):

| Seed | First version: V | r2 | Recent main: V | r2 |
|---|---|---|---|---|
| 9 | +0.86 | .497 .497 .547 | +0.86 | .499 .499 .547 |
| 10 | +4.09 | .500 .502 .559 | +4.09 | .497 .494 .559 |
| 13 | -15.81 | .527 .422 .514 | +0.99 | .422 .422 .514 |
| 15 | 0.00 | .496 .496 .559 | 0.00 | .497 .497 .559 |

All 16 fits converged. The start was carried over exactly: its log density differs from the simpler search's by less than 1e-12.

**Why the better density doesn't help.** The simpler search gives every effect the same prior variance per standardized genotype, as these traits have it. The
package begins with the same variance per allele. Between the records of one trait the two differ by a factor of up to e^7.7. Only the curve over frequency can
correct that, and in 15 of the 16 fits every weight of that curve ended at infinity, where it had begun. The exception is seed 13 with the first version: there
one of them became finite, V ended 16.8 nats above main's, and r2 is .527 in place of .422. So "the simpler search ends at a better prior" compared two models,
not two places of one. `../prior_untried` tests in its third part whether r2 comes back once every weight is tried, and what the right effect size alone is worth.

## How it was judged

The rule was fixed before the fits. For each trait, V at the end of the fit from the better start, less V at the end of the fit from its own:

1. Higher by more than 0.5 nats and by more than both numerical errors: the search missed a better place. The start or the search has to be repaired.
2. Lower by as much: the criterion prefers its own end. Then the penalty or the smooth curves are what to look at.
3. In between: both starts reach the same place.
4. If a fit could still gain more than 0.5 nats by its own estimate, that trait stays open.

The search counts as the cause if case 1 holds for seeds 9, 10 and 15 and their mean r2 rises by at least half of the way to the simpler search's.
On main, seed 13 must also gain at least 10 nats and reach an r2 above .50. If it doesn't, a better start alone is no repair.

| Expected (e6a85863) | Found |
|---|---|
| V rises by more than 0.5 nats in seeds 9, 10 and 15, both versions | in 9 and 10, not in 15 |
| Seed 13, first version: V changes by less than 0.5 nats | 15.8 nats lower |
| Seed 13, recent main: V rises by at least 10 nats | 1.0 |
| Seed 13, recent main: r2 above .50 | .422 |
| Seeds 9, 10 and 15: r2 closes at least half of the way | about 1% with the first version, nothing on main |

So the start is not the cause, and none of the five expectations came true in full. These traits were chosen because they lose most; the r2 of the fits from their own
start was known before, and so was the simpler search's end.

## What this can't show

- Whether a start of density, noise and effects together would end elsewhere. Only the density was carried over, for the record of median scale.
- Anything about weak LD, yes/no traits or larger numbers of people.

## Making it again

`benchmarks/prior_study/strong_ld.py` holds this comparison and the one of `../prior_untried`. From a clean checkout, on Linux:

    git fetch origin tag experiment/prior_starts/85f23eea
    uv run --with msprime python benchmarks/prior_study/strong_ld.py starts OUT --seeds 9 10 13 15

With `--at-once 2` on 8 cores it takes about 15 minutes and less than 4 GB of memory. It writes `OUT/fits.tsv`. The fits here were made with a longer script
that did the same steps. This one has run once from a fresh checkout, for seeds 9 and 13: 9 of the 10 rows agree in all six digits of r2, and
`better_start_first` of seed 13 gave .4228 in place of .4217.
