# What do directly called SVs add when only a quarter of the people were called, and do they invent effects?

<!-- version -->
*Made with 6b27f6da (2026-12-16). Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** They add a little and invent nothing. With a strong signal (heritability .05 on 1,200 variants) r2 with the true genetic value
rises by .0126 ± .0005, an eighth of what the true genotypes would add (.106); with a signal as in a real trait it rises by .0016 ± .0009, or by
.0029 ± .0004 where the called people's trait is shifted. Where SVs have no effects the calls cost at most .0016 ± .0005, and at most 1 in 3,000
gets a clear effect, also with the shift.

**The package's rows against the older ones.** With SV effects r2 is higher by .0007 to .0010 (standard errors .0001 to .0004). The larger
difference is in what a row says about itself: the older ones state an r2 of 1 where .22 to .45 is true, today's state .45 and .25 where .46 and .24
are true. They also tell less about who was called (.046 against .059 of it).

**Compared.** A Gaussian model with one variance for each kind of record, all variances by maximum likelihood, on the same people and traits with

| Method | Records beside the SNVs |
|---|---|
| `snvs` | none |
| `imputed` | half of the SVs, imputed from the SNVs |
| `naive` | the same, and every SV as called: who wasn't called gets the mean of the called people, or the value the imputed SV predicts, and the row states an r2 of 1. The package did this before 027c800a. |
| `package` | the same, with the package's rows today: the fill is that of the person's ancestry group, and the row states an r2 that counts the fills |
| `true` | every SV's true genotype in everybody |

Each seed has its own 100,000 people to train on and 20,000 to score, 1,000 SNVs and 200 SVs, five ancestry groups, and SV calls for 23% of the people. The
scenarios: SVs have no effects (`no_sv_effects`) or carry a fifth of the heritability (`sv_fifth`); in the `_shifted` ones the called people's trait is
0.1 standard deviations higher for a reason that has nothing to do with their genotypes.

**The columns beyond the common ones.** `r2` is with the true genetic value and `r2_trait` with the trait. `sv_share` is the SVs' true share of the
heritability and `sv_share_learned` that of the learned prior variances. `clear` is the share of the call set's rows whose effect is more than 1.96 posterior
standard deviations from 0. `stated_r2` and `true_r2` are medians over the rows with an imputed partner (`paired`) and without one (`alone`).
`membership_r2` is how much of who was called the rows predict beyond ancestry.

## What this doesn't show

- **The package's own accuracy.** Its fit has a richer prior. It was tried on one such data set: with SVs at a fifth of the heritability it reached an r2 of
  .837 with the package's rows and .836 with the naive ones; of the two fits without SV effects one didn't converge and one hadn't ended after 110 minutes.
- **Larger differences between called and other people** than 0.1 standard deviations, or many more people. Both could still produce false effects.
- **Real call sets.** That a group's people were called 1.5 or 1.6 times as often as Europeans is an assumption, and so is a call that misses 3% of the alleles.
  Linkage disequilibrium is simulated and has no long haplotypes.

## Make it again

The script and its test are at commit 6b27f6da:

    git checkout 6b27f6da
    uv run python -m benchmarks.called_svs --seeds 0 40 --workers 5 > fits.tsv

The fits need no data. They took 21 minutes on 16 cores (EPYC 9534), with 3.3 GB of memory for each of the five workers. With this `fits.tsv` in
`benchmarks/results/called_svs`, `uv run python -m benchmarks.summarize` on main makes the other tables.
