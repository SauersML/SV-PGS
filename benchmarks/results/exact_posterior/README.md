# Does a fit that knows the true prior lose anything against the exact posterior when the signal is weak?

<!-- version -->
*Made with e70000a0 (2026-12-16), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Hardly anything. At heritability 0.008 the fits' r2 is 0.0007 (standard error 0.0005) below that of the exact posterior means, trained on all ancestry groups, and
0.0003 (0.0010) below it trained on Europeans. The gain from structural variants (SVs) is 0.0126 against 0.0127, and 0.0162 against 0.0150.

**Question.** The fit doesn't work out the exact posterior: it treats the variants' effects as independent given the data (mean field). In
[`sv_gain_all_records`](../sv_gain_all_records/README.md) SVs added half of what a calculation with other noise had said. Was that the approximation, or the noise?

**What is compared.** The traits `sv_10_often` of that experiment, seeds 200 to 215, with the very noise the fits saw: 72,508 records in 5 Mb, 10,000 people to train, 20,001 held out.
`oracle` are its fits with the prior the effects were drawn from, copied unchanged. `exact posterior` are the posterior means under the same prior, sampled with two chains of 2,000 sweeps.
The two chains' scores differ by less than 0.0001 of the genetic variance (`chains_apart`).

| Trained on | r2, SVs in | Fits less exact | r2, without SVs | Fits less exact | Gain from SVs, exact | Fits | Fits less exact |
|---|---|---|---|---|---|---|---|
| all groups | 0.126 | -0.0007 (0.0005) | 0.113 | -0.0007 (0.0005) | +0.0127 (0.0063) | +0.0126 (0.0064) | -0.0001 (0.0005) |
| Europeans | 0.108 | -0.0003 (0.0010) | 0.093 | -0.0015 (0.0007) | +0.0150 (0.0054) | +0.0162 (0.0060) | +0.0012 (0.0010) |

- **It was the noise.** On the same noise the fits gain what the exact posterior gains, trait by trait. What the package's own priors miss at this strength is therefore lost in learning the prior.
- **A small loss is there without SVs, trained on Europeans:** 0.0015, two standard errors. With SVs it isn't seen.
- **Expected before the run on Europeans:** a gain within 0.001 of the fits' and an r2 at most 0.002 above theirs. The second was right. The first was narrowly missed: the gains differ by 0.0012 (0.0010).
  For all groups the result was known from a first run, which this one repeats exactly.

**What this doesn't show.** The prior was given, so nothing is said about fits that learn it. The signal was weak: with strong effects in strong LD mean field can lose more.

**Command.** The script is no longer in the main branch. The commit e70000a0 holds it, at the tag `experiment/exact_posterior/e70000a0`. `COHORT` is the one of `sv_gain_all_records`:

    git checkout experiment/exact_posterior/e70000a0
    uv run python -m benchmarks.prior_study.exact_posterior COHORT all 200 16 2000 2 15 e70000a0 all.tsv
    uv run python -m benchmarks.prior_study.exact_posterior COHORT EUR 200 16 2000 2 15 e70000a0 EUR.tsv

On 16 cores the first takes 25 minutes and the second 8, in a job limited to 80 GB. `fits.tsv` is both, and the rows `oracle` at 0.008 of `sv_gain_all_records`.
