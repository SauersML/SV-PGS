# On traits like people's own, with 100,000 people, is SV-PGS more accurate than the best other tools?

*Design, bar and expectation were written before a trait was fitted. Not known yet.*

## Why

The traits of our other comparisons have more acting variants, or far more signal, than traits of real people. `contest_sizes` puts the variance of a whole trait's worth into 5 Mb. These
traits have both numbers as published, on a whole chromosome, so that every tool can learn from more than one short stretch how many variants act.

## Design

- **People:** the cohort `chromosome` (`benchmarks/prior_study/cohort.py`): 120,000 mosaics of public haplotypes of all ancestries, 40,000 records of all of chromosome 22, all 2,011 SVs
  included. 99,999 people train, 20,001 are held out.
- **Independent pieces:** 3,017 among the 15,767 records with a minor allele frequency from 1% on, counted in the training people as in `independent_pieces`.
- **Traits:** four, by two numbers for each independent piece, both counted on the records from 1% on:

| Trait | Acting records a piece | People x heritability a piece | Acting records here | Like |
|---|---|---|---|---|
| `real_measured` | 0.12 | 0.18 | 362 | a measured trait in 100,000 people |
| `real_most_polygenic` | 0.5 | 0.49 | 1,509 | the most polygenic published trait in 100,000 people |
| `real_disease_binary_10` | 0.05 | 0.061 | 151 | a common disease, 10% cases in 100,000 people |
| `real_few_cases_binary_1` | 0.013 | 0.034 | 39 | a disease with 1% cases in 500,000 people |

  All records together explain 0.70%, 1.91%, 0.69% and 1.84% of the trait's variance, or of the liability's. For a yes/no trait the signal in the table is that of the zeros and ones. The numbers come from Zeng et al. (2021), Zhang et al. (2018, 2020), O'Connor et al. (2019) and Prive et al. (2023). The last
  trait has 1,000 cases in training and the signal that five times as many would give.
- **Effects:** every record acts with the same chance, SVs and rare ones included. A record's variance per allele goes with [2p(1 - p)]^-0.5. No annotation says anything about the effects, so SV-PGS
  can't gain from the ones it reads.
- **Seeds:** 2000000 to 2000011, twelve traits of each kind. Nobody has used them.
- **Tools:** LDpred2-auto, LDAK's elastic net and MegaPRS, both kinds of ridge regression (one variance per allele, and `gblup`, one per standard deviation), logistic ridge regression for the
  yes/no traits, and SBayesR, run as SBayesRC's own package without annotations (`sbayesrc_plain`). Versions and settings are those of `contest_sizes` and `CONTEST.md`; none is chosen on these
  seeds. BayesR, gVAMP and the lasso are left out: in `contest_sizes` they had the lowest means with 10,000 people.
- **Chance:** two identical calls of MegaPRS can differ by 0.2 in `r2` on one trait. It runs three times on every trait, and the mean of the three `r2` counts.
- **SV-PGS:** two commits, each a row of its own. `ddc6839d52aeba5f0b220012915e8030d7a8cd2b` is the **older version**. It was to fit the first six seeds of
  all four kinds and has six of both yes/no kinds, five of `real_measured` (2000000 to 2000004) and three of `real_most_polygenic` (2000000 to 2000002), those that its limits cut off included. The other four were withdrawn at
  17:30 on 17 December 2026 before they had started, because measured traits no longer use its search on `main`: they would decide nothing. Every table gives its number of seeds. It searches the prior from one start only, a known fault that
  was repaired later the same day, and every table says so. The bar is judged on the second: the first later commit of `main` that is released for fits of this size and fits yes/no traits. Its hash follows
  here before its first fit. What the second gains over the first shows what the changes between them are worth. Until 12:58 (US Central) on 17 December 2026 this page planned one commit; it was changed
  before any fit of SV-PGS on these traits.
- **The sampling method** is a third row: posterior means by sampling, under a law learned from the samples. It is a program of its own at first, `benchmarks/averages/learn_law.py`, and not the package's
  `fit`: it works from the table of all pairs of records, which suits the 40,000 records here but not millions, and gives scores without an interval. It fits seeds 2000000 to 2000005, first
  `real_most_polygenic`, then `real_measured`, on the same type of processor as the other rows. Its hash follows here before its first fit. If it is changed after these seeds were read, they are no test of it any more, and a verdict needs seeds nobody has read.
- **The sampling method inside the package** is a row of its own: the first commit of `main` that passes its small fits of measured traits and whose `fit` learns a measured trait's law from samples of its effects and takes the posterior means from
  them too. It is `5ab2e913fd0b956af110d385988d5929e4f1fdec`, written here at 17:18 (US Central) on 17 December 2026, before its first fit. That commit has fitted the first trait only. All twelve fits are of `6424fcc72dee90d75221860fc0716e6a260444c6`, written here at 01:20 (US Central) on 18 December 2026, before its first fit. It fits the two measured kinds, seeds 2000000 to 2000005. This rule was written at 16:58 on 17 December 2026, two minutes before that commit; what counts as a fault and the lines on the sampler's settings were added by 17:05, before it was named here. All of it was written after `r2` and slopes of
  `ddc6839d` on some of these seeds had been read.
  - **Corrected at 18:50, after its first fit:** before that fit this page said that scores probably come out about 6% too small, because a test on a small made-up trait had said so. The test was wrong, not the sampler: it
    held the scores to the exact posterior at the true overall size of the effects, while the sampler draws that size too, and on so small a trait the two differ by up to 0.09 in slope. The test now compares with the
    average over the size (`8219318f`) and passes on `e264103a`.
  - **One trait goes first, alone:** seed 2000002 of `real_most_polygenic`. Of the three seeds of this kind read so far it is the one on which `ddc6839d` shrank its score most: the slope against the true genetic
    value was 1.45 there (1.16 and 1.36 on the others, 1.32 on average). The other eleven follow if this fit ends by itself, names no fault, and has a slope against the true genetic value closer to 1 than 1.32, so
    between 0.68 and 1.32. Its `r2` decides nothing here.
    It names no fault if it says that its law has settled (`converged`: two starts far apart give the same scores within chance, and neither law still moves) and that the error of its chains is at most 1/64 of the
    score's variance, above which it warns. If one of these fails, the other eleven wait until the reason is known. Neither sees two starts that are stuck in the same wrong place.
  - **If the version is changed because of this first fit,** the next one starts with the same trait. Every try is listed here with its numbers. From the second try on the trait has helped to build the version, and the
    table is shown with it and without it.
  - **The sampler's settings and the law's form are still open:** 32 chains, 2 reads to warm up and 8 that count, how the overall size of the effects is drawn, and what the law depends on. They are decided on other
    traits, and whoever decides doesn't see `r2` or slope of the first fit before. The other eleven wait for these decisions. If something changes, all twelve are fitted on the new commit, the first trait again too; both
    rows stay in the table, and the later one counts. The traits here had no part in such a change, so they aren't used up by it.
    **Departed from on 18 December 2026:** the other eleven were fitted with `6424fcc7` at 02:29 (US Central), as soon as the first trait had met its three conditions, although not all of these decisions had been made. All
    twelve ended, and in each the law settled. Their `r2` and slopes stay off this page until the settings and the law's form are decided. If anything changes, all twelve are fitted again as said above.
  - **What this choice does to the table:** a trait picked because `ddc6839d` did badly on it flatters whatever comes after. The gain over `ddc6839d` is therefore also shown without it, on the two other seeds of
    this kind that `ddc6839d` has fitted. The comparison with the other tools uses all six.
  - **In the table** a fit that ends without converging isn't a failed one. It counts with the `r2` it has, and the table says how many converged.
  - **The bar:** if the commit is released for yes/no traits of this size before its first fit, it is the second commit above, the bar is judged on it, and it also fits seeds 2000006 to 2000011 of all four kinds.
    Otherwise it stays a row of its own for the measured kinds and the bar doesn't use it, also if that release comes later.
  - **The version that samples but learns its law as before** fits at most three of these traits, and only if the whole one is more than 0.01 in `r2` behind the best other tool on one of the two kinds, counted on the
    seeds it finished. It shows which half is at fault and is no part of the bar.
- **Open traits for development:** seeds 2000036 to 2000039 of `real_most_polygenic` and `real_measured`, on the same people and records. Whoever works on SV-PGS may fit and read them as often as they like, for instance to see
  whether a learned law settles at this size. They are in no table here and count for nothing.
- **More few cases:** the version the bar is judged on, and the sampling method where it fits yes/no traits, get 36 seeds of `real_few_cases_binary_1`, 2000000 to 2000035, beside LDpred2, the elastic net
  and MegaPRS, in a table of its own; the bar keeps the twelve seeds planned first. Between seeds the difference of two tools' `r2` has a standard deviation of about 0.035 (SV-PGS `ddc6839d` less
  LDpred2 on five seeds: 0.034; LDpred2 less MegaPRS on twelve: 0.036). With 36 seeds a true difference of 0.02 shows with a chance of 90%, with 25 to 28 of 80%, and with 13 to 15 the 95% interval
  is just +-0.02. All 36 are fitted before any of them is read for that version, so there is one look. `ddc6839d` stays at the first six seeds of this kind: more of them would change nothing. Until 16:05 on 17 December 2026 the page planned 24, the last
  twelve only if the first twelve decided nothing; this was changed before any fit of a later version, but after five seeds of `ddc6839d` had been read.
- **Computer:** all fits of one trait on one type of processor, 16 cores, at most 12 hours. For `ddc6839d` the limit is 96 minutes: its averaging is about to be replaced, and no row changes that. What it doesn't finish stands in the
  table as not finished. One fit with 1% cases was cut off after 49 minutes, when its place ended, and stands there with that number. Logistic ridge regression runs on whichever type of processor is free: its accuracy counts like the others', its seconds are compared with nobody's. Its first solver built the table of all pairs of records again at every step and didn't end within two hours on 16 cores. Since the evening of 17 December, before any of its fits had ended, it is `yes_no_judge.ridge`, with the same prior and the same evidence for the variance, which builds that table once for each variance it tries.
- **Measures:** as in `contest_sizes`. `true_slope` stands beside them for every tool: the slope against the true genetic value, which chance moves less than the one against the outcome that the bar uses for
  measured traits. MegaPRS has none, because LDAK scales its scores to variance one. A failed fit counts as 0 for every tool. A fit stopped at the limit is counted by itself, and if there is one, every comparison is shown twice: with it
  as 0, and without its trait for all tools.

## Named beforehand

For each kind of trait one tool: the highest mean `r2` in the kinds of `contest_sizes` with 10,000 people that lie nearest by both numbers. That stretch has 519 independent pieces, so its trait with few
acting variants has 0.04 acting records a piece, and the one with many has 8. The rule was written before the table at heritability 0.008 was read, and the tools before a fit of these seeds was:

| Trait | Nearest in `contest_sizes` | Their acting and signal a piece | Tool |
|---|---|---|---|
| `real_measured` | `sparse`, 0.008 | 0.04 and 0.12 | LDpred2 |
| `real_most_polygenic` | mean of `sparse` and `infinitesimal`, 0.05 | 0.04 and 8; 0.76 | elastic net |
| `real_disease_binary_10` | `sparse_binary_50`, 0.008 | 0.04 and 0.08 | MegaPRS |
| `real_few_cases_binary_1` | `sparse_binary_1`, 0.05 | 0.04 and 0.05 | logistic ridge regression |

`named.tsv` holds the four. The best run per trait picked afterwards is shown too; that favours the tools. The bar uses neither.

## The bar

The first four conditions of `contest_sizes`, word for word, over these four kinds of trait. The fifth compares time and memory with BayesR's, which isn't run here; both are shown without a bar.

## Expectation

- **`r2` of the best tool:** about 0.2 for the measured trait, 0.35 for the most polygenic, 0.08 for the disease, 0.05 for the few cases.
- **SV-PGS less the tool named beforehand:** between -0.02 and +0.01 in every kind. Level over all four. The bar is missed on the slope, 1.1 to 1.5 where `r2` is above 0.05, and probably on the
  first condition, because the tools lie close together where the signal is this weak.
- **SV-PGS from one start** is 0.00 to 0.03 in `r2` below the later commit, most where few records act.
- **SBayesR** gets through on at least 40 of the 48 traits, unlike on 5 Mb.
- **The 90% interval of a person's score** holds the true genetic value of 66 to 85% of the people, as in `interval_coverage`, and a fit whose search for the prior did not settle gives none. (Until 16:05 on 17 December this said "did not converge", which is more: a fit that settled with a part of the prior never tried has an interval.) This column was added on
  17 December 2026, after the first `r2` of SV-PGS here had been read and before the share was calculated for any fit. It is shown only and is no condition of the bar.
- **Ridge regression** is within 0.02 of the best tool for the most polygenic trait and clearly behind for the disease and the few cases.

## What this can't show

- One chromosome is about 1% of a genome. In a real study every tool learns how many variants act from far more.
- The people are mosaics of 3,108 haplotypes, so records are better tagged than in real people.
- A disease with few cases in 100,000 people has a fifth of the signal used here.
