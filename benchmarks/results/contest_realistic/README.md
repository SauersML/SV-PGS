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
- **SV-PGS:** two commits, each a row of its own. `ddc6839d52aeba5f0b220012915e8030d7a8cd2b` fits the first six seeds of all four kinds, and the few cases below. It searches the prior from one start only, a known fault that
  was repaired later the same day, and every table says so. The bar is judged on the second: the first later commit of `main` that is released for fits of this size and fits yes/no traits. Its hash follows
  here before its first fit. What the second gains over the first shows what the changes between them are worth. Until 12:58 (US Central) on 17 December 2026 this page planned one commit; it was changed
  before any fit of SV-PGS on these traits.
- **The sampling method** is a third row: posterior means by sampling, under a law learned from the samples. It is a program of its own at first, `benchmarks/averages/learn_law.py`, and not the package's
  `fit`: it works from the table of all pairs of records, which suits the 40,000 records here but not millions, and gives scores without an interval. It fits seeds 2000000 to 2000005, first
  `real_most_polygenic`, then `real_measured`, on the same type of processor as the other rows. Its hash follows here before its first fit. If it is changed after these seeds were read, they are no test of it any more, and a verdict needs seeds nobody has read.
- **More few cases:** `real_few_cases_binary_1` gets 24 seeds, 2000000 to 2000023, for LDpred2, the elastic net, MegaPRS and SV-PGS. The twelve more were decided when the first six seeds of these three
  tools had been read, because their `r2` ran from 0.002 to 0.26 between seeds, and before any fit of SV-PGS. They have a table of their own; the bar keeps the twelve seeds planned first.
  The last twelve are drawn only if the first twelve leave the row undecided: if the 95% interval of SV-PGS less the tool with the highest mean contains zero (added at 13:15, before any
  fit of SV-PGS was read). That is a second look at the data, so the interval over all 24 is a little too narrow.
- **Computer:** all fits of one trait on one type of processor, 16 cores, at most 12 hours. Logistic ridge regression gets 32 cores, because it didn't end within two hours on 16, and since 14:30 on 17 December, before any of its fits had ended, whichever type of processor is free: its accuracy counts like the others', its seconds are compared with nobody's.
- **Measures:** as in `contest_sizes`. A failed fit counts as 0 for every tool. A fit stopped at the limit is counted by itself, and if there is one, every comparison is shown twice: with it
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
- **The 90% interval of a person's score** holds the true genetic value of 66 to 85% of the people, as in `interval_coverage`, and a fit that did not converge gives none. This column was added on
  17 December 2026, after the first `r2` of SV-PGS here had been read and before the share was calculated for any fit. It is shown only and is no condition of the bar.
- **Ridge regression** is within 0.02 of the best tool for the most polygenic trait and clearly behind for the disease and the few cases.

## What this can't show

- One chromosome is about 1% of a genome. In a real study every tool learns how many variants act from far more.
- The people are mosaics of 3,108 haplotypes, so records are better tagged than in real people.
- A disease with few cases in 100,000 people has a fifth of the signal used here.
