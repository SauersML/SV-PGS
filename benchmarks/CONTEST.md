# The contest: SV-PGS against other polygenic score methods

This plan is fixed before the first comparison. A later change is a new commit that says why. The results so far, fit by fit, are in `results/contest/`; `results/contest_fresh/` waits for the fresh traits.

## Question

In people no method has seen, how much of the reachable accuracy does each method get, with and without structural variants in its input?

## Methods

| Name | Method | Reads | Lowest allele frequency |
|---|---|---|---|
| `svpgs` | SV-PGS, one commit for all its fits, defaults | individuals | 1% |
| `gmrm` | GMRM, grouped BayesR | individuals, hard calls | 0.02% |
| `bayesr` | the same sampler with one group | individuals, hard calls | 0.02% |
| `gvamp` | gVAMP | individuals, hard calls | 0.02% |
| `elastic` | LDAK's elastic net | individuals, hard calls | its own |
| `lasso` | bigstatsr's penalized regression | individuals | none |
| `ridge` | ridge regression, one prior variance per allele (VanRaden's GBLUP) | individuals | none |
| `gblup` | the same, one prior variance per standard deviation (GCTA's GBLUP) | individuals | 1% |
| `logistic_ridge` | the prior of `ridge` for the log odds of a yes/no trait, its variance by Laplace's approximation of the likelihood (with more people than records to a quarter of its logarithm); only for yes/no traits, and only in the part on few cases | individuals | none |
| `sbayesrc`, `sbayesrc_plain` | SBayesRC with and without annotations | summary statistics | 1% |
| `megaprs`, `megaprs_annotated` | MegaPRS, BayesR prior | summary statistics | 0.5% |
| `ldpred2` | LDpred2-auto | summary statistics | 1% |
| `prscs` | PRS-CS | summary statistics | 1% |

Settings are the authors' recommendations and are listed at the top of `methods.py` and `rivals.py`. Versions are pinned in `rivals_environment.sh` and `r_environment.sh`. Summary-statistic methods get the training people's own linkage disequilibrium. On yes/no traits LDpred2 gets effects on the log odds and the effective number of people, as its authors advise, in the fresh traits and in the part on few cases; in the working table it got the trait as 0 and 1 and all people. MegaPRS and BayesR get 0 and 1: for MegaPRS we found no other advice of its authors, and LDAK's page names speed as the reason for the linear regression. The traits have causal records below every floor in the table.

Not run, and therefore not beaten: BOLT-LMM, REGENIE, Quickdraws, SBayesR of GCTB.

## Data

- People are mosaics of the public 1000 Genomes high-coverage haplotypes on chromosome 22 (`prior_study/cohort.py`), with five ancestry groups. All seeds share these people. An interval over seeds therefore says what other traits would give in these people, and nothing about other people.
- Genotypes are true, so methods that read hard calls lose nothing. A second table has repeats and structural variants measured with error, where they do lose something.
- Traits are the ten scenarios of `prior_study/traits.py` that have a genetic value. Every scenario stays in the table, whoever wins it. In all of them the effects come from a mixture of Gaussians of different sizes, which is the family of SV-PGS's own prior and of BayesR's.
- `all` has every record. `small` has no structural variant and no tandem repeat, `no_svs` no structural variant (50 bp or more), while the trait still depends on them.
- Methods that take annotations get the class, length, gene and exon membership, distance to the nearest gene start and four columns of noise. None gets the prior the effects came from.

## Measured outcomes

The simulated traits come from the family of SV-PGS's own prior, so the contest has a second part in which nothing is simulated: the expression of each gene of chromosome 22 in the 730 people of MAGE, from the records within 1 Mb of its transcription start.

- A gene is held out in one fifth of the people, about 146, and trained on the rest. Genes take the five fifths in turn.
- Fifty genes are compared: in each fifth, the ten whose Ensembl ids come first. All 419 would take weeks of computing. They were named before any score was looked at; four of them had been fitted before to find errors and times.
- Covariates are MAGE's own 66: sex, 5 components of ancestry and 60 factors of expression.
- The genetic value is unknown. The main measure is `r2`, the outcome's. The main comparison is the paired difference from SV-PGS, averaged over the genes tested on the same fifth of the people, with a 95% t interval over the five fifths. The fifths share training people, so this interval is still somewhat too narrow.
- MAGE computed its factors and its normal scores on everybody, the people held out included. That is the same for every method.
- Genes that may belong to the set kept for a last confirmation are left out.
- **Which gene is which.** Set aside are those where the SHA-256 of `bench-real/confirm/GENE`, read as a hexadecimal number, is divisible by 4. GENE is MAGE's `gene_id` with its version, such as `ENSG00000093010.15`. The others on chromosome 22 in MAGE's `inverse_normal_TMM.filtered.TSS.MAGE.v1.0.bed.gz` are the 419. Sorted by `start`, they take the fifths 0 to 4 in turn. In each fifth, sorted by their ids, numbers 1 to 10 are the first fifty and 11 to 20 the final ones, which have not been compared yet.
- **The scripts** that fetch the expression and make the cohorts have left the main branch. At 4416905699a0c930ff318b1f2cb095aa044da3e6 the commands are `python -m benchmarks.bench_real.fetch_mage MAGE` and `python -m benchmarks.expression --help`; then `python -m benchmarks.contest fit` and `table` with `--traits 'expression_s*'`, as for every other cohort.
- It says how methods do with few people and few causal records, and nothing about large cohorts.

## Seeds

- **5 and 6** settle open options of the other methods, each in the way that helps that method most: the highest mean `genetic_r2` over the ten scenarios at heritability 5%. No result from them is reported as a comparison. Four methods have such options. The mean over the twenty tuning traits, a score that is the same for everyone counted as 0, chose the setting in bold:
  - `gvamp`, how many steps its inner estimation of the prior takes: **its default of 2, 0.443**; 100, 0.433; 1,000, 0.422.
  - `megaprs`, whether it estimates an inflation of the statistics: **yes, its default, 0.495**; no (`--no-scale`), 0.491.
  - `megaprs` with more than 10,000 people, whose correlations LDAK refuses to compute unless told how. Settled on 17 December at 30,000 people, on seeds 5 and 6 of the ten kinds of trait of `results/contest_sizes` at heritability 0.05 and 0.008, forty traits, highest mean `r2`: all people (`--allow-many-samples`), 0.281; **5,000 random people, LDAK's own advice, 0.285**. The two differ by chance more than by this on single traits.
  - `megaprs_annotated`, the same: yes, 0.462; **no, 0.492**.
  - `sbayesrc`, the starting shares of its mixture, which are meant for millions of records: its default, 0.249, with 13 of the 20 scores the same for everyone; **0.9, 0.05, 0.03, 0.01 and 0.01, 0.417**, with 5. The change repairs failures more than it improves scores.
  - `sbayesrc_plain`, the same: its default, 0.383, with 8 such scores; **0.9, 0.05, 0.03, 0.01 and 0.01, 0.403**, with 6. A starting heritability of 5% was tried too, though this plan had not listed it. It helped neither, with either set of shares. Two of the `sbayesrc` fits with it failed, one with each set of shares, and are counted as 0.
  - `prscs`, the global scale: learned, 0.4663; 0.01, 0.373; **0.0001, 0.4664**. With 100,000 people it is learned, as its authors advise for large samples.

  `results/contest/tuning.csv` has the value of every setting on every tuning trait. The command was `python -m benchmarks.contest fit --cohort COHORT --out OUT --traits '*_h0.05_s5' '*_h0.05_s6' --methods METHOD --limit 3600`, with the setting's option in that method's call in `rivals.py` or `methods.R`. The programs were the versions that `rivals_environment.sh` and `r_environment.sh` install.
- **0 to 4** give the working table. SV-PGS's prior was developed on them and may be changed because of it, so that table is no evidence of a win.
- **40 to 63** give the fresh traits, and **64 to 87** a second set for a later version (both below).
- **20 to 29** exist for `binary_5` and `binary_20` alone and stay closed. They are kept for one question: how do these two scenarios end once the repair of SV-PGS's yes/no fits that is under way is finished? It takes one commit of SV-PGS, written here before its first fit on them; until then the repair is judged on seeds 0 to 4. Not chosen yet. Some fits of an older commit exist there, from a run that was stopped. Nobody has read a score of them, and they do not count.
- **10 to 14** give the final table. They are drawn and fitted once, for every method, after SV-PGS's commit is fixed; `fit` and `prior_study/traits.py` refuse them without `--final`. If SV-PGS changes after that, the next final table takes seeds 30 to 34, and so on; every seed not named above is refused in the same way. Every final table that was drawn is reported, the lost ones too.

## Fresh traits

Written on 16 December 2026, when the working table was complete, and before any trait of seeds 40 to 63 was drawn.

- **What:** 24 traits for each of the ten scenarios, at heritability 5% with 10,000 training people, true genotypes, every method. They are seeds 40 to 63. All fits of one trait run on the same type of machine.
- **Why:** with five seeds the interval against the best other method included zero in eight scenarios. The rule before gave such scenarios ten new traits, with SV-PGS and two other methods. Now all scenarios get the new traits, so none is chosen by its result, and every method is fitted, so none is chosen either.
- **One commit of SV-PGS** for a scenario's 24 traits, written here before its first fit on them. Whatever it gives is the result; a later commit needs seeds that have never been fitted. It is the same for all ten scenarios: the first commit of `main` that passes the engine's tests, isn't held back from full-size fits by its author, searches the prior from three starts (`156b8488`), has the repairs of yes/no traits (`f71a2189`, `5930e6db`, `0f719603`) and has finished the fit of one yes/no trait elsewhere. Its hash follows here before the first fit. Changed at 11:49 (US Central) on 17 December 2026, before SV-PGS was fitted to any of these traits: until then the rule was the newest tested commit of `main` at noon that day. That would have been `ddc6839d`, which searches from one start only. This fault was on `main` for an hour and a half that morning; on small sets with one strong signal one start lost 42 of 115 signals that can be found, three starts lost 6. The seeds can be used only once, and spending them on it would say nothing about `main`.
- **A second set** is kept for the version that repairs a known fault: SV-PGS learns too little variance where the signal is weak, which is why it loses `infinitesimal`. When that repair is in `main`, 24 more traits for each scenario, seeds 64 to 87, are drawn, its commit is written here before the first fit, and every method is fitted to them. The first set is then used up for SV-PGS and stays in the table as it came out.
- **A scenario's verdict:** each method's `genetic_r2` less SV-PGS's on the same trait, averaged, with a 95% t interval. SV-PGS is ahead if every method that ran properly in this scenario (below) lies below zero with its whole interval, behind if one lies above zero with its whole interval, and level otherwise. A fit of SV-PGS that fails or does not finish loses the scenario. With thirteen methods, one of them can look better by chance, and that counts against SV-PGS. `verdicts.tsv` applies this rule.
- **Over all ten scenarios** the words of the final comparison hold (below). The final comparison keeps its own seeds.
- **Expected** is in `results/contest_fresh/predicted.tsv`, written at the same time.

## Few cases and weak power

Written on 16 December 2026, before any of these traits was drawn. The aim is that SV-PGS is as accurate as the best other method where there is little to learn from.

- **Traits:** the effects of `sparse` and of `infinitesimal`. Yes/no traits have 0.5, 1, 2 and 5% cases, about 50, 100, 200 and 500 among 10,000 training people, at heritability 0.05 and 0.008 on the liability scale (`sparse_binary_0.5` and so on). Quantitative ones have 0.05, 0.008 and 0.0036; the last carries as much information as 100 cases at 0.05. A seed has the same effects and noise in all of them, but for the scale. That is 22 cells.
- **People and records:** 10,000 train and 20,001 are held out, in the cohort of `sv_10`, with 10,000 records.
- **Seeds:** 300 to 311 are for development, open to everybody who works on SV-PGS. 312 to 323 are the final test. They are neither drawn nor fitted before one commit of SV-PGS is written here for it; `fit` and `traits.py` refuse them without `--final`.
- **Methods:** `ridge`, `logistic_ridge`, `ldpred2`, `bayesr`, `megaprs`, `lasso` (for yes/no traits penalized logistic regression) and SV-PGS from `main`.
- **Measures:** `r2` with the true genetic value, and for yes/no traits log loss and the slope of the genetic score on the log odds as well, because `r2` does not see a score of the wrong size. A slope is better the nearer it is to one. AUC is shown. AUC, log loss and slope are taken against each person's true risk, which the genetic value and the covariates give: with 100 held-out cases the drawn outcomes hide what we look for. The values from the drawn outcomes stand beside them. MegaPRS's score has no scale, so it has no log loss and no slope. A method that fits 0 and 1 gets its probabilities from the covariates' own logistic regression plus its score divided by K (1 - K), where K is the share of cases. No method gets a calibration step afterwards: every probability is judged as the fit gives it, since with few cases nobody has others left to calibrate on.
- **No score:** beside each verdict the table counts, for every method, the traits on which it failed or its score says nothing: beyond the covariates it varies less than a hundredth as much as the true genetic value, on the log odds for yes/no traits. For MegaPRS, whose score has no scale, only a score that is the same for everyone counts. SV-PGS's among them are counted once more where ridge regression's score has an `r2` of at least 0.01.
- **Verdict:** for each of the two kinds of effects and each heritability, over the four case shares together, with one value for each seed; and for each quantitative cell. SV-PGS has *failed* if a method that ran properly is better with its whole 95% interval in any of the measures it is judged by, or if a fit of SV-PGS failed or did not finish. It has *passed* if it has not failed and for every such method the interval excludes a loss of a tenth or more of the best method's `r2`, and of what it saves in log loss. That is counted from the covariates alone: sex and age say more than the genes at heritability 0.008, so counted from the same risk for everybody a tenth would let a fit pass that found nothing. Everything else is *open*: too few traits to say. The tenth was chosen before the first fit. Single case shares are shown by the same rule and decide nothing.
- **Final test:** it runs once, for the version of SV-PGS that has passed on the development traits. The best other method in each measure is picked on the development traits and named here first. On the closed traits SV-PGS is compared with that one, not with the luckiest of six.
- **Cost:** the other methods need about 17 minutes on 8 cores for a trait, so about 600 core-hours for the 264 open traits. SV-PGS needs about as much for each version that is tried, and the final test the same again for both.
- **Expected** is in `results/contest_few_cases/predicted.tsv`.

## Many acting variants and few cases, against ridge regression

Written on 17 December 2026, before any of these traits was drawn. On three seeds of the part above SV-PGS was behind ridge regression in most of these cells, and three seeds decide almost nothing.

- **Traits:** `infinitesimal` with 0.5, 1, 2 and 5% cases, at heritability 0.05 and 0.008: eight cells. People, records and measures are those of the part above.
- **Seeds:** 342 to 365, twenty-four for each cell. Nobody has used them.
- **Methods:** `ridge`, `logistic_ridge` and one version of SV-PGS. That version is chosen on other traits, its commit is written here before anybody reads a result of these seeds, and it is fitted once.
- **Verdict:** by the rules above, for each heritability over the four case shares together, with one value for each seed, against both ridges, in `r2`, log loss and slope. The eight cells are shown below it and decide nothing.
- **Expected:** in `r2` over the four case shares ridge regression is ahead by 0.003 at heritability 0.05 (0 to 0.01) and by 0.008 at 0.008 (0 to 0.02).

## Rare diseases in 100,000 people

Written on 17 December 2026, before any of these diseases was drawn. The parts above have 50 to 500 cases. This one asks the same with as many as a biobank has.

- **Diseases:** 48 made-up ones in one new cohort of `panel_cohort` with 100,000 training people, 10,000 held out and 100,000 records of chromosome 22: 12 for each of 0.5, 1, 2 and 3% cases (500 to 3,000), four of them with each of 30, 300 and 3,000 causal records, two of these four with heritability 0.1 on the liability scale and two with 0.02. Age and sex are in the liability. They share their people, so an interval says what other diseases would give in these people.
- **Methods:** `logistic_ridge` with the genes' share of the variance on the log odds given as 0.025, 0.05, 0.1, 0.2 and 0.4 (for these diseases the true one lies between 0.03 and 0.21), the elastic net of LDAK, `megaprs`, `ldpred2`, `lasso` (penalized logistic regression), and one version of SV-PGS with `bernoulli`. `megaprs` runs three times and the mean of its three `r2` counts, because identical calls differ by chance. `ridge`, `gblup`, `bayesr`, `gvamp` and `sbayesr` are not run, for their cost or because they failed: nothing is said about them. For each disease the ridge with the best `r2` counts, with all its measures. That uses the truth and favours ridge, so the results for each of the five stand beside it. Each other method has a time limit of its own, set on the spare diseases before its first fit of the 48.
- **Version:** the first commit of main that holds the average over priors and the weak prior on the covariates, fits the small yes/no trait that crashed, and is released for fits of this size. It is written here before its first fit and fits each disease once. The time limit is written beside it, after eight trial diseases that aren't among the 48: one for each share and heritability, with 3,000 causal records, because such fits took longest on small data (`trait056` to `trait059` and `trait068` to `trait071`; the 48 are `trait000` to `trait047`, seed 122148). A fit that fails or passes the limit counts as lost.
- **Limits of the other tools:** written on 17 December 2026 from trials on spare diseases with 3,000 causal records, before any of the 48 was fitted; no accuracy was calculated in the trials. `ldpred2`, the elastic net and `megaprs` get one hour a fit on 16 cores and at most 64 GB: on six diseases they took at most 269, 341 and 189 s and 20.9, 12.6 and 17.5 GB. `lasso` gets three hours: 1,606 s and 11.8 GB on the one disease tried.
- **`gblup` was taken out** the same day at 16:55 (US Central), before any of the 48 was fitted, for its cost alone: 4,114 s and 74 GB on the one spare disease tried, about 55 hours for all 48. Known beforehand: on the realistic traits with 1% and 10% cases its mean `r2` was the lowest of the methods with all their fits. That it changes little here is an expectation, not a result.
- **A fit of another tool that reaches its limit** is named as not finished. It is neither left out silently nor counted as a score of zero: the comparison with that tool uses the diseases it finished and says how many. A fit of SV-PGS that reaches its limit counts as lost, as written above.
- **Measures:** those of the few cases above: `r2` with the true genetic value, and log loss and slope against the true risk. AUC is shown. No calibration afterwards.
- **Verdict:** *failed*, *passed* and *open* as for the few cases above, once over all 48 diseases and once for each share over its 12. **Better than** is said with the names of the methods, only of those that ran properly, and only where SV-PGS's `r2` is ahead of every one of them with its whole 95% interval and it hasn't failed in another measure. The three numbers of causal records and the two heritabilities are shown and decide nothing.
- **Not used for choosing:** whoever changes SV-PGS after reading these results needs new diseases for the next verdict, drawn with another seed.
- **Expected**, in `r2` over the best logistic ridge: +0.04 over all 48 (0.01 to 0.08), +0.06 at heritability 0.1 and +0.02 at 0.02; +0.10 with 30 causal records, +0.02 with 300, -0.003 with 3,000. Ahead over all 48, open at 0.5%.

## Traits like people's own

SV-PGS and the strongest other tools on four traits with published numbers of acting variants and published signal, 100,000 people and all of chromosome 22: design, bar and expectation are in
`results/contest_realistic/README.md`, written before a trait was fitted.

## Three sizes

SV-PGS and nine other tools at 10,000, 30,000 and 100,000 people, measured and yes/no traits, few and many acting variants: design, bar and expectation are in `results/contest_sizes/README.md`, written before a trait was drawn.

## Sizes

1. 10,000 training people at heritability 5%, where every method runs.
2. 100,000 training people at heritability 0.7% and 5%.

## Measures

- **Main:** `genetic_r2`, the squared correlation of the score with the true genetic value in the test people, both beyond the covariates. A score that is the same for everyone has 0 and is counted in the table as "without a score". One that points the wrong way has a negative value.
- **Main comparison:** for each other method, records `all`: its paired difference in `genetic_r2` from SV-PGS, averaged over the five seeds and then over the ten scenarios, with a 95% t interval. Each heritability has its own, because a seed has the same effects and the same noise at both. A method is called better or worse only when that interval excludes zero.
- **By scenario:** the same difference within one scenario. There are hundreds of these intervals, and one in twenty misses its true value, so a single one is a lead and not a verdict.
- **Also reported:** the outcome's R2 or AUC beyond the covariates, the calibration slope (not for MegaPRS, whose program returns a score without a scale), wall time from genotypes to scores, and peak memory of all processes, on the same number of cores.
- **The gain from structural variants** is a method's `all` less its `no_svs`, and with repeats counted too, less its `small`. **The gain from the model** is SV-PGS less another method on the same records.

The time limit is two hours for one fit at 10,000 training people, on 8 cores. A method that fails, reaches the time limit or is not run is reported as such and never as beaten. The main comparison shows how many pairs of fits it rests on. A fit of SV-PGS that fails or does not finish leaves no pair, which would flatter SV-PGS, so every such scenario counts as lost, and SV-PGS is not called better over all scenarios while there is one. A fit of SV-PGS that ends without having converged counts with the scores it gave, since those are what a user gets, and the table says how many there were. This was not stored before 13:15 on 16 December 2026; the table names such fits too.

## The final comparison

Fixed on 16 December 2026, before any trait of its seeds was drawn.

- **What:** seeds 10 to 14, all ten scenarios, true genotypes, records `all`. There are three comparisons: heritability 5% with 10,000 training people, and 0.7% and 5% with 100,000.
- **When:** once, after SV-PGS's commit is fixed. Nobody who works on SV-PGS sees a trait or a result of these seeds before every method has been fitted. The traits go into a cohort folder of their own, which only these fits read.
- **Limits:** two hours and 8 cores for a fit at 10,000 people. For 100,000 people the time limit, the cores, the memory and the type of processor are still open. They are measured on seeds 5 and 6 and written here before a trait of seeds 10 to 14 is drawn, and they are the same for every method.
- **Ahead** of a method in one comparison: SV-PGS finished every fit, the method did too, and the 95% interval of the pooled paired difference lies wholly on SV-PGS's side. If the method did not finish every fit, SV-PGS can only be called ahead on the fits it finished, with their number.
- **Behind:** the interval lies wholly on the other side, or SV-PGS left a scenario unfinished. **Level:** anything else.
- The table prints the interval and what is unfinished. These words are applied to it by the rules above.
- **Ran properly:** in at least 80% of the comparison's fits the method finished with a score that differs between people. A method below that is named as "did not run properly", with its count, and nobody is called ahead of it.
- **Most accurate** in a comparison: ahead of every method that ran properly there. It has to hold for all of them at once, so the number of methods needs no correction. If it fails for one, the table names that one and nothing is claimed over all.
- **Gene expression** is a comparison of its own by the same rules. Its final genes are the next ten of each fifth in the order of their Ensembl ids, because the first fifty are looked at earlier.
- Single scenarios, the measured genotypes, the gain from structural variants, time and memory are reported and carry no claim.

## What the numbers do and do not say

- SV-PGS compiles its kernels in its first fit. That fit is made on a tiny cohort, its seconds are printed, and they are not in the table. It runs with the packages of its lock file and with `OPENBLAS_NUM_THREADS=1`; without that a small fit can take several times longer.
- With 10,000 people and one chromosome, SBayesRC's sampler often drops every record in its first rounds and never takes one up again. On the tuning traits where that happened, other seeds helped in 5 of 33 tries and lower thresholds in none of 22, and we found no advice of its authors for this size. Such a fit is recorded as failed. At this size SBayesRC did not run properly, and nothing here says that it is beaten.
- gVAMP is built as its authors build it, with the C++ library's debug checks, and without the AVX-512 code that the machines here lack. Its time says nothing about how fast it can be.
