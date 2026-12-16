# The contest: SV-PGS against other polygenic score methods

This plan is fixed before the first comparison. A later change is a new commit that says why. The results so far, fit by fit, are in `results/contest/`.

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
| `sbayesrc`, `sbayesrc_plain` | SBayesRC with and without annotations | summary statistics | 1% |
| `megaprs`, `megaprs_annotated` | MegaPRS, BayesR prior | summary statistics | 0.5% |
| `ldpred2` | LDpred2-auto | summary statistics | 1% |
| `prscs` | PRS-CS | summary statistics | 1% |

Settings are the authors' recommendations and are listed at the top of `methods.py` and `rivals.py`. Versions are pinned in `rivals_environment.sh` and `r_environment.sh`. Summary-statistic methods get the training people's own linkage disequilibrium. The traits have causal records below every floor in the table.

Not run, and therefore not beaten: BOLT-LMM, REGENIE, Quickdraws, SBayesR of GCTB.

## Data

- People are mosaics of the public 1000 Genomes high-coverage haplotypes on chromosome 22 (`prior_study/cohort.py`), with five ancestry groups. All seeds share these people. An interval over seeds therefore says what other traits would give in these people, and nothing about other people.
- Genotypes are true, so methods that read hard calls lose nothing. A second table has repeats and structural variants measured with error, where they do lose something.
- Traits are the ten scenarios of `prior_study/traits.py` that have a genetic value. Every scenario stays in the table, whoever wins it. In all of them the effects come from a mixture of Gaussians of different sizes, which is the family of SV-PGS's own prior and of BayesR's.
- `all` has every record. `small` has no structural variant and no tandem repeat, `no_svs` no structural variant (50 bp or more), while the trait still depends on them.
- Methods that take annotations get the class, length, gene and exon membership, distance to the nearest gene start and four columns of noise. None gets the prior the effects came from.

## Measured outcomes

The simulated traits come from the family of SV-PGS's own prior, so the contest has a second part in which nothing is simulated (`expression.py`): the expression of each gene of chromosome 22 in the 730 people of MAGE, from the records within 1 Mb of its transcription start.

- A gene is held out in one fifth of the people, about 146, and trained on the rest. Genes take the five fifths in turn.
- Fifty genes are compared: in each fifth, the ten whose Ensembl ids come first. All 419 would take weeks of computing. They were named before any score was looked at; four of them had been fitted before to find errors and times.
- Covariates are MAGE's own 66: sex, 5 components of ancestry and 60 factors of expression.
- The genetic value is unknown. The main measure is `r2`, the outcome's. The main comparison is the paired difference from SV-PGS, averaged over the genes tested on the same fifth of the people, with a 95% t interval over the five fifths. The fifths share training people, so this interval is still somewhat too narrow.
- MAGE computed its factors and its normal scores on everybody, the people held out included. That is the same for every method.
- Genes that may belong to the set kept for a last confirmation are left out.
- It says how methods do with few people and few causal records, and nothing about large cohorts.

## Seeds

- **5 and 6** settle open options of the other methods, each in the way that helps that method most: the highest mean `genetic_r2` over the ten scenarios at heritability 5%. No result from them is reported as a comparison. Four methods have such options. The mean over the twenty tuning traits, a score that is the same for everyone counted as 0, chose the setting in bold:
  - `gvamp`, how many steps its inner estimation of the prior takes: **its default of 2, 0.443**; 100, 0.433; 1,000, 0.422.
  - `megaprs`, whether it estimates an inflation of the statistics: **yes, its default, 0.495**; no (`--no-scale`), 0.491.
  - `megaprs_annotated`, the same: yes, 0.462; **no, 0.492**.
  - `sbayesrc`, the starting shares of its mixture, which are meant for millions of records: its default, 0.249, with 13 of the 20 scores the same for everyone; **0.9, 0.05, 0.03, 0.01 and 0.01, 0.417**, with 5. The change repairs failures more than it improves scores.
  - `sbayesrc_plain`, the same: its default, 0.383, with 8 such scores; **0.9, 0.05, 0.03, 0.01 and 0.01, 0.403**, with 6. A starting heritability of 5% was tried too, though this plan had not listed it. It helped neither, with either set of shares. Two of the `sbayesrc` fits with it failed, one with each set of shares, and are counted as 0.
  - `prscs`, the global scale: learned, 0.4663; 0.01, 0.373; **0.0001, 0.4664**. With 100,000 people it is learned, as its authors advise for large samples.

  `results/contest/tuning.csv` has the value of every setting on every tuning trait. The command was `python -m benchmarks.contest fit --cohort COHORT --out OUT --traits '*_h0.05_s5' '*_h0.05_s6' --methods METHOD --limit 3600`, with the setting's option in that method's call in `rivals.py` or `methods.R`. The programs were the versions that `rivals_environment.sh` and `r_environment.sh` install.
- **0 to 4** give the working table. SV-PGS's prior was developed on them and may be changed because of it, so that table is no evidence of a win.
- **20 to 29** decide the scenarios that end close. That is a scenario of the working table in which the 95% interval of SV-PGS against the best other method, the one with the highest mean, includes zero. There SV-PGS, that method and the next best get these ten seeds, on one commit of SV-PGS (see the change below). The verdict rests on the ten new seeds alone, because the first five chose the scenario. No scenario is extended a second time.

  The verdict: for each of the two others, its `genetic_r2` less SV-PGS's on the same seed, averaged over the ten seeds, with a 95% t interval (nine degrees of freedom). If either interval lies above zero, SV-PGS loses the scenario. If both lie below zero, it wins. Otherwise the scenario is level, and is called that and nothing else. A fit of SV-PGS that fails or does not finish loses the scenario. A fit of another method that does not is left out as a pair and named. The medians and the single differences are shown beside it and decide nothing. This paragraph was written before any of these seeds was drawn.

  Changed on 16 December 2026 at 13:25: these seeds were to be fitted with the commit of the working table. They are now fitted with the commit that is on main when the work on SV-PGS's binary fits under way at this time has been merged or turned down, judged on seeds 0 to 4 alone. The working table's commit is older than several repairs, and a verdict on it would be about a program that nobody uses any more. The commit is written here before its first fit on these seeds, and there is only one: whatever it gives is the verdict, and a later commit needs seeds that have never been fitted. When this was changed, a run with the old commit had started. It was stopped. It had printed no score of these seeds, its result files hold none, and none had been computed from them. Those fits stay unread until the verdict, are then reported beside it, and do not count. The fits of LDpred2 and MegaPRS on these seeds do not depend on SV-PGS's commit and stay.

  Commit for `binary_5` and `binary_20`: not chosen yet.

  The rule for choosing the scenarios was written on 16 December 2026, when `binary_20` was complete, and `annotated` on an older commit and two seeds of `binary_5` had been seen.
- **10 to 14** give the final table. They are drawn and fitted once, for every method, after SV-PGS's commit is fixed; `fit` and `prior_study/traits.py` refuse them without `--final`. If SV-PGS changes after that, the next final table takes seeds 30 to 34, and so on; every seed not named above is refused in the same way. Every final table that was drawn is reported, the lost ones too.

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
