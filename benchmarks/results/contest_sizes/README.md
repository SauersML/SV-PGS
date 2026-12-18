# At 10,000, 30,000 and 100,000 people, is SV-PGS more accurate than the best other tools?

<!-- version -->
*Made with 6424fcc7 (2026-12-18), the newest of 5 versions here.*
<!-- /version -->

**Answer.** Not everywhere. For measured traits (`6424fcc7`) it is surely ahead of the best other tool that ran where few variants act, from 30,000 people on: by 0.011 in r2 with 30,000 and 0.025 with 99,999 (MegaPRS lacks two of 12 seeds and five of 6 there).
Where every variant acts, ridge regression is still ahead: by 0.011 with 10,000 people, 0.003 with 30,000 and 0.001 with 99,999, and by 0.029 with 10,000 people at a sixth of the signal. The bar set here is missed at that weaker signal;
elsewhere other tools' fits are missing, so it has no full verdict, but with 10,000 and 30,000 people being surely behind ridge regression fails it already. For yes/no traits only an older version, `0c139f4c`, was fitted, and it missed the bar.

*Design, bar and expectation were written before a trait was drawn.*

## Measured traits, `6424fcc7`

All 84 fits ended, each found a law that settled, and none is empty. Mean `r2` over 12 seeds, 6 with 99,999 people, and paired differences with 95% intervals, one by one.

| People, heritability | Acting variants | SV-PGS | Ridge | LDpred2 | Elastic net | Less the tool named beforehand | Less the best run per trait, picked afterwards | Slope |
|---|---|---|---|---|---|---|---|---|
| 10,000, 0.05 | all | 0.421 | 0.431 | 0.361 | 0.424 | ridge -0.0110 (-0.0148 to -0.0072) | -0.0111 (-0.0149 to -0.0073) | 1.03 |
| 10,000, 0.05 | few | 0.727 | 0.367 | 0.732 | 0.694 | LDpred2 -0.0050 (-0.0226 to +0.0126) | -0.0135 (-0.0304 to +0.0034) | 1.00 |
| 10,000, 0.008 | all | 0.139 | 0.168 | 0.129 | 0.143 | ridge -0.0293 (-0.0413 to -0.0172) | -0.0303 (-0.0416 to -0.0190) | 1.38 |
| 10,000, 0.008 | few | 0.301 | 0.137 | 0.272 | 0.209 | MegaPRS +0.0622 (-0.0217 to +0.1462) | -0.0031 (-0.0394 to +0.0333) | 1.44 |
| 30,000, 0.05 | all | 0.609 | 0.612 | 0.542 | 0.608 | ridge -0.0031 (-0.0045 to -0.0017) | -0.0034 (-0.0047 to -0.0021) | 1.00 |
| 30,000, 0.05 | few | 0.896 | 0.531 | 0.880 | 0.848 | LDpred2 +0.0163 (+0.0044 to +0.0283) | +0.0112 (+0.0026 to +0.0198) | 1.02 |
| 99,999, 0.05 | all | 0.768 | 0.767* | 0.717 | 0.767 | ridge -0.0012 (-0.0022 to -0.0001) | -0.0016 (-0.0024 to -0.0007) | 1.01 |
| 99,999, 0.05 | few | 0.969 | 0.752* | 0.938 | 0.938 | LDpred2 +0.0316 (+0.0189 to +0.0443) | +0.0248 (+0.0164 to +0.0332) | 0.97 |

\* Ridge regression has five of the six seeds there, so its mean can't be set beside the others; the difference is over those five.

- **Behind ridge regression where every variant acts.** All alleles have effects of the same variance there, which is what ridge regression assumes, and SV-PGS has to learn it. The loss is sure with 10,000 people at both heritabilities and with 30,000,
  also when all tools and kinds are taken together. With 99,999 it is sure only for this one comparison: -0.0012 (-0.0034 to +0.0011) taken together.
  At heritability 0.008 with 10,000 people the loss comes from learning the law of effects. Fitted again with the law that drew the effects given instead of learned, the same 12 traits reach 0.167 against ridge regression's 0.168:
  -0.0006 (-0.0021 to +0.0008). That is 0.029 (0.017 to 0.040) more than with the learned law, higher on 12 of 12 seeds, and the slope against the true genetic value is 1.04 instead of 1.22 (`measured_true_law.tsv`).
  The given law fixes only the shape, that is how the effects' variance is spread: the chains draw the overall size anew under a given law as under a learned one,
  with the same prior of the heritability (`sample_further`). So the loss lies in the learned shape and not in the size. That follows from the code and has no test of its own. Heritability 0.05 wasn't tested this way, and this fit has no command here yet.
- **Worse than the version before in one place.** At heritability 0.008 with every variant acting, `r2` is 0.139 against 0.160 for `0c139f4c`: -0.021 (-0.042 to -0.001), higher on 2 of 12 seeds. With every variant acting at heritability 0.05 it is higher by 0.031
  (0.022 to 0.040) with 30,000 people and by 0.086 (0.063 to 0.109) with 99,999.
- **Size of the scores:** the slope is right at heritability 0.05. At 0.008 it is 1.38 and 1.44 against the outcome, 1.22 and 1.11 against the true genetic value: too small.
- **Against what was expected beforehand:** at most 0.005 behind ridge regression holds with 30,000 and 99,999 people and not with 10,000. Level with LDpred2 where few act with 10,000 people holds; ahead of it with 30,000 holds for this one comparison, not with all taken
  together. The slopes are as expected.
- **Time and memory,** medians on the same types of processor, every variant acting and few: 51 and 57 seconds with 10,000 people, 59 and 33 with 30,000, 30 and 30 with 99,999; 0.5, 0.7 and 1.4 GB. BayesR takes 390 and 343 with 10,000. LDpred2 is faster with 10,000 and 30,000 people
  (13 to 19 seconds) and about as fast with 99,999 (29 and 21), the elastic net with 10,000 and 30,000 people (7 to 16) and slower with 99,999 (67 and 52).
- **Fits of other tools still missing:** 10,000 people: GBLUP 10 of 12 seeds; 30,000 people: GBLUP 10 of 12, MegaPRS 10 of 12 seeds; 99,999 people: GBLUP 1 of 6, gVAMP 5 of 6, MegaPRS 1 of 6, ridge 5 of 6 seeds. BayesR and the lasso have run with 10,000 people only.

`measured_summary.tsv`, `measured_gaps.tsv` and `measured_bar.tsv` hold every number, over the two measured kinds alone.

    python -m benchmarks.reproduce contest_sizes

draws the people and traits again, fits every tool and makes these three tables; with `--dry` it only shows the commands of `run.toml`. Nobody has run it from the
beginning yet, and the tables here were made by the same functions before `benchmarks.sizes` had a command of its own. The yes/no traits are not in it.

## All ten kinds of trait, `0c139f4c`

*This version is from before a measured trait's effects were sampled, and its yes/no fits don't show how the package treats such traits today.*

SV-PGS is `0c139f4c` throughout. Differences are its `r2` less the other's, averaged over ten kinds of trait, with the 95% interval of the paired difference over the seeds.

| People, heritability | Seeds | SV-PGS less the tool named beforehand | Less the best run per trait, picked afterwards | Less the closest single tool | Bar: met | Bar: missed |
|---|---|---|---|---|---|---|
| 10,000, 0.05 | 12 of 12 | -0.002 (-0.013 to +0.009) | -0.015 (-0.024 to -0.005) | elastic net +0.017 (+0.006 to +0.028) | 1, 5 | 2, 3, 4 |
| 10,000, 0.008 | 12 of 12 | +0.012 (-0.005 to +0.030) | -0.011 (-0.018 to -0.004) | logistic ridge, 8 kinds, +0.008 (-0.005 to +0.022) | 2, 5 | 1, 3, 4 |
| 30,000, 0.05 | 10 of 12 | +0.027 (+0.002 to +0.051) | -0.006 (-0.021 to +0.009) | elastic net +0.027 (+0.013 to +0.041) | 1 | 2, 3, 4 |
| 99,999, 0.05 | 1 of 6 | +0.071 | -0.016 | LDpred2 +0.021 | no verdict | no verdict |

- **Surely behind (2):** with 10,000 people ridge regression on measured traits with many acting variants; with 30,000 ridge regression on such traits, measured or with 50% cases, logistic ridge regression on those with 50% cases and the elastic net on the measured ones.
- **Scores too small (3):** the slope is above 1.1 in six of the ten kinds at heritability 0.05 with 10,000 people and in six with 30,000, up to 2.8.
- **Lost or empty (4):** of 120 fits at each setting, 2 lost and 5 empty (10,000 people, 0.05), 3 lost and 18 empty (10,000, 0.008), none lost and 6 empty (30,000, of 100 in the table; all six with 0.1% cases).
- **Time and memory (5):** 132 and 94 seconds against BayesR's 332 and 343, and 0.6 GB against 1.7 GB, both with 10,000 people. BayesR has not run with more people, so the condition is open there.

`summary.tsv` has every tool in every kind of trait, `gaps.tsv` every difference, `bar.tsv` each condition with its reason. A single seed has no interval, which stands there as infinite.

**Fits read:** 2,112 with 10,000 people (nine methods, all complete), 796 with 30,000 and 328 with 99,999 (seven methods), the last two as of 09:40 on 17 December 2026.

**Missing:** GBLUP everywhere; BayesR and the lasso with 30,000 and 99,999 people; MegaPRS on two seeds with 30,000 and on five with 99,999, one of which lacks other tools too; heritability 0.008 with 30,000
and 99,999 people; a column for a later version of SV-PGS on yes/no traits. The table of single fits follows with these.

## Design

- **People:** the cohort `wide` (`benchmarks/prior_study/cohort.py`): 120,000 mosaics of public haplotypes, 10,000 records of 5 Mb of chromosome 22,
  SVs included. 10,000, 30,000 or 99,999 people train. The same 20,001 are held out at every size.
- **Traits:** few acting variants (`sparse`, 1 in 200) or many (`infinitesimal`, all). Each is measured, or yes/no with 50, 5, 1 or 0.1% cases. A seed has the
  same effects and noise in all five. That is ten kinds of trait. The records explain 5% of the measured trait or of the liability; 0.8%, which is closer to
  a real trait on so short a stretch, follows as a second table by the same rules.
- **Seeds:** 330 to 341 at 10,000 and 30,000 people, 330 to 335 at 100,000. Nobody has used them. The first column of SV-PGS is therefore a clean test. It is
  repeated when repairs land, and then no longer is one: every version's column stays in the folder.
- **Tools:** LDpred2-auto, BayesR, LDAK's elastic net and MegaPRS, bigstatsr's lasso (penalized logistic regression for yes/no traits), gVAMP, ridge regression and, for
  yes/no traits, logistic ridge regression, each as its authors recommend (`CONTEST.md`). SBayesRC is left out: it is made for whole genomes and stopped in
  42 of 100 fits on a stretch like this.
- **Computer:** all fits of one trait on one type of processor, with 8 cores and at most 2 hours at 10,000 people, 8 cores and 4 hours at 30,000, 16 cores and 8 hours at 100,000.
- **Measures:** `r2` with the true genetic value beyond the covariates; the slope of the outcome, or of its log odds, on the score; the share of held-out people whose true genetic value lies in their score's 90% interval, where a tool gives one; seconds; peak memory. For yes/no traits also
  what the score saves in log loss, against each person's true risk.
- **Failed fits count as 0,** in `r2` and in log loss saved, for every tool and for SV-PGS alike: a fit that stops, reaches the limit or gives everybody the same score.

## The tools, fixed beforehand

One version and one setting each, for all sizes and traits. No setting is chosen on these seeds. The open options were settled on other traits (`CONTEST.md`, seeds 5 and 6).

| Tool | Version | Setting |
|---|---|---|
| LDpred2-auto | bigsnpr 1.12.21 | its tutorial's: 3 cM windows, 30 chains, the chain filter; records from 1% frequency; yes/no traits on the log odds with the effective number of people |
| BayesR | GMRM [f561d2c4](https://github.com/medical-genomics-group/gmrm/commit/f561d2c47534cff71bf829e2b9c6fb97bf58cf61) | one group, two chains of 5,000 iterations, the last 2,000 averaged, records pruned at r2 0.8 |
| Elastic net | LDAK 7.01 | defaults, all records |
| MegaPRS | LDAK 7.01 | default BayesR prior, Gibbs sampler, one of each pair above r2 0.98, scale estimated, records from 0.5% frequency; with more than 10,000 people correlations from 5,000 random ones, as LDAK advises |
| Lasso | bigstatsr 1.6.2 | defaults, all records; logistic for yes/no traits |
| gVAMP | [44117e98](https://github.com/medical-genomics-group/gVAMP/commit/44117e9829d86b4408185939af95bfbfc9b10f6c) | its README's, 23 Gaussians, 2 inner steps, the same pruned records as BayesR |
| Ridge, logistic ridge | this repository | one prior variance per allele, by restricted likelihood, all records |
| GBLUP | this repository | ridge regression with one prior variance per standard deviation, records from 1% frequency |

GBLUP was added on 17 December, when the first fits of the others had ended and before it had run on any of these traits, so that both kinds of ridge regression are in the table. It counts in the bar like the others.

Two more rows stand beside the tools in `gaps.tsv`. The bar uses neither.

- **Named beforehand:** for each kind of trait one tool, fixed in `named.tsv` from other seeds (300 to 311, 10,000 people) before a fit of these seeds was read:
  the highest mean `r2`. 0.1% cases take the tool of 0.5%, and 50% that of 5%, because those shares were not drawn there. The elastic net and gVAMP did not run on those seeds. In the
  working table (seeds 0 to 4), where they did, the same tools lead for the two measured traits: ridge regression and LDpred2.
- **Best run per trait, picked afterwards:** on each single trait whichever tool came out best. That favours the tools, because luck picks the winner.

## The versions of SV-PGS

| Commit | Why | Seeds were new to it |
|---|---|---|
| `0c139f4c` | `main` when the design was written | yes |
| `6424fcc7` | learns a measured trait's law and takes its posterior means from samples of the effects; measured traits only | no: `0c139f4c` was read on them |

**`6424fcc7`, written on 18 December 2026 at 01:22 (US Central), before its first fit.** It fits the measured traits of all four settings, each on the type of processor the other tools had for that seed.
**Changed on 18 December 2026 at 09:52,** before any fit it concerns and before any `r2` of this version was read here: nine seeds (338 and 339 with 10,000 people, 332 and 333 with 30,000, all but 334 with 99,999)
had their other fits on an EPYC 7702, which our computer hardly offers any more. This version was to fit them on whatever is free, without comparing their seconds. They got an EPYC 7702 after all, so every fit had the same type of processor as the other tools' and all seconds count.
One more fit, seed 334 with 30,000 people and few acting variants, stopped because the shared disk was full; that says nothing about the method, so it is made again and doesn't count as failed.
The bar is judged for `6424fcc7` as below, but over the two measured kinds alone, at every setting on which all tools and this version have ended. Yes/no traits wait for a version that samples them too.
Expected in `r2`: with many acting variants at most 0.005 behind ridge regression at every setting, where `0c139f4c` was up to 0.037 behind; with few acting variants level with LDpred2 at 10,000 people and ahead
of it with 30,000; slopes from 0.9 to 1.1 at heritability 0.05, and still above 1.1 at 0.008. If ridge regression stays surely ahead anywhere, that is a fault of how this version learns, and it goes on top of this page.

`0c139f4c` holds a change to how the first statistics are summed (`b5d6f555`) that was suspected of costing accuracy. It doesn't: on the twenty traits of seeds 330 and 331 with 30,000 people its `r2` less that of the version before the change (`cabae850`) is +0.0002 on average (standard error 0.0007). It is from before the repair of the evidence, which can come out far too high and stop the search in a wrong place, in this and every earlier version.

With more than 10,000 people MegaPRS failed on every trait until `307f6956`; its fits there are from that version on.

## The bar

`benchmarks/sizes.py` computes it, for each size by itself. The unit over several kinds of trait is the seed, because a seed's five traits share
their effects and noise. The slope of yes/no traits is that of the true risk's log odds. SV-PGS has met the bar if all five hold; each is reported by itself, and a missed one as missed.

1. **Most accurate:** over the ten kinds of trait together its mean `r2` is higher than that of every other tool, each with the whole 95% interval of the paired difference.
2. **Nowhere surely behind:** in no kind of trait is another tool better with its whole interval, at 95% for all tools and kinds together (Bonferroni). Every kind in which
   another tool's mean is higher is listed too, sure or not.
3. **The right size:** its mean slope lies between 0.9 and 1.1 in every kind of trait where its mean `r2` is at least 0.05.
4. **Every fit ends,** and none is empty where ridge or logistic ridge regression has an `r2` of at least 0.01. (Found afterwards: this counts too much, because `r2` doesn't see a score's size. Of
   the 18 empty fits with 10,000 people at heritability 0.008, ridge regression's own score is empty on 13; `silent` at 7b27ce2f lists them. The condition stays as it was written, and its reason in `bar.tsv` also counts the empty fits where a ridge's score isn't empty.)
5. **Fast enough:** its median time and memory are at most BayesR's, the tool that is most like it.

## What is expected

`predicted.tsv`. SV-PGS misses the bar at every size. It misses 4 because fits with many acting variants still reach the limit, 3 because it learns too little variance
there, and 5 at 10,000 people at least. It meets 1 at 10,000 people. With more people the tools come closer together, so 1 is open at 100,000. Ridge regression is
ahead with many acting variants, by less the more people there are. With 0.1% cases 10,000 people hold ten cases, and nobody finds anything.
