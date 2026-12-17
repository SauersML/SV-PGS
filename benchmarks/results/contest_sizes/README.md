# At 10,000, 30,000 and 100,000 people, is SV-PGS more accurate than the best other tools?

*Design, bar and expectation were written before a trait was drawn. Not known yet.*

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
| BayesR | GMRM f561d2c4 | one group, two chains of 5,000 iterations, the last 2,000 averaged, records pruned at r2 0.8 |
| Elastic net | LDAK 7.01 | defaults, all records |
| MegaPRS | LDAK 7.01 | default BayesR prior, Gibbs sampler, one of each pair above r2 0.98, scale estimated, records from 0.5% frequency; with more than 10,000 people correlations from 5,000 random ones, as LDAK advises |
| Lasso | bigstatsr 1.6.2 | defaults, all records; logistic for yes/no traits |
| gVAMP | 44117e98 | its README's, 23 Gaussians, 2 inner steps, the same pruned records as BayesR |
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
   the 18 empty fits with 10,000 people at heritability 0.008, ridge regression's own score is empty on 13; [`silent`](../silent) lists them. The condition stays as it was written.)
5. **Fast enough:** its median time and memory are at most BayesR's, the tool that is most like it.

## What is expected

`predicted.tsv`. SV-PGS misses the bar at every size. It misses 4 because fits with many acting variants still reach the limit, 3 because it learns too little variance
there, and 5 at 10,000 people at least. It meets 1 at 10,000 people. With more people the tools come closer together, so 1 is open at 100,000. Ridge regression is
ahead with many acting variants, by less the more people there are. With 0.1% cases 10,000 people hold ten cases, and nobody finds anything.
