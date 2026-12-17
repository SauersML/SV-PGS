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
- **Measures:** `r2` with the true genetic value beyond the covariates; the slope of the outcome, or of its log odds, on the score; seconds; peak memory. For yes/no traits also
  what the score saves in log loss, against each person's true risk.
- **Failed fits count as 0,** in `r2` and in log loss saved, for every tool and for SV-PGS alike: a fit that stops, reaches the limit or gives everybody the same score.

## The bar

`benchmarks/sizes.py` computes it, for each size by itself. The unit over several kinds of trait is the seed, because a seed's five traits share
their effects and noise. The slope of yes/no traits is that of the true risk's log odds. SV-PGS has met the bar if all five hold; each is reported by itself, and a missed one as missed.

1. **Most accurate:** over the ten kinds of trait together its mean `r2` is higher than that of every other tool, each with the whole 95% interval of the paired difference.
2. **Nowhere surely behind:** in no kind of trait is another tool better with its whole interval, at 95% for all tools and kinds together (Bonferroni). Every kind in which
   another tool's mean is higher is listed too, sure or not.
3. **The right size:** its mean slope lies between 0.9 and 1.1 in every kind of trait where its mean `r2` is at least 0.05.
4. **Every fit ends,** and none is empty where ridge or logistic ridge regression has an `r2` of at least 0.01.
5. **Fast enough:** its median time and memory are at most BayesR's, the tool that is most like it.

## What is expected

`predicted.tsv`. SV-PGS misses the bar at every size. It misses 4 because fits with many acting variants still reach the limit, 3 because it learns too little variance
there, and 5 at 10,000 people at least. It meets 1 at 10,000 people. With more people the tools come closer together, so 1 is open at 100,000. Ridge regression is
ahead with many acting variants, by less the more people there are. With 0.1% cases 10,000 people hold ten cases, and nobody finds anything.
