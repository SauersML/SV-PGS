# With few cases or weak power, is SV-PGS as accurate as the best other method?

*None of these traits had been drawn when this page was written.*

**What is compared.** SV-PGS with ridge regression, logistic ridge regression, LDpred2, BayesR, MegaPRS and bigstatsr's lasso on 22 kinds of traits:
sparse and infinitesimal effects, yes/no traits with about 50, 100, 200 and 500 cases among 10,000 people, and quantitative ones, down to a signal as
weak as that of 100 cases. Each kind has 12 traits for development (seeds 300 to 311). Another 12 stay closed for the final test. The rules, the
measures and the cost are in [`CONTEST.md`](../../CONTEST.md), "Few cases and weak power".

**Expected**, written before the first fit (`predicted.tsv`): SV-PGS fails on infinitesimal effects at every heritability, because it learns too little
variance where the signal is weak. In the contest's five `infinitesimal` traits it learned .48 to .75 of the true variance and lost .020 in r2 to ridge
regression. With 50 or 100 cases it gives most people the same score in many fits where ridge regression finds something. On sparse effects it is
level with LDpred2 where the trait is quantitative, and slightly behind with few cases.
Where it learns too little variance its scores are too small, so there it fails by the slope too, which lies above one.
Logistic ridge regression picks one variance and should pick zero by chance too: by formula on about 30% of the traits with 50 cases at heritability
0.05, and on 47% at 0.008.
