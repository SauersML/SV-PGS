# With few cases or weak power, is SV-PGS as accurate as the best other method?

<!-- version -->
*Made with d3707deb (2026-12-17), the newest of 2 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Not so far, on the first three of twelve seeds: `1c515e1e` is surely ahead of the best other method in none of 22 kinds of trait, surely behind in two (both to ridge regression) and lower on average in 16. It gives
no score in 4 of the 41 yes/no traits where ridge regression finds something. Later versions fitted to the yes/no traits of these seeds were not surely ahead anywhere either. SV-PGS has not run on the other nine seeds, nor on the final test.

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

## Two conditions for the next version

*Written on 17 December 2026. The fits of `1c515e1e` and `d3707deb` below had been read, those of the next version had not.*

With few cases a fit can go wrong in two ways that a mean `r2` hides: it finds nothing where there is something, or it is sure of something where
there is nothing. The yes/no traits are divided by what ridge regression finds. It **finds something** where `ridge` or `logistic_ridge` has an `r2` with
the true genetic value of at least 0.005 in the held-out people, rounded to three decimals.

1. **Where ridge finds something, SV-PGS has a score** in every trait. What counts as no score is in [`CONTEST.md`](../../CONTEST.md): it varies less than a
   hundredth as much as the true genetic value.
2. **Where ridge finds nothing, the score of SV-PGS does no harm:** the log loss it saves against the covariates alone, averaged over these traits, does not have
   its whole 95% t interval below zero. The mean is shown beside it, because one very bad trait also widens the interval.

On the 48 yes/no traits of seeds 300 to 302, 41 have something to find and 7 have not. All 7 are `sparse`. `d3707deb`, which averages a yes/no trait over two priors, was fitted
only to the 24 traits with 0.5 and 1% cases, where the split is 18 and 6.

| Version | Traits | No score where ridge finds something | Log loss saved where it finds nothing, in millionths (standard error) | 1 | 2 |
|---|---|---|---|---|---|
| `1c515e1e`, main | 48 | 4 of 41 | -17.8 (14.2) | failed | passed |
| `1c515e1e`, main | the 24 | 1 of 18 | -18.4 (16.8) | failed | passed |
| `d3707deb`, averaged | the 24 | 0 of 18 | -19.0 (5.8) | passed | failed |
| `ridge` | 48 | | -19.1 (16.8) | | passed |
| `logistic_ridge` | 48 | | -13.2 (8.8) | | passed |

So all of them lose about the same where there is nothing to find. Main and ridge lose nearly all of it in one or two traits and are silent in most others. The average loses some in all six.
