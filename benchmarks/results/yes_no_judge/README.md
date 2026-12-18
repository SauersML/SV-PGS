# How good can a score of a yes/no trait be with 100,000 people, and how much of that does logistic ridge reach?

<!-- version -->
*Made with 4ec29b22 (2026-12-18), the newest of 4 versions here.*
<!-- /version -->

**Answer.** With the law of the effects known, the best possible score has an r2 of .76, .65, .39 and .15 with the true liability at 20, 5, 1 and .1 % of cases, on average over ten made-up traits each. Logistic ridge reaches .37, .28, .10 and .05. So a method that learns the effects' law well has much to win, most where cases are common. How much of it SV-PGS reaches isn't on this page yet.

| | ceiling, r2 | logistic ridge, r2 | ridge lacks (error) | ceiling's slope | people in the ceiling's 90 % interval | ridge's slope |
|---|---|---|---|---|---|---|
| 20 % cases | .762 | .366 | .397 (.036) | .98 | .898 | 1.02 |
| 5 % cases | .648 | .281 | .368 (.049) | .97 | .899 | 1.06 |
| 1 % cases | .394 | .096 | .298 (.056) | 1.04 | .905 | 7.12 (.82 without 2 at the limit) |
| 0.1 % cases | .150 | .049 | .101 (.041) | 1.18 | .881 | 50.43 (3.16 without 4 at the limit) |
| **all forty** | .489 | .198 | .291 (.029) | 1.04 | .895 | 14.91 (1.36 without 6 at the limit) |

r2 is that of a score with the person's true genetic value on the liability, beyond the covariates, in 20,001 people who weren't in training. The slope is that of the truth on the score: 1 is right. In brackets the standard error over the traits.

## The traits

Forty, fixed in `benchmarks/yes_no_judge.py` before any fit: four kinds, four shares of cases, liability heritabilities of .05 and .008. 99,999 people in training, mosaics of public haplotypes, with 10,000 records. In `weak`, `middle` and `harsh` the law of the effects comes from traits that evolved under selection of that strength ([evolved_traits](../evolved_traits/README.md)); in `sparse` one record in 200 acts, all with the same variance per dosage.

| | ceiling, r2 | logistic ridge, r2 | ridge lacks (error) | ceiling's slope | people in the ceiling's 90 % interval | ridge's slope |
|---|---|---|---|---|---|---|
| `weak` | .560 | .213 | .348 (.058) | 1.06 | .892 | 13.81 (.90 without 1 at the limit) |
| `middle` | .467 | .174 | .293 (.055) | 1.03 | .898 | 4.93 (1.78 without 1 at the limit) |
| `harsh` | .368 | .086 | .282 (.076) | .99 | .906 | 33.00 (.83 without 3 at the limit) |
| `sparse` | .559 | .319 | .240 (.039) | 1.09 | .886 | 7.89 (1.81 without 1 at the limit) |
| heritability 0.05 | .600 | .291 | .309 (.031) | 1.07 | .889 | 17.42 (1.79 without 2 at the limit) |
| heritability 0.008 | .377 | .104 | .273 (.049) | 1.01 | .902 | 12.39 (.88 without 4 at the limit) |

## The ceiling

It is the exact posterior mean under the true law, by sampling with the likelihood of all people. No method can do better on average with these data.

- **Its own check, fixed before the runs:** over the forty its slope had to be 1 and its 90 % interval had to hold 90 % of the people, each within two standard errors. Found: 1.04 (.05) and 89.5 % (.6). Single traits scatter from .76 to .96.
- **Eight traits didn't settle fully:** the two halves of their chains agree to less than .999 (squared correlation), 06 .9988, 07 .9933, 15 .9989, 20 .9985, 22 .9897, 23 .9944, 31 .9962, 37 .9865. 7 of them have .1 % of cases.
- **The link hardly matters:** the traits are made with a probit link. On two more traits, at 5 and 1 % of cases, the exact mean has .8598 and .5863 with probit and .8589 and .5868 with the logistic link.

## Logistic ridge

One prior variance per dosage, that of Laplace's highest evidence between 1e-6 and .05. At 20 and 5 % of cases its scores have the right size (slopes 1.02 and 1.06).

**Six traits end at the lowest variance allowed:** 07_weak (slope 130), 20_harsh (slope 31), 22_harsh (slope 285), 31_sparse (slope 63), 35_middle (slope 33), 37_harsh (slope 8). Their scores are far too small, so the mean slope is given with them and without. r2 needs only the direction of the score and has moved by at most .003 between two versions of ridge.

**At .1 % of cases a mean slope says little.** The ten single ones: .07 (23_harsh), .81 (15_middle), .90 (06_weak), 3.0 (38_sparse), 5.6 (30_sparse), 7.9 (37_harsh), 8.6 (14_middle), 63 (31_sparse), 130 (07_weak), 285 (22_harsh).

**Is Laplace's evidence right with so few cases?** So far one of the six was checked. On judged35 (1,001 cases) ridge regression's evidence falls as soon as effects are allowed: its slope at no effects is negative (exact). At four variances from 1e-6 to 9.5e-6 the slope was also sampled from ridge's exact posterior. It is negative at all four, each within 1.6 standard errors of zero, and about one standard error from Laplace's. Ridge's r2 stays between .0253 and .0255 there. Above 9.5e-6 nothing was sampled, so that check doesn't rule out a higher peak further up; the search with Laplace's evidence found none. For the other five it is open. If one of them shows a fault, ridge is repaired and all forty are made again.

## What to know before using this

- **One trait was read early.** judged02_weak was the first to run. After it, and before any other was read, two settings changed: chains go on until their halves agree to .999 or 3,000 sweeps are done, and ridge looks for its variance in finer steps.
- **The rows come from the output of `judge`,** not from `table`. Ridge's slope was measured on the liability first, which is the wrong unit for a score on the log odds. It is converted here, trait by trait, with the ratio that the first version of ridge shows between both units.
- **The learned rows that `averages.learn_law` made of these traits are left out.** Its yes/no chains shifted linked records wrongly then.
- Forty traits on one set of people. The people are mosaics, so records are better tagged than in real people. .1 % of cases are about 100 people.

**Guessed before:** ridge lacks .03 to .06 at 20 and 5 %, less than .02 at .1 %, most in `sparse` and least in `weak`. Found: .40 and .37, .10, least in `sparse` and most in `weak`. All of it was wrong.

## Again

    python -m benchmarks.yes_no_judge cohort SOURCE LAWS COHORT
    python -m benchmarks.yes_no_judge judge COHORT OUT

SOURCE is a contest cohort, LAWS the laws of the evolved traits. The ceilings were made at 0395942d (judged02), 4749892b, 251da718 and 4ec29b22, ridge at 4ec29b22. The ceiling took 3 to 21 minutes a trait on 16 processors, ridge 1 to 6. `ceiling_and_ridge.tsv` has every trait.
