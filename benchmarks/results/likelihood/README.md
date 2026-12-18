# Should a disease be fitted with the yes/no likelihood, or as if 0 and 1 were measurements?

<!-- version -->
*Made with f87fb18e (2026-12-17), the newest of 2 versions here.*
<!-- /version -->

*The table is from before yes/no fits were repaired, so nothing here says how the package does now.*

**Answer.** The yes/no likelihood for now; a second run after the repair of yes/no fits decides. The biobank template uses it. The table is the first run, before the repair of V: all 240 pairs, 48 at each share of cases,
were fitted with fb93d5f6.

| Cases | r2 yes/no | r2 numbers | difference [95 %] | log loss saved, difference in millionths [95 %] | AUC over the covariates, yes/no | numbers | seconds, yes/no | numbers |
|---|---|---|---|---|---|---|---|---|
| 1 % | .054 | .003 | +.052 [+.034, +.069] | +4,542 [+3,264, +5,820] | +.0029 | -.0302 | 237 | 1,311 |
| 2 % | .149 | .043 | +.106 [+.082, +.131] | +4,838 [+3,711, +5,965] | +.0097 | -.0092 | 557 | 68 |
| 5 % | .210 | .158 | +.051 [+.018, +.085] | +3,899 [+3,064, +4,735] | +.0117 | +.0040 | 91 | 60 |
| 10 % | .305 | .291 | +.015 [-.001, +.030] | +2,699 [+2,140, +3,259] | +.0148 | +.0115 | 49 | 40 |
| 20 % | .427 | .432 | -.005 [-.013, +.002] | +715 [+505, +924] | +.0178 | +.0174 | 98 | 72 |

48 traits a row, each fitted both ways. All 240 yes/no fits end with a score. Of the others, 9 at 1 % and 3 at 2 % don't end within the hour: they count with r2 0 and with the hour in the median of the
seconds, and are left out of log loss and AUC. No fit converged either way. Most of the difference in log loss comes from the traits whose covariates predict the disease; with covariates that say nothing it is
-280 at 1 %, +120 at 2 %, +300 at 5 %, +206 at 10 % and -24 at 20 %, at 1 % within its error. The rule, the expectation and the reasons below were written before the first fit.

`disease_likelihood = gaussian_working` fits a disease with a linear model of zeros and ones, `bernoulli` with the yes/no likelihood.
One of them becomes the setting for every disease, and the other goes away.

## The traits

`benchmarks/likelihood.py` at f87fb18e drew those of the first run: 10,000 people in training, records with real linkage disequilibrium and imputation errors, heritability .05 on the
liability within these records, sparse and infinitesimal effects.

| | |
|---|---|
| Share of cases | 1, 2, 5, 10 and 20 % (100 to 2,000 cases) |
| Settings | covariates that say nothing; age, sex and years observed that explain a third of the liability; the same with 15 % of the people missing, more often those observed for few years |
| Traits | 8 for each share, setting and kind of effect: 240, each fitted both ways by the same commit on the same machine |
| Limit | one hour on 8 cores; a fit that fails or doesn't end counts with r2 0 |

Twice: on main as it is, and again when the repair of the evidence V is on main (V can be far too high at some places, and the search then settles there).

## The second run

    uv run --with msprime python -m benchmarks.run likelihood --settings plain predictive missing --seeds 0-7 --limit 3600 --workers 4 --threads 4 --out FOLDER

It waits for yes/no fits whose chains take their steps by the likelihood of all people. Written before it, what differs from the first run:

- **.5 % cases as well,** about 50 people: 288 pairs, 48 at each share. This share counts in the rule like the others.
- **Other traits:** people, records and effects made up by `benchmarks/drivers.py`, 6,000 records on 6 Mb, no longer drawn on public haplotypes. A seed has the same people, effects and noise at every share.
- **Heritability is .05 on average,** no longer in every trait: seed 0 has a genetic variance of .09 with few acting records and .04 with all of them acting, beside a noise of .95.
- **3,000 people outside:** the first 1,000 calibrate, the other 2,000 judge. Where these 1,000 hold no case, a pair has no log loss after calibration and is left out of point 2; at .5 % that is about one pair in 150.
- **Pairs aren't compared across the two runs,** only the two likelihoods within each.

## The rule

For each share of cases, over its 48 pairs, yes/no less numbers, mean with 95 % interval (t):

1. **r2** with the true genetic value beyond the covariates.
2. **Log loss saved** over the covariates alone, after the calibration a study makes on 1,000 other people, against the true risks.
3. **Fits that end** with a score that differs between people.

A likelihood is *surely worse* at a share if the interval of 1 or 2 lies wholly on the other's side, or if it has at least 3 fewer fits of 48 in 3.

- **One is surely worse at some share and the other at none:** the other wins at every share. It becomes the template's setting.
- **Neither is surely worse anywhere:** the one with the higher mean r2 over all 240 pairs if that interval excludes 0; else the faster one by median seconds; else, within a tenth, the yes/no likelihood, whose risks need no
  second step.
- **Each is surely worse somewhere:** no switch between them. Then the cause is looked for before anything is chosen: both again with the true prior given, which separates the likelihood from the learning of the prior,
  at the shares where they part.

The decision is made on the second run. The first is marked "before the repair of V".

## What the table can't show

- **The seconds are those of one disease alone.** With many diseases, yes/no fits can share the preparation of the genotypes also where their people differ; fits of zeros and ones as measurements only where the people
  are exactly the same.
- **The coefficients mean different things:** a log odds ratio with the yes/no likelihood, a change in the share of cases otherwise. Each row of the effects table names its scale (`effect_scale`).

## Why the template had the linear model before

It was chosen for cost in October, against an older form of the yes/no likelihood that no longer exists. The commit says itself that its scores still had to be checked.

## The expectation

- **r2:** level at 10 and 20 % in all settings. At 1 and 2 % with covariates that say nothing the linear model is ahead by a little, as in small traits before. With covariates that predict, the yes/no likelihood is ahead there,
  because people then differ in how much their outcome says.
- **Risks:** after the calibration the yes/no likelihood is ahead where the covariates predict: a linear model adds the same to everybody's risk for the same score.
- **Fits that end:** at least 95 % both ways, fewer converged with few cases.
- **Seconds:** the yes/no likelihood takes 1.2 to 1.7 times as long.
