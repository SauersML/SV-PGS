# Should a disease be fitted with the yes/no likelihood, or as if 0 and 1 were measurements?

**No result yet. This page fixes the question, the rule and the expectation before the first fit.**

The biobank template fits diseases with `disease_likelihood = gaussian_working`, a linear model of zeros and ones. `bernoulli` is the yes/no likelihood.
One of them becomes the setting for every disease, and the other goes away.

## The traits

`benchmarks/likelihood.py` draws them: 10,000 people in training, records with real linkage disequilibrium and imputation errors, heritability .05 on the
liability within these records, sparse and infinitesimal effects.

| | |
|---|---|
| Share of cases | 1, 2, 5, 10 and 20 % (100 to 2,000 cases) |
| Settings | covariates that say nothing; age, sex and years observed that explain a third of the liability; the same with 15 % of the people missing, more often those observed for few years |
| Traits | 8 for each share, setting and kind of effect: 240, each fitted both ways by the same commit on the same machine |
| Limit | one hour on 8 cores; a fit that fails or doesn't end counts with r2 0 |

Twice: on main as it is, and again when the repair of the evidence V is on main (V can be far too high at some places, and the search then settles there).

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

## Why the template has its present setting

It was chosen for cost in October, against an older form of the yes/no likelihood that no longer exists. The commit says itself that its scores still had to be checked.

## The expectation

- **r2:** level at 10 and 20 % in all settings. At 1 and 2 % with covariates that say nothing the linear model is ahead by a little, as in small traits before. With covariates that predict, the yes/no likelihood is ahead there,
  because people then differ in how much their outcome says.
- **Risks:** after the calibration the yes/no likelihood is ahead where the covariates predict: a linear model adds the same to everybody's risk for the same score.
- **Fits that end:** at least 95 % both ways, fewer converged with few cases.
- **Seconds:** the yes/no likelihood takes 1.2 to 1.7 times as long.
