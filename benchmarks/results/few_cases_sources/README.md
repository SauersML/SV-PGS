# With 60 to 1,000 cases, what can carry a prediction at all?

**Answer.** What was found in other people, and traits that lie near the disease; not a better law of effects. With 100 cases among 100,000 people the best possible score from their own data alone has an
r2 of .0007, the same as ridge regression, even if the true law of effects is known. A published study of the same disease with 10,000 cases brings .14 to .37, a measured trait of the same people whose
effects correlate .6 with the disease's .16 to .27, and all of it together .32 to .55. A published score can be added to the own one up to about 1,000 cases without losing much. With 5,000 and more it
has to go into the fit, and best as the study's own statistics and not as its finished score.

**Question.** For a disease with 60 to 1,000 cases in a cohort of 100,000 people: how much can each source of knowledge give at most, and how is a published study best used?

This is a calculation, no fit: a genome of 102,000 records without linkage, effects drawn from a law, and the r2 of the exact posterior mean given what each source has seen. So every number is the most that
anybody can reach with that source, for common variants. Linkage, rare variants and structural variants aren't in it. Two laws, from what is printed about diseases in people: `disease`, where 5,300 variants
act, and `few cases`, where 1,300 do, as is found for diseases that were studied with few cases. Together they explain a variance of .65 of the log odds, the median of 26 diseases.

## What each source gives

r2 with the true genetic value, for `disease` / `few cases`. Each row but the last is the own cases with one source more.

| | 100 cases | 1,000 cases |
|---|---|---|
| own cases, ridge regression | .0007 / .0007 | .007 / .007 |
| own cases, true law | .0007 / .0007 | .007 / .056 |
| and which places are conserved or coding | .004 / .004 | .044 / .094 |
| and people's ages | .0007 / .0007 | .007 / .057 |
| and the disease in 3.5 relatives of everybody | .002 / .006 | .035 / .205 |
| and another disease with 5 % cases, correlation .5 | .020 / .090 | .033 / .169 |
| and a measured trait, correlation .3 | .044 / .095 | .075 / .238 |
| and a measured trait, correlation .6 | .160 / .267 | .183 / .359 |
| and a published study with 2,000 cases | .014 / .104 | .027 / .168 |
| and a published study with 10,000 cases | .142 / .370 | .161 / .406 |
| and a published study with 50,000 cases | .477 / .641 | .486 / .661 |
| that disease, the trait with .6 and 10,000 published cases | .325 / .548 | .339 / .576 |

The published study's effects correlate .9 with the cohort's. 60 and 300 cases are in `r2.tsv`.

## How to use a published study

10,000 published cases, and the cohort's own:

| own cases | 100 | 1,000 | 5,000 | 20,000 |
|---|---|---|---|---|
| own data alone, true law | .0007 / .0008 | .008 / .042 | .088 / .294 | .311 / .591 |
| published score alone | .147 / .345 | .147 / .345 | .147 / .345 | .147 / .345 |
| both finished scores, best weights | .148 / .345 | .153 / .352 | .187 / .408 | .348 / .607 |
| own effects learned beside the published score, one law | .148 / .345 | .152 / .348 | .181 / .394 | .328 / **.581** |
| the same, a law for each size of the published effect | .148 / .346 | .157 / .354 | .203 / .428 | .357 / .610 |
| both studies' data | .149 / .349 | .166 / .383 | .237 / .492 | .408 / .660 |

1. **Below 1,000 cases every way does,** so there the simplest is right.
2. **One law for what the published score leaves can be a mistake with many cases.** At 20,000 and with few acting variants it is behind the own data alone (.581 against .591, on the same draws): where the published
   effect is zero hardly anything is left, where it is large much is, and one law can't say both. With the size of the published effect in the law this is repaired.
3. **The study's own statistics are worth more than its finished score**, a seventh of the r2 or so from 5,000 cases on, because the shrinkage of the published effects can't be undone.

**How exact this is:** the effects are drawn at random, so a level can be off by up to a tenth of itself. For 100 own cases with 10,000 published ones the first table has .142 / .370, the second .149 / .349, and sums over a
grid in place of draws .135 / .361. Within a column of the second table all ways see the same draws, so their differences are surer than their levels.

## Made with

`python -m benchmarks.few_cases_sources` at 07a8ce9a, seed 20261218; all rows in `r2.tsv`, those of the second table begin with `WAY`.
