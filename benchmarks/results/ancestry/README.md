# How accurate are scores within each population of a study with several and mixed populations?

<!-- version -->
*Made with 591f4350 (2026-12-17), the newest of 14 versions here.*
<!-- /version -->

**Answer.** Where a variant acts alike in everybody, a score learned from 30,000 people of five origins is nearly as good as it can be in each of them. If every variant acts, its r2 is 0.003 below the best
possible (0.014 where the signal is weak); if few do, it is level with the best other tool or ahead. The loss comes where effects differ between ancestries. If they correlate by 0.7 and few variants act, r2 falls
from 0.89 to 0.67 over everybody and from 0.85 to 0.45 in East Asians. No tool here models that. An experiment with effects of each ancestry's own wins 0.08 of it back; the package has none yet.

*Design, bar and expectation were written before a trait was drawn.*

## Measured traits, 30,000 people

r2 with the true genetic value within each population (standard error over the seeds). 30,000 people of the mixed study are in training, 60% of them Europeans. *few*: 1 in 200 variants acts, *many*: all. *same* or
*differ*: a variant's effects in the populations. SV-PGS is 591f4350. None of its 80 fits here failed, and in 77 the learned law had settled. At heritability 0.05:

| Acting variants, effects | Fit | seeds | everybody | Europeans | mixed Africans | mixed Americans | South Asians | East Asians |
|---|---|---|---|---|---|---|---|---|
| few, same | **SV-PGS** | 10 | .885 (.020) | .944 (.017) | .835 (.014) | .908 (.023) | .889 (.029) | .852 (.031) |
| few, same | ldpred2 | 10 | .876 (.021) | .935 (.017) | .818 (.015) | .898 (.022) | .877 (.036) | .862 (.028) |
| few, differ | **SV-PGS** | 10 | .666 (.033) | .923 (.012) | .694 (.028) | .809 (.026) | .587 (.053) | .448 (.076) |
| few, differ | ldpred2 | 10 | .658 (.033) | .913 (.012) | .673 (.025) | .798 (.025) | .583 (.057) | .457 (.075) |
| many, same | **SV-PGS** | 10 | .618 (.012) | .717 (.011) | .535 (.011) | .661 (.011) | .607 (.016) | .580 (.018) |
| many, same | ridge | 10 | .620 (.011) | .718 (.012) | .539 (.010) | .662 (.012) | .610 (.016) | .583 (.018) |
| many, differ | **SV-PGS** | 10 | .467 (.014) | .662 (.013) | .424 (.012) | .557 (.016) | .365 (.018) | .356 (.026) |
| many, differ | ridge | 10 | .469 (.014) | .663 (.013) | .427 (.012) | .560 (.016) | .365 (.018) | .357 (.027) |

At heritability 0.008, closer to a real trait on so short a stretch:

| Acting variants, effects | Fit | seeds | everybody | Europeans | mixed Africans | mixed Americans | South Asians | East Asians |
|---|---|---|---|---|---|---|---|---|
| few, same | **SV-PGS** | 10 | .663 (.035) | .721 (.061) | .567 (.035) | .695 (.040) | .681 (.047) | .651 (.033) |
| few, same | megaprs | 10 | .588 (.028) | .648 (.050) | .494 (.028) | .620 (.035) | .606 (.039) | .573 (.035) |
| few, same | ldpred2 | 10 | .624 (.040) | .676 (.060) | .519 (.041) | .650 (.045) | .655 (.049) | .628 (.036) |
| few, differ | **SV-PGS** | 10 | .457 (.043) | .621 (.038) | .422 (.049) | .562 (.048) | .422 (.059) | .349 (.062) |
| few, differ | megaprs | 10 | .405 (.048) | .556 (.053) | .375 (.054) | .496 (.053) | .370 (.068) | .317 (.059) |
| few, differ | ldpred2 | 10 | .415 (.039) | .569 (.040) | .374 (.046) | .511 (.045) | .378 (.053) | .332 (.059) |
| many, same | **SV-PGS** | 10 | .326 (.019) | .424 (.019) | .252 (.017) | .360 (.020) | .314 (.023) | .293 (.024) |
| many, same | ridge | 7 | .338 (.025) | .431 (.027) | .272 (.018) | .369 (.027) | .325 (.032) | .307 (.032) |
| many, differ | **SV-PGS** | 10 | .230 (.017) | .362 (.022) | .185 (.016) | .282 (.022) | .176 (.018) | .173 (.024) |
| many, differ | ridge | 7 | .236 (.024) | .362 (.027) | .190 (.023) | .292 (.029) | .189 (.025) | .172 (.031) |

- **Many acting variants, against the best possible score.** With the same effects everywhere SV-PGS is 0.0027 (0.0006) below it: 0.001 in Europeans, 0.004 in mixed Africans, 0.003 in South and in East Asians. So the mix itself costs
  next to nothing. Where the signal is weak it is 0.014 (0.003) below, in all five populations alike, and 0.008 (0.002) behind ridge regression (seven seeds). That has nothing to do with the mix either: trained on Europeans alone, 0.011 (0.004) and 0.009 (0.003).
- **Few acting variants, against the best other tool.** At 0.05 SV-PGS is level with LDpred2: 0.009 (0.006) and 0.007 (0.004) ahead over everybody, ahead in Europeans, and 0.010 (0.012) and 0.008 (0.004) behind in East Asians. At 0.008 it is ahead of
  LDpred2 by 0.039 (0.012) and 0.042 (0.014), and of MegaPRS, the tool named beforehand, by 0.076 (0.019) and 0.052 (0.024).
- **Effects that differ are what costs.** The best possible score under one effect for everybody has the same loss. Where every variant acts, the best score that knows of the differences is 0.025 (0.003) above it, most in South Asians
  (0.053 (0.006)) and East Asians (0.028 (0.008)). Where few act, more can be won back, see below.
- **What the mix gives.** Compared with 30,000 Europeans in training, the mixed 30,000 raise SV-PGS' r2 on `sparse_same` by 0.15 (0.05) in mixed Africans and by 0.03 (0.02) in East Asians and cost Europeans nothing that shows. Where effects
  differ, they raise it by 0.23 (0.05) and 0.11 (0.04), and Europeans lose 0.032 (0.008).
- **One fit of a trait is enough.** 16 of these traits were fitted three times with other random numbers. One fit's r2 scatters by 0.0010 at heritability 0.05 and by 0.0048 at 0.008 (standard deviation), and the mean of two scores is no better than one. With
  an earlier learning step (885f1225, withdrawn) it was 0.04 and 0.17, on the 14 of these traits that ended twice.

## Older fits: 100,000 people, and yes/no traits

These SV-PGS fits are of 86ca4dd4, which searched for a trait's prior in place of learning its law from samples. Only 1 of the 195 converged. With 30,000 people that version was 0.06 behind ridge regression where every variant acts, which the fits above no
longer are, so the rows say little about the package now. The measured traits are being fitted again. Heritability 0.05, 100,000 people:

| Acting variants, effects | Fit | seeds | everybody | Europeans | mixed Africans | mixed Americans | South Asians | East Asians |
|---|---|---|---|---|---|---|---|---|
| few, same | **SV-PGS** | 10 | .954 (.009) | .986 (.003) | .928 (.012) | .964 (.012) | .956 (.012) | .941 (.012) |
| few, same | ldpred2 | 10 | .924 (.013) | .971 (.007) | .878 (.015) | .937 (.015) | .929 (.026) | .919 (.013) |
| few, differ | **SV-PGS** | 9 | .721 (.034) | .955 (.008) | .795 (.026) | .853 (.025) | .634 (.061) | .486 (.075) |
| few, differ | ldpred2 | 10 | .693 (.034) | .948 (.009) | .738 (.026) | .824 (.024) | .608 (.059) | .474 (.074) |
| many, same | **SV-PGS** | 9 | .661 (.010) | .765 (.009) | .582 (.010) | .709 (.011) | .648 (.013) | .609 (.016) |
| many, same | ridge | 10 | .769 (.006) | .846 (.006) | .701 (.007) | .807 (.007) | .763 (.009) | .737 (.009) |
| many, differ | **SV-PGS** | 9 | .507 (.013) | .721 (.013) | .480 (.013) | .611 (.017) | .393 (.015) | .366 (.028) |
| many, differ | ridge | 10 | .600 (.010) | .804 (.008) | .584 (.011) | .701 (.012) | .476 (.015) | .462 (.025) |
| few, same, yes/no | **SV-PGS** | 10 | .845 (.027) | .914 (.017) | .801 (.019) | .880 (.022) | .846 (.037) | .796 (.053) |
| few, same, yes/no | megaprs | 10 | .631 (.037) | .731 (.038) | .535 (.043) | .669 (.037) | .688 (.039) | .646 (.038) |
| few, same, yes/no | ldpred2 | 10 | .789 (.027) | .880 (.024) | .702 (.027) | .823 (.028) | .815 (.039) | .787 (.030) |
| few, differ, yes/no | **SV-PGS** | 10 | .643 (.037) | .875 (.017) | .650 (.045) | .790 (.035) | .566 (.052) | .445 (.070) |
| few, differ, yes/no | megaprs | 10 | .440 (.040) | .701 (.042) | .412 (.043) | .556 (.044) | .413 (.044) | .319 (.055) |
| few, differ, yes/no | ldpred2 | 10 | .572 (.044) | .837 (.028) | .555 (.045) | .707 (.041) | .534 (.053) | .399 (.070) |
| many, same, yes/no | **SV-PGS** | 10 | .512 (.015) | .615 (.015) | .437 (.019) | .562 (.015) | .495 (.015) | .463 (.018) |
| many, same, yes/no | ridge | 10 | .544 (.010) | .642 (.014) | .469 (.015) | .589 (.012) | .534 (.012) | .504 (.013) |
| many, differ, yes/no | **SV-PGS** | 10 | .376 (.016) | .548 (.017) | .336 (.021) | .465 (.021) | .288 (.013) | .270 (.030) |
| many, differ, yes/no | ridge | 10 | .411 (.013) | .583 (.017) | .379 (.018) | .496 (.018) | .325 (.011) | .304 (.028) |

Yes/no traits with 30,000 people:

| Acting variants, effects | Fit | seeds | everybody | Europeans | mixed Africans | mixed Americans | South Asians | East Asians |
|---|---|---|---|---|---|---|---|---|
| few, same, yes/no | **SV-PGS** | 10 | .727 (.031) | .782 (.039) | .667 (.034) | .759 (.033) | .720 (.047) | .704 (.033) |
| few, same, yes/no | megaprs | 10 | .476 (.055) | .594 (.050) | .376 (.060) | .519 (.055) | .531 (.058) | .491 (.052) |
| few, same, yes/no | ldpred2 | 10 | .555 (.039) | .688 (.038) | .437 (.052) | .597 (.040) | .613 (.041) | .570 (.046) |
| few, differ, yes/no | **SV-PGS** | 10 | .517 (.033) | .681 (.036) | .548 (.046) | .633 (.037) | .466 (.045) | .359 (.056) |
| few, differ, yes/no | megaprs | 10 | .324 (.044) | .531 (.055) | .284 (.048) | .407 (.052) | .315 (.052) | .263 (.047) |
| few, differ, yes/no | ldpred2 | 10 | .362 (.031) | .593 (.039) | .321 (.038) | .457 (.038) | .353 (.033) | .293 (.050) |
| many, same, yes/no | **SV-PGS** | 10 | .338 (.020) | .433 (.012) | .276 (.026) | .376 (.022) | .330 (.020) | .307 (.024) |
| many, same, yes/no | ridge | 10 | .372 (.012) | .459 (.013) | .307 (.015) | .406 (.014) | .361 (.018) | .340 (.022) |
| many, differ, yes/no | **SV-PGS** | 10 | .254 (.013) | .380 (.020) | .224 (.014) | .321 (.019) | .189 (.012) | .180 (.026) |
| many, differ, yes/no | ridge | 10 | .267 (.010) | .397 (.017) | .234 (.014) | .329 (.015) | .205 (.011) | .195 (.022) |

For yes/no traits the tool named beforehand is MegaPRS, but here LDpred2 is the better one. All cells at heritability 0.008 are in `summary.tsv`, all fits in `fits.tsv`.

**The bar for these tables is not met yet.** All 8 cells of measured traits with 30,000 people have ten seeds; 15 of the other 24 have fewer.

## What effects of each ancestry's own win back

`benchmarks/own_effects.py` is a small fit with SV-PGS' kind of prior, without and with effects that each ancestry has for itself. It is an experiment, not part of the package. Given are r2 over everybody less that of the
same fit with shared effects, 30,000 people, few acting variants, ten seeds. The fits get the ancestry components, as a study has them. With the true proportions, `own_averaged` in the files, the first number is +0.125 (0.020).

| Effects correlate by | Heritability | solutions averaged over the size of the own effects (`own_averaged_components`) | one normal regression after the fit (`own_normal_components`) |
|---|---|---|---|
| 0.7 | 0.05 | +0.111 (0.021) | +0.113 (0.023) |
| 0.7 | 0.008 | +0.002 (0.007) | -0.002 (0.008) |
| 0.95 | 0.05 | +0.002 (0.002) | +0.001 (0.002) |
| 0.95 | 0.008 | -0.007 (0.003) | -0.016 (0.006) |
| 1 | 0.05 | -0.001 (0.001) | -0.004 (0.001) |
| 1 | 0.008 | -0.006 (0.004) | -0.025 (0.010) |

- Against the package itself, on the same seeds, `own_averaged_components` is 0.081 (0.023) ahead at heritability 0.05 where effects correlate by 0.7, and 0.037 (0.012) behind where they are the same. The small fit is behind the package
  by as much without own effects, so this isn't yet what the package would gain or lose.
- With a clear signal both find the differences: r2 in East Asians rises by 0.18 and 0.17, in South Asians by 0.17 and 0.19.
- The second was to replace the first if it won as much and lost no more where effects are the same. It loses more, so it doesn't.
- With a weak signal the data can't tell whether effects differ, and allowing for it costs a little. A prior that thinks large differences less likely halves that cost, but it was
  chosen on these seeds.

## Next: one model in which the data decide how much effects differ

The package now learns a measured trait's prior from samples of the effects, so own effects have to work in a sampler too. `own_sampled` in `benchmarks/own_effects.py` is that experiment, still
beside the package:

- A variant's effect in a person is a common part plus deviations times the person's ancestry components. Nobody belongs to a group, so it holds for people of mixed origin as they are.
- The deviations' variance is the variant's own variance times one ratio for the trait, and all effects of a variant are drawn together. The data say how large the ratio is: at 0 there are no deviations.
- Nothing is switched on or off. The chain runs at ratios of 0, 0.03, 0.1, 0.3 and 1, the evidence between two of them is the integral of its slope along the chain, and the scores of all five are averaged by it.

**Its bar**, written on 17 December before any of its numbers: 30,000 people of the mixed study, measured traits, seeds 0 to 5, r2 over everybody, against the same sampler without deviations (`shared_sampled`).

1. The experiment says something about the package only if `shared_sampled` is within 0.005 of the package in every cell at heritability 0.05.
2. It is worth building into the package if it wins at least 0.08 on `sparse_differ` and 0.015 on `infinitesimal_differ`, both at heritability 0.05, and loses at most 0.003 in every cell of `same` and `near`, at
   both strengths.

The package's own version is then judged by the bar for a repair below, on seeds that nothing was developed on.

## Design

- **People:** `benchmarks/ancestry.py`, mosaics of public haplotypes with the 10,000 records of the cohort `wide` (5 Mb of chromosome 22, every SV of the panel).
  Of 30,000 or 100,000 training people 60% are Europeans, 18% Africans with 18% European ancestry on average, 14% Americans with 50% Native
  American, 42% European and 8% African ancestry, 5% South Asians and 3% East Asians. 3,000 more people of each population are held out, the same at both
  sizes. A third cohort has 30,000 Europeans in training and the same people held out.
- **Traits:** few acting variants (`sparse`, 1 in 200) or many (`infinitesimal`, all), measured or yes/no with 5% cases. The records explain 5% or 0.8% of
  the trait's variance within the populations. In one half a variant has the same effect in everybody (`same`). In the other half (`differ`) effects correlate by 0.7
  between two unmixed populations, and a mixed person's effect lies between those of their ancestries, by their proportions. Estimates from
  real traits reach from 0.98 (Hu et al. 2025, Africans and Europeans in one country) down to about this value, so it is the strong end. Every
  ancestry also has a level of its own in every trait, 5% of the variance in all, which the fits' ancestry components can explain.
  Added on 17 December after the first numbers of the other two, which it leaves as they were: `near`, where effects correlate by 0.95, as in most real traits. It decides whether a
  repair is worth having, not whether one works.
- **Covariates of every fit:** sex, age and four ancestry components, each person's genome-wide proportions with an error of 0.01.
- **Seeds:** 0 to 9. Seeds from 100 on are kept for the test of a repair.
- **Measure:** `r2` of the score with the true genetic value within each population, beyond the covariates. `raw_r2` over everybody with the covariates left in is given once,
  to show how much of it is only the difference between populations.
- **Tools:** the one that `results/contest_sizes/named.tsv` gives for each kind of trait is *the other tool*, fixed there from other seeds of an
  unmixed cohort with 10,000 people in training. Both ridge regressions (one variance per allele, `ridge`, or per standardized variant, `gblup`), LDpred2-auto and
  MegaPRS are fitted to every trait, and `logistic_ridge` to the yes/no traits. None of them is told who belongs to which population.
- **The best possible score** is known where every record acts (`exact`): the posterior mean under the prior that drew the effects, once for the same effects in
  everybody and once for effects that change with ancestry.

## The bar

For the first table: `r2` within each population with its standard error over ten seeds, for SV-PGS and the other tool, in all 32 cells (two sizes, few or many acting variants, same or different
effects, measured or yes/no, two strengths). A fit that fails counts as 0 for every tool. 

For a repair in the package, written on 17 December after the first table and before any of the repair: SV-PGS with it against the same version without it, 30,000 people of the mixed study, measured traits,
seeds 100 to 109. (1) `sparse_differ` at heritability 0.05: r2 over everybody at least 0.08 higher, and no population lower by more than two standard errors. (2) `same` and `near`, few and many acting variants, both
strengths: r2 over everybody at most 0.003 lower in every one of these eight cells.

## What is expected

1. With the same effects everywhere, SV-PGS loses nothing that has to do with ancestry: its gap to the exact score is alike in all five populations.
2. With different effects, the small populations lose most: East and South Asians reach about half of the `r2` they have with the same effects.
3. The most that a model of different effects can win (`exact_differ` less `exact_same` on the `differ` traits) is under 0.01 in Europeans, and largest in the mixed Africans, 0.02 to 0.06 at heritability 0.05.
4. In East Asians that gain is small too, because 900 or 3,000 of them can't show effects of their own.
5. Trained on 30,000 Europeans instead of the mixed 30,000, r2 falls most in the mixed Africans.
6. The other tool is ahead of SV-PGS on `infinitesimal` traits and behind on `sparse` ones, in every population alike.

What came of it (30,000 people, 591f4350): 1 can only be checked where every variant acts. There the gap to the exact score is 0.001 in Europeans and 0.002 to 0.004 elsewhere. 2 holds for East Asians, while South Asians keep about two thirds.
3 was wrong: the exact gain is largest in South Asians (0.053 (0.006)) and only 0.013 (0.003) in mixed Africans; in Europeans it is 0.009. 4 was wrong too, with 0.028 (0.008). 5 holds. 6 holds in
part: with many acting variants ridge regression is ahead by 0.002 to 0.008; with few, SV-PGS is ahead at heritability 0.008 and level at 0.05.
