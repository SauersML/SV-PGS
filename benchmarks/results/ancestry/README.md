# How accurate are scores within each population of a study with several and mixed populations?

*Design, bar and expectation were written before a trait was drawn. Not known yet.*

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
effects, measured or yes/no, two strengths). A fit that fails counts as 0 for every tool. The bar for a repair is written here after this table and before the repair.

## What is expected

1. With the same effects everywhere, SV-PGS loses nothing that has to do with ancestry: its gap to the exact score is alike in all five populations.
2. With different effects, the small populations lose most: East and South Asians reach about half of the `r2` they have with the same effects.
3. The most that a model of different effects can win (`exact_differ` less `exact_same` on the `differ` traits) is under 0.01 in Europeans, and largest in the mixed Africans, 0.02 to 0.06 at heritability 0.05.
4. In East Asians that gain is small too, because 900 or 3,000 of them can't show effects of their own.
5. Trained on 30,000 Europeans instead of the mixed 30,000, r2 falls most in the mixed Africans.
6. The other tool is ahead of SV-PGS on `infinitesimal` traits and behind on `sparse` ones, in every population alike.
