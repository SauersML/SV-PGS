# Real traits of 13,950 yeast offspring: is SV-PGS better than ridge regression, and how long does it take?

*Fits end, and no score has been read. In a trial of their cost on 17 December 2026 (57ba366e, cohort `strains`, 4 cores each) 8 of 13 ended, after 10 to 26 minutes and with at most 4.5 GB; 5 were still going after 25 minutes. All 38 traits, each held out in both ways below, would take about 100 core hours or more, and ridge regression has to be fitted again. So eight traits come first, by the rule [below](#eight-traits-first). The split, the rule and the expectations on this page were written before anyone had looked at a score.*

**Question.** With few individuals and very many variants, and linkage as strong as it gets: how much more does SV-PGS
explain than ridge regression, does it still when whole families are new, and where does its time go?

**Answer.** Not known yet.

**The data.** Bloom et al., eLife 2019;8:e49212: 16 crosses among 16 yeast strains, about 870 haploid offspring each, and 38 growth traits, measured for
all of them. The crosses form a ring in which each parent has offspring with its two neighbours. Within a cross neighbouring variants change
together over a large part of a chromosome. About 750 structural variants of the parents were called from short reads. They are among the records, but this
experiment can't say what they add: in a cross each of them is inherited together with its neighbours. The archive names no licence of its own; `benchmarks/yeast_crosses.py` fetches it from the authors' address, and nothing of it is in this repository.

**Compared.** Each trait twice, as the authors publish it, counted from its cross's mean, with the crosses as covariates:

- `strains`: a fifth of each cross is held out, 2,790 offspring, the same ones for every trait.
- `crosses_0` to `crosses_3`: every fourth cross of the ring is held out whole. Both of its parents have other offspring in the training. The 38 traits
  take the four in turn, so each cross is held out for nine or ten traits.

The authors' own model stands beside both in `strains`: the loci they find in all crosses together, with effects estimated in each cross. For it they publish
the share of the variance explained in offspring left out, by trait and cross (their Figure 2, source data 1, CC BY 4.0). They leave out a tenth of a cross where
we leave out a fifth, so they have an eighth more offspring to learn from.

Ridge regression has one prior variance per dosage and its heritability by restricted maximum likelihood (`benchmarks/methods.py`). `simulated` is a trait of our own on the
same genotypes, half of its variance from 120 records drawn at random. It isn't counted among the 38.

## How it will be judged

`r2` and `slope` are those of the outcome on the score within the held-out offspring's crosses. The share explained is 1 less the squared error over the
outcome's variance within the crosses, so a score of the wrong size loses too.

1. SV-PGS is better than ridge if the 95% interval of the mean difference in the share explained lies above 0, and worse if it lies below. The difference
   is averaged over a cross's traits, and the interval is Student's over the 16 crosses. `strains` and `crosses` are judged apart.
2. Ridge itself is checked against what it should reach. If the traits followed its model, with effects of any distribution that is the same for every
   record, its r2 would be the one in `expected.tsv` on average. The table comes from the genotypes and the training outcomes alone.
3. A fit that fails or runs out of time is named and left out of the means, for both methods. One that ends without having converged counts, and the table says so.

## Eight traits first

*Written on 17 December 2026, before any score was read. Known by then: `expected.tsv`, and how long the fits of the first 13 traits took.*

- **Which traits.** The 38 as they stand in `expected.tsv`, every fifth from the third on: `Caffeine_15mM_2`, `EGTA_5mM_3`, `Fructose_1`, `Magnesium_Chloride_1`, `Neomycin_5mg_mL_2`, `Sucrose_1`, `YNB_ph3_1`, `Zeocin_25ug_mL_3`. The fits of the first two hadn't ended after 25 minutes in the trial; they stay in.
- **Which fits.** `strains` alone, where one fit scores held-out offspring of all 16 crosses. SV-PGS at f948bbdf2, four fits at a time with 4 cores each, stopped after 45 minutes. Ridge regression on the same offspring.
- **The interval.** That of rule 1: in each cross the share that SV-PGS explains less the share that ridge explains, averaged over the traits; then the mean of these 16 numbers and Student's 95% interval with 15
  degrees of freedom. It speaks of these eight traits in other crosses, not of other traits, so each trait's own difference stands beside it.
- **Fits without a score.** Rule 3 holds: they are named and left out for both methods. With fewer than six traits left there is no answer.
- **Expected.** The .015 of `predicted.tsv` (.005 to .03).
- **Afterwards.** If the interval lies above 0, eight fits follow in which whole crosses are new. If not, the first question is why.

## What was expected

`predicted.tsv`. A cross has about 100 independent stretches and 700 offspring in the training, so ridge is close to what any linear score can reach there, and SV-PGS can
add little: .015. The authors find a median of 12 loci per trait in a cross, so it shouldn't be nothing. In new crosses it matters more which variant of a
stretch is the right one, because the neighbouring crosses share only part of them: .03. Ridge should reach what `expected.tsv` promises in `strains`, and a
little less in new crosses, because effects that depend on the rest of the genome don't carry over.

The two rows about the authors' loci were added later, still before any score had been looked at. Known by then were five of their 608 numbers, their median of
73% of the additive heritability, and what ridge should reach. Loci that pass a threshold leave out the many small effects, so both methods should explain more:
ridge by .06, SV-PGS by .075.

## How to repeat it

```
uv run python -m benchmarks.yeast_crosses build DATA COHORTS
uv run python -m benchmarks.yeast_crosses ridge COHORTS FITS > benchmarks/results/yeast_crosses/expected.tsv
uv run --with msprime==1.4.5 python -m benchmarks.contest fit --cohort COHORTS/* --methods svpgs --traits '*' --commit COMMIT --limit SECONDS --out FITS
uv run --with xlrd==2.0.1 python -m benchmarks.yeast_crosses read COHORTS FITS DATA
```

The first fetches 0.8 GB, checks it and writes five cohorts of about 4 GB each, in five minutes. The second fits all traits of a cohort from one decomposition: 13 minutes for
the five cohorts on 16 cores, where BLAS may use them all.
