# Real traits of 13,950 yeast offspring: is SV-PGS better than ridge regression, and how long does it take?

<!-- version -->
*Made with f948bbdf (2026-12-17).*
<!-- /version -->

*Eight of the 38 traits are fitted, by the rule [below](#eight-traits-first), in new offspring of known crosses and in whole new crosses. The split, the rules and the expectations on this page were
written before anyone had looked at a score; what was added afterwards says so.*

**Question.** With few individuals and very many variants, and linkage as strong as it gets: how much more does SV-PGS
explain than ridge regression, does it still when whole families are new, and where does its time go?

**Answer.** In new offspring of known crosses SV-PGS explains .060 more of these eight traits than the best of three forms of ridge regression (95% interval .040 to .079 over the 16 crosses), and .073 more
than the usual one (.057 to .088): .454 against .381 on average, more in each trait and in each cross. It also explains .026 more (.015 to .037) than the authors' loci.
**In whole new crosses no lead is shown:** SV-PGS explains .053 less than ridge regression (-.185 to .080), ahead in 9 of 16 crosses, and neither explains much there, -.013 and .039 on average.
A fit of 11,159 offspring and 310,240 records took 8 minutes on 4 cores and 4.5 GB, and all sixteen settled.

**Seen afterwards, so a hint and no verdict:** in the new crosses SV-PGS puts the offspring in a better order. Its mean r2 is .255 against .201, higher in 7 of 8 traits. But the scores of both are too large there, with a mean slope
of .61 and .64 where 1 is right, and the share explained counts that. One cross weighs heavily: without 3049 the difference is -.004, with 95% from -.091 to .084.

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

## Why does ridge regression stay below its promise?

*Written on 18 December 2026, after the eight traits' scores were read and before any of these fits.* The promise holds for effects of any distribution, as long as it is the same for every record. The authors
found that rare variants act more strongly than frequent ones in these crosses, and then it isn't. Three fits on the same offspring tell:

- **`simulated`**, whose causal records were drawn at random. If ridge regression reaches the .391 of `expected.tsv` there within .03, it is calculated as it should be.
- **Ridge regression per standard deviation** (`--as standardized`), which lets rare variants act more strongly. Guess: .04 more than per dosage.
- **Ridge regression in each cross alone** (`--as in_crosses`), where a record may act differently in every cross. Guess: .02 more.

**Found.** None comes within .02 of SV-PGS, so the gain is not mostly ridge regression's weakness.

| Ridge regression | Share explained | SV-PGS explains more by | Better than per dosage by | Guess |
|---|---|---|---|---|
| per dosage | .381 | .073 (.057 to .088) | | |
| per standard deviation | .390 | .064 (.053 to .076) | .008 (.001 to .016) | .04 |
| in each cross alone | .394 | .060 (.040 to .079) | .013 (.000 to .026) | .02 |

On `simulated` the one per dosage reaches .367 where .391 was promised, within the .03, so it is calculated as it should be. On the real traits the best of the three still stays about .1 below the promise in r2, and what these
traits have that the simulated one hasn't isn't known.

The rule was: if one of them comes within .02 of SV-PGS, the gain was mostly the weakness of ridge regression per dosage, and the answer above will say so. From then on SV-PGS is compared with the best of the three.

## What was expected

`predicted.tsv`. A cross has about 100 independent stretches and 700 offspring in the training, so ridge is close to what any linear score can reach there, and SV-PGS can
add little: .015. The authors find a median of 12 loci per trait in a cross, so it shouldn't be nothing. In new crosses it matters more which variant of a
stretch is the right one, because the neighbouring crosses share only part of them: .03. Ridge should reach what `expected.tsv` promises in `strains`, and a
little less in new crosses, because effects that depend on the rest of the genome don't carry over.

The two rows about the authors' loci were added later, still before any score had been looked at. Known by then were five of their 608 numbers, their median of
73% of the additive heritability, and what ridge should reach. Loci that pass a threshold leave out the many small effects, so both methods should explain more:
ridge by .06, SV-PGS by .075.

## How to repeat it

    python -m benchmarks.reproduce yeast_crosses --data DATA

[`run.toml`](run.toml) has the steps: the cohorts, ridge regression and SV-PGS at f948bbdf2, the two other forms of ridge regression at fb7cd5d6. They ran on 17 and 18 December 2026 as three jobs on 16 cores and need 22 GB of disk while they run.

The first fetches 0.8 GB, checks it and writes five cohorts of about 4 GB each, in five minutes. Ridge regression fits all traits of a cohort from one decomposition: 13 minutes for
each of the new crosses' four cohorts and 18 for the other on 16 cores, where BLAS may use them all.
