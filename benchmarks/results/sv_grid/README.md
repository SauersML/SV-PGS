# When do structural variants help a score, by their share, size, frequency and neighbours?

*Everything on this page was written before the first fit.*

**Answer.** Not known yet.

**Question.** A score can leave out structural variants (SVs, 50 bp or more) and still catch part of what they do, because neighbouring small variants go along with them. When is it worth
having the SVs themselves? [`docs/when_svs_help.md`](../../../docs/when_svs_help.md) has a rule from one kind of trait. Here four things are varied together, among real SVs with their real neighbours:

| | Values |
|---|---|
| The SVs' share of the genetic variance | 0, 5, 10, 20, 40% |
| Frequency of the acting SVs | 0.5 to 1%, 1 to 5%, over 5% |
| Largest r2 of an SV with one other record within 100 kb | under .3, .3 to .8, over .8 |
| What one acting SV explains, against one acting small variant | 1, 3, 10, 30 times as much |

## What is simulated

- **People:** 8,000 in training and 10,000 held out, mosaics of the haplotypes of Europeans in the public 1000 Genomes panel of chromosome 22.
- **Records:** about 6,000 in up to 40 places. Each place is one real SV, the 60 other records with the largest r2 to it within 100 kb, and about 90 random ones around it. All SVs of a study are of
  one frequency and one bin of r2.
- **Traits:** 100 small variants act and explain .05, where everything that no variant explains has variance .95. So people x explained variance / noise is about 4 for a small variant. The SVs' part comes on top,
  so that it changes nothing for the small ones: 4, 12, 40 or 120 for an SV. Share and size together say how many SVs act, 1 to 25. Pairs that would need fewer than one or more than 40 are left out,
  and 12 remain, besides one trait in which no SV acts.
- **Effects** are drawn from a normal distribution over the spread of the genotype. So a rare variant explains as much as a common one on average, and has a larger effect per copy. All effects of a kind are
  then scaled, so that the share is exact.
- **Eight sets of people** for each of the nine cells of frequency and r2, 72 studies with 13 traits each. The traits of a study share people, noise and small variants, and where more SVs act, the
  first ones are the same.

**Scores.** Each trait gets four: by SV-PGS and by the exact posterior under the prior the effects came from, each with the SVs and without them. The gain is the difference in r2 with the true genetic value in the
people held out. Divided by the SVs' share it says how much of what lies in SVs is won. SV-PGS runs as it comes, with the prior it learns.

## What theory says

Two rules were fixed before the first fit. T is an SV's largest r2 with one other record, s is people x explained variance / noise, and L(s) = 1 / (1 + (15 / s)^1.5) grows from 0 to 1 around 15.

- **Simple rule:** gain = share x (1 - T) x L(s). What the neighbours miss, as soon as the SV can be found.
- **Neighbour's rule:** gain = share x (L(s) - T x L(T x s)). The neighbour's effect has to be learned too, from a weaker signal.

They differ most for SVs of medium strength with good neighbours: at s = 12 and T = .8 the gain per share is .08 by the first and .15 by the second. `predicted.tsv` holds the prediction for every trait, made
from what acts in it, before anybody read a fit.

## What the predictions say

`benchmarks/sv_grid_theory.py` made them from the panel and the places alone. Besides the two rules there is a calculation for the exact posterior: each acting SV among the other records of its place, sampled under the true prior with
the SV and without it, as if everything else that acts were known. It is judged on its own and doesn't compete with the rules.

Gain per share, in the mean over all studies and traits of a kind:

| Largest r2 with a neighbour | Rule | s about 4 | 12 | 40 | 120 |
|---|---|---|---|---|---|
| under .3 | simple | 0.30 | 0.54 | 0.77 | 0.85 |
| under .3 | neighbour's | 0.33 | 0.59 | 0.83 | 0.89 |
| under .3 | calculated | 0.62 | 0.77 | 0.88 | 0.86 |
| .3 to .8 | simple | 0.16 | 0.27 | 0.39 | 0.43 |
| .3 to .8 | neighbour's | 0.23 | 0.36 | 0.45 | 0.46 |
| .3 to .8 | calculated | 0.42 | 0.49 | 0.50 | 0.49 |
| over .8 | simple | 0.02 | 0.03 | 0.04 | 0.03 |
| over .8 | neighbour's | 0.03 | 0.04 | 0.04 | 0.04 |
| over .8 | calculated | 0.17 | 0.15 | 0.15 | 0.14 |

**The calculation expects far more than both rules where neighbours tell nearly everything, and where the SVs are weak.** Without the SV its neighbours have to stand in for it, and the prior takes each of them for a small variant
that seldom acts and explains little.

**It also contradicts the first expectation below,** that frequency makes no difference to the exact posterior. The calculated gain is larger for rare SVs than for common ones as soon as neighbours tell something:

| Largest r2 with a neighbour | Rule | 0.5 to 1% | 1 to 5% | over 5% |
|---|---|---|---|---|
| under .3 | simple | 0.61 | 0.58 | 0.57 |
| under .3 | calculated | 0.78 | 0.76 | 0.78 |
| .3 to .8 | simple | 0.30 | 0.36 | 0.24 |
| .3 to .8 | calculated | 0.55 | 0.51 | 0.37 |
| over .8 | simple | 0.03 | 0.02 | 0.03 |
| over .8 | calculated | 0.19 | 0.16 | 0.11 |

Common SVs probably have more near copies among their neighbours, which the largest r2 doesn't count. The expectation was written first and stays as it is. The fits decide between the two.

## How it will be judged

1. **Errors come from the eight sets of people,** not from the traits, which share their people.
2. **A prediction for a cell** is right if the measured gain per share lies within .05 or two standard errors of it. It isn't decided if two standard errors are above .15. Otherwise it is wrong.
3. **Between the two rules** the smaller squared error over all traits wins, if the difference is more than two standard errors over the sets. Otherwise the simple rule stays, because it is simpler.
4. **A rule for readers** is given only if it is right in at least 80% of the decided cells with SV-PGS.
5. **Without a part of the SVs,** the gain should be 0 within .002. If SVs that do nothing cost more, the page says so first.
6. A fit that fails, is stopped after 57 minutes or doesn't converge is named and counted. One without a score leaves its trait out of both sides.

## What is expected

- Frequency makes no difference to the exact posterior at the same explained variance and the same r2: within .05 per share.
- With SV-PGS rare SVs gain less than common ones, most at s = 12 and hardly at 120, because its fit starts from one size of effect per copy.
- With the true prior the gain per share rises with the SVs' share at s = 12, because then a larger part of the SVs on offer acts.
- SV-PGS reaches at least 80% of the exact posterior's gain from s = 40 on, and about half of it at 12.

## What this can't show

- **Two cells have few SVs:** 19 above 5% with neighbours under .3, and 21 between .5 and 1% with neighbours from .3 to .8. All eight sets then have the same SVs, so more sets or more people would not help.
  Decided before any score was read:
  - They can test the predictions, which are made for these very SVs, so they stay in for that.
  - They can't speak for other SVs of their frequency. What the page says about frequency is also given without them.
  - Their two traits that want 25 and 22 acting SVs aren't judged. They get all 19 or 21, and the true prior given to the exact posterior then has a variance per SV that is 5 to 24% too small. Their scores are in
    `fits.tsv`.
- How large the SVs' share is in real traits. That is put in here.
- The haplotypes of a few hundred Europeans stand behind all people. A rare SV with three copies among them has neighbours that tell it better than they would in a large population.
- All genotypes are right, and all people are Europeans. `sv_pays` has errors and other ancestries.
- 6,000 records aren't a genome. There are fewer other records from which a chance signal could come.
