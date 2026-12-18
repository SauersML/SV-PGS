# When do structural variants help a score, by their share, size, frequency and neighbours?

<!-- version -->
*Made with c22111b7 (2026-12-17). Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** If a structural variant (SV) explains as much as a small variant, the most realistic setting here, and SVs hold 5 or 10% of the genetic variance, adding them raises SV-PGS' r2 by .008 (.002) and .022 (.004) (standard errors in brackets), nearly all of it where no small variant nearby carries the SV already.
That is about half of what the exact posterior gains; with stronger SVs and larger shares both gain much more, up to .363 (.009).
SVs that do nothing cost nothing measurable (.002 (.001)).

*The results and the last section were written after the fits, everything from "What is simulated" to "What this can't show" before the first one.*

**Question.** A score can leave out structural variants (SVs, 50 bp or more) and still catch part of what they do, because neighbouring small variants go along with them. When is it worth
having the SVs themselves? [`docs/when_svs_help.md`](../../../docs/when_svs_help.md) has a rule from one kind of trait. Here four things are varied together, among real SVs with their real neighbours:

| | Values |
|---|---|
| The SVs' share of the genetic variance | 0, 5, 10, 20, 40% |
| Frequency of the acting SVs | 0.5 to 1%, 1 to 5%, over 5% |
| Largest r2 of an SV with one other record within 100 kb | under .3, .3 to .8, over .8 |
| What one acting SV explains, against one acting small variant | 1, 3, 10, 30 times as much |

## What came out

r2 is with the true genetic value of 10,000 people who weren't in training. Every table compares SV-PGS with the exact posterior on the same studies, those in which SV-PGS ended both with and without the SVs: 49 of 72.
"Possible" is what the exact posterior gains, which is given the prior that the effects came from. Errors are standard errors over studies.

### The realistic setting: an SV is as strong as a small variant

| SVs' share | Largest r2 with a neighbour | r2 without SVs | r2 with SVs | Gain | Possible | Studies |
|---|---|---|---|---|---|---|
| 5% | under .3 | .360 (.021) | .378 (.020) | **.018 (.004)** | .035 (.003) | 13 |
| 5% | .3 to .8 | .408 (.015) | .415 (.015) | **.007 (.002)** | .014 (.003) | 19 |
| 5% | over .8 | .446 (.017) | .448 (.018) | **.002 (.001)** | .004 (.001) | 17 |
| 10% | under .3 | .345 (.020) | .405 (.018) | **.060 (.007)** | .074 (.003) | 13 |
| 10% | .3 to .8 | .401 (.014) | .415 (.015) | **.014 (.004)** | .036 (.004) | 19 |
| 10% | over .8 | .453 (.018) | .455 (.018) | **.001 (.001)** | .012 (.002) | 17 |

### What decides, over all settings

**Neighbours decide most.** An SV that a small variant nearby tells with an r2 over .8 adds next to nothing.

| Largest r2 with a neighbour | Gain | Possible | Gain at a share of 10% | Studies |
|---|---|---|---|---|
| under .3 | .166 (.004) | .169 (.005) | .082 (.005) | 13 |
| .3 to .8 | .077 (.006) | .086 (.006) | .034 (.004) | 19 |
| over .8 | .009 (.002) | .019 (.002) | .004 (.002) | 17 |

**Weak SVs are where SV-PGS loses.** From 10 times the strength of a small variant on it gains all that is possible.

| An SV explains, against a small variant | Gain | Possible |
|---|---|---|
| the same | .022 (.004) | .041 (.004) |
| 3 times | .062 (.008) | .072 (.008) |
| 10 times | .104 (.012) | .105 (.012) |
| 30 times | .135 (.016) | .133 (.015) |

**The gain grows with the SVs' share of the genetic variance.**

| SVs' share | Gain | Possible |
|---|---|---|
| 0% | .002 (.001) | .000 (.000) |
| 5% | .011 (.002) | .017 (.002) |
| 10% | .036 (.005) | .042 (.004) |
| 20% | .080 (.009) | .091 (.009) |
| 40% | .171 (.020) | .177 (.019) |

**SV-PGS loses more elsewhere than SVs bring at small shares.** Its r2 is .093 (.004) behind the exact posterior with the SVs and .086 (.004) without them. The exact posterior is told the true prior, so not all of that can be won back.

### How realistic the settings are

| | Real traits, from published numbers | Here |
|---|---|---|
| Acting records for each independent piece of the genome | .013 to .55 | .23 to .51 on average in the nine cells, .70 at most |
| People x explained variance / noise, for each piece | .007 to .49 | 1.0 to 4.8 |
| The same for each acting record | about 1 to 2.6 | 4 for a small variant; 4, 12, 40 or 120 for an SV |

So the number of acting records is as in the traits with the most of them, and the signal is stronger than in 100,000 people. An SV as strong as a small variant comes closest. 40 and 120 are single strong hits, not the usual SV.
Pieces are counted as in [`independent_pieces`](../independent_pieces), over the records from a frequency of 1% on (`truth`, columns `pieces` and `acting_a_piece`). The published numbers are those of
[`published_prior.py`](../../prior_study/published_prior.py); the last row divides the second by the first. What share SVs hold in real traits isn't known from this. It was put in.

### Which predictions failed

- **Wrong: frequency makes no difference to the exact posterior.** Rare SVs gain more than common ones with the same largest r2 wherever neighbours tell something. The calculation from the panel had said so. Between .3 and .8 it holds
  without the cell with few SVs too. Gain per share:

  | Largest r2 with a neighbour | Exact: 0.5 to 1% | 1 to 5% | over 5% | SV-PGS: 0.5 to 1% | 1 to 5% | over 5% |
  |---|---|---|---|---|---|---|
  | under .3 | .81 (.01) | .88 (.03) | .82 (.06) | .72 (.03) | .83 (.04) | .81 (.05) |
  | .3 to .8 | .55 (.03) | .48 (.08) | .27 (.02) | .47 (.03) | .41 (.06) | .24 (.03) |
  | over .8 | .13 (.01) | .08 (.01) | .04 (.01) | .06 (.02) | .03 (.01) | .01 (.02) |

- **Wrong: with SV-PGS rare SVs gain less than common ones.** Where neighbours tell something they gain more. Under .3 the errors are too large to tell.
- **Half wrong: SV-PGS gains at least 80% of what is possible from 10 times on, and about half at 3 times.** The first part is right. At 3 times it is far more than half; half is what it gains when an SV is as strong as a small variant.
- **Right: with the true prior the gain per share rises with the share at 3 times,** from 5 to 20%: .36 (.05), .40 (.05), .45 (.05).
- **Right: SVs without a share cost nothing** beyond .002.
- **No rule for readers.** With SV-PGS the simple rule is right in 49 of 70 decided cells and the neighbour's rule in 46 of 70. The bar was 80%. For the exact posterior they are right in 37 of 96 and 42 of 96,
  the calculation in 49 of 96. Both rules expect too little from weak SVs, and the calculation too much where neighbours tell nearly everything. So use the tables, not a formula.
- **The neighbour's rule wins against the simple one,** as its author expected. Its mean squared error per share is smaller by .011 (.002) for the exact posterior (.038 against .048) and by .006 (.002) for SV-PGS (.043 against .049),
  nearly all of it where the largest r2 is below .8. It is still far off for weak SVs. The calculation comes closest to the exact posterior (.018), but over .8 it expects about twice what is gained.
  Gain per share of the exact posterior in all 72 studies, measured / neighbour's rule / calculation (means over the rows of `summary.tsv`):

  | Largest r2 with a neighbour | As strong as a small variant | 3 times | 10 times | 30 times |
  |---|---|---|---|---|
  | under .3 | .67 (.02) / .32 / .61 | .79 (.02) / .58 / .76 | .93 (.02) / .83 / .88 | .92 (.02) / .89 / .86 |
  | .3 to .8 | .36 (.04) / .23 / .40 | .45 (.04) / .36 / .48 | .47 (.03) / .45 / .50 | .45 (.03) / .46 / .49 |
  | over .8 | .12 (.02) / .03 / .17 | .08 (.01) / .04 / .15 | .07 (.01) / .04 / .15 | .07 (.01) / .04 / .14 |

### The fits

- SV-PGS at `c22111b7`, before a repair of the evidence by which it chooses its prior. That evidence could be far too high there, and the learned prior is known to be too wide where many variants act. The fits have to be repeated once both are repaired.
- **23 studies lack an arm of SV-PGS,** which was stopped after 57 minutes on 8 processors: 11 with neighbours under .3, 5 from .3 to .8, 7 over .8. The first row of the second table rests on the fewest studies for that reason.
- Hardly any fit counts as converged by the strict rule of that version, so convergence isn't used to choose fits here.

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

`benchmarks/sv_grid_theory.py`, now only at `4416905699a0`, made them from the panel and the places alone. Besides the two rules there is a calculation for the exact posterior: each acting SV among the other records of its place, sampled under the true prior with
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

## How to make it again

`benchmarks/sv_grid.py` has left the main branch. The fits are from c22111b7, the tables from 64977a38, whose script can also read the fits. 22b24f47 has the script's last form, for a newer package; nobody has run that one.

    git checkout c22111b7
    alias run='uv run --locked --with msprime python -m'
    run benchmarks.panel_people FOLDER
    run benchmarks.sv_grid places FOLDER/panel --out PLACES
    run benchmarks.sv_grid truth FOLDER/panel --places PLACES --studies 0 72 --out TRUTH
    run benchmarks.sv_grid fit FOLDER/panel --places PLACES --studies 0 72 --threads 8 --limit 3420 --out fits.jsonl
    git checkout 64977a38
    run benchmarks.sv_grid read fits.jsonl --out benchmarks/results/sv_grid
    run benchmarks.summarize

`truth` takes 12 minutes on 4 processors. A study takes up to two hours on 8 processors and 4.4 GB, so give each one its own machine and join the lines.
