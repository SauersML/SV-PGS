# How much of the structural variants' effects is booked on the small variants nearby?

<!-- version -->
*Made with 6de40804 (2026-12-18).*
<!-- /version -->

**Question.** A report of how much each type of variant matters gives every record its own effect. An SV that is typed with errors passes a part of its effect on to small variants that are inherited with it. How much, for which SVs?

**Answer.** On average about half, if structural variants (SVs) are typed with an r2 of .9: .48 of their variance goes to SNVs and indels, .46 stays on their own records and .05 is lost. For deletions it is .62, for insertions .58, for SVs in tandem repeats .36. So if SVs hold 5 % of the genetic variance, their own records show 2.3 %, and 2.5 % of what is booked on small variants belongs to them. SVs outside of repeats alone give away .59, and 5 % of theirs show as 1.9 %. Calculated in closed form from 1,699 SVs of chromosome 22 in the 1000 Genomes; the typing's r2 and the 5 % are assumed.

**For a reader of such a report:** of what is booked on small variants, about 2.5 % belongs to SVs if SVs hold a twentieth of the genetic variance and are typed at .9: about 1.0 % to deletions, .6 % to insertions and .8 % to SVs in tandem repeats. If they hold a tenth, it is twice that.

## By type

R is how much of an SV's variance the best linear score of the SNVs and indels within 250 kb tells, in people left out. Averages are weighted by the SVs' variance within populations; in brackets the standard error from leaving out one million bases after the other. The typical SV is the median, each SV counted once.

| | SVs | R | on small variants, average, typed at .98 | at .9 | at .75 | typical SV at .9 | typical SV from 1 % on |
|---|---|---|---|---|---|---|---|
| all SVs | 1699 | .79 | .26 (.02) | .48 (.02) | .62 (.02) | .12 | .42 |
| deletions | 354 | .90 | .36 (.03) | .62 (.03) | .76 (.02) | .39 | .57 |
| insertions | 260 | .85 | .37 (.05) | .58 (.05) | .70 (.04) | .30 | .49 |
| duplications | 68 | .79 | .11 (.02) | .34 (.05) | .53 (.06) | .22 | .43 |
| the first three together | 682 | .87 | .35 (.03) | .59 (.02) | .72 (.02) | .33 | .52 |
| SVs in tandem repeats | 1016 | .69 | .16 (.01) | .36 (.02) | .50 (.02) | .03 | .25 |

**The average isn't the typical SV.** Two of three SVs are rarer than 1 %, have few neighbours that know them and keep most of their effect. The average is made by the common ones, which carry .73 of the variance:

| | typed at .98 | at .9 | at .75 |
|---|---|---|---|
| under 1 % | .11 | .23 | .32 |
| 1 to 5 % | .17 | .38 | .52 |
| from 5 % | .30 | .54 | .68 |

Deletions, insertions and duplications are those outside of tandem repeats. An SV counts as in a repeat if one repeat covers at least half of it. SVs change 50 bases or more. One of the 1,699 is of no such type and counts only among all.

What stays on the SVs' own records, average:

| | typed at .98 | at .9 | at .75 |
|---|---|---|---|
| all SVs | .72 | .46 | .28 |
| deletions | .63 | .34 | .18 |
| insertions | .62 | .37 | .22 |
| duplications | .87 | .59 | .35 |
| the first three together | .64 | .37 | .21 |
| SVs in tandem repeats | .82 | .57 | .38 |

## What a report would show

**SV-PGS's own table keeps repeats apart:** its row `all_structural` is SVs outside of repeats, and `repeat` is a type of its own with repeats of any length. So its reader needs deletions, insertions and duplications together:

| These hold in truth | typed at .98, the row shows | at .9 | at .75 |
|---|---|---|---|
| 5 % | 3.2 % | **1.9 %** | 1.0 % |
| 10 % | 6.4 % | **3.7 %** | 2.1 % |

For all SVs, those in tandem repeats included:

| SVs hold in truth | typed at | the SVs' own records show | of the small variants' part belongs to SVs | deletions | insertions | duplications | in repeats |
|---|---|---|---|---|---|---|---|
| 5 % | .98 | 3.6 % | **1.4 %** | 0.6 % | 0.4 % | 0.0 % | 0.4 % |
| 5 % | .9 | 2.3 % | **2.5 %** | 1.0 % | 0.6 % | 0.1 % | 0.8 % |
| 5 % | .75 | 1.4 % | **3.2 %** | 1.2 % | 0.7 % | 0.1 % | 1.1 % |
| 10 % | .98 | 7.2 % | **2.8 %** | 1.2 % | 0.8 % | 0.0 % | 0.8 % |
| 10 % | .9 | 4.7 % | **5.1 %** | 2.0 % | 1.3 % | 0.1 % | 1.7 % |
| 10 % | .75 | 2.9 % | **6.5 %** | 2.4 % | 1.5 % | 0.2 % | 2.4 % |

Which line holds for a study depends on how well its SVs are typed. SVs called from short reads differ much in that.

## How

One SV with a typing r2 of q, and very many people. The best linear prediction of its effect puts

    a = (1 - R) / (1 / q - R)

on its own record and 1 - a on the score of its neighbours. Of its variance a stays with it, (1 - a) R goes to small variants, and the rest is lost. If effects are independent of each other, the parts of all SVs add up. No fit is in this.

R comes from the 2,590 founders of the 1000 Genomes: 17 stretches of two million bases, five folds of people, ridge regression with four strengths and two scalings and the best 1, 3 and 10 records, put together. The means of the 26 populations are taken out.

## What it doesn't say

- **Assumed, not measured:** the r2 of the typing (.98, .9, .75), the SVs' share of the genetic variance (5 and 10 %), that typing errors are independent of the neighbours, that small variants are typed without error, and that a unit of variance counts alike in every SV. If rare SVs have the larger effects, less goes to small variants.
- **R is a lower limit.** 2,072 people taught it, and it is measured against calls that have errors themselves. A larger R would send more to the neighbours.
- **These are the SVs of a phased panel.** SVs that are read badly are already filtered out there.
- **A real fit adds its own part:** it has fewer people and a learned law, and both shift shares between types too. That isn't in these numbers.
- **SVs that stand in for each other** are left out: only SNVs and indels count as neighbours, one SV at a time.
- It is one chromosome.

## Check and guesses

156 of the SVs were measured before, with other folds and with 300 small variants of each stretch hidden ([haplotype_effects](../haplotype_effects/README.md)). The two R correlate at .982; .98 was asked for beforehand. Weighted by variance the averages are .769 and .768. From 1 % frequency on no SV differs by more than .04.
Rare ones can differ much: the largest difference, .40, is an SV that 5 of 5,180 haplotypes carry, so its R depends on which of the five are in the same fold. The twelve that differ most are all in tandem repeats and rarer than .4 %. A single rare SV's R is therefore a rough number; the averages aren't.
Given the same covariance, solving for all records of a window together (`benchmarks/as_typed.py`) gives the same parts for one SV and its small variants; `tests/test_as_typed.py` checks it with 1 and 40 neighbours. The two weren't compared on these people, and SVs that stand in for each other are left out here.

Guessed before the run, at .9: deletions .45, insertions .40, repeats .25, the typical SV under .05. Found: .62, .58, .36 and .12. All four were too low.

## Again

The script has its answer and is no longer on main:

    git checkout 6de40804b7caf31d0105ce890f4190074d23eeaf
    python -m benchmarks.sv_neighbours measure FOLDER OUT --workers 16 --minutes 100

FOLDER gets the public files, about .5 GB. All 17 stretches take about 42 minutes on 16 processors. OUT/neighbours.tsv then has every SV with its R; `parts.tsv` here is the table by type, frequency and typing. Its last twelve rows, deletions, insertions and duplications together, were calculated afterwards from `neighbours.tsv`, which lies beside it.
